use std::fs;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::inference::{generate_text, GenerationConfig};
use crate::json::{parse_json, JsonValue};
use crate::model::GptModel;
use crate::serialization::load_checkpoint;
use crate::tokenizer::{CharTokenizer, Tokenizer};

#[derive(Debug, Clone)]
pub struct TrainingLogEntry {
    pub iter: usize,
    pub train_loss: f32,
    pub val_loss: f32,
    pub learning_rate: f32,
    pub grad_norm: f32,
    pub elapsed_secs: f64,
}

pub struct ServerState {
    pub model: Option<(GptModel, CharTokenizer)>,
    pub frontend_dir: PathBuf,
    pub log_path: PathBuf,
    pub request_counter: AtomicU64,
}

/// Starts the pure-std HTTP server listening on `addr` (e.g. `127.0.0.1:8080`).
pub fn start_server(
    addr: &str,
    model_path: &Path,
    frontend_dir: &Path,
    log_path: &Path,
) -> io::Result<()> {
    let loaded_model = if model_path.exists() {
        match load_checkpoint(model_path) {
            Ok((model, tok, _)) => {
                println!(
                    "Loaded trained model from {} (params={}, vocab={})",
                    model_path.display(),
                    model.param_count(),
                    tok.vocab_size()
                );
                Some((model, tok))
            }
            Err(e) => {
                eprintln!(
                    "Warning: Failed to load model at {}: {}",
                    model_path.display(),
                    e
                );
                None
            }
        }
    } else {
        eprintln!(
            "Warning: No trained model found at {}. Run `train` first.",
            model_path.display()
        );
        None
    };

    let state = Arc::new(ServerState {
        model: loaded_model,
        frontend_dir: frontend_dir.to_path_buf(),
        log_path: log_path.to_path_buf(),
        request_counter: AtomicU64::new(1),
    });

    let listener = TcpListener::bind(addr)?;
    println!("RustTinyGPT HTTP server listening on http://{}", addr);

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let state_ref = Arc::clone(&state);
                thread::spawn(move || {
                    if let Err(e) = handle_connection(stream, &state_ref) {
                        eprintln!("Connection error: {}", e);
                    }
                });
            }
            Err(e) => {
                eprintln!("Accept error: {}", e);
            }
        }
    }

    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(msg) => {
            let err_json = JsonValue::Object(vec![(
                "error".to_string(),
                JsonValue::String(msg),
            )])
            .to_json_string();
            return send_response(&mut stream, "400 Bad Request", "application/json", err_json.as_bytes());
        }
    };

    let path = req.path.split('?').next().unwrap_or("/");

    if req.method == "OPTIONS" {
        return send_response(&mut stream, "204 No Content", "text/plain", b"");
    }

    match (req.method.as_str(), path) {
        ("GET", "/api/health") => {
            let loaded = state.model.is_some();
            let model_name = state
                .model
                .as_ref()
                .map(|(m, _)| m.config.model_name.clone())
                .unwrap_or_else(|| "none".to_string());
            let body = JsonValue::Object(vec![
                ("status".to_string(), JsonValue::String("ok".to_string())),
                ("model_loaded".to_string(), JsonValue::Bool(loaded)),
                ("model_name".to_string(), JsonValue::String(model_name)),
            ])
            .to_json_string();
            send_response(&mut stream, "200 OK", "application/json", body.as_bytes())
        }

        ("GET", "/api/model") => {
            if let Some((model, tok)) = &state.model {
                let logs = read_training_log(&state.log_path);
                let latest_log = logs.last();
                let mut entries = vec![
                    ("model_loaded".to_string(), JsonValue::Bool(true)),
                    (
                        "model_name".to_string(),
                        JsonValue::String(model.config.model_name.clone()),
                    ),
                    (
                        "vocab_size".to_string(),
                        JsonValue::Number(tok.vocab_size() as f64),
                    ),
                    (
                        "embed_dim".to_string(),
                        JsonValue::Number(model.config.embed_dim as f64),
                    ),
                    (
                        "num_layers".to_string(),
                        JsonValue::Number(model.config.num_layers as f64),
                    ),
                    (
                        "num_heads".to_string(),
                        JsonValue::Number(model.config.num_heads as f64),
                    ),
                    (
                        "ffn_dim".to_string(),
                        JsonValue::Number(model.config.ffn_dim as f64),
                    ),
                    (
                        "context_length".to_string(),
                        JsonValue::Number(model.config.context_length as f64),
                    ),
                    (
                        "parameter_count".to_string(),
                        JsonValue::Number(model.param_count() as f64),
                    ),
                    (
                        "dataset_name".to_string(),
                        JsonValue::String(model.config.dataset_name.clone()),
                    ),
                    (
                        "dataset_url".to_string(),
                        JsonValue::String(model.config.dataset_url.clone()),
                    ),
                    (
                        "tokenizer".to_string(),
                        JsonValue::String(tok.name().to_string()),
                    ),
                ];

                if let Some(last) = latest_log {
                    entries.push((
                        "latest_train_loss".to_string(),
                        JsonValue::Number(last.train_loss as f64),
                    ));
                    entries.push((
                        "latest_val_loss".to_string(),
                        JsonValue::Number(last.val_loss as f64),
                    ));
                    entries.push((
                        "trained_iters".to_string(),
                        JsonValue::Number(last.iter as f64),
                    ));
                }

                let body = JsonValue::Object(entries).to_json_string();
                send_response(&mut stream, "200 OK", "application/json", body.as_bytes())
            } else {
                let body = JsonValue::Object(vec![
                    ("model_loaded".to_string(), JsonValue::Bool(false)),
                    (
                        "error".to_string(),
                        JsonValue::String("No trained model loaded".to_string()),
                    ),
                ])
                .to_json_string();
                send_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json",
                    body.as_bytes(),
                )
            }
        }

        ("GET", "/api/training-log") => {
            let logs = read_training_log(&state.log_path);
            let arr: Vec<JsonValue> = logs
                .into_iter()
                .map(|e| {
                    JsonValue::Object(vec![
                        ("iter".to_string(), JsonValue::Number(e.iter as f64)),
                        (
                            "train_loss".to_string(),
                            JsonValue::Number(e.train_loss as f64),
                        ),
                        ("val_loss".to_string(), JsonValue::Number(e.val_loss as f64)),
                        (
                            "learning_rate".to_string(),
                            JsonValue::Number(e.learning_rate as f64),
                        ),
                        (
                            "grad_norm".to_string(),
                            JsonValue::Number(e.grad_norm as f64),
                        ),
                        (
                            "elapsed_secs".to_string(),
                            JsonValue::Number(e.elapsed_secs),
                        ),
                    ])
                })
                .collect();
            let body = JsonValue::Object(vec![("entries".to_string(), JsonValue::Array(arr))])
                .to_json_string();
            send_response(&mut stream, "200 OK", "application/json", body.as_bytes())
        }

        ("POST", "/api/generate") => handle_generate(&mut stream, &req.body, state),

        ("GET", _) => serve_static(&mut stream, path, &state.frontend_dir),

        _ => {
            let body = JsonValue::Object(vec![(
                "error".to_string(),
                JsonValue::String("Method not allowed".to_string()),
            )])
            .to_json_string();
            send_response(
                &mut stream,
                "405 Method Not Allowed",
                "application/json",
                body.as_bytes(),
            )
        }
    }
}

fn handle_generate(stream: &mut TcpStream, body_bytes: &[u8], state: &ServerState) -> io::Result<()> {
    let Some((model, tok)) = &state.model else {
        let err = JsonValue::Object(vec![(
            "error".to_string(),
            JsonValue::String("Model is not loaded. Train a model first.".to_string()),
        )])
        .to_json_string();
        return send_response(stream, "503 Service Unavailable", "application/json", err.as_bytes());
    };

    let body_str = match std::str::from_utf8(body_bytes) {
        Ok(s) => s,
        Err(_) => {
            let err = JsonValue::Object(vec![(
                "error".to_string(),
                JsonValue::String("Request body must be valid UTF-8".to_string()),
            )])
            .to_json_string();
            return send_response(stream, "400 Bad Request", "application/json", err.as_bytes());
        }
    };

    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            let err = JsonValue::Object(vec![(
                "error".to_string(),
                JsonValue::String(format!("Invalid JSON: {}", e)),
            )])
            .to_json_string();
            return send_response(stream, "400 Bad Request", "application/json", err.as_bytes());
        }
    };

    let prompt = json
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    if prompt.len() > 4096 {
        let err = JsonValue::Object(vec![(
            "error".to_string(),
            JsonValue::String("Prompt exceeds 4096 byte limit".to_string()),
        )])
        .to_json_string();
        return send_response(stream, "400 Bad Request", "application/json", err.as_bytes());
    }

    let max_tokens = json
        .get("max_tokens")
        .and_then(|v| v.as_f64())
        .map(|n| (n.round() as isize).clamp(1, 512) as usize)
        .unwrap_or(100);

    let temperature = json
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|n| (n as f32).clamp(0.0, 5.0))
        .unwrap_or(0.8);

    let top_k = json
        .get("top_k")
        .and_then(|v| v.as_f64())
        .map(|n| (n.round() as isize).clamp(0, 1000) as usize)
        .unwrap_or(10);

    let greedy = json
        .get("greedy")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let req_id = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let seed = model
        .config
        .seed
        .wrapping_add(req_id.wrapping_mul(6364136223846793005));

    let gen_cfg = GenerationConfig {
        max_tokens,
        temperature,
        top_k,
        greedy,
        seed,
    };

    let (generated_text, generated_tokens) = generate_text(model, tok, &prompt, &gen_cfg);

    let resp = JsonValue::Object(vec![
        ("prompt".to_string(), JsonValue::String(prompt)),
        (
            "generated_text".to_string(),
            JsonValue::String(generated_text),
        ),
        (
            "generated_tokens".to_string(),
            JsonValue::Number(generated_tokens as f64),
        ),
    ])
    .to_json_string();

    send_response(stream, "200 OK", "application/json", resp.as_bytes())
}

fn serve_static(stream: &mut TcpStream, req_path: &str, frontend_dir: &Path) -> io::Result<()> {
    let rel = if req_path == "/" {
        "index.html"
    } else {
        req_path.trim_start_matches('/')
    };

    if rel.contains("..") || rel.contains('\\') {
        return send_response(stream, "403 Forbidden", "text/plain", b"Forbidden");
    }

    let file_path = frontend_dir.join(rel);
    if !file_path.exists() || !file_path.is_file() {
        return send_response(stream, "404 Not Found", "text/plain", b"Not Found");
    }

    let content_type = if rel.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if rel.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if rel.ends_with(".js") {
        "application/javascript; charset=utf-8"
    } else {
        "application/octet-stream"
    };

    let bytes = fs::read(&file_path)?;
    send_response(stream, "200 OK", content_type, &bytes)
}

fn read_training_log(path: &Path) -> Vec<TrainingLogEntry> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for line in content.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() != 6 {
            continue;
        }
        let Ok(iter) = cols[0].trim().parse::<usize>() else {
            continue;
        };
        let Ok(train_loss) = cols[1].trim().parse::<f32>() else {
            continue;
        };
        let Ok(val_loss) = cols[2].trim().parse::<f32>() else {
            continue;
        };
        let Ok(learning_rate) = cols[3].trim().parse::<f32>() else {
            continue;
        };
        let Ok(grad_norm) = cols[4].trim().parse::<f32>() else {
            continue;
        };
        let Ok(elapsed_secs) = cols[5].trim().parse::<f64>() else {
            continue;
        };
        entries.push(TrainingLogEntry {
            iter,
            train_loss,
            val_loss,
            learning_rate,
            grad_norm,
            elapsed_secs,
        });
    }
    entries
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    const MAX_HEADER_BYTES: usize = 16 * 1024;
    const MAX_BODY_BYTES: usize = 1024 * 1024;

    let mut buffer = Vec::with_capacity(2048);
    let mut tmp = [0u8; 1024];

    let header_end = loop {
        if let Some(pos) = find_double_crlf(&buffer) {
            break pos;
        }
        if buffer.len() >= MAX_HEADER_BYTES {
            return Err("HTTP headers exceed maximum size".to_string());
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|e| format!("Failed reading request: {}", e))?;
        if n == 0 {
            return Err("Empty or closed HTTP connection".to_string());
        }
        buffer.extend_from_slice(&tmp[..n]);
    };

    let header_bytes = &buffer[..header_end];
    let header_str =
        std::str::from_utf8(header_bytes).map_err(|_| "Malformed UTF-8 headers".to_string())?;
    let mut lines = header_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| "Missing HTTP request line".to_string())?;
    let mut req_parts = request_line.split_whitespace();
    let method = req_parts
        .next()
        .ok_or_else(|| "Missing HTTP method".to_string())?
        .to_string();
    let path = req_parts
        .next()
        .ok_or_else(|| "Missing HTTP path".to_string())?
        .to_string();

    let mut content_length = 0usize;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("Content-Length") {
                content_length = val
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "Invalid Content-Length header".to_string())?;
            }
        }
    }

    if content_length > MAX_BODY_BYTES {
        return Err("Request body exceeds maximum size".to_string());
    }

    let body_start = header_end + 4;
    let mut body = Vec::with_capacity(content_length);
    if buffer.len() > body_start {
        let already = &buffer[body_start..];
        let take = already.len().min(content_length);
        body.extend_from_slice(&already[..take]);
    }

    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(tmp.len());
        let n = stream
            .read(&mut tmp[..to_read])
            .map_err(|e| format!("Failed reading body: {}", e))?;
        if n == 0 {
            return Err("Unexpected EOF while reading request body".to_string());
        }
        body.extend_from_slice(&tmp[..n]);
    }

    Ok(HttpRequest { method, path, body })
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    for i in 0..=buf.len() - 4 {
        if &buf[i..i + 4] == b"\r\n\r\n" {
            return Some(i);
        }
    }
    None
}

fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Connection: close\r\n\r\n",
        status,
        content_type,
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}
