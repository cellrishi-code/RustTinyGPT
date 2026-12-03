use std::env;
use std::path::Path;
use std::process;

use rust_tiny_gpt::config::ModelConfig;
use rust_tiny_gpt::inference::{generate_text, GenerationConfig};
use rust_tiny_gpt::serialization::load_checkpoint;
use rust_tiny_gpt::server::start_server;
use rust_tiny_gpt::train::run_training;

fn print_usage() {
    eprintln!("RustTinyGPT - Pure Rust GPT Language Model");
    eprintln!();
    eprintln!("USAGE:");
    eprintln!("  cargo run --release -- train [OPTIONS]");
    eprintln!("  cargo run --release -- generate --prompt \"The king was\" [OPTIONS]");
    eprintln!("  cargo run --release -- serve [OPTIONS]");
    eprintln!();
    eprintln!("COMMON OPTIONS:");
    eprintln!("  --config <path>          Path to model_config.txt (default: config/model_config.txt)");
    eprintln!("  --model <path>           Model checkpoint path override");
    eprintln!();
    eprintln!("TRAIN OPTIONS:");
    eprintln!("  --iters <n>              Override max_iters");
    eprintln!("  --batch-size <n>         Override batch_size");
    eprintln!("  --lr <f32>               Override learning_rate");
    eprintln!("  --grad-accum <n>         Gradient accumulation steps (default: 1)");
    eprintln!("  --seed <u64>             Override random seed");
    eprintln!("  --lightweight            Preset fast CPU laptop mode (600 iters, batch 12)");
    eprintln!();
    eprintln!("GENERATE OPTIONS:");
    eprintln!("  --prompt <text>          Prompt string (default: \"First Citizen:\")");
    eprintln!("  --max-tokens <n>         Number of tokens to generate (default: 120)");
    eprintln!("  --temperature <f32>      Sampling temperature (default: 0.8)");
    eprintln!("  --top-k <n>              Top-k filtering (0 disables, default: 10)");
    eprintln!("  --greedy                 Use greedy argmax decoding");
    eprintln!("  --seed <u64>             Sampling RNG seed (default: 1337)");
    eprintln!();
    eprintln!("SERVE OPTIONS:");
    eprintln!("  --addr <host:port>       Bind address (default: 127.0.0.1:8080)");
    eprintln!("  --frontend <dir>         Frontend directory (default: frontend)");
}

fn load_config_from_args(args: &[String]) -> ModelConfig {
    let mut config_path = "config/model_config.txt".to_string();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--config" && i + 1 < args.len() {
            config_path = args[i + 1].clone();
            break;
        }
        i += 1;
    }

    let path = Path::new(&config_path);
    if path.exists() {
        ModelConfig::from_file(path).unwrap_or_else(|e| {
            eprintln!("Error loading config {}: {}", config_path, e);
            process::exit(1);
        })
    } else {
        ModelConfig::default()
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];
    let mut cfg = load_config_from_args(rest);

    match cmd {
        "train" => {
            let mut grad_accum = 1usize;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--config" => i += 2,
                    "--model" if i + 1 < rest.len() => {
                        cfg.model_path = rest[i + 1].clone();
                        i += 2;
                    }
                    "--iters" if i + 1 < rest.len() => {
                        cfg.max_iters = rest[i + 1].parse().expect("Invalid --iters");
                        i += 2;
                    }
                    "--batch-size" if i + 1 < rest.len() => {
                        cfg.batch_size = rest[i + 1].parse().expect("Invalid --batch-size");
                        i += 2;
                    }
                    "--lr" if i + 1 < rest.len() => {
                        cfg.learning_rate = rest[i + 1].parse().expect("Invalid --lr");
                        i += 2;
                    }
                    "--grad-accum" if i + 1 < rest.len() => {
                        grad_accum = rest[i + 1].parse().expect("Invalid --grad-accum");
                        i += 2;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        cfg.seed = rest[i + 1].parse().expect("Invalid --seed");
                        i += 2;
                    }
                    "--lightweight" => {
                        cfg.max_iters = 600;
                        cfg.batch_size = 12;
                        cfg.eval_interval = 100;
                        cfg.eval_iters = 10;
                        i += 1;
                    }
                    other => {
                        eprintln!("Unknown train option: {}", other);
                        process::exit(1);
                    }
                }
            }

            if let Err(e) = cfg.validate() {
                eprintln!("Invalid configuration: {}", e);
                process::exit(1);
            }

            match run_training(&cfg, grad_accum) {
                Ok(summary) => {
                    println!(
                        "Summary: initial_train={:.4}, final_train={:.4}, initial_val={:.4}, final_val={:.4}",
                        summary.initial_train_loss,
                        summary.final_train_loss,
                        summary.initial_val_loss,
                        summary.final_val_loss
                    );
                }
                Err(e) => {
                    eprintln!("Training failed: {}", e);
                    process::exit(1);
                }
            }
        }

        "generate" => {
            let mut prompt = "First Citizen:".to_string();
            let mut gen_cfg = GenerationConfig::default();

            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--config" => i += 2,
                    "--model" if i + 1 < rest.len() => {
                        cfg.model_path = rest[i + 1].clone();
                        i += 2;
                    }
                    "--prompt" if i + 1 < rest.len() => {
                        prompt = rest[i + 1].clone();
                        i += 2;
                    }
                    "--max-tokens" if i + 1 < rest.len() => {
                        gen_cfg.max_tokens = rest[i + 1].parse().expect("Invalid --max-tokens");
                        i += 2;
                    }
                    "--temperature" if i + 1 < rest.len() => {
                        gen_cfg.temperature = rest[i + 1].parse().expect("Invalid --temperature");
                        i += 2;
                    }
                    "--top-k" if i + 1 < rest.len() => {
                        gen_cfg.top_k = rest[i + 1].parse().expect("Invalid --top-k");
                        i += 2;
                    }
                    "--greedy" => {
                        gen_cfg.greedy = true;
                        i += 1;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        gen_cfg.seed = rest[i + 1].parse().expect("Invalid --seed");
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown generate option: {}", other);
                        process::exit(1);
                    }
                }
            }

            let (model, tokenizer, _) =
                load_checkpoint(Path::new(&cfg.model_path)).unwrap_or_else(|e| {
                    eprintln!(
                        "Failed to load model from {}: {}",
                        cfg.model_path, e
                    );
                    process::exit(1);
                });

            let (continuation, count) = generate_text(&model, &tokenizer, &prompt, &gen_cfg);
            println!("--- Prompt ---\n{}", prompt);
            println!("--- Generated ({} tokens) ---\n{}{}", count, prompt, continuation);
        }

        "serve" => {
            let mut addr = "127.0.0.1:8080".to_string();
            let mut frontend_dir = "frontend".to_string();

            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--config" => i += 2,
                    "--model" if i + 1 < rest.len() => {
                        cfg.model_path = rest[i + 1].clone();
                        i += 2;
                    }
                    "--addr" if i + 1 < rest.len() => {
                        addr = rest[i + 1].clone();
                        i += 2;
                    }
                    "--frontend" if i + 1 < rest.len() => {
                        frontend_dir = rest[i + 1].clone();
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown serve option: {}", other);
                        process::exit(1);
                    }
                }
            }

            if let Err(e) = start_server(
                &addr,
                Path::new(&cfg.model_path),
                Path::new(&frontend_dir),
                Path::new(&cfg.log_path),
            ) {
                eprintln!("Server failed: {}", e);
                process::exit(1);
            }
        }

        other => {
            eprintln!("Unknown command '{}'", other);
            print_usage();
            process::exit(1);
        }
    }
}
