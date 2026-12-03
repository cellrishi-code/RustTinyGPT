use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::config::ModelConfig;
use crate::model::GptModel;
use crate::optimizer::AdamOptimizer;
use crate::tokenizer::CharTokenizer;

const MAGIC: &[u8; 8] = b"RTGPT001";
const FORMAT_VERSION: u32 = 1;

fn write_u32<W: Write>(w: &mut W, val: u32) -> io::Result<()> {
    w.write_all(&val.to_le_bytes())
}

fn write_u64<W: Write>(w: &mut W, val: u64) -> io::Result<()> {
    w.write_all(&val.to_le_bytes())
}

fn write_f32<W: Write>(w: &mut W, val: f32) -> io::Result<()> {
    w.write_all(&val.to_le_bytes())
}

fn write_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    write_u32(w, bytes.len() as u32)?;
    w.write_all(bytes)
}

fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> io::Result<()> {
    write_u64(w, slice.len() as u64)?;
    for &v in slice {
        write_f32(w, v)?;
    }
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_str<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u32(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "String field exceeds maximum allowed length",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 string"))
}

fn read_f32_slice_into<R: Read>(r: &mut R, dst: &mut [f32]) -> io::Result<()> {
    let len = read_u64(r)? as usize;
    if len != dst.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Tensor length mismatch: expected {}, found {}",
                dst.len(),
                len
            ),
        ));
    }
    for slot in dst.iter_mut() {
        let v = read_f32(r)?;
        if !v.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Non-finite weight detected during model load",
            ));
        }
        *slot = v;
    }
    Ok(())
}

/// Saves model config, tokenizer vocabulary, all model weights, and optional Adam optimizer state.
pub fn save_checkpoint(
    path: &Path,
    model: &GptModel,
    tokenizer: &CharTokenizer,
    optimizer: Option<&AdamOptimizer>,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    w.write_all(MAGIC)?;
    write_u32(&mut w, FORMAT_VERSION)?;

    // Config fields
    let cfg = &model.config;
    write_str(&mut w, &cfg.model_name)?;
    write_u64(&mut w, cfg.context_length as u64)?;
    write_u64(&mut w, cfg.embed_dim as u64)?;
    write_u64(&mut w, cfg.num_layers as u64)?;
    write_u64(&mut w, cfg.num_heads as u64)?;
    write_u64(&mut w, cfg.ffn_dim as u64)?;
    write_u64(&mut w, cfg.seed)?;
    write_str(&mut w, &cfg.dataset_name)?;
    write_str(&mut w, &cfg.dataset_url)?;

    // Tokenizer vocabulary
    let chars = tokenizer.vocab_chars();
    write_u64(&mut w, chars.len() as u64)?;
    for &ch in chars {
        write_u32(&mut w, ch as u32)?;
    }

    // Model parameters
    let param_slices = model.all_param_slices();
    write_u32(&mut w, param_slices.len() as u32)?;
    for slice in param_slices {
        write_f32_slice(&mut w, slice)?;
    }

    // Optional Adam optimizer state
    if let Some(opt) = optimizer {
        w.write_all(&[1u8])?;
        write_u64(&mut w, opt.step)?;
        write_f32(&mut w, opt.beta1)?;
        write_f32(&mut w, opt.beta2)?;
        write_f32(&mut w, opt.eps)?;
        write_f32(&mut w, opt.weight_decay)?;
        write_u32(&mut w, opt.m.len() as u32)?;
        for (m_s, v_s) in opt.m.iter().zip(opt.v.iter()) {
            write_f32_slice(&mut w, m_s)?;
            write_f32_slice(&mut w, v_s)?;
        }
    } else {
        w.write_all(&[0u8])?;
    }

    w.flush()
}

/// Loads a saved model, tokenizer, and optional optimizer state with format validation.
pub fn load_checkpoint(
    path: &Path,
) -> io::Result<(GptModel, CharTokenizer, Option<AdamOptimizer>)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid checkpoint magic header (not a RustTinyGPT file)",
        ));
    }

    let version = read_u32(&mut r)?;
    if version != FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Unsupported checkpoint version {} (expected {})",
                version, FORMAT_VERSION
            ),
        ));
    }

    let mut cfg = ModelConfig::default();
    cfg.model_name = read_str(&mut r)?;
    cfg.context_length = read_u64(&mut r)? as usize;
    cfg.embed_dim = read_u64(&mut r)? as usize;
    cfg.num_layers = read_u64(&mut r)? as usize;
    cfg.num_heads = read_u64(&mut r)? as usize;
    cfg.ffn_dim = read_u64(&mut r)? as usize;
    cfg.seed = read_u64(&mut r)?;
    cfg.dataset_name = read_str(&mut r)?;
    cfg.dataset_url = read_str(&mut r)?;

    cfg.validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let vocab_len = read_u64(&mut r)? as usize;
    if vocab_len == 0 || vocab_len > 1_000_000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid vocabulary size in checkpoint",
        ));
    }
    let mut id_to_char = Vec::with_capacity(vocab_len);
    for _ in 0..vocab_len {
        let code = read_u32(&mut r)?;
        let ch = char::from_u32(code).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Invalid Unicode scalar in checkpoint")
        })?;
        id_to_char.push(ch);
    }
    let tokenizer = CharTokenizer::from_id_to_char(id_to_char);

    let mut model = GptModel::new(cfg, vocab_len);
    let tensor_count = read_u32(&mut r)? as usize;
    let mut param_slices = model.all_param_slices_mut();
    if tensor_count != param_slices.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Tensor count mismatch: expected {}, got {}",
                param_slices.len(),
                tensor_count
            ),
        ));
    }
    for slice in param_slices.iter_mut() {
        read_f32_slice_into(&mut r, slice)?;
    }

    let mut has_opt = [0u8; 1];
    r.read_exact(&mut has_opt)?;
    let optimizer = if has_opt[0] == 1 {
        let mut opt = AdamOptimizer::new(&model);
        opt.step = read_u64(&mut r)?;
        opt.beta1 = read_f32(&mut r)?;
        opt.beta2 = read_f32(&mut r)?;
        opt.eps = read_f32(&mut r)?;
        opt.weight_decay = read_f32(&mut r)?;
        let opt_tensors = read_u32(&mut r)? as usize;
        if opt_tensors != opt.m.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Optimizer tensor count mismatch",
            ));
        }
        for (m_s, v_s) in opt.m.iter_mut().zip(opt.v.iter_mut()) {
            read_f32_slice_into(&mut r, m_s)?;
            read_f32_slice_into(&mut r, v_s)?;
        }
        Some(opt)
    } else {
        None
    };

    Ok((model, tokenizer, optimizer))
}
