use std::fs;
use std::io;
use std::path::Path;

/// Full configuration for model architecture, training, and file paths.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub model_name: String,
    pub context_length: usize,
    pub embed_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub ffn_dim: usize,
    pub batch_size: usize,
    pub max_iters: usize,
    pub eval_interval: usize,
    pub eval_iters: usize,
    pub learning_rate: f32,
    pub min_learning_rate: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub train_path: String,
    pub val_path: String,
    pub checkpoint_dir: String,
    pub model_path: String,
    pub vocab_path: String,
    pub log_path: String,
    pub val_split_ratio: f32,
    pub dataset_name: String,
    pub dataset_url: String,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_name: "RustTinyGPT-Small".to_string(),
            context_length: 64,
            embed_dim: 64,
            num_layers: 2,
            num_heads: 2,
            ffn_dim: 128,
            batch_size: 16,
            max_iters: 1500,
            eval_interval: 100,
            eval_iters: 20,
            learning_rate: 0.003,
            min_learning_rate: 0.0003,
            grad_clip: 1.0,
            seed: 42,
            train_path: "data/train.txt".to_string(),
            val_path: "data/val.txt".to_string(),
            checkpoint_dir: "checkpoints".to_string(),
            model_path: "checkpoints/rust_tiny_gpt.bin".to_string(),
            vocab_path: "checkpoints/vocab.txt".to_string(),
            log_path: "logs/training.log".to_string(),
            val_split_ratio: 0.1,
            dataset_name: "Tiny Shakespeare (karpathy/char-rnn)".to_string(),
            dataset_url:
                "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
                    .to_string(),
        }
    }
}

impl ModelConfig {
    /// Loads key=value pairs from a config file, overriding defaults.
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let mut cfg = Self::default();
        let content = fs::read_to_string(path)?;
        for (line_no, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Malformed config line {}: {}", line_no + 1, line),
                ));
            };
            let key = key.trim();
            let val = val.trim();
            cfg.apply_kv(key, val).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Config error on line {} ({}): {}", line_no + 1, key, e),
                )
            })?;
        }
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(cfg)
    }

    pub fn apply_kv(&mut self, key: &str, val: &str) -> Result<(), String> {
        match key {
            "model_name" => self.model_name = val.to_string(),
            "context_length" => self.context_length = parse_val(val)?,
            "embed_dim" => self.embed_dim = parse_val(val)?,
            "num_layers" => self.num_layers = parse_val(val)?,
            "num_heads" => self.num_heads = parse_val(val)?,
            "ffn_dim" => self.ffn_dim = parse_val(val)?,
            "batch_size" => self.batch_size = parse_val(val)?,
            "max_iters" => self.max_iters = parse_val(val)?,
            "eval_interval" => self.eval_interval = parse_val(val)?,
            "eval_iters" => self.eval_iters = parse_val(val)?,
            "learning_rate" => self.learning_rate = parse_val(val)?,
            "min_learning_rate" => self.min_learning_rate = parse_val(val)?,
            "grad_clip" => self.grad_clip = parse_val(val)?,
            "seed" => self.seed = parse_val(val)?,
            "train_path" => self.train_path = val.to_string(),
            "val_path" => self.val_path = val.to_string(),
            "checkpoint_dir" => self.checkpoint_dir = val.to_string(),
            "model_path" => self.model_path = val.to_string(),
            "vocab_path" => self.vocab_path = val.to_string(),
            "log_path" => self.log_path = val.to_string(),
            "val_split_ratio" => self.val_split_ratio = parse_val(val)?,
            "dataset_name" => self.dataset_name = val.to_string(),
            "dataset_url" => self.dataset_url = val.to_string(),
            _ => return Err(format!("Unknown config key '{}'", key)),
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.context_length == 0 {
            return Err("context_length must be > 0".to_string());
        }
        if self.embed_dim == 0 || self.num_heads == 0 {
            return Err("embed_dim and num_heads must be > 0".to_string());
        }
        if self.embed_dim % self.num_heads != 0 {
            return Err(format!(
                "embed_dim ({}) must be divisible by num_heads ({})",
                self.embed_dim, self.num_heads
            ));
        }
        if self.num_layers == 0 || self.ffn_dim == 0 {
            return Err("num_layers and ffn_dim must be > 0".to_string());
        }
        if self.batch_size == 0 {
            return Err("batch_size must be > 0".to_string());
        }
        if self.learning_rate <= 0.0 || !self.learning_rate.is_finite() {
            return Err("learning_rate must be positive and finite".to_string());
        }
        if self.val_split_ratio <= 0.0 || self.val_split_ratio >= 1.0 {
            return Err("val_split_ratio must be in (0.0, 1.0)".to_string());
        }
        Ok(())
    }
}

fn parse_val<T: std::str::FromStr>(s: &str) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    s.parse::<T>().map_err(|e| format!("{}", e))
}
