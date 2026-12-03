use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use crate::config::ModelConfig;
use crate::loss::{cross_entropy_loss_and_grad, cross_entropy_loss_eval};
use crate::model::{GptGrads, GptModel};
use crate::optimizer::{compute_lr, AdamOptimizer};
use crate::random::Rng;
use crate::serialization::save_checkpoint;
use crate::tokenizer::{CharTokenizer, Tokenizer};

/// Summary returned after completing a training run.
#[derive(Debug, Clone)]
pub struct TrainingSummary {
    pub initial_train_loss: f32,
    pub initial_val_loss: f32,
    pub final_train_loss: f32,
    pub final_val_loss: f32,
    pub total_iters: usize,
    pub param_count: usize,
    pub vocab_size: usize,
    pub elapsed_secs: f64,
}

/// Samples a random batch of `(inputs, targets)` of shape `[batch_size * seq_len]`.
pub fn sample_batch(
    data: &[usize],
    batch_size: usize,
    seq_len: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>) {
    assert!(
        data.len() > seq_len + 1,
        "Dataset split too small ({}) for context_length ({})",
        data.len(),
        seq_len
    );
    let max_start = data.len() - seq_len - 1;
    let mut inputs = Vec::with_capacity(batch_size * seq_len);
    let mut targets = Vec::with_capacity(batch_size * seq_len);

    for _ in 0..batch_size {
        let start = rng.gen_range_usize(max_start);
        inputs.extend_from_slice(&data[start..start + seq_len]);
        targets.extend_from_slice(&data[start + 1..start + 1 + seq_len]);
    }
    (inputs, targets)
}

/// Estimates mean loss over `eval_iters` deterministic random batches.
pub fn estimate_loss(
    model: &GptModel,
    data: &[usize],
    batch_size: usize,
    seq_len: usize,
    eval_iters: usize,
    seed: u64,
) -> f32 {
    let mut eval_rng = Rng::new(seed);
    let mut sum = 0.0f32;
    let iters = eval_iters.max(1);
    for _ in 0..iters {
        let (x, y) = sample_batch(data, batch_size, seq_len, &mut eval_rng);
        let (logits, _) = model.forward(&x, batch_size, seq_len);
        sum += cross_entropy_loss_eval(&logits, &y);
    }
    sum / (iters as f32)
}

/// Loads train and validation text, falling back to splitting `train_path` if `val_path` does not exist.
pub fn load_train_val_text(cfg: &ModelConfig) -> io::Result<(String, String)> {
    let train_raw = fs::read_to_string(&cfg.train_path)?;
    let val_path = Path::new(&cfg.val_path);
    if val_path.exists() {
        let val_raw = fs::read_to_string(val_path)?;
        Ok((train_raw, val_raw))
    } else {
        let chars: Vec<char> = train_raw.chars().collect();
        let val_count = ((chars.len() as f32) * cfg.val_split_ratio).round() as usize;
        let split_idx = chars.len().saturating_sub(val_count.max(1));
        let train_str: String = chars[..split_idx].iter().collect();
        let val_str: String = chars[split_idx..].iter().collect();
        Ok((train_str, val_str))
    }
}

/// Runs the complete end-to-end training pipeline and saves the trained model, vocabulary, and log.
pub fn run_training(cfg: &ModelConfig, grad_accum_steps: usize) -> io::Result<TrainingSummary> {
    let accum_steps = grad_accum_steps.max(1);
    let (train_text, val_text) = load_train_val_text(cfg)?;

    let tokenizer = CharTokenizer::from_text(&train_text);
    tokenizer.save(Path::new(&cfg.vocab_path))?;

    let train_ids = tokenizer.encode(&train_text);
    let val_ids = tokenizer.encode(&val_text);

    let mut model = GptModel::new(cfg.clone(), tokenizer.vocab_size());
    let mut grads = GptGrads::zeros(&model);
    let mut optimizer = AdamOptimizer::new(&model);
    let mut batch_rng = Rng::new(cfg.seed ^ 0xA5A5_5A5A_1234_5678);

    if let Some(log_parent) = Path::new(&cfg.log_path).parent() {
        if !log_parent.as_os_str().is_empty() {
            fs::create_dir_all(log_parent)?;
        }
    }
    fs::create_dir_all(&cfg.checkpoint_dir)?;

    let mut log_file = File::create(&cfg.log_path)?;
    writeln!(
        log_file,
        "iter,train_loss,val_loss,learning_rate,grad_norm,elapsed_secs"
    )?;

    let param_count = model.param_count();
    println!("=========================================");
    println!("RustTinyGPT Training Pipeline");
    println!("Model:         {}", cfg.model_name);
    println!("Dataset:       {}", cfg.dataset_name);
    println!("Vocab size:    {}", tokenizer.vocab_size());
    println!("Train tokens:  {}", train_ids.len());
    println!("Val tokens:    {}", val_ids.len());
    println!("Parameters:    {}", param_count);
    println!(
        "Architecture:  {} layers, {} heads, {} embed_dim, {} ffn_dim, {} ctx",
        cfg.num_layers, cfg.num_heads, cfg.embed_dim, cfg.ffn_dim, cfg.context_length
    );
    println!(
        "Training:      max_iters={}, batch_size={}, grad_accum={}, seed={}",
        cfg.max_iters, cfg.batch_size, accum_steps, cfg.seed
    );
    println!("=========================================");

    let start_time = Instant::now();
    let mut initial_train_loss = 0.0f32;
    let mut initial_val_loss = 0.0f32;
    let mut latest_train_loss = 0.0f32;
    let mut latest_val_loss = 0.0f32;
    let mut last_grad_norm = 0.0f32;

    let eval_interval = cfg.eval_interval.max(1);
    let ckpt_interval = (cfg.max_iters / 3).max(eval_interval);

    for iter in 0..=cfg.max_iters {
        let lr = compute_lr(iter, cfg.max_iters, cfg.learning_rate, cfg.min_learning_rate);

        if iter % eval_interval == 0 || iter == cfg.max_iters {
            let tr_loss = estimate_loss(
                &model,
                &train_ids,
                cfg.batch_size,
                cfg.context_length,
                cfg.eval_iters,
                cfg.seed + 1000,
            );
            let va_loss = estimate_loss(
                &model,
                &val_ids,
                cfg.batch_size,
                cfg.context_length,
                cfg.eval_iters,
                cfg.seed + 2000,
            );
            let elapsed = start_time.elapsed().as_secs_f64();

            if iter == 0 {
                initial_train_loss = tr_loss;
                initial_val_loss = va_loss;
            }
            latest_train_loss = tr_loss;
            latest_val_loss = va_loss;

            println!(
                "iter {:>5}/{} | train_loss: {:.4} | val_loss: {:.4} | lr: {:.6} | grad_norm: {:.3} | elapsed: {:.1}s",
                iter, cfg.max_iters, tr_loss, va_loss, lr, last_grad_norm, elapsed
            );
            writeln!(
                log_file,
                "{},{:.6},{:.6},{:.6},{:.6},{:.3}",
                iter, tr_loss, va_loss, lr, last_grad_norm, elapsed
            )?;
            log_file.flush()?;
        }

        if iter == cfg.max_iters {
            break;
        }

        grads.zero_grad();
        let mut step_loss = 0.0f32;

        for _ in 0..accum_steps {
            let (x, y) = sample_batch(&train_ids, cfg.batch_size, cfg.context_length, &mut batch_rng);
            let (logits, cache) = model.forward(&x, cfg.batch_size, cfg.context_length);
            let (loss, mut d_logits) = cross_entropy_loss_and_grad(&logits, &y);
            if !loss.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Non-finite training loss at iter {}", iter),
                ));
            }
            if accum_steps > 1 {
                d_logits.scale_in_place(1.0 / (accum_steps as f32));
            }
            model.backward(&d_logits, &cache, &mut grads);
            step_loss += loss / (accum_steps as f32);
        }

        let _ = step_loss;
        last_grad_norm = grads.clip_grad_norm(cfg.grad_clip);
        optimizer.step(&mut model, &grads, lr);

        if iter > 0 && iter % ckpt_interval == 0 {
            let ckpt_path = Path::new(&cfg.checkpoint_dir).join(format!("ckpt_iter_{}.bin", iter));
            save_checkpoint(&ckpt_path, &model, &tokenizer, Some(&optimizer))?;
        }
    }

    save_checkpoint(Path::new(&cfg.model_path), &model, &tokenizer, Some(&optimizer))?;
    let elapsed_secs = start_time.elapsed().as_secs_f64();
    println!(
        "Training finished in {:.2}s. Saved model to {}",
        elapsed_secs, cfg.model_path
    );

    Ok(TrainingSummary {
        initial_train_loss,
        initial_val_loss,
        final_train_loss: latest_train_loss,
        final_val_loss: latest_val_loss,
        total_iters: cfg.max_iters,
        param_count,
        vocab_size: tokenizer.vocab_size(),
        elapsed_secs,
    })
}
