use crate::matrix::softmax_in_place;
use crate::model::GptModel;
use crate::random::Rng;
use crate::tokenizer::Tokenizer;

/// Configuration for autoregressive text generation.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub greedy: bool,
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 120,
            temperature: 0.8,
            top_k: 10,
            greedy: false,
            seed: 1337,
        }
    }
}

/// Generates `generated_tokens` autoregressively from `prompt`.
/// Returns `(generated_continuation_text, generated_token_count)`.
pub fn generate_text<T: Tokenizer>(
    model: &GptModel,
    tokenizer: &T,
    prompt: &str,
    cfg: &GenerationConfig,
) -> (String, usize) {
    let mut context = tokenizer.encode(prompt);
    if context.is_empty() {
        // Seed empty prompts with newline if present, otherwise token 0
        let fallback = tokenizer.encode("\n");
        if !fallback.is_empty() {
            context.push(fallback[0]);
        } else {
            context.push(0);
        }
    }

    let max_ctx = model.config.context_length;
    let mut rng = Rng::new(cfg.seed);
    let mut generated_ids = Vec::with_capacity(cfg.max_tokens);

    for _ in 0..cfg.max_tokens {
        let start = context.len().saturating_sub(max_ctx);
        let window = &context[start..];
        let seq_len = window.len();

        let (logits, _) = model.forward(window, 1, seq_len);
        let last_logits = logits.row(seq_len - 1);

        let next_id = select_next_token(last_logits, cfg, &mut rng);
        generated_ids.push(next_id);
        context.push(next_id);
    }

    let text = tokenizer.decode(&generated_ids);
    let count = generated_ids.len();
    (text, count)
}

fn select_next_token(logits: &[f32], cfg: &GenerationConfig, rng: &mut Rng) -> usize {
    if cfg.greedy || cfg.temperature <= 1e-6 {
        return argmax(logits);
    }

    let inv_temp = 1.0 / cfg.temperature;
    let mut scaled: Vec<f32> = logits.iter().map(|&x| x * inv_temp).collect();

    if cfg.top_k > 0 && cfg.top_k < scaled.len() {
        let mut indexed: Vec<(usize, f32)> = scaled.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        let threshold = indexed[cfg.top_k - 1].1;

        let mut kept = 0usize;
        for val in &mut scaled {
            if *val < threshold {
                *val = f32::NEG_INFINITY;
            } else {
                kept += 1;
            }
        }
        // Guard against ties at threshold keeping more than top_k
        if kept > cfg.top_k {
            let mut allowed = vec![false; scaled.len()];
            for &(idx, _) in indexed.iter().take(cfg.top_k) {
                allowed[idx] = true;
            }
            for (idx, val) in scaled.iter_mut().enumerate() {
                if !allowed[idx] {
                    *val = f32::NEG_INFINITY;
                }
            }
        }
    }

    softmax_in_place(&mut scaled);
    rng.sample_categorical(&scaled)
}

fn argmax(vals: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in vals.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}
