use crate::config::ModelConfig;
use crate::embedding::{EmbeddingGrads, EmbeddingLayer};
use crate::matrix::{layer_norm_backward, layer_norm_forward, Matrix};
use crate::random::Rng;
use crate::transformer::{BlockCache, BlockGrads, LayerNorm, LayerNormGrads, TransformerBlock, LAYER_NORM_EPS};

/// Complete GPT-style autoregressive language model.
#[derive(Debug, Clone)]
pub struct GptModel {
    pub config: ModelConfig,
    pub vocab_size: usize,
    pub embedding: EmbeddingLayer,
    pub blocks: Vec<TransformerBlock>,
    pub ln_f: LayerNorm,
    pub lm_head_w: Matrix, // [embed_dim, vocab_size]
    pub lm_head_b: Vec<f32>,
}

/// Forward activation cache required for exact manual backpropagation.
#[derive(Debug, Clone)]
pub struct ForwardCache {
    pub tokens: Vec<usize>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub block_caches: Vec<BlockCache>,
    pub ln_f_x_hat: Matrix,
    pub ln_f_inv_stds: Vec<f32>,
    pub ln_f_out: Matrix,
}

/// Matching gradient buffers for all trainable parameters in `GptModel`.
#[derive(Debug, Clone)]
pub struct GptGrads {
    pub embedding: EmbeddingGrads,
    pub blocks: Vec<BlockGrads>,
    pub ln_f: LayerNormGrads,
    pub d_lm_head_w: Matrix,
    pub d_lm_head_b: Vec<f32>,
}

impl GptGrads {
    pub fn zeros(model: &GptModel) -> Self {
        let cfg = &model.config;
        let blocks = (0..cfg.num_layers)
            .map(|_| BlockGrads::zeros(cfg.embed_dim, cfg.ffn_dim))
            .collect();
        Self {
            embedding: EmbeddingGrads::zeros(model.vocab_size, cfg.context_length, cfg.embed_dim),
            blocks,
            ln_f: LayerNormGrads::zeros(cfg.embed_dim),
            d_lm_head_w: Matrix::zeros(cfg.embed_dim, model.vocab_size),
            d_lm_head_b: vec![0.0; model.vocab_size],
        }
    }

    pub fn zero_grad(&mut self) {
        self.embedding.zero_grad();
        for b in &mut self.blocks {
            b.zero_grad();
        }
        self.ln_f.zero_grad();
        self.d_lm_head_w.zero_grad();
        self.d_lm_head_b.fill(0.0);
    }

    /// Computes global L2 norm of all gradients and scales them down if norm > `max_norm`.
    /// Returns the pre-clipping L2 norm.
    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f32 {
        let mut sum_sq = 0.0f64;
        for g in self.all_grad_slices() {
            for &v in g {
                let vf = v as f64;
                sum_sq += vf * vf;
            }
        }
        let norm = sum_sq.sqrt() as f32;
        if max_norm > 0.0 && norm > max_norm {
            let scale = max_norm / (norm + 1e-6);
            for g in self.all_grad_slices_mut() {
                for v in g {
                    *v *= scale;
                }
            }
        }
        norm
    }

    pub fn all_grad_slices(&self) -> Vec<&[f32]> {
        let mut out = Vec::new();
        out.push(self.embedding.d_wte.data.as_slice());
        out.push(self.embedding.d_wpe.data.as_slice());
        for b in &self.blocks {
            out.push(b.ln1.d_gamma.as_slice());
            out.push(b.ln1.d_beta.as_slice());
            out.push(b.attn.d_w_q.data.as_slice());
            out.push(b.attn.d_b_q.as_slice());
            out.push(b.attn.d_w_k.data.as_slice());
            out.push(b.attn.d_b_k.as_slice());
            out.push(b.attn.d_w_v.data.as_slice());
            out.push(b.attn.d_b_v.as_slice());
            out.push(b.attn.d_w_proj.data.as_slice());
            out.push(b.attn.d_b_proj.as_slice());
            out.push(b.ln2.d_gamma.as_slice());
            out.push(b.ln2.d_beta.as_slice());
            out.push(b.ffn.d_w1.data.as_slice());
            out.push(b.ffn.d_b1.as_slice());
            out.push(b.ffn.d_w2.data.as_slice());
            out.push(b.ffn.d_b2.as_slice());
        }
        out.push(self.ln_f.d_gamma.as_slice());
        out.push(self.ln_f.d_beta.as_slice());
        out.push(self.d_lm_head_w.data.as_slice());
        out.push(self.d_lm_head_b.as_slice());
        out
    }

    pub fn all_grad_slices_mut(&mut self) -> Vec<&mut [f32]> {
        let mut out = Vec::new();
        out.push(self.embedding.d_wte.data.as_mut_slice());
        out.push(self.embedding.d_wpe.data.as_mut_slice());
        for b in &mut self.blocks {
            out.push(b.ln1.d_gamma.as_mut_slice());
            out.push(b.ln1.d_beta.as_mut_slice());
            out.push(b.attn.d_w_q.data.as_mut_slice());
            out.push(b.attn.d_b_q.as_mut_slice());
            out.push(b.attn.d_w_k.data.as_mut_slice());
            out.push(b.attn.d_b_k.as_mut_slice());
            out.push(b.attn.d_w_v.data.as_mut_slice());
            out.push(b.attn.d_b_v.as_mut_slice());
            out.push(b.attn.d_w_proj.data.as_mut_slice());
            out.push(b.attn.d_b_proj.as_mut_slice());
            out.push(b.ln2.d_gamma.as_mut_slice());
            out.push(b.ln2.d_beta.as_mut_slice());
            out.push(b.ffn.d_w1.data.as_mut_slice());
            out.push(b.ffn.d_b1.as_mut_slice());
            out.push(b.ffn.d_w2.data.as_mut_slice());
            out.push(b.ffn.d_b2.as_mut_slice());
        }
        out.push(self.ln_f.d_gamma.as_mut_slice());
        out.push(self.ln_f.d_beta.as_mut_slice());
        out.push(self.d_lm_head_w.data.as_mut_slice());
        out.push(self.d_lm_head_b.as_mut_slice());
        out
    }
}

impl GptModel {
    pub fn new(config: ModelConfig, vocab_size: usize) -> Self {
        config.validate().expect("Invalid ModelConfig");
        let mut rng = Rng::new(config.seed);

        let embedding =
            EmbeddingLayer::new(vocab_size, config.context_length, config.embed_dim, &mut rng);
        let blocks = (0..config.num_layers)
            .map(|_| {
                TransformerBlock::new(
                    config.embed_dim,
                    config.num_heads,
                    config.ffn_dim,
                    config.num_layers,
                    &mut rng,
                )
            })
            .collect();
        let ln_f = LayerNorm::new(config.embed_dim);
        let lm_head_w = Matrix::randn(config.embed_dim, vocab_size, 0.02, &mut rng);
        let lm_head_b = vec![0.0; vocab_size];

        Self {
            config,
            vocab_size,
            embedding,
            blocks,
            ln_f,
            lm_head_w,
            lm_head_b,
        }
    }

    /// Total number of trainable scalar parameters.
    pub fn param_count(&self) -> usize {
        self.all_param_slices().iter().map(|s| s.len()).sum()
    }

    pub fn all_param_slices(&self) -> Vec<&[f32]> {
        let mut out = Vec::new();
        out.push(self.embedding.wte.data.as_slice());
        out.push(self.embedding.wpe.data.as_slice());
        for b in &self.blocks {
            out.push(b.ln1.gamma.as_slice());
            out.push(b.ln1.beta.as_slice());
            out.push(b.attn.w_q.data.as_slice());
            out.push(b.attn.b_q.as_slice());
            out.push(b.attn.w_k.data.as_slice());
            out.push(b.attn.b_k.as_slice());
            out.push(b.attn.w_v.data.as_slice());
            out.push(b.attn.b_v.as_slice());
            out.push(b.attn.w_proj.data.as_slice());
            out.push(b.attn.b_proj.as_slice());
            out.push(b.ln2.gamma.as_slice());
            out.push(b.ln2.beta.as_slice());
            out.push(b.ffn.w1.data.as_slice());
            out.push(b.ffn.b1.as_slice());
            out.push(b.ffn.w2.data.as_slice());
            out.push(b.ffn.b2.as_slice());
        }
        out.push(self.ln_f.gamma.as_slice());
        out.push(self.ln_f.beta.as_slice());
        out.push(self.lm_head_w.data.as_slice());
        out.push(self.lm_head_b.as_slice());
        out
    }

    pub fn all_param_slices_mut(&mut self) -> Vec<&mut [f32]> {
        let mut out = Vec::new();
        out.push(self.embedding.wte.data.as_mut_slice());
        out.push(self.embedding.wpe.data.as_mut_slice());
        for b in &mut self.blocks {
            out.push(b.ln1.gamma.as_mut_slice());
            out.push(b.ln1.beta.as_mut_slice());
            out.push(b.attn.w_q.data.as_mut_slice());
            out.push(b.attn.b_q.as_mut_slice());
            out.push(b.attn.w_k.data.as_mut_slice());
            out.push(b.attn.b_k.as_mut_slice());
            out.push(b.attn.w_v.data.as_mut_slice());
            out.push(b.attn.b_v.as_mut_slice());
            out.push(b.attn.w_proj.data.as_mut_slice());
            out.push(b.attn.b_proj.as_mut_slice());
            out.push(b.ln2.gamma.as_mut_slice());
            out.push(b.ln2.beta.as_mut_slice());
            out.push(b.ffn.w1.data.as_mut_slice());
            out.push(b.ffn.b1.as_mut_slice());
            out.push(b.ffn.w2.data.as_mut_slice());
            out.push(b.ffn.b2.as_mut_slice());
        }
        out.push(self.ln_f.gamma.as_mut_slice());
        out.push(self.ln_f.beta.as_mut_slice());
        out.push(self.lm_head_w.data.as_mut_slice());
        out.push(self.lm_head_b.as_mut_slice());
        out
    }

    /// Forward pass returning logits `[batch_size * seq_len, vocab_size]` and activation cache.
    pub fn forward(&self, tokens: &[usize], batch_size: usize, seq_len: usize) -> (Matrix, ForwardCache) {
        let mut x = self.embedding.forward(tokens, batch_size, seq_len);
        let mut block_caches = Vec::with_capacity(self.blocks.len());

        for block in &self.blocks {
            let (next_x, b_cache) = block.forward(&x, batch_size, seq_len);
            x = next_x;
            block_caches.push(b_cache);
        }

        let (ln_f_out, ln_f_x_hat, _, ln_f_inv_stds) =
            layer_norm_forward(&x, &self.ln_f.gamma, &self.ln_f.beta, LAYER_NORM_EPS);

        let mut logits = ln_f_out.matmul(&self.lm_head_w);
        logits.add_bias_in_place(&self.lm_head_b);

        let cache = ForwardCache {
            tokens: tokens.to_vec(),
            batch_size,
            seq_len,
            block_caches,
            ln_f_x_hat,
            ln_f_inv_stds,
            ln_f_out,
        };
        (logits, cache)
    }

    /// Full backward pass accumulating gradients into `grads`.
    pub fn backward(&self, d_logits: &Matrix, cache: &ForwardCache, grads: &mut GptGrads) {
        // 1. LM head backward
        d_logits.sum_rows_add_into(&mut grads.d_lm_head_b);
        cache
            .ln_f_out
            .matmul_at_b_add_into(d_logits, &mut grads.d_lm_head_w);
        let d_ln_f_out = d_logits.matmul_a_bt(&self.lm_head_w);

        // 2. Final LayerNorm backward
        let mut d_x = layer_norm_backward(
            &d_ln_f_out,
            &cache.ln_f_x_hat,
            &cache.ln_f_inv_stds,
            &self.ln_f.gamma,
            &mut grads.ln_f.d_gamma,
            &mut grads.ln_f.d_beta,
        );

        // 3. Transformer blocks in reverse order
        for idx in (0..self.blocks.len()).rev() {
            d_x = self.blocks[idx].backward(
                &d_x,
                &cache.block_caches[idx],
                &mut grads.blocks[idx],
            );
        }

        // 4. Embeddings backward
        self.embedding.backward(
            &d_x,
            &cache.tokens,
            cache.batch_size,
            cache.seq_len,
            &mut grads.embedding,
        );
    }
}
