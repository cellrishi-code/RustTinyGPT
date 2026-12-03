use crate::attention::{AttentionCache, AttentionGrads, CausalSelfAttention};
use crate::matrix::{
    gelu, gelu_backward, layer_norm_backward, layer_norm_forward, Matrix,
};
use crate::random::Rng;

pub const LAYER_NORM_EPS: f32 = 1e-5;

/// Learnable scale (gamma) and shift (beta) parameters for LayerNorm.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LayerNormGrads {
    pub d_gamma: Vec<f32>,
    pub d_beta: Vec<f32>,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
        }
    }
}

impl LayerNormGrads {
    pub fn zeros(dim: usize) -> Self {
        Self {
            d_gamma: vec![0.0; dim],
            d_beta: vec![0.0; dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.d_gamma.fill(0.0);
        self.d_beta.fill(0.0);
    }
}

/// Two-layer position-wise feed-forward network with GELU activation.
#[derive(Debug, Clone)]
pub struct FeedForward {
    pub w1: Matrix, // [embed_dim, ffn_dim]
    pub b1: Vec<f32>,
    pub w2: Matrix, // [ffn_dim, embed_dim]
    pub b2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct FeedForwardGrads {
    pub d_w1: Matrix,
    pub d_b1: Vec<f32>,
    pub d_w2: Matrix,
    pub d_b2: Vec<f32>,
}

impl FeedForward {
    pub fn new(embed_dim: usize, ffn_dim: usize, num_layers: usize, rng: &mut Rng) -> Self {
        let proj_std = 0.02 / ((2 * num_layers) as f32).sqrt();
        Self {
            w1: Matrix::randn(embed_dim, ffn_dim, 0.02, rng),
            b1: vec![0.0; ffn_dim],
            w2: Matrix::randn(ffn_dim, embed_dim, proj_std, rng),
            b2: vec![0.0; embed_dim],
        }
    }
}

impl FeedForwardGrads {
    pub fn zeros(embed_dim: usize, ffn_dim: usize) -> Self {
        Self {
            d_w1: Matrix::zeros(embed_dim, ffn_dim),
            d_b1: vec![0.0; ffn_dim],
            d_w2: Matrix::zeros(ffn_dim, embed_dim),
            d_b2: vec![0.0; embed_dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.d_w1.zero_grad();
        self.d_b1.fill(0.0);
        self.d_w2.zero_grad();
        self.d_b2.fill(0.0);
    }
}

/// Pre-LN GPT Transformer block:
/// `x -> x + Attn(LN1(x)) -> y + FFN(LN2(y))`.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub ln1: LayerNorm,
    pub attn: CausalSelfAttention,
    pub ln2: LayerNorm,
    pub ffn: FeedForward,
}

#[derive(Debug, Clone)]
pub struct BlockCache {
    pub ln1_x_hat: Matrix,
    pub ln1_inv_stds: Vec<f32>,
    pub attn_cache: AttentionCache,
    pub ln2_x_hat: Matrix,
    pub ln2_inv_stds: Vec<f32>,
    pub ln2_out: Matrix,
    pub ffn_pre_act: Matrix,
    pub ffn_act: Matrix,
}

#[derive(Debug, Clone)]
pub struct BlockGrads {
    pub ln1: LayerNormGrads,
    pub attn: AttentionGrads,
    pub ln2: LayerNormGrads,
    pub ffn: FeedForwardGrads,
}

impl BlockGrads {
    pub fn zeros(embed_dim: usize, ffn_dim: usize) -> Self {
        Self {
            ln1: LayerNormGrads::zeros(embed_dim),
            attn: AttentionGrads::zeros(embed_dim),
            ln2: LayerNormGrads::zeros(embed_dim),
            ffn: FeedForwardGrads::zeros(embed_dim, ffn_dim),
        }
    }

    pub fn zero_grad(&mut self) {
        self.ln1.zero_grad();
        self.attn.zero_grad();
        self.ln2.zero_grad();
        self.ffn.zero_grad();
    }
}

impl TransformerBlock {
    pub fn new(
        embed_dim: usize,
        num_heads: usize,
        ffn_dim: usize,
        num_layers: usize,
        rng: &mut Rng,
    ) -> Self {
        Self {
            ln1: LayerNorm::new(embed_dim),
            attn: CausalSelfAttention::new(embed_dim, num_heads, num_layers, rng),
            ln2: LayerNorm::new(embed_dim),
            ffn: FeedForward::new(embed_dim, ffn_dim, num_layers, rng),
        }
    }

    pub fn forward(
        &self,
        x: &Matrix,
        batch_size: usize,
        seq_len: usize,
    ) -> (Matrix, BlockCache) {
        let (ln1_out, ln1_x_hat, _, ln1_inv_stds) =
            layer_norm_forward(x, &self.ln1.gamma, &self.ln1.beta, LAYER_NORM_EPS);
        let (attn_out, attn_cache) = self.attn.forward(&ln1_out, batch_size, seq_len);

        let res1 = x.add(&attn_out);

        let (ln2_out, ln2_x_hat, _, ln2_inv_stds) =
            layer_norm_forward(&res1, &self.ln2.gamma, &self.ln2.beta, LAYER_NORM_EPS);

        let mut ffn_pre_act = ln2_out.matmul(&self.ffn.w1);
        ffn_pre_act.add_bias_in_place(&self.ffn.b1);

        let mut ffn_act = Matrix::zeros(ffn_pre_act.rows, ffn_pre_act.cols);
        for (dst, &src) in ffn_act.data.iter_mut().zip(ffn_pre_act.data.iter()) {
            *dst = gelu(src);
        }

        let mut ffn_out = ffn_act.matmul(&self.ffn.w2);
        ffn_out.add_bias_in_place(&self.ffn.b2);

        let out = res1.add(&ffn_out);

        let cache = BlockCache {
            ln1_x_hat,
            ln1_inv_stds,
            attn_cache,
            ln2_x_hat,
            ln2_inv_stds,
            ln2_out,
            ffn_pre_act,
            ffn_act,
        };
        (out, cache)
    }

    pub fn backward(
        &self,
        d_out: &Matrix,
        cache: &BlockCache,
        grads: &mut BlockGrads,
    ) -> Matrix {
        // Residual 2: out = res1 + ffn_out
        d_out.sum_rows_add_into(&mut grads.ffn.d_b2);
        cache.ffn_act.matmul_at_b_add_into(d_out, &mut grads.ffn.d_w2);
        let d_ffn_act = d_out.matmul_a_bt(&self.ffn.w2);

        let mut d_ffn_pre = Matrix::zeros(d_ffn_act.rows, d_ffn_act.cols);
        for i in 0..d_ffn_act.data.len() {
            d_ffn_pre.data[i] = d_ffn_act.data[i] * gelu_backward(cache.ffn_pre_act.data[i]);
        }

        d_ffn_pre.sum_rows_add_into(&mut grads.ffn.d_b1);
        cache
            .ln2_out
            .matmul_at_b_add_into(&d_ffn_pre, &mut grads.ffn.d_w1);
        let d_ln2_out = d_ffn_pre.matmul_a_bt(&self.ffn.w1);

        let d_ln2_in = layer_norm_backward(
            &d_ln2_out,
            &cache.ln2_x_hat,
            &cache.ln2_inv_stds,
            &self.ln2.gamma,
            &mut grads.ln2.d_gamma,
            &mut grads.ln2.d_beta,
        );

        let mut d_res1 = d_out.clone();
        d_res1.add_assign(&d_ln2_in);

        // Residual 1: res1 = x + attn_out
        let d_ln1_out = self
            .attn
            .backward(&d_res1, &cache.attn_cache, &mut grads.attn);
        let d_ln1_in = layer_norm_backward(
            &d_ln1_out,
            &cache.ln1_x_hat,
            &cache.ln1_inv_stds,
            &self.ln1.gamma,
            &mut grads.ln1.d_gamma,
            &mut grads.ln1.d_beta,
        );

        let mut d_x = d_res1;
        d_x.add_assign(&d_ln1_in);
        d_x
    }
}
