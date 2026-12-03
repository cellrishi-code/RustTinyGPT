use crate::matrix::{softmax_in_place, Matrix};
use crate::random::Rng;

/// Multi-head causal self-attention layer.
#[derive(Debug, Clone)]
pub struct CausalSelfAttention {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub w_q: Matrix,
    pub b_q: Vec<f32>,
    pub w_k: Matrix,
    pub b_k: Vec<f32>,
    pub w_v: Matrix,
    pub b_v: Vec<f32>,
    pub w_proj: Matrix,
    pub b_proj: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct AttentionCache {
    pub input: Matrix,
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub attn_probs: Vec<f32>, // [batch_size * num_heads * seq_len * seq_len]
    pub attn_out: Matrix,     // [batch_size * seq_len, embed_dim]
    pub batch_size: usize,
    pub seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct AttentionGrads {
    pub d_w_q: Matrix,
    pub d_b_q: Vec<f32>,
    pub d_w_k: Matrix,
    pub d_b_k: Vec<f32>,
    pub d_w_v: Matrix,
    pub d_b_v: Vec<f32>,
    pub d_w_proj: Matrix,
    pub d_b_proj: Vec<f32>,
}

impl AttentionGrads {
    pub fn zeros(embed_dim: usize) -> Self {
        Self {
            d_w_q: Matrix::zeros(embed_dim, embed_dim),
            d_b_q: vec![0.0; embed_dim],
            d_w_k: Matrix::zeros(embed_dim, embed_dim),
            d_b_k: vec![0.0; embed_dim],
            d_w_v: Matrix::zeros(embed_dim, embed_dim),
            d_b_v: vec![0.0; embed_dim],
            d_w_proj: Matrix::zeros(embed_dim, embed_dim),
            d_b_proj: vec![0.0; embed_dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.d_w_q.zero_grad();
        self.d_b_q.fill(0.0);
        self.d_w_k.zero_grad();
        self.d_b_k.fill(0.0);
        self.d_w_v.zero_grad();
        self.d_b_v.fill(0.0);
        self.d_w_proj.zero_grad();
        self.d_b_proj.fill(0.0);
    }
}

impl CausalSelfAttention {
    pub fn new(embed_dim: usize, num_heads: usize, num_layers: usize, rng: &mut Rng) -> Self {
        assert_eq!(embed_dim % num_heads, 0);
        let head_dim = embed_dim / num_heads;
        let proj_std = 0.02 / ((2 * num_layers) as f32).sqrt();

        Self {
            embed_dim,
            num_heads,
            head_dim,
            w_q: Matrix::randn(embed_dim, embed_dim, 0.02, rng),
            b_q: vec![0.0; embed_dim],
            w_k: Matrix::randn(embed_dim, embed_dim, 0.02, rng),
            b_k: vec![0.0; embed_dim],
            w_v: Matrix::randn(embed_dim, embed_dim, 0.02, rng),
            b_v: vec![0.0; embed_dim],
            w_proj: Matrix::randn(embed_dim, embed_dim, proj_std, rng),
            b_proj: vec![0.0; embed_dim],
        }
    }

    /// Forward pass with causal masking so token `i` attends only to positions `0..=i`.
    pub fn forward(&self, x: &Matrix, batch_size: usize, seq_len: usize) -> (Matrix, AttentionCache) {
        assert_eq!(x.rows, batch_size * seq_len);
        assert_eq!(x.cols, self.embed_dim);

        let mut q = x.matmul(&self.w_q);
        q.add_bias_in_place(&self.b_q);
        let mut k = x.matmul(&self.w_k);
        k.add_bias_in_place(&self.b_k);
        let mut v = x.matmul(&self.w_v);
        v.add_bias_in_place(&self.b_v);

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut attn_probs = vec![0.0f32; batch_size * self.num_heads * seq_len * seq_len];
        let mut attn_out = Matrix::zeros(batch_size * seq_len, self.embed_dim);

        for b in 0..batch_size {
            for h in 0..self.num_heads {
                let h_offset = h * self.head_dim;
                let bh_prob_base = (b * self.num_heads + h) * seq_len * seq_len;

                for i in 0..seq_len {
                    let q_row = &q.row(b * seq_len + i)[h_offset..h_offset + self.head_dim];
                    let prob_row = &mut attn_probs
                        [bh_prob_base + i * seq_len..bh_prob_base + (i + 1) * seq_len];

                    // Compute scaled dot products only up to j <= i (causal mask)
                    for j in 0..=i {
                        let k_row = &k.row(b * seq_len + j)[h_offset..h_offset + self.head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..self.head_dim {
                            dot += q_row[d] * k_row[d];
                        }
                        prob_row[j] = dot * scale;
                    }

                    // Softmax over valid causal prefix [0..=i]; future entries remain 0.0
                    softmax_in_place(&mut prob_row[0..=i]);

                    let out_row =
                        &mut attn_out.row_mut(b * seq_len + i)[h_offset..h_offset + self.head_dim];
                    for j in 0..=i {
                        let p = prob_row[j];
                        let v_row = &v.row(b * seq_len + j)[h_offset..h_offset + self.head_dim];
                        for d in 0..self.head_dim {
                            out_row[d] += p * v_row[d];
                        }
                    }
                }
            }
        }

        let mut out = attn_out.matmul(&self.w_proj);
        out.add_bias_in_place(&self.b_proj);

        let cache = AttentionCache {
            input: x.clone(),
            q,
            k,
            v,
            attn_probs,
            attn_out,
            batch_size,
            seq_len,
        };
        (out, cache)
    }

    /// Manual backpropagation through output projection, multi-head causal attention, and Q/K/V projections.
    pub fn backward(
        &self,
        d_out: &Matrix,
        cache: &AttentionCache,
        grads: &mut AttentionGrads,
    ) -> Matrix {
        let batch_size = cache.batch_size;
        let seq_len = cache.seq_len;
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        // 1. Output projection backward: out = attn_out * w_proj + b_proj
        d_out.sum_rows_add_into(&mut grads.d_b_proj);
        cache.attn_out.matmul_at_b_add_into(d_out, &mut grads.d_w_proj);
        let d_attn_out = d_out.matmul_a_bt(&self.w_proj);

        // 2. Multi-head causal self-attention backward
        let mut d_q = Matrix::zeros(batch_size * seq_len, self.embed_dim);
        let mut d_k = Matrix::zeros(batch_size * seq_len, self.embed_dim);
        let mut d_v = Matrix::zeros(batch_size * seq_len, self.embed_dim);

        let mut d_p = vec![0.0f32; seq_len];

        for b in 0..batch_size {
            for h in 0..self.num_heads {
                let h_offset = h * self.head_dim;
                let bh_prob_base = (b * self.num_heads + h) * seq_len * seq_len;

                for i in 0..seq_len {
                    let prob_row =
                        &cache.attn_probs[bh_prob_base + i * seq_len..bh_prob_base + (i + 1) * seq_len];
                    let d_out_row =
                        &d_attn_out.row(b * seq_len + i)[h_offset..h_offset + self.head_dim];

                    // dP[j] = dot(d_out[i], V[j]), dV[j] += P[i,j] * d_out[i]
                    let mut p_dp_dot = 0.0f32;
                    for j in 0..=i {
                        let p = prob_row[j];
                        let v_row =
                            &cache.v.row(b * seq_len + j)[h_offset..h_offset + self.head_dim];
                        let dv_row =
                            &mut d_v.row_mut(b * seq_len + j)[h_offset..h_offset + self.head_dim];
                        let mut dp = 0.0f32;
                        for d in 0..self.head_dim {
                            dp += d_out_row[d] * v_row[d];
                            dv_row[d] += p * d_out_row[d];
                        }
                        d_p[j] = dp;
                        p_dp_dot += p * dp;
                    }

                    // Softmax backward -> dScore[i, j] = P[i, j] * (dP[j] - sum_m P[i,m] * dP[m])
                    let q_row = &cache.q.row(b * seq_len + i)[h_offset..h_offset + self.head_dim];
                    let mut d_q_accum = vec![0.0f32; self.head_dim];

                    for j in 0..=i {
                        let d_score = prob_row[j] * (d_p[j] - p_dp_dot) * scale;
                        let k_row =
                            &cache.k.row(b * seq_len + j)[h_offset..h_offset + self.head_dim];
                        let dk_row =
                            &mut d_k.row_mut(b * seq_len + j)[h_offset..h_offset + self.head_dim];
                        for d in 0..self.head_dim {
                            d_q_accum[d] += d_score * k_row[d];
                            dk_row[d] += d_score * q_row[d];
                        }
                    }

                    let dq_row =
                        &mut d_q.row_mut(b * seq_len + i)[h_offset..h_offset + self.head_dim];
                    for d in 0..self.head_dim {
                        dq_row[d] += d_q_accum[d];
                    }
                }
            }
        }

        // 3. Q, K, V linear projections backward
        d_q.sum_rows_add_into(&mut grads.d_b_q);
        cache.input.matmul_at_b_add_into(&d_q, &mut grads.d_w_q);

        d_k.sum_rows_add_into(&mut grads.d_b_k);
        cache.input.matmul_at_b_add_into(&d_k, &mut grads.d_w_k);

        d_v.sum_rows_add_into(&mut grads.d_b_v);
        cache.input.matmul_at_b_add_into(&d_v, &mut grads.d_w_v);

        let mut d_x = d_q.matmul_a_bt(&self.w_q);
        d_x.add_assign(&d_k.matmul_a_bt(&self.w_k));
        d_x.add_assign(&d_v.matmul_a_bt(&self.w_v));
        d_x
    }
}
