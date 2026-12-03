use crate::matrix::Matrix;
use crate::random::Rng;

/// Token and learned positional embedding tables.
#[derive(Debug, Clone)]
pub struct EmbeddingLayer {
    pub vocab_size: usize,
    pub context_length: usize,
    pub embed_dim: usize,
    pub wte: Matrix, // [vocab_size, embed_dim]
    pub wpe: Matrix, // [context_length, embed_dim]
}

#[derive(Debug, Clone)]
pub struct EmbeddingGrads {
    pub d_wte: Matrix,
    pub d_wpe: Matrix,
}

impl EmbeddingGrads {
    pub fn zeros(vocab_size: usize, context_length: usize, embed_dim: usize) -> Self {
        Self {
            d_wte: Matrix::zeros(vocab_size, embed_dim),
            d_wpe: Matrix::zeros(context_length, embed_dim),
        }
    }

    pub fn zero_grad(&mut self) {
        self.d_wte.zero_grad();
        self.d_wpe.zero_grad();
    }
}

impl EmbeddingLayer {
    pub fn new(vocab_size: usize, context_length: usize, embed_dim: usize, rng: &mut Rng) -> Self {
        Self {
            vocab_size,
            context_length,
            embed_dim,
            wte: Matrix::randn(vocab_size, embed_dim, 0.02, rng),
            wpe: Matrix::randn(context_length, embed_dim, 0.02, rng),
        }
    }

    /// Forward pass: maps `[batch_size * seq_len]` token IDs into `[batch_size * seq_len, embed_dim]`.
    pub fn forward(&self, tokens: &[usize], batch_size: usize, seq_len: usize) -> Matrix {
        assert_eq!(tokens.len(), batch_size * seq_len);
        assert!(
            seq_len <= self.context_length,
            "seq_len {} exceeds context_length {}",
            seq_len,
            self.context_length
        );

        let mut out = Matrix::zeros(batch_size * seq_len, self.embed_dim);
        for b in 0..batch_size {
            for t in 0..seq_len {
                let row_idx = b * seq_len + t;
                let tok_id = tokens[row_idx];
                assert!(
                    tok_id < self.vocab_size,
                    "Token ID {} out of bounds for vocab_size {}",
                    tok_id,
                    self.vocab_size
                );
                let tok_vec = self.wte.row(tok_id);
                let pos_vec = self.wpe.row(t);
                let out_row = out.row_mut(row_idx);
                for c in 0..self.embed_dim {
                    out_row[c] = tok_vec[c] + pos_vec[c];
                }
            }
        }
        out
    }

    /// Backward pass: scatters gradients from `[batch_size * seq_len, embed_dim]` into `d_wte` and `d_wpe`.
    pub fn backward(
        &self,
        d_out: &Matrix,
        tokens: &[usize],
        batch_size: usize,
        seq_len: usize,
        grads: &mut EmbeddingGrads,
    ) {
        assert_eq!(d_out.rows, batch_size * seq_len);
        assert_eq!(d_out.cols, self.embed_dim);
        assert_eq!(tokens.len(), batch_size * seq_len);

        for b in 0..batch_size {
            for t in 0..seq_len {
                let row_idx = b * seq_len + t;
                let tok_id = tokens[row_idx];
                let dy = d_out.row(row_idx);

                let d_tok = grads.d_wte.row_mut(tok_id);
                for c in 0..self.embed_dim {
                    d_tok[c] += dy[c];
                }

                let d_pos = grads.d_wpe.row_mut(t);
                for c in 0..self.embed_dim {
                    d_pos[c] += dy[c];
                }
            }
        }
    }
}
