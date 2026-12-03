use crate::matrix::{softmax_in_place, Matrix};

/// Computes mean cross-entropy loss across `[N, vocab_size]` logits and returns `(loss, d_logits)`.
/// Uses log-sum-exp stabilization for exact numerical stability.
pub fn cross_entropy_loss_and_grad(logits: &Matrix, targets: &[usize]) -> (f32, Matrix) {
    let n = logits.rows;
    let v = logits.cols;
    assert_eq!(n, targets.len(), "Target count must match logit rows");
    assert!(n > 0 && v > 0);

    let inv_n = 1.0 / (n as f32);
    let mut total_loss = 0.0f32;
    let mut d_logits = Matrix::zeros(n, v);

    for r in 0..n {
        let target = targets[r];
        assert!(target < v, "Target ID {} out of bounds for vocab {}", target, v);

        let row = logits.row(r);
        let mut max_val = f32::NEG_INFINITY;
        for &x in row {
            if x > max_val {
                max_val = x;
            }
        }

        let d_row = d_logits.row_mut(r);
        let mut sum_exp = 0.0f32;
        for c in 0..v {
            let e = (row[c] - max_val).exp();
            d_row[c] = e;
            sum_exp += e;
        }

        let log_sum_exp = sum_exp.ln();
        let target_log_prob = (row[target] - max_val) - log_sum_exp;
        total_loss -= target_log_prob;

        let inv_sum = 1.0 / sum_exp;
        for c in 0..v {
            let prob = d_row[c] * inv_sum;
            let indicator = if c == target { 1.0 } else { 0.0 };
            d_row[c] = (prob - indicator) * inv_n;
        }
    }

    (total_loss * inv_n, d_logits)
}

/// Forward-only mean cross-entropy loss (for validation evaluation without allocating `d_logits`).
pub fn cross_entropy_loss_eval(logits: &Matrix, targets: &[usize]) -> f32 {
    let n = logits.rows;
    let v = logits.cols;
    assert_eq!(n, targets.len());
    let mut probs = vec![0.0f32; v];
    let mut total_loss = 0.0f32;

    for r in 0..n {
        let target = targets[r];
        probs.copy_from_slice(logits.row(r));
        softmax_in_place(&mut probs);
        total_loss -= probs[target].max(1e-12).ln();
    }
    total_loss / (n as f32)
}
