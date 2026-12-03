use rust_tiny_gpt::matrix::{
    gelu, gelu_backward, layer_norm_backward, layer_norm_forward, softmax, Matrix,
};

#[test]
fn test_matrix_multiply() {
    let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let c = a.matmul(&b);
    assert_eq!(c.rows, 2);
    assert_eq!(c.cols, 2);
    assert_eq!(c.data, vec![58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_matrix_transpose_and_variants() {
    let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let at = a.transpose();
    assert_eq!(at.rows, 3);
    assert_eq!(at.cols, 2);
    assert_eq!(at.data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    let b = Matrix::from_vec(2, 3, vec![2.0, 0.0, 1.0, 1.0, 3.0, 2.0]);
    let a_bt = a.matmul_a_bt(&b);
    let expected = a.matmul(&b.transpose());
    assert_eq!(a_bt.data, expected.data);

    let mut at_b = Matrix::zeros(3, 3);
    a.matmul_at_b_add_into(&b, &mut at_b);
    let expected_at_b = a.transpose().matmul(&b);
    assert_eq!(at_b.data, expected_at_b.data);
}

#[test]
fn test_softmax_stability_and_sum() {
    let probs = softmax(&[1000.0, 1001.0, 999.0]);
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
    assert!(probs.iter().all(|p| p.is_finite() && *p > 0.0));
    assert!(probs[1] > probs[0] && probs[0] > probs[2]);
}

#[test]
fn test_gelu_and_layer_norm_gradients() {
    // Numerical check for GELU derivative
    let eps = 1e-4f32;
    for &x in &[-1.5f32, -0.3, 0.0, 0.4, 1.8] {
        let num = (gelu(x + eps) - gelu(x - eps)) / (2.0 * eps);
        let ana = gelu_backward(x);
        assert!(
            (num - ana).abs() < 1e-3,
            "GELU grad mismatch at x={}: num={}, ana={}",
            x,
            num,
            ana
        );
    }

    // Numerical check for LayerNorm backward
    let x = Matrix::from_vec(2, 4, vec![0.5, -1.2, 0.3, 2.0, -0.7, 0.1, 1.1, -0.5]);
    let gamma = vec![1.2, 0.8, 1.5, 0.9];
    let beta = vec![0.1, -0.2, 0.05, 0.3];
    let upstream = Matrix::from_vec(2, 4, vec![0.3, -0.4, 0.7, -0.1, 0.2, 0.6, -0.3, 0.5]);

    let (_, x_hat, _, inv_stds) = layer_norm_forward(&x, &gamma, &beta, 1e-5);
    let mut d_gamma = vec![0.0; 4];
    let mut d_beta = vec![0.0; 4];
    let d_x = layer_norm_backward(&upstream, &x_hat, &inv_stds, &gamma, &mut d_gamma, &mut d_beta);

    let h = 1e-3f32;
    for r in 0..x.rows {
        for c in 0..x.cols {
            let mut x_plus = x.clone();
            x_plus.set(r, c, x.get(r, c) + h);
            let (out_p, _, _, _) = layer_norm_forward(&x_plus, &gamma, &beta, 1e-5);

            let mut x_minus = x.clone();
            x_minus.set(r, c, x.get(r, c) - h);
            let (out_m, _, _, _) = layer_norm_forward(&x_minus, &gamma, &beta, 1e-5);

            let mut loss_p = 0.0f32;
            let mut loss_m = 0.0f32;
            for idx in 0..out_p.data.len() {
                loss_p += out_p.data[idx] * upstream.data[idx];
                loss_m += out_m.data[idx] * upstream.data[idx];
            }
            let num = (loss_p - loss_m) / (2.0 * h);
            let ana = d_x.get(r, c);
            assert!(
                (num - ana).abs() < 5e-3,
                "LayerNorm d_x[{}, {}] mismatch: num={}, ana={}",
                r,
                c,
                num,
                ana
            );
        }
    }
}
