use rust_tiny_gpt::attention::CausalSelfAttention;
use rust_tiny_gpt::config::ModelConfig;
use rust_tiny_gpt::matrix::Matrix;
use rust_tiny_gpt::model::GptModel;
use rust_tiny_gpt::random::Rng;

#[test]
fn test_attention_causal_mask_zero_future_probs() {
    let mut rng = Rng::new(7);
    let attn = CausalSelfAttention::new(16, 2, 1, &mut rng);
    let seq_len = 5;
    let x = Matrix::randn(seq_len, 16, 0.5, &mut rng);
    let (out, cache) = attn.forward(&x, 1, seq_len);

    assert_eq!(out.rows, seq_len);
    assert_eq!(out.cols, 16);

    for h in 0..2 {
        let base = h * seq_len * seq_len;
        for i in 0..seq_len {
            let mut row_sum = 0.0f32;
            for j in 0..seq_len {
                let p = cache.attn_probs[base + i * seq_len + j];
                if j > i {
                    assert_eq!(p, 0.0, "Future attention prob [{}, {}] must be 0", i, j);
                } else {
                    assert!(p >= 0.0 && p.is_finite());
                    row_sum += p;
                }
            }
            assert!((row_sum - 1.0).abs() < 1e-5, "Row {} sum = {}", i, row_sum);
        }
    }
}

#[test]
fn test_model_causal_invariance() {
    // Changing future tokens must have zero effect on earlier positions' logits.
    let mut cfg = ModelConfig::default();
    cfg.context_length = 8;
    cfg.embed_dim = 16;
    cfg.num_layers = 2;
    cfg.num_heads = 2;
    cfg.ffn_dim = 32;
    cfg.seed = 123;

    let model = GptModel::new(cfg, 12);
    let tokens_a = vec![1, 4, 7, 2, 9, 3];
    let tokens_b = vec![1, 4, 7, 11, 5, 8]; // Diverges starting at index 3

    let (logits_a, _) = model.forward(&tokens_a, 1, 6);
    let (logits_b, _) = model.forward(&tokens_b, 1, 6);

    for pos in 0..3 {
        for v in 0..12 {
            let diff = (logits_a.get(pos, v) - logits_b.get(pos, v)).abs();
            assert!(
                diff < 1e-6,
                "Causal leak at pos {}, vocab {}: diff={}",
                pos,
                v,
                diff
            );
        }
    }

    // Position 3+ should differ
    let mut max_diff_future = 0.0f32;
    for v in 0..12 {
        max_diff_future = max_diff_future.max((logits_a.get(3, v) - logits_b.get(3, v)).abs());
    }
    assert!(max_diff_future > 1e-4, "Logits at pos 3 should differ");
}
