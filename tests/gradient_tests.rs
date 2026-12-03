use rust_tiny_gpt::config::ModelConfig;
use rust_tiny_gpt::loss::cross_entropy_loss_and_grad;
use rust_tiny_gpt::model::{GptGrads, GptModel};

fn eval_loss(model: &GptModel, tokens: &[usize], targets: &[usize], batch_size: usize, seq_len: usize) -> f32 {
    let (logits, _) = model.forward(tokens, batch_size, seq_len);
    let (loss, _) = cross_entropy_loss_and_grad(&logits, targets);
    loss
}

#[test]
fn test_full_model_numerical_gradient_check() {
    let mut cfg = ModelConfig::default();
    cfg.context_length = 6;
    cfg.embed_dim = 8;
    cfg.num_layers = 2;
    cfg.num_heads = 2;
    cfg.ffn_dim = 16;
    cfg.seed = 99;

    let vocab_size = 7;
    let mut model = GptModel::new(cfg, vocab_size);

    let batch_size = 2;
    let seq_len = 4;
    let tokens = vec![1, 2, 3, 4, 5, 0, 6, 2];
    let targets = vec![2, 3, 4, 5, 0, 6, 2, 1];

    let (logits, cache) = model.forward(&tokens, batch_size, seq_len);
    let (loss, d_logits) = cross_entropy_loss_and_grad(&logits, &targets);
    assert!(loss.is_finite());

    let mut grads = GptGrads::zeros(&model);
    model.backward(&d_logits, &cache, &mut grads);

    // Ensure all analytic gradients are finite
    for slice in grads.all_grad_slices() {
        assert!(slice.iter().all(|g| g.is_finite()), "Found non-finite gradient");
    }

    // Check selected parameters from every tensor slice in the model
    let num_tensors = model.all_param_slices().len();
    let h = 2e-3f32;
    let mut checked = 0usize;

    for t_idx in 0..num_tensors {
        let len = model.all_param_slices()[t_idx].len();
        // Sample up to 3 indices per tensor (deterministic spread)
        let indices = if len <= 3 {
            (0..len).collect::<Vec<_>>()
        } else {
            vec![0, len / 2, len - 1]
        };

        for p_idx in indices {
            let ana_grad = grads.all_grad_slices()[t_idx][p_idx];
            let orig = model.all_param_slices()[t_idx][p_idx];

            model.all_param_slices_mut()[t_idx][p_idx] = orig + h;
            let loss_p = eval_loss(&model, &tokens, &targets, batch_size, seq_len);

            model.all_param_slices_mut()[t_idx][p_idx] = orig - h;
            let loss_m = eval_loss(&model, &tokens, &targets, batch_size, seq_len);

            model.all_param_slices_mut()[t_idx][p_idx] = orig;

            let num_grad = (loss_p - loss_m) / (2.0 * h);
            let abs_err = (ana_grad - num_grad).abs();
            let scale = ana_grad.abs().max(num_grad.abs()).max(1e-3);
            let rel_err = abs_err / scale;

            assert!(
                abs_err < 2e-3 || rel_err < 2e-2,
                "Grad mismatch at tensor {} idx {}: ana={}, num={}, abs_err={}, rel_err={}",
                t_idx,
                p_idx,
                ana_grad,
                num_grad,
                abs_err,
                rel_err
            );
            checked += 1;
        }
    }

    assert!(checked > 50, "Expected at least 50 parameters checked, got {}", checked);
}
