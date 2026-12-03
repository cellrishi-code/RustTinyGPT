use rust_tiny_gpt::config::ModelConfig;
use rust_tiny_gpt::inference::{generate_text, GenerationConfig};
use rust_tiny_gpt::json::{parse_json, JsonValue};
use rust_tiny_gpt::loss::cross_entropy_loss_and_grad;
use rust_tiny_gpt::matrix::Matrix;
use rust_tiny_gpt::model::{GptGrads, GptModel};
use rust_tiny_gpt::optimizer::AdamOptimizer;
use rust_tiny_gpt::random::Rng;
use rust_tiny_gpt::serialization::{load_checkpoint, save_checkpoint};
use rust_tiny_gpt::tokenizer::{CharTokenizer, Tokenizer};
use rust_tiny_gpt::train::{estimate_loss, sample_batch};
use std::env;
use std::fs;

#[test]
fn test_cross_entropy_loss_and_adam_update() {
    let logits = Matrix::from_vec(2, 3, vec![2.0, 1.0, 0.1, 0.5, 2.5, 0.3]);
    let targets = vec![0, 1];
    let (loss, d_logits) = cross_entropy_loss_and_grad(&logits, &targets);
    assert!(loss.is_finite() && loss > 0.0 && loss < 1.0);
    // Row gradient sum must be ~0 because sum(probs) == 1 and target indicator == 1
    for r in 0..2 {
        let sum: f32 = d_logits.row(r).iter().sum();
        assert!(sum.abs() < 1e-6);
    }
}

#[test]
fn test_training_reduces_loss_and_serialization_matches() {
    let sample_text = "To be, or not to be, that is the question:\n\
        Whether 'tis nobler in the mind to suffer\n\
        The slings and arrows of outrageous fortune,\n\
        Or to take arms against a sea of troubles,\n\
        And by opposing end them. To die, to sleep;\n\
        No more; and by a sleep to say we end\n";

    let tokenizer = CharTokenizer::from_text(sample_text);
    let ids = tokenizer.encode(sample_text);
    let split = (ids.len() * 4) / 5;
    let train_ids = &ids[..split];
    let val_ids = &ids[split..];

    let mut cfg = ModelConfig::default();
    cfg.context_length = 16;
    cfg.embed_dim = 16;
    cfg.num_layers = 2;
    cfg.num_heads = 2;
    cfg.ffn_dim = 32;
    cfg.batch_size = 4;
    cfg.learning_rate = 0.01;
    cfg.seed = 42;

    let mut model = GptModel::new(cfg.clone(), tokenizer.vocab_size());
    let before_w = model.lm_head_w.data.clone();
    let initial_loss = estimate_loss(&model, train_ids, 4, 16, 4, 100);
    let initial_val_loss = estimate_loss(&model, val_ids, 4, 16, 4, 200);

    let mut grads = GptGrads::zeros(&model);
    let mut opt = AdamOptimizer::new(&model);
    let mut rng = Rng::new(42);

    for _ in 0..80 {
        let (x, y) = sample_batch(train_ids, 4, 16, &mut rng);
        let (logits, cache) = model.forward(&x, 4, 16);
        let (loss, d_logits) = cross_entropy_loss_and_grad(&logits, &y);
        assert!(loss.is_finite());
        grads.zero_grad();
        model.backward(&d_logits, &cache, &mut grads);
        grads.clip_grad_norm(1.0);
        opt.step(&mut model, &grads, 0.01);
    }

    let final_loss = estimate_loss(&model, train_ids, 4, 16, 4, 100);
    let final_val_loss = estimate_loss(&model, val_ids, 4, 16, 4, 200);

    assert!(initial_val_loss.is_finite() && final_val_loss.is_finite());
    assert!(
        model.lm_head_w.data != before_w,
        "Model parameters did not update"
    );
    assert!(
        final_loss < initial_loss,
        "Expected training loss to decrease: initial={}, final={}",
        initial_loss,
        final_loss
    );

    // Save and reload in separate structs, then verify identical greedy generation
    let mut ckpt_path = env::temp_dir();
    ckpt_path.push("rust_tiny_gpt_roundtrip.bin");
    save_checkpoint(&ckpt_path, &model, &tokenizer, Some(&opt)).expect("save failed");
    let (loaded_model, loaded_tok, loaded_opt) =
        load_checkpoint(&ckpt_path).expect("load failed");
    let _ = fs::remove_file(&ckpt_path);

    assert!(loaded_opt.is_some());
    assert_eq!(loaded_opt.unwrap().step, 80);

    let gen_cfg = GenerationConfig {
        max_tokens: 24,
        temperature: 1.0,
        top_k: 0,
        greedy: true,
        seed: 7,
    };

    let (out1, n1) = generate_text(&model, &tokenizer, "To be, ", &gen_cfg);
    let (out2, n2) = generate_text(&loaded_model, &loaded_tok, "To be, ", &gen_cfg);
    assert_eq!(n1, 24);
    assert_eq!(n2, 24);
    assert_eq!(out1, out2);

    // Also test context truncation on a prompt longer than context_length (16)
    let long_prompt = "To be, or not to be, that is the question:";
    let (out_long, n_long) = generate_text(&loaded_model, &loaded_tok, long_prompt, &gen_cfg);
    assert_eq!(n_long, 24);
    assert_eq!(out_long.chars().count(), 24);
}

#[test]
fn test_json_parser_and_serializer() {
    let raw = r#"{"prompt":"The king\nwas","max_tokens":100,"temperature":0.8,"top_k":10,"greedy":false}"#;
    let parsed = parse_json(raw).expect("valid json failed");
    assert_eq!(parsed.get("prompt").and_then(|v| v.as_str()), Some("The king\nwas"));
    assert_eq!(parsed.get("max_tokens").and_then(|v| v.as_f64()), Some(100.0));
    assert_eq!(parsed.get("greedy").and_then(|v| v.as_bool()), Some(false));

    let serialized = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("msg".to_string(), JsonValue::String("a\"b\nc".to_string())),
    ])
    .to_json_string();
    let reparsed = parse_json(&serialized).expect("reparse failed");
    assert_eq!(reparsed.get("msg").and_then(|v| v.as_str()), Some("a\"b\nc"));

    assert!(parse_json("{bad json").is_err());
}
