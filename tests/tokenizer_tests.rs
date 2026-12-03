use rust_tiny_gpt::tokenizer::{CharTokenizer, Tokenizer};
use std::env;
use std::fs;

#[test]
fn test_tokenizer_encode_decode_and_unknown() {
    let corpus = "Hello, Shakespeare!\nLine two.\tEnd.";
    let tok = CharTokenizer::from_text(corpus);

    let encoded = tok.encode("Hello,\nLine");
    assert_eq!(tok.decode(&encoded), "Hello,\nLine");

    // Unknown characters should map to UNK_TOKEN_ID without panicking
    let unknown_encoded = tok.encode("Hello @#");
    assert_eq!(unknown_encoded[6], tok.unk_id());
    assert_eq!(unknown_encoded[7], tok.unk_id());
    assert_eq!(
        tok.decode(&unknown_encoded),
        format!("Hello {}{}", CharTokenizer::UNK_REPLACEMENT, CharTokenizer::UNK_REPLACEMENT)
    );
}

#[test]
fn test_tokenizer_save_and_load() {
    let corpus = "First Citizen:\nBefore we proceed!\t'Tis well.";
    let tok = CharTokenizer::from_text(corpus);

    let mut path = env::temp_dir();
    path.push("rust_tiny_gpt_test_vocab.txt");

    tok.save(&path).expect("failed to save vocab");
    let loaded = CharTokenizer::load(&path).expect("failed to load vocab");
    let _ = fs::remove_file(&path);

    assert_eq!(tok.vocab_size(), loaded.vocab_size());
    assert_eq!(tok.encode(corpus), loaded.encode(corpus));
    assert_eq!(loaded.decode(&loaded.encode(corpus)), corpus);
}
