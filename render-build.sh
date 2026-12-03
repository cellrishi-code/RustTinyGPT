#!/usr/bin/env bash
set -euo pipefail

echo "==> Building RustTinyGPT"
cargo build --release

MODEL_PATH="checkpoints/rust_tiny_gpt.bin"

if [[ ! -s "$MODEL_PATH" ]]; then
  echo "==> No trained checkpoint found. Training the lightweight Shakespeare model..."
  ./target/release/rust-tiny-gpt train --lightweight
fi

if [[ ! -s "$MODEL_PATH" ]]; then
  echo "ERROR: Training did not produce $MODEL_PATH" >&2
  exit 1
fi

echo "==> Model checkpoint ready:"
ls -lh "$MODEL_PATH"
