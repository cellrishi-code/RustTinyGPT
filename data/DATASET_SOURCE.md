# Dataset Source and Attribution

- **Dataset Name**: Tiny Shakespeare
- **Original Repository**: https://github.com/karpathy/char-rnn
- **Direct Raw File URL**: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- **Author / Maintainer**: Andrej Karpathy (compiled from works of William Shakespeare)
- **Dataset Size**: 1,115,394 bytes (40,000 lines, 65 unique characters)
- **License**:
  - The underlying text consists of works by William Shakespeare, which are in the **Public Domain**.
  - The `karpathy/char-rnn` repository packaging this file is distributed under the **MIT License**.
- **Train / Validation Split**:
  - `tinyshakespeare_input.txt`: Unmodified raw file downloaded from the URL above.
  - `train.txt`: First 90% of the corpus (1,003,855 bytes).
  - `val.txt`: Remaining 10% of the corpus (111,539 bytes).
  - Note: `rust-tiny-gpt` also supports passing a single raw text file and splitting it deterministically in Rust when a separate validation file is not provided.
