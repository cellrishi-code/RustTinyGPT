<<<<<<< HEAD
# RustTinyGPT

**RustTinyGPT** is a complete, educational GPT-style autoregressive Transformer language model, training engine, inference engine, binary checkpoint serializer, HTTP server, and web UI implemented **entirely from scratch in pure Rust** using **zero external crates or dependencies**.

Every matrix multiplication, LayerNorm, GELU activation, multi-head causal self-attention mechanism, cross-entropy loss, manual backpropagation pass, Adam optimizer step, RNG, JSON parser, and HTTP/1.1 TCP server is written directly on top of the Rust standard library (`std`).

---

## 1. What RustTinyGPT Is

RustTinyGPT demonstrates every internal component of a modern Generative Pre-trained Transformer (GPT) without hiding the math behind automatic differentiation frameworks (`PyTorch`, `Burn`, `Candle`), linear algebra crates (`ndarray`, `nalgebra`), or web frameworks (`axum`, `tokio`, `serde`).

- **Zero external dependencies**: `Cargo.toml` contains an empty `[dependencies]` section.
- **Pure-Rust math**: Contiguous `Vec<f32>` row-major matrices with explicit forward and backward passes verified by numerical finite-difference gradient checking.
- **End-to-end runnable**: Downloads a real public corpus (Tiny Shakespeare), trains on CPU, saves weights to disk, runs CLI inference, and serves a dark-mode AI research playground UI.

---

## 2. How Autoregressive Language Models Work

An autoregressive language model defines the joint probability of a token sequence $x = (x_1, x_2, \dots, x_T)$ using the chain rule of probability:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

At every position $t$, the model predicts a probability distribution over the entire vocabulary for the **next** token $x_{t+1}$, conditioned strictly on the prefix $(x_1, \dots, x_t)$. Because it never looks ahead at $x_{t+1}, \dots, x_T$, the same network can both train in parallel across all positions in a sequence and generate new text one token at a time during inference.

---

## 3. What a Token Is

Neural networks operate on numbers, not raw text strings. A **tokenizer** maps text into integer token IDs in $\{0, 1, \dots, V - 1\}$, where $V$ is the vocabulary size.

RustTinyGPT starts with a **character-level tokenizer** (`CharTokenizer` implementing the `Tokenizer` trait in `src/tokenizer.rs`):
- ID `0` is reserved for `<unk>` (unknown characters encountered during inference).
- Every unique character in the training dataset receives a deterministic integer ID `1..=N` sorted by Unicode scalar value.
- On Tiny Shakespeare, this yields $V = 66$ tokens (`<unk>` plus 65 distinct characters: letters, punctuation, spaces, and newlines).
- Because the rest of the model depends only on the `Tokenizer` trait, a future Byte Pair Encoding (BPE) tokenizer can replace `CharTokenizer` cleanly.

---

## 4. How Next-Token Prediction Works

Given an input token sequence of length $T$ (up to `context_length`), e.g. `"First Citize"` $\rightarrow$ target `"irst Citizen"`:

1. At position $t$, the Transformer outputs logits $z_t \in \mathbb{R}^V$.
2. Applying the **softmax** function turns logits into probabilities:

$$p_{t, i} = \frac{\exp(z_{t, i} - m_t)}{\sum_{j=0}^{V-1} \exp(z_{t, j} - m_t)}, \quad m_t = \max_j z_{t, j}$$

Subtracting $m_t$ guarantees numerical stability so exponentials never overflow `f32`.
3. During training, **cross-entropy loss** penalizes low probability on the true next token $y_t$:

$$\mathcal{L} = -\frac{1}{N} \sum_{n=1}^{N} \log p_{n, y_n}$$

---

## 5. How Embeddings Work

Discrete token IDs have no geometric similarity by themselves. RustTinyGPT uses two learned lookup tables (`src/embedding.rs`):

- **Token Embedding (`wte`)**: shape $[V, d_{\text{model}}]$ — maps each token ID $x_t$ to a dense vector.
- **Positional Embedding (`wpe`)**: shape $[T_{\max}, d_{\text{model}}]$ — encodes the token's position $t \in \{0, \dots, T_{\max}-1\}$ because self-attention is otherwise permutation-equivariant.

For batch element $b$ and position $t$:

$$h^{(0)}_{b, t} = \text{wte}[x_{b, t}] + \text{wpe}[t]$$

---

## 6. How Causal Self-Attention Works

Self-attention (`src/attention.rs`) lets each token gather information from earlier tokens in the context window.

For input activations $X \in \mathbb{R}^{T \times d_{\text{model}}}$, learned linear projections produce Queries, Keys, and Values:

$$Q = X W_Q + b_Q, \quad K = X W_K + b_K, \quad V = X W_V + b_V$$

Each tensor is split across $H$ heads of dimension $d_h = d_{\text{model}} / H$. For head $h$, attention scores are scaled dot products with a **causal mask** $M$:

$$S_{i, j} = \begin{cases} \dfrac{Q_i \cdot K_j}{\sqrt{d_h}} & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$

$$A = \text{softmax}(S), \quad \text{Head}_h = A V$$

Setting future positions ($j > i$) to $-\infty$ forces $A_{i, j} = 0$ after softmax, ensuring token $i$ cannot inspect future tokens. All $H$ head outputs are concatenated and projected through $W_{\text{proj}}$.

---

## 7. What the Transformer Architecture Does

RustTinyGPT (`src/transformer.rs`, `src/model.rs`) stacks $L$ **Pre-LN Transformer blocks**, followed by a final LayerNorm and vocabulary projection:

For each block $\ell \in \{1, \dots, L\}$:

1. **Layer Normalization** normalizes each token vector across its feature dimension:

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \quad \text{LN}(x) = \gamma \odot \hat{x} + \beta$$

2. **Attention + Residual**: $r_1 = x + \text{CausalSelfAttention}(\text{LN}_1(x))$
3. **Feed-Forward Network + Residual**:

$$\text{FFN}(u) = \text{GELU}(u W_1 + b_1) W_2 + b_2, \quad x_{\text{next}} = r_1 + \text{FFN}(\text{LN}_2(r_1))$$

where **GELU** uses the GPT-2 tanh approximation:

$$\text{GELU}(x) = \frac{1}{2} x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

4. **Final Head**: $\text{logits} = \text{LN}_f(x^{(L)}) W_{\text{lm}} + b_{\text{lm}}$.

Default configuration (`config/model_config.txt`):
- `context_length = 64`
- `embed_dim = 64`
- `num_layers = 2`
- `num_heads = 2`
- `ffn_dim = 128`

---

## 8. How Backpropagation Works

RustTinyGPT computes exact analytic gradients manually via reverse-mode differentiation (`backward` methods across `loss.rs`, `model.rs`, `transformer.rs`, `attention.rs`, `embedding.rs`, and `matrix.rs`):

- **Cross-Entropy + Softmax**: $\dfrac{\partial \mathcal{L}}{\partial z_{n, c}} = \dfrac{p_{n, c} - \mathbf{1}_{c = y_n}}{N}$
- **Linear Layer** ($Y = X W + b$):
  - $\frac{\partial \mathcal{L}}{\partial W} += X^\top \frac{\partial \mathcal{L}}{\partial Y}$
  - $\frac{\partial \mathcal{L}}{\partial b} += \sum_{\text{rows}} \frac{\partial \mathcal{L}}{\partial Y}$
  - $\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top$
- **Residual Connections** ($y = x + f(x)$): gradient splits equally to both branches ($\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} + \frac{\partial \mathcal{L}}{\partial f(x)}$).
- **Attention Softmax Backward**: for each causal row $i$, $\text{dScore}_{i, j} = A_{i, j}(\text{dA}_{i, j} - \sum_{m \le i} A_{i, m}\text{dA}_{i, m}) / \sqrt{d_h}$.
- **LayerNorm & GELU**: exact closed-form derivatives verified against numerical finite differences in `tests/matrix_tests.rs` and `tests/gradient_tests.rs`.

Global L2 gradient clipping (`grad_clip = 1.0`) scales the gradient vector if $\|\nabla \theta\|_2 > c$.

---

## 9. How Adam Works

The Adam optimizer (`src/optimizer.rs`) maintains per-parameter exponential moving averages of the first moment (mean $m_t$) and second raw moment (uncentered variance $v_t$) with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_t = \theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

The learning rate $\eta_t$ uses linear warmup followed by cosine decay down to `min_learning_rate`.

---

## 10. How Training Works

The training pipeline (`src/train.rs`) runs deterministically from `seed`:

1. Loads `data/train.txt` and `data/val.txt` (or splits `train.txt` automatically if `val.txt` is missing).
2. Builds `CharTokenizer` on the training split and saves `checkpoints/vocab.txt`.
3. Encodes both splits into token ID vectors.
4. Samples random contiguous `(input, target)` batches of shape `[batch_size, context_length]`.
5. Executes forward propagation, cross-entropy loss, backward propagation (with optional gradient accumulation), gradient norm clipping, and Adam weight updates.
6. Periodically evaluates independent validation loss, prints metrics, appends CSV records to `logs/training.log`, and writes checkpoints to `checkpoints/`.

---

## 11. How Inference Works

Autoregressive generation (`src/inference.rs`):

1. Loads the saved model checkpoint and tokenizer (`src/serialization.rs`).
2. Encodes the user prompt into token IDs.
3. Loops up to `max_tokens` steps:
   - Truncates context to the trailing `context_length` tokens if longer.
   - Runs a forward pass and reads logits at the final position.
   - If `greedy` or `temperature <= 0`, selects $\arg\max z$.
   - Otherwise divides logits by `temperature`, keeps only the top-`k` logits (when `top_k > 0`), applies softmax, and samples from the categorical distribution.
   - Appends the new token ID to the context.
4. Decodes generated token IDs back into text.

---

## 12. How the Rust Backend Communicates with the Frontend

`src/server.rs` implements an HTTP/1.1 server directly over `std::net::TcpListener` and `std::net::TcpStream`, using a custom recursive-descent JSON parser/serializer (`src/json.rs`):

- `GET /` & static assets (`style.css`, `app.js`): serves the vanilla HTML/CSS/JS playground from `frontend/`.
- `GET /api/health`: returns server health and whether a trained model is loaded.
- `GET /api/model`: returns architecture metadata, parameter count, vocabulary size, dataset attribution, and latest loss metrics.
- `GET /api/training-log`: returns parsed training/validation loss history from `logs/training.log`.
- `POST /api/generate`: accepts `{ "prompt", "max_tokens", "temperature", "top_k", "greedy" }` and returns `{ "prompt", "generated_text", "generated_tokens" }`.

---

## 13. Dataset

- **Dataset**: Tiny Shakespeare (`karpathy/char-rnn`)
- **Source URL**: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- **License**: Underlying Shakespeare works are in the **Public Domain**; the `karpathy/char-rnn` repository packaging the corpus is **MIT Licensed**.
- See [data/DATASET_SOURCE.md](data/DATASET_SOURCE.md) for byte counts and split details.

---

## 14. How to Train the Model

Run full default training:

```bash
cargo run --release -- train
```

Fast lightweight CPU mode (for quick laptop experimentation):

```bash
cargo run --release -- train --lightweight
```

Custom overrides:

```bash
cargo run --release -- train --iters 2000 --batch-size 16 --lr 0.003 --grad-accum 2 --seed 42
```

Run CLI text generation with the saved model:

```bash
cargo run --release -- generate --prompt "The king was" --max-tokens 120 --temperature 0.8 --top-k 10
```

---

## 15. How to Start the Website

Start the Rust HTTP server (serves both the API and `frontend/`):

```bash
cargo run --release -- serve --addr 127.0.0.1:8080
```

Then open **http://127.0.0.1:8080** in your browser.

---

## 16. How to Change the Model Configuration

Edit `config/model_config.txt`:

- `context_length`: maximum attention window (e.g. `64` or `128`)
- `embed_dim`: hidden vector size (must be divisible by `num_heads`)
- `num_layers`: number of Transformer blocks
- `num_heads`: number of causal attention heads
- `ffn_dim`: feed-forward intermediate dimension (typically `2 * embed_dim` or `4 * embed_dim`)
- `batch_size`, `max_iters`, `learning_rate`, `min_learning_rate`, `grad_clip`, `seed`

---

## 17. Known Limitations

- **Model capacity**: With 2 layers, 64 embedding dimensions, and ~76K parameters trained on CPU, the model learns character patterns, speaker formatting, and archaic English style, but does not possess factual reasoning or long-range coherence.
- **Character-level tokenization**: Character tokens have shorter semantic span per context window than BPE subword tokens.
- **CPU-only `f32` loops**: Matrix multiplications use scalar Rust loops without SIMD intrinsics or GPU acceleration; keeping `context_length <= 128` and `embed_dim <= 128` keeps CPU training fast.
- **Single-model inference**: The HTTP server loads one immutable checkpoint into memory at startup.
=======
# RustTinyGPT
>>>>>>> 9f2400fbcc1d0e310735669f91557c3ac9191907
