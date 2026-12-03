use crate::random::Rng;

/// Contiguous row-major 2D matrix of `f32` values (`[rows, cols]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    /// Creates a zero-initialized matrix of shape `[rows, cols]`.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates a matrix from an existing flat vector, validating length.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "Data length {} does not match shape [{}, {}]",
            data.len(),
            rows,
            cols
        );
        Self { rows, cols, data }
    }

    /// Creates a matrix initialized from N(0, std^2).
    pub fn randn(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            data.push(rng.normal_f32(0.0, std));
        }
        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f32) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn fill(&mut self, val: f32) {
        self.data.fill(val);
    }

    pub fn zero_grad(&mut self) {
        self.data.fill(0.0);
    }

    /// Standard matrix multiplication: `[M, K] x [K, N] -> [M, N]`.
    /// Uses i-k-j loop order for sequential cache access.
    pub fn matmul(&self, rhs: &Matrix) -> Matrix {
        let mut out = Matrix::zeros(self.rows, rhs.cols);
        self.matmul_into(rhs, &mut out);
        out
    }

    /// In-place accumulation-free matrix multiplication into `out`.
    pub fn matmul_into(&self, rhs: &Matrix, out: &mut Matrix) {
        assert_eq!(
            self.cols, rhs.rows,
            "matmul shape mismatch: [{}, {}] x [{}, {}]",
            self.rows, self.cols, rhs.rows, rhs.cols
        );
        assert_eq!(out.rows, self.rows);
        assert_eq!(out.cols, rhs.cols);

        out.fill(0.0);
        let m = self.rows;
        let k_len = self.cols;
        let n = rhs.cols;

        for i in 0..m {
            let a_row = &self.data[i * k_len..(i + 1) * k_len];
            let c_row = &mut out.data[i * n..(i + 1) * n];
            for k in 0..k_len {
                let a_ik = a_row[k];
                if a_ik == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[k * n..(k + 1) * n];
                for j in 0..n {
                    c_row[j] += a_ik * b_row[j];
                }
            }
        }
    }

    /// Accumulates `self * rhs` into `out` (`out += self * rhs`).
    pub fn matmul_add_into(&self, rhs: &Matrix, out: &mut Matrix) {
        assert_eq!(self.cols, rhs.rows);
        assert_eq!(out.rows, self.rows);
        assert_eq!(out.cols, rhs.cols);

        let m = self.rows;
        let k_len = self.cols;
        let n = rhs.cols;

        for i in 0..m {
            let a_row = &self.data[i * k_len..(i + 1) * k_len];
            let c_row = &mut out.data[i * n..(i + 1) * n];
            for k in 0..k_len {
                let a_ik = a_row[k];
                if a_ik == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[k * n..(k + 1) * n];
                for j in 0..n {
                    c_row[j] += a_ik * b_row[j];
                }
            }
        }
    }

    /// Computes `A * B^T` where `self` is `[M, K]` and `rhs` is `[N, K]`, returning `[M, N]`.
    pub fn matmul_a_bt(&self, rhs: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, rhs.cols,
            "matmul_a_bt shape mismatch: [{}, {}] x [{}, {}]^T",
            self.rows, self.cols, rhs.rows, rhs.cols
        );
        let m = self.rows;
        let n = rhs.rows;
        let k_len = self.cols;
        let mut out = Matrix::zeros(m, n);

        for i in 0..m {
            let a_row = &self.data[i * k_len..(i + 1) * k_len];
            let c_row = &mut out.data[i * n..(i + 1) * n];
            for j in 0..n {
                let b_row = &rhs.data[j * k_len..(j + 1) * k_len];
                let mut sum = 0.0f32;
                for k in 0..k_len {
                    sum += a_row[k] * b_row[k];
                }
                c_row[j] = sum;
            }
        }
        out
    }

    /// Accumulates `self^T * rhs` into `out` (`out += self^T * rhs`),
    /// where `self` is `[K, M]`, `rhs` is `[K, N]`, and `out` is `[M, N]`.
    pub fn matmul_at_b_add_into(&self, rhs: &Matrix, out: &mut Matrix) {
        assert_eq!(
            self.rows, rhs.rows,
            "matmul_at_b shape mismatch: [{}, {}]^T x [{}, {}]",
            self.rows, self.cols, rhs.rows, rhs.cols
        );
        assert_eq!(out.rows, self.cols);
        assert_eq!(out.cols, rhs.cols);

        let k_len = self.rows;
        let m = self.cols;
        let n = rhs.cols;

        for k in 0..k_len {
            let a_row = &self.data[k * m..(k + 1) * m];
            let b_row = &rhs.data[k * n..(k + 1) * n];
            for i in 0..m {
                let a_ki = a_row[i];
                if a_ki == 0.0 {
                    continue;
                }
                let c_row = &mut out.data[i * n..(i + 1) * n];
                for j in 0..n {
                    c_row[j] += a_ki * b_row[j];
                }
            }
        }
    }

    /// Returns the transpose `[cols, rows]`.
    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let src_row = &self.data[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                out.data[c * self.rows + r] = src_row[c];
            }
        }
        out
    }

    /// Element-wise addition of two matrices with identical dimensions.
    pub fn add(&self, rhs: &Matrix) -> Matrix {
        assert_eq!(self.rows, rhs.rows);
        assert_eq!(self.cols, rhs.cols);
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    /// In-place element-wise addition (`self += rhs`).
    pub fn add_assign(&mut self, rhs: &Matrix) {
        assert_eq!(self.rows, rhs.rows);
        assert_eq!(self.cols, rhs.cols);
        for (a, &b) in self.data.iter_mut().zip(rhs.data.iter()) {
            *a += b;
        }
    }

    /// Adds a 1D bias vector `[cols]` to every row of `self` in-place.
    pub fn add_bias_in_place(&mut self, bias: &[f32]) {
        assert_eq!(self.cols, bias.len());
        for r in 0..self.rows {
            let row = &mut self.data[r * self.cols..(r + 1) * self.cols];
            for (v, &b) in row.iter_mut().zip(bias.iter()) {
                *v += b;
            }
        }
    }

    /// Sums all rows into a `[cols]` gradient vector (`db += sum_r dY[r, :]`).
    pub fn sum_rows_add_into(&self, out: &mut [f32]) {
        assert_eq!(self.cols, out.len());
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            for (o, &v) in out.iter_mut().zip(row.iter()) {
                *o += v;
            }
        }
    }

    /// Scales all elements by `scalar` in-place.
    pub fn scale_in_place(&mut self, scalar: f32) {
        for v in &mut self.data {
            *v *= scalar;
        }
    }
}

/// Numerically stable in-place softmax on a single 1D logit vector.
pub fn softmax_in_place(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let mut max_val = f32::NEG_INFINITY;
    for &x in logits.iter() {
        if x > max_val {
            max_val = x;
        }
    }
    let mut sum = 0.0f32;
    for x in logits.iter_mut() {
        let e = (*x - max_val).exp();
        *x = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for x in logits.iter_mut() {
            *x *= inv;
        }
    }
}

/// Returns softmax probabilities for a 1D slice.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut out = logits.to_vec();
    softmax_in_place(&mut out);
    out
}

/// GPT-2 GELU activation (tanh approximation):
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
#[inline]
pub fn gelu(x: f32) -> f32 {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    let inner = k * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Exact derivative of the tanh-approximated GELU with respect to `x`.
#[inline]
pub fn gelu_backward(x: f32) -> f32 {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    let x2 = x * x;
    let x3 = x2 * x;
    let inner = k * (x + 0.044715 * x3);
    let tanh_val = inner.tanh();
    let sech2 = 1.0 - tanh_val * tanh_val;
    let d_inner = k * (1.0 + 3.0 * 0.044715 * x2);
    0.5 * (1.0 + tanh_val) + 0.5 * x * sech2 * d_inner
}

/// Forward pass for a single row of LayerNorm.
/// Returns `(normalized_x_hat, mean, inv_std)` where `out = gamma * x_hat + beta`.
pub fn layer_norm_forward(
    x: &Matrix,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) -> (Matrix, Matrix, Vec<f32>, Vec<f32>) {
    assert_eq!(x.cols, gamma.len());
    assert_eq!(x.cols, beta.len());
    let rows = x.rows;
    let cols = x.cols;
    let inv_n = 1.0 / (cols as f32);

    let mut out = Matrix::zeros(rows, cols);
    let mut x_hat = Matrix::zeros(rows, cols);
    let mut means = vec![0.0f32; rows];
    let mut inv_stds = vec![0.0f32; rows];

    for r in 0..rows {
        let row = x.row(r);
        let mut mean = 0.0f32;
        for &v in row {
            mean += v;
        }
        mean *= inv_n;

        let mut var = 0.0f32;
        for &v in row {
            let d = v - mean;
            var += d * d;
        }
        var *= inv_n;
        let inv_std = 1.0 / (var + eps).sqrt();

        means[r] = mean;
        inv_stds[r] = inv_std;

        let out_row = out.row_mut(r);
        let xh_row = x_hat.row_mut(r);
        for c in 0..cols {
            let norm = (row[c] - mean) * inv_std;
            xh_row[c] = norm;
            out_row[c] = gamma[c] * norm + beta[c];
        }
    }

    (out, x_hat, means, inv_stds)
}

/// Backward pass for LayerNorm across all rows.
/// Accumulates gradients into `d_gamma` and `d_beta`, and returns `d_x`.
pub fn layer_norm_backward(
    d_out: &Matrix,
    x_hat: &Matrix,
    inv_stds: &[f32],
    gamma: &[f32],
    d_gamma: &mut [f32],
    d_beta: &mut [f32],
) -> Matrix {
    let rows = d_out.rows;
    let cols = d_out.cols;
    let n = cols as f32;
    let mut d_x = Matrix::zeros(rows, cols);

    for r in 0..rows {
        let dy = d_out.row(r);
        let xh = x_hat.row(r);
        let dx_row = d_x.row_mut(r);
        let inv_std = inv_stds[r];

        let mut sum_dxh = 0.0f32;
        let mut sum_dxh_xh = 0.0f32;

        for c in 0..cols {
            let dy_c = dy[c];
            d_gamma[c] += dy_c * xh[c];
            d_beta[c] += dy_c;

            let dxh = dy_c * gamma[c];
            sum_dxh += dxh;
            sum_dxh_xh += dxh * xh[c];
        }

        let scale = inv_std / n;
        for c in 0..cols {
            let dxh = dy[c] * gamma[c];
            dx_row[c] = scale * (n * dxh - sum_dxh - xh[c] * sum_dxh_xh);
        }
    }

    d_x
}
