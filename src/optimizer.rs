use crate::model::{GptGrads, GptModel};

/// Adam optimizer state across all model parameters.
#[derive(Debug, Clone)]
pub struct AdamOptimizer {
    pub step: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl AdamOptimizer {
    pub fn new(model: &GptModel) -> Self {
        let shapes: Vec<usize> = model.all_param_slices().iter().map(|s| s.len()).collect();
        let m = shapes.iter().map(|&len| vec![0.0; len]).collect();
        let v = shapes.iter().map(|&len| vec![0.0; len]).collect();
        Self {
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            m,
            v,
        }
    }

    /// Performs one Adam update step across all parameter tensors.
    pub fn step(&mut self, model: &mut GptModel, grads: &GptGrads, lr: f32) {
        self.step += 1;
        let t = self.step as f32;
        let bias_corr1 = 1.0 - self.beta1.powf(t);
        let bias_corr2 = 1.0 - self.beta2.powf(t);
        let one_minus_b1 = 1.0 - self.beta1;
        let one_minus_b2 = 1.0 - self.beta2;

        let mut param_slices = model.all_param_slices_mut();
        let grad_slices = grads.all_grad_slices();

        assert_eq!(param_slices.len(), self.m.len());
        assert_eq!(param_slices.len(), grad_slices.len());

        for idx in 0..param_slices.len() {
            let params = &mut param_slices[idx];
            let gs = grad_slices[idx];
            let m_buf = &mut self.m[idx];
            let v_buf = &mut self.v[idx];

            for i in 0..params.len() {
                let mut g = gs[i];
                if self.weight_decay > 0.0 && params.len() > 256 {
                    g += self.weight_decay * params[i];
                }
                m_buf[i] = self.beta1 * m_buf[i] + one_minus_b1 * g;
                v_buf[i] = self.beta2 * v_buf[i] + one_minus_b2 * (g * g);

                let m_hat = m_buf[i] / bias_corr1;
                let v_hat = v_buf[i] / bias_corr2;
                params[i] -= lr * m_hat / (v_hat.sqrt() + self.eps);
            }
        }
    }
}

/// Linear warmup followed by cosine decay learning rate schedule.
pub fn compute_lr(iter: usize, max_iters: usize, max_lr: f32, min_lr: f32) -> f32 {
    if max_iters <= 1 {
        return max_lr;
    }
    let warmup_iters = (max_iters / 20).max(5).min(max_iters / 2);
    if iter < warmup_iters {
        return max_lr * ((iter + 1) as f32) / (warmup_iters as f32);
    }
    if iter >= max_iters {
        return min_lr;
    }
    let decay_ratio = ((iter - warmup_iters) as f32) / ((max_iters - warmup_iters) as f32);
    let coeff = 0.5 * (1.0 + (std::f32::consts::PI * decay_ratio).cos());
    min_lr + coeff * (max_lr - min_lr)
}
