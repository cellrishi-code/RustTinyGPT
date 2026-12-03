/// Deterministic pseudo-random number generator (SplitMix64 + PCG-like mixing).
/// Used for reproducible weight initialization, batch sampling, and token sampling.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new deterministic PRNG from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        let mut rng = Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        };
        // Warm up state
        let _ = rng.next_u64();
        let _ = rng.next_u64();
        rng
    }

    /// Generates the next 64-bit unsigned integer using SplitMix64.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniform f32 in [0.0, 1.0).
    pub fn next_f32(&mut self) -> f32 {
        // Use top 24 bits for exact IEEE-754 f32 mantissa precision
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    /// Generates a uniform usize in [0, upper). Panics if upper == 0.
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "Upper bound must be > 0");
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % bound) as usize;
            }
        }
    }

    /// Generates a normally distributed f32 using Box-Muller transform.
    pub fn normal_f32(&mut self, mean: f32, std: f32) -> f32 {
        let mut u1 = self.next_f32();
        if u1 < 1e-7 {
            u1 = 1e-7;
        }
        let u2 = self.next_f32();
        let mag = (-2.0 * u1.ln()).sqrt();
        let z0 = mag * (2.0 * std::f32::consts::PI * u2).cos();
        mean + std * z0
    }

    /// Samples an index from a discrete probability distribution (must sum to ~1.0).
    pub fn sample_categorical(&mut self, probs: &[f32]) -> usize {
        assert!(!probs.is_empty(), "Probability slice cannot be empty");
        let r = self.next_f32();
        let mut cdf = 0.0f32;
        for (idx, &p) in probs.iter().enumerate() {
            cdf += p.max(0.0);
            if r < cdf {
                return idx;
            }
        }
        probs.len() - 1
    }
}
