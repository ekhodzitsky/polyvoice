//! Log-mel filterbank (fbank) feature extraction for speaker embeddings.
//!
//! Typical parameters for ECAPA-TDNN (16 kHz):
//! - `n_fft = 512`
//! - `win_length = 400` (25 ms)
//! - `hop_length = 160` (10 ms)
//! - `n_mels = 80`
//! - `f_min = 20.0`, `f_max = 7600.0`
//! - `pre_emphasis = 0.97`

mod workspace;
pub use workspace::FbankWorkspace;

use realfft::RealFftPlanner;
use thiserror::Error;

/// Error during fbank computation.
#[derive(Error, Debug, Clone)]
pub enum FbankError {
    #[error("fft failed: {0}")]
    Fft(String),
    #[error("invalid shape: {0}")]
    Shape(String),
    #[error("invalid fbank config: {0}")]
    InvalidConfig(String),
}

/// Configuration for log-mel filterbank extraction.
#[derive(Debug, Clone, Copy)]
pub struct FbankConfig {
    /// Expected sample rate in Hz.
    pub sample_rate: u32,
    /// FFT size.
    pub n_fft: usize,
    /// Window length in samples.
    pub win_length: usize,
    /// Hop length in samples.
    pub hop_length: usize,
    /// Number of mel bins.
    pub n_mels: usize,
    /// Lowest frequency (Hz).
    pub f_min: f32,
    /// Highest frequency (Hz).
    pub f_max: f32,
    /// Pre-emphasis coefficient.
    pub pre_emphasis: f32,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 80,
            f_min: 20.0,
            f_max: 7600.0,
            pre_emphasis: 0.97,
        }
    }
}

impl FbankConfig {
    /// { true }
    /// `pub fn validate(&self) -> Result<(), FbankError>`
    /// { true }
    /// Check the config for the constraints [`FbankExtractor`] relies on.
    ///
    /// Returns the first violation found as [`FbankError::InvalidConfig`].
    pub fn validate(&self) -> Result<(), FbankError> {
        if self.sample_rate == 0 {
            return Err(FbankError::InvalidConfig(
                "FbankConfig::sample_rate must be > 0".to_string(),
            ));
        }
        if self.n_fft == 0 {
            return Err(FbankError::InvalidConfig(
                "FbankConfig::n_fft must be > 0".to_string(),
            ));
        }
        if self.win_length == 0 {
            return Err(FbankError::InvalidConfig(
                "FbankConfig::win_length must be > 0".to_string(),
            ));
        }
        if self.hop_length == 0 {
            return Err(FbankError::InvalidConfig(
                "FbankConfig::hop_length must be > 0".to_string(),
            ));
        }
        if self.win_length > self.n_fft {
            return Err(FbankError::InvalidConfig(format!(
                "FbankConfig::win_length ({}) must be <= n_fft ({})",
                self.win_length, self.n_fft
            )));
        }
        if self.n_mels == 0 {
            return Err(FbankError::InvalidConfig(
                "FbankConfig::n_mels must be > 0".to_string(),
            ));
        }
        if !self.f_min.is_finite() || self.f_min < 0.0 {
            return Err(FbankError::InvalidConfig(
                "FbankConfig::f_min must be finite and non-negative".to_string(),
            ));
        }
        if !self.f_max.is_finite() || self.f_max <= self.f_min {
            return Err(FbankError::InvalidConfig(format!(
                "FbankConfig::f_max must be finite and greater than f_min ({})",
                self.f_min
            )));
        }
        Ok(())
    }
}

// The first sample of an overlapping frame depends on the preceding PCM
// sample, just as when filtering the entire recording before framing.
fn pre_emphasis(samples: &[f32], start: usize, coeff: f32, out: &mut [f32]) {
    let Some((first, rest)) = out.split_first_mut() else {
        return;
    };
    *first = if start == 0 {
        samples[0]
    } else {
        samples[start] - coeff * samples[start - 1]
    };
    for (dst, pair) in rest.iter_mut().zip(samples[start..].windows(2)) {
        *dst = pair[1] - coeff * pair[0];
    }
}

fn hamming_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.54 - 0.46 * (2.0 * std::f32::consts::PI * i as f32 / (n as f32 - 1.0)).cos())
        .collect()
}

/// Cached log-mel filterbank extractor.
///
/// Reuses the FFT planner, window, and mel-filterbank matrices across calls,
/// with optional reusable work buffers for speaker embedding inputs.
pub struct FbankExtractor {
    pub config: FbankConfig,
    r2c: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
    window: Vec<f32>,
    /// Sparse triangular bands: `(fft_bin_start, weights)`.
    mel_bands: Vec<(usize, Vec<f32>)>,
}

impl FbankExtractor {
    /// { true }
    /// pub fn new(config: FbankConfig) -> Self
    /// { true }
    /// Create a cached fbank extractor.
    ///
    /// The FFT planner, Hamming window, and mel-filterbank matrices are computed
    /// once and reused across subsequent [`extract`](Self::extract) calls.
    ///
    /// ```rust
    /// use polyvoice::features::{FbankExtractor, FbankConfig};
    /// let config = FbankConfig::default();
    /// let extractor = FbankExtractor::new(config);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `config` is invalid (see [`FbankConfig::validate`]).
    /// Use [`try_new`](Self::try_new) for a fallible alternative.
    #[allow(clippy::panic)] // Documented convenience over `try_new`.
    pub fn new(config: FbankConfig) -> Self {
        match Self::try_new(config) {
            Ok(extractor) => extractor,
            Err(e) => panic!("{e}"),
        }
    }

    /// { true }
    /// `pub fn try_new(config: FbankConfig) -> Result<Self, FbankError>`
    /// { true }
    /// Fallible constructor: validates `config` via [`FbankConfig::validate`]
    /// and returns [`FbankError::InvalidConfig`] instead of panicking.
    pub fn try_new(config: FbankConfig) -> Result<Self, FbankError> {
        config.validate()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(config.n_fft);
        let window = hamming_window(config.win_length);
        let mel_bands = sparse_mel_bands(
            config.n_fft,
            config.n_mels,
            config.sample_rate,
            config.f_min,
            config.f_max,
        );
        Ok(Self {
            config,
            r2c,
            window,
            mel_bands,
        })
    }

    /// { true }
    /// `pub fn extract(&self, samples: &[f32]) -> Result<Vec<Vec<f32>>, FbankError>`
    /// { ret.as_ref().map_or(true, |v| v.iter().all(|f| f.len() == self.config.n_mels)) }
    /// Extract log-mel filterbank features from audio samples.
    ///
    /// Returns an empty vector if `samples` is shorter than the window length.
    ///
    /// ```rust
    /// use polyvoice::features::{FbankExtractor, FbankConfig};
    /// let config = FbankConfig::default();
    /// let extractor = FbankExtractor::new(config);
    /// let samples = vec![0.0f32; 16000 * 2]; // 2 seconds @ 16 kHz
    /// let fb = extractor.extract(&samples).unwrap();
    /// assert!(!fb.is_empty());
    /// assert!(fb.iter().all(|f| f.len() == config.n_mels));
    /// ```
    pub fn extract(&self, samples: &[f32]) -> Result<Vec<Vec<f32>>, FbankError> {
        if samples.len() < self.config.win_length {
            return Ok(Vec::new());
        }

        let count = self.frame_count(samples.len());
        let mut rows = vec![vec![0.0; self.config.n_mels]; count];
        FbankWorkspace::default().extract_into(
            self,
            samples,
            rows.iter_mut().map(Vec::as_mut_slice),
        )?;
        Ok(rows)
    }

    pub(crate) fn frame_count(&self, len: usize) -> usize {
        1 + len.saturating_sub(self.config.win_length) / self.config.hop_length
    }
}

/// Apply cepstral mean normalization (CMN) to fbank features.
///
/// Subtracts the per-bin mean across all frames. Required by WeSpeaker
/// models to normalize channel effects.
pub fn apply_cmvn(frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut normalized = frames.to_vec();
    apply_cmvn_inplace(&mut normalized);
    normalized
}

/// Subtract per-bin mean in place (same as [`apply_cmvn`]).
pub fn apply_cmvn_inplace(frames: &mut [Vec<f32>]) {
    if frames.is_empty() {
        return;
    }
    let mut means = vec![0.0; frames[0].len()];
    bin_means(frames.iter().map(Vec::as_slice), &mut means);
    subtract_means(frames.iter_mut().map(Vec::as_mut_slice), &means);
}

fn bin_means<'a>(frames: impl ExactSizeIterator<Item = &'a [f32]>, means: &mut [f32]) {
    let count = frames.len() as f32;
    means.fill(0.0);
    for frame in frames {
        for (i, &value) in frame.iter().enumerate() {
            means[i] += value;
        }
    }
    for mean in means {
        *mean /= count;
    }
}

fn subtract_means<'a>(frames: impl Iterator<Item = &'a mut [f32]>, means: &[f32]) {
    for frame in frames {
        for (value, &mean) in frame.iter_mut().zip(means) {
            *value -= mean;
        }
    }
}

fn sparse_mel_bands(
    n_fft: usize,
    n_mels: usize,
    sample_rate: u32,
    f_min: f32,
    f_max: f32,
) -> Vec<(usize, Vec<f32>)> {
    mel_filterbank(n_fft, n_mels, sample_rate, f_min, f_max)
        .into_iter()
        .map(|filter| {
            let start = filter.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = filter
                .iter()
                .rposition(|&w| w != 0.0)
                .map(|i| i + 1)
                .unwrap_or(start);
            (start, filter[start..end].to_vec())
        })
        .collect()
}

fn mel_filterbank(
    n_fft: usize,
    n_mels: usize,
    sample_rate: u32,
    f_min: f32,
    f_max: f32,
) -> Vec<Vec<f32>> {
    let fft_freqs: Vec<f32> = (0..=n_fft / 2)
        .map(|i| i as f32 * sample_rate as f32 / n_fft as f32)
        .collect();
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mel_points: Vec<f32> = (0..=n_mels + 1)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32)
        .collect();
    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz(m)).collect();

    let mut filters = vec![vec![0.0f32; fft_freqs.len()]; n_mels];
    for (i, filter) in filters.iter_mut().enumerate() {
        let f_left = hz_points[i];
        let f_center = hz_points[i + 1];
        let f_right = hz_points[i + 2];
        for (j, &freq) in fft_freqs.iter().enumerate() {
            if freq >= f_left && freq <= f_center {
                let denom = f_center - f_left;
                if denom > 0.0 {
                    filter[j] = (freq - f_left) / denom;
                }
            } else if freq > f_center && freq <= f_right {
                let denom = f_right - f_center;
                if denom > 0.0 {
                    filter[j] = (f_right - freq) / denom;
                }
            }
        }
    }
    filters
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

#[allow(clippy::unwrap_used)]
#[cfg(test)]
mod tests;
