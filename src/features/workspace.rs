use super::{FbankError, FbankExtractor, bin_means, pre_emphasis, subtract_means};
use realfft::num_complex::Complex32;

/// Reusable temporary storage for [`FbankExtractor::prepare_embedding_into`].
/// Use one workspace per concurrent caller. The extractor itself can be shared.
#[derive(Default)]
pub struct FbankWorkspace {
    padded: Vec<f32>,
    input: Vec<f32>,
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
    power: Vec<f32>,
    means: Vec<f32>,
}

impl FbankExtractor {
    /// Write contiguous, mean-normalized speaker features and return `[1, frames, n_mels]`.
    /// Empty and short PCM are zero-padded to one window before pre-emphasis.
    /// The output is replaced on each call. Reuse both buffers across clips.
    ///
    /// ```
    /// use polyvoice::features::{FbankExtractor, FbankWorkspace};
    /// let fb = FbankExtractor::new(Default::default());
    /// let mut work = FbankWorkspace::default();
    /// let mut input = Vec::new();
    /// let shape = fb.prepare_embedding_into(&[0.0; 16000], &mut input, &mut work)?;
    /// assert_eq!(shape, [1, 98, 80]);
    /// assert_eq!(input.len(), 98 * 80);
    /// # Ok::<(), polyvoice::features::FbankError>(())
    /// ```
    pub fn prepare_embedding_into(
        &self,
        samples: &[f32],
        output: &mut Vec<f32>,
        work: &mut FbankWorkspace,
    ) -> Result<[usize; 3], FbankError> {
        let frames = self.frame_count(samples.len());
        let bins = self.config.n_mels;
        let len = frames
            .checked_mul(bins)
            .ok_or_else(|| FbankError::Shape("embedding input too large".into()))?;
        output.resize(len, 0.0);
        work.extract_into(self, samples, output.chunks_exact_mut(bins))?;
        work.means.resize(bins, 0.0);
        bin_means(output.chunks_exact(bins), &mut work.means);
        subtract_means(output.chunks_exact_mut(bins), &work.means);
        Ok([1, frames, bins])
    }
}

impl FbankWorkspace {
    fn resize(&mut self, fb: &FbankExtractor) {
        self.input.resize(fb.config.n_fft, 0.0);
        self.spectrum
            .resize(fb.r2c.complex_len(), Complex32::default());
        self.scratch
            .resize(fb.r2c.get_scratch_len(), Complex32::default());
        self.power.resize(self.spectrum.len(), 0.0);
    }

    pub(super) fn extract_into<'a>(
        &mut self,
        fb: &FbankExtractor,
        samples: &[f32],
        rows: impl Iterator<Item = &'a mut [f32]>,
    ) -> Result<(), FbankError> {
        self.resize(fb);
        let cfg = fb.config;
        let win = cfg.win_length;
        let pcm = if samples.len() < win {
            self.padded.clear();
            self.padded.extend_from_slice(samples);
            self.padded.resize(win, 0.0);
            &self.padded[..]
        } else {
            samples
        };
        for (index, row) in rows.enumerate() {
            let (frame, tail) = self.input.split_at_mut(win);
            pre_emphasis(pcm, index * cfg.hop_length, cfg.pre_emphasis, frame);
            for (value, weight) in frame.iter_mut().zip(&fb.window) {
                *value *= weight;
            }
            tail.fill(0.0);
            fb.r2c
                .process_with_scratch(&mut self.input, &mut self.spectrum, &mut self.scratch)
                .map_err(|e| FbankError::Fft(e.to_string()))?;
            for (power, value) in self.power.iter_mut().zip(&self.spectrum) {
                *power = value.norm_sqr();
            }
            fb.log_mels(&self.power, row);
        }
        Ok(())
    }
}

impl FbankExtractor {
    fn log_mels(&self, power: &[f32], row: &mut [f32]) {
        for (slot, (off, weights)) in row.iter_mut().zip(&self.mel_bands) {
            let mut sum = 0.0f32;
            for (j, &weight) in weights.iter().enumerate() {
                sum += weight * power[off + j];
            }
            *slot = sum.max(1e-10).ln();
        }
    }
}
