//! Masking and ordered batch inference for primary segments and window speakers.
use super::reconstruct::WindowSpeaker;
use super::*;
use crate::segmentation::RawSegment;

impl Pipeline {
    pub(super) fn embed_primary_segments(
        &self,
        primary: &[RawSegment],
        overlaps: &[(TimeRange, u8, u8)],
        samples: &[f32],
    ) -> Result<(Vec<Vec<f32>>, Vec<RawSegment>), PipelineError> {
        let rate = self.config.sample_rate.get() as f64;
        let units = expand_embed_units(primary, self.config.embed_window_secs);
        let mut chunks = Vec::with_capacity(units.len());
        let mut kept = Vec::with_capacity(units.len());
        for unit in units {
            let start = (unit.time.start * rate) as usize;
            let end = ((unit.time.end * rate) as usize).min(samples.len());
            if end <= start || (end - start) as f64 / rate < MIN_EMBED_SECS {
                continue;
            }
            chunks.push(self.mask_chunk(&samples[start..end], unit.time, overlaps));
            kept.push(unit);
        }
        self.embed_aligned(kept, &chunks)
    }

    fn mask_chunk(
        &self,
        chunk: &[f32],
        time: TimeRange,
        overlaps: &[(TimeRange, u8, u8)],
    ) -> Vec<f32> {
        // A NaN threshold never qualifies for masking, as in 1.1.
        let use_mask = self
            .clean_mask_fallback_secs
            .is_none_or(|min| clean_speech_secs(time, overlaps) >= min);
        if !use_mask {
            return chunk.to_vec();
        }
        let local: Vec<_> = overlaps
            .iter()
            .filter_map(|(other, _, _)| {
                let lo = other.start.max(time.start);
                let hi = other.end.min(time.end);
                (hi > lo).then_some(((lo - time.start) as f32, (hi - time.start) as f32))
            })
            .collect();
        apply_overlap_mask(chunk, &local, self.config.sample_rate.get())
    }

    /// Pair before filtering so a rejected row never moves a later speaker
    /// to an earlier time. The default preserves 1.1's common-prefix pairing.
    fn embed_aligned<T>(
        &self,
        units: Vec<T>,
        chunks: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, Vec<T>), PipelineError> {
        let refs: Vec<_> = chunks.iter().map(Vec::as_slice).collect();
        let batch = self.embedder.embed_batch(&refs)?;
        let expected = units.len();
        if batch.len() != expected {
            self.inference_issue(format!(
                "embed_batch returned {} embeddings for {expected} units",
                batch.len()
            ))?;
        }
        let raw = self.clusterer.wants_raw_embeddings();
        let paired = expected.min(batch.len());
        let mut embeddings = Vec::with_capacity(paired);
        let mut sources = Vec::with_capacity(paired);
        for (index, (unit, mut row)) in units.into_iter().zip(batch).enumerate() {
            self.validate_dimension(&row)?;
            if !row.iter().all(|v| v.is_finite()) {
                tracing::warn!(index, "skipping non-finite embedding");
                continue;
            }
            if !raw {
                l2_normalize(&mut row);
            }
            embeddings.push(row);
            sources.push(unit);
        }
        if paired > 0 && embeddings.is_empty() {
            self.inference_issue("every embedding was non-finite".into())?;
        }
        Ok((embeddings, sources))
    }

    pub(super) fn embed_windows(
        &self,
        units: Vec<WindowSpeaker>,
        chunks: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, Vec<WindowSpeaker>), PipelineError> {
        if self.config.strict_inference && !chunks.is_empty() {
            return self.embed_aligned(units, chunks);
        }
        // The original reconstruction path passes raw rows to PLDA unchanged.
        let rows = reconstruct::embed_units(
            self.embedder.as_ref(),
            chunks,
            self.clusterer.wants_raw_embeddings(),
        )?;
        Ok((rows, units))
    }

    pub(super) fn validate_dimension(&self, row: &[f32]) -> Result<(), EmbedderError> {
        if !self.config.strict_inference {
            return Ok(());
        }
        let expected = self.embedder.dim();
        if expected == 0 {
            return Err(EmbedderError::InferenceFailed {
                detail: "embedder declared a zero dimension".into(),
            });
        }
        if row.len() != expected {
            return Err(EmbedderError::DimMismatch {
                expected,
                actual: row.len(),
            });
        }
        Ok(())
    }

    fn inference_issue(&self, detail: String) -> Result<(), PipelineError> {
        if self.config.strict_inference {
            return Err(EmbedderError::InferenceFailed { detail }.into());
        }
        tracing::warn!("{detail}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_requires_clean_duration_to_meet_threshold() {
        let mut pipeline = super::super::tests::pipeline_with_segments(Vec::new());
        let time = TimeRange {
            start: 0.0,
            end: 1.0,
        };
        let pcm = [1.0; 8];
        for threshold in [f64::NAN, 0.1] {
            pipeline.clean_mask_fallback_secs = Some(threshold);
            assert_eq!(pipeline.mask_chunk(&pcm, time, &[(time, 0, 1)]), pcm);
        }
        pipeline.clean_mask_fallback_secs = Some(0.0);
        assert_eq!(pipeline.mask_chunk(&pcm, time, &[(time, 0, 1)]), [0.0; 8]);
    }
}
