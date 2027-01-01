//! Batch inference with optional window reconstruction.
use super::turns::Clustered;
use super::*;

impl Pipeline {
    pub fn run(&self, samples: &[f32], sr: SampleRate) -> Result<DiarizationResult, PipelineError> {
        self.run_with_timings(samples, sr).map(|(result, _)| result)
    }

    /// Like [`Pipeline::run`], but also returns wall-clock seconds spent in each
    /// pipeline stage. Benchmark entry point (RTFx breakdown per backend); the
    /// instrumentation is four `Instant` reads, so `run` simply delegates here.
    pub fn run_with_timings(
        &self,
        samples: &[f32],
        sr: SampleRate,
    ) -> Result<(DiarizationResult, StageTimings), PipelineError> {
        let _reclaim = KernelScratchReclaim;
        if sr.get() != self.config.sample_rate.get() {
            return Err(PipelineError::UnsupportedSampleRate { actual: sr.get() });
        }
        if samples.len() > self.config.max_audio_samples {
            return Err(PipelineError::AudioTooLong {
                actual_samples: samples.len(),
                max_samples: self.config.max_audio_samples,
            });
        }
        let mut timings = StageTimings::default();

        let t = std::time::Instant::now();
        if let Some(windows) = self.reconstruction_windows(samples)? {
            timings.segmentation_secs = t.elapsed().as_secs_f64();
            return self.run_reconstruct(samples, windows, timings);
        }
        let raw_segments = self.segmenter.segment(samples)?;
        timings.segmentation_secs = t.elapsed().as_secs_f64();
        if raw_segments.is_empty() {
            return Ok((self.result(samples.len(), Vec::new(), Vec::new()), timings));
        }

        self.run_segments(samples, raw_segments, timings)
    }

    fn reconstruction_windows(
        &self,
        samples: &[f32],
    ) -> Result<Option<Vec<WindowOutput>>, PipelineError> {
        if !self.config.experimental.reconstruct {
            return Ok(None);
        }
        match self.segmenter.windows(samples)? {
            Some(windows) if !windows.is_empty() => Ok(Some(windows)),
            _ if self.config.strict_inference => Err(SegmentationError::InferenceFailed {
                window_idx: 0,
                detail: "reconstruct requires window posteriors; this segmenter has none".into(),
            }
            .into()),
            _ => {
                tracing::warn!("no window posteriors; falling back to segmentation");
                Ok(None)
            }
        }
    }

    fn run_segments(
        &self,
        samples: &[f32],
        raw_segments: Vec<crate::segmentation::RawSegment>,
        mut timings: StageTimings,
    ) -> Result<(DiarizationResult, StageTimings), PipelineError> {
        let overlap_ranges = extract_overlap_time_ranges(&raw_segments);
        let primary_segments: Vec<_> = raw_segments.into_iter().filter(|s| !s.is_overlap).collect();

        let t = std::time::Instant::now();
        let (embeddings, sources) =
            self.embed_primary_segments(&primary_segments, &overlap_ranges, samples)?;
        timings.embedding_secs = t.elapsed().as_secs_f64();
        if embeddings.is_empty() {
            return Ok((self.result(samples.len(), Vec::new(), Vec::new()), timings));
        }

        let t = std::time::Instant::now();
        let labels = self.cluster_embeddings(&embeddings, &sources, &overlap_ranges)?;
        timings.clustering_secs = t.elapsed().as_secs_f64();

        let clustered = Clustered {
            sources,
            embeddings,
            labels,
        };
        let (mut all_turns, elapsed) =
            self.resegment_turns(&clustered, &overlap_ranges, samples)?;
        timings.resegmentation_secs = elapsed;
        let output = self.finalize_turns(samples.len(), &mut all_turns, &clustered);
        Ok((output, timings))
    }

    fn finalize_turns(
        &self,
        samples: usize,
        turns: &mut Vec<SpeakerTurn>,
        batch: &Clustered,
    ) -> DiarizationResult {
        turns.sort_by(|a, b| a.time.start.total_cmp(&b.time.start));
        let min_secs = self.config.min_speech_secs as f64;
        turns.retain(|t| t.time.duration() >= min_secs);
        let (segments, turns) = self.merge_with_confidence(turns, batch);
        self.result(samples, segments, turns)
    }

    fn result(
        &self,
        samples: usize,
        segments: Vec<Segment>,
        turns: Vec<SpeakerTurn>,
    ) -> DiarizationResult {
        let speakers = turns
            .iter()
            .map(|t| t.speaker.0)
            .collect::<std::collections::HashSet<_>>()
            .len();
        let sr = self.config.sample_rate.get();
        DiarizationResult::new(segments, turns, speakers)
            .with_audio(samples as f64 / sr as f64, sr)
            .with_provenance(self.recorded_provenance())
    }

    /// Per-(window, speaker) masked embeddings + reconstruct. Overlap is
    /// recovered from the count-track top-k, so the overlap resegmenter is
    /// not used on this path.
    pub(super) fn run_reconstruct(
        &self,
        samples: &[f32],
        windows: Vec<WindowOutput>,
        mut timings: StageTimings,
    ) -> Result<(DiarizationResult, StageTimings), PipelineError> {
        let sr = self.config.sample_rate;
        let masks = reconstruct::window_masks(&windows)?;
        let t = std::time::Instant::now();
        let (units, chunks) = reconstruct::collect_units(&masks, samples, sr.get());
        let (embeddings, units) = self.embed_windows(units, &chunks)?;
        timings.embedding_secs = t.elapsed().as_secs_f64();
        if embeddings.is_empty() {
            return Ok((self.result(samples.len(), Vec::new(), Vec::new()), timings));
        }

        let t = std::time::Instant::now();
        let durations: Vec<f64> = units.iter().map(|u| u.duration).collect();
        let mut labels = self
            .clusterer
            .cluster_with_durations(&embeddings, &durations)?;
        reconstruct::repair_window_conflicts(&units, &embeddings, &mut labels);
        timings.clustering_secs = t.elapsed().as_secs_f64();

        let t = std::time::Instant::now();
        let audio_secs = samples.len() as f64 / sr.get() as f64;
        let turns = reconstruct::reconstruct_turns(
            &masks,
            &units,
            &labels,
            audio_secs,
            self.config.min_speech_secs as f64,
            self.config.max_gap_secs as f64,
        );
        timings.resegmentation_secs = t.elapsed().as_secs_f64();

        Ok((self.result_from_turns(samples.len(), turns), timings))
    }

    fn result_from_turns(&self, len: usize, turns: Vec<SpeakerTurn>) -> DiarizationResult {
        let segments: Vec<Segment> = turns
            .iter()
            .map(|t| Segment {
                speaker: Some(t.speaker),
                time: t.time,
                confidence: None,
            })
            .collect();
        self.result(len, segments, turns)
    }
}
