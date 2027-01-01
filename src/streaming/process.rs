use super::{Embedder, SpeakerTurn, StreamingError, StreamingPipeline, VoiceActivityDetector};
use crate::types::TimeRange;
use crate::vad::VadEvent;

impl<V: VoiceActivityDetector, E: Embedder> StreamingPipeline<V, E> {
    /// Feed any number of PCM samples and return newly emitted turns, which
    /// may have provisional labels. Incomplete VAD frames are buffered.
    ///
    /// # Errors
    /// A sample position overflow or an exceeded [`Self::with_max_audio_samples`]
    /// limit returns [`StreamingError::InvalidParams`] before buffering the
    /// chunk. A chunk landing exactly on the limit is accepted.
    ///
    /// Each complete [`crate::VadConfig::frame_size`] block must yield one
    /// probability (see the [frame contract](VoiceActivityDetector#frame-contract)).
    /// Otherwise the first such frame returns [`StreamingError::VadFrameMismatch`].
    pub fn feed(&mut self, samples: &[f32]) -> Result<Vec<SpeakerTurn>, StreamingError> {
        self.check_length(samples.len())?;
        self.vad_buffer.extend_from_slice(samples);
        let mut turns = Vec::new();
        while self.vad_buffer.len() >= self.frame_size {
            let frame: Vec<_> = self.vad_buffer.drain(..self.frame_size).collect();
            self.process_frame(&frame, &mut turns)?;
        }
        self.turns.extend(turns.iter().cloned());
        Ok(turns)
    }

    fn check_length(&self, incoming: usize) -> Result<(), StreamingError> {
        let projected = self
            .total_frames
            .checked_mul(self.frame_size)
            .and_then(|n| n.checked_add(self.vad_buffer.len()))
            .and_then(|n| n.checked_add(incoming));
        if projected.is_none_or(|n| n > self.max_audio_samples) {
            let got = projected.map_or_else(|| "overflow".to_string(), |n| n.to_string());
            return Err(StreamingError::InvalidParams {
                detail: format!(
                    "audio too long: {got} samples exceeds max {}",
                    self.max_audio_samples
                ),
            });
        }
        Ok(())
    }

    fn process_frame(
        &mut self,
        frame: &[f32],
        turns: &mut Vec<SpeakerTurn>,
    ) -> Result<(), StreamingError> {
        let probs = self.vad.process(frame)?;
        let [prob] = probs.as_slice() else {
            return Err(StreamingError::VadFrameMismatch {
                frame_samples: self.frame_size,
                got: probs.len(),
            });
        };
        let current_frame = self.total_frames;
        self.total_frames += 1;
        if let Some(event) = self.vad_state.advance(*prob, current_frame) {
            self.handle_event(event, turns)?;
        }
        if self.vad_state.in_speech() {
            self.window_buffer.extend(frame);
            while let Some((start, chunk)) = self.window_buffer.try_pop() {
                turns.push(self.assign_turn(start, start + chunk.len(), &chunk)?);
            }
        }
        Ok(())
    }

    /// Finalize an in-flight speech region and return any trailing turn.
    /// Discard partial VAD input. Subsequent [`Self::feed`] calls continue
    /// on the same timeline with cumulative turn history and speaker cache.
    pub fn flush(&mut self) -> Result<Vec<SpeakerTurn>, StreamingError> {
        self.vad_buffer.clear();
        let mut turns = Vec::new();
        if let Some(event) = self.vad_state.flush(self.total_frames) {
            self.handle_event(event, &mut turns)?;
        }
        self.turns.extend(turns.iter().cloned());
        Ok(turns)
    }

    fn handle_event(
        &mut self,
        event: VadEvent,
        turns: &mut Vec<SpeakerTurn>,
    ) -> Result<(), StreamingError> {
        match event {
            VadEvent::SpeechStart { start_frame } => {
                self.window_buffer.clear();
                self.window_buffer
                    .set_next_start(start_frame * self.frame_size);
            }
            VadEvent::SpeechEnd {
                start_frame,
                end_frame,
            } => {
                if !self
                    .vad_state
                    .meets_min_speech_duration(start_frame, end_frame)
                {
                    self.window_buffer.clear();
                } else if let Some((start, padded)) = self.window_buffer.flush() {
                    // Padding can extend beyond the last representable sample.
                    let end = (end_frame * self.frame_size).min(start.saturating_add(padded.len()));
                    turns.push(self.assign_turn(start, end, &padded)?);
                }
            }
        }
        Ok(())
    }

    fn assign_turn(
        &mut self,
        start: usize,
        end: usize,
        samples: &[f32],
    ) -> Result<SpeakerTurn, StreamingError> {
        let embedding = self.extractor.embed(samples)?;
        let assigned = self.cache.assign(&embedding);
        debug_assert!(self.cache.len() <= self.cache.cap());
        let rate = f64::from(self.sample_rate);
        Ok(SpeakerTurn::with_stability(
            assigned.speaker,
            TimeRange {
                start: start as f64 / rate,
                end: end as f64 / rate,
            },
            assigned.stable,
        ))
    }
}
