//! Clustering, overlap assignment and final turn assembly.
use super::*;

pub(super) struct Clustered {
    pub sources: Vec<crate::segmentation::RawSegment>,
    pub labels: Vec<usize>,
    pub embeddings: Vec<Vec<f32>>,
}

impl Pipeline {
    /// Clustering stage. Per-embedding durations enable cVBx short-segment
    /// filtering inside clusterers that opt in (VBx); others ignore the slice.
    pub(super) fn cluster_embeddings(
        &self,
        embeddings: &[Vec<f32>],
        sources: &[crate::segmentation::RawSegment],
        overlap_ranges: &[(TimeRange, u8, u8)],
    ) -> Result<Vec<usize>, PipelineError> {
        let durations: Vec<f64> = if self.filter_clean_duration {
            sources
                .iter()
                .map(|s| clean_speech_secs(s.time, overlap_ranges))
                .collect()
        } else {
            sources.iter().map(|s| s.time.duration()).collect()
        };
        self.cluster_with_durations(embeddings, &durations)
    }

    /// A custom clusterer supplies indices for dense buffers on both paths.
    /// Bound them before computing max(label) + 1 or indexing by speaker.
    pub(super) fn cluster_with_durations(
        &self,
        embeddings: &[Vec<f32>],
        durations: &[f64],
    ) -> Result<Vec<usize>, PipelineError> {
        let labels = self
            .clusterer
            .cluster_with_durations(embeddings, durations)?;
        let expected = embeddings.len();
        if labels.len() != expected {
            return Err(ClustererError::AlgorithmFailed {
                detail: format!(
                    "clusterer returned {} labels for {expected} embeddings",
                    labels.len()
                ),
            }
            .into());
        }
        if let Some(label) = labels.iter().find(|&&label| label >= expected) {
            return Err(ClustererError::AlgorithmFailed {
                detail: format!("cluster label {label} out of range for {expected} embeddings"),
            }
            .into());
        }
        Ok(labels)
    }

    /// Keep centroid construction and speaker mapping outside the measured resegmentation.
    pub(super) fn resegment_turns(
        &self,
        batch: &Clustered,
        overlaps: &[(TimeRange, u8, u8)],
        samples: &[f32],
    ) -> Result<(Vec<SpeakerTurn>, f64), PipelineError> {
        let primary = primary_turns_from_labels(&batch.sources, &batch.labels);
        let centroids = compute_centroids(&batch.embeddings, &batch.labels);
        let cannot_link: Vec<_> = overlaps
            .iter()
            .map(|(_, lo, hi)| (*lo.min(hi), *lo.max(hi)))
            .collect();
        let mapping = self.map_local_to_global(&batch.sources, &batch.labels, &cannot_link);
        let start = std::time::Instant::now();
        let turns = if self.config.resegment_overlap && !overlaps.is_empty() && centroids.len() >= 2
        {
            let inputs = self.build_overlap_inputs(overlaps, &primary, &mapping, samples)?;
            self.resegmenter.resegment(ResegmentInputs {
                primary_turns: &primary,
                speaker_centroids: &centroids,
                overlap_regions: &inputs,
            })?
        } else {
            primary
        };
        Ok((turns, start.elapsed().as_secs_f64()))
    }

    /// Confidence + merge stage: score each turn by averaging the window
    /// confidences (embedding↔centroid cosine, logistic map) whose midpoint
    /// falls inside the turn (fallback: None), then merge adjacent same-speaker
    /// segments within `max_gap`. After merge_segments the per-run confidence
    /// is the mean of present values.
    pub(super) fn merge_with_confidence(
        &self,
        turns: &[SpeakerTurn],
        batch: &Clustered,
    ) -> (Vec<Segment>, Vec<SpeakerTurn>) {
        let Clustered {
            sources,
            labels,
            embeddings,
        } = batch;
        let max_gap = self.config.max_gap_secs as f64;
        let speaker_ids: Vec<SpeakerId> = labels.iter().map(|&l| SpeakerId(l as u32)).collect();
        let window_conf =
            crate::types::segment_confidences_from_embeddings(&speaker_ids, embeddings);
        // Sorted midpoints allow binary search. Unordered inputs use a full scan.
        let mids: Vec<f64> = sources
            .iter()
            .map(|s| (s.time.start + s.time.end) / 2.0)
            .collect();
        let mids_sorted = mids.windows(2).all(|w| w[0] <= w[1]);
        let merged_segments: Vec<Segment> = turns
            .iter()
            .map(|t| {
                let (sum, n) =
                    window_confidence_sum(t, &speaker_ids, &window_conf, &mids, mids_sorted);
                Segment {
                    time: t.time,
                    speaker: Some(t.speaker),
                    confidence: if n > 0 { Some(sum / n as f32) } else { None },
                }
            })
            .collect();
        let merged_segments = merge_segments(merged_segments, max_gap);
        let merged_turns = merged_segments
            .iter()
            .filter_map(|s| Some(SpeakerTurn::new(s.speaker?, s.time)))
            .collect();
        (merged_segments, merged_turns)
    }

    /// Hungarian co-occurrence map from each file-consistent local speaker
    /// index to a global cluster. Only locals that appear as primary segments
    /// participate (inactive locals are never invented — the pyannote-style
    /// "inactive speakers in the similarity matrix" anti-pattern). Cannot-link
    /// pairs from overlap regions are forced onto distinct globals.
    pub(super) fn map_local_to_global(
        &self,
        sources: &[crate::segmentation::RawSegment],
        labels: &[usize],
        cannot_link: &[(u8, u8)],
    ) -> std::collections::HashMap<u8, SpeakerId> {
        // Ablation toggle (ExperimentalConfig::disable_seg_overlap): return an
        // empty map so every overlap region takes the mixed-embedding fallback.
        // Lets the segmentation-derived overlap path be A/B-measured against
        // the legacy path in one binary.
        if self.config.experimental.disable_seg_overlap {
            return std::collections::HashMap::new();
        }
        let local_idx: Vec<u8> = sources.iter().map(|s| s.local_speaker_idx).collect();
        let durations: Vec<f64> = sources.iter().map(|s| s.time.duration()).collect();
        let cooc = crate::clusterer::build_cooccurrence(&local_idx, labels, &durations);
        // Ablation (ExperimentalConfig::majority_local_map): majority vote instead
        // of Hungarian.
        if self.config.experimental.majority_local_map {
            return crate::clusterer::majority_local_to_global(&cooc);
        }
        crate::clusterer::hungarian_local_to_global(&cooc, cannot_link)
    }

    pub(super) fn build_overlap_inputs(
        &self,
        overlap_ranges: &[(TimeRange, u8, u8)],
        primary_turns: &[SpeakerTurn],
        local_to_global: &std::collections::HashMap<u8, SpeakerId>,
        samples: &[f32],
    ) -> Result<Vec<OverlapRegionInput>, PipelineError> {
        let mut out = Vec::with_capacity(overlap_ranges.len());
        for (time, lo, hi) in overlap_ranges {
            let g_lo = local_to_global.get(lo).copied();
            let g_hi = local_to_global.get(hi).copied();

            if let (Some(a), Some(b)) = (g_lo, g_hi) {
                out.push(OverlapRegionInput {
                    time: *time,
                    primary_speaker: a,
                    secondary_speaker: Some(b),
                    embedding: Vec::new(),
                });
                continue;
            }

            let primary = g_lo
                .or(g_hi)
                .unwrap_or_else(|| nearest_speaker(*time, primary_turns));
            if let Some(embedding) = self.overlap_embedding(*time, samples)? {
                out.push(OverlapRegionInput {
                    time: *time,
                    primary_speaker: primary,
                    secondary_speaker: None,
                    embedding,
                });
            }
        }
        Ok(out)
    }

    fn overlap_embedding(
        &self,
        time: TimeRange,
        samples: &[f32],
    ) -> Result<Option<Vec<f32>>, PipelineError> {
        let sample_rate = self.config.sample_rate.get() as f64;
        let start_idx = (time.start * sample_rate) as usize;
        let end_idx = ((time.end * sample_rate) as usize).min(samples.len());
        if end_idx <= start_idx || (end_idx - start_idx) as f64 / sample_rate < MIN_EMBED_SECS {
            return Ok(None);
        }
        let mut emb = self.embedder.embed(&samples[start_idx..end_idx])?;
        self.validate_dimension(&emb)?;
        if !emb.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        l2_normalize(&mut emb);
        Ok(Some(emb))
    }
}

fn nearest_speaker(time: TimeRange, turns: &[SpeakerTurn]) -> SpeakerId {
    let mid = (time.start + time.end) / 2.0;
    let distance = |t: &SpeakerTurn| ((t.time.start + t.time.end) / 2.0 - mid).abs();
    turns
        .iter()
        .find(|t| t.time.start <= time.start && time.end <= t.time.end)
        .or_else(|| {
            turns
                .iter()
                .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        })
        .map_or(SpeakerId(0), |turn| turn.speaker)
}
