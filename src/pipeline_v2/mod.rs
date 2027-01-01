//! `polyvoice::pipeline_v2` — trait-wired production diarization pipeline
//! (hand-written kernels, or tract when that feature is on).

#[cfg(not(all(
    any(
        feature = "backend-tract",
        all(feature = "segmenter-native", feature = "embedder-native")
    ),
    feature = "local-models",
    feature = "segmentation",
    feature = "embedder",
    feature = "clusterer",
    feature = "resegmentation",
)))]
compile_error!(
    "pipeline_v2 requires local-models (or download) + segmentation + embedder + clusterer \
     + resegmentation and an engine (`backend-tract` or native kernels)"
);

// `builder` and `config` are private: their types are the `pipeline_v2`
// root re-exports below, which is the only path the API freeze names.
mod builder;
mod clusterer_factory;
mod config;
mod embedding;
mod reconstruct;
mod run;
mod turns;

#[allow(clippy::unwrap_used)]
#[cfg(test)]
pub mod mocks;

use crate::clusterer::{Clusterer, ClustererError};
use crate::embedder::{Embedder, EmbedderError, apply_overlap_mask};
use crate::models::RegistryError;
use crate::resegmentation::{
    OverlapRegionInput, ResegmentError, ResegmentInputs, Resegmenter, compute_centroids,
    extract_overlap_time_ranges,
};
use crate::segmentation::{SegmentationError, Segmenter, WindowOutput};
use crate::types::{DiarizationResult, SampleRate, Segment, SpeakerId, SpeakerTurn, TimeRange};
use crate::utils::{l2_normalize, merge_segments};

pub use builder::{ConfigError, PipelineBuilder};
pub use config::{ClustererKind, ExecutionProvider, ExperimentalConfig, PipelineConfig};

/// Wall-clock seconds per pipeline stage, from [`Pipeline::run_with_timings`].
/// In pipeline v2 voice-activity detection is part of the powerset segmenter,
/// so there is no separate VAD stage.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct StageTimings {
    pub segmentation_secs: f64,
    pub embedding_secs: f64,
    pub clustering_secs: f64,
    pub resegmentation_secs: f64,
}

/// Minimum segment length (seconds) accepted for embedding. WeSpeaker ResNet34
/// downsamples the time axis ~8×, so a segment shorter than ~0.11s (≈10 fbank
/// frames at win=400/hop=160) leaves ≤1 frame after downsampling and the
/// temporal statistics-pooling std collapses to sqrt(≈0) → NaN. Empirically the
/// clean boundary is 0.119s; 0.20s keeps a safe margin while still feeding the
/// clusterer every segment below the 0.25s min_speech output filter.
const MIN_EMBED_SECS: f64 = 0.20;

/// Unmasked speech inside `seg` after subtracting merged overlap intervals.
fn clean_speech_secs(seg: TimeRange, overlap_ranges: &[(TimeRange, u8, u8)]) -> f64 {
    let dur = seg.duration();
    if dur <= 0.0 {
        return 0.0;
    }
    let mut iv: Vec<(f64, f64)> = overlap_ranges
        .iter()
        .filter_map(|(ot, _, _)| {
            let lo = ot.start.max(seg.start);
            let hi = ot.end.min(seg.end);
            (hi > lo).then_some((lo, hi))
        })
        .collect();
    if iv.is_empty() {
        return dur;
    }
    iv.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(iv.len());
    for (s, e) in iv {
        match merged.last_mut() {
            Some((_, me)) if s <= *me => *me = (*me).max(e),
            _ => merged.push((s, e)),
        }
    }
    let overlapped: f64 = merged.iter().map(|(s, e)| e - s).sum();
    (dur - overlapped).max(0.0)
}

/// Expand primary segments into embedding units. With `window = None` each
/// segment is one unit (sparse, one embedding per segment). With `Some(w)` each
/// segment longer than `w` is split into `w`-second sub-windows hopped by `w/2`
/// (dense, legacy-style), every sub-window inheriting the segment's local speaker
/// index; sub-`w` segments stay whole. The returned units are owned clones so
/// downstream zips by sub-window time.
fn expand_embed_units(
    segs: &[crate::segmentation::RawSegment],
    window: Option<f32>,
) -> Vec<crate::segmentation::RawSegment> {
    let w = match window {
        Some(w) if w > 0.0 => w as f64,
        _ => return segs.to_vec(),
    };
    let hop = (w / 2.0).max(0.05);
    let mut out = Vec::with_capacity(segs.len());
    for seg in segs {
        if seg.time.end - seg.time.start <= w {
            out.push(seg.clone());
            continue;
        }
        let mut t = seg.time.start;
        loop {
            let end = (t + w).min(seg.time.end);
            let mut sub = seg.clone();
            sub.time = TimeRange { start: t, end };
            out.push(sub);
            if end >= seg.time.end {
                break;
            }
            t += hop;
        }
    }
    out
}

/// Zip each surviving source segment with its cluster label into a turn.
/// Sources, not primary segments: dropped segments produced no embedding and
/// have no label, so the zip must stay parallel to the embeddings.
fn primary_turns_from_labels(
    sources: &[crate::segmentation::RawSegment],
    labels: &[usize],
) -> Vec<SpeakerTurn> {
    sources
        .iter()
        .zip(labels.iter())
        .map(|(seg, &lbl)| SpeakerTurn {
            speaker: SpeakerId(lbl as u32),
            time: seg.time,
            text: None,
            stable: true,
        })
        .collect()
}

/// Sum and count of the window confidences contributing to one turn: windows
/// labeled as the turn's speaker whose midpoint falls in
/// `[turn.start, turn.end)`. Contributions accumulate in ascending window
/// order, so the f32 sum is identical whether the candidate range is located
/// by binary search (`mids_sorted = true`) or by scanning every window.
fn window_confidence_sum(
    turn: &SpeakerTurn,
    speaker_ids: &[SpeakerId],
    window_conf: &[f32],
    mids: &[f64],
    mids_sorted: bool,
) -> (f32, u32) {
    let candidates = if mids_sorted {
        // Non-decreasing midpoints: the windows that can match the midpoint
        // predicate form one contiguous range — binary-search its bounds
        // instead of scanning every window. The per-window predicate below is
        // still evaluated, keeping one code path for both modes.
        let lo = mids.partition_point(|&m| m < turn.time.start);
        let hi = mids.partition_point(|&m| m < turn.time.end);
        lo..hi
    } else {
        0..mids.len()
    };
    let mut sum = 0.0f32;
    let mut n = 0u32;
    for i in candidates {
        if speaker_ids.get(i).copied() != Some(turn.speaker) {
            continue;
        }
        if mids[i] >= turn.time.start
            && mids[i] < turn.time.end
            && let Some(&c) = window_conf.get(i)
        {
            sum += c;
            n += 1;
        }
    }
    (sum, n)
}

/// Default cap on PCM length accepted by [`Pipeline::run`] / [`Pipeline::run_with_timings`].
/// Matches the C FFI (`MAX_SAMPLES`) and the WAV loader's ~1-hour policy so library
/// and Python callers cannot unbounded-allocate on untrusted buffers.
///
/// This is the default of [`PipelineConfig::max_audio_samples`], which a Rust
/// caller can raise when it controls the audio's provenance. The C FFI and the
/// WAV loader retain their independent one-hour limits.
pub const MAX_AUDIO_SAMPLES: usize = 16_000 * 3_600;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PipelineError {
    #[error("audio sample rate {actual} unsupported, expected 16000")]
    UnsupportedSampleRate { actual: u32 },
    #[error("audio too long: {actual_samples} samples exceeds max {max_samples}")]
    AudioTooLong {
        actual_samples: usize,
        max_samples: usize,
    },
    #[error("segmentation failed: {0}")]
    Segmentation(#[from] SegmentationError),
    #[error("embedding failed: {0}")]
    Embedding(#[from] EmbedderError),
    #[error("clustering failed: {0}")]
    Clustering(#[from] ClustererError),
    #[error("resegmentation failed: {0}")]
    Resegment(#[from] ResegmentError),
    #[error("config error: {0}")]
    Config(#[from] ConfigError),
    #[error("model registry error: {0}")]
    Registry(#[from] RegistryError),
}

/// Segmenter and embedder registry ids the stage loader opened.
/// Both stay empty when components were injected without a registry.
#[derive(Default)]
pub(crate) struct StageModelIds {
    segmenter: String,
    embedder: String,
}

impl StageModelIds {
    pub(crate) fn new(segmenter: &str, embedder: &str) -> Self {
        Self {
            segmenter: segmenter.to_owned(),
            embedder: embedder.to_owned(),
        }
    }
}

pub struct Pipeline {
    config: PipelineConfig,
    segmenter: Box<dyn Segmenter>,
    embedder: Box<dyn Embedder>,
    clusterer: Box<dyn Clusterer>,
    resegmenter: Box<dyn Resegmenter>,
    model_ids: StageModelIds,
    /// When `Some(secs)`, overlap-mask the embedding chunk only if it has at
    /// least that much unmasked speech; otherwise embed the raw chunk.
    /// `None` always masks (production default).
    clean_mask_fallback_secs: Option<f64>,
    /// When true, VBx's short-segment filter sees unmasked (clean) duration
    /// instead of the raw segment length, so overlap zeros do not inflate
    /// the 1.6 s keep-threshold.
    filter_clean_duration: bool,
}

/// Drops kernel activation scratch after each file so TLS-style high-water
/// buffers are not pinned for the process lifetime. No-op without native
/// kernels. Never madvise(DONTNEED) on weight maps.
struct KernelScratchReclaim;

impl Drop for KernelScratchReclaim {
    fn drop(&mut self) {
        #[cfg(any(feature = "embedder-native", feature = "segmenter-native"))]
        polyvoice_kernels::reclaim_scratch();
    }
}

impl Pipeline {
    pub fn builder() -> PipelineBuilder {
        PipelineBuilder::new()
    }

    pub(crate) fn from_components(
        config: PipelineConfig,
        segmenter: Box<dyn Segmenter>,
        embedder: Box<dyn Embedder>,
        clusterer: Box<dyn Clusterer>,
        resegmenter: Box<dyn Resegmenter>,
        model_ids: StageModelIds,
    ) -> Self {
        let (clean_mask_fallback_secs, filter_clean_duration) =
            clusterer_factory::scoring_chain_mask_env();
        Self {
            config,
            segmenter,
            embedder,
            clusterer,
            resegmenter,
            model_ids,
            clean_mask_fallback_secs,
            filter_clean_duration,
        }
    }

    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Provenance for a finished run. `version` stays empty so
    /// `DiarizationResult::with_provenance` keeps the version from `new`.
    fn recorded_provenance(&self) -> crate::types::Provenance {
        let clusterer = match self.config.clusterer {
            _ if self.config.profile == crate::types::Profile::Custom => "",
            ClustererKind::Vbx => "vbx",
            ClustererKind::Ahc { .. } => "ahc",
            ClustererKind::NmeSc => "nme-sc",
        };
        crate::types::Provenance {
            profile: self.config.profile.manifest_id().to_owned(),
            segmenter: self.model_ids.segmenter.clone(),
            embedder: self.model_ids.embedder.clone(),
            clusterer: clusterer.to_owned(),
            ..Default::default()
        }
    }
}

#[allow(clippy::unwrap_used)]
#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
