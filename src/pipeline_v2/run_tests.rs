use super::*;
use crate::pipeline_v2::mocks::{MockClusterer, MockEmbedder, MockSegmenter, raw_segment};
use crate::resegmentation::OverlapResegmenter;
use crate::types::Profile;

#[test]
fn clean_speech_secs_no_overlap_is_full_duration() {
    let seg = TimeRange {
        start: 1.0,
        end: 3.0,
    };
    assert!((clean_speech_secs(seg, &[]) - 2.0).abs() < 1e-9);
}

#[test]
fn clean_speech_secs_subtracts_merged_overlap() {
    // Two overlapping overlap-regions covering [1,4] inside a 10s segment.
    let seg = TimeRange {
        start: 0.0,
        end: 10.0,
    };
    let ov = [
        (
            TimeRange {
                start: 1.0,
                end: 3.0,
            },
            0u8,
            1u8,
        ),
        (
            TimeRange {
                start: 2.0,
                end: 4.0,
            },
            0u8,
            1u8,
        ),
    ];
    let clean = clean_speech_secs(seg, &ov);
    assert!(
        (clean - 7.0).abs() < 1e-9,
        "merged overlap is 3s so clean=7, got {clean}"
    );
}

#[test]
fn expand_embed_units_none_is_identity() {
    let segs = vec![
        raw_segment(0.0, 5.0, 0, false),
        raw_segment(6.0, 7.0, 1, false),
    ];
    let out = expand_embed_units(&segs, None);
    assert_eq!(out, segs);
}

#[test]
fn expand_embed_units_splits_long_keeps_short() {
    // 5s segment with a 1.5s window (0.75 hop) → several sub-windows, each
    // inheriting the parent's local speaker index and ending at the segment
    // boundary; a 1s segment (< window) stays whole.
    let segs = vec![
        raw_segment(0.0, 5.0, 2, false),
        raw_segment(6.0, 7.0, 1, false),
    ];
    let out = expand_embed_units(&segs, Some(1.5));
    let long: Vec<_> = out.iter().filter(|s| s.local_speaker_idx == 2).collect();
    assert!(
        long.len() >= 4,
        "5s/1.5s should yield >=4 sub-windows, got {}",
        long.len()
    );
    assert!(
        long.iter()
            .all(|s| s.time.start >= 0.0 && s.time.end <= 5.0 + 1e-9)
    );
    assert!(
        long.iter()
            .all(|s| (s.time.end - s.time.start) <= 1.5 + 1e-9)
    );
    assert_eq!(
        long.last().unwrap().time.end,
        5.0,
        "last sub-window ends at the segment boundary"
    );
    // short segment untouched
    let short: Vec<_> = out.iter().filter(|s| s.local_speaker_idx == 1).collect();
    assert_eq!(short.len(), 1);
    assert_eq!(
        short[0].time,
        TimeRange {
            start: 6.0,
            end: 7.0
        }
    );
}

pub(super) fn pipeline_with_segments(segs: Vec<crate::segmentation::RawSegment>) -> Pipeline {
    pipeline_with_embedder(segs, Box::new(MockEmbedder::default()))
}

#[test]
fn pipeline_run_unsupported_sample_rate_returns_err() {
    let p = pipeline_with_segments(vec![raw_segment(0.0, 1.0, 0, false)]);
    let bad = SampleRate::new(8000).unwrap();
    let err = p.run(&vec![0.0_f32; 8000], bad).unwrap_err();
    assert!(matches!(
        err,
        PipelineError::UnsupportedSampleRate { actual: 8000 }
    ));
}

#[test]
fn max_audio_samples_matches_one_hour_at_16khz() {
    // Parity with FFI (`MAX_SAMPLES`) and the WAV ~1 h policy.
    assert_eq!(MAX_AUDIO_SAMPLES, 16_000 * 3_600);
}

#[test]
fn default_config_keeps_the_one_hour_cap() {
    assert_eq!(
        PipelineConfig::default().max_audio_samples,
        MAX_AUDIO_SAMPLES
    );
}

#[test]
fn configured_cap_replaces_the_default() {
    // A lowered cap proves `run` consults the config rather than the constant,
    // without allocating an hour of audio to prove the same thing upward.
    let cfg = PipelineConfig {
        profile: Profile::Custom,
        max_audio_samples: 100,
        ..PipelineConfig::default()
    };
    let p = Pipeline::from_components(
        cfg,
        Box::new(MockSegmenter {
            segments: Vec::new(),
        }),
        Box::new(MockEmbedder::default()),
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    );

    assert!(
        p.run(&[0.0_f32; 100], SampleRate::new(16000).unwrap())
            .is_ok()
    );
    assert!(
        p.run_with_timings(&[0.0_f32; 100], SampleRate::new(16000).unwrap())
            .is_ok()
    );

    let err = p
        .run(&[0.0_f32; 101], SampleRate::new(16000).unwrap())
        .unwrap_err();

    assert!(
        matches!(
            err,
            PipelineError::AudioTooLong {
                actual_samples: 101,
                max_samples: 100,
            }
        ),
        "expected the configured cap to be reported, got {err:?}"
    );
    assert_eq!(
        err.to_string(),
        "audio too long: 101 samples exceeds max 100"
    );
}

#[test]
fn pipeline_run_silence_returns_empty() {
    let p = pipeline_with_segments(Vec::new());
    let result = p
        .run(&vec![0.0_f32; 16000], SampleRate::new(16000).unwrap())
        .unwrap();
    assert!(result.turns.is_empty());
    assert_eq!(result.num_speakers, 0);
    assert_eq!(result.audio.duration_secs, 1.0);
    assert_eq!(result.audio.sample_rate, 16000);
    assert_eq!(result.provenance.profile, p.config().profile.manifest_id());
}

#[test]
fn pipeline_run_reconstruct_without_windows_errors() {
    let mut p = pipeline_with_segments(Vec::new());
    p.config.experimental.reconstruct = true;
    p.config.strict_inference = true;
    let err = p
        .run(&vec![0.0_f32; 16000], SampleRate::new(16000).unwrap())
        .unwrap_err();
    match err {
        PipelineError::Segmentation(SegmentationError::InferenceFailed { window_idx, detail }) => {
            assert_eq!(window_idx, 0);
            assert_eq!(
                detail,
                "reconstruct requires window posteriors; this segmenter has none"
            );
        }
        other => panic!("expected missing-window reconstruct error, got {other:?}"),
    }
}

#[test]
fn pipeline_run_two_segments_one_cluster() {
    let segs = vec![
        raw_segment(0.0, 1.0, 0, false),
        raw_segment(1.5, 2.5, 0, false),
    ];
    let p = pipeline_with_segments(segs);
    let result = p
        .run(&vec![0.0_f32; 16000 * 3], SampleRate::new(16000).unwrap())
        .unwrap();
    assert_eq!(result.num_speakers, 1);
    assert!(!result.turns.is_empty());
    assert_eq!(
        (
            result.provenance.segmenter.as_str(),
            result.provenance.embedder.as_str()
        ),
        ("", "")
    );
}

#[test]
fn pipeline_resegment_overlap_disabled_path_used() {
    let segs = vec![
        raw_segment(0.0, 1.0, 0, true),
        raw_segment(0.0, 1.0, 1, true),
        raw_segment(1.5, 2.5, 0, false),
    ];
    let p = pipeline_with_segments(segs);
    let result = p
        .run(&vec![0.0_f32; 16000 * 3], SampleRate::new(16000).unwrap())
        .unwrap();
    assert!(result.num_speakers <= 1);
}

fn pipeline_with_embedder(
    segs: Vec<crate::segmentation::RawSegment>,
    embedder: Box<dyn Embedder>,
) -> Pipeline {
    pipeline_custom(
        custom_cfg(),
        segs,
        embedder,
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    )
}

/// Records the shortest audio slice the embedder was asked to embed.
struct RecordingEmbedder {
    min_samples_seen: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Embedder for RecordingEmbedder {
    fn dim(&self) -> usize {
        192
    }
    fn embed(&self, audio: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        self.min_samples_seen
            .fetch_min(audio.len(), std::sync::atomic::Ordering::SeqCst);
        let mut v = vec![0.0_f32; 192];
        v[0] = 1.0;
        Ok(v)
    }
}

/// Always emits a non-finite embedding.
struct NanEmbedder;

impl Embedder for NanEmbedder {
    fn dim(&self) -> usize {
        192
    }
    fn embed(&self, _audio: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        let mut v = vec![0.1_f32; 192];
        v[0] = f32::NAN;
        Ok(v)
    }
}

#[test]
fn pipeline_skips_segments_below_min_embed_secs() {
    // One sub-threshold segment (0.05s) and one well above it (1.0s).
    let segs = vec![
        raw_segment(0.0, 0.05, 0, false),
        raw_segment(1.0, 2.0, 0, false),
    ];
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
    let embedder = Box::new(RecordingEmbedder {
        min_samples_seen: counter.clone(),
    });
    let p = pipeline_with_embedder(segs, embedder);
    let _ = p
        .run(&vec![0.0_f32; 16000 * 3], SampleRate::new(16000).unwrap())
        .unwrap();
    let min_seen = counter.load(std::sync::atomic::Ordering::SeqCst);
    // The 0.05s (800-sample) segment must never have reached the embedder.
    assert!(
        min_seen as f64 / 16000.0 >= MIN_EMBED_SECS,
        "shortest embedded slice was {min_seen} samples, below MIN_EMBED_SECS floor"
    );
}

#[test]
fn pipeline_run_non_finite_embeddings_is_an_error() {
    // Two long-enough segments, but the embedder emits NaN for both.
    // A fully non-finite batch is an inference failure, not silence.
    let segs = vec![
        raw_segment(0.0, 1.0, 0, false),
        raw_segment(2.0, 3.0, 0, false),
    ];
    let mut p = pipeline_with_embedder(segs, Box::new(NanEmbedder));
    p.config.strict_inference = true;
    let err = p
        .run(&vec![0.0_f32; 16000 * 4], SampleRate::new(16000).unwrap())
        .unwrap_err();
    assert!(
        matches!(
            err,
            PipelineError::Embedding(EmbedderError::InferenceFailed { ref detail })
                if detail == "every embedding was non-finite"
        ),
        "expected an embedding inference failure, got {err:?}"
    );
}

// Shared fixtures for injected stages.

fn custom_cfg() -> PipelineConfig {
    PipelineConfig {
        profile: Profile::Custom,
        resegment_overlap: false,
        min_speech_secs: 0.0,
        max_gap_secs: 0.0,
        ..PipelineConfig::default()
    }
}

fn pipeline_custom(
    cfg: PipelineConfig,
    segs: Vec<crate::segmentation::RawSegment>,
    embedder: Box<dyn Embedder>,
    clusterer: Box<dyn Clusterer>,
    resegmenter: Box<dyn Resegmenter>,
    model_ids: StageModelIds,
) -> Pipeline {
    Pipeline::from_components(
        cfg,
        Box::new(MockSegmenter { segments: segs }),
        embedder,
        clusterer,
        resegmenter,
        model_ids,
    )
}

fn turn(spk: u32, start: f64, end: f64) -> SpeakerTurn {
    SpeakerTurn {
        speaker: SpeakerId(spk),
        time: TimeRange { start, end },
        text: None,
        stable: true,
    }
}

#[path = "run_tests/compatibility.rs"]
mod compatibility;
#[path = "run_tests/confidence.rs"]
mod confidence;
#[path = "run_tests/contracts.rs"]
mod contracts;
#[path = "run_tests/overlap.rs"]
mod overlap;
#[path = "run_tests/stages.rs"]
mod stages;
