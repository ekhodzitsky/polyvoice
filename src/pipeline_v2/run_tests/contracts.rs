use super::*;
use proptest::prelude::*;

/// Records the L2 norms of the embeddings the clusterer receives, and
/// opts into raw (non-L2-normalized) embeddings like a PLDA backend.
struct NormRecordingClusterer {
    norms: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
}

impl Clusterer for NormRecordingClusterer {
    fn cluster(&self, embeddings: &[Vec<f32>]) -> Result<Vec<usize>, ClustererError> {
        let mut g = self.norms.lock().unwrap();
        for e in embeddings {
            g.push(e.iter().map(|v| v * v).sum::<f32>().sqrt());
        }
        Ok(vec![0; embeddings.len()])
    }
    fn max_clusters(&self) -> usize {
        16
    }
    fn wants_raw_embeddings(&self) -> bool {
        true
    }
}

#[test]
fn pipeline_raw_embeddings_clusterer_receives_unnormalized_vectors() {
    let norms = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let clusterer = NormRecordingClusterer {
        norms: norms.clone(),
    };
    // Non-unit embedding: magnitude 2 along axis 0.
    let mut v = vec![0.0_f32; 192];
    v[0] = 2.0;
    let p = pipeline_custom(
        custom_cfg(),
        vec![raw_segment(0.0, 1.0, 0, false)],
        Box::new(MockEmbedder { embedding: v }),
        Box::new(clusterer),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    );
    let _ = p
        .run(&vec![0.0_f32; 16000 * 2], SampleRate::new(16000).unwrap())
        .unwrap();
    let norms = norms.lock().unwrap();
    assert_eq!(norms.len(), 1);
    assert!(
        (norms[0] - 2.0).abs() < 1e-4,
        "raw embedding scale must be preserved, got norm {}",
        norms[0]
    );
}

#[test]
fn merge_with_confidence_handles_unsorted_sources() {
    // Sources out of time order force the full-scan confidence path.
    let p = pipeline_with_segments(Vec::new());
    let sources = vec![
        raw_segment(2.0, 3.0, 0, false),
        raw_segment(0.0, 1.0, 0, false),
    ];
    let labels = vec![0usize, 1];
    let embeddings = vec![vec![1.0_f32, 0.0], vec![0.0_f32, 1.0]];
    let turns = vec![turn(0, 2.0, 3.0), turn(1, 0.0, 1.0)];
    let (segments, merged_turns) = p.merge_with_confidence(
        &turns,
        &turns::Clustered {
            sources,
            labels,
            embeddings,
        },
    );
    assert_eq!(segments.len(), 2);
    assert_eq!(merged_turns.len(), 2);
    assert!(segments.iter().all(|s| s.confidence.is_some()));
}

#[test]
fn pipeline_error_display_covers_all_variants() {
    let cases: Vec<(PipelineError, &str)> = vec![
        (
            PipelineError::UnsupportedSampleRate { actual: 8000 },
            "8000",
        ),
        (
            PipelineError::AudioTooLong {
                actual_samples: MAX_AUDIO_SAMPLES + 1,
                max_samples: MAX_AUDIO_SAMPLES,
            },
            "too long",
        ),
        (
            PipelineError::Segmentation(SegmentationError::AudioTooShort {
                actual_secs: 0.0,
                min_secs: 0.1,
            }),
            "segmentation failed",
        ),
        (
            PipelineError::Embedding(EmbedderError::InferenceFailed {
                detail: "x".to_owned(),
            }),
            "embedding failed",
        ),
        (
            PipelineError::Clustering(ClustererError::TooFewEmbeddings { actual: 1, min: 2 }),
            "clustering failed",
        ),
        (
            PipelineError::Resegment(ResegmentError::MissingPrimaryCentroid {
                index: 0,
                primary: SpeakerId(0),
            }),
            "resegmentation failed",
        ),
        (
            PipelineError::Config(ConfigError::RegistryInCustomProfile),
            "config error",
        ),
        (
            PipelineError::Registry(RegistryError::ModelNotFound {
                model_id: "m".to_owned(),
            }),
            "model registry error",
        ),
    ];
    for (err, needle) in cases {
        assert!(
            err.to_string().contains(needle),
            "`{err}` missing `{needle}`"
        );
    }
}

// Pipeline output turns must be monotonically ordered by start time
// regardless of input segment order.
proptest! {
    #[test]
    fn pipeline_turns_are_monotonically_ordered(
        segments in prop::collection::vec(
            (0.0f64..=10.0, 0.0f64..=10.0, 0u8..=2u8, prop::bool::ANY),
            0..=20usize,
        ),
    ) {
        let segs: Vec<_> = segments
            .into_iter()
            .map(|(s, e, spk, overlap)| {
                let (start, end) = if s < e { (s, e) } else { (e, s) };
                raw_segment(start, end, spk, overlap)
            })
            .collect();
        let p = pipeline_with_segments(segs);
        let result = p
            .run(&vec![0.0_f32; 16000 * 10], SampleRate::new(16000).unwrap())
            .unwrap();

        for i in 1..result.turns.len() {
            assert!(
                result.turns[i - 1].time.start <= result.turns[i].time.start,
                "turns must be monotonically ordered by start time"
            );
        }
    }
}

#[test]
fn builder_accepts_a_cap_above_one_hour() {
    let p = Pipeline::builder()
        .profile(Profile::Custom)
        .max_audio_samples(MAX_AUDIO_SAMPLES * 2)
        .with_segmenter(Box::new(MockSegmenter {
            segments: Vec::new(),
        }))
        .with_embedder(Box::new(MockEmbedder::default()))
        .with_clusterer(Box::new(MockClusterer::default()))
        .build()
        .unwrap();
    assert_eq!(p.config().max_audio_samples, MAX_AUDIO_SAMPLES * 2);
}

#[test]
fn zero_audio_cap_accepts_only_empty_input() {
    let mut p = pipeline_with_segments(Vec::new());
    p.config.max_audio_samples = 0;
    let sr = SampleRate::new(16000).unwrap();
    assert!(p.run(&[], sr).is_ok());
    assert!(matches!(
        p.run_with_timings(&[0.0], sr),
        Err(PipelineError::AudioTooLong {
            actual_samples: 1,
            max_samples: 0
        })
    ));
}
