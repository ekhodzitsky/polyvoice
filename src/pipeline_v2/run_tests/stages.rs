use super::*;

/// Segmenter that always fails.
struct FailingSegmenter;

impl Segmenter for FailingSegmenter {
    fn segment(
        &self,
        _audio: &[f32],
    ) -> Result<Vec<crate::segmentation::RawSegment>, SegmentationError> {
        Err(SegmentationError::AudioTooShort {
            actual_secs: 0.0,
            min_secs: 0.1,
        })
    }
    fn max_local_speakers(&self) -> usize {
        3
    }
    fn supports_overlap(&self) -> bool {
        true
    }
}

/// Embedder that always fails.
struct FailingEmbedder;

impl Embedder for FailingEmbedder {
    fn dim(&self) -> usize {
        192
    }
    fn embed(&self, _audio: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        Err(EmbedderError::InferenceFailed {
            detail: "boom".to_owned(),
        })
    }
}

/// Resegmenter that always fails.
struct FailingResegmenter;

impl Resegmenter for FailingResegmenter {
    fn resegment(&self, _inputs: ResegmentInputs<'_>) -> Result<Vec<SpeakerTurn>, ResegmentError> {
        Err(ResegmentError::MissingPrimaryCentroid {
            index: 0,
            primary: SpeakerId(0),
        })
    }
}

/// Two solo segments (locals `solo.0`, `solo.1`) plus an overlap pair
/// (locals `overlap.0`, `overlap.1`) at 1.5–2.0s; the clusterer maps the
/// two solo embeddings to distinct clusters.
fn overlap_pipeline(
    resegmenter: Box<dyn Resegmenter>,
    solo: (u8, u8),
    overlap: (u8, u8),
) -> Pipeline {
    let segs = vec![
        raw_segment(0.0, 1.0, solo.0, false),
        raw_segment(1.5, 2.0, overlap.0, true),
        raw_segment(1.5, 2.0, overlap.1, true),
        raw_segment(2.5, 3.5, solo.1, false),
    ];
    let mut cfg = custom_cfg();
    cfg.resegment_overlap = true;
    pipeline_custom(
        cfg,
        segs,
        Box::new(MockEmbedder::default()),
        Box::new(MockClusterer { labels: vec![0, 1] }),
        resegmenter,
        StageModelIds::default(),
    )
}

#[test]
fn expand_embed_units_nonpositive_window_is_identity() {
    let segs = vec![raw_segment(0.0, 5.0, 0, false)];
    assert_eq!(expand_embed_units(&segs, Some(0.0)), segs);
    assert_eq!(expand_embed_units(&segs, Some(-1.0)), segs);
}

#[test]
fn pipeline_builder_and_config_accessors() {
    let _builder = Pipeline::builder();
    let p = pipeline_with_segments(Vec::new());
    assert_eq!(p.config().profile, Profile::Custom);
}

#[test]
fn stage_timings_serialize_and_run_reports_them() {
    let t = StageTimings {
        segmentation_secs: 1.0,
        embedding_secs: 2.0,
        clustering_secs: 3.0,
        resegmentation_secs: 4.0,
    };
    let json = serde_json::to_string(&t).unwrap();
    assert!(json.contains("segmentation_secs"));
    assert!(json.contains("resegmentation_secs"));

    let p = pipeline_with_segments(vec![raw_segment(0.0, 1.0, 0, false)]);
    let (_result, timings) = p
        .run_with_timings(&vec![0.0_f32; 16000 * 2], SampleRate::new(16000).unwrap())
        .unwrap();
    assert!(timings.segmentation_secs >= 0.0);
    assert!(timings.embedding_secs >= 0.0);
    assert!(timings.clustering_secs >= 0.0);
    assert!(timings.resegmentation_secs >= 0.0);
}

#[test]
fn pipeline_run_segmentation_error_propagates() {
    let p = Pipeline::from_components(
        custom_cfg(),
        Box::new(FailingSegmenter),
        Box::new(MockEmbedder::default()),
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    );
    let err = p
        .run(&vec![0.0_f32; 16000], SampleRate::new(16000).unwrap())
        .unwrap_err();
    assert!(matches!(err, PipelineError::Segmentation(_)));
}

#[test]
fn pipeline_run_embedding_error_propagates() {
    let p = pipeline_custom(
        custom_cfg(),
        vec![raw_segment(0.0, 1.0, 0, false)],
        Box::new(FailingEmbedder),
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    );
    let err = p
        .run(&vec![0.0_f32; 16000 * 2], SampleRate::new(16000).unwrap())
        .unwrap_err();
    assert!(matches!(err, PipelineError::Embedding(_)));
}

#[test]
fn pipeline_run_clustering_error_propagates() {
    // Two embeddings but only one canned label → length-mismatch error.
    let p = pipeline_custom(
        custom_cfg(),
        vec![
            raw_segment(0.0, 1.0, 0, false),
            raw_segment(2.0, 3.0, 0, false),
        ],
        Box::new(MockEmbedder::default()),
        Box::new(MockClusterer { labels: vec![0] }),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    );
    let err = p
        .run(&vec![0.0_f32; 16000 * 4], SampleRate::new(16000).unwrap())
        .unwrap_err();
    assert!(matches!(err, PipelineError::Clustering(_)));
}

#[test]
fn pipeline_run_resegment_error_propagates() {
    let p = overlap_pipeline(Box::new(FailingResegmenter), (0, 1), (0, 1));
    let err = p
        .run(&vec![0.0_f32; 16000 * 4], SampleRate::new(16000).unwrap())
        .unwrap_err();
    assert!(matches!(err, PipelineError::Resegment(_)));
}

#[test]
fn pipeline_run_overlap_direct_assignment_when_both_locals_map() {
    let p = overlap_pipeline(Box::new(OverlapResegmenter::default()), (0, 1), (0, 1));
    let result = p
        .run(&vec![0.0_f32; 16000 * 4], SampleRate::new(16000).unwrap())
        .unwrap();
    assert_eq!(result.num_speakers, 2);
    // The overlap region 1.5–2.0s is emitted for both speakers.
    for spk in [0u32, 1] {
        assert!(
            result.turns.iter().any(|t| t.speaker.0 == spk
                && t.time.start <= 1.5 + 1e-9
                && t.time.end >= 2.0 - 1e-9),
            "speaker {spk} missing a turn covering the overlap region"
        );
    }
}

#[test]
fn pipeline_run_overlap_mixed_embedding_fallback_when_local_unmapped() {
    // Overlap locals are (0, 2) but local 2 never appears solo, so its
    // global identity is unknown and the mixed-region embedding fallback
    // recovers the second speaker from the nearest non-primary centroid.
    let p = overlap_pipeline(Box::new(OverlapResegmenter::default()), (0, 1), (0, 2));
    let result = p
        .run(&vec![0.0_f32; 16000 * 4], SampleRate::new(16000).unwrap())
        .unwrap();
    assert_eq!(result.num_speakers, 2);
}

#[test]
fn pipeline_run_dense_embed_window_splits_long_segments() {
    let mut cfg = custom_cfg();
    cfg.profile = Profile::Balanced;
    cfg.embed_window_secs = Some(0.5);
    let p = pipeline_custom(
        cfg,
        vec![raw_segment(0.0, 2.0, 0, false)],
        Box::new(MockEmbedder::default()),
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::new("powerset_int8", "resnet34_int8"),
    );
    let result = p
        .run(&vec![0.0_f32; 16000 * 3], SampleRate::new(16000).unwrap())
        .unwrap();
    assert_eq!(result.num_speakers, 1);
    assert!(!result.turns.is_empty());
    assert_eq!(result.provenance.segmenter, "powerset_int8");
    assert_eq!(result.provenance.embedder, "resnet34_int8");
    let clusterer_id = match p.config().clusterer {
        ClustererKind::Vbx => "vbx",
        ClustererKind::Ahc { .. } => "ahc",
        ClustererKind::NmeSc => "nme-sc",
    };
    assert_eq!(result.provenance.clusterer, clusterer_id);
    assert!(!result.provenance.version.is_empty());
    assert_eq!(result.provenance.profile, p.config().profile.manifest_id());
}
