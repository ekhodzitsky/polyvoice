use super::*;

fn overlap_inputs_pipeline(embedder: Box<dyn Embedder>) -> Pipeline {
    pipeline_custom(
        custom_cfg(),
        Vec::new(),
        embedder,
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    )
}

#[test]
fn build_overlap_inputs_both_mapped_uses_direct_assignment() {
    let p = overlap_inputs_pipeline(Box::new(MockEmbedder::default()));
    let overlaps = vec![(
        TimeRange {
            start: 0.0,
            end: 1.0,
        },
        0u8,
        1u8,
    )];
    let map: std::collections::HashMap<u8, SpeakerId> = [(0u8, SpeakerId(3)), (1u8, SpeakerId(4))]
        .into_iter()
        .collect();
    let out = p
        .build_overlap_inputs(&overlaps, &[], &map, &vec![0.0_f32; 16000])
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].primary_speaker, SpeakerId(3));
    assert_eq!(out[0].secondary_speaker, Some(SpeakerId(4)));
    assert!(
        out[0].embedding.is_empty(),
        "direct assignment skips the mixed embedding"
    );
}

#[test]
fn build_overlap_inputs_one_mapped_anchors_on_mapped_local() {
    let p = overlap_inputs_pipeline(Box::new(MockEmbedder::default()));
    let overlaps = vec![(
        TimeRange {
            start: 0.0,
            end: 1.0,
        },
        0u8,
        2u8,
    )];
    let map: std::collections::HashMap<u8, SpeakerId> = [(2u8, SpeakerId(5))].into_iter().collect();
    let out = p
        .build_overlap_inputs(&overlaps, &[], &map, &vec![0.0_f32; 16000])
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].primary_speaker, SpeakerId(5));
    assert_eq!(out[0].secondary_speaker, None);
    assert_eq!(
        out[0].embedding.len(),
        192,
        "unmapped side recovered from a mixed-region embedding"
    );
}

#[test]
fn build_overlap_inputs_unmapped_anchors_on_containing_turn() {
    let p = overlap_inputs_pipeline(Box::new(MockEmbedder::default()));
    let overlaps = vec![(
        TimeRange {
            start: 1.0,
            end: 2.0,
        },
        0u8,
        1u8,
    )];
    let turns = vec![turn(7, 0.0, 5.0)];
    let out = p
        .build_overlap_inputs(
            &overlaps,
            &turns,
            &std::collections::HashMap::new(),
            &vec![0.0_f32; 16000 * 5],
        )
        .unwrap();
    assert_eq!(out[0].primary_speaker, SpeakerId(7));
}

#[test]
fn build_overlap_inputs_unmapped_falls_back_to_nearest_turn_midpoint() {
    let p = overlap_inputs_pipeline(Box::new(MockEmbedder::default()));
    let overlaps = vec![(
        TimeRange {
            start: 1.0,
            end: 2.0,
        },
        0u8,
        1u8,
    )];
    // Neither turn contains the overlap (midpoint 1.5): nearest midpoint
    // is the 0–0.8s turn (mid 0.4), not the 10–11s turn (mid 10.5).
    let turns = vec![turn(3, 0.0, 0.8), turn(4, 10.0, 11.0)];
    let out = p
        .build_overlap_inputs(
            &overlaps,
            &turns,
            &std::collections::HashMap::new(),
            &vec![0.0_f32; 16000 * 12],
        )
        .unwrap();
    assert_eq!(out[0].primary_speaker, SpeakerId(3));
}

#[test]
fn build_overlap_inputs_unmapped_without_turns_defaults_to_zero() {
    let p = overlap_inputs_pipeline(Box::new(MockEmbedder::default()));
    let overlaps = vec![(
        TimeRange {
            start: 0.0,
            end: 1.0,
        },
        0u8,
        1u8,
    )];
    let out = p
        .build_overlap_inputs(
            &overlaps,
            &[],
            &std::collections::HashMap::new(),
            &vec![0.0_f32; 16000],
        )
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].primary_speaker, SpeakerId(0));
}

#[test]
fn build_overlap_inputs_skips_out_of_audio_and_too_short_ranges() {
    let p = overlap_inputs_pipeline(Box::new(MockEmbedder::default()));
    let map: std::collections::HashMap<u8, SpeakerId> = [(0u8, SpeakerId(0))].into_iter().collect();
    let overlaps = vec![
        (
            TimeRange {
                start: 5.0,
                end: 6.0,
            },
            0u8,
            1u8,
        ), // beyond the 2s of audio
        (
            TimeRange {
                start: 0.0,
                end: 0.1,
            },
            0u8,
            1u8,
        ), // below MIN_EMBED_SECS
    ];
    let out = p
        .build_overlap_inputs(&overlaps, &[], &map, &vec![0.0_f32; 16000 * 2])
        .unwrap();
    assert!(out.is_empty());
}

#[test]
fn build_overlap_inputs_skips_non_finite_overlap_embedding() {
    let p = overlap_inputs_pipeline(Box::new(NanEmbedder));
    let overlaps = vec![(
        TimeRange {
            start: 0.0,
            end: 1.0,
        },
        0u8,
        1u8,
    )];
    let out = p
        .build_overlap_inputs(
            &overlaps,
            &[],
            &std::collections::HashMap::new(),
            &vec![0.0_f32; 16000],
        )
        .unwrap();
    assert!(out.is_empty());
}

#[test]
fn map_local_to_global_disable_toggle_returns_empty_map() {
    let mut cfg = custom_cfg();
    cfg.experimental.disable_seg_overlap = true;
    let p = pipeline_custom(
        cfg,
        Vec::new(),
        Box::new(MockEmbedder::default()),
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    );
    let sources = vec![
        raw_segment(0.0, 1.0, 0, false),
        raw_segment(2.0, 3.0, 1, false),
    ];
    let map = p.map_local_to_global(&sources, &[0, 1], &[]);
    assert!(map.is_empty());
}

#[test]
fn map_local_to_global_majority_toggle_maps_by_vote() {
    let mut cfg = custom_cfg();
    cfg.experimental.majority_local_map = true;
    let p = pipeline_custom(
        cfg,
        Vec::new(),
        Box::new(MockEmbedder::default()),
        Box::new(MockClusterer::default()),
        Box::new(OverlapResegmenter::default()),
        StageModelIds::default(),
    );
    let sources = vec![
        raw_segment(0.0, 1.0, 0, false),
        raw_segment(1.0, 2.0, 0, false),
        raw_segment(2.0, 3.0, 1, false),
    ];
    // Local 0 co-occurs with cluster 1 for 2s and never with cluster 0;
    // local 1 co-occurs with cluster 0.
    let map = p.map_local_to_global(&sources, &[1, 1, 0], &[]);
    assert_eq!(map.get(&0), Some(&SpeakerId(1)));
    assert_eq!(map.get(&1), Some(&SpeakerId(0)));
}
