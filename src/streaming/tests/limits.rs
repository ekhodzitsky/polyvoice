use super::*;

const ONE_HOUR: usize = 16_000 * 3_600;

#[test]
fn default_pipeline_continues_past_one_hour_after_flush() {
    for mut p in [pipeline(), pipeline_preset(LatencyPreset::Balanced)] {
        p.total_frames = ONE_HOUR / p.frame_size;
        let room = ONE_HOUR % p.frame_size;
        p.feed(&vec![0.0; room]).unwrap();
        p.flush().unwrap();
        p.feed(&vec![0.0; p.frame_size]).unwrap();
        assert!(p.total_frames * p.frame_size > ONE_HOUR);
    }
}

#[test]
fn feed_rejects_when_accepted_samples_would_pass_one_hour_cap() {
    // Simulate the boundary without allocating an hour of audio.
    let mut p = pipeline().with_max_audio_samples(ONE_HOUR);
    p.total_frames = ONE_HOUR / p.frame_size;
    let room = ONE_HOUR % p.frame_size;
    assert!(p.feed(&vec![0.0; room]).unwrap().is_empty());
    assert_eq!(p.vad_buffer.len(), room);

    let err = p.feed(&[0.0]).unwrap_err();
    assert!(!err.is_resource_exhausted());
    let msg = err.to_string();
    match err {
        StreamingError::InvalidParams { detail } => {
            assert_eq!(
                detail,
                format!(
                    "audio too long: {} samples exceeds max {ONE_HOUR}",
                    ONE_HOUR + 1
                )
            );
            assert_eq!(msg, format!("invalid streaming params: {detail}"));
        }
        other => panic!("expected InvalidParams, got {other:?}"),
    }
    assert_eq!(p.vad_buffer.len(), room);
    assert_eq!(p.total_frames, ONE_HOUR / p.frame_size);
    assert!(p.turns().is_empty());
}

#[test]
fn cap_counts_partial_frames_and_flush_keeps_completed_frames() {
    let mut p = pipeline().with_max_audio_samples(515);
    p.feed(&[0.0; 512]).unwrap();
    p.feed(&[0.25; 2]).unwrap();
    assert!(matches!(
        p.feed(&[0.5; 2]),
        Err(StreamingError::InvalidParams { .. })
    ));
    assert_eq!(p.vad_buffer, [0.25; 2]);
    p.feed(&[0.5]).unwrap();
    assert_eq!(p.vad_buffer, [0.25, 0.25, 0.5]);
    p.flush().unwrap();
    assert_eq!(p.total_frames, 1);
    assert!(p.vad_buffer.is_empty());
    assert!(p.feed(&[0.0; 4]).is_err());
    p.feed(&[0.0; 3]).unwrap();
}

#[test]
fn zero_cap_accepts_only_empty_input() {
    let mut p = pipeline().with_max_audio_samples(0);
    assert!(p.feed(&[]).unwrap().is_empty());
    assert!(matches!(
        p.feed(&[0.0]),
        Err(StreamingError::InvalidParams { .. })
    ));
    assert!(p.vad_buffer.is_empty());
    assert_eq!(p.total_frames, 0);
}

#[test]
fn sample_count_overflow_rejects_before_buffering_even_without_limit() {
    let mut p = pipeline();
    for frames in [usize::MAX, usize::MAX / p.frame_size] {
        p.total_frames = frames;
        let err = p.feed(&vec![0.0; p.frame_size]).unwrap_err();
        assert!(
            matches!(err, StreamingError::InvalidParams { detail } if detail.contains("overflow"))
        );
        assert!(p.vad_buffer.is_empty());
        assert_eq!(p.total_frames, frames);
    }
}
