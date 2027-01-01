use super::*;

/// The binary-search fast path (sorted mids) and the full-scan fallback
/// must both agree with a naive per-turn scan — same contributing windows,
/// same accumulation order, bit-identical sums.
#[test]
fn window_confidence_sum_matches_naive_scan() {
    fn naive(
        turn: &SpeakerTurn,
        speaker_ids: &[SpeakerId],
        window_conf: &[f32],
        mids: &[f64],
    ) -> (f32, u32) {
        let mut sum = 0.0f32;
        let mut n = 0u32;
        for (i, &mid) in mids.iter().enumerate() {
            if speaker_ids.get(i).copied() != Some(turn.speaker) {
                continue;
            }
            if mid >= turn.time.start
                && mid < turn.time.end
                && let Some(&c) = window_conf.get(i)
            {
                sum += c;
                n += 1;
            }
        }
        (sum, n)
    }

    let speaker_ids = vec![
        SpeakerId(0),
        SpeakerId(1),
        SpeakerId(0),
        SpeakerId(0),
        SpeakerId(1),
    ];
    let window_conf = vec![0.9, 0.8, 0.7, 0.6, 0.5];
    let sorted_mids = vec![0.5, 1.0, 1.5, 2.5, 3.5];
    // Same values, shuffled: not non-decreasing, fallback path only.
    let unsorted_mids = vec![1.5, 0.5, 3.5, 1.0, 2.5];

    let cases = [
        // Boundaries: mid == start is included, mid == end is excluded.
        SpeakerTurn {
            speaker: SpeakerId(0),
            time: TimeRange {
                start: 0.5,
                end: 2.5,
            },
            text: None,
            stable: true,
        },
        // No window of the right speaker in range → (0.0, 0).
        SpeakerTurn {
            speaker: SpeakerId(1),
            time: TimeRange {
                start: 1.6,
                end: 2.4,
            },
            text: None,
            stable: true,
        },
        // Range outside every midpoint.
        SpeakerTurn {
            speaker: SpeakerId(0),
            time: TimeRange {
                start: 10.0,
                end: 11.0,
            },
            text: None,
            stable: true,
        },
    ];

    for turn in &cases {
        let expected = naive(turn, &speaker_ids, &window_conf, &sorted_mids);
        assert_eq!(
            window_confidence_sum(turn, &speaker_ids, &window_conf, &sorted_mids, true),
            expected,
            "sorted fast path disagrees with naive scan"
        );
        assert_eq!(
            window_confidence_sum(turn, &speaker_ids, &window_conf, &sorted_mids, false),
            expected,
            "full-scan path disagrees with naive scan"
        );
        let expected_unsorted = naive(turn, &speaker_ids, &window_conf, &unsorted_mids);
        assert_eq!(
            window_confidence_sum(turn, &speaker_ids, &window_conf, &unsorted_mids, false),
            expected_unsorted,
            "unsorted full-scan path disagrees with naive scan"
        );
    }
}
