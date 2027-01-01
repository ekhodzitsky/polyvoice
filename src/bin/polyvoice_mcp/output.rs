//! Preserve the original concise and detailed wire formats alongside canonical output.
use polyvoice::types::DiarizationResult;
use schemars::JsonSchema;
use serde::Serialize;

pub(super) const CANONICAL: &str = "canonical";

#[derive(Debug, Serialize, JsonSchema)]
struct SpeakerRollup {
    /// Canonical speaker label, e.g. "SPEAKER_00".
    label: String,
    /// Numeric speaker id.
    id: u32,
    /// Total speech attributed to this speaker, in seconds.
    total_speech_s: f64,
    /// Number of turns for this speaker.
    turn_count: usize,
}

#[derive(Debug, Serialize, JsonSchema)]
struct TimeDto {
    /// Start time in seconds.
    start: f64,
    /// End time in seconds.
    end: f64,
}

#[derive(Debug, Serialize, JsonSchema)]
struct SegmentDto {
    /// Time range of the segment.
    time: TimeDto,
    /// Numeric speaker id, or null if unassigned.
    speaker: Option<u32>,
    /// Assignment confidence, or null.
    confidence: Option<f32>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct CanonicalTurn {
    /// Numeric speaker id.
    speaker: u32,
    /// Canonical speaker label, e.g. "SPEAKER_00".
    label: String,
    /// Numeric speaker id (same value as `speaker`).
    speaker_id: u32,
    /// Turn start, seconds from the beginning of the audio.
    start: f64,
    /// Turn end, seconds from the beginning of the audio.
    end: f64,
    /// Turn time range. `start`/`end` match the flat keys above.
    time: TimeDto,
}

#[derive(Debug, Serialize, JsonSchema)]
struct AudioDto {
    /// Audio duration in seconds.
    duration_secs: f64,
    /// Sample rate in Hz.
    sample_rate: u32,
}

#[derive(Debug, Serialize, JsonSchema)]
struct ProvenanceDto {
    /// Crate version that produced the result.
    version: String,
    /// Profile id, or empty if not recorded.
    profile: String,
    /// Segmentation/VAD model id, or empty.
    segmenter: String,
    /// Embedding model id, or empty.
    embedder: String,
    /// Clustering backend id, or empty.
    clusterer: String,
}

#[derive(Debug, Serialize, JsonSchema)]
struct DetailedTurn {
    speaker: String,
    speaker_id: u32,
    start: f64,
    end: f64,
}

#[derive(Debug, Serialize, JsonSchema)]
#[serde(untagged)]
enum Turns {
    Detailed(Vec<DetailedTurn>),
    Canonical(Vec<CanonicalTurn>),
}

#[derive(Debug, Serialize, JsonSchema)]
pub(super) struct DiarizeOutput {
    schema_version: String,
    num_speakers: usize,
    duration_s: f64,
    speakers: Vec<SpeakerRollup>,
    /// Detailed uses string speaker labels. Canonical uses numeric ids and a separate label.
    #[serde(skip_serializing_if = "Option::is_none")]
    turns: Option<Turns>,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<SegmentDto>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<AudioDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provenance: Option<ProvenanceDto>,
}

pub(super) fn project(result: &DiarizationResult, verbosity: Option<&str>) -> DiarizeOutput {
    let canonical = verbosity == Some(CANONICAL);
    let speakers = result
        .speakers
        .iter()
        .map(|s| SpeakerRollup {
            label: s.label.clone(),
            id: s.id,
            total_speech_s: s.total_speech_s,
            turn_count: s.turn_count,
        })
        .collect();
    DiarizeOutput {
        schema_version: result.schema_version.clone(),
        num_speakers: result.num_speakers,
        duration_s: result.audio.duration_secs,
        speakers,
        turns: project_turns(result, verbosity),
        segments: canonical.then(|| project_segments(result)),
        audio: canonical.then_some(AudioDto {
            duration_secs: result.audio.duration_secs,
            sample_rate: result.audio.sample_rate,
        }),
        provenance: canonical.then(|| ProvenanceDto {
            version: result.provenance.version.clone(),
            profile: result.provenance.profile.clone(),
            segmenter: result.provenance.segmenter.clone(),
            embedder: result.provenance.embedder.clone(),
            clusterer: result.provenance.clusterer.clone(),
        }),
    }
}

fn project_turns(result: &DiarizationResult, verbosity: Option<&str>) -> Option<Turns> {
    let turns = result.turns.iter();
    match verbosity {
        Some("detailed") => Some(Turns::Detailed(
            turns
                .map(|t| DetailedTurn {
                    speaker: t.speaker.to_string(),
                    speaker_id: t.speaker.0,
                    start: t.time.start,
                    end: t.time.end,
                })
                .collect(),
        )),
        Some(CANONICAL) => Some(Turns::Canonical(
            turns
                .map(|t| CanonicalTurn {
                    speaker: t.speaker.0,
                    label: t.speaker.to_string(),
                    speaker_id: t.speaker.0,
                    start: t.time.start,
                    end: t.time.end,
                    time: TimeDto {
                        start: t.time.start,
                        end: t.time.end,
                    },
                })
                .collect(),
        )),
        _ => None,
    }
}

fn project_segments(result: &DiarizationResult) -> Vec<SegmentDto> {
    result
        .segments
        .iter()
        .map(|s| SegmentDto {
            time: TimeDto {
                start: s.time.start,
                end: s.time.end,
            },
            speaker: s.speaker.map(|id| id.0),
            confidence: s.confidence,
        })
        .collect()
}
