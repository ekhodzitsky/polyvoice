use super::*;

#[test]
fn capabilities_lists_four_tools_and_no_asr() {
    let cap = PolyvoiceMcp::new().capabilities().0;
    assert_eq!(cap.tools.len(), 4);
    assert!(!cap.asr_available);
    assert!(cap.tools.iter().any(|t| t == "polyvoice.diarize"));
    assert_eq!(cap.output_formats.len(), 5);
}

#[test]
fn asr_unavailable_error_carries_ffi_code() {
    let e = asr_unavailable();
    let data = e.data.expect("data");
    assert_eq!(data["code"], ERR_INTERNAL);
    assert!(data["message"].as_str().unwrap().contains("polyvoice-asr"));
}

#[test]
fn invalid_arg_maps_to_jsonrpc_invalid_params() {
    let e = err(ERR_INVALID_ARG, "no such file: x.wav");
    assert_eq!(e.code.0, -32602);
    let data = e.data.expect("data");
    assert_eq!(data["code"], ERR_INVALID_ARG);
    assert_eq!(data["message"], "no such file: x.wav");
}

#[test]
fn model_load_maps_to_jsonrpc_internal_error() {
    let e = err(ERR_MODEL_LOAD, "model missing");
    assert_eq!(e.code.0, -32603);
    let data = e.data.expect("data");
    assert_eq!(data["code"], ERR_MODEL_LOAD);
    assert_eq!(data["message"], "model missing");
}

#[test]
fn input_schema_is_strict() {
    // additionalProperties:false comes from #[serde(deny_unknown_fields)].
    let schema = schemars::schema_for!(DiarizeInput);
    let json = serde_json::to_value(&schema).unwrap();
    assert_eq!(json["additionalProperties"], serde_json::json!(false));
    assert!(json["properties"]["path"].is_object());
}

#[test]
fn max_speakers_accepts_default_and_valid_range() {
    assert_eq!(
        resolve_max_speakers(None).unwrap(),
        PipelineConfig::default().max_speakers
    );
    assert_eq!(resolve_max_speakers(Some(1)).unwrap(), 1);
    assert_eq!(resolve_max_speakers(Some(255)).unwrap(), 255);
}

#[test]
fn max_speakers_rejects_out_of_range_with_invalid_arg() {
    for n in [0_usize, 256, 1000] {
        let e = resolve_max_speakers(Some(n)).expect_err("out of range must error");
        assert_eq!(e.code.0, -32602, "n={n} must map to invalid params");
        let data = e.data.expect("data");
        assert_eq!(data["code"], ERR_INVALID_ARG);
        assert!(
            data["message"]
                .as_str()
                .unwrap()
                .contains("max_speakers must be in 1..=255"),
            "message must name the valid range: {data}"
        );
    }
}

use polyvoice::types::{Segment, SpeakerId, SpeakerTurn, TimeRange};

/// Minimal valid input pointing at `path`; every optional knob unset.
fn input(path: &str) -> DiarizeInput {
    DiarizeInput {
        path: path.to_owned(),
        profile: None,
        clusterer: None,
        threshold: None,
        max_speakers: None,
        vbx_plda_dir: None,
        verbosity: None,
    }
}

/// A two-speaker, three-turn result over 3s of audio.
fn sample_result() -> DiarizationResult {
    let turn = |id: u32, start: f64, end: f64| SpeakerTurn {
        speaker: SpeakerId(id),
        time: TimeRange { start, end },
        text: None,
        stable: true,
    };
    DiarizationResult::new(
        vec![Segment {
            time: TimeRange {
                start: 0.0,
                end: 1.0,
            },
            speaker: Some(SpeakerId(0)),
            confidence: None,
        }],
        vec![turn(0, 0.0, 1.0), turn(1, 1.0, 2.5), turn(0, 2.5, 3.0)],
        2,
    )
    .with_audio(3.0, 16000)
}

#[test]
fn release_default_and_concise_omit_turns() {
    for verbosity in [None, Some("concise"), Some("unrecognized")] {
        let value = serde_json::to_value(project(&sample_result(), verbosity)).unwrap();
        assert!(value.get("turns").is_none());
        assert_eq!(value.as_object().unwrap().len(), 4);
        assert_eq!(value["speakers"][0]["label"], "SPEAKER_00");
        assert_eq!(value["speakers"][0]["turn_count"], 2);
        assert_eq!(value["speakers"][0]["total_speech_s"], 1.5);
        assert_eq!(value["speakers"][1]["id"], 1);
        assert_eq!(value["num_speakers"], 2);
        assert_eq!(value["duration_s"], 3.0);
        assert!(value["schema_version"].is_string());
    }
}

#[test]
fn release_detailed_keeps_string_labels_and_flat_times() {
    let value = serde_json::to_value(project(&sample_result(), Some("detailed"))).unwrap();
    assert_eq!(
        value["turns"],
        serde_json::json!([
            {"speaker":"SPEAKER_00", "speaker_id":0, "start":0.0, "end":1.0},
            {"speaker":"SPEAKER_01", "speaker_id":1, "start":1.0, "end":2.5},
            {"speaker":"SPEAKER_00", "speaker_id":0, "start":2.5, "end":3.0},
        ])
    );
    assert_eq!(value.as_object().unwrap().len(), 5);
}

#[test]
fn release_pipeline_errors_keep_inference_code() {
    for verbosity in [None, Some("concise"), Some("detailed")] {
        let failure = polyvoice::pipeline_v2::PipelineError::UnsupportedSampleRate { actual: 8000 };
        let mapped = map_pipeline_run_error(failure, verbosity);
        assert_eq!(mapped.code.0, -32603);
        assert_eq!(mapped.data.unwrap()["code"], ERR_INFERENCE);
    }
}

#[test]
fn canonical_includes_schema_turns_and_rollup() {
    let json = serde_json::to_value(project(&sample_result(), Some("canonical"))).unwrap();
    assert!(!json["schema_version"].as_str().unwrap().is_empty());
    assert_eq!(json["num_speakers"], 2);
    assert_eq!(json["duration_s"], 3.0);
    assert_eq!(
        json["speakers"],
        serde_json::json!([
            {"label":"SPEAKER_00","id":0,"total_speech_s":1.5,"turn_count":2},
            {"label":"SPEAKER_01","id":1,"total_speech_s":1.5,"turn_count":1}
        ])
    );
    assert_eq!(
        json["segments"],
        serde_json::json!([
            {"time":{"start":0.0,"end":1.0},"speaker":0,"confidence":null}
        ])
    );
    assert_eq!(
        json["audio"],
        serde_json::json!({"duration_secs":3.0,"sample_rate":16000})
    );
    assert!(json["provenance"]["version"].is_string());
}

#[test]
fn canonical_includes_ordered_numeric_turns_and_labels() {
    let json = serde_json::to_value(project(&sample_result(), Some("canonical"))).unwrap();
    let turns = json["turns"].as_array().unwrap();
    assert_eq!(turns.len(), 3);
    for (turn, (id, start, end)) in turns
        .iter()
        .zip([(0, 0.0, 1.0), (1, 1.0, 2.5), (0, 2.5, 3.0)])
    {
        assert_eq!(turn["speaker"], id);
        assert_eq!(turn["speaker_id"], id);
        assert_eq!(turn["label"], format!("SPEAKER_{id:02}"));
        assert_eq!(turn["start"], start);
        assert_eq!(turn["end"], end);
        assert_eq!(turn["time"], serde_json::json!({"start":start,"end":end}));
    }
}

#[test]
fn run_diarize_missing_file_is_invalid_params() {
    let e = run_diarize(&input("/definitely/not/here.wav")).unwrap_err();
    assert_eq!(e.code.0, -32602);
    let data = e.data.expect("data");
    assert_eq!(data["code"], ERR_INVALID_ARG);
    assert!(data["message"].as_str().unwrap().contains("no such file"));
}

#[test]
fn run_diarize_rejects_parent_dir() {
    let e = run_diarize(&input("../secret.wav")).unwrap_err();
    assert_eq!(e.code.0, -32602);
    let msg = e.data.expect("data")["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(msg.contains("traversal"), "{msg}");
}

#[test]
fn reject_parent_dir_allows_plain_paths() {
    reject_parent_dir(Path::new("meeting.wav"), "audio").unwrap();
    reject_parent_dir(Path::new("/abs/meeting.wav"), "audio").unwrap();
}

#[test]
fn confine_path_rejects_outside_root() {
    let root = tempfile::TempDir::new().unwrap();
    let root_canon = root.path().canonicalize().unwrap();
    let outside = tempfile::NamedTempFile::new().unwrap();
    let e = confine_path(outside.path(), Some(&root_canon), "audio").unwrap_err();
    assert_eq!(e.code.0, -32602);
    let msg = e.data.expect("data")["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(msg.contains("outside"), "{msg}");
}

#[test]
fn confine_path_accepts_inside_root() {
    let root = tempfile::TempDir::new().unwrap();
    let root_canon = root.path().canonicalize().unwrap();
    let inside = tempfile::NamedTempFile::new_in(root.path()).unwrap();
    let got = confine_path(inside.path(), Some(&root_canon), "audio").unwrap();
    assert!(got.starts_with(&root_canon));
}

#[test]
fn missing_leaf_outside_root_does_not_report_no_such_file() {
    let root = tempfile::TempDir::new().unwrap();
    let root_canon = root.path().canonicalize().unwrap();
    let outside = tempfile::TempDir::new().unwrap();
    let missing = outside.path().join("missing.wav");
    assert!(!missing.exists());
    let msg = open_audio_path(&missing, Some(&root_canon))
        .unwrap_err()
        .data
        .expect("data")["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(msg.contains("outside POLYVOICE_MCP_ROOT"), "{msg}");
    assert!(!msg.contains("no such file"), "{msg}");

    let inside_missing = root.path().join("missing.wav");
    let msg = open_audio_path(&inside_missing, Some(&root_canon))
        .unwrap_err()
        .data
        .expect("data")["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(msg.contains("no such file"), "{msg}");
    assert!(!msg.contains("outside"), "{msg}");
}

#[test]
fn pipeline_run_errors_use_ffi_codes() {
    use polyvoice::models::RegistryError;
    use polyvoice::pipeline_v2::{ConfigError, PipelineError};
    let cases = [
        (
            PipelineError::UnsupportedSampleRate { actual: 8000 },
            ERR_INVALID_ARG,
        ),
        (
            PipelineError::AudioTooLong {
                actual_samples: 9,
                max_samples: 8,
            },
            ERR_AUDIO_TOO_LONG,
        ),
        (
            PipelineError::Registry(RegistryError::ModelNotFound {
                model_id: "x".into(),
            }),
            ERR_REGISTRY,
        ),
        (
            PipelineError::Config(ConfigError::RegistryInCustomProfile),
            ERR_INFERENCE,
        ),
    ];
    for (error, code) in cases {
        let data = map_pipeline_run_error(error, Some("canonical"))
            .data
            .expect("data");
        assert_eq!(data["code"], code);
    }
}

#[test]
fn run_diarize_rejects_unknown_profile() {
    let tmp = tempfile::NamedTempFile::with_suffix(".wav").unwrap();
    let mut i = input(tmp.path().to_str().unwrap());
    i.profile = Some("nope".to_owned());
    let e = run_diarize(&i).unwrap_err();
    assert_eq!(e.code.0, -32602);
    assert_eq!(e.data.expect("data")["code"], ERR_INVALID_ARG);
}

#[test]
fn run_diarize_rejects_unknown_clusterer() {
    let tmp = tempfile::NamedTempFile::with_suffix(".wav").unwrap();
    let mut i = input(tmp.path().to_str().unwrap());
    i.clusterer = Some("nope".to_owned());
    let e = run_diarize(&i).unwrap_err();
    assert_eq!(e.code.0, -32602);
    assert_eq!(e.data.expect("data")["code"], ERR_INVALID_ARG);
}

#[test]
fn run_diarize_rejects_out_of_range_max_speakers() {
    let tmp = tempfile::NamedTempFile::with_suffix(".wav").unwrap();
    let mut i = input(tmp.path().to_str().unwrap());
    i.max_speakers = Some(0);
    let e = run_diarize(&i).unwrap_err();
    assert_eq!(e.code.0, -32602);
    assert_eq!(e.data.expect("data")["code"], ERR_INVALID_ARG);
}

#[test]
fn diarize_tool_surfaces_run_diarize_errors() {
    let server = PolyvoiceMcp::new();
    let e = server
        .diarize(Parameters(input("/definitely/not/here.wav")))
        .err()
        .expect("missing file must error");
    assert_eq!(e.code.0, -32602);
    assert_eq!(e.data.expect("data")["code"], ERR_INVALID_ARG);
}

#[test]
fn transcribe_stub_returns_asr_unavailable() {
    let server = PolyvoiceMcp::new();
    let e = server
        .transcribe(Parameters(TranscribeInput {
            path: "x.wav".to_owned(),
        }))
        .err()
        .expect("transcribe is stubbed");
    assert_eq!(e.data.expect("data")["code"], ERR_INTERNAL);
}

#[test]
fn diarize_and_transcribe_stub_fails_as_a_whole() {
    let server = PolyvoiceMcp::new();
    let e = server
        .diarize_and_transcribe(Parameters(input("x.wav")))
        .err()
        .expect("diarize_and_transcribe is stubbed");
    let data = e.data.expect("data");
    assert_eq!(data["code"], ERR_INTERNAL);
    assert!(data["message"].as_str().unwrap().contains("polyvoice-asr"));
}

#[test]
fn server_info_advertises_tools_and_instructions() {
    let info = PolyvoiceMcp::new().get_info();
    assert!(info.capabilities.tools.is_some());
    let instructions = info.instructions.expect("instructions");
    assert!(instructions.contains("polyvoice.diarize"));
    assert!(instructions.contains("polyvoice.capabilities"));
}
