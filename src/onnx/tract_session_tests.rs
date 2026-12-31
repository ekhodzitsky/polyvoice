use super::*;
use std::io::Write;

// Compile the local graph once per test process. Each test gets its own
// session, sharing only the immutable execution plan.
fn cam_pp_session() -> Option<TractSession> {
    static CAM_PP: std::sync::OnceLock<TractSession> = std::sync::OnceLock::new();
    let path = Path::new("models/cam_pp_fp32.onnx");
    if !path.is_file() {
        return None;
    }
    let session = CAM_PP
        .get_or_init(|| TractSession::from_path(path, Some(1)).expect("cam++ loads on tract"));
    Some(TractSession {
        model: Arc::clone(&session.model),
        input_names: session.input_names.clone(),
    })
}

fn cam_pp_input() -> InferenceTensor {
    let time = 200usize;
    let n_mels = 80usize;
    InferenceTensor::f32(vec![1, time, n_mels], vec![0.05f32; time * n_mels])
}

#[test]
#[cfg_attr(miri, ignore)]
fn from_path_loads_feed_forward_model() {
    let Some(session) = cam_pp_session() else {
        eprintln!("skip: models/cam_pp_fp32.onnx missing");
        return;
    };
    assert!(!session.input_names().is_empty());
    let dbg = format!("{session:?}");
    assert!(dbg.contains("TractSession"), "unexpected Debug: {dbg}");
    assert!(dbg.contains("input_names"), "unexpected Debug: {dbg}");
}

#[test]
fn from_path_rejects_missing_file() {
    let err = TractSession::from_path(Path::new("models/definitely_not_here.onnx"), None)
        .expect_err("missing file must fail header validation");
    assert!(
        matches!(err, OnnxError::Validation(_)),
        "expected validation error, got: {err}"
    );
}

#[test]
fn from_path_rejects_garbage_header() {
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&[0xAB; 64]).unwrap();
    let err =
        TractSession::from_path(tmp.path(), None).expect_err("garbage must fail header validation");
    assert!(matches!(err, OnnxError::Validation(_)));
}

#[test]
fn from_path_rejects_valid_header_invalid_proto() {
    // Passes the structural header check (0x08 protobuf tag + >= 64 bytes)
    // but is not a loadable ONNX graph: both optimize strategies must fail.
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    let mut bytes = vec![0x08u8, 0x01];
    bytes.extend(std::iter::repeat_n(0xFF, 126));
    tmp.write_all(&bytes).unwrap();
    let err = TractSession::from_path(tmp.path(), None)
        .expect_err("invalid proto must fail session build");
    match err {
        OnnxError::SessionBuild { detail, .. } => {
            assert!(
                detail.contains("failed to decode Protobuf"),
                "unexpected detail: {detail}"
            );
        }
        other => panic!("expected SessionBuild, got: {other}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn run_rejects_unknown_input_name() {
    let Some(mut session) = cam_pp_session() else {
        eprintln!("skip: models/cam_pp_fp32.onnx missing");
        return;
    };
    let input = cam_pp_input();
    let err = session
        .run(&[NamedTensor::new("no_such_input", &input)])
        .expect_err("unknown name must fail");
    let msg = err.to_string();
    assert!(msg.contains("unknown input name"), "unexpected: {msg}");
    assert!(msg.contains("no_such_input"), "unexpected: {msg}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn run_rejects_duplicate_input_name() {
    let Some(mut session) = cam_pp_session() else {
        eprintln!("skip: models/cam_pp_fp32.onnx missing");
        return;
    };
    let name = session.input_names()[0].clone();
    let input = cam_pp_input();
    let err = session
        .run(&[
            NamedTensor::new(&name, &input),
            NamedTensor::new(&name, &input),
        ])
        .expect_err("duplicate name must fail");
    assert!(
        err.to_string().contains("duplicate input name"),
        "unexpected: {err}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn run_rejects_missing_input() {
    let Some(mut session) = cam_pp_session() else {
        eprintln!("skip: models/cam_pp_fp32.onnx missing");
        return;
    };
    let err = session.run(&[]).expect_err("empty inputs must fail");
    assert!(
        err.to_string().contains("missing inputs for run"),
        "unexpected: {err}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn run_ordered_rejects_wrong_arity() {
    let Some(mut session) = cam_pp_session() else {
        eprintln!("skip: models/cam_pp_fp32.onnx missing");
        return;
    };
    let err = session.run_ordered(&[]).expect_err("wrong arity must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("expected 1 inputs, got 0"),
        "unexpected: {msg}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn run_ordered_rejects_shape_mismatch() {
    let Some(mut session) = cam_pp_session() else {
        eprintln!("skip: models/cam_pp_fp32.onnx missing");
        return;
    };
    // Shape product (6) does not match data length (5).
    let bad = InferenceTensor::f32(vec![1, 2, 3], vec![0.0f32; 5]);
    let err = session
        .run_ordered(&[&bad])
        .expect_err("shape/data mismatch must fail");
    assert!(
        err.to_string().contains("tract f32 tensor"),
        "unexpected: {err}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn named_run_matches_ordered_run() {
    let Some(mut session) = cam_pp_session() else {
        eprintln!("skip: models/cam_pp_fp32.onnx missing");
        return;
    };
    let name = session.input_names()[0].clone();
    let input = cam_pp_input();
    let named_out = session
        .run(&[NamedTensor::new(&name, &input)])
        .expect("named run");
    let ordered_out = session.run_ordered(&[&input]).expect("ordered run");
    assert_eq!(named_out.len(), ordered_out.len());
    for (a, b) in named_out.iter().zip(ordered_out.iter()) {
        assert_eq!(a, b, "named and ordered runs must agree");
    }
    // Real inference happened: f32 output with non-zero extent.
    let first = &named_out[0];
    assert!(first.shape.iter().product::<usize>() > 0);
    assert!(matches!(first.data, TensorData::F32(_)));
}

#[test]
fn to_tract_tvalue_i64_ok() {
    let t = InferenceTensor::i64(vec![2], vec![7, -3]);
    let tv = to_tract_tvalue(&t).expect("i64 conversion");
    let tensor = tv.into_tensor();
    assert_eq!(tensor.datum_type(), DatumType::I64);
    assert_eq!(tensor.shape(), &[2]);
}

#[test]
fn to_tract_tvalue_i64_shape_mismatch() {
    let t = InferenceTensor::i64(vec![3], vec![1, 2]);
    let err = to_tract_tvalue(&t).expect_err("shape/data mismatch must fail");
    assert!(err.contains("tract i64 tensor"), "unexpected: {err}");
}

#[test]
fn from_tract_tvalue_f32_round_trip() {
    let tv = Tensor::from_shape(&[2], &[1.5f32, -2.5])
        .unwrap()
        .into_tvalue();
    let out = from_tract_tvalue(tv, 0).expect("f32 output");
    assert_eq!(out.shape, vec![2]);
    assert_eq!(out.as_f32_slice().unwrap(), &[1.5, -2.5]);
}

#[test]
fn from_tract_tvalue_i64_round_trip() {
    let tv = Tensor::from_shape(&[2], &[42i64, -1])
        .unwrap()
        .into_tvalue();
    let out = from_tract_tvalue(tv, 1).expect("i64 output");
    assert_eq!(out.shape, vec![2]);
    assert_eq!(out.data, TensorData::I64(vec![42, -1]));
}

#[test]
fn from_tract_tvalue_rejects_unsupported_datum_type() {
    let tv = Tensor::from_shape(&[1], &[3u8]).unwrap().into_tvalue();
    let err = from_tract_tvalue(tv, 2).expect_err("u8 output must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("unsupported tract datum type"),
        "unexpected: {msg}"
    );
    assert!(msg.contains("output 2"), "unexpected: {msg}");
}
