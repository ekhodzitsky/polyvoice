#![cfg(feature = "infer")]

use polyvoice::fbank_onnx::SessionPoolError;
use polyvoice::onnx::{
    InferenceError, InferenceRuntime, InferenceTensor, NamedTensor, TensorData,
    resolve_intra_threads, resolve_session_pool_size,
};
use polyvoice::{Embedder, EmbedderError, FbankOnnxExtractor};
use std::cell::Cell;
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(10);

// This session is Send but not Sync. Each checkout gets exclusive access.
struct FrameStats {
    names: [String; 1],
    calls: Cell<usize>,
    rendezvous: Option<Arc<Barrier>>,
    responses: std::vec::IntoIter<Result<Vec<InferenceTensor>, InferenceError>>,
}

impl FrameStats {
    fn new() -> Self {
        Self {
            names: ["features".into()],
            calls: Cell::new(0),
            rendezvous: None,
            responses: Default::default(),
        }
    }
}

impl InferenceRuntime for FrameStats {
    fn input_names(&self) -> &[String] {
        &self.names
    }

    fn run(&mut self, inputs: &[NamedTensor<'_>]) -> Result<Vec<InferenceTensor>, InferenceError> {
        let [input] = inputs else {
            return Err(InferenceError::Run("expected one input".into()));
        };
        assert_eq!(input.name, self.names[0]);
        self.run_ordered(&[input.tensor])
    }

    fn run_ordered(
        &mut self,
        inputs: &[&InferenceTensor],
    ) -> Result<Vec<InferenceTensor>, InferenceError> {
        let [input] = inputs else {
            return Err(InferenceError::Run("expected one input".into()));
        };
        let [1, frames, 80] = input.shape[..] else {
            return Err(InferenceError::Run("invalid fbank shape".into()));
        };
        let TensorData::F32(data) = &input.data else {
            return Err(InferenceError::Run("expected f32".into()));
        };
        assert_eq!(data.len(), frames * 80);
        for bin in 0..80 {
            let sum: f32 = data[bin..].iter().step_by(80).sum();
            assert!(sum.abs() < 1e-4, "CMVN bin {bin} has sum {sum}");
        }
        self.calls.set(self.calls.get() + 1);
        if let Some(barrier) = &self.rendezvous {
            barrier.wait();
        }
        if let Some(response) = self.responses.next() {
            return response;
        }
        Ok(vec![InferenceTensor::f32(
            [1, 2],
            vec![frames as f32, self.calls.get() as f32],
        )])
    }
}

#[test]
fn supplied_session_preserves_encoder_type_and_state() -> Result<(), Box<dyn std::error::Error>> {
    fn assert_traits<T: Send + Sync + Unpin + Embedder>() {}
    assert_traits::<FbankOnnxExtractor>();
    let encoder: Arc<polyvoice::fbank_onnx::FbankOnnxExtractor> = Arc::new(
        FbankOnnxExtractor::from_runtimes(vec![FrameStats::new()], 2)?,
    );
    assert_eq!(encoder.dim(), 2);
    assert_eq!(encoder.embed(&[])?, [std::f32::consts::FRAC_1_SQRT_2; 2]);
    let mut pcm = [0.0; 720];
    pcm[500] = 0.5;
    let norm = 13_f32.sqrt();
    assert_eq!(encoder.embed(&pcm)?, [3.0 / norm, 2.0 / norm]);
    assert!(resolve_intra_threads(resolve_session_pool_size(0)) > 0);
    Ok(())
}

#[test]
fn supplied_sessions_validate_pool_and_dimensions() -> Result<(), SessionPoolError> {
    assert!(matches!(
        FbankOnnxExtractor::from_runtimes(Vec::<FrameStats>::new(), 2),
        Err(SessionPoolError::EmptyPool)
    ));
    assert!(matches!(
        FbankOnnxExtractor::from_runtimes(vec![FrameStats::new()], 0),
        Err(SessionPoolError::ZeroDimension)
    ));
    let encoder = FbankOnnxExtractor::from_runtimes(vec![FrameStats::new()], 3)?;
    assert!(matches!(
        encoder.embed(&[]),
        Err(EmbedderError::DimMismatch {
            expected: 3,
            actual: 2
        })
    ));
    Ok(())
}

#[test]
fn errors_return_the_same_session_to_the_pool() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = FrameStats::new();
    session.responses = vec![
        Err(InferenceError::Run("retry".into())),
        Ok(vec![InferenceTensor::i64([1, 2], vec![1, 2])]),
        Ok(vec![]),
        Ok(vec![InferenceTensor::f32([1, 1], vec![1.0])]),
    ]
    .into_iter();
    let encoder = FbankOnnxExtractor::from_runtimes(vec![session], 2)?;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for _ in 0..5 {
            if tx.send(encoder.embed(&[])).is_err() {
                break;
            }
        }
    });
    for reason in ["retry", "expected f32, got i64", "no outputs"] {
        assert!(matches!(rx.recv_timeout(TIMEOUT)?,
            Err(EmbedderError::InferenceFailed { detail }) if detail.contains(reason)
        ));
    }
    assert!(matches!(
        rx.recv_timeout(TIMEOUT)?,
        Err(EmbedderError::DimMismatch {
            expected: 2,
            actual: 1
        })
    ));
    let norm = 26_f32.sqrt();
    assert_eq!(rx.recv_timeout(TIMEOUT)??, [1.0 / norm, 5.0 / norm]);
    Ok(())
}

#[test]
fn concurrent_calls_reuse_both_sessions() -> Result<(), Box<dyn std::error::Error>> {
    // Each pair must be inside run_ordered together, even on a single-core host.
    let barrier = Arc::new(Barrier::new(2));
    let sessions = (0..2)
        .map(|_| FrameStats {
            rendezvous: Some(Arc::clone(&barrier)),
            ..FrameStats::new()
        })
        .collect();
    let encoder = Arc::new(FbankOnnxExtractor::from_runtimes(sessions, 2)?);
    let (tx, rx) = mpsc::channel();
    for _ in 0..4 {
        let encoder = Arc::clone(&encoder);
        let tx = tx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(encoder.embed(&[0.0; 400]));
        });
    }
    drop(tx);
    let mut calls = Vec::new();
    for _ in 0..4 {
        let embedding = rx.recv_timeout(TIMEOUT)??;
        calls.push(embedding[1] / embedding[0]);
    }
    calls.sort_by(f32::total_cmp);
    assert_eq!(calls, [1.0, 1.0, 2.0, 2.0]);
    Ok(())
}

#[test]
fn silence_and_short_audio_keep_zero_embeddings_finite() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = FrameStats::new();
    session.responses = [vec![0.0; 2], vec![f32::NAN, 1.0], vec![3.0, 4.0]]
        .into_iter()
        .map(|data| Ok(vec![InferenceTensor::f32([1, 2], data)]))
        .collect::<Vec<_>>()
        .into_iter();
    let encoder = FbankOnnxExtractor::from_runtimes(vec![session], 2)?;
    assert_eq!(encoder.embed(&[0.0; 720])?, [0.0; 2]);
    assert_eq!(encoder.embed(&[0.25; 399])?, [0.0; 2]);
    assert_eq!(encoder.embed(&[0.25; 400])?, [0.6, 0.8]);
    Ok(())
}
