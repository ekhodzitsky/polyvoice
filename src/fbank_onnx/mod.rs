//! Fbank and CMVN preprocessing for speaker embedding models.
//!
//! Supply sessions with [`FbankOnnxExtractor::from_runtimes`] or load an
//! ONNX file with `FbankOnnxExtractor::new` under `backend-tract`.
//!
//! Expected ONNX I/O:
//! - Input: `[batch, time, n_mels]` f32 (typically `n_mels = 80`)
//! - Output: `[batch, embedding_dim]` f32

use crate::embedder::fbank::finish_embedding;
use crate::embedder::{Embedder, EmbedderError};
use crate::features::{FbankExtractor, FbankWorkspace};
use crate::onnx::{InferenceRuntime, InferenceTensor, TensorData};
#[cfg(feature = "backend-tract")]
use std::path::Path;

/// Pooled fbank → ONNX speaker embedder.
///
/// First-class [`Embedder`] implementation. Prefer architecture-specific
/// adapters in [`crate::embedder`] when targeting a known model family.
pub struct FbankOnnxExtractor {
    pool: crate::utils::ObjectPool<Session>,
    embedding_dim: usize,
    fbank: FbankExtractor,
}

// Checkout gives one caller exclusive access to both runtime and input.
struct Session {
    runtime: Box<dyn InferenceRuntime>,
    work: FbankWorkspace,
    input: InferenceTensor,
}

impl Session {
    fn new(runtime: impl InferenceRuntime + 'static) -> Self {
        Self {
            runtime: Box::new(runtime),
            work: FbankWorkspace::default(),
            input: InferenceTensor::f32([1, 0, 0], Vec::new()),
        }
    }

    fn run(
        &mut self,
        fb: &FbankExtractor,
        samples: &[f32],
    ) -> Result<Vec<InferenceTensor>, EmbedderError> {
        // Only shared references to the input leave this session.
        let TensorData::F32(flat) = &mut self.input.data else {
            unreachable!("speaker input is always f32");
        };
        let shape = fb
            .prepare_embedding_into(samples, flat, &mut self.work)
            .map_err(|e| EmbedderError::InferenceFailed {
                detail: e.to_string(),
            })?;
        self.input.shape.copy_from_slice(&shape);
        self.runtime
            .run_ordered(&[&self.input])
            .map_err(|e| EmbedderError::InferenceFailed {
                detail: e.to_string(),
            })
    }
}

/// Errors loading an extractor from a model file.
///
/// Distinguishes a caller configuration error (`pool_size == 0`) from a
/// backend session-build failure so adapters can map each cause onto their
/// own error surface instead of flattening everything into one message.
#[derive(Clone, thiserror::Error, Debug)]
pub enum FbankExtractorError {
    /// `pool_size` was 0 — the session pool must hold at least one session.
    #[error("pool_size must be > 0")]
    EmptyPool,

    /// A pooled inference session failed to build (missing/invalid model file
    /// or backend error); `index` is the pool slot being constructed.
    #[error("session {index}: {source}")]
    SessionBuild {
        index: usize,
        #[source]
        source: crate::onnx::OnnxError,
    },
}

/// Invalid arguments to [`FbankOnnxExtractor::from_runtimes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SessionPoolError {
    #[error("pool_size must be > 0")]
    EmptyPool,
    #[error("embedding_dim must be > 0")]
    ZeroDimension,
}

impl FbankOnnxExtractor {
    /// Use one supplied session per concurrent inference. Session settings and
    /// pool size are taken as supplied, without environment overrides.
    ///
    /// The pool must be nonempty and `embedding_dim` positive. Each call
    /// checks the first output's element count before L2 normalization.
    pub fn from_runtimes<R: InferenceRuntime + 'static>(
        runtimes: Vec<R>,
        embedding_dim: usize,
    ) -> Result<Self, SessionPoolError> {
        if runtimes.is_empty() {
            return Err(SessionPoolError::EmptyPool);
        }
        if embedding_dim == 0 {
            return Err(SessionPoolError::ZeroDimension);
        }
        let sessions = runtimes.into_iter().map(Session::new).collect();
        Ok(Self::with_pool(sessions, embedding_dim))
    }

    fn with_pool(sessions: Vec<Session>, embedding_dim: usize) -> Self {
        Self {
            pool: crate::utils::ObjectPool::new(sessions),
            embedding_dim,
            fbank: FbankExtractor::new(crate::features::FbankConfig::default()),
        }
    }

    /// Load a Tract session pool from an ONNX file.
    #[cfg(feature = "backend-tract")]
    pub fn new(
        model_path: &Path,
        embedding_dim: usize,
        pool_size: usize,
        ep: crate::onnx::ExecutionProvider,
    ) -> Result<Self, FbankExtractorError> {
        if pool_size == 0 {
            return Err(FbankExtractorError::EmptyPool);
        }
        // Env can raise/lower fan-out without a rebuild (CPU tuning).
        let pool_size = crate::onnx::resolve_session_pool_size(pool_size);
        let mut sessions: Vec<Session> = Vec::with_capacity(pool_size);
        let intra = crate::onnx::resolve_intra_threads(pool_size);
        for i in 0..pool_size {
            let session =
                crate::onnx::build_session_with_ep(model_path, ep, Some(intra)).map_err(|e| {
                    FbankExtractorError::SessionBuild {
                        index: i,
                        source: e,
                    }
                })?;
            sessions.push(Session::new(session));
        }
        Ok(Self::with_pool(sessions, embedding_dim))
    }

    #[cfg(all(feature = "backend-tract", any(test, feature = "embedder")))]
    pub(crate) fn pool_size(&self) -> usize {
        self.pool.capacity()
    }
}

impl Embedder for FbankOnnxExtractor {
    fn dim(&self) -> usize {
        self.embedding_dim
    }

    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        let mut session = self.pool.checkout();

        let outputs = session.run(&self.fbank, samples)?;
        let first = outputs
            .into_iter()
            .next()
            .ok_or_else(|| EmbedderError::InferenceFailed {
                detail: "ONNX model produced no outputs".to_string(),
            })?;
        let data = first
            .into_f32()
            .map_err(|e| EmbedderError::InferenceFailed {
                detail: e.to_string(),
            })?;

        finish_embedding(data, self.embedding_dim)
    }
}

#[allow(clippy::unwrap_used)]
#[cfg(all(test, feature = "backend-tract"))]
mod tests {
    use super::*;
    use crate::onnx::{ExecutionProvider, InferenceBackend};
    use std::path::PathBuf;

    /// Self-contained fbank embedder shipped in the repo (256-d output).
    const RESNET34: &str = "models/wespeaker_resnet34.onnx";
    const RESNET34_DIM: usize = 256;

    fn resnet34_path() -> Option<PathBuf> {
        let p = Path::new(RESNET34);
        if p.is_file() {
            Some(p.to_path_buf())
        } else {
            None
        }
    }

    /// `secs` seconds of a 300 Hz sine at sample rate `sr`, amplitude 0.3.
    fn sine_pcm(secs: f32, sr: u32) -> Vec<f32> {
        let n = (secs * sr as f32) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.3 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect()
    }

    /// Extract the construction error without requiring `Debug` on the
    /// extractor itself (it holds ONNX sessions, so it does not derive it).
    fn build_err(r: Result<FbankOnnxExtractor, FbankExtractorError>) -> FbankExtractorError {
        match r {
            Err(e) => e,
            Ok(_) => panic!("expected construction to fail"),
        }
    }

    #[test]
    fn new_rejects_zero_pool_size() {
        let err = build_err(FbankOnnxExtractor::new(
            Path::new("models/__missing__.onnx"),
            RESNET34_DIM,
            0,
            ExecutionProvider::Cpu,
        ));
        assert!(matches!(err, FbankExtractorError::EmptyPool));
        assert_eq!(err.to_string(), "pool_size must be > 0");
    }

    #[test]
    fn new_reports_session_build_error_for_missing_model() {
        let err = build_err(FbankOnnxExtractor::new(
            Path::new("models/__definitely_missing__.onnx"),
            RESNET34_DIM,
            2,
            ExecutionProvider::Cpu,
        ));
        match err {
            FbankExtractorError::SessionBuild { index, source } => {
                assert_eq!(index, 0);
                let msg = FbankExtractorError::SessionBuild { index, source }.to_string();
                assert!(msg.starts_with("session 0:"), "unexpected: {msg}");
            }
            other => panic!("expected SessionBuild, got {other:?}"),
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn new_builds_pool_and_reports_size() {
        let Some(path) = resnet34_path() else {
            eprintln!("skip: {RESNET34} missing");
            return;
        };
        let ext = FbankOnnxExtractor::new(&path, RESNET34_DIM, 2, ExecutionProvider::Cpu).unwrap();
        assert_eq!(ext.pool_size(), 2);
        assert_eq!(ext.dim(), RESNET34_DIM);
        InferenceBackend::force(None);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn embed_returns_unit_norm_embedding() {
        let Some(path) = resnet34_path() else {
            eprintln!("skip: {RESNET34} missing");
            return;
        };
        let ext = FbankOnnxExtractor::new(&path, RESNET34_DIM, 1, ExecutionProvider::Cpu).unwrap();
        let pcm = sine_pcm(1.0, 16_000);
        let emb = ext.embed(&pcm).unwrap();
        assert_eq!(emb.len(), RESNET34_DIM);
        assert!(emb.iter().all(|v| v.is_finite()));
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
        // Same input through the pool checkout again → same embedding.
        let emb2 = ext.embed(&pcm).unwrap();
        assert_eq!(emb, emb2);
        InferenceBackend::force(None);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn embed_zero_pads_short_input() {
        let Some(path) = resnet34_path() else {
            eprintln!("skip: {RESNET34} missing");
            return;
        };
        let ext = FbankOnnxExtractor::new(&path, RESNET34_DIM, 1, ExecutionProvider::Cpu).unwrap();
        // Shorter than one fbank window (400 samples) → zero-padded internally.
        let pcm = sine_pcm(0.005, 16_000);
        assert!(pcm.len() < 400);
        let emb = ext.embed(&pcm).unwrap();
        assert_eq!(emb.len(), RESNET34_DIM);
        assert!(emb.iter().all(|v| v.is_finite()));
        InferenceBackend::force(None);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn embed_detects_dim_mismatch() {
        let Some(path) = resnet34_path() else {
            eprintln!("skip: {RESNET34} missing");
            return;
        };
        // Declare the wrong dim: the model emits 256 values per utterance.
        let ext = FbankOnnxExtractor::new(&path, 192, 1, ExecutionProvider::Cpu).unwrap();
        let err = ext.embed(&sine_pcm(1.0, 16_000)).unwrap_err();
        match err {
            EmbedderError::DimMismatch { expected, actual } => {
                assert_eq!(expected, 192);
                assert_eq!(actual, RESNET34_DIM);
            }
            other => panic!("expected DimMismatch, got {other:?}"),
        }
        InferenceBackend::force(None);
    }
}
