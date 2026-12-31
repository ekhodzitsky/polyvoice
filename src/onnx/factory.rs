//! File-backed session construction for the optional Tract backend.

use super::runtime::{InferenceError, InferenceRuntime, InferenceTensor, NamedTensor};
use super::{ExecutionProvider, OnnxError, TractSession};
use std::cell::Cell;
use std::path::Path;

const BACKEND_ENV: &str = "POLYVOICE_INFERENCE_BACKEND";

thread_local! {
    static BACKEND_FORCE: Cell<Option<InferenceBackend>> = const { Cell::new(None) };
}

/// Which concrete inference backend to construct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InferenceBackend {
    /// Pure-Rust CPU inference.
    Tract,
}

impl InferenceBackend {
    /// Backend used when neither an override nor the environment selects one.
    pub fn default_backend() -> Self {
        Self::Tract
    }

    /// The thread-local override takes precedence over `POLYVOICE_INFERENCE_BACKEND`.
    /// Unsupported names warn and fall back to [`Self::default_backend`].
    pub fn resolve() -> Self {
        if let Some(backend) = BACKEND_FORCE.get() {
            return backend;
        }
        let Ok(value) = std::env::var(BACKEND_ENV) else {
            return Self::default_backend();
        };
        match value.to_ascii_lowercase().as_str() {
            "tract" => return Self::Tract,
            "ort" | "onnxruntime" | "onnx-runtime" => tracing::warn!(
                "POLYVOICE_INFERENCE_BACKEND=ort but ONNX Runtime is \
                 not in this crate — using available backend"
            ),
            other => tracing::warn!(
                "unknown POLYVOICE_INFERENCE_BACKEND={other:?}; using default backend"
            ),
        }
        Self::default_backend()
    }

    /// Override session construction on this thread. Pass `None` to clear the override.
    pub fn force(backend: Option<Self>) {
        BACKEND_FORCE.set(backend);
    }
}

/// Concrete tract session.
///
/// Stages store this type and only call [`InferenceRuntime`] methods so they
/// do not branch on the concrete engine.
#[derive(Debug)]
pub enum RuntimeSession {
    Tract(TractSession),
}

impl RuntimeSession {
    /// Build a session for `model_path` using the resolved [`InferenceBackend`].
    ///
    /// Validates the ONNX header before tract parses the file. Tract ignores
    /// `ep`; `intra_threads` is accepted and ignored.
    pub fn from_path(
        model_path: &Path,
        _ep: ExecutionProvider,
        intra_threads: Option<usize>,
    ) -> Result<Self, OnnxError> {
        match InferenceBackend::resolve() {
            InferenceBackend::Tract => {
                TractSession::from_path(model_path, intra_threads).map(Self::Tract)
            }
        }
    }

    /// Which backend this session is using.
    pub fn backend(&self) -> InferenceBackend {
        match self {
            Self::Tract(_) => InferenceBackend::Tract,
        }
    }
}

impl InferenceRuntime for RuntimeSession {
    fn input_names(&self) -> &[String] {
        match self {
            Self::Tract(s) => s.input_names(),
        }
    }

    fn run(&mut self, inputs: &[NamedTensor<'_>]) -> Result<Vec<InferenceTensor>, InferenceError> {
        match self {
            Self::Tract(s) => s.run(inputs),
        }
    }

    fn run_ordered(
        &mut self,
        inputs: &[&InferenceTensor],
    ) -> Result<Vec<InferenceTensor>, InferenceError> {
        match self {
            Self::Tract(s) => s.run_ordered(inputs),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn force_overrides_resolution() {
        let _env = crate::test_env::lock();
        InferenceBackend::force(Some(InferenceBackend::Tract));
        assert_eq!(BACKEND_FORCE.get(), Some(InferenceBackend::Tract));
        assert_eq!(InferenceBackend::resolve(), InferenceBackend::Tract);
        InferenceBackend::force(None);
        assert_eq!(BACKEND_FORCE.get(), None);
        assert_eq!(
            InferenceBackend::resolve(),
            InferenceBackend::default_backend()
        );
    }

    #[test]
    fn backend_derives() {
        let b = InferenceBackend::default_backend();
        let copied = b;
        assert_eq!(copied, b);
        assert!(!format!("{b:?}").is_empty());
        assert_eq!(format!("{:?}", InferenceBackend::Tract), "Tract");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn resolve_reads_env_var() {
        let mut env = crate::test_env::lock();
        for value in ["ORT", "onnxruntime", "onnx-runtime", "bogus"] {
            env.set(BACKEND_ENV, value);
            assert_eq!(
                InferenceBackend::resolve(),
                InferenceBackend::default_backend()
            );
        }
        env.set(BACKEND_ENV, "tract");
        assert_eq!(InferenceBackend::resolve(), InferenceBackend::Tract);
        env.remove(BACKEND_ENV);
        assert_eq!(
            InferenceBackend::resolve(),
            InferenceBackend::default_backend()
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn runtime_session_rejects_garbage_before_backend() {
        let _env = crate::test_env::lock();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&[0xAB; 64]).unwrap();
        let err = RuntimeSession::from_path(tmp.path(), ExecutionProvider::Cpu, None)
            .expect_err("garbage must fail header validation");
        assert!(
            matches!(err, OnnxError::Validation(_)),
            "unexpected error: {err}"
        );
    }
}
