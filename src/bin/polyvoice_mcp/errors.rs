//! Canonical responses classify errors at the stage that actually detects them.
use super::{
    CANONICAL, ERR_AUDIO_TOO_LONG, ERR_INFERENCE, ERR_INVALID_ARG, ERR_MODEL_LOAD, ERR_REGISTRY,
    ErrorData, err,
};
use polyvoice::{models::RegistryError, pipeline_v2::PipelineError, wav::WavError};

pub(super) fn map_wav_error(error: WavError, verbosity: Option<&str>) -> ErrorData {
    let code = match (&error, verbosity) {
        (WavError::DurationTooLong { .. }, Some(CANONICAL)) => ERR_AUDIO_TOO_LONG,
        _ => ERR_INVALID_ARG,
    };
    err(code, error.to_string())
}

pub(super) fn map_profile_error(error: RegistryError, verbosity: Option<&str>) -> ErrorData {
    let code = if verbosity == Some(CANONICAL) {
        ERR_REGISTRY
    } else {
        ERR_MODEL_LOAD
    };
    err(code, error.to_string())
}

pub(super) fn map_model_error(error: anyhow::Error, verbosity: Option<&str>) -> ErrorData {
    let code = if verbosity == Some(CANONICAL) && error.chain().any(|e| e.is::<RegistryError>()) {
        ERR_REGISTRY
    } else {
        ERR_MODEL_LOAD
    };
    err(code, format!("{error:#}"))
}

pub(super) fn map_pipeline_run_error(error: PipelineError, verbosity: Option<&str>) -> ErrorData {
    let code = match (&error, verbosity) {
        (PipelineError::UnsupportedSampleRate { .. }, Some(CANONICAL)) => ERR_INVALID_ARG,
        (PipelineError::AudioTooLong { .. }, Some(CANONICAL)) => ERR_AUDIO_TOO_LONG,
        (PipelineError::Registry(_), Some(CANONICAL)) => ERR_REGISTRY,
        _ => ERR_INFERENCE,
    };
    err(code, error.to_string())
}
