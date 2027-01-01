//! polyvoice-mcp — MCP (Model Context Protocol) stdio server: the agent front door.
//!
//! The server runs the native diarization pipeline and preserves the 1.1
//! summary and detailed responses. Set `verbosity` to `canonical` for full
//! results and specific pipeline error codes. Stdout is reserved for JSON-RPC.

#[path = "polyvoice_mcp/output.rs"]
mod output;

use anyhow::Result;
use output::{CANONICAL, DiarizeOutput, project};
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::{ErrorData, ServerCapabilities, ServerConfig};
use rmcp::{ServerHandler, ServiceExt, schemars, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};

use polyvoice::cli_common;
use polyvoice::models::ModelRegistry;
use polyvoice::pipeline_v2::PipelineConfig;
use polyvoice::types::{DEFAULT_AHC_THRESHOLD, DiarizationResult, Profile, SampleRate};
use polyvoice::wav::read_wav;

// Numeric error codes mirror include/polyvoice.h (do not invent new ones).
const ERR_INVALID_ARG: i32 = 1;
const ERR_AUDIO_TOO_LONG: i32 = 3;
const ERR_MODEL_LOAD: i32 = 10;
const ERR_INFERENCE: i32 = 11;
const ERR_REGISTRY: i32 = 30;
const ERR_INTERNAL: i32 = 99;

/// Build a structured MCP error carrying the FFI `{code, message}` payload.
/// Only genuine bad-input failures map to JSON-RPC invalid params; server-side
/// failures (model load, inference, registry, internal) are internal errors.
fn err(code: i32, message: impl Into<String>) -> ErrorData {
    let message = message.into();
    let data = Some(serde_json::json!({ "code": code, "message": message }));
    if code == ERR_INVALID_ARG {
        ErrorData::invalid_params(message, data)
    } else {
        ErrorData::internal_error(message, data)
    }
}

// ----- tool input/output DTOs (strict schemas; additionalProperties: false) -----

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct DiarizeInput {
    /// Path to a mono 16 kHz WAV file to diarize.
    path: String,
    /// Model profile: "balanced" (default) or "mobile".
    #[serde(default)]
    profile: Option<String>,
    /// Clusterer: "vbx" (default, PLDA + VB-HMM, matches CLI) or "ahc"
    /// (fixed-threshold cosine AHC).
    #[serde(default)]
    clusterer: Option<String>,
    /// AHC cosine-similarity threshold when clusterer is "ahc" (default 0.45).
    /// Ignored for "vbx".
    #[serde(default)]
    threshold: Option<f32>,
    /// Cap the number of speakers (clustering ceiling, 1..=255).
    #[serde(default)]
    max_speakers: Option<usize>,
    /// Optional directory with VBx PLDA `.npy` params (overrides env/registry).
    #[serde(default)]
    vbx_plda_dir: Option<String>,
    /// "concise" (default) returns the summary. "detailed" adds speaker-labelled turns.
    /// "canonical" returns numeric speaker ids, segments, audio, provenance and specific error codes.
    #[serde(default)]
    verbosity: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `path` is part of the tool input schema; the stub errors without reading it
struct TranscribeInput {
    /// Path to a mono 16 kHz WAV file to transcribe.
    path: String,
}

#[derive(Debug, Serialize, JsonSchema)]
struct Capabilities {
    /// Server name.
    name: String,
    /// Server (crate) version.
    version: String,
    /// Tool names this server exposes.
    tools: Vec<String>,
    /// Whether speech-to-text is available (requires the opt-in polyvoice-asr crate).
    asr_available: bool,
    /// Output formats the diarize CLI/library can project to.
    output_formats: Vec<String>,
    /// Model profiles available.
    profiles: Vec<String>,
}

#[derive(Clone)]
struct PolyvoiceMcp;

#[tool_router]
impl PolyvoiceMcp {
    fn new() -> Self {
        Self
    }

    #[tool(
        name = "polyvoice.capabilities",
        description = "List the tools, version, ASR availability, and output formats of this server."
    )]
    fn capabilities(&self) -> Json<Capabilities> {
        Json(Capabilities {
            name: "polyvoice-mcp".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            tools: vec![
                "polyvoice.diarize".to_owned(),
                "polyvoice.transcribe".to_owned(),
                "polyvoice.diarize_and_transcribe".to_owned(),
                "polyvoice.capabilities".to_owned(),
            ],
            asr_available: false,
            output_formats: vec![
                "rttm".to_owned(),
                "json".to_owned(),
                "srt".to_owned(),
                "vtt".to_owned(),
                "txt".to_owned(),
            ],
            profiles: vec!["balanced".to_owned(), "mobile".to_owned()],
        })
    }

    #[tool(
        name = "polyvoice.diarize",
        description = "Diarize a WAV file (who spoke when). Returns a speaker summary by default. Set verbosity to detailed for labelled turns or canonical for the full result."
    )]
    fn diarize(
        &self,
        Parameters(input): Parameters<DiarizeInput>,
    ) -> Result<Json<DiarizeOutput>, ErrorData> {
        let result = run_diarize(&input)?;
        Ok(Json(project(&result, input.verbosity.as_deref())))
    }

    #[tool(
        name = "polyvoice.transcribe",
        description = "Transcribe a WAV file. Requires the optional polyvoice-asr crate, which is not installed."
    )]
    fn transcribe(
        &self,
        Parameters(_input): Parameters<TranscribeInput>,
    ) -> Result<Json<DiarizeOutput>, ErrorData> {
        Err(asr_unavailable())
    }

    #[tool(
        name = "polyvoice.diarize_and_transcribe",
        description = "Diarize + transcribe (who said what). Requires the optional polyvoice-asr crate, which is not installed."
    )]
    fn diarize_and_transcribe(
        &self,
        Parameters(_input): Parameters<DiarizeInput>,
    ) -> Result<Json<DiarizeOutput>, ErrorData> {
        // Transcription is unavailable without polyvoice-asr; fail as a whole and
        // tell the agent to call `polyvoice.diarize` for diarization-only output.
        Err(asr_unavailable())
    }
}

#[tool_handler]
impl ServerHandler for PolyvoiceMcp {
    fn get_info(&self) -> ServerConfig {
        // ServerConfig is #[non_exhaustive] — can't use a struct literal; mutate a
        // Default instead.
        let mut info = ServerConfig::default();
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info.instructions = Some(
            "polyvoice speaker diarization (pipeline v2 + VBx by default, same as the CLI). \
             Call polyvoice.diarize with a WAV path to get who-spoke-when; \
             polyvoice.capabilities to discover features. Pass clusterer=ahc for fixed-threshold \
             AHC. Transcription tools require the optional polyvoice-asr crate."
                .to_owned(),
        );
        info
    }
}

fn asr_unavailable() -> ErrorData {
    err(
        ERR_INTERNAL,
        "ASR is unavailable: install the optional `polyvoice-asr` companion crate to enable transcription",
    )
}

/// Resolve the optional `max_speakers` cap into the pipeline config's `u8`
/// ceiling (shared range check with the CLI).
fn resolve_max_speakers(max_speakers: Option<usize>) -> Result<u8, ErrorData> {
    match max_speakers {
        None => Ok(PipelineConfig::default().max_speakers),
        Some(n) => cli_common::max_speakers_u8(n).map_err(|e| err(ERR_INVALID_ARG, e.to_string())),
    }
}

fn mcp_root() -> Result<Option<std::path::PathBuf>, ErrorData> {
    let Some(raw) = std::env::var_os("POLYVOICE_MCP_ROOT") else {
        return Ok(None);
    };
    std::path::PathBuf::from(raw)
        .canonicalize()
        .map(Some)
        .map_err(|e| err(ERR_INVALID_ARG, format!("POLYVOICE_MCP_ROOT: {e}")))
}

fn reject_parent_dir(p: &Path, label: &str) -> Result<(), ErrorData> {
    if p.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(err(
            ERR_INVALID_ARG,
            format!("{label} path traversal rejected"),
        ));
    }
    Ok(())
}

/// Nearest existing ancestor of `path`, canonicalized. A missing leaf stops
/// at the parent that does exist (`.` when nothing relative exists yet), so
/// the caller can confine that ancestor without stating whether the leaf exists.
fn canonical_existing_ancestor(path: &Path) -> std::io::Result<PathBuf> {
    let mut acc = PathBuf::new();
    let mut last_existing: Option<PathBuf> = None;
    for component in path.components() {
        acc.push(component.as_os_str());
        match acc.try_exists() {
            Ok(true) => last_existing = Some(acc.clone()),
            Ok(false) => break,
            Err(e) if last_existing.is_none() => return Err(e),
            Err(_) => break,
        }
    }
    last_existing
        .unwrap_or_else(|| PathBuf::from("."))
        .canonicalize()
}

/// Audio path for [`run_diarize`]. When `root` is set, an ancestor outside
/// that root is rejected before any leaf existence check.
fn open_audio_path(path: &Path, root: Option<&Path>) -> Result<PathBuf, ErrorData> {
    reject_parent_dir(path, "audio")?;
    if let Some(root) = root {
        let ancestor = canonical_existing_ancestor(path)
            .map_err(|e| err(ERR_INVALID_ARG, format!("audio: {e}")))?;
        if !ancestor.starts_with(root) {
            return Err(err(ERR_INVALID_ARG, "audio is outside POLYVOICE_MCP_ROOT"));
        }
        if !path.is_file() {
            return Err(err(
                ERR_INVALID_ARG,
                format!("no such file: {}", path.display()),
            ));
        }
    } else if !path.is_file() {
        return Err(err(
            ERR_INVALID_ARG,
            format!("no such file: {}", path.display()),
        ));
    }
    confine_path(path, root, "audio")
}

fn map_pipeline_run_error(
    e: polyvoice::pipeline_v2::PipelineError,
    verbosity: Option<&str>,
) -> ErrorData {
    use polyvoice::pipeline_v2::PipelineError;
    if verbosity != Some(CANONICAL) {
        return err(ERR_INFERENCE, e.to_string());
    }
    let code = match &e {
        PipelineError::UnsupportedSampleRate { .. } => ERR_INVALID_ARG,
        PipelineError::AudioTooLong { .. } => ERR_AUDIO_TOO_LONG,
        PipelineError::Registry(_) => ERR_REGISTRY,
        _ => ERR_INFERENCE,
    };
    err(code, e.to_string())
}

fn confine_path(
    p: &Path,
    root: Option<&Path>,
    label: &str,
) -> Result<std::path::PathBuf, ErrorData> {
    reject_parent_dir(p, label)?;
    let canon = p
        .canonicalize()
        .map_err(|e| err(ERR_INVALID_ARG, format!("{label}: {e}")))?;
    if let Some(root) = root
        && !canon.starts_with(root)
    {
        return Err(err(
            ERR_INVALID_ARG,
            format!("{label} is outside POLYVOICE_MCP_ROOT"),
        ));
    }
    Ok(canon)
}

/// Run the production (pipeline v2) diarization path quietly, mapping failures
/// to FFI-coded MCP errors. Defaults match the CLI: VBx clusterer + registry
/// PLDA auto-download when `vbx_plda_dir` is unset. `..` components are
/// always rejected. When `POLYVOICE_MCP_ROOT` is set, the nearest existing
/// ancestor must stay under it — a missing leaf outside the root is "outside",
/// not "no such file".
fn run_diarize(input: &DiarizeInput) -> Result<DiarizationResult, ErrorData> {
    let root = mcp_root()?;
    let path = open_audio_path(Path::new(&input.path), root.as_deref())?;
    let pipeline = build_pipeline(input, root.as_deref())?;
    let (samples, sr_hz) = read_wav(&path).map_err(|e| err(ERR_INVALID_ARG, e.to_string()))?;
    let sr = SampleRate::new(sr_hz)
        .ok_or_else(|| err(ERR_INVALID_ARG, format!("invalid sample rate {sr_hz} Hz")))?;
    pipeline
        .run(&samples, sr)
        .map_err(|e| map_pipeline_run_error(e, input.verbosity.as_deref()))
}

fn build_pipeline(
    input: &DiarizeInput,
    root: Option<&Path>,
) -> Result<polyvoice::Pipeline, ErrorData> {
    let profile: Profile = input
        .profile
        .as_deref()
        .unwrap_or("balanced")
        .parse()
        .map_err(|e: polyvoice::types::ProfileParseError| err(ERR_INVALID_ARG, e.to_string()))?;
    let clusterer_kind = cli_common::parse_clusterer_kind(
        input.clusterer.as_deref().unwrap_or("vbx"),
        input.threshold.unwrap_or(DEFAULT_AHC_THRESHOLD),
    )
    .map_err(|e| err(ERR_INVALID_ARG, e.to_string()))?;
    let max_speakers = resolve_max_speakers(input.max_speakers)?;

    let registry = ModelRegistry::default().map_err(|e| err(ERR_REGISTRY, e.to_string()))?;
    registry
        .ensure_for_profile(profile)
        .map_err(|e| err(ERR_MODEL_LOAD, e.to_string()))?;

    let vbx_plda_dir = input
        .vbx_plda_dir
        .as_deref()
        .map(|s| confine_path(Path::new(s), root, "vbx_plda_dir"))
        .transpose()?;
    let config = cli_common::product_pipeline_config(cli_common::ProductParts {
        profile,
        clusterer: clusterer_kind,
        vbx_plda_dir,
        max_speakers: input.max_speakers.is_some().then_some(max_speakers),
        embed_window_secs: None,
        execution_provider: polyvoice::pipeline_v2::ExecutionProvider::auto(),
        as_norm: None,
        domain: None,
    });
    cli_common::build_v2_pipeline(config, registry)
        .map_err(|e| err(ERR_MODEL_LOAD, format!("{e:#}")))
}

#[tokio::main]
async fn main() -> Result<()> {
    cli_common::limit_malloc_arenas();
    // Reserve stdout for JSON-RPC.
    let service = PolyvoiceMcp::new()
        .serve(rmcp::transport::io::stdio())
        .await?;
    service.waiting().await?;
    Ok(())
}

#[allow(clippy::unwrap_used)]
#[cfg(test)]
#[path = "polyvoice_mcp/tests.rs"]
mod tests;
