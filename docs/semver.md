# Semver and API freeze

The first stable release is **1.0.0**. Each subsequent release requires the
exact-revision gates in
[`PRODUCTION-READINESS.md`](../PRODUCTION-READINESS.md); version metadata alone
does not certify a release.

This document is the advertised-surface contract. Breaking the frozen
surface without a CHANGELOG **Breaking** entry is a bug.

CI: `scripts/check-semver.sh` (job `semver-checks` in
`.github/workflows/ci.yml`) runs `cargo-semver-checks` on the Rust library,
see [the gate](#semver-gate) below. CLI help snapshots, the FFI header, and
`schema/diarization-result-v1.json` cover the other doors.

## Advertised surfaces

The frozen Rust surface is **every `pub` item that is not `#[doc(hidden)]`
and is reachable in one of the seven checked feature sets** below. The
"Contract" column names the entry points consumers should build on; other
public items in those sets are checked the same way.

| Surface | Contract | Gate |
|---------|----------|------|
| Product library (`pipeline-native` + `vbx`, or `pipeline-local`) | Crate root `Pipeline`, `PipelineBuilder`, `PipelineConfig` (every field except `experimental`), `ClustererKind`, `PipelineError`; `pipeline_v2::{ConfigError, ExecutionProvider, StageTimings, MAX_AUDIO_SAMPLES}`; `ModelRegistry`, `ProfileModels`, `RegistryError`, `models::{Manifest, ManifestError}`; `clusterer::{AsNormConfig, CohortSource, DomainProfile, VOXCONVERSE, AMI}`; `VbxClusterer`, `VbxClustererConfig`; `wav::load_audio` | semver sets `product`, `local`; rustdoc |
| Result types | `types::{DiarizationResult, SpeakerTurn, Segment, SpeakerSummary, AudioMeta, Provenance, SpeakerId, TimeRange, Confidence, Profile, SampleRate}` | every semver set; JSON schema |
| BYO / no inference runtime | `pipeline::{LegacyPipeline, LegacyPipelineError}`, `streaming::{StreamingPipeline, LatencyPreset}`, `Embedder`, `EmbedderError`, `EnergyVad`, `VadConfig`, `VadError`, `VoiceActivityDetector`, `DiarizationConfig`, `ClusterConfig`, `ConfigError`, `Clusterer`, `ClustererError`, `AhcClusterer`, `VbxClusterer::from_dir` (`vbx`) with `--no-default-features` | semver sets `byo`, `byo-vbx`; `docs/library-mode.md`; job `ort-free-core` |
| Supplied sessions | `FbankOnnxExtractor::from_runtimes`, `fbank_onnx::SessionPoolError`, `onnx::InferenceRuntime`, tensors, errors and CPU helpers | `byo-infer`, `byo-infer-vbx` |
| Speaker features | `FbankExtractor::prepare_embedding_into`, `features::FbankWorkspace`, `embedder::normalize_embedding` | every set |
| CLI (`--features cli`) | Flags in `tests/snapshots/snapshot_cli_test__help_top_level.snap` | insta snapshot |
| Python | `polyvoice.Pipeline`, `polyvoice.DiarizationResult` | wheel tests |
| C FFI | [`include/polyvoice.h`](../include/polyvoice.h) ABI v3 | `ffi_smoke` |
| JSON | [`schema/diarization-result-v1.json`](../schema/diarization-result-v1.json) | `polyvoice schema`; additive fields only |

Additive changes on these surfaces are fine (new optional JSON fields, new
CLI flags, new FFI enum slots that keep old numbers). Removals, renames, and
meaning changes are breaking.

### Extensibility rules

Which Rust additions stay compatible is decided per type, not by habit:

- **Configuration structs are `#[non_exhaustive]`**: `PipelineConfig`,
  `ExperimentalConfig`, `AsNormConfig`, `VbxClustererConfig`,
  `DomainProfile`. Construct them from `Default` (or `AsNormConfig::new`,
  the domain constants) and assign fields; struct literals do not compile
  outside the crate. Adding a field is a minor change.
- **Enums are `#[non_exhaustive]`**: `ClustererKind`, `ExecutionProvider`,
  `Profile`, `CohortSource`, and every error enum on the checked surfaces
  (`PipelineError`, `pipeline_v2::ConfigError`, `RegistryError`,
  `ManifestError`, `DownloadError`, `ClustererError`, `PldaError`,
  `AsNormError`, `SegmentationError`, `ResegmentError`, `WavError`,
  `VadError`, `LegacyPipelineError`, `types::ConfigError`, `EmbedderError`).
  Match with a wildcard arm; adding a variant is a minor change.
- **Output structs are `#[non_exhaustive]`**: `DiarizationResult`,
  `SpeakerSummary`, `AudioMeta`, `Provenance`. Consumers read them and use
  `DiarizationResult::new` / `Default` to build test values, so a new JSON
  field is additive in Rust as well.
- **Value types stay exhaustive**: `SpeakerTurn`, `Segment`, `TimeRange`,
  `Word`, `WordAlignment`, `Transcript`, `SpeakerId`, `Confidence`,
  `SampleRate`. Consumers construct them, so adding a field is **breaking**.
- `PipelineConfig::experimental` (`ExperimentalConfig`) is outside the
  freeze: its fields may change in any minor release and none of them
  changes the shipped defaults.

## Out of freeze

- `PipelineConfig::experimental` and everything it switches
- `#[doc(hidden)]` items: `cli_common`, `clusterer::{plda, assign,
  short_filter}`, `models::{adapter, metadata, verify}` — still compiled,
  ignored by `cargo-semver-checks`
- Tract execution characteristics and model support. The compatibility check
  covers Rust signatures including the file constructor. Product builds
  accept only CPU and auto providers.
- MCP protocol/tool API (`mcp`); experimental even though its engine is native
- Silero, CAM++ / ECAPA / ERes2Net, EP-only knobs
- Domain profile `callhome` (uncalibrated placeholder)
- Kernel crate internals and bench binaries
- Experimental CLI flags already hidden (`--v2`)

The CLI rejects `--legacy`; it is not a supported runtime fallback.

## Semver gate

The crates.io-only 1.1.0 release has no Git tag. The baseline is
`28bf637dd31fb5dbd63a591e749640ff4ba4b29d` until a newer reachable stable
`vX.Y.Z` tag exists. Tags on the candidate itself and prerelease tags are
excluded. To compare another revision, set `SEMVER_BASELINE=<rev>`.
For a future crates.io-only release update the pinned SHA and its regression
test. Kernel compatibility is checked against the published 0.1.4 API.

| Set | Features |
|-----|----------|
| `product` | `pipeline-native`, `vbx` |
| `byo` | none |
| `byo-vbx` | `clusterer`, `vbx` |
| `local` | `pipeline-local` |
| `byo-infer` | `infer` |
| `byo-infer-vbx` | `infer`, `vbx` |
| `tract-compat` | `backend-tract`, `embedder`, `segmentation`, `clusterer` |

The Tract set checks source compatibility while the runtime remains
experimental. The gate skips features absent at the baseline and standalone
`infer` before 1.1.0. Each comparison assumes a minor change. On stable
releases a detected break requires a higher major version and a
`### Breaking` section under Unreleased or the current version.

`scripts/check-semver.sh --probe` hides `EnergyVad` and the crate-root
`Pipeline` in a scratch copy and requires every compared set to report a
removal. CI runs both checks on full builds. Regression tests separately
check streaming boundaries, embedding validation, CLI inputs and MCP output.

## Release-candidate window

Require at least **one published, qualified 1.0 release candidate**. A second
candidate and a minimum calendar waiting period are **not mandatory**:
promotion depends on verified evidence. Publish the first qualifying candidate
only when the API boundary is finalized and the other readiness gates have evidence.
Record candidate revisions, publication dates, consumer results and resolved
regressions in the release evidence.

An API/ABI/CLI/JSON compatibility break requires migration notes and a new
candidate. Compatible fixes also require a new candidate and rerunning
affected gates; final artifact checks must use the exact candidate being
promoted. At promotion, all gates in [readiness](../PRODUCTION-READINESS.md)
must pass and no release-blocking regression may remain open. Experimental
MCP/tract and companion ASR do not expand the frozen batch-product scope.

## Versioning after 1.0

| Change | Version |
|---|---|
| Compatible fix | Patch |
| Additive API with compatible defaults | Minor |
| Removal or incompatible default | Major, with migration notes |

Use `bash scripts/bump-version.sh --rust-only 1.2.0` for a Rust release or
`bash scripts/bump-version.sh --python-only 1.0.1` for a Python release.
The original single-version invocation updates both. A push of a `v*` tag
starts the combined publishing workflow. Do not push one for an independent
Rust or Python release.

## How to change a frozen symbol

1. Write the failing test or snapshot first when that surface is already tested.
2. Note the break in CHANGELOG `### Breaking` in the same PR.
3. `cargo semver-checks check-release` must report it if it is a Rust API break.
4. Do not rely on “pre-1.0, anything goes.”
