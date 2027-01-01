# Production readiness and the 1.0 contract

Rust [1.2.0](https://crates.io/crates/polyvoice/1.2.0) and
[kernels 0.1.5](https://crates.io/crates/polyvoice-kernels/0.1.5) are a
crates.io-only release with local validation. Vox-3 accuracy matched the
previous revision. The loaded development host could not confirm the 117×
speed floor. AVX2 was tested under Linux emulation. Hardware VNNI throughput
and the full release qualification remain unverified for this revision.

The Rust-only [1.1.0 release](https://crates.io/crates/polyvoice/1.1.0)
at `28bf637` added supplied runtime sessions and reusable Fbank buffers.
Validation covered local consumers and Vox-3. The full platform evidence
below belongs to 1.0.0. Python and prebuilt binaries remain at 1.0.0.

**Released: 1.0.0 on 2026-10-01. Verdict: GO for the native CPU batch product.**
The qualified release revision is `80bf4b1f95f8ca43b8f9351d717eddd72ac5f9cb`.
Later documentation or CI changes on `master` do not redefine that immutable
release or inherit its exact-revision qualification.

- [crates.io](https://crates.io/crates/polyvoice/1.0.0),
  [PyPI](https://pypi.org/project/polyvoice/1.0.0/) and
  [GitHub Release](https://github.com/ekhodzitsky/polyvoice/releases/tag/v1.0.0).
- [Source CI](https://github.com/ekhodzitsky/polyvoice/actions/runs/36872127154)
  and [candidate PR checks](https://github.com/ekhodzitsky/polyvoice/pull/114/checks).
- [Trusted Linux and isolated Darwin measurements](https://github.com/ekhodzitsky/polyvoice/actions/runs/36872147600).
- [Registry-backed consumers on four platforms](https://github.com/ekhodzitsky/polyvoice/actions/runs/36872152458).
- [Tag release workflow](https://github.com/ekhodzitsky/polyvoice/actions/runs/36895132997):
  release gate, four-platform consumers and both registry publishers passed.
  The GitHub asset uploader failed on report metadata; the draft was completed
  manually after checking all 13 product asset hashes and all four wheel hashes.
  The complete platform-separated reports are retained in the release's
  `polyvoice-1.0.0-quality-evidence.tar.gz` attachment. The failed publishing job
  is not presented as a successful CI run.

[RC1](https://github.com/ekhodzitsky/polyvoice/releases/tag/v1.0.0-rc.1) was
published and qualified before promotion. A second RC or calendar delay is
not mandatory; every technical gate remains required. The
[pre-candidate review](docs/release-readiness-review.md) is a dated historical
NO-GO, superseded for 1.0.0 by the evidence above.

## Supported product scope

The 1.0 product is **batch speaker diarization on CPU**, using powerset
segmentation, ResNet34 INT8 embeddings and VBx clustering (v2). The default
production model pair is `powerset_int8` + `resnet34_int8`. The result is
speaker turns, not speaker identity or transcription.

| Surface | Intended 1.0 contract |
|---------|-----------------------|
| Rust | Crate-root `Pipeline`, configuration, errors and result types; `pipeline-native,vbx` with model downloads, or `pipeline-local` with caller-provided local assets |
| CLI | `cli` uses the native v2 + VBx pipeline; documented flags, exit behavior and JSON output |
| Python | Installed `polyvoice` wheel, `Pipeline` and result API, using the same native engine |
| C FFI | Published header, ABI v3, lifecycle, status codes and input validation |
| JSON | Versioned [result schema](schema/diarization-result-v1.json) |

`--clusterer ahc` changes clustering within v2. It does not select the former
Silero pipeline. The product CLI rejects `--legacy`.

Existing BYO Rust API commitments remain: `LegacyPipeline`,
`StreamingPipeline`, `Embedder`, `EnergyVad` and local VBx loading stay within
the [advertised API policy](docs/semver.md). Their caller-supplied models and
streaming latency do not inherit the native batch accuracy/performance
claim. Native powerset streaming is not a 1.0 requirement.

| Adjacent surface | Release scope |
|------------------|---------------|
| MCP | Opt-in experimental protocol/tool surface. Uses native diarization, but its tool API is outside the 1.0 stability promise |
| tract and ONNX-file adapters | Experimental inference alternatives; not required for native product qualification |
| Companion ASR / Parakeet | Independent product and dependency lifecycle; its ONNX Runtime dependency does not block diarization 1.0 |
| Hosted services | Authentication, tenant isolation, scheduling, quotas and SLA are deployment responsibilities. Library 1.0 does not certify an unattended multi-tenant service |

## Dependency contract

**No ONNX Runtime** is already the core diarization contract. It does not
mean no C/C++ code, no system libraries, or zero Rust crates.

- Empty default features provide the BYO core with normal Rust dependencies.
- Native Darwin inference compiles C shims and links Accelerate/BNNS.
- Native Linux uses Rust kernels by default; `system-openblas` explicitly
  enables the optional LP64 OpenBLAS backend.
- Download-enabled builds pull TLS dependencies, including `ring` native
  code. `pipeline-local` omits the downloader and its TLS graph.
- Python also depends on the Python runtime/ABI.

Literal zero external crates and fully pure-Rust Darwin inference are
long-term goals, not prerequisites for 1.0. Accurate dependency disclosure,
locked release inputs, and reproducible backend selection are prerequisites.
See the [dependency strategy](docs/strategy/zero-deps.md) for the exact terms
and feature/platform matrix.

## Platforms and required release evidence

The qualified 1.0.0 native target set is:

| Platform | Rust target | Required 1.0 evidence |
|----------|-------------|-----------------------|
| Linux x86_64 | `x86_64-unknown-linux-gnu` | Packaged Rust consumer, CLI and C consumer run on target; native model smoke and platform quality gate |
| Linux ARM64 | `aarch64-unknown-linux-gnu` | Same checks on ARM64 hardware; cross-compilation alone is insufficient |
| macOS ARM64 | `aarch64-apple-darwin` | Same checks plus the locked Darwin scoreboard |
| Windows x86_64 | `x86_64-pc-windows-msvc` | Same checks with the shipped DLL/header and executable |

All four rows passed the published artifact gate for 1.0.0. Release metadata must record supported OS baselines,
CPU requirements, system libraries and compiler versions. macOS Intel and
other targets are not in this release matrix. wasm32 checks cover the
algorithm/BYO subset, not complete native diarization.

For each target, test an external Rust consumer against the packaged crate
with empty defaults, `pipeline-native,vbx`, and `pipeline-local`. Run a
consumer against the actual release CLI and C library/header, including
invalid input, errors, lifecycle and JSON compatibility. The local-assets
consumer must run without HTTP/TLS dependencies or network access. Source
tree tests alone are insufficient evidence for packaged artifacts.

Python qualification is per **wheel platform, interpreter and ABI**. The
tag release workflow qualifies Linux x86_64/ARM64, macOS ARM64 and Windows
x86_64 using CPython 3.12 through the [artifact gate](docs/release-artifacts.md). Before advertising any wheel combination, install that artifact in a
clean environment and test import, real diarization, results and errors.
`requires-python >=3.9` is package metadata, not proof of wheel availability
or qualification for every newer interpreter. Publish the tested matrix
with each release; do not infer it from source-only Python CI.

## Quality and resource evidence

The [benchmark protocol](docs/BENCHMARKS.md) remains the source of truth for
accuracy. Existing measurements establish baselines, not certification of a
future release candidate:

| Native CPU measurement | VoxConverse-test DER₀ (232 files) | AMI-test DER₀ (16 files) | Evidence |
|------------------------|-----------------------------------|-------------------------|----------|
| Linux x86_64, 2026-09-13 | 13.34% | 24.19% | [Report](benchmarks/results/linux-cpu-native-der-2026-09-13-vbx-ahc/) |
| Darwin ARM64, 2026-09-22 | 13.33% | 23.61% | [Report](benchmarks/results/darwin-native-der-2026-09-22/) |

Release evidence must cover full VoxConverse-test and AMI-test plus at least
one additional licensed corpus or documented fixed subset. Publish file
lists, collar/overlap policy, aggregate metrics and predeclared regression
thresholds. A small smoke test does not replace full-split evaluation.
A held-out Linux native reference is now recorded for all 129 NOTSOFAR evaluation
meetings: DER₀ micro **38.338620%**, macro **36.704850%**, with a predeclared
2 pp regression budget for each aggregate. The [protocol and repeatability evidence](docs/notsofar-eval.md)
include complete coverage, checksums and failure cases. This reference does not
replace a run on the release revision or qualification on other platforms.

The [release evidence gate](docs/release-quality.md) now requires complete reports
for the exact release commit before publication. It retains model/PLDA hashes,
hosts and commands; old or missing measurements block release. Provisioned Linux
and isolated Darwin runners must produce fresh passing evidence.

Each supported platform needs a native quality gate; full-split reference
runs remain required on Linux x86_64 and Darwin ARM64.

The Darwin Vox-3 protocol (euqef / fuzfh / msbyq, collar 0, balanced v2 + VBx,
INT8 pair) retains **all** floors from
[`tests/native_scoreboard.json`](tests/native_scoreboard.json):

| Characteristic | Release limit |
|----------------|---------------|
| DER₀ micro | ≤ 7.11% |
| DER₀ macro | ≤ 7.39% |
| Real-time factor | ≥ 117× |
| On-disk INT8 pair | ≤ 8,414,314 bytes |
| Peak process RSS | ≤ 556 MiB |

A speed gain cannot excuse a memory or accuracy regression. Timing and RSS
must use the reference host/protocol; these numbers are not portable speed
promises for arbitrary hardware. Record Linux performance separately on its
reference host, including jobs and wall/per-file timing.

Every qualifying report must identify the candidate revision, artifact and
model hashes, features, dataset/protocol, host and toolchain. A green report
from another revision is historical evidence until the release gate checks
its applicability; changed model or inference code requires fresh runs.

## 1.0 GO checklist

The 1.0.0 evidence is linked above. These requirements remain mandatory for
future releases; a successful earlier version does not qualify a new commit.

- **API boundary finalized.** Advertised Rust features, CLI, Python,
      C ABI and JSON contracts have compatibility checks. Publicly reachable
      implementation details are resolved before the final freeze.
- **Dependency/build contract enforced.** No ONNX Runtime in core product
      graphs; downloader-free local mode; explicit Linux BLAS selection;
      locked release inputs and disclosed native/system dependencies.
- **Quality and resource gates enforced.** Revision-bound full-split
      Vox/AMI, an additional corpus, platform quality checks, and all five
      Darwin scoreboard limits pass without lowering floors.
- **Packaged consumers pass.** Actual Rust packages, CLI assets, Python
      wheels and C artifacts pass the target/surface matrix above; supported
      OS, CPU and Python combinations are published.
- **Repository release checks pass.** Formatting, clippy, tests,
      compatibility, dependency/security checks and documentation checks pass
      for the release candidate; unresolved failures are not waived by this document.
- **Release candidate qualified.** At least one published, qualified candidate
      under the [RC policy](docs/semver.md#release-candidate-window),
      with no minimum calendar waiting period,
      with consumer evidence and no unresolved release-blocking regressions.
- **Readiness reviewed for the exact release.** Record the final verdict
      with the tagged release evidence; the supported scope and limitations
      in this document remain part of that decision.

Future release decisions require this checklist and successful publication
workflows. The completed 1.0.0 publication and its GitHub upload recovery are
recorded above. Experimental tract performance,
Parakeet runtime upgrades and removal of every external Rust crate are
tracked separately and must not be substituted for these batch-product gates.
