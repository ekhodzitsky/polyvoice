# Release artifact qualification

The tag release workflow calls `release-artifacts.yml`. Publication to crates.io,
GitHub Releases and PyPI depends on successful artifact consumer checks. A
source-tree test or successful compilation alone does not qualify a release.

## Matrix

| Surface | Linux x86_64 | Linux ARM64 | macOS ARM64 | Windows x86_64 |
|---------|--------------|-------------|-------------|----------------|
| CLI binary | Ubuntu 24.04 | Ubuntu 24.04 | macOS 15 | Windows Server 2022 / MSVC |
| C library + header archive | Same host | Same host | Same host | Same host; includes import library |
| Python wheel | CPython 3.12 | CPython 3.12 | CPython 3.12 | CPython 3.12 |
| Packaged Rust consumers | BYO, BYO+VBx, infer, native, local | Same | Same | Same |

These are the tested hosts, not a promise of compatibility with every older OS.
Linux is GNU/glibc, with Rust kernels and no system OpenBLAS. Wheels must pass
maturin's PyPI tag/compliance check; the filename records the actual platform
and CPython ABI. No abi3 or blanket Python >=3.9 wheel promise is made by this
matrix. Source builds on other Python versions are separate from wheel support.
macOS Intel, Linux musl, Windows ARM64 and full native wasm are not qualified.

The manual Python Wheels workflow also runs installed-wheel inference before
uploading its artifacts. It does not publish. Its manylinux build environment
may produce a different tag; its report identifies the exact tested wheel.

## Published 1.0.0 artifacts

The [stable release](https://github.com/ekhodzitsky/polyvoice/releases/tag/v1.0.0)
contains CLI binaries, C library/header archives and CPython 3.12 wheels for
all four platforms above. Wheel tags are `manylinux_2_34_x86_64`,
`manylinux_2_34_aarch64`, `macosx_11_0_arm64` and `win_amd64` (all `cp312`).
These ABI tags do not extend the tested-host matrix or imply Python 3.9 wheels.

## Recover a GitHub-only upload failure

If registry publication succeeded but GitHub asset upload failed, preserve the
release tag and the immutable registry packages. `Complete GitHub release`
(`release-github.yml`) accepts the original Release run ID and tag. It checks
that the run's commit matches the tag and that the release gate, four consumer
jobs and both registry publishers succeeded. It reuses those tested artifacts,
bundles platform quality reports and uploads only to GitHub. It does not rerun
`cargo publish`, republish wheels, move tags or waive failed technical checks.
A successful recovery run documents recovery; the original failed attempt
remains visible in workflow history.

## What the gate executes

`scripts/smoke-release-artifacts.py` uses only Python's standard library plus
the platform C compiler, Cargo and native loader inspection tools. It:

1. Copies the checked-in 26-second `fuzfh.wav` real-speech fixture into a fresh
   temporary directory. No source-tree working directory is used for inference.
2. Downloads the INT8 pair and six PLDA assets from the embedded manifest,
   verifies SHA-256, and supplies a dedicated model directory to consumers.
   Native model loaders also enforce their normal signature verification.
   The source model cache is never consulted. An optional `--assets-dir` can
   supply separately fetched assets locally; hashes are still mandatory.
3. Runs the copied release CLI; installs the exact wheel into a fresh venv
   with `--no-index --no-deps`; compiles a C caller against the extracted
   library and header; builds external Rust consumers from the extracted
   `.crate` with empty defaults, BYO+VBx, native+VBx and local-only features.
   A separate `infer` run checks the extracted crate with supplied sessions
   and rejects Tract, ORT or native kernels in its normal and build graph.
4. Runs real native inference, requires nonempty bounded speaker turns and
   the expected crate version, and checks the C invalid-sample-rate status.
   Missing data or failed inference is an error, never a skip.
5. Inspects ELF imports plus `ldd` on Linux, Mach-O imports on macOS, and PE
   imports on Windows. Runtime execution catches loader failures as well.
   Linux permits libc/libm/libgcc and the standard threading/dl/rt/util loader
   libraries; Darwin permits OS libraries/frameworks (including Accelerate);
   Windows permits the named OS/VC runtime imports listed in the harness.
   The wheel may additionally import its Python runtime. ONNX Runtime,
   OpenBLAS, Torch, TensorFlow, MKL and OpenMP imports are rejected.
6. Writes a success report only after every requested surface succeeds.
   Reports include artifact SHA-256, revision/worktree state, OS, interpreter,
   model/fixture hashes, import lists, Rust kernel resolution and results.

The CLI file, wheel and C archive uploaded after the check are the same files
that were tested. Rust publication re-packages the same clean checkout with
`--locked` and byte-compares the resulting `.crate` to the tested archive
before invoking `cargo publish --locked`. Reports are retained with release
artifacts. This is a functional packaging gate, not a DER/performance gate.

## Consumer scenarios

The gate additionally runs deterministic scenarios through CLI, C, installed
wheel and both external native Rust consumers. Reports retain input hashes,
commands and per-scenario results. All native front doors must agree on the
shared inputs:

- Real speech and a mixture of the two halves of that recording. The mixture
  checks handling of simultaneous input signals; it is not a labeled overlap
  accuracy benchmark and does not replace the corpus gates.
- Empty audio and 100 samples at 16 kHz: the native segmenter rejects inputs
  below 100 ms. Rust checks the segmentation error, Python checks `OSError`,
  and the current C ABI returns `POLYVOICE_ERR_INFERENCE`. CLI must fail with
  the short-audio diagnostic. One second of silence must return zero speakers.
- Exactly one hour at 16 kHz, with the real-speech fixture at both ends and
  silence between them. Results must contain speech in both the first and last
  minute. This exercises the inclusive duration boundary, not the memory cost
  of an hour of uninterrupted dense speech. One additional sample must fail.
- Invalid sample rate for sample-array APIs; malformed WAV and invalid profile
  for CLI; missing and corrupt local models for the downloader-free Rust path.
  Errors are checked by variant/status/exception or a specific stderr diagnostic,
  not merely by whether the process failed.

The external BYO consumers now run `LegacyPipeline` with a caller-provided
constant embedder. They cover empty/short/silent input, invalid VAD settings,
speech, mixed tones, the hour boundary and over-limit rejection. BYO accepts
empty input, unlike the native segmenter; its mocked speaker output does not
establish native-model accuracy. Local Rust resolution also rejects the
downloader/TLS dependency graph.

On Linux, inference runs inside an unprivileged seccomp launcher that denies
socket creation and outbound network calls, inherited by descendants. This
test-only C helper uses the compiler already required by the C consumer; it
is excluded from the published Rust crate and adds no product dependency.
On Darwin, inference uses the OS sandbox with network operations denied.
Both modes require a child probe to observe OS permission errors for IPv4/IPv6
TCP and UDP before any inference is accepted. Setup downloads, Cargo builds
and wheel installation happen outside that restriction.

Windows uses application-scoped Windows Filtering Platform filters for the
consumer executable and the base Python interpreter (used by venv redirectors).
IPv4/IPv6 bind and connect operations are denied. The runner account needs WFP
administration rights; unavailable rights fail the check. Filters belong to a
[dynamic WFP session](https://learn.microsoft.com/en-us/windows/win32/api/fwpmu/nf-fwpmu-fwpmengineopen0)
and disappear when its launcher exits, including on termination. A kill-on-close
job also prevents a timed-out launcher leaving its consumer running. Loopback
controls before and after the denial probe check that connectivity outside the
launcher still works; the installed wheel interpreter gets an additional probe.
These filters cover the named executables, not arbitrary unrelated child tools.

All supported platforms require enforced isolation; there is no proxy-only
success fallback. Network isolation here is independent of the exclusive-host
requirement for Darwin performance timing.

## Published dependency prerequisite

Rust 1.2.0 requires `polyvoice-kernels` 0.1.5 or a compatible patch.
Both packages were published from `cb9ec68` on crates.io only. Publish kernels first,
then verify the packaged core against the registry with no staging patch.

Rust 1.1.0 requires at least `polyvoice-kernels` 0.1.4. Both were published
on crates.io only. Their source commits are `28bf637` and `e56b283`, respectively.
Python wheels and GitHub binaries remain at 1.0.0.

PR/manual checks package both crates and use **unpacked kernel archives** as
an explicit prepublication patch. They do not use the kernel source directory
and do not claim to verify crates.io availability. Reports say
`staged archives (not publication-ready)`.

Tag releases set `require_registry: true`. They package core alone, omit the
staging patch, and require the native/local consumer's kernel dependency to
have a registry source. Missing published dependencies block **all** product
publishers. The kernel release must therefore be reviewed and published
separately before tagging the core release. Nothing in the smoke workflow
publishes kernels automatically or silently weakens this prerequisite.

### Kernel publication preparation

The 0.1.3 package audit found and restored the public
`POWERSET_MIN_SAMPLES` export from 0.1.2. CI compares against the published
0.1.5 API on Linux and on both Apple backends. The kernel archive includes
the MIT copyright/license notice and a backend/dependency README. The 0.1.5 release adds
packed x86-64 INT8 kernels and preserves the default backend selection.

Local preparation on 2026-09-30 verified the locked publish dry-run,
196 Linux API compatibility checks, and a consumer outside the workspace
using the unpacked archive on stable Rust and MSRV 1.94.0. The consumer checks
public constants, GEMM results, missing-model errors, parallelism controls
and scratch reclamation. The workspace advisory, license, ban and source
checks pass. The default Linux kernel graph contains 24 external packages
including build/proc-macro dependencies; this is not a zero-dependency crate.
The audit adds no dependency. Packaged full-inference scenarios remain
covered by the four-platform artifact workflow.

Before a separately authorized publication:

1. Choose a clean, reviewed commit with successful CI, including kernel API
   checks and staged artifact consumers. Record its SHA and archive SHA-256.
2. Run `cargo publish --dry-run --locked -p polyvoice-kernels` from that commit.
   Inspect `target/package/polyvoice-kernels-0.1.5.crate`, including its
   `.cargo_vcs_info.json`, manifest, README, license and source files. A dry-run
   verifies packaging/building; it does not upload or prove registry availability.
3. Obtain explicit publication approval for that version and commit. Only then
   run `cargo publish --locked -p polyvoice-kernels`. Do not use a core release
   tag to publish this dependency.
4. Verify the registry version and checksum, then dispatch Release artifacts
   on the chosen core revision with `require_registry=true`. Retain all four
   platform reports; staged archive reports cannot substitute for this check.

Kernel publication alone does not qualify core 1.0 or its release candidates,
or replace the deferred isolated M1 Pro quality/performance run.

To check that prerequisite without publishing, dispatch Release artifacts
with `require_registry=true`. To test staged packages, leave it false.
Locally, package both crates and run the harness with their archive paths:

```bash
cargo package --locked --no-verify -p polyvoice-kernels -p polyvoice
python scripts/smoke-release-artifacts.py \
  --crate target/package/polyvoice-1.2.0.crate \
  --staged-kernel target/package/polyvoice-kernels-0.1.5.crate \
  --report /tmp/polyvoice-package-report.json
```

Omit `--staged-kernel` to require registry dependencies. Use `--cli`, `--ffi`
and `--wheel` to qualify their actual release files. Tests for corrupted or
missing assets, invalid inference output, loader failures and unsafe archives:

```bash
python scripts/test-release-artifacts.py
```
