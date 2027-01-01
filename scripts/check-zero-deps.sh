#!/usr/bin/env bash
# Zero-dependency aspiration gate for polyvoice.
#
# The core budget includes build dependencies; runtime exclusions use normal edges.
#   0. At most 23 external package versions for core and supplied sessions
#   1. No `ort` in intentional pure-Rust library combos (delegates to check-ort-free.sh)
#   2. No `earshot` without feature `vad-earshot`
#   3. No `tract` without feature `backend-tract`; `backend-tract` /
#      `pipeline-tract` must not pull `ort`
#
# The production CLI uses native kernels. Tract is opt-in via backend-tract or cli-tract.
# An **opt-in** pure-Rust v2 path exists (backend-tract + powerset rewrite +
# FP32 ResNet) — see docs/strategy/zero-deps.md — but is not product default.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

fail_if_pkg() {
  local pkg="$1"
  local label="$2"
  shift 2
  local graph
  graph="$(cargo tree --locked -e normal --prefix none "$@")" || exit 1
  if grep -q "^${pkg} v" <<< "$graph"; then
    echo "FAIL: ${pkg} leaked into ${label}:"
    printf '%s\n' "$graph"
    exit 1
  fi
  echo "OK: no ${pkg} in ${label}"
}

require_pkg() {
  local pkg="$1"
  local label="$2"
  shift 2
  local graph
  graph="$(cargo tree --locked -e normal --prefix none "$@")" || exit 1
  if ! grep -q "^${pkg} v" <<< "$graph"; then
    echo "FAIL: expected ${pkg} in ${label} but cargo tree found nothing"
    exit 1
  fi
  echo "OK: ${pkg} present in ${label}"
}

# Count name/version pairs, ignoring repeated nodes, proc-macro annotations
# and the root package. Tests and workspace siblings are separate consumers.
check_core_budget() {
  local label="$1" graph count limit=23
  shift
  graph="$(cargo tree --locked -p polyvoice -e normal,build --prefix none "$@")" || exit 1
  if ! count="$(awk '
      $2 !~ /^v[0-9]+[.][0-9]+[.][0-9]+/ {exit 1}
      NR == 1 {if ($1 != "polyvoice") exit 1; next}
      !seen[$1, $2]++ {n++}
      END {if (!NR) exit 1; print n+0}
  ' <<< "$graph")"; then
    echo "FAIL: unexpected cargo tree output for $label"
    printf '%s\n' "$graph"
    exit 1
  fi
  if (( count > limit )) ||
      grep -Eq '^(anyhow|ndarray|serde_json|tracing-attributes|tract-.*|ort(-sys)?|polyvoice-kernels) v' <<< "$graph"; then
    echo "FAIL: $label core graph ($count/$limit packages)"
    printf '%s\n' "$graph"
    exit 1
  fi
  echo "OK: $label core graph ($count/$limit packages)"
}

echo "=== 0. core dependency budget ==="
check_core_budget default
check_core_budget minimal --no-default-features
for features in infer clusterer infer,clusterer; do
  check_core_budget "--features $features" --no-default-features --features "$features"
done

echo "=== 1. ort-free library graphs ==="
bash scripts/check-ort-free.sh

echo ""
echo "=== 2. earshot stays opt-in ==="
fail_if_pkg earshot "--no-default-features" --no-default-features
fail_if_pkg earshot "default features"
# With feature, must pull earshot (weights-in-crate pure-Rust VAD).
require_pkg earshot "--features vad-earshot" --features vad-earshot
# vad-earshot alone must not require ort.
fail_if_pkg ort "--features vad-earshot only" --features vad-earshot

echo ""
echo "=== 3. tract stays opt-in and does not pull ort ==="
fail_if_pkg tract-onnx "--no-default-features" --no-default-features
fail_if_pkg tract-onnx "default features"
fail_if_pkg 'tract-.*' "--features infer" --no-default-features --features infer
require_pkg tract-onnx "--features backend-tract" --features backend-tract
fail_if_pkg ort "--features backend-tract only" --no-default-features --features backend-tract
fail_if_pkg ort "--features pipeline-tract,vbx" --no-default-features --features pipeline-tract,vbx
fail_if_pkg ort "--features cli-tract" --no-default-features --features cli-tract
require_pkg tract-onnx "--features cli-tract" --no-default-features --features cli-tract
fail_if_pkg ort "--features embedder-native" --no-default-features --features embedder-native
require_pkg polyvoice-kernels "--features embedder-native" --no-default-features --features embedder-native
fail_if_pkg ort "--features segmenter-native" --no-default-features --features segmenter-native
require_pkg polyvoice-kernels "--features segmenter-native" --no-default-features --features segmenter-native
fail_if_pkg ort "--features pipeline-native,vbx" --no-default-features --features pipeline-native,vbx
fail_if_pkg tract-onnx "--features pipeline-native,vbx" --no-default-features --features pipeline-native,vbx
fail_if_pkg ort "--features cli-native" --no-default-features --features cli-native
fail_if_pkg tract-onnx "--features cli-native" --no-default-features --features cli-native
require_pkg polyvoice-kernels "--features cli-native" --no-default-features --features cli-native
fail_if_pkg ort "--features cli" --no-default-features --features cli
fail_if_pkg tract-onnx "--features cli" --no-default-features --features cli
require_pkg polyvoice-kernels "--features cli" --no-default-features --features cli
fail_if_pkg ort "--features ffi" --no-default-features --features ffi
fail_if_pkg ort "--all-features" --all-features

echo ""
echo "=== 3b. polyvoice-asr cli does not enable polyvoice/onnx ==="
# Parakeet still depends on ort. The polyvoice package in that graph must not.
graph="$(cargo tree --locked -p polyvoice-asr --features cli -e normal -i ort --prefix none)"
if grep -q '^polyvoice v' <<< "$graph"; then
  echo "FAIL: polyvoice depends on ort via polyvoice-asr --features cli:"
  printf '%s\n' "$graph"
  exit 1
fi
echo "OK: polyvoice-asr --features cli does not enable polyvoice/onnx"

echo ""
echo "=== 4. status snapshot (informational) ==="
cat <<'EOF'
| Surface                              | Native dylib? | Notes |
|--------------------------------------|---------------|-------|
| default = [] library                 | no            | BYO embedder + EnergyVad |
| vad-earshot                          | no            | pure-Rust VAD; DER Δ vs Silero ~+2.6pp (opt-in only) |
| infer                                | no            | runtime contracts and CPU settings; no tract or ort |
| backend-tract                        | no            | tract-onnx only; **no ort** |
| pipeline-tract + vbx                 | no            | v2 stack without libonnxruntime |
| cli-tract                            | no            | same CLI bins; tract; no ort |
| embedder-native                      | no            | hand-written ResNet34 kernels |
| segmenter-native                     | no            | hand-written powerset + LSTM |
| pipeline-native / cli-native         | no            | v2 + kernels; no ort/tract |
| backend-tract + ResNet FP32 / CAM++  | no tract dylib| pure-Rust ONNX; FP32 parity OK |
| backend-tract + ResNet INT8          | no            | load/run only — cosine ~0 vs ort; **unsafe** for DER |
| backend-tract + shipping powerset    | n/a           | LOAD FAIL (If / InstanceNorm) |
| backend-tract + powerset rewrite     | no            | export-powerset-tract.py; pipeline remaps; N=1; smoke DER ≈ ort |
| pipeline-native / cli / ffi / python | no            | **product default** (kernels) |
| polyvoice --all-features                 | no            | core crate has no ort |
| polyvoice-asr                            | yes (ort)     | Parakeet TDT only |
EOF

echo ""
echo "OK: zero-deps invariants hold."
echo "Product default is cli (kernels, no ort). Core crate has no ONNX Runtime."
echo "See docs/strategy/zero-deps.md"
