#!/usr/bin/env bash
# Semver gate for the advertised Rust surfaces (docs/semver.md).
#
# Compare against the last stable release, including crates.io-only releases.
# SEMVER_BASELINE=<git rev> selects an explicit baseline. Stable API breaks
# require both a new major version and a CHANGELOG section.
#
#   scripts/check-semver.sh          # gate (CI)
#   scripts/check-semver.sh --probe  # prove the gate sees a deliberate break
#
# Feature sets whose features do not exist at the baseline are skipped with a
# notice: a feature introduced after the last release has no contract yet.
#
# --probe uses the working tree itself as the baseline and a scratch copy with
# two frozen entry points hidden as the candidate, so the only difference the
# tool can see is the deliberate removal; pending release breaks do not
# contaminate the result.
set -euo pipefail

cd "$(dirname "$0")/.."

# name|space-separated features ("" = no features: the BYO surface)
SURFACES=(
    "product|pipeline-native vbx"
    "byo|"
    "byo-vbx|clusterer vbx"
    "local|pipeline-local"
    "byo-infer|infer"
    "byo-infer-vbx|infer vbx"
    "tract-compat|backend-tract embedder segmentation clusterer"
)

mode="gate"
case "${1:-}" in
    "") ;;
    --probe) mode="probe" ;;
    *) echo "usage: $0 [--probe]" >&2; exit 2 ;;
esac

command -v cargo-semver-checks >/dev/null || {
    echo "cargo-semver-checks is not installed (cargo install cargo-semver-checks --locked)" >&2
    exit 2
}

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# 1.2.0 was published without a v* tag. Ignore older tags and pre-releases.
# Skip tags on HEAD to keep release CI from comparing the candidate to itself.
published_baseline() {
    local pinned=cb9ec686cf6daca910438cc17868f8efe4722f3a tag
    tag=$(git tag --merged HEAD --no-contains HEAD --sort=-version:refname |
        awk -F. '/^v[0-9]+[.][0-9]+[.][0-9]+$/ {
            major = substr($1, 2) + 0
            if (major > 1 || (major == 1 && ($2 > 2 || ($2 == 2 && $3 > 0)))) {
                if (!found) print
                found = 1
            }
        }')
    echo "${tag:-$pinned}"
}

# Keep generated rustdoc output separate for baseline and candidate builds.
unset CARGO_TARGET_DIR
current="."
if [ "$mode" = "gate" ]; then
    baseline="${SEMVER_BASELINE:-$(published_baseline)}"
    baseline_root="$tmp/baseline"
    mkdir -p "$baseline_root"
    git archive "$baseline" | tar -xf - -C "$baseline_root"
else
    baseline="working tree"
    baseline_root="$PWD"
    current="$tmp/probe"
    mkdir -p "$current"
    git ls-files -z --cached --others --exclude-standard \
        | tar --null -T - -cf - | tar -xf - -C "$current"
    # Avoid the incompatible GNU/BSD sed -i and replacement newline syntaxes.
    awk '/^pub (mod (vad|pipeline_v2);|use (vad|pipeline_v2)::)/ {print "#[doc(hidden)]"}
         {print}' "$current/src/lib.rs" >"$tmp/hidden.rs"
    mv "$tmp/hidden.rs" "$current/src/lib.rs"
    echo "probe: EnergyVad (BYO) and the crate-root Pipeline (product) hidden"
fi
baseline_version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$baseline_root/Cargo.toml" | head -1)"
echo "baseline: $baseline (polyvoice $baseline_version)"

baseline_has_feature() {
    grep -Eq "^$1[[:space:]]*=" "$baseline_root/Cargo.toml"
}

ran=0
broken=()
for entry in "${SURFACES[@]}"; do
    name="${entry%%|*}"
    features="${entry#*|}"
    # 1.0 declared infer but deliberately failed to compile without Tract.
    case "$name:$baseline_version" in
        byo-infer*:0.*|byo-infer*:1.0.*)
            echo "--- $name: skipped (standalone infer requires 1.1.0)"
            continue ;;
    esac
    args=(--only-explicit-features)
    skip=""
    for f in $features; do
        if baseline_has_feature "$f"; then
            args+=(--features "$f")
        else
            skip="$f"
        fi
    done
    if [ -n "$skip" ]; then
        echo "--- $name: skipped (feature '$skip' does not exist at $baseline)"
        continue
    fi
    echo "--- $name: features [${features:-none}]"
    ran=$((ran + 1))
    log="$tmp/$name.log"
    if cargo semver-checks check-release \
        --manifest-path "$current/Cargo.toml" \
        --baseline-root "$baseline_root" \
        --release-type minor \
        "${args[@]}" >"$log" 2>&1; then
        grep -E "Checked|Summary" "$log" || true
    elif grep -q "requires new major version" "$log"; then
        cat "$log"
        broken+=("$name")
    else
        echo "cargo-semver-checks failed to run for $name:" >&2
        cat "$log" >&2
        exit 2
    fi
done

if [ "$ran" -eq 0 ]; then
    echo "no surface could be compared against $baseline" >&2
    exit 2
fi

if [ "$mode" = "probe" ]; then
    if [ "${#broken[@]}" -eq "$ran" ]; then
        echo "probe detected on every compared surface ($ran/$ran)"
        exit 0
    fi
    echo "probe missed: ${#broken[@]}/$ran surfaces reported the break" >&2
    exit 1
fi

if [ "${#broken[@]}" -eq 0 ]; then
    echo "no advertised-surface break against $baseline"
    exit 0
fi

echo "advertised-surface break on: ${broken[*]}"
current_version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
IFS=. read -r cur_major cur_minor _ <<<"$current_version"
IFS=. read -r base_major base_minor _ <<<"$baseline_version"
bumped=0
if [ "$cur_major" -gt "$base_major" ] || { [ "$base_major" -eq 0 ] && [ "$cur_minor" -gt "$base_minor" ]; }; then
    bumped=1
fi
declared=0
if awk -v version="$current_version" '/^## \[/{f=($2=="[Unreleased]" || $2=="[" version "]"); next} f && /^### Breaking/{found=1} END{exit !found}' CHANGELOG.md; then
    declared=1
fi
if [ "$bumped" -eq 1 ] && [ "$declared" -eq 1 ]; then
    echo "break is declared: version $baseline_version -> $current_version and CHANGELOG Unreleased or $current_version has '### Breaking'"
    exit 0
fi
[ "$bumped" -eq 1 ] || echo "  missing: bump the major version (minor only before 1.0); have $current_version vs baseline $baseline_version" >&2
[ "$declared" -eq 1 ] || echo "  missing: a '### Breaking' section under Unreleased or $current_version in CHANGELOG.md" >&2
exit 1
