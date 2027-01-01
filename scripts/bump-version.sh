#!/usr/bin/env bash
# Bump both releases by default. A Rust-only bump still updates the core
# path dependency pinned by python/Cargo.lock.
set -euo pipefail

usage() {
    echo 'Usage: bump-version.sh [--rust-only|--python-only] <new-version>' >&2
    exit 2
}

mode=both
case "${1:-}" in
    --rust-only|--python-only) mode="$1"; shift ;;
esac
[[ $# == 1 ]] || usage
version="$1"
number='(0|[1-9][0-9]*)'
id="($number|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
semver="^${number}[.]${number}[.]$number(-$id([.]$id)*)?([+][0-9A-Za-z-]+([.][0-9A-Za-z-]+)*)?$"
[[ "$version" =~ $semver ]] || usage

# A wheel version must also be valid PEP 440. Cargo accepts extra prerelease
# labels such as "experimental" that would make pyproject.toml unusable.
if [[ "$mode" != --rust-only ]]; then
    pre='([.-]?(alpha|a|beta|b|preview|pre|rc|c)[.-]?[0-9]*)?'
    post='(-[0-9]+|[.-]?(post|rev|r)[.-]?[0-9]*)?'
    dev='([.-]?dev[.-]?[0-9]*)?'
    build='([+][a-z0-9]+([.-][a-z0-9]+)*)?'
    pep440="^[0-9]+[.][0-9]+[.][0-9]+${pre}${post}${dev}${build}$"
    normalized=$(printf '%s' "$version" | LC_ALL=C tr '[:upper:]' '[:lower:]')
    [[ "$normalized" =~ $pep440 ]] || usage
fi

cd "$(dirname "$0")/.."

set_version() {
    sed -i.bak "s/^version = \".*\"/version = \"${version}\"/" "$1"
    rm "$1.bak"
}

bump_changelog() {
    local file="$1"
    if grep -Fq "## [${version}]" "$file"; then
        return
    fi
    awk -v ver="$version" -v date="$(date +%Y-%m-%d)" '
        /^## \[Unreleased\]/ {
            print
            print ""
            print "## [" ver "] - " date
            next
        }
        { print }
    ' "$file" > "$file.tmp"
    mv "$file.tmp" "$file"
}

echo "Bumping to v${version} ($mode)..."
if [[ "$mode" != --rust-only ]]; then
    set_version python/Cargo.toml
    set_version python/pyproject.toml
fi

if [[ "$mode" == --python-only ]]; then
    cargo update --manifest-path python/Cargo.toml -p polyvoice-python --precise "$version"
    bump_changelog python/CHANGELOG.md
else
    set_version Cargo.toml
    old='[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?([+][0-9A-Za-z.-]+)?'
    sed -E -i.bak "s/polyvoice $old/polyvoice $version/" tests/cli_smoke_test.rs
    rm tests/cli_smoke_test.rs.bak
    sed -E -i.bak "s/\"crate_version\": \"$old\"/\"crate_version\": \"$version\"/" tests/der_baseline.json
    rm tests/der_baseline.json.bak
    for manifest in Cargo.toml fuzz/Cargo.toml polyvoice-asr-sherpa/Cargo.toml python/Cargo.toml; do
        cargo update --manifest-path "$manifest" -p polyvoice --precise "$version"
    done
    bump_changelog CHANGELOG.md
fi

echo "Done. Review the version and lockfile changes."
if [[ "$mode" == both ]]; then
    echo "  git add -A && git commit -m \"chore(release): bump version to ${version}\""
    echo "  git tag v${version}"
fi
