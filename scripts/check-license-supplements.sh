#!/bin/sh
# Check locked desktop dependencies for the requested distribution targets.
set -eu
cd "$(dirname "$0")/.."
test "$#" -gt 0 || { printf 'Usage: %s TARGET...\n' "$0" >&2; exit 2; }
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
status=0
for target do
  cargo metadata --locked --manifest-path src-tauri/Cargo.toml --format-version 1 \
    --filter-platform "$target" > "$scratch/metadata.json"
  if ! sh scripts/collect-licenses.sh --check-supplements "$target" "$scratch/metadata.json" "$scratch/licenses"; then
    status=1
  fi
done
exit "$status"
