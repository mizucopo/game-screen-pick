#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -gt 1 ]; then
  printf 'Usage: sh tests/check.sh [NEW_QA_DIRECTORY]\n' >&2
  exit 2
fi
qa=${1:-}
if [ -n "$qa" ] && { [ -e "$qa" ] || [ -L "$qa" ]; }; then
  printf 'QA destination must not already exist: %s\n' "$qa" >&2
  exit 2
fi
if [ -n "${NATIVE_PR_TARGET:-}" ]; then
  set -- --target "$NATIVE_PR_TARGET"
else
  set --
fi
cargo fmt --all -- --check
cargo clippy --all-targets --locked "$@" -- -D warnings
if [ -n "$qa" ]; then
  # Isolate the opt-in output from ordinary tests and concurrent QA runs.
  mkdir -p target
  workspace=$(mktemp -d target/qa-run.XXXXXXXX)
  trap 'rm -rf "$workspace"' EXIT HUP INT TERM
  mkdir "$workspace/synthetic-qa"
  set -- "$@" --config "target.'cfg(all())'.runner = ['sh', '-c', 'cd \"\$0\" && exec \"\$@\"', '$workspace']"
fi
cargo test --locked --no-fail-fast "$@"
sh tests/licenses.sh
sh tests/distribution.sh
sh tests/install-ci-ffmpeg.sh
if [ -n "$qa" ]; then
  test -f "$workspace/synthetic-qa/publication/report.json"
  mv "$workspace/synthetic-qa" "$qa"
fi
