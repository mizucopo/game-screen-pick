#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ -n "${NATIVE_PR_TARGET:-}" ]; then
  set -- --target "$NATIVE_PR_TARGET"
else
  set --
fi
cargo fmt --all -- --check
cargo clippy --all-targets --locked "$@" -- -D warnings
cargo test --locked --no-fail-fast "$@"
sh tests/licenses.sh
sh tests/distribution.sh
sh tests/install-ci-ffmpeg.sh
