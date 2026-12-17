#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
target=${NATIVE_PR_TARGET:?native target is required}

case "${1:-}" in
  before)
    prefix=${RUNNER_TEMP:?runner temp directory is required}/ffmpeg
    case "$target" in
      *-pc-windows-msvc)
        pwsh -NoLogo -NoProfile -File scripts/install-ci-windows-tools.ps1 -Prefix "$(cygpath -w "$prefix")"
        printf 'RUSTFLAGS=-C target-feature=+crt-static\n' >> "$GITHUB_ENV"
        ;;
      aarch64-apple-darwin|x86_64-unknown-linux-gnu)
        sh scripts/install-ci-ffmpeg.sh "$prefix"
        printf '%s/bin\n' "$prefix" >> "$GITHUB_PATH"
        ;;
      *) printf 'Unsupported native target: %s\n' "$target" >&2; exit 1 ;;
    esac
    ;;
  after)
    ffmpeg -version
    ffprobe -version
    printf 'Installing Rust toolchain license material\n'
    rustup component add rust-docs rust-src
    printf 'Collecting license and build evidence for %s\n' "$target"
    sh scripts/stage-release.sh "$target"
    printf 'Running the Rust library quality gate\n'
    if [[ "$target" == *-pc-windows-msvc ]]; then
      # Share one native fixture across test binaries and isolated repetitions.
      helper="$RUNNER_TEMP/process-fixture.exe"
      rustc --edition=2024 --target "$target" tests/support/process_fixture.rs -o "$helper"
      GAME_SCREEN_PICK_PROCESS_HELPER=$(cygpath -w "$helper")
      export GAME_SCREEN_PICK_PROCESS_HELPER RUST_TEST_NOCAPTURE=1
    fi
    if [[ "$target" != aarch64-pc-windows-msvc ]]; then
      exec sh tests/check.sh
    fi

    # Keep the original failure even if the isolated diagnostics pass.
    status=0
    sh tests/check.sh || status=$?
    printf 'Checking Windows ARM64 runtime shutdown in isolation\n'
    cargo test --locked --target "$target" --test runtime_windows -- --test-threads=1 || status=$?
    test_name=windows_media_cancellation_removes_partial_files_and_owned_descendants
    cargo test --locked --target "$target" --test media "$test_name" -- --exact --list |
      grep -F "$test_name: test"
    for attempt in 1 2 3; do
      printf 'Windows ARM64 native test %s/3\n' "$attempt"
      cargo test --locked --target "$target" --test media "$test_name" -- --exact --nocapture || status=$?
    done
    exit "$status"
    ;;
  *) printf 'Usage: %s before|after\n' "$0" >&2; exit 2 ;;
esac
