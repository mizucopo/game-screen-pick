#!/bin/sh
set -eu
if [ "$#" -gt 1 ]; then
  printf 'Usage: sh tests/check-fixtures.sh [FIXTURE_DIRECTORY]\n' >&2
  exit 2
fi
fixtures=$(cd "${1:-$(dirname "$0")/fixtures}" && pwd)
cd "$(dirname "$0")/.."
fixture_build=$(mktemp -d)
trap 'rm -rf "$fixture_build"' EXIT HUP INT TERM
rustfmt --edition 2024 --check tests/fixture_inputs.rs
rustc --edition=2024 --deny warnings --test "$PWD/tests/fixture_inputs.rs" -o "$fixture_build/check-fixtures"
(cd "$fixtures" && "$fixture_build/check-fixtures")
