#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
  printf 'Usage: %s TARGET EXECUTABLE ZIP\n' "$0" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
python=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) python=python ;;
esac
report=$(mktemp)
trap 'rm -f "$report"' EXIT
sh scripts/inspect-binary.sh "$2" "$1" "$report"
cat "$report"
"$python" -I scripts/distribution.py "$@"
"$python" -I tests/gui-launch.py "$2"
