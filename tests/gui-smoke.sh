#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
  printf 'Usage: %s TARGET EXECUTABLE DISTRIBUTION\n' "$0" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
python=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) python=python ;;
esac
"$python" -I scripts/distribution.py "$@"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
binary=$2
if [[ $1 == x86_64-unknown-linux-gnu ]]; then
  # The outer ELF is the AppImage runtime. Inspect the application's own ELF.
  package=$(realpath "$2")
  (cd "$scratch" && env -u APPIMAGE_EXTRACT_AND_RUN "$package" --appimage-extract usr/bin/game-screen-pick)
  binary=$scratch/squashfs-root/usr/bin/game-screen-pick
  [[ -f $binary && ! -L $binary && -x $binary ]]
fi
sh scripts/inspect-binary.sh "$binary" "$1" "$scratch/report"
cat "$scratch/report"
"$python" -I tests/gui-launch.py "$2" --target "$1"
