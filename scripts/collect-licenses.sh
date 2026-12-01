#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) python=python ;;
esac
if [ "${1:-}" = --check-supplements ]; then
  exec "$python" -I scripts/collect-licenses.py "$@"
fi
sysroot=$(rustc --print sysroot)
exec "$python" -I scripts/collect-licenses.py --sysroot "$sysroot" "$@"
