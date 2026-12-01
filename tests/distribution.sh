#!/bin/sh
# Exercise product verification without building or publishing GUI archives.
set -eu
cd "$(dirname "$0")/.."
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
python=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) python=python ;;
esac
mkdir -p "$scratch/scripts" "$scratch/target/tauri-evidence"
cp scripts/distribution.py "$scratch/scripts/"
cd "$scratch"
git init -q
git -c user.name=Fixture -c user.email=fixture@example.invalid commit --allow-empty -qm fixture
export FIXTURE_COMMIT
FIXTURE_COMMIT=$(git rev-parse HEAD)
printf '{"version": "2.0.4"}\n' > package.json
"$python" -I - <<'PY'
import os
from pathlib import Path
from zipfile import ZipFile

evidence = Path("target/tauri-evidence")
for name in ("LICENSE.txt", "THIRD-PARTY-LICENSES.txt"):
    (evidence / name).write_text("license fixture\n", encoding="utf-8")
for target, binary in {
    "x86_64-unknown-linux-gnu": Path("game-screen-pick"),
    "aarch64-pc-windows-msvc": Path("game-screen-pick.exe"),
    "aarch64-apple-darwin": Path("Game Screen Pick.app/Contents/MacOS/game-screen-pick"),
}.items():
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"binary fixture")
    # Each archive must match the provenance and licenses from its own build.
    headers = f"Game Screen Pick 2.0.4\nSource commit: {os.environ['FIXTURE_COMMIT']}\nTarget: {target}\n"
    (evidence / f"{target}.txt").write_text(headers, encoding="utf-8")
    prefix = "Game Screen Pick.app/Contents/Resources/licenses/" if target.endswith("darwin") else ""
    entries = {
        binary.as_posix(): binary.read_bytes(),
        prefix + "BUILD-INFO.txt": headers.encode(),
        **{prefix + path.name: path.read_bytes() for path in evidence.glob("*LICENSE*.txt")},
    }
    for kind in ("valid", "changed-binary", "changed-license", "missing-info"):
        packaged = entries.copy()
        if kind == "changed-binary":
            packaged[binary.as_posix()] = b"substituted binary"
        if kind == "changed-license":
            packaged[prefix + "LICENSE.txt"] = b"substituted license"
        if kind == "missing-info":
            del packaged[prefix + "BUILD-INFO.txt"]
        with ZipFile(f"{target}-{kind}.zip", "w") as archive:
            for name, contents in packaged.items():
                archive.writestr(name, contents)
PY
for target in x86_64-unknown-linux-gnu aarch64-pc-windows-msvc aarch64-apple-darwin; do
  case "$target" in
    *-windows-msvc) executable=game-screen-pick.exe ;;
    *-darwin) executable='Game Screen Pick.app/Contents/MacOS/game-screen-pick' ;;
    *) executable=game-screen-pick ;;
  esac
  cp "target/tauri-evidence/$target.txt" target/tauri-evidence/BUILD-INFO.txt
  "$python" -I scripts/distribution.py "$target" "$executable" "$target-valid.zip"
  for invalid in changed-binary changed-license missing-info; do
    if "$python" -I scripts/distribution.py "$target" "$executable" "$target-$invalid.zip" > rejected.log 2>&1; then
      printf 'Expected rejection of %s on %s\n' "$invalid" "$target" >&2
      exit 1
    fi
  done
done
printf 'Product distribution evidence contracts passed\n'
