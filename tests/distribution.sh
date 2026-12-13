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
import hashlib
import os
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

evidence = Path("target/tauri-evidence")
for name in ("LICENSE.txt", "THIRD-PARTY-LICENSES.txt"):
    (evidence / name).write_text("license fixture\n", encoding="utf-8")
locks = []
for path in map(Path, ["Cargo.lock", "src-tauri/Cargo.lock", "package-lock.json"]):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = f"fixture: {path.as_posix()}\n".encode()
    path.write_bytes(contents)
    locks.append(f"SHA-256 {path.as_posix()}: {hashlib.sha256(contents).hexdigest()}\n")
for target, binary in {
    "x86_64-pc-windows-msvc": Path("game-screen-pick.exe"),
    "aarch64-pc-windows-msvc": Path("game-screen-pick.exe"),
    "aarch64-apple-darwin": Path("Game Screen Pick.app/Contents/MacOS/game-screen-pick"),
}.items():
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"binary fixture")
    # Each archive must match the provenance and licenses from its own build.
    headers = f"Game Screen Pick 2.0.4\nSource commit: {os.environ['FIXTURE_COMMIT']}\nTarget: {target}\n" + "".join(locks)
    build_info = headers.encode("utf-8")
    (evidence / f"{target}.txt").write_bytes(build_info)
    prefix = "Game Screen Pick.app/Contents/Resources/licenses/" if target.endswith("darwin") else ""
    entries = {
        binary.as_posix(): binary.read_bytes(),
        prefix + "BUILD-INFO.txt": build_info,
        **{prefix + path.name: path.read_bytes() for path in evidence.glob("*LICENSE*.txt")},
    }
    for kind in ("valid", "changed-binary", "changed-license", "missing-info", "traversal", "link"):
        packaged = entries.copy()
        if kind == "changed-binary":
            packaged[binary.as_posix()] = b"substituted binary"
        if kind == "changed-license":
            packaged[prefix + "LICENSE.txt"] = b"substituted license"
        if kind == "missing-info":
            del packaged[prefix + "BUILD-INFO.txt"]
        if kind == "traversal":
            packaged[prefix + "../escape"] = b"unexpected path"
        with ZipFile(f"{target}-{kind}.zip", "w") as archive:
            for name, contents in packaged.items():
                if kind == "link" and name == prefix + "LICENSE.txt":
                    name = ZipInfo(name)
                    name.create_system = 3
                    name.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(name, contents)
PY
linux=x86_64-unknown-linux-gnu
sed "s/aarch64-apple-darwin/$linux/" target/tauri-evidence/aarch64-apple-darwin.txt > target/tauri-evidence/BUILD-INFO.txt
printf 'appimage fixture' > smoke.AppImage
"$python" -I scripts/distribution.py "$linux" smoke.AppImage smoke.AppImage
reject_image() {
  if "$python" -I scripts/distribution.py "$linux" "$1" "$2" > rejected.log 2>&1; then
    printf 'Expected rejection of %s / %s on Linux\n' "$1" "$2" >&2
    exit 1
  fi
  grep -F 'Expected the packaged AppImage' rejected.log > /dev/null
}
: > empty.AppImage
reject_image different.AppImage smoke.AppImage
reject_image old.zip old.zip
reject_image empty.AppImage empty.AppImage
for target in x86_64-pc-windows-msvc aarch64-pc-windows-msvc aarch64-apple-darwin; do
  case "$target" in
    *-windows-msvc) executable=game-screen-pick.exe ;;
    *-darwin) executable='Game Screen Pick.app/Contents/MacOS/game-screen-pick' ;;
  esac
  cp "target/tauri-evidence/$target.txt" target/tauri-evidence/BUILD-INFO.txt
  "$python" -I scripts/distribution.py "$target" "$executable" "$target-valid.zip"
  for invalid in changed-binary changed-license missing-info traversal link; do
    if "$python" -I scripts/distribution.py "$target" "$executable" "$target-$invalid.zip" > rejected.log 2>&1; then
      printf 'Expected rejection of %s on %s\n' "$invalid" "$target" >&2
      exit 1
    fi
  done
done
printf 'changed lockfile\n' >> src-tauri/Cargo.lock
if "$python" -I scripts/distribution.py "$target" "$executable" "$target-valid.zip" > rejected.log 2>&1; then
  printf 'Expected rejection after a lockfile changed\n' >&2
  exit 1
fi
grep -F 'Build lockfile changed after staging: src-tauri/Cargo.lock' rejected.log > /dev/null
printf 'Product distribution evidence contracts passed\n'
