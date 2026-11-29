#!/bin/sh
# Asset/provenance and publication state contracts, using local archives and a
# fake gh. No tags, releases, credentials, network, or remote assets are changed.
set -eu
# Native jq.exe otherwise translates LF to CRLF inside shell values/files.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) jq() { command jq --binary "$@"; } ;;
esac
cd "$(dirname "$0")/.."
repository=$(pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
printf '%s\n' \
  '{"reason":"compiler-artifact","target":{"name":"workflow","kind":["test"]},"executable":"/tmp/fixture-runner"}' \
  '{"reason":"build-finished","success":true}' > "$scratch/cargo.jsonl"
runner=$(jq -serf scripts/test-runner.jq "$scratch/cargo.jsonl")
test "$runner" = /tmp/fixture-runner
printf '%s\n' '{"reason":"build-finished","success":true}' > "$scratch/no-runner.jsonl"
if jq -serf scripts/test-runner.jq "$scratch/no-runner.jsonl" > /dev/null 2>&1; then
  printf 'A missing test runner must fail\n' >&2; exit 1
fi
cat "$scratch/cargo.jsonl" "$scratch/cargo.jsonl" > "$scratch/duplicate-runner.jsonl"
if jq -serf scripts/test-runner.jq "$scratch/duplicate-runner.jsonl" > /dev/null 2>&1; then
  printf 'Multiple test runners must fail\n' >&2; exit 1
fi
version=1.0.0
commit=0123456789012345678901234567890123456789
mkdir "$scratch/dist" "$scratch/roots" "$scratch/tools" "$scratch/remote"
python=${PYTHON:-python3}
# Resolve before adding the fixture's python wrapper to PATH, including CI's
# PYTHON=python. Otherwise that wrapper would recursively execute itself.
python=$("$python" -c 'import sys; sys.stdout.write(sys.executable)')
if command -v cygpath > /dev/null 2>&1; then python=$(cygpath -u "$python"); fi
# The shared builder must read the Japanese Cargo metadata even on a Windows
# installation whose default text encoding is not UTF-8.
"$python" - <<'LOCALE_CONTRACT'
import contextlib, importlib.util, io, sys, tempfile
from pathlib import Path
read_text = Path.read_text
def legacy_read(self, encoding=None, *args, **kwargs):
    return read_text(self, encoding or "cp1252", *args, **kwargs)
Path.read_text = legacy_read
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("product", "scripts/distribution.py")
product = importlib.util.module_from_spec(spec)
spec.loader.exec_module(product)
builds = []
product.controller.build_rust_distribution = lambda *args: builds.append(args)
with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
    sys.argv = ["distribution.py", "build", "x86_64-pc-windows-msvc", directory]
    product.main()
assert len(builds) == 1 and builds[0][1]["release_tag"]
LOCALE_CONTRACT
sha256() {
  "$python" -c 'import hashlib,sys; sys.stdout.write(hashlib.file_digest(open(sys.argv[1],"rb"),"sha256").hexdigest())' "$1"
}
archive_name() {
  case "$1" in
    aarch64-apple-darwin) printf 'game-screen-pick-%s-macos-arm64.tar.gz\n' "$version" ;;
    x86_64-unknown-linux-gnu) printf 'game-screen-pick-%s-linux-x86_64.tar.gz\n' "$version" ;;
    x86_64-pc-windows-msvc) printf 'game-screen-pick-%s-windows-x86_64.zip\n' "$version" ;;
    aarch64-pc-windows-msvc) printf 'game-screen-pick-%s-windows-arm64.zip\n' "$version" ;;
  esac
}
archive() {
  target=$1
  name=$(archive_name "$target")
  "$python" - "$scratch/roots/$target" "$scratch/dist/$name" <<'ARCHIVE'
import sys, tarfile, zipfile
from pathlib import Path
root, archive = map(Path, sys.argv[1:])
if archive.name.endswith('.zip'):
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                bundle.write(path, path.relative_to(root).as_posix())
else:
    with tarfile.open(archive, 'w:gz') as bundle:
        for path in sorted(root.rglob('*')):
            if path.is_file() or path.is_symlink():
                entry = bundle.gettarinfo(path, arcname=path.relative_to(root).as_posix())
                if entry.name == 'game-screen-pick': entry.mode = 0o755
                if entry.isfile():
                    with path.open('rb') as stream: bundle.addfile(entry, stream)
                else:
                    bundle.addfile(entry)
ARCHIVE
  printf '%s  %s\n' "$(sha256 "$scratch/dist/$name")" "$name" > "$scratch/dist/$name.sha256"
}
for target in aarch64-apple-darwin x86_64-unknown-linux-gnu x86_64-pc-windows-msvc aarch64-pc-windows-msvc; do
  root=$scratch/roots/$target
  mkdir -p "$root/licenses/rust" "$root/docs" "$root/assets"
  for file in DEPENDENCIES.txt LICENSE config.example.toml README.md CONTRIBUTING.md \
    assets/OFL.txt licenses/NotoSansJP-OFL.txt licenses/THIRD-PARTY-LICENSES.txt \
    licenses/rust/COPYRIGHT.html licenses/rust/SOURCE-LICENSES.txt \
    docs/release.md docs/technical-reference.md docs/ai-client.md docs/brave-search.md \
    docs/acceptance.md docs/verification.md; do
    printf 'fixture\n' > "$root/$file"
  done
  case "$target" in *windows*) binary=game-screen-pick.exe ;; *) binary=game-screen-pick ;; esac
  printf '#!/bin/sh\nexit 0\n' > "$root/$binary"
  chmod +x "$root/$binary"
  printf '[{"name":"fixture","version":"1.0.0","license":"MIT"}]\n' > "$root/licenses/dependencies.json"
  minimum_os=$(jq -er --arg target "$target" '.[$target].minimum_os' scripts/distribution-targets.json)
  binary_sha256=$(sha256 "$root/$binary")
  jq -n --arg version "$version" --arg commit "$commit" --arg target "$target" \
    --arg minimum_os "$minimum_os" --arg binary_sha256 "$binary_sha256" \
    '{schema:1,version:$version,commit:$commit,target:$target,dirty:false,
      minimum_os:$minimum_os,binary_sha256:$binary_sha256,rustc:"fixture",cargo:"fixture",
      external_commands:["ffmpeg","ffprobe"]}' > "$root/BUILD-INFO.json"
  archive "$target"
done
verify() { "$python" -I scripts/distribution.py verify "$scratch/dist" "$version" "$commit"; }
reject() {
  if "$@" > "$scratch/rejected.log" 2>&1; then
    printf 'Expected rejection: %s\n' "$*" >&2; exit 1
  fi
}
verify
cp -R "$scratch/dist" "$scratch/good"
mac=game-screen-pick-$version-macos-arm64
root=$scratch/roots/aarch64-apple-darwin
cp "$root/BUILD-INFO.json" "$scratch/good-info.json"
rm "$scratch/dist/$mac.tar.gz"
reject verify
cp "$scratch/good/$mac.tar.gz" "$scratch/dist/"
printf 'extra\n' > "$scratch/dist/extra"
reject verify
rm "$scratch/dist/extra"
cat "$scratch/good/$mac.tar.gz.sha256" >> "$scratch/dist/$mac.tar.gz.sha256"
reject verify
cp "$scratch/good/$mac.tar.gz.sha256" "$scratch/dist/"
printf 'corrupt\n' >> "$scratch/dist/$mac.tar.gz"
reject verify
cp "$scratch/good/$mac.tar.gz" "$scratch/dist/"
for edit in '.commit="wrong"' '.version="2.0.0"' '.target="x86_64-unknown-linux-gnu"' \
  '.dirty=true' '.minimum_os="macOS 15.0"' '.binary_sha256="wrong"'; do
  jq "$edit" "$scratch/good-info.json" > "$root/BUILD-INFO.json"
  archive aarch64-apple-darwin
  reject verify
done
cp "$scratch/good-info.json" "$root/BUILD-INFO.json"
printf 'changed\n' >> "$root/game-screen-pick"
archive aarch64-apple-darwin
reject verify
printf '#!/bin/sh\nexit 0\n' > "$root/game-screen-pick"
archive aarch64-apple-darwin
"$python" - "$scratch/dist/$mac.tar.gz" <<'TAR_LINK'
import io, sys, tarfile
archive = sys.argv[1]
with tarfile.open(archive) as bundle:
    entries = [(entry, bundle.extractfile(entry).read()) for entry in bundle.getmembers()]
with tarfile.open(archive, 'w:gz') as bundle:
    for entry, data in entries:
        bundle.addfile(entry, io.BytesIO(data))
    link = tarfile.TarInfo('escape')
    link.type, link.linkname = tarfile.SYMTYPE, '/tmp'
    bundle.addfile(link)
TAR_LINK
printf '%s  %s\n' "$(sha256 "$scratch/dist/$mac.tar.gz")" "$mac.tar.gz" > "$scratch/dist/$mac.tar.gz.sha256"
reject verify
archive aarch64-apple-darwin
verify

# Both native Windows artifacts must keep their own CPU, executable suffix,
# license inventory and minimum-OS evidence. ZIP path/link attacks are rejected
# before a downloaded release can be accepted.
for target in x86_64-pc-windows-msvc aarch64-pc-windows-msvc; do
  windows_root=$scratch/roots/$target
  name=$(archive_name "$target")
  cp "$windows_root/BUILD-INFO.json" "$scratch/windows-info.json"
  for edit in '.target="aarch64-apple-darwin"' '.minimum_os="wrong"' '.dirty=true'; do
    jq "$edit" "$scratch/windows-info.json" > "$windows_root/BUILD-INFO.json"
    archive "$target"
    reject verify
  done
  cp "$scratch/windows-info.json" "$windows_root/BUILD-INFO.json"
  mv "$windows_root/game-screen-pick.exe" "$windows_root/game-screen-pick"
  archive "$target"
  reject verify
  mv "$windows_root/game-screen-pick" "$windows_root/game-screen-pick.exe"
  mv "$windows_root/licenses/THIRD-PARTY-LICENSES.txt" "$scratch/windows-license.txt"
  archive "$target"
  reject verify
  mv "$scratch/windows-license.txt" "$windows_root/licenses/THIRD-PARTY-LICENSES.txt"
  for attack in traversal duplicate symlink; do
    archive "$target"
    "$python" - "$scratch/dist/$name" "$attack" <<'ZIP_ATTACK'
import stat, sys, zipfile
with zipfile.ZipFile(sys.argv[1], 'a') as bundle:
    if sys.argv[2] == 'traversal':
        bundle.writestr('../escape', 'not a product file')
    elif sys.argv[2] == 'duplicate':
        bundle.writestr('game-screen-pick.exe', 'substituted')
    else:
        entry = zipfile.ZipInfo('escape')
        entry.create_system = 3
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(entry, '/tmp')
ZIP_ATTACK
    printf '%s  %s\n' "$(sha256 "$scratch/dist/$name")" "$name" > "$scratch/dist/$name.sha256"
    reject verify
  done
  archive "$target"
  verify
done

# rustc's GNU binary may explicitly depend on glibc's loader as well as libc.
# Exercise that observed dependency while keeping non-system links and a higher
# glibc requirement forbidden. These commands simulate inspection, not execution.
cat > "$scratch/tools/uname" <<'EOF'
#!/bin/sh
printf 'Linux\n'
EOF
cat > "$scratch/tools/file" <<'EOF'
#!/bin/sh
printf 'ELF 64-bit LSB pie executable, x86-64\n'
EOF
cat > "$scratch/tools/readelf" <<'EOF'
#!/bin/sh
case "$1" in
  -d)
    for library in libc.so.6 libgcc_s.so.1 ld-linux-x86-64.so.2 ${GSP_FAKE_EXTRA_LIBRARY:-}; do
      printf ' 0x1 (NEEDED) Shared library: [%s]\n' "$library"
    done
    if [ "${GSP_FAKE_RPATH:-false}" = true ]; then printf ' 0x1 (RPATH) [/developer/lib]\n'; fi
    ;;
  --version-info) printf 'Name: GLIBC_%s\n' "${GSP_FAKE_GLIBC:-2.35}" ;;
  *) exit 1 ;;
esac
EOF
cat > "$scratch/tools/ldd" <<'EOF'
#!/bin/sh
if [ "${GSP_FAKE_UNRESOLVED:-false}" = true ]; then
  printf 'libc.so.6 => not found\n'
else
  printf 'libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x1234)\n'
fi
EOF
chmod +x "$scratch/tools/uname" "$scratch/tools/file" "$scratch/tools/readelf" "$scratch/tools/ldd"
inspect_linux() {
  PATH="$scratch/tools:$PATH" sh scripts/inspect-binary.sh "$root/game-screen-pick" \
    x86_64-unknown-linux-gnu "$scratch/dependencies.txt"
}
inspect_linux
export GSP_FAKE_EXTRA_LIBRARY=libunexpected.so
reject inspect_linux
unset GSP_FAKE_EXTRA_LIBRARY
export GSP_FAKE_GLIBC=2.36
reject inspect_linux
unset GSP_FAKE_GLIBC
export GSP_FAKE_RPATH=true
reject inspect_linux
unset GSP_FAKE_RPATH
export GSP_FAKE_UNRESOLVED=true
reject inspect_linux
unset GSP_FAKE_UNRESOLVED
rm "$scratch/tools/uname" "$scratch/tools/file" "$scratch/tools/readelf" "$scratch/tools/ldd"
printf 'Product distribution evidence contracts passed\n'
