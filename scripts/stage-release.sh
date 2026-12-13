#!/bin/sh
# Generate product evidence for the common Tauri distribution builder.
set -eu
cd "$(dirname "$0")/.."
target=$1
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) jq() { command jq --binary "$@"; } ;;
esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
if [ -n "$(git status --porcelain)" ]; then
  printf 'Distribution evidence requires a clean checkout\n' >&2
  exit 1
fi
cargo metadata --locked --manifest-path src-tauri/Cargo.toml --format-version 1 \
  --filter-platform "$target" > "$scratch/metadata.json"
sh scripts/collect-licenses.sh "$scratch/metadata.json" "$scratch/licenses"
version=$(jq -er '. as $metadata | .packages[] | select(.id == $metadata.resolve.root) | .version' "$scratch/metadata.json")
test "$version" = "$(node -p "require('./package.json').version")"
commit=$(git rev-parse HEAD)
metadata="$scratch/licenses"

cp LICENSE "$scratch/LICENSE.txt"
{
  cat "$metadata/THIRD-PARTY-LICENSES.txt"
  printf '\n===== Redistributed font =====\n'
  cat "$metadata/NotoSansJP-OFL.txt"
  printf '\n===== Locked Rust dependency inventory (JSON) =====\n'
  cat "$metadata/dependencies.json"
  printf '\n===== Rust toolchain notices =====\n'
  find "$metadata/rust" -type f | LC_ALL=C sort | while IFS= read -r file; do
    printf '\n--- %s ---\n' "${file#"$metadata/"}"
    cat "$file"
    printf '\n'
  done
  node - <<'NODE'
const fs = require("node:fs");
const { packages } = require("./package-lock.json");

for (const [path, pkg] of Object.entries(packages)) {
  if (!path || pkg.dev) continue;
  const manifest = JSON.parse(fs.readFileSync(`${path}/package.json`, "utf8"));
  const notices = fs
    .readdirSync(path)
    .filter((name) => /^(licen[cs]e|notice|copying)([._-]|$)/i.test(name))
    .sort();
  if (pkg.version !== manifest.version || !manifest.license || notices.length === 0) {
    throw new Error(`Missing locked frontend license for ${path}`);
  }
  console.log(`\n===== ${manifest.name} ${manifest.version} (npm) =====`);
  console.log(`Declared license: ${manifest.license}`);
  console.log(`Source: ${pkg.resolved}`);
  for (const name of notices) {
    console.log(`\n--- ${name} ---`);
    console.log(fs.readFileSync(`${path}/${name}`, "utf8"));
  }
}
NODE
} > "$scratch/THIRD-PARTY-LICENSES.txt"
{
  printf 'Game Screen Pick %s\nSource commit: %s\nTarget: %s\n' "$version" "$commit" "$target"
  printf 'External media commands (not bundled): ffmpeg, ffprobe\n'
  printf 'Rust compiler: '; rustc --version
  printf 'Cargo: '; cargo --version
  printf 'Node.js: '; node --version
  printf 'Build host: '; uname -s -m
  node - <<'NODE'
const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
for (const path of ["Cargo.lock", "src-tauri/Cargo.lock", "package-lock.json"]) {
  console.log(`SHA-256 ${path}: ${createHash("sha256").update(readFileSync(path)).digest("hex")}`);
}
NODE
  printf '\nBuild host FFmpeg:\n'; ffmpeg -version
  printf '\nBuild host FFprobe:\n'; ffprobe -version
} > "$scratch/BUILD-INFO.txt"
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain)"
mkdir -p target/tauri-evidence
cp "$scratch/LICENSE.txt" "$scratch/THIRD-PARTY-LICENSES.txt" "$scratch/BUILD-INFO.txt" target/tauri-evidence/
