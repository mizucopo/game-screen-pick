#!/bin/sh
set -eu
# Native jq.exe otherwise translates LF to CRLF inside shell values/files.
python=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) python=python; jq() { command jq --binary "$@"; } ;;
esac
cd "$(dirname "$0")/.."
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
mkdir -p "$scratch/crate" "$scratch/tools"
printf '{"git":{"sha1":"55ac1664384793c5d3b20745d3f9c169dfe2c06f"},"path_in_vcs":"crates/jsonschema-regex"}\n' \
  > "$scratch/crate/.cargo_vcs_info.json"
jq -n --arg manifest "$scratch/crate/Cargo.toml" '
  {resolve:{root:"root",nodes:[
    {id:"root",deps:[{pkg:"dependency",dep_kinds:[{kind:null}]}]},
    {id:"dependency",deps:[]}]},
   packages:[{id:"root",source:null},
    {id:"dependency",name:"jsonschema-regex",version:"0.58.6",license:"MIT",
     source:"registry+https://github.com/rust-lang/crates.io-index",
     manifest_path:$manifest,license_file:null,
     repository:"https://github.com/Stranger6667/jsonschema"}]}
' > "$scratch/original.json"
cp "$scratch/original.json" "$scratch/template.json"
# Isolate supplement mutations so rejection tests cannot alter the checkout.
mkdir -p "$scratch/project/scripts" "$scratch/project/assets"
cp scripts/collect-licenses.sh scripts/collect-licenses.py scripts/check-license-supplements.sh "$scratch/project/scripts/"
cp -R scripts/licenses "$scratch/project/scripts/"
cp assets/OFL.txt "$scratch/project/assets/"
supplements=$scratch/project/scripts/licenses
cp "$supplements/supplements.json" "$scratch/supplements.json"

# Exercise the pre-build entry point with different filtered graphs and without
# rust-src/rust-docs. Only reachable normal and build dependencies need a text.
cat > "$scratch/tools/cargo" <<'EOF'
#!/bin/sh
set -eu
test "$#:$1:$2:$3:$4:$5:$6:$7" = '8:metadata:--locked:--manifest-path:src-tauri/Cargo.toml:--format-version:1:--filter-platform'
cat "$GSP_TEST_GRAPHS/$8.json"
EOF
chmod +x "$scratch/tools/cargo"
preflight() {
  GSP_TEST_GRAPHS="$scratch" PATH="$scratch/tools:$PATH" sh "$scratch/project/scripts/check-license-supplements.sh" \
    x86_64-unknown-linux-gnu aarch64-pc-windows-msvc
}
jq '.resolve.nodes[0].deps[0].dep_kinds[0].kind="build"' "$scratch/template.json" > "$scratch/x86_64-unknown-linux-gnu.json"
jq '.resolve.nodes[0].deps[0].dep_kinds[0].kind="dev" | .packages[1].version="99.0.0"' \
  "$scratch/template.json" > "$scratch/aarch64-pc-windows-msvc.json"
preflight > "$scratch/preflight.log"
grep -Fx 'License supplement required: jsonschema-regex 0.58.6 (x86_64-unknown-linux-gnu)' "$scratch/preflight.log" > /dev/null
if grep -F '99.0.0' "$scratch/preflight.log"; then exit 1; fi
for reason in provenance checksum; do
  case "$reason" in
    provenance) edit='.[1].versions["0.58.6"]="wrong"' ;;
    checksum) edit='.[1].sha256="wrong"' ;;
  esac
  jq "$edit" "$scratch/supplements.json" > "$supplements/supplements.json"
  if preflight > "$scratch/preflight.log" 2>&1; then exit 1; fi
  grep -Fx "Invalid license supplement $reason: jsonschema-regex 0.58.6 (x86_64-unknown-linux-gnu)" \
    "$scratch/preflight.log" > /dev/null
done
jq '.packages[1].version="99.0.0"' "$scratch/template.json" > "$scratch/aarch64-pc-windows-msvc.json"
jq '. + [.[1]]' "$scratch/supplements.json" > "$supplements/supplements.json"
if preflight > "$scratch/preflight.log" 2>&1; then
  printf 'Preflight accepted ambiguous and missing license supplements\n' >&2
  exit 1
fi
for package in '0.58.6 (x86_64-unknown-linux-gnu)' '99.0.0 (aarch64-pc-windows-msvc)'; do
  grep -Fx "Missing or ambiguous license supplement: jsonschema-regex $package" "$scratch/preflight.log" > /dev/null
done
cp "$scratch/supplements.json" "$supplements/supplements.json"

# Keep package mutations in one native Python process. The shell checks above
# exercise the actual CLI and multi-target preflight entry point.
"$python" -I - "$scratch" <<'PY'
import copy
import importlib.util
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
scratch = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("collector", "scripts/collect-licenses.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)

VERSIONS = {
    "0.58.6": "55ac1664384793c5d3b20745d3f9c169dfe2c06f",
    "0.59.0": "d59ab79cb6eab73bb2d3caa6d1b4e538ca81567f",
    "0.60.1": "4eb7a64d9cf45bcbf38c7a69e544477294460751",
    "0.60.2": "0b657fa991c9333908e8c51e8a582d602aac5391",
    "0.61.2": "0e82636fde8b2afb5e712ede6c261166ea10fc17",
    "0.63.2": "4e9ce220e6f0213bd05489663bbdc355037be6e6",
}


class LicenseContracts(unittest.TestCase):
    def setUp(self):
        self.root = scratch / self._testMethodName
        self.root.mkdir()
        self.project = self.root / "project"
        shutil.copytree(scratch / "project", self.project)
        self.supplements = self.project / "scripts/licenses"
        self.registry_file = self.supplements / "supplements.json"
        self.original = json.loads(self.registry_file.read_text(encoding="utf-8"))
        self.crate = self.root / "registry source"
        self.crate.mkdir()
        self.sysroot = self.root / "rust toolchain"
        self.docs = self.sysroot / "share/doc/rustc"
        (self.docs / "licenses").mkdir(parents=True)
        (self.docs / "COPYRIGHT.html").write_bytes(b"toolchain copyright\n")
        (self.docs / "COPYRIGHT-library.html").write_bytes(b"library copyright\n")
        (self.docs / "licenses/MIT.txt").write_bytes(b"rust MIT\n")
        self.rust_sources = self.sysroot / "lib/rustlib/src/rust/library"
        self.rust_sources.mkdir(parents=True)
        (self.rust_sources / "LICENSE").write_bytes(b"rust source license\n")
        self.metadata = json.loads((scratch / "template.json").read_text(encoding="utf-8"))
        self.package = self.metadata["packages"][1]
        self.package["manifest_path"] = str(self.crate / "Cargo.toml")
        self.vcs_path = self.crate / ".cargo_vcs_info.json"
        self.vcs = {"git": {"sha1": VERSIONS["0.58.6"]}, "path_in_vcs": "crates/jsonschema-regex"}
        self.write_vcs()
        self.attempt = 0

    def registry(self, entries):
        self.registry_file.write_text(json.dumps(entries), encoding="utf-8")

    def write_vcs(self):
        self.vcs_path.write_text(json.dumps(self.vcs), encoding="utf-8")

    def collect(self, check_target=None):
        self.attempt += 1
        metadata = self.root / "metadata.json"
        metadata.write_text(json.dumps(self.metadata), encoding="utf-8")
        destination = self.root / f"output-{self.attempt}"
        status = collector.collect(
            metadata, destination, self.project, check_target=check_target, sysroot=self.sysroot
        )
        self.assertEqual(status, 0)
        return destination

    def notices(self):
        return (self.collect() / "THIRD-PARTY-LICENSES.txt").read_bytes()

    def assert_rejected(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            self.collect()

    def test_jsonschema_packages_and_versions(self):
        for version, commit in VERSIONS.items():
            for name in ("jsonschema-regex", "jsonschema-value"):
                with self.subTest(version=version, name=name):
                    self.package.update(name=name, version=version)
                    self.vcs.update(git={"sha1": commit}, path_in_vcs=f"crates/{name}")
                    self.write_vcs()
                    result = self.notices()
                    self.assertIn(b"Copyright (c) 2020-2026 Dmitry Dygalo", result)
                    self.assertIn((self.supplements / "jsonschema-MIT.txt").read_bytes(), result)
                    self.assertIn(f"https://github.com/Stranger6667/jsonschema/blob/{commit}/LICENSE".encode(), result)
                    for key, value in [
                        ("name", "unknown"),
                        *(("version", unlisted) for unlisted in ("0.58.7", "0.59.1", "0.60.0", "0.60.3")),
                        ("version", next(other for other in VERSIONS if other != version)),
                        ("license", "Apache-2.0"),
                        ("repository", "https://example.invalid/other"),
                    ]:
                        before, self.package[key] = self.package[key], value
                        self.assert_rejected("Missing or ambiguous|Invalid license supplement provenance")
                        self.package[key] = before
                    saved = copy.deepcopy(self.vcs)
                    for bad in ({"git": {"sha1": "wrong"}}, {"path_in_vcs": "crates/other"}):
                        self.vcs.update(bad)
                        self.write_vcs()
                        self.assert_rejected("Invalid license supplement provenance")
                        self.vcs = copy.deepcopy(saved)
                    self.write_vcs()

    def test_updater_osa_kit_uses_the_verified_objc2_notice(self):
        self.package.update(
            name="objc2-osa-kit", version="0.3.2",
            license="Zlib OR Apache-2.0 OR MIT", repository="https://github.com/madsmtm/objc2",
        )
        self.vcs = {
            "git": {"sha1": "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b"},
            "path_in_vcs": "framework-crates/objc2-osa-kit",
        }
        self.write_vcs()
        self.assertIn((self.supplements / "objc2-upstream.txt").read_bytes(), self.notices())
        self.vcs["path_in_vcs"] = "framework-crates/objc2-app-kit"
        self.write_vcs()
        self.assert_rejected("Invalid license supplement provenance")

    def test_supplement_table_and_bytes(self):
        entries = copy.deepcopy(self.original)
        entries.append(copy.deepcopy(entries[1]))
        self.registry(entries)
        self.assert_rejected("Missing or ambiguous license supplement")
        self.registry([entry for entry in self.original if "Stranger6667" not in entry["repository"]])
        self.assert_rejected("Missing or ambiguous license supplement")
        for checksum in ("wrong", "0" * 64, self.original[1]["sha256"].upper()):
            entries = copy.deepcopy(self.original)
            entries[1]["sha256"] = checksum
            self.registry(entries)
            if checksum == self.original[1]["sha256"].upper():
                self.notices()
            else:
                self.assert_rejected("Invalid license supplement checksum")
        self.registry(self.original)
        file = self.supplements / "jsonschema-MIT.txt"
        original = file.read_bytes()
        file.unlink()
        self.assert_rejected("Missing or unreadable license text")
        file.write_bytes(b"altered license text\n")
        self.assert_rejected("Invalid license supplement checksum")
        file.write_bytes(original)
        for key in ("git", "path_in_vcs"):
            saved = self.vcs.pop(key)
            self.write_vcs()
            self.assert_rejected("Invalid license supplement provenance")
            self.vcs[key] = saved
        self.vcs_path.unlink()
        self.assert_rejected("Invalid license supplement provenance")

    def test_simd_without_path_restriction(self):
        repository = "https://github.com/Nugine/simd"
        commit = "d74c030d9dc4f3cae02146d1f497ff62726ef09a"
        for name in ("uuid-simd", "vsimd"):
            with self.subTest(name=name):
                self.package.update(name=name, version="0.8.0", repository=repository)
                self.vcs = {"git": {"sha1": commit}}
                self.write_vcs()
                notices = self.notices()
                self.assertIn((self.supplements / "Nugine-simd-MIT.txt").read_bytes(), notices)
                self.assertIn(f"{repository}/blob/{commit}/LICENSE".encode(), notices)
                for key, value in (("version", "0.8.1"), ("license", "Apache-2.0"), ("repository", "https://example.invalid")):
                    before, self.package[key] = self.package[key], value
                    self.assert_rejected("Missing or ambiguous license supplement")
                    self.package[key] = before
                self.vcs = {"git": {"sha1": "wrong"}}
                self.write_vcs()
                self.assert_rejected("Invalid license supplement provenance")

    def test_bundled_and_declared_notices(self):
        self.package["version"] = "99.0.0"
        files = {
            "LICENSE": b"bundled license\n",
            "NOTICE": b"bundled notice\r\n",
            "LICENCE": b"bundled licence\n",
        }
        for name, content in files.items():
            (self.crate / name).write_bytes(content)
        result = self.notices()
        for content in files.values():
            self.assertIn(content, result)
        self.assertNotIn(b"License supplement source:", result)
        for name in files:
            (self.crate / name).unlink()
        self.assert_rejected("Missing or ambiguous license supplement")

        declared = self.crate / "legal/terms.txt"
        declared.parent.mkdir()
        declared.write_bytes(b"declared nested license\n")
        # On Windows str(path) has a drive/backslashes and as_posix() keeps the drive
        # with forward slashes. Accept either form in metadata and sysroot paths.
        for location in ("legal/terms.txt", str(declared), declared.as_posix()):
            self.package["license_file"] = location
            self.assertIn(b"declared nested license", self.notices())
        declared.unlink()
        self.assert_rejected("Missing or unreadable license text")

    def test_full_artifact_inventory(self):
        output = self.collect()
        expected = {key: self.package.get(key) for key in collector.INVENTORY_FIELDS}
        self.assertEqual(collector.read_json(output / "dependencies.json"), [expected])
        self.assertEqual((output / "NotoSansJP-OFL.txt").read_bytes(), (self.project / "assets/OFL.txt").read_bytes())
        rust = output / "rust"
        for name in ("COPYRIGHT.html", "COPYRIGHT-library.html", "licenses/MIT.txt"):
            self.assertEqual((rust / name).read_bytes(), (self.docs / name).read_bytes())
        self.assertEqual((rust / "SOURCE-LICENSES.txt").read_bytes(), b"\n--- LICENSE ---\nrust source license\n\n")
        (self.rust_sources / "LICENSE").unlink()
        self.assert_rejected("Rust source licenses missing")
        (self.docs / "COPYRIGHT.html").unlink()
        self.assert_rejected("Rust license inventory missing")

    def test_declared_license_is_required(self):
        self.package["license"] = ""
        with self.assertRaisesRegex(ValueError, "Missing declared license"):
            self.collect(check_target="test-target")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
PY
printf 'License supplement contracts passed\n'
