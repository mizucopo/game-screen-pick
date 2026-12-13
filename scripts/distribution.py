#!/usr/bin/env python3
"""Check the common Tauri archive against the native app and product evidence."""

import argparse
import hashlib
import json
import stat
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ("LICENSE.txt", "THIRD-PARTY-LICENSES.txt", "BUILD-INFO.txt")
LOCKFILES = ("Cargo.lock", "src-tauri/Cargo.lock", "package-lock.json")
TARGETS = {
    "aarch64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
    "aarch64-pc-windows-msvc",
}


def sha256(stream):
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path):
    with path.open("rb") as stream:
        return sha256(stream)


def verify(target, executable, archive):
    version = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["version"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    evidence = ROOT / "target" / "tauri-evidence"
    headers = (evidence / "BUILD-INFO.txt").read_text(encoding="utf-8").splitlines()
    if headers[:3] != [
        f"Game Screen Pick {version}", f"Source commit: {commit}", f"Target: {target}",
    ]:
        raise ValueError("Product build evidence differs from the checked-out version or target")
    for path in LOCKFILES:
        if f"SHA-256 {path}: {file_sha256(ROOT / path)}" not in headers:
            raise ValueError(f"Build lockfile changed after staging: {path}")

    if target == "x86_64-unknown-linux-gnu":
        # The shared AppImage check already compares every embedded evidence file.
        # We launch the exact package inspected here, without unpacking a ZIP.
        if executable != archive or archive.suffix != ".AppImage" or not archive.stat().st_size:
            raise ValueError("Expected the packaged AppImage as the Linux executable")
        print(f"Verified distribution from {commit} for {target}")
        print(f"AppImage SHA-256: {file_sha256(archive)}")
        return

    executable_name = "game-screen-pick" + (".exe" if target.endswith("windows-msvc") else "")
    if executable.name != executable_name:
        raise ValueError("Unexpected executable name in the distribution")
    if target == "aarch64-apple-darwin":
        app = executable.parents[2].name
        binary_member = f"{app}/Contents/MacOS/{executable_name}"
        evidence_prefix = f"{app}/Contents/Resources/licenses/"
    else:
        binary_member = executable_name
        evidence_prefix = ""

    binary_hash = file_sha256(executable)
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member")
        if not evidence_prefix and set(names) != {binary_member, *EVIDENCE}:
            raise ValueError("Unexpected files in the distribution ZIP")
        for entry in bundle.infolist():
            parts = entry.filename.rstrip("/").split("/")
            kind = stat.S_IFMT(entry.external_attr >> 16)
            if (
                (evidence_prefix and parts[0] != app)
                or any(part in ("", ".", "..") or "\\" in part or ":" in part for part in parts)
                or kind not in (0, stat.S_IFDIR if entry.is_dir() else stat.S_IFREG)
                or entry.flag_bits & 1
            ):
                raise ValueError(f"Unexpected ZIP member: {entry.filename}")
        with bundle.open(binary_member) as zipped:
            if sha256(zipped) != binary_hash:
                raise ValueError("Archived executable differs from the smoke-tested executable")
        for name in EVIDENCE:
            expected = evidence / name
            with bundle.open(evidence_prefix + name) as zipped:
                if expected.stat().st_size == 0 or sha256(zipped) != file_sha256(expected):
                    raise ValueError(f"Missing or different distribution evidence: {name}")

    print(f"Verified distribution from {commit} for {target}")
    print(f"Executable SHA-256: {binary_hash}")
    print(f"Distribution ZIP SHA-256: {file_sha256(archive)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=sorted(TARGETS))
    parser.add_argument("executable", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    verify(args.target, args.executable, args.archive)


if __name__ == "__main__":
    main()
