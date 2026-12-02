#!/usr/bin/env python3
"""Collect notices for the locked normal/build dependency graph and Rust toolchain."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INVENTORY_FIELDS = ("name", "version", "license", "source", "repository")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def shipped_dependencies(metadata):
    resolution = metadata["resolve"]
    nodes = {node["id"]: node["deps"] for node in resolution["nodes"]}
    seen = set()
    remaining = [resolution["root"]]
    while remaining:
        package = remaining.pop()
        if package in seen:
            continue
        seen.add(package)
        remaining.extend(
            dep["pkg"]
            for dep in nodes[package]
            if any(kind["kind"] != "dev" for kind in dep["dep_kinds"])
        )
    return sorted(
        (p for p in metadata["packages"] if p["id"] in seen and p["source"] is not None),
        key=lambda p: (p["name"], p["version"]),
    )


def bundled_notices(crate_dir, declared):
    with os.scandir(crate_dir) as entries:
        found = {
            Path(entry.path)
            for entry in entries
            if (
                entry.name.lower() == "unlicense"
                or any(term in entry.name.lower() for term in ("license", "licence", "notice", "copying"))
            )
            and entry.is_file(follow_symlinks=False)
        }
    if declared:
        found.add(crate_dir / declared)
    return sorted(found, key=Path.as_posix)


def supplement_notice(package, directory, entries, dependency):
    name, version, declared_license = (package[key] for key in ("name", "version", "license"))
    repository = package.get("repository") or ""
    matches = [
        entry
        for entry in entries
        if entry["license"] == declared_license
        and entry["repository"] == repository
        and name in entry["packages"]
        and entry["versions"].get(version) is not None
    ]
    if len(matches) != 1:
        return None

    entry = matches[0]
    commit = entry["versions"][version]
    expected_path = entry["packages"][name]
    try:
        vcs = read_json(Path(package["manifest_path"]).parent / ".cargo_vcs_info.json")
        valid = vcs["git"]["sha1"] == commit and (
            expected_path is None or vcs.get("path_in_vcs") == expected_path
        )
    except (OSError, ValueError, KeyError, TypeError):
        valid = False
    if not valid:
        raise ValueError(f"Invalid license supplement provenance: {dependency}")

    file = directory / entry["file"]
    contents = read_notice(file, dependency)
    if hashlib.sha256(contents).hexdigest() != entry["sha256"].lower():
        raise ValueError(f"Invalid license supplement checksum: {dependency}")
    upstream = (entry.get("upstream") or repository).rstrip("/")
    source = f"{upstream}/blob/{commit}/{entry.get('document', 'LICENSE')}"
    return file.name, contents, source


def read_notice(path, dependency):
    try:
        contents = path.read_bytes() if path.is_file() else b""
    except OSError:
        contents = b""
    if not contents:
        raise ValueError(f"Missing or unreadable license text for {dependency}: {path}")
    return contents


def write_notice(report, title, contents):
    report.write(f"\n--- {title} ---\n".encode())
    report.write(contents)
    report.write(b"\n")


def toolchain_notices(sysroot, destination):
    for location in ("share/doc/rust", "share/doc/rustc"):
        documentation = sysroot / location
        copyright = documentation / "COPYRIGHT.html"
        licenses = documentation / "licenses"
        if copyright.is_file() and copyright.stat().st_size and licenses.is_dir():
            break
    else:
        raise ValueError("Rust license inventory missing; install rust-docs for this toolchain")

    rust = destination / "rust"
    rust.mkdir()
    shutil.copyfile(copyright, rust / copyright.name)
    library_copyright = documentation / "COPYRIGHT-library.html"
    if library_copyright.is_file() and library_copyright.stat().st_size:
        shutil.copyfile(library_copyright, rust / library_copyright.name)
    shutil.copytree(licenses, rust / "licenses", symlinks=True)

    # Static standard library notices, including compiler-builtins/libunwind,
    # are outside the Cargo package graph.
    source = sysroot / "lib/rustlib/src/rust/library"
    if not source.is_dir():
        raise ValueError("Rust source license material missing; install rust-src for this toolchain")
    notices = sorted(
        (
            file
            for file in source.rglob("*")
            if any(term in file.name.lower() for term in ("license", "notice", "copying", "copyright"))
            and not file.is_symlink()
            and file.is_file()
        ),
        key=Path.as_posix,
    )
    if not notices:
        raise ValueError("Rust source licenses missing from rust-src")
    with (rust / "SOURCE-LICENSES.txt").open("wb") as report:
        for file in notices:
            write_notice(report, file.relative_to(source).as_posix(), file.read_bytes())


def collect(metadata, destination, project=ROOT, *, check_target=None, sysroot=None):
    packages = shipped_dependencies(read_json(metadata))
    supplements = project / "scripts/licenses"
    entries = read_json(supplements / "supplements.json")
    destination.mkdir(parents=True, exist_ok=True)
    if check_target is None:
        inventory = [{key: p.get(key) for key in INVENTORY_FIELDS} for p in packages]
        (destination / "dependencies.json").write_bytes(
            (json.dumps(inventory, indent=2, ensure_ascii=False) + "\n").encode()
        )

    status = 0
    report_path = destination / "THIRD-PARTY-LICENSES.txt"
    with (report_path.open("wb") if check_target is None else nullcontext()) as report:
        for package in packages:
            identity = f"{package['name']} {package['version']}"
            dependency = f"{identity} ({check_target})" if check_target else identity
            declared_license = package.get("license")
            if not declared_license:
                raise ValueError(f"Missing declared license: {dependency}")
            crate = Path(package["manifest_path"]).parent
            files = bundled_notices(crate, package.get("license_file"))
            source = None
            if files:
                notices = [(file.name, read_notice(file, dependency)) for file in files]
            else:
                if check_target:
                    print(f"License supplement required: {dependency}")
                supplement = supplement_notice(package, supplements, entries, dependency)
                if supplement is None:
                    message = f"Missing or ambiguous license supplement: {dependency}"
                    if not check_target:
                        raise ValueError(message)
                    print(message, file=sys.stderr)
                    status = 1
                    continue
                name, contents, source = supplement
                notices = [(name, contents)]
            if report is not None:
                repository = package.get("repository") or ""
                report.write(
                    f"\n===== {identity} =====\nDeclared license: {declared_license}\nSource: {repository}\n".encode()
                )
                if source:
                    report.write(f"License supplement source: {source}\n".encode())
                for name, contents in notices:
                    write_notice(report, name, contents)
    if check_target is None:
        shutil.copyfile(project / "assets/OFL.txt", destination / "NotoSansJP-OFL.txt")
        toolchain_notices(sysroot, destination)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-supplements", metavar="TARGET")
    mode.add_argument("--sysroot", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.check_supplements == "":
        parser.error("distribution target is required")
    try:
        return collect(
            args.metadata,
            args.destination,
            check_target=args.check_supplements,
            sysroot=args.sysroot,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    # Git Bash callers compare complete diagnostic lines with grep.
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stderr.reconfigure(encoding="utf-8", newline="\n")
    raise SystemExit(main())
