#!/usr/bin/env python3
"""Verify packaged WebView startup, selection with local HTTP fixtures and preview."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent / "fixtures/videos/03-multitrack-rotated.mov"
TIMEOUT = 45


@contextmanager
def child_process(command, **options):
    # AppImage and Cargo launch a nested process. Stop the owned process group
    # as well if the launcher times out before it can perform its own cleanup.
    with subprocess.Popen(command, start_new_session=os.name == "posix", **options) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                if os.name == "posix":
                    os.killpg(child.pid, signal.SIGKILL)
                else:
                    child.kill()


@contextmanager
def assessment_server(target):
    # The native quality gate already built this test binary for the same target.
    command = ["cargo", "test", "--locked", "--test", "workflow"]
    if target:
        command.extend(["--target", target])
    command.extend(["--", "--ignored", "--exact", "desktop_smoke_server", "--nocapture"])
    with child_process(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as server:
        try:
            for line in server.stdout:
                if line.startswith("Desktop smoke port "):
                    yield int(line.split()[-1])
                    break
            else:
                raise RuntimeError("The local assessment fixture did not start")
        finally:
            # Closing stdin tells the fixture to check the requests and stop.
            server.communicate(timeout=15)
        if server.returncode:
            raise RuntimeError("The desktop assessment inputs did not match the recording")


def verify(executable: Path, target: str | None) -> None:
    with tempfile.TemporaryDirectory(prefix="game-screen-pick-launch-") as directory:
        work = Path(directory).resolve()
        recordings = work / "recordings"
        recordings.mkdir()
        shutil.copyfile(FIXTURE, recordings / "rotated.mov")
        preflight = work / "preflight"
        preflight.mkdir()
        with assessment_server(target) as port:
            command = [str(executable), "--gui-smoke", str(work), str(port)]
            with child_process(command, cwd=work) as app:
                status = app.wait(timeout=TIMEOUT)
                if status:
                    raise RuntimeError(f"Desktop application exited with status {status}")
        if (work / "ready").read_bytes() != b"ready\n":
            raise RuntimeError("The desktop frontend did not complete the IPC smoke")
        if any(preflight.iterdir()):
            raise RuntimeError("Read-only preflight left selection files")
        output = work / "selection"
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        if report["method"] != "sampled_frames" or len(report["selected"]) != 2:
            raise RuntimeError("Unexpected selection method or result count")
        for frame in report["selected"]:
            if (
                frame["source"] != "rotated.mov"
                or (frame["width"], frame["height"]) != (96, 160)
                or not (output / frame["image"]).read_bytes().startswith(b"\xff\xd8")
            ):
                raise RuntimeError("Unexpected source, dimensions, or selected image")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--target")
    args = parser.parse_args()
    try:
        verify(args.executable.resolve(strict=True), args.target)
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"Desktop smoke timed out after {error.timeout} seconds") from error
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print("Desktop WebView verified read-only preflight, selection, and preview")


if __name__ == "__main__":
    main()
