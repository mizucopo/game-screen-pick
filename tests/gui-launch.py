#!/usr/bin/env python3
"""Verify packaged WebView startup and real local extraction through desktop IPC."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent / "fixtures/videos/03-multitrack-rotated.mov"
TIMEOUT = 45


def verify(executable: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="game-screen-pick-launch-") as directory:
        work = Path(directory).resolve()
        recordings = work / "recordings"
        recordings.mkdir()
        shutil.copyfile(FIXTURE, recordings / "rotated.mov")
        report = work / "ready"
        result = subprocess.run(
            [str(executable)],
            cwd=work,
            env={**os.environ, "GAME_SCREEN_PICK_GUI_SMOKE_REPORT": str(report)},
            timeout=TIMEOUT,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"Desktop application exited with status {result.returncode}")
        if not report.is_file() or report.read_bytes() != b"ready\n":
            raise RuntimeError("The desktop frontend did not complete the IPC smoke")
        if any(
            (work / path).exists()
            for path in ("selection", ".gsp-output-locks", ".game-screen-pick-cache")
        ):
            raise RuntimeError("Read-only preflight left selection files")
        output = work / "extraction"
        record = json.loads((output / "extraction.json").read_text(encoding="utf-8"))
        if record["source"] != "rotated.mov" or record["stream_index"] != 0:
            raise RuntimeError("Unexpected extraction source or stream")
        actual = [
            (item["file"], item["actual_seconds"], item["width"], item["height"])
            for item in record["frames"]
        ]
        expected = [
            ("before.png", 0.5, 96, 160),
            ("frame.png", 0.75, 96, 160),
            ("after.png", 1.0, 96, 160),
        ]
        if actual != expected or any(
            not (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            for name, *_ in expected
        ):
            raise RuntimeError("Unexpected PNG frames, dimensions, or times")



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    try:
        verify(args.executable.resolve(strict=True))
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"Desktop WebView and extraction did not complete within {TIMEOUT} seconds") from error
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print("Desktop WebView verified read-only preflight, extraction, and preview")


if __name__ == "__main__":
    main()
