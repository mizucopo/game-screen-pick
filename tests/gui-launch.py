#!/usr/bin/env python3
"""Verify that a built desktop executable loads its WebView and runs the frontend."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def verify(executable: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="game-screen-pick-launch-") as directory:
        work = Path(directory)
        report = work / "ready"
        result = subprocess.run(
            [str(executable)],
            cwd=work,
            env={**os.environ, "GAME_SCREEN_PICK_GUI_SMOKE_REPORT": str(report)},
            timeout=30,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"Desktop application exited with status {result.returncode}")
        if not report.is_file() or report.read_bytes() != b"ready\n":
            raise RuntimeError("The desktop frontend did not acknowledge WebView startup")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    try:
        verify(args.executable.resolve(strict=True))
    except subprocess.TimeoutExpired as error:
        raise SystemExit("Desktop frontend did not acknowledge startup within 30 seconds") from error
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print("Desktop frontend acknowledged WebView startup")


if __name__ == "__main__":
    main()
