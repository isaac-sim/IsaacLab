# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reject FFmpeg/libav payloads in a *built* container image.

The image under test is named by ``IMAGE_TAG``; the test skips when it is unset so a plain
``pytest docker/test`` stays green on a machine with no image. Run it explicitly with::

    IMAGE_TAG=isaac-lab-ci:local-kitless pytest docker/test/test_image_no_bundled_ffmpeg.py

``ecr-build-push-pull`` runs this through ``verify-test-path`` before the image is tagged or
pushed, so an image that bundles FFmpeg is never published or served from the dependency cache.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

IMAGE_TAG = os.environ.get("IMAGE_TAG", "")
SCANNER = Path(__file__).resolve().parents[2] / "tools" / "check_bundled_ffmpeg.py"


def _format(report: dict) -> str:
    """Summarize what the scanner found, with enough detail to act on it from the CI log."""
    lines = []
    for item in report["findings"]:
        detail = item.get("reason") or ", ".join(item.get("implementation_markers", [])) or "version string"
        lines.append(f"  FFmpeg/libav payload: {item['path']} ({detail})")
    for item in report["errors"]:
        lines.append(f"  could not inspect {item.get('path', '<image>')}: {item['error']}")
    return "\n".join(lines)


@pytest.fixture(autouse=True)
def _require_image():
    if not IMAGE_TAG:
        pytest.skip("IMAGE_TAG is unset; no built image to assert against")


def test_image_has_no_bundled_ffmpeg(tmp_path):
    """No layer of the image, including content deleted later, may carry FFmpeg/libav."""
    output = tmp_path / "ffmpeg-scan-report.json"
    # zstandard is needed to read zstd-compressed layers and archives; run through uv so the
    # scan does not depend on what the runner's system Python has installed.
    runner = (
        ["uv", "run", "--no-project", "--with", "zstandard==0.25.0", "python"]
        if shutil.which("uv")
        else [sys.executable]
    )
    result = subprocess.run(
        [*runner, str(SCANNER), "--image", IMAGE_TAG, "--output", str(output)], capture_output=True, text=True
    )
    print(result.stdout)
    if not output.exists() or not output.stat().st_size:
        pytest.fail(f"The scanner produced no report (exit {result.returncode}):\n{result.stderr}")
    report = json.loads(output.read_text())
    assert report["status"] == "passed", f"{IMAGE_TAG} failed the FFmpeg/libav inspection:\n{_format(report)}"
