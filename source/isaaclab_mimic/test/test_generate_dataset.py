# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Mimic dataset generation: each row runs ``generate_dataset.py`` on a Nucleus test dataset."""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile

import h5py
import pytest

from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

pytestmark = pytest.mark.nightly

_WORKFLOW_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
_SCRIPTS_DIR = os.path.join(_WORKFLOW_ROOT, "scripts/imitation_learning/isaaclab_mimic")
_SUBPROCESS_TIMEOUT = 1500
_MIMIC_TESTS_DIR = os.path.join(ISAACLAB_NUCLEUS_DIR, "Mimic", "Tests")


def _run_script(command: list[str]) -> str:
    """Run a script in its own process group and return its combined stdout and stderr.

    Kit's ``simulation_app.close()`` can hang and resets the exit code, so callers check printed output
    rather than the return code. On timeout the whole group is terminated, then killed.
    """
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    pgid = os.getpgid(process.pid)
    try:
        stdout, stderr = process.communicate(timeout=_SUBPROCESS_TIMEOUT)
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, sig)
            try:
                stdout, stderr = process.communicate(timeout=15)
                break
            except subprocess.TimeoutExpired:
                continue
        else:
            # Orphaned grandchildren may still hold the pipes open.
            process.stdout.close()
            process.stderr.close()
            process.wait()
            stdout, stderr = "", ""
    return f"{stdout or ''}\n{stderr or ''}"


def _annotate(raw_dataset: str, task: str, output_file: str) -> None:
    """Annotate a raw demonstration dataset and assert that at least one demo was annotated."""
    output = _run_script(
        [
            sys.executable,
            os.path.join(_SCRIPTS_DIR, "annotate_demos.py"),
            "--task",
            task,
            "--input_file",
            raw_dataset,
            "--output_file",
            output_file,
            "--auto",
        ]
    )
    lines = [line for line in output.splitlines() if "Successful task completions:" in line]
    assert lines, f"annotate_demos.py printed no completion count:\n{output}"
    assert int(lines[0].split(":")[-1].strip()) > 0, "No successful annotations found."
    assert os.path.isfile(output_file), f"Annotated dataset was not created at {output_file}"


# (task, Nucleus dataset, annotate first?, extra generate_dataset.py arguments)
_ROWS = {
    "franka_state": (
        "Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0",
        os.path.join(ISAACLAB_NUCLEUS_DIR, "Tests", "Mimic", "dataset.hdf5"),
        True,
        # Fewer environments reach --max_num_failures before the first success.
        ["--num_envs", "5"],
    ),
    "franka_visuomotor": (
        "Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-Mimic-v0",
        os.path.join(_MIMIC_TESTS_DIR, "annotated_dataset_franka_visuomotor_test.hdf5"),
        False,
        ["--num_envs", "2"],
    ),
    "gr1t2_nutpour": (
        "Isaac-NutPour-GR1T2-Pink-IK-Abs-Mimic-v0",
        os.path.join(_MIMIC_TESTS_DIR, "annotated_dataset_gr1_nut_pouring_test.hdf5"),
        False,
        ["--num_envs", "2"],
    ),
    "gr1t2_pickplace": (
        "Isaac-PickPlace-GR1T2-Abs-Mimic-v0",
        os.path.join(_MIMIC_TESTS_DIR, "annotated_dataset_gr1_steering_wheel_test.hdf5"),
        False,
        ["--num_envs", "2"],
    ),
}
# SkillGen needs cuRobo, so its row lives in test_generate_dataset_skillgen.py, which the cuRobo job runs.


@pytest.mark.parametrize("row", list(_ROWS))
def test_generate_dataset(row, tmp_path):
    """Generation from a test dataset ends with its summary line and writes at least one demonstration."""
    generate_dataset(*_ROWS[row], tmp_path)


def generate_dataset(task: str, nucleus_dataset: str, annotate: bool, extra_args: list[str], tmp_path) -> None:
    """Run ``generate_dataset.py`` on a Nucleus dataset and assert that it writes at least one demonstration."""
    dataset = retrieve_file_path(nucleus_dataset, tempfile.mkdtemp(dir=tmp_path))
    assert os.path.isfile(dataset), f"retrieve_file_path returned missing file '{dataset}'"
    if annotate:
        annotated = str(tmp_path / "annotated_dataset.hdf5")
        _annotate(dataset, task, annotated)
        dataset = annotated

    output_file = str(tmp_path / "generated_dataset.hdf5")
    output = _run_script(
        [
            sys.executable,
            os.path.join(_SCRIPTS_DIR, "generate_dataset.py"),
            "--task",
            task,
            "--input_file",
            dataset,
            "--output_file",
            output_file,
            "--generation_num_trials",
            "1",
            "--max_num_failures",
            "10",
            *extra_args,
        ]
    )
    assert "successes/attempts. Exiting" in output, output
    with h5py.File(output_file) as generated:
        assert len(generated["data"]) > 0, "The generated dataset contains no demonstrations."
