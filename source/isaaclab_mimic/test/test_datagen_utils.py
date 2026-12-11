# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Mimic dataset generation path helpers."""

from isaaclab_mimic.datagen.utils import setup_output_paths


def test_setup_output_paths_accepts_bare_file_name(monkeypatch, tmp_path):
    """A bare file name exports to the working directory without creating anything."""
    monkeypatch.chdir(tmp_path)

    assert setup_output_paths("dataset.hdf5") == ("", "dataset")
    assert not any(tmp_path.iterdir())
