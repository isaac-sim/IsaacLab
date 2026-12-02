# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from isaaclab.utils.io.yaml import dump_yaml, load_yaml

pytestmark = pytest.mark.unit


def test_dump_yaml_supports_current_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    dump_yaml("config.yaml", {"value": 42})

    assert (tmp_path / "config.yaml").is_file()
    assert load_yaml("config.yaml") == {"value": 42}


def test_dump_yaml_adds_extension_in_current_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    dump_yaml("config", {"value": 42})

    assert (tmp_path / "config.yaml").is_file()


@pytest.mark.parametrize("filename", ["config.yml", "config.YML"])
def test_dump_yaml_preserves_yml_extension(monkeypatch, tmp_path, filename):
    monkeypatch.chdir(tmp_path)

    dump_yaml(filename, {"value": 42})

    assert (tmp_path / filename).is_file()
    assert not (tmp_path / f"{filename}.yaml").exists()
    assert load_yaml(filename) == {"value": 42}


def test_dump_yaml_writes_tensors_as_their_shape_and_dtype(tmp_path):
    """A tensor in a config, such as reset states given as tensors, is described rather than pickled, so that
    :func:`load_yaml` reads the file back."""
    import torch

    dump_yaml(str(tmp_path / "env.yaml"), {"states": {"pose": torch.zeros(32, 7)}})

    assert load_yaml(str(tmp_path / "env.yaml")) == {"states": {"pose": "tensor(shape=[32, 7], dtype=torch.float32)"}}
