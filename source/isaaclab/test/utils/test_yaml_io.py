# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import yaml

from isaaclab.utils.io import yaml as yaml_io
from isaaclab.utils.io.yaml import dump_yaml, load_yaml

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_dump_yaml_supports_current_working_directory(monkeypatch, tmp_path):
    # A non-UTF-8 text default makes implicit encoding observable even for escaped YAML output.
    def locale_open(filename, mode="r", *, encoding=None):
        return open(filename, mode, encoding=None if "b" in mode else encoding or "utf-16")

    monkeypatch.setattr(yaml_io, "open", locale_open, raising=False)
    monkeypatch.chdir(tmp_path)

    data = {"name": "café", "label": "日本語"}
    dump_yaml("config.yaml", data)

    assert (tmp_path / "config.yaml").is_file()
    assert yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8")) == data
    assert load_yaml("config.yaml") == data


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_load_yaml_unicode_encodings(tmp_path, encoding):
    path = tmp_path / "unicode.yaml"
    path.write_bytes("name: café\nlabel: 日本語\n".encode(encoding))
    assert load_yaml(str(path)) == {"name": "café", "label": "日本語"}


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


def test_dump_yaml_writes_slices_as_strings_that_load_back(tmp_path):
    """Index selections such as the ``slice(None)`` defaults of a scene entity config are written as strings that
    :func:`load_yaml` reads back and :func:`replace_strings_with_slices` turns back into slices."""
    from isaaclab.utils.dict import replace_strings_with_slices

    data = {"asset_cfg": {"joint_ids": slice(None), "body_ids": slice(1, -1, 2)}}
    dump_yaml(str(tmp_path / "env.yaml"), data)

    loaded = load_yaml(str(tmp_path / "env.yaml"))
    assert loaded == {"asset_cfg": {"joint_ids": "slice(None,None,None)", "body_ids": "slice(1,-1,2)"}}
    assert replace_strings_with_slices(loaded) == data
