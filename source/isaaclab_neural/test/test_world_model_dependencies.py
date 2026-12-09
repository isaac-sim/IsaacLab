# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Installation boundaries: local models and remote clients do not require a server."""

import subprocess
import sys
from pathlib import Path

import pytest
import tomllib
from packaging.requirements import Requirement

pytestmark = pytest.mark.kitless


@pytest.mark.parametrize(
    "blocked,body",
    [
        (
            (
                "isaaclab",
                "isaaclab_neural",
                "isaaclab_world_model_server",
                "isaaclab_world_model_transport",
                "torch",
                "numpy",
            ),
            """
from isaaclab_world_model import TensorSpec, WorldModel, WorldModelSpec
assert WorldModelSpec(2, 24, output_specs={"object/position": TensorSpec((2, 3), "float32")}).image_size is None
assert {"spec", "reset", "write", "update", "read", "close"} == WorldModel.__abstractmethods__
""",
        ),
        (
            ("isaaclab_world_model_server", "isaaclab_world_model_transport"),
            """
from isaaclab_world_model import WorldModel, TensorSpec
from isaaclab_neural.world_model import ModelCfg, WorldModel as LegacyModel, TensorSpec as LegacySpec
from isaaclab_neural.physics import NeuralCfg, NeuralManager
from isaaclab_neural.models.remote import RemoteModelCfg
from isaaclab_neural.models.cosmos3 import Cosmos3Cfg
assert LegacyModel is WorldModel and LegacySpec is TensorSpec
assert NeuralCfg(model_cfg=ModelCfg()).model_cfg.class_type.endswith(":WorldModel")
assert RemoteModelCfg().endpoint is None and Cosmos3Cfg().endpoint is None
""",
        ),
        (
            ("isaaclab_world_model_server",),
            """
from isaaclab_world_model import WorldModel
from isaaclab_neural.models.remote import RemoteModelCfg, RemoteWorldModel
model = RemoteWorldModel(RemoteModelCfg(), 1, "cpu")
assert isinstance(model, WorldModel)
assert model.transports == [None]
model.close()
""",
        ),
    ],
    ids=["contract-without-frameworks", "local-without-transport", "client-without-server"],
)
def test_imports_and_construction_without_optional_packages(blocked, body):
    # A fresh interpreter prevents modules imported by pytest or another test from hiding a dependency.
    script = f"""
import sys
from importlib.abc import MetaPathFinder
class Unavailable(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {blocked!r}:
            raise ModuleNotFoundError('Optional package unavailable: ' + fullname)
sys.meta_path.insert(0, Unavailable())
{body}
"""
    result = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_base_install_excludes_transport_and_server():
    root = Path(__file__).resolve().parents[3]
    projects = {}
    for path in [root / "pyproject.toml", *root.glob("source/*/pyproject.toml")]:
        project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        projects[project["name"].replace("_", "-")] = project

    def dependencies(name):
        found = set()
        pending = [name]
        while pending:
            current = pending.pop()
            for text in projects.get(current, {}).get("dependencies", []):
                dependency = Requirement(text).name.replace("_", "-")
                if dependency not in found:
                    found.add(dependency)
                    pending.append(dependency)
        return found

    for name in ("isaaclab-dev", "isaaclab-neural"):
        assert not dependencies(name) & {"isaaclab-world-model-server", "isaaclab-world-model-transport"}
    assert not projects["isaaclab-world-model"]["dependencies"]
    assert not dependencies("isaaclab-world-model-transport") & {"isaaclab-neural", "isaaclab-world-model-server"}
    assert "isaaclab-neural" not in dependencies("isaaclab-world-model-server")
    remote = projects["isaaclab-neural"]["optional-dependencies"]["remote"]
    assert {Requirement(dep).name.replace("_", "-") for dep in remote} == {"isaaclab-world-model-transport"}
