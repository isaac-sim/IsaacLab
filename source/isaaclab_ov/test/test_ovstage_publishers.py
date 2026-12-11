# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVStage writes scene data provider poses once per change."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

pytest.importorskip("ovstage")

import isaaclab_ov.stage as stage_module  # noqa: E402
import ovstage  # noqa: E402
from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg  # noqa: E402

from pxr import Gf, Usd, UsdGeom  # noqa: E402

from isaaclab.scene_data import SceneDataFormat, SceneDataProvider  # noqa: E402

pytestmark = [pytest.mark.kitless, pytest.mark.ov]

_ENV_PATHS = ["/World/envs/env_0", "/World/envs/env_1"]
_BODY_PATHS = [f"{env}/Body" for env in _ENV_PATHS]


def _physics(device: str = "cpu") -> tuple[SimpleNamespace, SceneDataFormat.Transform]:
    """Return a physics backend publishing one body per environment, and its mutable poses."""
    transforms = SceneDataFormat.Transform()
    transforms.transforms = wp.zeros(len(_BODY_PATHS), dtype=wp.transformf, device=device)
    backend = SimpleNamespace(
        transform_count=len(_BODY_PATHS),
        transform_paths=_BODY_PATHS,
        transforms_timestamp=0,
        get_transforms=lambda _format: transforms,
    )
    return backend, transforms


def _set_positions(backend: SimpleNamespace, transforms: SceneDataFormat.Transform, position) -> None:
    """Publish the same position for every body under a new producer timestamp."""
    poses = np.array([[*position, 0, 0, 0, 1]] * len(_BODY_PATHS), dtype=np.float32)
    transforms.transforms.assign(poses)
    backend.transforms_timestamp += 1


def _recording_scene(monkeypatch) -> tuple[OvstageBackend, list]:
    """Return a stage shell that records native writes and resource releases in order."""
    monkeypatch.setattr(stage_module, "xform_tensor_from_warp", lambda matrices: matrices)
    events = []
    scene = OvstageBackend.__new__(OvstageBackend)
    scene._body_query = None
    scene._body_timestamp = -1
    scene._body_output = SceneDataFormat.TransposedMatrix44d()
    scene.resources = contextlib.ExitStack()
    scene.resources.callback(events.append, ("close_stage",))
    scene.clone_copies = []
    scene.clone_env_paths = _ENV_PATHS
    scene.ordinal = 3
    scene.paths = SimpleNamespace(
        create_path_list_from_strings=list, destroy_path_list=lambda paths: events.append(("destroy_paths", paths))
    )
    scene.stage = SimpleNamespace(
        query_from_path_list=contextlib.nullcontext,
        write_attribute=lambda query, name, **kwargs: (
            events.append(("write", name, kwargs)) or SimpleNamespace(wait=lambda: None)
        ),
    )
    return scene, events


def test_consumers_of_a_shared_stage_publish_one_pose_set_per_change(monkeypatch):
    """Consumers share timestamp tracking and release the query before closing the stage."""
    scene, events = _recording_scene(monkeypatch)
    backend, transforms = _physics()
    provider = SceneDataProvider(backend)
    usd = Usd.Stage.CreateInMemory()

    scene.bind_body_transforms(usd, provider, "cpu")
    scene.bind_body_transforms(usd, provider, "cpu")  # A second renderer reuses the binding.
    assert [event[1] for event in events if event[0] == "write"] == ["omni:resetXformStack"]
    events.clear()

    _set_positions(backend, transforms, (1, 2, 3))
    scene.update_body_transforms()
    scene.update_body_transforms()  # The second consumer's refresh of the same physics state writes nothing.
    assert [event[1] for event in events] == ["omni:xform"]

    events.clear()
    scene.close()
    assert events == [("destroy_paths", _BODY_PATHS), ("close_stage",)]
    assert scene._body_query is None


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_device_poses_are_ordered_on_the_simulation_stream(monkeypatch):
    """CUDA writes are ordered on the stream that produced the poses, never on the "no sync" stream."""
    scene, events = _recording_scene(monkeypatch)
    backend, transforms = _physics("cuda:0")
    scene.bind_body_transforms(Usd.Stage.CreateInMemory(), SceneDataProvider(backend), "cuda:0")
    _set_positions(backend, transforms, (1, 2, 3))

    scene.update_body_transforms()

    assert events[-1][2]["cuda_stream"] == (wp.get_device("cuda:0").stream.cuda_stream or 1)


def test_stage_publishes_scaled_poses_without_a_renderer():
    """Physics poses reach a populated stage across commits, keeping authored scale."""
    usd = Usd.Stage.CreateInMemory()
    for env in _ENV_PATHS:
        UsdGeom.Xform.Define(usd, env)
    for path in _BODY_PATHS:
        UsdGeom.Xform.Define(usd, path).AddScaleOp().Set(Gf.Vec3d(2, 3, 4))
    backend, transforms = _physics()

    with contextlib.closing(OvstageBackend(OvstageBackendCfg())) as scene:
        scene.clone_copies = [(path, []) for path in _BODY_PATHS]
        scene.clone_env_paths = _ENV_PATHS
        scene.populate(usd.ExportToString())
        scene.bind_body_transforms(usd, SceneDataProvider(backend), "cpu")

        def read(path: str, ordinal: int) -> np.ndarray:
            with (
                scene.query([path]) as query,
                scene.stage.read_attributes(
                    query, [scene.paths.intern_token("omni:xform")], ovstage.OrdinalRange.latest(ordinal)
                ) as result,
            ):
                result.wait()
                group = result.fetch_next()
                with group:
                    return np.array(group.columns[0].array(0)).reshape(4, 4)

        for position in ((1, 2, 3), (4, 5, 6)):
            _set_positions(backend, transforms, position)
            scene.update_body_transforms()
            ordinal = scene.commit()
            for path in _BODY_PATHS:
                matrix = read(path, ordinal)
                np.testing.assert_allclose(matrix[3, :3], position)
                np.testing.assert_allclose(matrix[:3, :3], np.diag([2, 3, 4]))
