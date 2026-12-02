# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PhysX scene-data backend publication: pose refresh and reuse, Fabric force-update, deformable geometry order."""

from isaaclab.test.utils import launch_test_simulation

# ``physx_manager`` imports ``omni.physx`` and ``omni.physics.tensors``, which exist only inside Kit.
launch_test_simulation()

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import warp as wp  # noqa: E402


@pytest.mark.parametrize("declared", [False, True])
def test_geometry_publication_distinguishes_undeclared_and_empty_scenes(monkeypatch, declared):
    """Only an explicitly initialized, empty geometry declaration publishes no batches."""
    from isaaclab_isaacsim.physics import PhysxCfg, physx_manager

    manager = physx_manager.PhysxManager(PhysxCfg())
    monkeypatch.setattr(manager, "_fabric", None)
    backend = physx_manager.PhysxSceneDataBackend(manager)
    if declared:
        backend._setup_deformable_geometry(())
        assert backend.get_geometry_batches() == []
        assert backend.native_geometry_formats == ()
    else:
        with pytest.raises(RuntimeError, match="ClonePlan"):
            backend.get_geometry_batches()
        with pytest.raises(RuntimeError, match="ClonePlan"):
            _ = backend.native_geometry_formats


@pytest.mark.parametrize("capacity", [3, 8])
def test_deformable_geometry_uses_declared_counts_and_native_order(monkeypatch, capacity):
    """Declared unpadded counts survive native reordering and mesh paths."""
    from isaaclab_isaacsim.physics import PhysxCfg, physx_manager

    from isaaclab.scene_data import SceneDataProvider
    from isaaclab.scene_data.deformable_discovery import DeformableStageEntry

    values = {"/Clones/slot_2/Asset": 2.0, "/Clones/slot_9/Asset": 9.0, "/Shared": 100.0}
    counts = {"/Clones/slot_2/Asset": 4, "/Clones/slot_9/Asset": 4, "/Shared": 2}
    entries = [
        DeformableStageEntry(
            path, path + "/sim", path + "/vis", "volume" if path == "/Shared" else "surface", count, count
        )
        for path, count in counts.items()
    ]
    native_points, reads = {}, []

    def create_view(paths):
        paths = list(reversed(paths))
        nodal = np.full((len(paths), capacity, 3), -999.0, dtype=np.float32)
        for index, path in enumerate(paths):
            nodal[index, : counts[path]] = values[path]
        points = wp.array(nodal, dtype=wp.float32, device="cpu")
        for index, path in enumerate(paths):
            native_points[path + "/vis"] = points, index * capacity

        def read():
            reads.append(points.ptr)
            return points

        return SimpleNamespace(
            count=len(paths),
            prim_paths=[path + "/sim" for path in paths],
            max_simulation_nodes_per_body=capacity,
            get_simulation_nodal_positions=read,
        )

    monkeypatch.setattr(
        physx_manager.omni.usd, "get_context", lambda: pytest.fail("Geometry bindings must not fetch a stage.")
    )
    backend = physx_manager.PhysxSceneDataBackend(physx_manager.PhysxManager(PhysxCfg()))
    backend.backend = SimpleNamespace(
        simulation_view=SimpleNamespace(
            create_volume_deformable_body_view=create_view, create_surface_deformable_body_view=create_view
        )
    )
    if capacity < 4:
        with pytest.raises(RuntimeError, match="node capacity"):
            backend._setup_deformable_geometry(entries)
        return
    backend._setup_deformable_geometry(entries)

    provider = SceneDataProvider(backend)
    visual = provider.get_geometry_points()
    assert set(visual) == {path + "/vis" for path in counts}
    for path, (native, offset) in native_points.items():
        assert visual[path].ptr == native.ptr + offset * wp.types.type_size_in_bytes(wp.vec3f)
        np.testing.assert_array_equal(visual[path].numpy(), np.full((counts[path[:-4]], 3), values[path[:-4]]))
    read_count = len(reads)
    assert provider.get_geometry_points() is visual
    assert len(reads) == read_count
    backend.geometry_timestamp += 1
    provider.get_geometry_points()
    assert len(reads) == read_count + 2
    backend.clear()
    with pytest.raises(RuntimeError, match="ClonePlan"):
        backend.get_geometry_batches()
    with pytest.raises(RuntimeError, match="ClonePlan"):
        _ = backend.native_geometry_formats
