# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

"""Real OVPhysX rigid-object and rigid-object-collection coverage on one module-scoped scene per device.

Each device builds one scene of locally authored cuboid pairs and ``N=2, B=3`` collections, resets it once,
and keeps it alive for every test that uses it. Each asset belongs to one test, so those tests do not depend
on each other's order. The CPU scene covers host-resident property bindings; the CUDA scene covers their
pinned-host staging.

Initialization failures need their own scenes. A second simulation context cannot start while a shared
scene is alive, so these tests must run before any shared-scene test in the same session; they are
defined first and pytest runs them before it creates the module-scoped scenes.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
import torch
import warp as wp

from pxr import UsdGeom, UsdPhysics

pytest.importorskip("ovphysx.types", reason="ovphysx wheel not installed")

from isaaclab_ov import tensor_types as TT  # noqa: E402
from isaaclab_ov.assets import RigidObject, RigidObjectCollection  # noqa: E402
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg  # noqa: E402
from isaaclab_ov.sim.spawners.materials import PhysxRigidBodyMaterialCfg  # noqa: E402
from isaaclab_ov.test.fixtures.views.captured_sessions import (  # noqa: E402
    binding_values,
    binding_write,
    replays_only,
    session_and_binding_writes,
    session_write_then_binding_indices,
    writes_replay_only,
)

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab import cloner  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg  # noqa: E402
from isaaclab.scene import CollisionGroupCfg, InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext, build_simulation_context  # noqa: E402
from isaaclab.test.utils import DeviceScope, test_devices  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, quat_mul  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.ov]

_NUM_CUBES = 2
_NUM_ENVS, _NUM_BODIES = 2, 3


def _spawn_cubes(sim: SimulationContext, name: str, y_offset: float, **rigid_props) -> RigidObject:
    """Author one pair of local cuboids."""
    for index in range(_NUM_CUBES):
        sim_utils.create_prim(f"/World/{name}/Env_{index}", "Xform", translation=(2.0 * index, y_offset, 0.0))
    return RigidObject(
        RigidObjectCfg(
            prim_path=f"/World/{name}/Env_[^/]*/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.2, 0.2, 0.2),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(**rigid_props),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
        ),
        sim,
    )


def _spawn_static_colliders(sim: SimulationContext) -> RigidObject:
    """Author a collider without a rigid body at the rigid-object path."""
    for index in range(_NUM_CUBES):
        sim_utils.create_prim(f"/World/Env_{index}", "Xform", translation=(2.0 * index, 0.0, 0.0))
    return RigidObject(
        RigidObjectCfg(
            prim_path="/World/Env_[^/]*/Cube",
            spawn=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1), collision_props=sim_utils.UsdPhysicsCollisionCfg()),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
        ),
        sim,
    )


def _spawn_collection(
    sim: SimulationContext,
    name: str,
    y_offset: float,
    spawn: sim_utils.SpawnerCfg | None = None,
    bodies: tuple[str, ...] = ("left", "middle", "right"),
) -> RigidObjectCollection:
    """Author one local collection of ``N=2`` environments, canonically of ``B=3`` bodies."""
    if spawn is None:
        spawn = sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        )
    for env_index in range(_NUM_ENVS):
        sim_utils.create_prim(f"/World/{name}/Env_{env_index}", "Xform", translation=(3.0 * env_index, y_offset, 0.0))
    return RigidObjectCollection(
        RigidObjectCollectionCfg(
            rigid_objects={
                body_name: RigidObjectCfg(
                    prim_path=f"/World/{name}/Env_[^/]*/Object_{body_index}",
                    spawn=spawn,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, float(body_index), 1.0)),
                )
                for body_index, body_name in enumerate(bodies)
            }
        ),
        sim,
    )


@configclass
class HeterogeneousRigidSceneCfg(InteractiveSceneCfg):
    """Two object variants dropping onto an independently cloned support."""

    support = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Support",
        spawn=sim_utils.CuboidCfg(
            size=(1.0, 1.0, 0.2),
            rigid_props=sim_utils.RigidBodyBaseCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionBaseCfg(),
        ),
    )
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[sim_utils.CuboidCfg(size=(0.2, 0.2, 0.2)), sim_utils.SphereCfg(radius=0.1)],
            rigid_props=sim_utils.RigidBodyBaseCfg(),
            collision_props=sim_utils.CollisionBaseCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.4)),
    )


_CPU, _CUDA = test_devices(DeviceScope.CPU), test_devices(DeviceScope.CUDA)
# CUDA-only scene tests keep the CPU row as a skip so that pytest groups every test of one scene device together
# and builds each module-scoped scene once.
_CUDA_SCENES = [
    device if device in _CUDA else pytest.param(device, marks=pytest.mark.skip(reason="CUDA-only path"))
    for device in test_devices()
]


@pytest.mark.parametrize(
    ("device", "scene_variant"),
    # CUDA replays native clones, so it covers every cloning path. CPU serializes the full stage, one path.
    [(device, "native") for device in _CPU]
    + [
        (device, variant)
        for device in _CUDA
        for variant in ("native", "compliant", "usd_and_native", "usd", "usd_nested")
    ],
)
def test_heterogeneous_clone_contacts_and_indexed_state(device, scene_variant):
    """Variants contact their own support, and indexed writes reach the environment-ordered bodies.

    Scene variants cover cloning paths and compliant contacts.
    """
    with build_simulation_context(
        device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device, dt=1.0 / 120.0)
    ) as sim:
        cfg = HeterogeneousRigidSceneCfg(num_envs=6, env_spacing=2.0)
        compliant = scene_variant == "compliant"
        if compliant:
            material = PhysxRigidBodyMaterialCfg(
                compliant_contact_stiffness=15700.0,
                compliant_contact_damping=1120.0,
                compliant_contact_acceleration_spring=True,
            )
            cfg.support.spawn.physics_material = cfg.object.spawn.physics_material = material
            cfg.object.spawn.mass_props.mass = 0.02
            cfg.object.spawn.rigid_props = [
                sim_utils.UsdPhysicsRigidBodyCfg(),
                PhysxRigidBodyCfg(
                    sleep_threshold=0.0, stabilization_threshold=0.0, solver_position_iteration_count=128
                ),
            ]
        if scene_variant not in ("native", "compliant"):
            cfg.clone_cfg.clone_template = "/Scenes/World_{}"
            cfg.support.cloning_contexts = ("isaaclab.cloner:UsdReplicateContext",)
            if scene_variant == "usd_and_native":
                cfg.support.cloning_contexts += ("isaaclab_ov.cloner:OvPhysxReplicateContext",)
        if scene_variant == "usd_nested":
            cfg.support.prim_path = "{ENV_REGEX_NS}/Assembly/Support"
            cfg.object.spawn.assets_cfg = cfg.object.spawn.assets_cfg[:1]
            spawn = sim_utils.SpawnerCfg(func=lambda path, cfg, **kwargs: sim.stage.DefinePrim(path, "Xform"))
            cfg.assembly = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Assembly", spawn=spawn, cloning_contexts=None)
            cfg.clone_cfg.clone_combinations = [cloner.InclusionSet(assets=names) for names in (["assembly"], [])]
        filtered = device == "cpu" or scene_variant == "usd_and_native"
        if filtered:
            cfg.collision_filter = {
                "object": CollisionGroupCfg(
                    prim_path_exprs=(cfg.clone_cfg.clone_template.format(3) + "/Object/.*",),
                    filtered_groups=("support",),
                ),
                "support": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/.*",)),
            }
        scene = InteractiveScene(cfg, sim)
        sim.reset()
        obj = scene["object"]
        expected_paths = [f"{cfg.clone_cfg.clone_template.format(i)}/Object" for i in range(scene.num_envs)]
        assert obj.root_view.prim_paths == expected_paths
        for _ in range(360 if compliant else 60):
            sim.step()
            scene.update(sim.get_physics_dt())
        positions = obj.data.root_pos_w.torch
        resting = [0, 1, 2, 4, 5] if filtered else list(range(scene.num_envs))
        if filtered:
            assert positions[3, 2] < -0.5  # This collider passes through its support; all others still contact.
        torch.testing.assert_close(
            positions[resting, 2], torch.full_like(positions[resting, 2], 0.2), atol=0.02, rtol=0.0
        )
        torch.testing.assert_close(positions[:, :2], scene.env_origins[:, :2], atol=0.02, rtol=0.0)
        if compliant:
            heights = positions[:, 2].reshape(2, 3)
            torch.testing.assert_close(heights[:, 1:], heights[:, :1].expand(-1, 2), atol=1e-5, rtol=0.0)

        # Lift one body; an independent exact-path binding detects a write to the wrong body.
        selected = torch.tensor([3], device=device)
        pose = obj.data.root_pose_w.torch[selected].clone()
        pose[:, 2] = 3.0
        obj.write_root_pose_to_sim(pose, env_ids=selected)
        obj.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((len(selected), 6), device=device), env_ids=selected
        )
        sim.step()
        scene.update(sim.get_physics_dt())
        binding = sim.backend_manager.get_physx_instance().create_tensor_binding(
            prim_paths=expected_paths, tensor_type=TT.RIGID_BODY_POSE
        )
        try:
            actual = torch.empty(binding.shape, device=device)
            binding.read(actual)
        finally:
            binding.destroy()
        expected_height = torch.full((scene.num_envs,), 0.2, device=device)
        expected_height[selected] = 3.0
        torch.testing.assert_close(actual[:, 2], expected_height, atol=0.02, rtol=0.0)
        torch.testing.assert_close(obj.data.root_pos_w.torch, actual[:, :3])


@pytest.mark.parametrize("device", _CUDA)
def test_heterogeneous_clone_collision_isolation(device):
    """Collision groups isolate overlapping environments, including both retained sources."""
    with build_simulation_context(
        device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device, dt=1.0 / 120.0)
    ) as sim:
        # Without GPU environment-ID filtering, 2048 overlapping worlds exhaust broadphase pairs.
        scene = InteractiveScene(HeterogeneousRigidSceneCfg(num_envs=2048, env_spacing=0.0), sim)
        sim.reset()
        for _ in range(60):
            sim.step()
            scene.update(sim.get_physics_dt())
        positions = scene["object"].data.root_pos_w.torch
        expected = scene.env_origins.clone()
        expected[:, 2] = 0.2
        torch.testing.assert_close(positions, expected, atol=0.02, rtol=0.0)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CPU))
def test_initialization_with_no_rigid_body(device: str) -> None:
    """Test that initialization fails when no rigid body is found at the provided prim path."""
    with build_simulation_context(device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device)) as sim:
        # Keep the asset alive: only a live asset initializes, and fails, on reset.
        cube_object = _spawn_static_colliders(sim)
        with pytest.raises(RuntimeError, match="Expected 1 prims"):
            sim.reset()
        assert not cube_object.is_initialized


@pytest.mark.parametrize("device", test_devices(DeviceScope.CPU))
@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="OVPhysX RigidObject has no ArticulationRootAPI guard; the rigid body initializes normally.",
)
def test_initialization_with_articulation_root(device: str) -> None:
    """Test that initialization fails when an articulation root is found at the provided prim path."""
    with build_simulation_context(device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device)) as sim:
        # Mark each rigid body as an articulation root; the asset must stay alive for reset.
        _cube_object = _spawn_cubes(sim, "Rooted", y_offset=0.0)
        stage = sim_utils.get_current_stage()
        for index in range(_NUM_CUBES):
            UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(f"/World/Rooted/Env_{index}/Cube"))
        with pytest.raises(RuntimeError):
            sim.reset()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CPU))
def test_collection_initialization_with_no_rigid_body(device: str) -> None:
    """Test that collection initialization fails when no rigid body is found at a body prim path."""
    with build_simulation_context(
        device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device, gravity=(0.0, 0.0, 0.0))
    ) as sim:
        # Keep the asset alive: only a live asset initializes, and fails, on reset.
        object_collection = _spawn_collection(
            sim,
            "Static",
            y_offset=0.0,
            spawn=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1), collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        )
        with pytest.raises(RuntimeError, match="Expected 1 prims"):
            sim.reset()
        assert not object_collection.is_initialized


@pytest.mark.parametrize("device", _CUDA)
def test_session_writes_act_as_binding_writes(device: str) -> None:
    """A replayed session write of an external wrench, which cannot be read back, moves the bodies as the binding write
    does: the poses and velocities match after the steps, for a whole write and for two writes by disjoint masks. Pose
    and velocity writes are compared row by row in test_session_writes_match_bindings."""
    with build_simulation_context(device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device)) as sim:
        cubes = _spawn_cubes(sim, "Written", y_offset=0.0)
        sim.reset()
        sim.step()
        view = cubes.root_view
        state_types = (TT.RIGID_BODY_POSE, TT.RIGID_BODY_VELOCITY)
        snapshot = {tensor_type: wp.clone(binding_values(view, tensor_type)) for tensor_type in state_types}

        def restore() -> None:
            for tensor_type, values in snapshot.items():
                binding_write(view, tensor_type, values)

        # An external wrench applies for one step: it is written before each step, as the asset writes it.
        wrench = torch.zeros(tuple(view.binding_for(TT.RIGID_BODY_WRENCH).shape), device=device)
        rows = wrench.view(-1, 9)  # force, torque, world application point
        rows[:, 2], rows[:, 5] = 20.0, 0.5
        rows[:, 6:9] = wp.to_torch(snapshot[TT.RIGID_BODY_POSE]).view(-1, 7)[:, :3]
        wrench = wp.from_torch(wrench)
        view.set_attribute(TT.RIGID_BODY_WRENCH, wrench)  # captures, so the arm below replays
        observed = {}
        for arm in ("binding", "session"):
            restore()
            for _ in range(2):
                if arm == "binding":
                    binding_write(view, TT.RIGID_BODY_WRENCH, wrench)
                else:
                    view.set_attribute(TT.RIGID_BODY_WRENCH, wrench)
                sim.step()
            wp.synchronize_device(device)
            observed[arm] = {t.name: wp.to_torch(binding_values(view, t)).clone() for t in state_types}
        for name, expected in observed["binding"].items():
            torch.testing.assert_close(
                observed["session"][name], expected, atol=1e-5, rtol=1e-5, msg=f"RIGID_BODY_WRENCH write: {name}"
            )
        # Two wrench writes by disjoint masks before a step both apply, as the binding's do.
        masks = [
            wp.array([True, False], dtype=wp.bool, device=device),
            wp.array([False, True], dtype=wp.bool, device=device),
        ]
        observed = {}
        for arm in ("binding", "session"):
            restore()
            for mask in masks:
                if arm == "binding":
                    binding_write(view, TT.RIGID_BODY_WRENCH, wrench, mask=mask)
                else:
                    view.set_attribute(TT.RIGID_BODY_WRENCH, wrench, mask=mask)
            sim.step()
            wp.synchronize_device(device)
            observed[arm] = wp.to_torch(binding_values(view, TT.RIGID_BODY_VELOCITY)).clone()
        assert (observed["binding"].view(_NUM_CUBES, -1)[:, 2] > 0.0).all(), "each cube takes its own masked wrench"
        torch.testing.assert_close(observed["session"], observed["binding"], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", _CUDA)  # the layout check is device-independent; CUDA also takes the session write
def test_collection_of_seven_bodies_writes_its_own_rows(device: str) -> None:
    """A collection of seven bodies, whose fused pose binding rows also hold seven lanes, writes each selected
    (environment, body) pose to its own row, by mask and by index. The index write covers every body of the environment:
    a partial one rewinds the other bodies (test_partial_body_pose_write_preserves_unselected_bodies_after_steps)."""
    bodies = tuple(f"body_{index}" for index in range(7))
    with build_simulation_context(device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device)) as sim:
        collection = _spawn_collection(sim, "Seven", y_offset=0.0, bodies=bodies)
        sim.reset()
        view = collection.root_view

        def poses() -> torch.Tensor:
            raw = wp.to_torch(binding_values(view, TT.LINK_POSE)).reshape(len(bodies), _NUM_ENVS, 7)
            return raw.transpose(0, 1).to(device).clone()

        start = poses()
        values = start.clone()
        values[..., :3] += 0.1
        collection.write_body_link_pose_to_sim_mask(
            body_poses=wp.from_torch(values.contiguous(), dtype=wp.transformf),
            env_mask=wp.array([False, True], dtype=wp.bool, device=device),
            body_mask=wp.array([index in (0, 6) for index in range(len(bodies))], dtype=wp.bool, device=device),
        )
        wp.synchronize_device(device)
        expected = start.clone()
        expected[1, [0, 6]] = values[1, [0, 6]]
        torch.testing.assert_close(poses(), expected, msg="by mask")
        expected[0, :, :3] += 0.2
        collection.write_body_link_pose_to_sim_index(
            body_poses=wp.from_torch(expected[0:1].contiguous(), dtype=wp.transformf),
            env_ids=torch.tensor([0], dtype=torch.int32, device=device),
        )
        wp.synchronize_device(device)
        torch.testing.assert_close(poses(), expected, msg="by index")


@pytest.mark.parametrize("device", test_devices(DeviceScope.CPU))
def test_initialization_with_integer_gravity(device: str) -> None:
    """Test that integer gravity components initialize a float gravity direction."""
    with build_simulation_context(
        device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device, gravity=(0, 0, -10))
    ) as sim:
        cube_object = _spawn_cubes(sim, "Dynamic", y_offset=0.0)
        object_collection = _spawn_collection(sim, "Collection", y_offset=2.0)
        sim.reset()
        down = torch.tensor((0.0, 0.0, -1.0), device=device)
        torch.testing.assert_close(cube_object.data.GRAVITY_VEC_W.torch, down.expand(_NUM_CUBES, 3))
        torch.testing.assert_close(object_collection.data.GRAVITY_VEC_W.torch, down.expand(_NUM_ENVS, _NUM_BODIES, 3))


@pytest.mark.parametrize("device", test_devices())
def test_reset_with_direct_replica(device: str) -> None:
    """A direct replica has no authored prim or scene clone plan to read the kinematic flag from."""
    with build_simulation_context(device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device)) as sim:
        source = "/World/env_0/Cube"
        cube = UsdGeom.Cube.Define(sim.stage, source).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(cube)
        UsdPhysics.CollisionAPI.Apply(cube)
        sim.backend_manager.register_clone(source, ["/World/env_1/Cube"], [(5.0, 0.0, 0.0)])
        obj = RigidObject(RigidObjectCfg(prim_path="/World/env_.*/Cube", spawn=None), sim)
        sim.reset()
        assert obj.num_instances == 2


@pytest.mark.parametrize("device", test_devices())
def test_mixed_kinematic_velocity_writes(device: str) -> None:
    """The nested child owns the kinematic flags even when its ancestor is registered last."""
    with build_simulation_context(device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device)) as sim:
        cfg = HeterogeneousRigidSceneCfg(num_envs=6, env_spacing=2.0)
        # A later ancestor also matches the child path but does not own its kinematic flags.
        cfg.object.prim_path = "{ENV_REGEX_NS}/Assembly/Child"
        cfg.assembly = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Assembly",
            spawn=sim_utils.SpawnerCfg(func=lambda path, cfg, **kwargs: sim.stage.DefinePrim(path, "Xform")),
            cloning_contexts=(),
        )
        cfg.object.spawn.rigid_props = None
        cfg.object.spawn.random_choice = False
        for i, asset in enumerate(cfg.object.spawn.assets_cfg):
            asset.rigid_props = sim_utils.RigidBodyBaseCfg(kinematic_enabled=i == 0, disable_gravity=True)
        scene = InteractiveScene(cfg, sim)
        sim.reset()
        obj = scene["object"]
        # Rows 0-2 are kinematic. Row 5 is a dynamic replica under the overlapping ancestor.
        obj.write_root_velocity_to_sim_index(root_velocity=torch.ones((2, 6), device=device), env_ids=[1, 5])
        expected = torch.zeros_like(obj.data.root_com_vel_w.torch)
        expected[5] = 1.0
        torch.testing.assert_close(obj.data.root_com_vel_w.torch, expected)


@dataclass
class _RigidScene:
    """Cuboid pairs and collections that share one real OVPhysX lifecycle."""

    sim: SimulationContext
    device: str
    dynamic: RigidObject
    kinematic: RigidObject
    spinning: RigidObject
    fused: RigidObjectCollection
    stepped: RigidObjectCollection
    wrenched: RigidObjectCollection
    mixed: RigidObjectCollection


@pytest.fixture(scope="module")
def scene(request: pytest.FixtureRequest) -> Iterator[_RigidScene]:
    """Initialize every cuboid pair and collection for one device once for this module."""
    device = request.param
    with build_simulation_context(device=device, sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device)) as sim:
        dynamic = _spawn_cubes(sim, "Dynamic", y_offset=0.0, disable_gravity=True)
        kinematic = _spawn_cubes(sim, "Kinematic", y_offset=2.0, kinematic_enabled=True)
        spinning = _spawn_cubes(sim, "Spinning", y_offset=4.0, disable_gravity=True)
        # Collection bodies disable gravity and span three units along y.
        fused = _spawn_collection(sim, "Fused", y_offset=7.0)
        stepped = _spawn_collection(sim, "Stepped", y_offset=11.0)
        wrenched = _spawn_collection(sim, "Wrenched", y_offset=15.0)
        mixed = _spawn_collection(sim, "Mixed", y_offset=19.0)
        for env, body in ((0, 0), (1, 2)):
            prim = sim.stage.GetPrimAtPath(f"/World/Mixed/Env_{env}/Object_{body}")
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        sim.reset()
        yield _RigidScene(sim, device, dynamic, kinematic, spinning, fused, stepped, wrenched, mixed)


@pytest.mark.parametrize("scene", test_devices(), indirect=True)
def test_rigid_object_real_ovphysx_seams(scene: _RigidScene) -> None:
    """Prove partial state, inertial properties, one real wrench delivery, and the wrench reset."""
    rigid_object, sim, device = scene.dynamic, scene.sim, scene.device
    assert rigid_object.is_initialized
    assert rigid_object.num_instances == _NUM_CUBES
    assert rigid_object.data.body_mass.torch.shape == (_NUM_CUBES, 1)
    assert rigid_object.data.body_com_pose_b.torch.shape == (_NUM_CUBES, 1, 7)
    assert rigid_object.data.body_inertia.torch.shape == (_NUM_CUBES, 1, 9)

    initial_pose = rigid_object.data.root_link_pose_w.torch.clone()
    target_pose = initial_pose[1:2].clone()
    target_pose[0, :3] += torch.tensor([0.25, -0.1, 0.2], device=device)
    rigid_object.write_root_link_pose_to_sim_index(root_pose=target_pose, env_ids=[1])
    torch.testing.assert_close(rigid_object.data.root_link_pose_w.torch[1:2], target_pose)
    torch.testing.assert_close(rigid_object.data.root_link_pose_w.torch[0:1], initial_pose[0:1])
    raw_pose = wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_POSE)).to(device)
    torch.testing.assert_close(raw_pose, torch.cat((initial_pose[0:1], target_pose)))

    raw_mass_before = wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_MASS)).clone()
    rigid_object.set_masses_index(masses=wp.array([[3.0]], dtype=wp.float32, device=device), env_ids=[1])
    expected_raw_mass = raw_mass_before.clone()
    expected_raw_mass[1] = 3.0
    torch.testing.assert_close(wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_MASS)), expected_raw_mass)

    raw_com_before = wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_COM_POSE)).clone()
    coms = rigid_object.data.body_com_pose_b.torch[1:2].clone()
    coms[0, 0, :3] = torch.tensor([0.01, -0.02, 0.03], device=device)
    rigid_object.set_coms_index(coms=wp.from_torch(coms, dtype=wp.transformf), env_ids=[1])
    expected_raw_com = raw_com_before.clone()
    expected_raw_com[1] = coms[0, 0].cpu()
    torch.testing.assert_close(
        wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_COM_POSE)), expected_raw_com
    )

    raw_inertia_before = wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_INERTIA)).clone()
    inertias = rigid_object.data.body_inertia.torch[1:2].clone()
    inertias[0, 0, 0] *= 1.5
    rigid_object.set_inertias_index(inertias=wp.from_torch(inertias, dtype=wp.float32), env_ids=[1])
    expected_raw_inertia = raw_inertia_before.clone()
    expected_raw_inertia[1] = inertias[0, 0].cpu()
    torch.testing.assert_close(
        wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_INERTIA)), expected_raw_inertia
    )
    torch.testing.assert_close(rigid_object.data.body_mass.torch[:, 0], torch.tensor([1.0, 3.0], device=device))
    torch.testing.assert_close(rigid_object.data.body_com_pose_b.torch[1:2], coms)
    torch.testing.assert_close(rigid_object.data.body_inertia.torch[1:2], inertias)

    initial_velocity = rigid_object.data.root_com_vel_w.torch.clone()
    forces = torch.zeros((_NUM_CUBES, 1, 3), device=device)
    forces[1, 0, 0] = 20.0
    rigid_object.instantaneous_wrench_composer.set_forces_and_torques_index(forces=forces, is_global=True)
    rigid_object.write_data_to_sim()
    sim.step()
    rigid_object.update(sim.cfg.dt)

    assert rigid_object.data.root_com_vel_w.torch[1, 0] > initial_velocity[1, 0]
    torch.testing.assert_close(rigid_object.data.root_com_vel_w.torch[0], initial_velocity[0], atol=1e-6, rtol=0.0)

    # Reset clears both wrench composers.
    ones = torch.ones((_NUM_CUBES, 1, 3), device=device)
    rigid_object.permanent_wrench_composer.set_forces_and_torques_index(forces=ones, torques=ones)
    rigid_object.instantaneous_wrench_composer.add_forces_and_torques_index(forces=ones, torques=ones)
    rigid_object.reset()
    for composer in (rigid_object.instantaneous_wrench_composer, rigid_object.permanent_wrench_composer):
        assert not composer.active
        assert torch.count_nonzero(composer.composed_force.torch) == 0
        assert torch.count_nonzero(composer.composed_torque.torch) == 0

    # A product of inertia makes OVPhysX re-derive the principal axes; the COM caches follow without a step.
    rigid_object.data.body_com_quat_w  # primes the world-frame COM cache before the inertia write
    inertias = rigid_object.data.body_inertia.torch.clone()
    inertias[..., [1, 3]] = 0.25 * inertias[..., [0]]
    rigid_object.set_inertias_index(inertias=wp.from_torch(inertias, dtype=wp.float32))
    torch.testing.assert_close(
        rigid_object.data.body_com_quat_b.torch[:, 0],
        wp.to_torch(rigid_object.root_view.get_attribute(TT.RIGID_BODY_COM_POSE)).to(device)[:, 3:7],
    )
    torch.testing.assert_close(
        rigid_object.data.body_com_quat_w.torch,
        quat_mul(rigid_object.data.body_link_quat_w.torch, rigid_object.data.body_com_quat_b.torch),
    )


@pytest.mark.parametrize("scene", test_devices(), indirect=True)
def test_mixed_collection_velocity_writes(scene: _RigidScene) -> None:
    """The same body index can be dynamic in one environment and kinematic in another."""
    collection = scene.mixed
    velocity = torch.zeros_like(collection.data.body_com_vel_w.torch)
    velocity[..., 0] = 1.0
    collection.write_body_velocity_to_sim_mask(body_velocities=velocity)
    expected = torch.tensor([[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]], device=scene.device)
    torch.testing.assert_close(collection.data.body_com_vel_w.torch[..., 0], expected)
    scene.sim.step()
    collection.update(scene.sim.get_physics_dt())
    torch.testing.assert_close(collection.data.body_com_vel_w.torch[..., 0], expected)


@pytest.mark.parametrize("scene", test_devices(), indirect=True)
def test_initialization_with_kinematic_enabled(scene: _RigidScene, capfd: pytest.CaptureFixture[str]) -> None:
    """Test that kinematic bodies publish transforms and hold their pose under gravity."""
    cube_object, sim = scene.kinematic, scene.sim

    # SDP bindings must be ready on CPU and GPU before any asset pose read.
    provider = sim.get_scene_data_provider()
    names = ("Dynamic", "Kinematic", "Spinning")
    expected_paths = {f"/World/{name}/Env_{i}/Cube" for name in names for i in (0, 1)}
    expected_paths |= {
        f"/World/{name}/Env_{i}/Object_{body}"
        for name in ("Fused", "Stepped", "Wrenched", "Mixed")
        for i in (0, 1)
        for body in (0, 1, 2)
    }
    assert provider.transform_count == len(expected_paths)
    assert set(provider.backend.transform_paths) == expected_paths

    assert cube_object.is_initialized
    assert len(cube_object.body_names) == 1
    default_root_pose = cube_object.data.default_root_pose.torch.clone()
    default_root_pose[:, :3] += torch.tensor([[0.0, 2.0, 0.0], [2.0, 2.0, 0.0]], device=scene.device)
    default_root_vel = cube_object.data.default_root_vel.torch.clone()
    cube_object.write_root_velocity_to_sim_index(root_velocity=torch.ones_like(default_root_vel))
    torch.testing.assert_close(cube_object.data.root_com_vel_w.torch, default_root_vel)
    for _ in range(2):
        sim.step()
        cube_object.update(sim.cfg.dt)
        torch.testing.assert_close(cube_object.data.root_link_pose_w.torch, default_root_pose)
        torch.testing.assert_close(cube_object.data.root_com_vel_w.torch, default_root_vel)
    out, err = capfd.readouterr()
    assert "Body must be non-kinematic" not in out + err


@pytest.mark.parametrize("scene", _CUDA_SCENES, indirect=True)
@pytest.mark.parametrize(
    "tensor_type",
    [
        TT.RIGID_BODY_POSE,
        TT.RIGID_BODY_VELOCITY,
        TT.RIGID_BODY_ACCELERATION,
        TT.LINK_POSE,
        TT.LINK_VELOCITY,
    ],
)
def test_session_reads_match_bindings(scene: _RigidScene, tensor_type: int) -> None:
    """A session read fills ``read_into`` with the binding's values in the binding's row order."""
    for _ in range(3):
        scene.sim.step()
    # A collection reads LINK_* through its RIGID_BODY_* binding (one collection: they share the layout); the cuboid
    # pairs read the rigid-body types.
    served = {TT.LINK_POSE: TT.RIGID_BODY_POSE, TT.LINK_VELOCITY: TT.RIGID_BODY_VELOCITY}.get(tensor_type)
    owners = (scene.fused,) if served else (scene.dynamic, scene.kinematic)
    for owner in owners:
        view = owner.root_view
        expected = binding_values(view, tensor_type)
        replayed = wp.zeros_like(expected)
        view.read_into(tensor_type, replayed)  # captures the read
        replayed.fill_(-1.0)
        with replays_only(view, tensor_type):
            view.read_into(tensor_type, replayed)
        torch.testing.assert_close(wp.to_torch(replayed), wp.to_torch(expected), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("scene", _CUDA_SCENES, indirect=True)
@pytest.mark.parametrize("tensor_type", [TT.RIGID_BODY_POSE, TT.RIGID_BODY_VELOCITY])
def test_session_writes_match_bindings(scene: _RigidScene, tensor_type: int) -> None:
    """A session write leaves the bodies as the binding write of the same values does, in the binding's row order: a
    whole write, a replay after its source changes in place, a masked write, and its replay after the source and the
    mask change in place. On one owner and type, as neither changes it: an indices write takes the binding, after the
    session writes queued before it."""
    once = tensor_type == TT.RIGID_BODY_POSE
    for owner in (scene.dynamic, scene.kinematic, scene.fused):
        view = owner.root_view
        start = wp.clone(binding_values(view, tensor_type))
        rows = view.binding_for(tensor_type).shape[0]
        shift = torch.zeros_like(wp.to_torch(start))
        shift.view(rows, -1)[:, :3] = torch.arange(1, rows + 1, device=shift.device).unsqueeze(1) * 0.01

        def check(case: str, values: wp.array, **kwargs) -> None:
            written, expected = session_and_binding_writes(view, tensor_type, start, values, **kwargs)
            torch.testing.assert_close(written, expected, atol=1e-6, rtol=1e-6, msg=f"{view.prim_paths[0]}: {case}")

        source = wp.from_torch(wp.to_torch(start) + shift)
        check("whole write", source)
        wp.to_torch(source).add_(shift)
        check("replay after the source changed", source, replay=True)
        selected = wp.array([row == rows - 1 for row in range(rows)], dtype=wp.bool, device=start.device)
        masked = wp.from_torch(wp.to_torch(start) + 3 * shift)
        check("mask", masked, mask=selected)
        wp.to_torch(masked).add_(shift)
        wp.copy(selected, wp.array([row % 2 == 0 for row in range(rows)], dtype=wp.bool, device=start.device))
        check("replay after the source and the mask changed", masked, mask=selected, replay=True)
        if once:
            once = False
            indices = wp.array([0], dtype=wp.int32, device=start.device)
            written, expected = session_write_then_binding_indices(view, tensor_type, start, source, indices)
            torch.testing.assert_close(
                written,
                expected,
                atol=1e-6,
                rtol=1e-6,
                msg=f"{view.prim_paths[0]}: indices write after a session write",
            )
        binding_write(view, tensor_type, start)


@pytest.mark.parametrize("scene", _CUDA_SCENES, indirect=True)
def test_session_replays_run_on_one_stream(scene: _RigidScene) -> None:
    """Replays run on the stream of the first one, so work queued there after a read sees the values; a read or write
    made on another stream raises instead of replaying where the next step would not wait for it."""
    view = scene.dynamic.root_view
    expected = binding_values(view, TT.RIGID_BODY_POSE)
    device = expected.device
    replayed = wp.zeros_like(expected)
    view.read_into(TT.RIGID_BODY_POSE, replayed)  # captures the read
    replayed.fill_(-1.0)
    copied = wp.zeros_like(expected)
    wp.synchronize_device(device)
    stream = wp.get_stream(device)
    view.read_into(TT.RIGID_BODY_POSE, replayed)
    wp.copy(copied, replayed)  # queued after the replay on the same stream
    wp.synchronize_stream(stream)  # only this stream: a replay elsewhere leaves the copy holding -1
    torch.testing.assert_close(wp.to_torch(copied), wp.to_torch(expected), atol=0.0, rtol=0.0)
    poses = wp.clone(binding_values(view, TT.RIGID_BODY_POSE))
    view.set_attribute(TT.RIGID_BODY_POSE, poses)  # captures the write
    for other in (wp.Stream(device), wp.get_device(device).null_stream):
        with wp.ScopedStream(other), pytest.raises(RuntimeError, match="replay on one stream"):
            view.read_into(TT.RIGID_BODY_POSE, replayed)
        with wp.ScopedStream(other), pytest.raises(RuntimeError, match="replay on one stream"):
            view.set_attribute(TT.RIGID_BODY_POSE, poses)


@pytest.mark.parametrize("scene", _CUDA_SCENES, indirect=True)
def test_asset_writes_record_into_the_callers_graph(scene: _RigidScene) -> None:
    """An asset's mask writes, made inside the caller's capture after a warmup call, are recorded into the caller's
    graph: each replay writes the data its buffers then hold to the environments its masks then select, and leaves the
    others' engine state as it was, even where the asset's buffers hold other values."""
    cubes, device = scene.dynamic, scene.device
    view = cubes.root_view
    start = {t: wp.clone(binding_values(view, t)) for t in (TT.RIGID_BODY_POSE, TT.RIGID_BODY_VELOCITY)}
    poses = wp.clone(cubes.data.root_link_pose_w.warp)
    velocities = wp.zeros(_NUM_CUBES, dtype=wp.spatial_vectorf, device=device)
    selected = wp.array([False, True], dtype=wp.bool, device=device)
    moving = wp.array([True, False], dtype=wp.bool, device=device)

    def write() -> None:
        cubes.write_root_link_pose_to_sim_mask(root_pose=poses, env_mask=selected)
        cubes.write_root_com_velocity_to_sim_mask(root_velocity=velocities, env_mask=moving)

    write()  # the warmup writes outside any capture
    stream = wp.Stream(device)
    with wp.ScopedStream(stream), wp.ScopedCapture(device=device) as capture:
        write()
    # The replay reads the data and the selections in place: change all of them.
    wp.to_torch(poses).view(-1, 7)[:, :3] += torch.tensor([0.1, 0.2, 0.3], device=device)
    wp.copy(selected, wp.array([True, False], dtype=wp.bool, device=device))
    wp.copy(moving, wp.array([False, True], dtype=wp.bool, device=device))
    wp.to_torch(velocities).view(-1, 6).copy_(torch.arange(6 * _NUM_CUBES, device=device).view(-1, 6) * 0.1)
    # Move every environment through the binding, so the asset's buffers no longer hold the engine's state there:
    # an unselected environment must keep the state the binding set.
    engine_poses = wp.to_torch(start[TT.RIGID_BODY_POSE]).clone().view(-1, 7)
    engine_poses[:, :3] -= 0.05
    engine_velocities = torch.full((_NUM_CUBES, 6), -0.3, device=device)
    binding_write(view, TT.RIGID_BODY_POSE, wp.from_torch(engine_poses.flatten().contiguous()))
    binding_write(view, TT.RIGID_BODY_VELOCITY, wp.from_torch(engine_velocities.flatten().contiguous()))
    expected_poses, expected_velocities = engine_poses.clone(), engine_velocities.clone()
    expected_poses[0] = wp.to_torch(poses).view(-1, 7)[0]
    expected_velocities[1] = wp.to_torch(velocities).view(-1, 6)[1]
    wp.capture_launch(capture.graph, stream=stream)
    wp.synchronize_stream(stream)
    written_poses = wp.to_torch(binding_values(view, TT.RIGID_BODY_POSE)).view(-1, 7)
    written_velocities = wp.to_torch(binding_values(view, TT.RIGID_BODY_VELOCITY)).view(-1, 6)
    torch.testing.assert_close(written_poses, expected_poses, atol=1e-6, rtol=1e-6, msg="RIGID_BODY_POSE by mask")
    torch.testing.assert_close(written_velocities, expected_velocities, msg="RIGID_BODY_VELOCITY by mask")
    for tensor_type, values in start.items():
        binding_write(view, tensor_type, values)


@pytest.mark.parametrize("scene", _CUDA_SCENES, indirect=True)
def test_body_root_state_properties(scene: _RigidScene) -> None:
    """Test the root and body link and COM states of cubes spinning about an offset center of mass."""
    cube_object, sim, device = scene.spinning, scene.sim, scene.device
    env_pos = cube_object.data.root_link_pos_w.torch.clone()

    # Offset the center of mass along the link x-axis.
    offset = torch.tensor([0.1, 0.0, 0.0], device=device).repeat(_NUM_CUBES, 1)
    com = cube_object.data.body_com_pose_b.torch.clone()  # shape (N, 1, 7)
    com[..., :3] = offset.unsqueeze(1)
    cube_object.set_coms_index(coms=wp.from_torch(com, dtype=wp.transformf))
    torch.testing.assert_close(cube_object.data.body_com_pose_b.torch, com)

    spin_twist = torch.zeros(6, device=device)
    spin_twist[5] = 2.0

    for _ in range(10):
        # Keep spinning about the z-axis through the center of mass.
        cube_object.write_root_velocity_to_sim_index(root_velocity=spin_twist.repeat(_NUM_CUBES, 1))
        sim.step()
        cube_object.update(sim.cfg.dt)

        root_link_pose_w = cube_object.data.root_link_pose_w.torch
        root_link_vel_w = cube_object.data.root_link_vel_w.torch
        root_com_pose_w = cube_object.data.root_com_pose_w.torch
        root_com_vel_w = cube_object.data.root_com_vel_w.torch
        body_link_pose_w = cube_object.data.body_link_pose_w.torch
        body_link_vel_w = cube_object.data.body_link_vel_w.torch
        body_com_pose_w = cube_object.data.body_com_pose_w.torch
        body_com_vel_w = cube_object.data.body_com_vel_w.torch

        # The center of mass stays fixed while the cube spins about it.
        torch.testing.assert_close(env_pos + offset, root_com_pose_w[..., :3])
        torch.testing.assert_close(env_pos + offset, body_com_pose_w[..., :3].squeeze(-2))
        # The link origin stays at the negated COM offset in the link frame.
        root_link_state_pos_rel_com = quat_apply_inverse(
            root_link_pose_w[..., 3:],
            root_link_pose_w[..., :3] - root_com_pose_w[..., :3],
        )
        torch.testing.assert_close(-offset, root_link_state_pos_rel_com)
        body_link_state_pos_rel_com = quat_apply_inverse(
            body_link_pose_w[..., 3:],
            body_link_pose_w[..., :3] - body_com_pose_w[..., :3],
        )
        torch.testing.assert_close(-offset, body_link_state_pos_rel_com.squeeze(-2))

        # The COM orientation is a constant rotation of the link orientation.
        com_quat_b = cube_object.data.body_com_quat_b.torch
        com_quat_w = quat_mul(body_link_pose_w[..., 3:], com_quat_b)
        torch.testing.assert_close(com_quat_w, body_com_pose_w[..., 3:])
        torch.testing.assert_close(com_quat_w.squeeze(-2), root_com_pose_w[..., 3:])

        # The center of mass does not translate.
        torch.testing.assert_close(torch.zeros_like(root_com_vel_w[..., :3]), root_com_vel_w[..., :3])
        torch.testing.assert_close(torch.zeros_like(body_com_vel_w[..., :3]), body_com_vel_w[..., :3])
        # The link velocity adds the rotation of the offset to the COM velocity.
        lin_vel_rel_root_gt = quat_apply_inverse(root_link_pose_w[..., 3:], root_link_vel_w[..., :3])
        lin_vel_rel_body_gt = quat_apply_inverse(body_link_pose_w[..., 3:], body_link_vel_w[..., :3])
        com_lin_vel_rel_gt = quat_apply_inverse(root_link_pose_w[..., 3:], root_com_vel_w[..., :3])
        com_ang_vel_rel_gt = quat_apply_inverse(root_link_pose_w[..., 3:], root_com_vel_w[..., 3:])
        lin_vel_rel_gt = com_lin_vel_rel_gt + torch.linalg.cross(com_ang_vel_rel_gt, -offset)
        torch.testing.assert_close(lin_vel_rel_gt, lin_vel_rel_root_gt, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(lin_vel_rel_gt, lin_vel_rel_body_gt.squeeze(-2), atol=1e-4, rtol=1e-4)

        # Link and COM frames share the angular velocity.
        torch.testing.assert_close(root_com_vel_w[..., 3:], root_link_vel_w[..., 3:])
        torch.testing.assert_close(body_com_vel_w[..., 3:], body_link_vel_w[..., 3:])


@pytest.mark.parametrize("scene", test_devices(), indirect=True)
def test_rigid_object_collection_real_ovphysx_seams(scene: _RigidScene) -> None:
    """Prove fused remapping through partial state, inertial, and material writes."""
    collection, device = scene.fused, scene.device
    assert collection.is_initialized
    assert collection.num_instances == _NUM_ENVS
    assert collection.body_names == ["left", "middle", "right"]
    assert collection.data.body_mass.torch.shape == (_NUM_ENVS, _NUM_BODIES)

    env_ids = torch.tensor([1, 0], dtype=torch.int32, device=device)
    body_ids = torch.tensor([2, 0], dtype=torch.int32, device=device)
    initial_pose = collection.data.body_link_pose_w.torch.clone()
    target_pose = initial_pose[env_ids][:, body_ids].clone()
    target_pose[0, 0, :3] += torch.tensor([0.2, 0.3, 0.4], device=device)
    target_pose[1, 1, :3] += torch.tensor([-0.1, -0.2, 0.1], device=device)
    collection.write_body_link_pose_to_sim_index(body_poses=target_pose, env_ids=env_ids, body_ids=body_ids)
    torch.testing.assert_close(collection.data.body_link_pose_w.torch[env_ids][:, body_ids], target_pose)
    torch.testing.assert_close(collection.data.body_link_pose_w.torch[:, 1], initial_pose[:, 1])

    # The fused OVPhysX bindings are body-major; the public data is environment-major.
    cpu_env_ids, cpu_body_ids = env_ids.cpu(), body_ids.cpu()
    raw_pose = wp.to_torch(collection.root_view.get_attribute(TT.RIGID_BODY_POSE))
    expected_pose = initial_pose.clone()
    expected_pose[env_ids[:, None].long(), body_ids[None, :].long()] = target_pose
    torch.testing.assert_close(raw_pose.reshape(_NUM_BODIES, _NUM_ENVS, 7).transpose(0, 1).to(device), expected_pose)
    initial_mass = collection.data.body_mass.torch.clone()
    raw_mass_before = wp.to_torch(collection.root_view.get_attribute(TT.BODY_MASS)).reshape(3, 2).T.clone()
    masses = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)
    collection.set_masses_index(masses=masses, env_ids=env_ids, body_ids=body_ids)
    expected_raw_mass = raw_mass_before.clone()
    expected_raw_mass[cpu_env_ids[:, None], cpu_body_ids[None, :]] = masses.cpu()
    raw_mass = wp.to_torch(collection.root_view.get_attribute(TT.BODY_MASS)).reshape(3, 2).T
    torch.testing.assert_close(raw_mass, expected_raw_mass)
    torch.testing.assert_close(collection.data.body_mass.torch[env_ids][:, body_ids], masses)
    torch.testing.assert_close(collection.data.body_mass.torch[:, 1], initial_mass[:, 1])

    raw_com_before = (
        wp.to_torch(collection.root_view.get_attribute(TT.BODY_COM_POSE)).reshape(3, 2, 7).transpose(0, 1).clone()
    )
    coms = collection.data.body_com_pose_b.torch[env_ids][:, body_ids].clone()
    coms[..., :3] = torch.tensor(
        [[[0.01, 0.02, 0.03], [-0.01, 0.03, 0.02]], [[0.02, -0.01, 0.01], [0.03, 0.01, -0.02]]], device=device
    )
    collection.set_coms_index(coms=coms, env_ids=env_ids, body_ids=body_ids)
    expected_raw_com = raw_com_before.clone()
    expected_raw_com[cpu_env_ids[:, None], cpu_body_ids[None, :]] = coms.cpu()
    raw_com = wp.to_torch(collection.root_view.get_attribute(TT.BODY_COM_POSE)).reshape(3, 2, 7).transpose(0, 1)
    torch.testing.assert_close(raw_com, expected_raw_com)
    torch.testing.assert_close(collection.data.body_com_pose_b.torch[env_ids][:, body_ids], coms)

    raw_inertia_before = (
        wp.to_torch(collection.root_view.get_attribute(TT.BODY_INERTIA)).reshape(3, 2, 9).transpose(0, 1).clone()
    )
    inertias = collection.data.body_inertia.torch[env_ids][:, body_ids].clone()
    inertias[..., 0] *= 1.2
    inertias[..., 4] *= 1.3
    collection.set_inertias_index(inertias=inertias, env_ids=env_ids, body_ids=body_ids)
    expected_raw_inertia = raw_inertia_before.clone()
    expected_raw_inertia[cpu_env_ids[:, None], cpu_body_ids[None, :]] = inertias.cpu()
    raw_inertia = wp.to_torch(collection.root_view.get_attribute(TT.BODY_INERTIA)).reshape(3, 2, 9).transpose(0, 1)
    torch.testing.assert_close(raw_inertia, expected_raw_inertia)
    torch.testing.assert_close(collection.data.body_inertia.torch[env_ids][:, body_ids], inertias)

    materials = torch.tensor(
        [
            [[0.9, 0.4, 0.1], [0.8, 0.3, 0.2], [0.7, 0.2, 0.3]],
            [[0.6, 0.1, 0.4], [0.5, 0.2, 0.1], [0.4, 0.3, 0.2]],
        ]
    )
    fused_materials = collection.reshape_data_to_view_3d(wp.from_torch(materials, dtype=wp.float32), 3, device="cpu")
    collection.root_view.set_material_properties(fused_materials)
    raw_materials = wp.to_torch(collection.root_view.get_attribute(TT.RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION))
    torch.testing.assert_close(raw_materials.reshape(3, 2, 3).transpose(0, 1), materials)


@pytest.mark.parametrize("scene", _CUDA_SCENES, indirect=True)
def test_wrench_reaches_only_the_selected_collection_body(scene: _RigidScene) -> None:
    """Deliver an external force through the fused body-major binding to the selected body only, then reset it.

    Environment 1, body 1 has different flat indices in body-major and environment-major layouts.
    """
    collection, sim, device = scene.wrenched, scene.sim, scene.device
    velocity_before = collection.data.body_com_vel_w.torch.clone()
    collection.permanent_wrench_composer.set_forces_and_torques_index(
        forces=torch.tensor([[[20.0, 0.0, 0.0]]], device=device),
        torques=torch.zeros((1, 1, 3), device=device),
        env_ids=torch.tensor([1], dtype=torch.int32, device=device),
        body_ids=torch.tensor([1], dtype=torch.int32, device=device),
    )
    collection.write_data_to_sim()
    sim.step()
    collection.update(sim.cfg.dt)

    velocity = collection.data.body_com_vel_w.torch
    assert velocity[1, 1, 0] > velocity_before[1, 1, 0] + 1e-3
    unselected = torch.ones((_NUM_ENVS, _NUM_BODIES), dtype=torch.bool, device=device)
    unselected[1, 1] = False
    torch.testing.assert_close(velocity[unselected], velocity_before[unselected], atol=1e-6, rtol=0.0)

    # Reset clears both wrench composers.
    ones = torch.ones((_NUM_ENVS, _NUM_BODIES, 3), device=device)
    collection.instantaneous_wrench_composer.add_forces_and_torques_index(forces=ones, torques=ones)
    collection.reset()
    for composer in (collection.instantaneous_wrench_composer, collection.permanent_wrench_composer):
        assert not composer.active
        assert torch.count_nonzero(composer.composed_force.torch) == 0
        assert torch.count_nonzero(composer.composed_torque.torch) == 0


@pytest.mark.parametrize("scene", test_devices(), indirect=True)
def test_collection_masked_writes_write_only_the_selected_bodies(scene: _RigidScene) -> None:
    """A masked pose or velocity write of a collection writes the selected (environment, body) entries and leaves every
    other body as it was, the unselected bodies of a selected environment included. On CUDA, a second write from new
    values and masks in the same buffers replays the captured session write. A mask shorter than the environment or
    body count is refused, whatever the data's shape."""
    collection, device = scene.fused, scene.device
    view = collection.root_view
    env_mask = wp.zeros(_NUM_ENVS, dtype=wp.bool, device=device)
    body_mask = wp.zeros(_NUM_BODIES, dtype=wp.bool, device=device)
    writes = (
        (TT.LINK_POSE, 7, wp.transformf, "write_body_link_pose_to_sim_mask", "body_poses"),
        (TT.LINK_VELOCITY, 6, wp.spatial_vectorf, "write_body_com_velocity_to_sim_mask", "body_velocities"),
    )
    for tensor_type, lanes, dtype, writer, argument in writes:
        for case, (envs, bodies) in enumerate(
            (([False, True], [True, False, True]), ([True, False], [False, True, True]))
        ):
            wp.copy(env_mask, wp.array(envs, dtype=wp.bool, device=device))
            wp.copy(body_mask, wp.array(bodies, dtype=wp.bool, device=device))
            # The fused binding is body-major; the public data is environment-major.
            before = wp.to_torch(binding_values(view, tensor_type)).reshape(_NUM_BODIES, _NUM_ENVS, lanes)
            before = before.transpose(0, 1).to(device)
            values = before.clone()
            values[..., :3] += 0.1 * (case + 1)
            selected = torch.tensor(envs, device=device)[:, None] & torch.tensor(bodies, device=device)[None, :]
            expected = torch.where(selected[..., None], values, before)
            replay = device in _CUDA and case == 1
            with writes_replay_only(view, tensor_type) if replay else contextlib.nullcontext():
                getattr(collection, writer)(
                    **{argument: wp.from_torch(values.contiguous(), dtype=dtype)},
                    env_mask=env_mask,
                    body_mask=body_mask,
                )
            wp.synchronize_device(device)  # the binding read below does not wait for the caller's stream
            after = wp.to_torch(binding_values(view, tensor_type)).reshape(_NUM_BODIES, _NUM_ENVS, lanes)
            torch.testing.assert_close(after.transpose(0, 1).to(device), expected, msg=f"{writer}, case {case}")
    # A short mask, with full or equally short data, is refused before it leaves stale view-mask rows.
    for rows in (_NUM_ENVS, _NUM_ENVS - 1):
        with pytest.raises(ValueError, match="one entry per environment"):
            collection.write_body_link_pose_to_sim_mask(
                body_poses=wp.zeros((rows, _NUM_BODIES), dtype=wp.transformf, device=device),
                env_mask=wp.array([True] * (_NUM_ENVS - 1), dtype=wp.bool, device=device),
            )
    with pytest.raises(ValueError, match="one entry per body"):
        collection.write_body_link_pose_to_sim_mask(
            body_poses=wp.zeros((_NUM_ENVS, _NUM_BODIES - 1), dtype=wp.transformf, device=device),
            body_mask=wp.array([True] * (_NUM_BODIES - 1), dtype=wp.bool, device=device),
        )


@pytest.mark.parametrize("scene", _CUDA_SCENES, indirect=True)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "OVPhysX RigidObjectCollection partial body pose writes push whole environment rows from a pose buffer "
        "that is not refreshed first, so unselected bodies of a selected environment are rewound to stale poses."
    ),
)
def test_partial_body_pose_write_preserves_unselected_bodies_after_steps(scene: _RigidScene) -> None:
    """A partial (environment, body) pose write must not rewind the unselected bodies of that environment."""
    collection, sim, device = scene.stepped, scene.sim, scene.device

    def read_backend_poses() -> torch.Tensor:
        raw = wp.to_torch(collection.root_view.get_attribute(TT.RIGID_BODY_POSE))
        return raw.reshape(_NUM_BODIES, _NUM_ENVS, 7).transpose(0, 1).to(device)

    # Read the public poses once, then let a force move every body for a few steps.
    collection.data.body_link_pose_w
    collection.permanent_wrench_composer.set_forces_and_torques_index(
        forces=torch.tensor([10.0, 0.0, 0.0], device=device).repeat(_NUM_ENVS, _NUM_BODIES, 1),
        torques=torch.zeros((_NUM_ENVS, _NUM_BODIES, 3), device=device),
    )
    for _ in range(5):
        collection.write_data_to_sim()
        sim.step()
        collection.update(sim.cfg.dt)
    collection.reset()

    expected = read_backend_poses().clone()
    body_pose = expected[1:, 1:2].clone()
    body_pose[..., 2] += 0.5
    expected[1, 1] = body_pose[0, 0]
    collection.write_body_link_pose_to_sim_index(
        body_poses=body_pose,
        env_ids=torch.tensor([1], dtype=torch.int32, device=device),
        body_ids=torch.tensor([1], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(read_backend_poses(), expected)
