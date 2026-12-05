# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Behavioral tests for the dexterous Lift tasks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import warp as wp
from isaaclab_newton.physics.coupling import CouplerProxyCfg

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.assets import Asset
from isaaclab.cloner import make_clone_plan
from isaaclab.managers import CommandTerm, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import MeshCapsuleCfg, MeshCuboidCfg, MultiAssetSpawnerCfg, use_stage
from isaaclab.utils import validate
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.core.lift import mdp
from isaaclab_tasks.core.lift.config.franka.franka_env_cfg import FrankaLiftEnvCfg
from isaaclab_tasks.core.lift.config.franka_soft.franka_soft_env_cfg import FrankaSoftCameraEnvCfg, FrankaSoftEnvCfg
from isaaclab_tasks.core.lift.mdp.commands import pose_commands
from isaaclab_tasks.core.lift.mdp.commands.pose_commands import (
    CableUniformPoseCommand,
    DeformableUniformPoseCommand,
    ObjectUniformPoseCommand,
)
from isaaclab_tasks.core.lift.mdp.utils import collect_collision_meshes
from isaaclab_tasks.utils.hydra import resolve_presets, resolve_task_config


class _MarkerSpy:
    def __init__(self, _cfg=None):
        self.calls: list[tuple[tuple, dict]] = []

    def set_visibility(self, _visible: bool) -> None:
        pass

    def visualize(self, *args, **kwargs) -> None:
        self.calls.append((args, kwargs))


class _FakeScene(dict):
    def __init__(self, environment_ids: torch.Tensor, **assets):
        super().__init__(assets)
        self._ALL_INDICES = environment_ids
        self.env_origins = torch.zeros((len(environment_ids), 3))


@pytest.mark.kitless
@pytest.mark.parametrize(
    ("env_cfg_cls", "selected_presets", "expected_physics"),
    [
        (FrankaSoftEnvCfg, (), "mujoco"),
        (FrankaSoftEnvCfg, ("newton_mjwarp_vbd_proxy",), "mujoco"),
        (FrankaSoftEnvCfg, ("isaacsim_physx",), "physx"),
        (FrankaSoftEnvCfg, ("physx",), "physx"),
        (FrankaSoftCameraEnvCfg, (), "mujoco"),
    ],
)
def test_franka_soft_robot_physics_variant_matches_backend(
    env_cfg_cls: type[FrankaSoftEnvCfg], selected_presets: tuple[str, ...], expected_physics: str
) -> None:
    """The Franka payload matches the backend, and Newton tasks use generic proxy coupling."""
    cfg = resolve_presets(env_cfg_cls(), selected=selected_presets)

    assert cfg.scene.robot.spawn.variants == {"Physics": expected_physics, "Colliders": "primitives"}
    if expected_physics == "mujoco":
        assert isinstance(cfg.sim.physics.solver_cfg, CouplerProxyCfg)


def test_rigid_lift_motion_regularization_follows_success_driven_adr() -> None:
    """Franka motion penalties should grow with success, not elapsed steps."""
    cfg = FrankaLiftEnvCfg()
    curriculum = cfg.curriculum
    assert curriculum.adr.func is mdp.DifficultyScheduler
    difficulty = SimpleNamespace(difficulty_frac=0.0)
    env = SimpleNamespace(
        curriculum_manager=SimpleNamespace(cfg=SimpleNamespace(adr=SimpleNamespace(func=difficulty))),
    )

    for term_name in ("action_rate", "joint_vel"):
        assert getattr(cfg.rewards, term_name).weight == pytest.approx(-1e-4)
        term = getattr(curriculum, term_name)
        params = term.params["modify_params"]
        for fraction, expected in (
            (-1.0, -1e-4),
            (0.0, -1e-4),
            (0.02, -0.002098),
            (0.5, -0.05005),
            (1.0, -0.1),
            (2.0, -0.1),
        ):
            difficulty.difficulty_frac = fraction
            weight = term.params["modify_fn"](env, torch.arange(2), -1e-4, **params)
            assert weight == pytest.approx(expected)


def test_abnormal_robot_state_ignores_nominal_velocity_excursions() -> None:
    """The instability guard should leave policy exploration below twice the solver limit intact."""
    robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_vel=SimpleNamespace(torch=torch.tensor([[15.0, 100.0], [20.0, 100.0], [20.1, 0.0]])),
            joint_vel_limits=SimpleNamespace(torch=torch.full((3, 2), 10.0)),
        )
    )
    env = SimpleNamespace(scene={"robot": robot})
    arm_only = SimpleNamespace(name="robot", joint_ids=[0])

    assert mdp.abnormal_robot_state(env, arm_only).tolist() == [False, False, True]


def test_lift_bounds_terminate_nonfinite_object_states() -> None:
    """A NaN pose or velocity must not survive the workspace comparison."""
    position = torch.zeros((5, 3))
    orientation = torch.zeros((5, 4))
    velocity = torch.zeros((5, 6))
    position[1, 0] = float("nan")
    orientation[2, 3] = float("nan")
    velocity[3, 0] = float("inf")
    position[4, 0] = 2.0
    object_asset = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=position),
            root_quat_w=SimpleNamespace(torch=orientation),
            root_vel_w=SimpleNamespace(torch=velocity),
        )
    )
    env = SimpleNamespace(scene=_FakeScene(torch.arange(5), object=object_asset))
    term = mdp.out_of_bound(SimpleNamespace(params={"asset_cfg": SceneEntityCfg("object")}), env)

    assert term(env, in_bound_range={axis: (-1.0, 1.0) for axis in ("x", "y", "z")}).tolist() == [
        False,
        True,
        True,
        True,
        True,
    ]


def test_franka_lift_physx_runtimes_share_the_same_mdp() -> None:
    """Isaac Sim PhysX and OvPhysX should differ only in runtime configuration."""
    isaacsim_cfg = resolve_presets(FrankaLiftEnvCfg(), selected=("isaacsim_physx",))
    ovphysx_cfg = resolve_presets(FrankaLiftEnvCfg(), selected=("ovphysx",))
    assert isaacsim_cfg.sim.physics.enable_external_forces_every_iteration
    assert ovphysx_cfg.sim.physics.enable_external_forces_every_iteration
    isaacsim = isaacsim_cfg.to_dict()
    ovphysx = ovphysx_cfg.to_dict()

    for section in ("scene", "observations", "actions", "commands", "rewards", "terminations", "events", "curriculum"):
        assert ovphysx[section] == isaacsim[section], section


def test_franka_lift_retains_aligned_pregrasp_resets() -> None:
    """The aligned Lift reset must run after the generic finger-width reset."""
    lift = FrankaLiftEnvCfg()

    lift_reset = lift.events.conditional_reset.params
    lift_reset_terms = list(lift_reset["terms"])
    assert lift_reset_terms.index("reset_object_to_target") > lift_reset_terms.index("reset_gripper_width")

    lift_target_reset = lift_reset["terms"]["reset_object_to_target"]
    assert lift_target_reset.func is mdp.reset_to_grasp
    assert lift_target_reset.params["probability"] == pytest.approx(0.75)
    assert len(lift_target_reset.params["grasp_configs"]) == 8
    assert lift.terminations.abnormal_robot.func is mdp.abnormal_robot_state
    assert lift.terminations.abnormal_robot.params["asset_cfg"].joint_names == "panda_joint.*"
    assert lift_reset["valid_criteria"]["robot_table_clearance"].body_names == [
        "panda_link[1-7]",
        "panda_hand",
        ".*finger",
    ]
    assert lift_reset["max_prefill_iters"] > 0

    lift.play_mode()
    assert lift.events.conditional_reset.params["terms"]["reset_object_to_target"].params[
        "probability"
    ] == pytest.approx(0.75)


@pytest.mark.parametrize("object_sensor", [False, True])
def test_franka_lift_pregrasp_resolves_object_variants_from_clone_topology(object_sensor: bool) -> None:
    """The pre-grasp term must map heterogeneous object prototypes onto environment IDs.

    A contact sensor declared on the object prim shares its path but spawns no geometry, so it must not
    be taken for an object variant.
    """
    object_path = "/World/envs/env_.*/Object"
    cube = MeshCuboidCfg(size=(0.05, 0.05, 0.05))
    capsule = MeshCapsuleCfg(radius=0.01, height=0.2)
    object_cfg = SimpleNamespace(prim_path=object_path)
    object_prototypes = [
        SimpleNamespace(prim_path=object_path, spawn=MultiAssetSpawnerCfg(assets_cfg=[shape]))
        for shape in (capsule, cube)
    ]
    robot_cfg = SimpleNamespace(prim_path="/World/envs/env_.*/Robot")
    sensor_cfgs = (ContactSensorCfg(prim_path=object_path),) if object_sensor else ()
    sensor_ids = (3,) if object_sensor else ()
    plan = make_clone_plan(
        (*object_prototypes, robot_cfg, *sensor_cfgs),
        ((0, 2, *sensor_ids), (1, 2, *sensor_ids)),
        4,
    )
    robot = SimpleNamespace(
        find_joints=lambda _: ([0, 1], []),
        data=SimpleNamespace(
            body_pos_w=SimpleNamespace(torch=torch.zeros((4, 1, 3))),
            body_quat_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]] * 4)),
        ),
        write_joint_position_to_sim_index=Mock(),
        write_joint_velocity_to_sim_index=Mock(),
        set_joint_position_target_index=Mock(),
    )
    object_asset = SimpleNamespace(
        device="cpu", write_root_pose_to_sim_index=Mock(), write_root_velocity_to_sim_index=Mock()
    )
    scene = _FakeScene(torch.arange(4), robot=robot, object=object_asset)
    scene.clone_plan = plan
    env = SimpleNamespace(
        cfg=SimpleNamespace(scene=SimpleNamespace(object=object_cfg)),
        scene=scene,
        device="cpu",
        num_envs=4,
    )
    cfg = SimpleNamespace(
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "gripper_cfg": SceneEntityCfg("robot", joint_names="panda_finger_joint.*"),
            "target_cfg": SimpleNamespace(name="robot", body_ids=[0]),
            "pose_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z")},
            "probability": 1.0,
            "grasp_configs": [
                (cube, 0.026, (0.0, 0.0, 0.0, 1.0)),
                (capsule, 0.011, (0.0, 0.7071068, 0.0, 0.7071068)),
            ],
        }
    )

    term = mdp.reset_to_grasp(cfg, env)
    term(env, torch.arange(4), **cfg.params)

    torch.testing.assert_close(
        robot.write_joint_position_to_sim_index.call_args.kwargs["position"],
        torch.tensor([[0.011, 0.011], [0.011, 0.011], [0.026, 0.026], [0.026, 0.026]]),
    )
    root_pose = object_asset.write_root_pose_to_sim_index.call_args.kwargs["root_pose"]
    torch.testing.assert_close(root_pose[:, :3], torch.zeros((4, 3)))
    torch.testing.assert_close(
        root_pose[:, 3:],
        torch.tensor([[0.0, 0.7071068, 0.0, 0.7071068]] * 2 + [[0.0, 0.0, 0.0, 1.0]] * 2),
    )

    for selector in ([3, 0], slice(1, 3)):
        term(env, selector, **cfg.params)
        torch.testing.assert_close(
            object_asset.write_root_pose_to_sim_index.call_args.kwargs["env_ids"], torch.arange(4)[selector]
        )

    cfg.params["grasp_configs"] = cfg.params["grasp_configs"][:1]
    with pytest.raises(ValueError, match="no configured pre-grasp"):
        mdp.reset_to_grasp(cfg, env)


def test_reset_clearance_ignores_disabled_collision_geometry() -> None:
    """Disabled colliders and visual-only geometry must not reject reset candidates."""
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Object", "Xform")
    for name, enabled in (("default_enabled", None), ("explicit_enabled", True), ("disabled", False)):
        prim = UsdGeom.Cube.Define(stage, f"/Object/{name}").GetPrim()
        collision = UsdPhysics.CollisionAPI.Apply(prim)
        if enabled is not None:
            collision.CreateCollisionEnabledAttr(enabled)
    UsdGeom.Cube.Define(stage, "/Object/visual_only")

    with use_stage(stage):
        meshes = collect_collision_meshes(root, lambda prim: (prim.GetName(), root))

    assert set(meshes) == {"default_enabled", "explicit_enabled"}


def _make_vision_camera(data_type: str, images: torch.Tensor) -> tuple[mdp.vision_camera, SimpleNamespace]:
    """Build a ``vision_camera`` term around a fake single-data-type camera sensor."""
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(data_types=[data_type]),
        data=SimpleNamespace(output={data_type: ProxyArray(wp.from_torch(images))}),
    )
    env = SimpleNamespace(num_envs=images.shape[0], device="cpu", scene=SimpleNamespace(sensors={"camera": sensor}))
    cfg = ObservationTermCfg(func=mdp.vision_camera, params={"sensor_cfg": SceneEntityCfg("camera")})
    return mdp.vision_camera(cfg, env), env


def test_legacy_camera_normalization_is_stationary() -> None:
    """RGB and depth normalization must map fixed inputs to fixed outputs, independent of per-frame statistics."""
    rgb = torch.tensor([0.0, 127.5, 255.0]).view(1, 1, 1, 3)
    depth = torch.tensor([0.0, 2.0]).view(1, 1, 2, 1)
    rgb_term, rgb_env = _make_vision_camera("rgb", rgb)
    depth_term, depth_env = _make_vision_camera("depth", depth)

    rgb_obs = rgb_term(rgb_env, sensor_cfg=None)
    depth_obs = depth_term(depth_env, sensor_cfg=None)

    # channel-first output with the value range mapped to [-0.5, 0.5)
    assert rgb_obs.shape == (1, 3, 1, 1)
    assert torch.allclose(rgb_obs.flatten(), torch.tensor([-0.5, 0.0, 0.5]))
    assert depth_obs.shape == (1, 1, 1, 2)
    assert torch.allclose(depth_obs.flatten(), torch.tanh(torch.tensor([0.0, 2.0]) / 2) - 0.5)


@pytest.mark.parametrize("data_type", ["rgb", "depth", "albedo", "semantic_segmentation"])
def test_camera_normalization_is_stationary(data_type: str) -> None:
    """Configured camera terms keep raw images, and the policy applies stationary normalization."""
    from isaaclab_tasks.core.lift.config.kuka_allegro.agents.models import CameraImageNormalizer
    from isaaclab_tasks.core.lift.config.kuka_allegro.kuka_allegro_camera_env_cfg import KukaAllegroLiftCameraEnvCfg

    cfg = resolve_presets(KukaAllegroLiftCameraEnvCfg(), {"duo_camera", f"{data_type}128"})
    cfg.validate()
    if data_type == "depth":
        images = torch.tensor([0.0, 2.0, float("nan")]).view(1, 1, 3, 1)
        expected = torch.tanh(torch.tensor([0.0, 1.0, 20.0])) - 0.5
    else:
        images = torch.tensor([0, 51, 255, 255], dtype=torch.uint8).view(1, 1, 1, 4)
        if data_type == "rgb":
            images = images[..., :3]
        expected = torch.tensor([-0.5, -0.3, 0.5, 0.5])
        if data_type != "semantic_segmentation":
            expected = expected[:3]
    sensor = SimpleNamespace(data=SimpleNamespace(output={data_type: ProxyArray(wp.from_torch(images))}))
    env = SimpleNamespace(
        num_envs=1, device="cpu", scene=SimpleNamespace(sensors={"base_camera": sensor, "wrist_camera": sensor})
    )
    for term_cfg in (cfg.observations.base_image.object_observation_b, cfg.observations.wrist_image.wrist_observation):
        term = term_cfg.func(term_cfg, env)
        raw = term(env, **term_cfg.params)
        assert raw.dtype == images.dtype
        assert raw.shape == (1, 1, 1, 3) if data_type == "depth" else raw.shape == (1, len(expected), 1, 1)
        output = CameraImageNormalizer(raw.dtype == torch.uint8)(raw)
        torch.testing.assert_close(output.flatten(), expected)


def _make_pose_command(
    monkeypatch: pytest.MonkeyPatch, num_envs: int, success_asset: object
) -> tuple[ObjectUniformPoseCommand, torch.Tensor, list[torch.Tensor]]:
    """Build a pose command around fake assets and spies; returns it, the root positions, and material colors."""
    environment_ids = torch.arange(num_envs)
    identity_quat = torch.zeros((num_envs, 4))
    identity_quat[:, 3] = 1.0
    root_pos_w = torch.zeros((num_envs, 3))
    root_pose_w = torch.cat((root_pos_w, identity_quat), dim=-1)

    robot = SimpleNamespace(
        is_initialized=True,
        backend_body_names=["base"],
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos_w),
            root_quat_w=SimpleNamespace(torch=identity_quat),
        ),
    )
    object_asset = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos_w),
            root_quat_w=SimpleNamespace(torch=identity_quat),
            root_link_pose_w=SimpleNamespace(torch=root_pose_w),
        )
    )
    material = SimpleNamespace(is_per_env=True)
    scene = _FakeScene(environment_ids, robot=robot, object=object_asset, table=success_asset, table_material=material)
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=scene)
    cfg = SimpleNamespace(
        asset_name="robot",
        object_name="object",
        success_vis_asset_name="table",
        success_visualizer_cfg=object(),
        success_vis_material_name="table_material",
        success_vis_colors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        goal_pose_visualizer_cfg=object(),
        curr_pose_visualizer_cfg=object(),
        position_only=True,
        cmd_kind=None,
        element_names=None,
        axes=None,
    )

    def _initialize_command_term(command, command_cfg, command_env) -> None:
        command.cfg = command_cfg
        command._env = command_env
        command.metrics = {}

    colors: list[torch.Tensor] = []
    monkeypatch.setattr(CommandTerm, "__init__", _initialize_command_term)
    monkeypatch.setattr(pose_commands, "VisualizationMarkers", _MarkerSpy)
    monkeypatch.setattr(
        pose_commands.VisualMaterial, "write_channels", lambda _, channels: colors.append(channels["color"])
    )
    return ObjectUniformPoseCommand(cfg, env), root_pos_w, colors


@pytest.mark.parametrize("static", [False, True])
def test_lift_pose_markers_forward_environment_ids(monkeypatch: pytest.MonkeyPatch, static: bool) -> None:
    """Every lift pose, goal, and success marker should retain its environment ownership."""
    num_envs = 3
    environment_ids = torch.arange(num_envs)
    success_asset = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.zeros((num_envs, 3)))))
    if static:
        success_asset = object.__new__(Asset)
        success_asset.cfg = SimpleNamespace(init_state=SimpleNamespace(pos=(0.5, 0.0, 0.0)))
    command, root_pos_w, colors = _make_pose_command(monkeypatch, num_envs, success_asset)
    command._set_debug_vis_impl(True)
    command._debug_vis_callback(None)
    command.cfg.position_only = False
    command._debug_vis_callback(None)
    # Discard construction-time placement, as happens before a backend is active.
    command.success_visualizer.calls.clear()
    command.cfg.position_only = True
    command.pose_command_b[:, 0] = torch.tensor([1.0, 0.0, 1.0])
    command._update_metrics()
    assert torch.equal(command.success_visualizer.calls[0][1]["marker_indices"], torch.tensor([0, 1, 0]))
    failure, success = command.cfg.success_vis_colors
    torch.testing.assert_close(colors[-1], torch.tensor([[failure, success, failure]]))
    DeformableUniformPoseCommand._update_metrics(command)
    command._segment_position_w = lambda: root_pos_w
    CableUniformPoseCommand._update_metrics(command)
    CableUniformPoseCommand._debug_vis_callback(command, None)

    expected_call_counts = {
        command.success_visualizer: 3,
        command.goal_visualizer: 3,
        command.curr_visualizer: 3,
    }
    for visualizer, expected_count in expected_call_counts.items():
        assert len(visualizer.calls) == expected_count
        for _, kwargs in visualizer.calls:
            assert torch.equal(kwargs["environment_ids"], environment_ids)
    if static:
        for args, _ in command.success_visualizer.calls:
            torch.testing.assert_close(args[0], torch.tensor([[0.5, 0.0, 0.0]] * num_envs))


def test_lift_contact_terms_match_per_sensor_reference() -> None:
    """Contact gating and counting from stacked sensor forces match a per-sensor evaluation."""
    num_envs, threshold = 3, 1.0
    names = ["thumb", "index", "middle"]
    # The rows cover a finger without thumb, thumb with finger, and thumb alone.
    magnitudes = {"thumb": [0.0, 2.0, 2.0], "index": [2.0, 0.0, 0.0], "middle": [0.0, 2.0, 0.0]}
    forces = {
        name: torch.tensor([[value, 0.0, 0.0] for value in values]).reshape(num_envs, 1, 1, 3)
        for name, values in magnitudes.items()
    }
    sensors = {
        name: SimpleNamespace(data=SimpleNamespace(normal_force_matrix_w=ProxyArray(wp.from_torch(force))))
        for name, force in forces.items()
    }
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=SimpleNamespace(sensors=sensors))
    assert torch.equal(mdp.contacts(env, threshold, "thumb", names[1:]), torch.tensor([False, True, False]))
    torch.testing.assert_close(mdp.contact_count(env, threshold, names), torch.tensor([1 / 3, 2 / 3, 1 / 3]))
    assert not mdp.contacts(env, threshold, "thumb", []).any()


@pytest.mark.kitless
def test_so101_lift_play_configuration_requires_both_jaw_contacts() -> None:
    """The registered play configuration must require contact on both sides of the grasp."""
    cfg, agent = resolve_task_config(
        "Isaac-Lift-SO101",
        "rsl_rl_cfg_entry_point",
        play_mode=True,
        overrides=("physics=newton_mjwarp",),
    )
    validate(cfg)
    validate(agent)
    for groups in agent.obs_groups.values():
        assert set(groups) <= vars(cfg.observations).keys()

    # At the goal, static-jaw-only and moving-jaw-only contact must not earn success.
    sensors = {}
    for name, sensor in vars(cfg.scene).items():
        if not isinstance(sensor, ContactSensorCfg):
            continue
        paths = [sensor.prim_path, *(sensor.filter_prim_paths_expr or [])]
        if any(path.endswith("/Robot/gripper") for path in paths):
            magnitudes = [2.0, 0.0, 2.0]
        elif any(path.endswith("/Robot/moving_jaw_so101_v1") for path in paths):
            magnitudes = [0.0, 2.0, 2.0]
        else:
            continue
        forces = torch.tensor([[value, 0.0, 0.0] for value in magnitudes]).reshape(3, 1, 1, 3)
        sensors[name] = SimpleNamespace(data=SimpleNamespace(normal_force_matrix_w=ProxyArray(wp.from_torch(forces))))

    pose = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.zeros((3, 3))),
        root_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3)),
    )
    scene = _FakeScene(torch.arange(3), robot=SimpleNamespace(data=pose), object=SimpleNamespace(data=pose))
    scene.sensors = sensors
    command = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 3)
    env = SimpleNamespace(
        scene=scene,
        device="cpu",
        num_envs=3,
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    success = cfg.rewards.success.func(cfg.rewards.success, env)

    torch.testing.assert_close(success(env, **cfg.rewards.success.params), torch.tensor([0.0, 0.0, 1.0]))


@pytest.mark.kitless
@pytest.mark.parametrize(
    ("backend", "physics_type", "robot_variant"),
    [
        ("newton_mjwarp", "NewtonCfg", "physics"),
        ("newton_steel", "NewtonCfg", "physics"),
        ("newton_kamino", "NewtonCfg", "physics"),
        ("ovphysx", "OvPhysxCfg", "physx"),
    ],
)
def test_so101_lift_exposes_core_physics_backends(backend: str, physics_type: str, robot_variant: str) -> None:
    """Each supported backend selects its solver and the matching SO-101 physics variant."""
    cfg, _ = resolve_task_config("Isaac-Lift-SO101", "rsl_rl_cfg_entry_point", overrides=(f"physics={backend}",))

    assert type(cfg.sim.physics).__name__ == physics_type
    assert cfg.scene.robot.spawn.variants["Physics"] == robot_variant
    if backend.startswith("newton_"):
        solver = {"newton_mjwarp": "MJWarp", "newton_steel": "Steel", "newton_kamino": "Kamino"}[backend]
        assert type(cfg.sim.physics.solver_cfg).__name__.startswith(solver)


@pytest.mark.kitless
def test_so101_lift_starts_from_pregrasps_between_the_jaws() -> None:
    """Most SO-101 object resets are aligned pre-grasps at the jaw grasp center, kept without diversity thinning."""
    cfg, _ = resolve_task_config("Isaac-Lift-SO101", "rsl_rl_cfg_entry_point", overrides=())
    reset = cfg.events.conditional_reset.params
    pregrasp = reset["terms"]["reset_object_to_target"]

    assert list(reset["terms"])[-1] == "reset_object_to_target"
    assert pregrasp.func is mdp.reset_to_grasp
    assert pregrasp.params["probability"] == pytest.approx(0.75)
    assert pregrasp.params["target_cfg"].body_names == "gripper"
    assert pregrasp.params["gripper_cfg"].joint_names == "gripper"
    ((shape, opening, _),) = pregrasp.params["grasp_configs"]
    assert shape == cfg.scene.object.spawn
    assert 0.0 < opening < 0.5
    assert reset["diversity_feature"] is None
    for axis, (low, high) in pregrasp.params["pose_range"].items():
        assert high - low < 0.01, axis


@pytest.mark.kitless
def test_so101_lift_contact_settings_hold_a_pinched_cube() -> None:
    """Each Newton solver uses the contact formulation that holds a cube in the rotating jaw."""
    mjwarp, _ = resolve_task_config("Isaac-Lift-SO101", "rsl_rl_cfg_entry_point", overrides=("physics=newton_mjwarp",))
    steel, _ = resolve_task_config("Isaac-Lift-SO101", "rsl_rl_cfg_entry_point", overrides=("physics=newton_steel",))

    assert mjwarp.sim.physics.solver_cfg.cone == "elliptic"
    assert mjwarp.sim.physics.solver_cfg.impratio == pytest.approx(100.0)
    assert steel.sim.physics.solver_cfg.friction_anchor_beta > 0.0
    gripper = mjwarp.scene.robot.actuators["gripper"]
    assert gripper.joint_names_expr == ["gripper"]
    assert gripper.stiffness == pytest.approx(20.0)


@pytest.mark.kitless
def test_so101_lift_rejects_isaacsim_physx() -> None:
    """Selecting Isaac Sim PhysX fails at configuration time instead of at contact sensor creation."""
    with pytest.raises(ValueError, match="Unknown preset\\(s\\): isaacsim_physx"):
        resolve_task_config("Isaac-Lift-SO101", "rsl_rl_cfg_entry_point", overrides=("physics=isaacsim_physx",))


@pytest.mark.kitless
def test_so101_lift_keeps_tabletop_resets_in_bounds() -> None:
    """The out-of-bound floor stays below the tabletop at every difficulty, where SO-101 resets place the cube."""
    cfg, _ = resolve_task_config("Isaac-Lift-SO101", "rsl_rl_cfg_entry_point", overrides=())
    tabletop_height = 0.255

    assert cfg.curriculum.oob_adr is None
    assert cfg.terminations.object_out_of_bound.params["in_bound_range"]["z"][0] < tabletop_height


@pytest.mark.parametrize("no_contact_scale", [0.1, 1.0])
def test_object_ee_distance_measures_from_body_offsets(no_contact_scale: float) -> None:
    """Body offsets are rotated into the world frame, and the reward is scaled when nothing touches."""
    num_envs = 2
    # The body sits at the origin, rotated 90 degrees about x, so a -z body offset points along +y.
    half = 2.0**-0.5
    robot = SimpleNamespace(
        data=SimpleNamespace(
            body_pos_w=SimpleNamespace(torch=torch.zeros((num_envs, 1, 3))),
            body_quat_w=SimpleNamespace(torch=torch.tensor([[[half, 0.0, 0.0, half]]] * num_envs)),
        )
    )
    # Environment 0 holds the object at the offset point; environment 1 at the unrotated offset.
    obj = SimpleNamespace(
        data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.1, 0.0], [0.0, 0.0, -0.1]])))
    )
    no_contact = SimpleNamespace(
        data=SimpleNamespace(normal_force_matrix_w=ProxyArray(wp.from_torch(torch.zeros((num_envs, 1, 1, 3)))))
    )
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene=_FakeScene(torch.arange(num_envs), robot=robot, object=obj),
    )
    env.scene.sensors = {"thumb": no_contact, "finger": no_contact}
    asset_cfg = SceneEntityCfg("robot")
    asset_cfg.body_ids = [0]

    reward = mdp.object_ee_distance(
        env,
        std=0.1,
        thumb_name="thumb",
        finger_names=["finger"],
        asset_cfg=asset_cfg,
        body_offsets=[(0.0, 0.0, -0.1)],
        no_contact_scale=no_contact_scale,
    )

    # Without contact the kernel is scaled by no_contact_scale; the offset point coincides with the object in env 0.
    expected = no_contact_scale * (1.0 - torch.tanh(torch.tensor([0.0, 2.0**0.5])))
    torch.testing.assert_close(reward, expected)


def test_lift_point_cloud_markers_repeat_environment_ids_per_point() -> None:
    """Flattened point-cloud markers should retain env-major ownership."""
    num_envs = 3
    num_points = 4
    identity_quat = torch.zeros((num_envs, 4))
    identity_quat[:, 3] = 1.0
    root_pos_w = torch.zeros((num_envs, 3))
    points_local = torch.arange(num_envs * num_points * 3, dtype=torch.float32).view(num_envs, num_points, 3)

    term = object.__new__(mdp.object_point_cloud_b)
    term.object = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos_w),
            root_quat_w=SimpleNamespace(torch=identity_quat),
        )
    )
    term.ref_asset = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos_w),
            root_quat_w=SimpleNamespace(torch=identity_quat),
        )
    )
    term.points_local = points_local
    term.points_w = torch.zeros_like(points_local)
    term.visualizer = _MarkerSpy()
    term._marker_env_ids = torch.arange(num_envs).repeat_interleave(num_points)
    env = SimpleNamespace(num_envs=num_envs)

    points_b = term(env, num_points=num_points, visualize=True)

    # identity poses: the points in the reference frame are the local points
    assert torch.allclose(points_b, points_local)
    assert len(term.visualizer.calls) == 1
    _, kwargs = term.visualizer.calls[0]
    assert torch.equal(kwargs["translations"], term.points_w.view(-1, 3))
    assert torch.equal(kwargs["environment_ids"], torch.arange(num_envs).repeat_interleave(num_points))
