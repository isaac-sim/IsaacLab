# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from typing import Literal, cast

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonOptixRendererCfg, NewtonWarpRendererCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXLidarCfg
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_tasks.utils import PresetCfg, preset
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

BenchmarkMode = Literal["render", "physics_render"]
"""Animation mode used by the render benchmark.

``"render"`` writes analytic joint poses after physics and requires ``scene.lazy_sensor_update=True``.
Isaac RTX direct posing also requires no Kit app-pumping visualizer (for example, omit ``--visualizer``).
``"physics_render"`` sends actuator targets before physics and renders the resulting state.
Both modes still step physics; the renderer sweep reports physics and rendering timings separately.
"""

BENCHMARK_MODES: tuple[BenchmarkMode, ...] = ("render", "physics_render")
"""Explicit animation modes; ``None`` disables benchmark animation and scope profiling."""


def _read_benchmark_mode() -> BenchmarkMode | None:
    """Read the default benchmark mode from ``BENCHMARK_MODE``, rejecting unknown values.

    Returns:
        The configured mode, or ``None`` when the variable is unset.

    Raises:
        ValueError: If ``BENCHMARK_MODE`` is set to a value outside :data:`BENCHMARK_MODES`.
    """
    mode = os.getenv("BENCHMARK_MODE")
    if mode is not None and mode not in BENCHMARK_MODES:
        raise ValueError(f"Unknown BENCHMARK_MODE '{mode}'. Expected one of {list(BENCHMARK_MODES)}.")
    return cast(BenchmarkMode | None, mode)


BENCHMARK_MODE: BenchmarkMode | None = _read_benchmark_mode()
"""Default :attr:`RenderBenchmarkFrankaCabinetEnvCfg.benchmark_mode`, read once at import."""


@configclass
class RenderBenchmarkPhysicsCfg(PresetCfg):
    """Physics backend presets.

    Pick via ``physics=newton_mjwarp`` (default) or ``physics=ovphysx``.
    The BVH constructors are read from the environment so ``benchmark_renderer.py`` can sweep
    them without a separate preset per combination.
    """

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(solver="newton", integrator="implicitfast", njmax=200, nconmax=70),
        num_substeps=2,
        bvh_constructor_geometry=os.getenv("NEWTON_BVH_GEOMETRY", "cubql"),
        bvh_constructor_gaussian=os.getenv("NEWTON_BVH_GAUSSIAN", "cubql"),
        bvh_constructor_scene=os.getenv("NEWTON_BVH_SCENE", "sah"),
        use_cuda_graph=os.getenv("NEWTON_USE_CUDA_GRAPH", "0") == "1",
    )
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: OvPhysxCfg = ovphysx
    default = newton_mjwarp


@configclass
class RenderBenchmarkTiledCameraCfg(PresetCfg):
    """Render-target presets — pick via ``presets=rgb`` (default), ``presets=depth``, and so on."""

    @configclass
    class BaseRenderBenchmarkCameraCfg(CameraCfg):
        """Front view of the workspace, pitch-only (no yaw, no roll).

        The camera sits on the drawer-facing ``+X`` side of the cabinet, elevated and pitched
        ~34.5 deg down so the workspace reads as a slight bird's-eye. ``rot`` is ``(qx, qy, qz, qw)``
        in ``convention="world"`` (``+X`` camera-forward): with ``qw=0`` and only ``qx``/``qz`` set it
        is a 180 deg rotation about the ``(-X, 0, +Z)`` axis, aiming the camera at ``(0.4, 0, 0.4)``.
        """

        prim_path: str = "{ENV_REGEX_NS}/Camera"
        offset: CameraCfg.OffsetCfg = CameraCfg.OffsetCfg(
            pos=(2.0, 0.0, 1.5), rot=(-0.296, 0.0, 0.955, 0.0), convention="world"
        )
        data_types: list[str] = []
        spawn: sim_utils.PinholeCameraCfg = sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 50.0)
        )
        width: int = int(os.getenv("BENCHMARK_RENDER_RESOLUTION", "256"))
        height: int = int(os.getenv("BENCHMARK_RENDER_RESOLUTION", "256"))
        renderer_cfg: MultiBackendRendererCfg = MultiBackendRendererCfg(
            newton_warp=NewtonWarpRendererCfg(enable_shadows=True),
            newton_optix=NewtonOptixRendererCfg(enable_shadows=True),
        )

    default = BaseRenderBenchmarkCameraCfg(data_types=["rgb"])
    rgb = default
    albedo = BaseRenderBenchmarkCameraCfg(data_types=["albedo"])
    depth = BaseRenderBenchmarkCameraCfg(data_types=["depth"])
    simple_shading_constant_diffuse = BaseRenderBenchmarkCameraCfg(data_types=["simple_shading_constant_diffuse"])
    simple_shading_diffuse_mdl = BaseRenderBenchmarkCameraCfg(data_types=["simple_shading_diffuse_mdl"])
    simple_shading_full_mdl = BaseRenderBenchmarkCameraCfg(data_types=["simple_shading_full_mdl"])


def _rotary_lidar_cfg() -> OVRTXLidarCfg:
    """Return a 16-channel spinning lidar at 10 Hz, mounted beside the workspace at arm height.

    The channels span -15 to 15 degrees of elevation in 2 degree steps and fire 2304 ns apart in each tick.
    The scan steps the full circle in 1 degree ticks, so one scan holds 5760 rays per environment. Rays fire
    across the whole 0.1 s scan (``instant_lidar=False``), as on a real spinning lidar.

    A lidar prim looks along its local ``-Z`` axis with ``+Y`` up, like a USD camera. The mount maps ``+Y`` to
    world ``+Z``, so the scan sweeps the horizon.
    """
    elevation_deg = [-15.0 + 2.0 * index for index in range(16)]
    return OVRTXLidarCfg(
        prim_path="{ENV_REGEX_NS}/Lidar",
        offset=OVRTXLidarCfg.OffsetCfg(pos=(2.0, 0.0, 0.6), rot=(0.5, -0.5, -0.5, 0.5)),
        scan_type="rotary",
        rot_pattern_firing_res_deg=1.0,
        azimuth_deg=[0.0] * len(elevation_deg),
        elevation_deg=elevation_deg,
        fire_time_ns=[index * 2304 for index in range(len(elevation_deg))],
        channel_id=[index + 1 for index in range(len(elevation_deg))],
        max_returns=1,
        far_range_m=20.0,
    )


def _solid_state_lidar_cfg() -> OVRTXLidarCfg:
    """Return a solid-state lidar on the camera's mount, aimed at the robot and cabinet.

    The pattern is an 81 x 25 grid at 1 degree: azimuth -40 to 40 degrees, elevation -12 to 12 degrees, so one scan
    holds 2025 rays per environment. Every ray fires at once (``instant_lidar=True``), so each capture publishes a
    complete scan.

    The mount is the camera's ``world`` rotation converted to the lidar's camera-style axes, so both sensors see the
    same view.
    """
    azimuths = [-40.0 + index for index in range(81)]
    elevations = [-12.0 + index for index in range(25)]
    azimuth_deg = [azimuth for _elevation in elevations for azimuth in azimuths]
    elevation_deg = [elevation for elevation in elevations for _azimuth in azimuths]
    return OVRTXLidarCfg(
        prim_path="{ENV_REGEX_NS}/Lidar",
        offset=OVRTXLidarCfg.OffsetCfg(pos=(2.0, 0.0, 1.5), rot=(0.3296, 0.3296, 0.6256, 0.6256)),
        scan_type="solidState",
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        fire_time_ns=[index * 1000 for index in range(len(azimuth_deg))],
        channel_id=[index + 1 for index in range(len(azimuth_deg))],
        max_returns=1,
        far_range_m=20.0,
        instant_lidar=True,
    )


@configclass
class RenderBenchmarkLidarCfg(PresetCfg):
    """Lidar presets. The default scene has no lidar.

    Add one via ``presets=lidar_rotary`` or ``presets=lidar_solid_state``. Each lidar uses its own OVRTX renderer
    configuration (``motion_bvh="auto"``), so it renders on a separate engine from the cameras unless a camera uses
    an equal renderer configuration.
    """

    default: OVRTXLidarCfg | None = None
    lidar_rotary: OVRTXLidarCfg = _rotary_lidar_cfg()
    lidar_solid_state: OVRTXLidarCfg = _solid_state_lidar_cfg()


@configclass
class RenderBenchmarkSceneCfg(InteractiveSceneCfg):
    """Franka, cabinet, ground, camera, optional lidar, and lighting for renderer benchmarking."""

    # Use a simulation mesh that both renderers see, sized to tile the default environments without overlap.
    ground: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.CuboidCfg(
            size=(3.0, 3.0, 0.1),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5), metallic=0.0),
            rigid_props=[
                sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                PhysxRigidBodyCfg(disable_gravity=True),
            ],
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    robot: ArticulationCfg = replace(
        FRANKA_PANDA_HIGH_PD_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(FRANKA_PANDA_HIGH_PD_CFG.init_state, pos=(1.0, 0.0, 0.0), rot=(0.0, 0.0, 1.0, 0.0)),
    )
    robot.spawn.variants["Physics"] = preset(default="mujoco", ovphysx="physx", physx="physx")
    cabinet: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Cabinet",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd",
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.4),
            joint_pos={
                "door_left_joint": 0.0,
                "door_right_joint": 0.0,
                "drawer_bottom_joint": 0.0,
                "drawer_top_joint": 0.0,
            },
        ),
        actuators={
            "drawers": ImplicitActuatorCfg(
                joint_names_expr=["drawer_top_joint", "drawer_bottom_joint"],
                joint_effort_limit=87.0,
                stiffness=10.0,
                damping=1.0,
            ),
            "doors": ImplicitActuatorCfg(
                joint_names_expr=["door_left_joint", "door_right_joint"],
                joint_effort_limit=87.0,
                stiffness=10.0,
                damping=2.5,
            ),
        },
    )
    tiled_camera: RenderBenchmarkTiledCameraCfg = RenderBenchmarkTiledCameraCfg()
    lidar: RenderBenchmarkLidarCfg = RenderBenchmarkLidarCfg()
    dome_light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )
    directional_light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/LightDirectional",
        spawn=sim_utils.DistantLightCfg(
            intensity=200.0,
            exposure=0.0,
            angle=0.0,
            color=(1.0, 1.0, 1.0),
            normalize=True,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3251, 0.3251, 0.0, 0.8881)),
    )


@configclass
class RenderBenchmarkFrankaCabinetEnvCfg(DirectRLEnvCfg):
    """Franka Panda and Sektion cabinet, animated for renderer benchmarking.

    The cabinet contributes four articulated joints (two drawers, two doors) on top of the
    Franka's seven. An explicit benchmark mode drives them with a sinusoidal animation so every
    rendered frame has moving articulated geometry. There is no policy: actions are
    ignored, rewards are zero, and the episode only ends on time-out.

    :attr:`benchmark_mode` selects direct posing or actuator tracking. See :data:`BenchmarkMode`.
    """

    decimation: int = 2
    episode_length_s: float = 60.0

    action_space: int = 1
    observation_space: int = 1
    state_space: int = 0

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=2, physics=RenderBenchmarkPhysicsCfg())

    scene: RenderBenchmarkSceneCfg = RenderBenchmarkSceneCfg(num_envs=4, env_spacing=3.0)

    joint_animation_amplitude: float = 0.4
    """Peak sinusoidal offset from each joint's default position [m or rad, depending on joint type].

    Values at or below zero disable the animation, leaving a static scene.
    """

    joint_animation_freq_hz: float = 0.35
    """Frequency of the joint animation [Hz]."""

    num_cameras: int = 1
    """Number of tiled cameras per environment. Defaults to 1.

    Every camera copies ``scene.tiled_camera``, so equal renderer configurations put them all on one renderer.
    The extra cameras are named ``tiled_camera_1``, ``tiled_camera_2``, and so on. ``0`` removes the camera, for
    lidar-only runs.
    """

    benchmark_mode: BenchmarkMode | None = BENCHMARK_MODE
    """Whether animation uses direct joint poses or actuator targets.

    See :data:`BenchmarkMode`. Defaults to the ``BENCHMARK_MODE`` environment variable, or
    ``None`` when it is unset. ``None`` leaves physics and camera rendering active without
    benchmark animation or scope profiling. Render mode requires ``scene.lazy_sensor_update=True``.
    With Isaac RTX, run without visualizers or with ones that do not pump the Kit app loop.
    """

    write_image_to_file: bool = os.getenv("BENCHMARK_SAVE_IMAGE", "0") == "1"
    """Whether to dump each rendered frame to a PNG, for eyeballing renderer output."""
