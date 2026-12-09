# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for hydroelastic tactile nut threading with Flexiv Rizon 4s + Sharpa Wave."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import trimesh
from isaaclab_newton.physics import HydroelasticSDFCfg, MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sensors import TactileSensorCfg
from isaaclab_newton.sim.schemas import (
    MujocoCollisionCfg,
    MujocoJointCfg,
    NewtonArticulationCfg,
    NewtonCollisionCfg,
    NewtonSDFCollisionCfg,
)
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

from pxr import Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.sim.spawners.meshes.meshes import _spawn_mesh_geom_from_mesh
from isaaclab.sim.spawners.meshes.meshes_cfg import MeshCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg, preset

from .geometry import (
    BOLT_COLOUR,
    BOLT_DYNAMIC_FRICTION,
    BOLT_STATIC_FRICTION,
    DEFAULT_NUT_SIZES,
    NUT_DYNAMIC_FRICTION,
    NUT_STATIC_FRICTION,
    TABLE_DYNAMIC_FRICTION,
    TABLE_STATIC_FRICTION,
    MetricThreadSpec,
    bolt_prim_name,
    build_threaded_bolt_mesh,
    build_threaded_nut_mesh,
    get_metric_spec,
    nut_prim_name,
    thread_sdf_resolution,
    validate_nut_sizes,
)
from .pinch_ik import (
    ACTIVE_JOINT_NAMES,
    CURLED_FINGERS_RAD,
    MAP_SIZE,
    get_rizon_sharpa_asset_dir,
    load_taxel_layouts,
)

# ---------------------------------------------------------------------------
# Hydroelastic & tabletop workspace constants
# ---------------------------------------------------------------------------

SHARPA_PAD_KH: float = 8.59e8  # Sharpa silicone elastomer pressure gradient [Pa/m]
SHARPA_COUNTERPART_KH: float = 8.59e9  # Rigid steel nut/bolt counterpart stiffness [Pa/m] (10x pad)
CONTACT_TIMECONST_S: float = 2.0 * ((1.0 / 120.0) / 4.0)  # 2 * substep_dt = 0.004167 s (MuJoCo refsafe floor)
REFSAFE_SOLREF: tuple[float, float] = (CONTACT_TIMECONST_S, 1.0)
SHARPA_PAD_SOLREF: tuple[float, float] = (4.0 * CONTACT_TIMECONST_S, 1.0)
SHARPA_PAD_PRIORITY: int = 2
PAD_SOLIMP: tuple[float, float, float, float, float] = (0.55, 0.985, 0.0025, 0.5, 2.0)
GRASP_SOLIMP: tuple[float, float, float, float, float] = (0.98, 0.9999, 0.0001, 0.5, 2.0)

TABLE_SIZE_M: tuple[float, float, float] = (0.24, 0.24, 0.03)
TABLE_POS_E: tuple[float, float, float] = (0.55, 0.0, 0.165)  # Top surface sits at z = 0.180 m
TABLE_TOP_Z_M: float = TABLE_POS_E[2] + 0.5 * TABLE_SIZE_M[2]
BOLT_BASE_POS_E: tuple[float, float, float] = (TABLE_POS_E[0], TABLE_POS_E[1], TABLE_TOP_Z_M)

_IDENTITY_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Procedural threaded fastener spawners
# ---------------------------------------------------------------------------


def _spawn_threaded_mesh(
    prim_path: str,
    cfg: MeshCfg,
    mesh: trimesh.Trimesh,
    translation: tuple[float, float, float] | None,
    orientation: tuple[float, float, float, float] | None,
) -> Usd.Prim:
    """Spawn a watertight threaded mesh with exact triangle collider (``approximation="none"``)."""
    stage = sim_utils.utils.get_current_stage()
    prim = _spawn_mesh_geom_from_mesh(prim_path, cfg, mesh, translation, orientation, stage=stage)
    mesh_prim = stage.GetPrimAtPath(f"{prim_path}/geometry/mesh")
    if mesh_prim.IsValid():
        UsdPhysics.MeshCollisionAPI.Apply(mesh_prim).GetApproximationAttr().Set("none")
    return prim


@sim_utils.clone
def _spawn_threaded_nut(
    prim_path: str,
    cfg: ThreadedNutSpawnCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    mesh = build_threaded_nut_mesh(cfg.size_name, n_theta=cfg.n_theta, n_z=cfg.n_z)
    return _spawn_threaded_mesh(prim_path, cfg, mesh, translation, orientation)


@sim_utils.clone
def _spawn_threaded_bolt(
    prim_path: str,
    cfg: ThreadedBoltSpawnCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    mesh = build_threaded_bolt_mesh(cfg.size_name, n_theta=cfg.n_theta, n_z_shaft=cfg.n_z)
    return _spawn_threaded_mesh(prim_path, cfg, mesh, translation, orientation)


@configclass
class ThreadedNutSpawnCfg(MeshCfg):
    """Spawner config for a procedural 3D helical-threaded metric nut."""

    func: Callable[..., Usd.Prim] = _spawn_threaded_nut
    size_name: str = "M8"
    n_theta: int = 72
    n_z: int = 32


@configclass
class ThreadedBoltSpawnCfg(MeshCfg):
    """Spawner config for a procedural 3D helical-threaded upright bolt."""

    func: Callable[..., Usd.Prim] = _spawn_threaded_bolt
    size_name: str = "M8"
    n_theta: int = 48
    n_z: int = 48


def _fastener_material(static_friction: float, dynamic_friction: float, spec: MetricThreadSpec) -> list:
    """Friction + condim-6 rolling and torsional resistance for a threaded nut or bolt."""
    rolling = 2.0 * dynamic_friction * spec.nut_height_m
    torsional = dynamic_friction * 0.5 * spec.across_flats_m
    return [
        UsdPhysicsRigidBodyMaterialCfg(
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=0.0,
        ),
        NewtonMaterialCfg(
            torsional_friction=torsional,
            rolling_friction=rolling,
        ),
    ]


def _make_nut_cfg(
    size_name: str,
    pos: tuple[float, float, float],
    *,
    sdf_resolution: int = 64,
    sdf_padding_m: float = 0.002,
    narrow_band_m: float = 0.005,
    nut_kh: float = SHARPA_COUNTERPART_KH,
    hydroelastic: bool = True,
) -> RigidObjectCfg:
    """Dynamic :class:`RigidObjectCfg` for one metric threaded nut with Newton SDF collision."""
    spec = get_metric_spec(size_name)
    name = nut_prim_name(size_name)
    res = thread_sdf_resolution(
        sdf_resolution,
        max(spec.across_corners_m, spec.nut_height_m),
        sdf_padding_m,
        spec.pitch_m,
        voxels_per_pitch=4.3,
    )
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=_IDENTITY_XYZW),
        spawn=ThreadedNutSpawnCfg(
            size_name=size_name,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=spec.colour, metallic=0.6, roughness=0.35),
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
            mass_props=sim_utils.MassCfg(mass=spec.mass_kg),
            collision_props=[
                UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.0),
                MujocoCollisionCfg(condim=6, solref=REFSAFE_SOLREF, solimp=GRASP_SOLIMP),
            ],
            mesh_collision_props=NewtonSDFCollisionCfg(
                sdf_max_resolution=res,
                sdf_narrow_band_inner=-narrow_band_m,
                sdf_narrow_band_outer=narrow_band_m,
                sdf_padding=sdf_padding_m,
                hydroelastic_enabled=hydroelastic,
                hydroelastic_stiffness=nut_kh,
            ),
            physics_material=_fastener_material(NUT_STATIC_FRICTION, NUT_DYNAMIC_FRICTION, spec),
        ),
    )


def _make_bolt_cfg(
    size_name: str,
    pos: tuple[float, float, float],
    *,
    sdf_resolution: int = 64,
    sdf_padding_m: float = 0.002,
    narrow_band_m: float = 0.005,
    bolt_contact_gap: float = 0.001,
    bolt_kh: float = SHARPA_COUNTERPART_KH,
) -> RigidObjectCfg:
    """Kinematic :class:`RigidObjectCfg` for one upright threaded bolt with Newton SDF point contact."""
    spec = get_metric_spec(size_name)
    name = bolt_prim_name(size_name)
    res = thread_sdf_resolution(
        sdf_resolution,
        max(2.0 * spec.flange_radius_m, spec.bolt_tip_z_offset_m),
        sdf_padding_m,
        spec.pitch_m,
        voxels_per_pitch=3.3,
    )
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=_IDENTITY_XYZW),
        spawn=ThreadedBoltSpawnCfg(
            size_name=size_name,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BOLT_COLOUR, metallic=0.75, roughness=0.3),
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=[
                UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_margin=0.0, contact_gap=bolt_contact_gap),
                MujocoCollisionCfg(condim=6, solref=REFSAFE_SOLREF, solimp=GRASP_SOLIMP),
            ],
            mesh_collision_props=NewtonSDFCollisionCfg(
                sdf_max_resolution=res,
                sdf_narrow_band_inner=-narrow_band_m,
                sdf_narrow_band_outer=narrow_band_m,
                sdf_padding=sdf_padding_m,
                hydroelastic_enabled=False,
                hydroelastic_stiffness=bolt_kh,
            ),
            physics_material=_fastener_material(BOLT_STATIC_FRICTION, BOLT_DYNAMIC_FRICTION, spec),
        ),
    )


def _make_robot_cfg() -> ArticulationCfg:
    """Build the Flexiv Rizon 4s + Sharpa Wave articulation config.

    - Self-collisions are enabled articulation-wide (``NewtonArticulationCfg(self_collision_enabled=True)``)
      with intra-finger links and the overlapping palm/thumb-MC pair filtered in the builder hook.
    - Arm PD gains, armatures, and limits (and hand joint effort/velocity limits and armatures) are
      inherited from the public ``flexiv_rizon4s_sharpa_wave`` USD asset with MuJoCo gravity
      compensation enabled; the Sharpa Wave hand uses proximal-to-distal tapered PD gains and dry
      joint friction proportional to each motor family's torque rating (stiff CMC/MCP base tapering
      to a compliant DIP fingertip).
    """
    asset_dir = get_rizon_sharpa_asset_dir()
    init_joints = {
        "joint1": math.radians(6.0),
        "joint2": math.radians(-55.0),
        "joint3": math.radians(8.0),
        "joint4": math.radians(125.0),
        "joint5": math.radians(10.0),
        "joint6": math.radians(200.0),
        "joint7": math.radians(135.0),
        "right_thumb_CMC_FE": 0.528,
        "right_thumb_CMC_AA": 0.300,
        "right_thumb_MCP_FE": 0.161,
        "right_thumb_MCP_AA": -0.34,
        "right_thumb_IP": 0.022,
        "right_index_MCP_FE": 0.626,
        "right_index_MCP_AA": -0.34,
        "right_index_PIP": 0.451,
        "right_index_DIP": 0.302,
        **CURLED_FINGERS_RAD,
    }
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(asset_dir / "usd_structured" / "rizon4s_sharpa_wave.usda"),
            articulation_props=NewtonArticulationCfg(self_collision_enabled=True),
            joint_drive_props={"/Physics/.*": [MujocoJointCfg(actuatorgravcomp=True)]},
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_joints),
        actuators={
            "rizon4s_arm": ImplicitActuatorCfg(
                joint_names_expr=["joint(1|2|3|4|5|6|7)"],
                stiffness=None,
                damping=None,
            ),
            "sharpa_hand": ImplicitActuatorCfg(
                joint_names_expr=["right_.*"],
                stiffness={
                    "right_thumb_CMC_(FE|AA)": 100.0,
                    "right_.*_MCP_AA": 80.0,
                    "right_.*_MCP_FE": 50.0,
                    "right_(thumb_IP|.*_PIP)": 20.0,
                    "right_.*_DIP": 3.0,
                    "right_pinky_CMC": 2.0,
                },
                damping={
                    "right_thumb_CMC_(FE|AA)": 2.0,
                    "right_.*_MCP_AA": 1.0,
                    "right_.*_MCP_FE": 1.0,
                    "right_(thumb_IP|.*_PIP)": 0.25,
                    "right_.*_DIP": 0.02,
                    "right_pinky_CMC": 0.01,
                },
                friction={
                    "right_thumb_CMC_(FE|AA)": 0.55,
                    "right_.*_MCP_AA": 0.80,
                    "right_.*_MCP_FE": 0.80,
                    "right_(thumb_IP|.*_PIP)": 0.40,
                    "right_.*_DIP": 0.03,
                    "right_pinky_CMC": 0.04,
                },
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )


def _make_table_cfg() -> RigidObjectCfg:
    """Kinematic brushed-steel tabletop supporting the active upright bolt."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=RigidObjectCfg.InitialStateCfg(pos=TABLE_POS_E, rot=_IDENTITY_XYZW),
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE_M,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.42), metallic=0.5, roughness=0.4),
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=[
                UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.0),
                MujocoCollisionCfg(condim=6, solref=REFSAFE_SOLREF),
            ],
            physics_material=UsdPhysicsRigidBodyMaterialCfg(
                static_friction=TABLE_STATIC_FRICTION,
                dynamic_friction=TABLE_DYNAMIC_FRICTION,
                restitution=0.0,
            ),
        ),
    )


@configclass
class NutThreadingSceneCfg(InteractiveSceneCfg):
    """Scene containing the Flexiv Rizon 4s + Sharpa Wave robot, tabletop, and dynamic fasteners."""

    num_envs: int = 2048
    env_spacing: float = 1.6

    ground: AssetBaseCfg = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = _make_robot_cfg()
    table: RigidObjectCfg = _make_table_cfg()


def make_tactile_sensor_cfgs(
    *,
    reference_search_m: float = 0.005,
    pool_size: int = 4,
) -> tuple[TactileSensorCfg, TactileSensorCfg]:
    """Build the thumb and index :class:`TactileSensorCfg` pair from the cached Sharpa taxel layouts.

    Constructed at environment setup time rather than stored on the Hydra-serializable scene config
    so dense 45k-taxel numpy arrays are not serialized into OmegaConf or ``params/env.yaml``.
    """
    layouts = load_taxel_layouts()
    thumb_cfg = TactileSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_thumb_elastomer/thumb_pad",
        filter_shape_prim_expr=["{ENV_REGEX_NS}/Nut_.*/geometry/mesh"],
        taxel_points=layouts["thumb_points"],
        taxel_normals=layouts["thumb_normals"],
        reference_search=reference_search_m,
        grid_shape=(MAP_SIZE, MAP_SIZE),
        grid_mask=layouts["thumb_mask"],
        pool_size=pool_size,
    )
    index_cfg = TactileSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_index_elastomer/index_pad",
        filter_shape_prim_expr=["{ENV_REGEX_NS}/Nut_.*/geometry/mesh"],
        taxel_points=layouts["finger_points"],
        taxel_normals=layouts["finger_normals"],
        reference_search=reference_search_m,
        grid_shape=(MAP_SIZE, MAP_SIZE),
        grid_mask=layouts["finger_mask"],
        pool_size=pool_size,
    )
    return thumb_cfg, index_cfg


@configclass
class NutThreadingEnvCfg(DirectRLEnvCfg):
    """Configuration for hydroelastic tactile nut threading (CNN + MLP actor, privileged critic)."""

    # Timing: 120 Hz physics with 4 MJWarp substeps, 30 Hz RL control (decimation = 4), 10 s episodes.
    decimation: int = 4
    episode_length_s: float = 10.0

    # Active metric fastener shapes sampled one-per-episode (inactive pairs park cheaply off-table).
    nut_sizes: tuple[str, ...] = DEFAULT_NUT_SIZES

    # Observation mode & contact physics:
    # - tactile (default): CNN+MLP actor on tactile maps + noisy poses, privileged critic
    # - no_tactile:        MLP actor on proprio + noisy poses, privileged critic
    # - privileged:        MLP actor & critic on privileged state
    # - hydroelastic_contact=False (presets=point): Newton SDF point contacts (raycast tactile)
    enable_tactile_obs: bool = True
    enable_privileged_policy_obs: bool = False
    hydroelastic_contact: bool = True
    obs_stack: int = 4
    tactile_pool_size: int = 4  # 240 / 4 = 60x60 deformation maps per pad
    tactile_full_scale_m: float = 0.0015  # 1.5 mm indentation saturates normalized map at 1.0
    tactile_reference_search_m: float = 0.005
    pad_kh: float = SHARPA_PAD_KH
    nut_kh: float = SHARPA_COUNTERPART_KH
    pad_mu: float = 1.0
    pad_contact_gap: float = 0.0

    # Action filtering: delta joint targets (zero action holds the pinch) with EMA & per-group slew rates.
    action_ema_alpha: float = 0.3
    arm_joint_slew_rate_rad_s: float = 0.05
    joint_slew_rate_rad_s: float = 3.14

    # Noise-blind reset randomization, gravity settle window, DR & curriculums (20M env steps).
    bolt_base_pos_e: tuple[float, float, float] = BOLT_BASE_POS_E
    reset_bolt_xy_jitter_m: float = 0.05
    reset_depth_range_m: tuple[float, float] = (0.001, 0.003)
    cross_thread_insertion_m: float = 0.0005
    cross_thread_lateral_m: float = 0.0005
    reset_pinch_clearance_m: float = 0.0015
    reset_settle_steps: int = 3
    bolt_pos_noise_m: float = 0.005
    coarse_vision_bias_m: float = 0.010
    coarse_vision_max_error_m: float = 0.010

    # Friction DR (active from step 0).
    grip_friction_range: tuple[float, float] = (0.6, 1.2)
    bolt_friction_range: tuple[float, float] = (0.25, 0.70)

    # Curriculums (20M global env steps):
    # - Cross-thread tilt ramps 1 -> 20 deg over 0..20M env steps.
    # - Square & wing nut share ramps 0 -> 2/3 over 4M..20M env steps.
    # - Thread resistance torque (2..20 mN*m scaled against M8) ramps over 10M..20M env steps.
    reset_tilt_start_deg: float = 1.0
    reset_tilt_max_deg: float = 20.0
    tilt_curriculum_steps: int = 20_000_000
    non_hex_fraction: float = 2.0 / 3.0
    non_hex_ramp_env_steps: tuple[float, float] = (4_000_000.0, 20_000_000.0)
    screw_torque_range_nm: tuple[float, float] = (0.002, 0.020)
    screw_torque_ref_diameter_m: float = 0.008
    screw_max_pinch_force_n: float = 6.0
    screw_torque_ramp_env_steps: tuple[float, float] = (10_000_000.0, 20_000_000.0)

    # Thread engagement & reward parameters (25,000:1 screw-turn vs. reach shaping ratio,
    # scaled into O(1..175) returns for unnormalized RSL-RL value learning).
    engage_radial_tolerance_m: float = 0.004
    engage_max_tilt_rad: float = math.radians(28.0)
    target_screw_turns: float = 7.0
    screw_progress_reward_scale: float = 25.0
    reach_reward_scale: float = 0.001
    reach_distance_sigma_m: float = 0.015
    screw_gate_inflection_m: float = 0.030
    screw_gate_sigma_m: float = 0.008
    max_tip_nut_distance_m: float = 0.15

    # Spaces are finalized in __post_init__ based on nut_sizes and observation mode.
    action_space: int = len(ACTIVE_JOINT_NAMES)
    observation_space: int = 468
    state_space: int = 264

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                use_mujoco_contacts=False,
                nconmax=600,
                njmax=3600,
                iterations=60,
                ls_iterations=30,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(
                sdf_hydroelastic_config=HydroelasticSDFCfg(
                    reduce_contacts=True,
                    output_contact_surface=False,
                    buffer_fraction=0.08,
                    buffer_mult_broad=5,
                    contact_buffer_fraction=0.08,
                )
            ),
            num_substeps=4,
        ),
    )

    scene: NutThreadingSceneCfg = NutThreadingSceneCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sync_derived_fields()

    def _populate_scene_fasteners(self, scene: NutThreadingSceneCfg, sizes: tuple[str, ...]) -> None:
        """Populate per-size dynamic nuts and kinematic bolts onto *scene*."""
        for attr in list(scene.__dict__):
            if attr.startswith(("nut_", "bolt_")):
                delattr(scene, attr)
        bx, by, bz = self.bolt_base_pos_e
        for idx, size in enumerate(sizes):
            spec = get_metric_spec(size)
            key = size.lower()
            nut_pos = (bx, by, bz + spec.bolt_tip_z_offset_m + 0.5 * spec.nut_height_m - 0.002)
            bolt_pos = (bx, by, bz)
            if idx > 0:
                nut_pos = (-0.70 - idx * 0.12, -0.60, 0.05)
                bolt_pos = (-0.70 - idx * 0.12, -0.60, 0.25)
            hydro_val = (
                copy.deepcopy(self.hydroelastic_contact)
                if isinstance(self.hydroelastic_contact, PresetCfg)
                else bool(self.hydroelastic_contact)
            )
            setattr(
                scene,
                f"nut_{key}",
                _make_nut_cfg(size, nut_pos, nut_kh=self.nut_kh, hydroelastic=hydro_val),
            )
            setattr(
                scene,
                f"bolt_{key}",
                _make_bolt_cfg(size, bolt_pos, bolt_kh=self.nut_kh),
            )

    def _obs_state_dims(self, num_sizes: int) -> tuple[int, int]:
        """Compute ``(observation_space, state_space)`` for *num_sizes* fastener variants."""
        stack = max(1, int(self.obs_stack))
        priv_dim = 56 + num_sizes
        if self.enable_tactile_obs:
            # prop (72) + noisy bolt (14) + noisy nut pos (17) + 2x7 tactile patch features (14)
            return stack * (72 + 14 + 17 + 14), stack * priv_dim
        if self.enable_privileged_policy_obs:
            # Privileged oracle baseline: prop (72) + noisy bolt (14) + privileged nut/DR state
            return stack * (72 + 14 + priv_dim), 0
        # No-tactile asymmetric baseline: prop (72) + noisy bolt (14) + noisy nut pos (17)
        return stack * (72 + 14 + 17), stack * priv_dim

    def sync_derived_fields(self) -> None:
        """Reconcile per-size fastener scene entries and observation/state dims with current fields."""
        self.action_space = len(ACTIVE_JOINT_NAMES)
        self.obs_stack = max(1, int(self.obs_stack))
        sizes = validate_nut_sizes(self.nut_sizes)
        self.nut_sizes = sizes
        self._populate_scene_fasteners(self.scene, sizes)
        self.observation_space, self.state_space = self._obs_state_dims(len(sizes))


def _contact_mode_preset() -> PresetCfg:
    """Contact-mode preset selecting hydroelastic SDF (default) vs. Newton SDF point contact."""
    return preset(default=True, hydroelastic=True, point=False)


def _make_env_preset(*, enable_tactile_obs: bool, enable_privileged_policy_obs: bool) -> NutThreadingEnvCfg:
    """Build a modality preset composable with contact mode (``hydroelastic`` / ``point``)."""
    return NutThreadingEnvCfg(
        enable_tactile_obs=enable_tactile_obs,
        enable_privileged_policy_obs=enable_privileged_policy_obs,
        hydroelastic_contact=_contact_mode_preset(),
    )


@configclass
class NutThreadingEnvPresetsCfg(PresetCfg):
    """Composable presets for observation modality (``tactile``, ``no_tactile``, ``privileged``) and contact mode.

    Combine presets with commas, e.g. ``presets=no_tactile,point`` or ``presets=privileged,point``.
    """

    tactile: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=True, enable_privileged_policy_obs=False)
    no_tactile: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=False, enable_privileged_policy_obs=False)
    privileged: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=False, enable_privileged_policy_obs=True)
    default: NutThreadingEnvCfg = tactile
