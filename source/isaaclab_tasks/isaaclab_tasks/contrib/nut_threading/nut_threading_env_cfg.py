# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for hydroelastic tactile nut threading with Flexiv Rizon 4s + Sharpa Wave."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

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

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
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
    get_metric_spec,
    nut_prim_name,
    thread_sdf_resolution,
    validate_nut_sizes,
)

if TYPE_CHECKING:
    from pxr import Usd

MAP_SIZE: int = 240
MIN_TACTILE_CNN_MAP_SIZE: int = (
    60  # Minimum spatial size supported by registered 4-layer CNN (k=[8,4,3,4], s=[4,2,1,1])
)

ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"joint{k}" for k in range(1, 8))
THUMB_JOINT_NAMES: tuple[str, ...] = (
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
)
INDEX_JOINT_NAMES: tuple[str, ...] = (
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
)
ACTIVE_JOINT_NAMES: tuple[str, ...] = ARM_JOINT_NAMES + THUMB_JOINT_NAMES + INDEX_JOINT_NAMES

# Middle, ring, and pinky fingers folded tightly into the palm to stay clear of the bolt, nut, and table.
CURLED_FINGERS_RAD: dict[str, float] = {
    "right_pinky_CMC": 0.0,
    **{
        f"right_{f}_{j}": math.radians(deg)
        for f in ("middle", "ring", "pinky")
        for j, deg in (("MCP_FE", 70.0), ("MCP_AA", 0.0), ("PIP", 80.0), ("DIP", 60.0))
    },
}

# Hydroelastic & tabletop workspace constants
SHARPA_PAD_KH: float = 8.59e8  # Sharpa silicone elastomer pressure gradient [Pa/m]
SHARPA_COUNTERPART_KH: float = 8.59e9  # Rigid steel nut/bolt counterpart stiffness [Pa/m] (10x pad)
CONTACT_TIMECONST_S: float = 2.0 * ((1.0 / 120.0) / 4.0)  # 2 * substep_dt = 0.004167 s (MuJoCo refsafe floor)
REFSAFE_SOLREF: tuple[float, float] = (CONTACT_TIMECONST_S, 1.0)
SHARPA_PAD_SOLREF: tuple[float, float] = (4.0 * CONTACT_TIMECONST_S, 1.0)
SHARPA_PAD_PRIORITY: int = 2
PAD_SOLIMP: tuple[float, float, float, float, float] = (0.55, 0.985, 0.0025, 0.5, 2.0)
GRASP_SOLIMP: tuple[float, float, float, float, float] = (0.98, 0.9999, 0.0001, 0.5, 2.0)

TABLE_SIZE_M: tuple[float, float, float] = (0.24, 0.24, 0.03)
TABLE_POS_E: tuple[float, float, float] = (0.62, 0.0, 0.165)  # Top surface sits at z = 0.180 m
TABLE_TOP_Z_M: float = TABLE_POS_E[2] + 0.5 * TABLE_SIZE_M[2]
BOLT_BASE_POS_E: tuple[float, float, float] = (TABLE_POS_E[0], TABLE_POS_E[1], TABLE_TOP_Z_M)
_IDENTITY_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


def parked_nut_pos(slot_idx: int) -> tuple[float, float, float]:
    """Off-table parking position in env-local frame for inactive nut slot ``slot_idx`` [m]."""
    return (-0.70 - slot_idx * 0.12, -0.60, 0.05)


def parked_bolt_pos(slot_idx: int) -> tuple[float, float, float]:
    """Off-table parking position in env-local frame for inactive bolt slot ``slot_idx`` [m]."""
    return (-0.70 - slot_idx * 0.12, -0.60, 0.25)


@sim_utils.clone
def _spawn_threaded_fastener(
    prim_path: str,
    cfg: ThreadedFastenerSpawnCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a watertight procedural threaded nut or bolt with exact triangle collider."""
    from pxr import UsdPhysics

    from isaaclab.sim.spawners.meshes.meshes import _spawn_mesh_geom_from_mesh

    from .geometry import build_threaded_bolt_mesh, build_threaded_nut_mesh

    mesh = (
        build_threaded_nut_mesh(cfg.size_name, n_theta=cfg.n_theta, n_z=cfg.n_z)
        if cfg.is_nut
        else build_threaded_bolt_mesh(cfg.size_name, n_theta=cfg.n_theta, n_z_shaft=cfg.n_z)
    )
    stage = sim_utils.utils.get_current_stage()
    prim = _spawn_mesh_geom_from_mesh(prim_path, cfg, mesh, translation, orientation, stage=stage)
    mesh_prim = stage.GetPrimAtPath(f"{prim_path}/geometry/mesh")
    if mesh_prim.IsValid():
        UsdPhysics.MeshCollisionAPI.Apply(mesh_prim).GetApproximationAttr().Set("none")
    return prim


@configclass
class ThreadedFastenerSpawnCfg(MeshCfg):
    """Spawner config for a procedural 3D helical-threaded metric nut or upright bolt."""

    func: Callable[..., Usd.Prim] = _spawn_threaded_fastener
    size_name: str = "M8"
    is_nut: bool = True
    n_theta: int = 72
    n_z: int = 32


def _fastener_material(
    static_friction: float, dynamic_friction: float, spec: MetricThreadSpec
) -> list[UsdPhysicsRigidBodyMaterialCfg | NewtonMaterialCfg]:
    """Friction + condim-6 rolling and torsional resistance for a threaded nut or bolt."""
    return [
        UsdPhysicsRigidBodyMaterialCfg(
            static_friction=static_friction, dynamic_friction=dynamic_friction, restitution=0.0
        ),
        NewtonMaterialCfg(
            torsional_friction=dynamic_friction * 0.5 * spec.across_flats_m,
            rolling_friction=2.0 * dynamic_friction * spec.nut_height_m,
        ),
    ]


def _make_fastener_cfg(
    size_name: str,
    pos: tuple[float, float, float],
    *,
    is_nut: bool,
    sdf_resolution: int = 64,
    sdf_padding_m: float = 0.002,
    narrow_band_m: float = 0.005,
    contact_gap: float = 0.0,
    kh: float = SHARPA_COUNTERPART_KH,
    hydroelastic: bool = False,
) -> RigidObjectCfg:
    """Build a :class:`RigidObjectCfg` for one procedural threaded nut (dynamic) or upright bolt (kinematic)."""
    spec = get_metric_spec(size_name)
    extent = (
        max(spec.across_corners_m, spec.nut_height_m)
        if is_nut
        else max(2.0 * spec.flange_radius_m, spec.bolt_tip_z_offset_m)
    )
    res = thread_sdf_resolution(sdf_resolution, extent, sdf_padding_m, spec.pitch_m, 4.3 if is_nut else 3.3)
    friction = (NUT_STATIC_FRICTION, NUT_DYNAMIC_FRICTION) if is_nut else (BOLT_STATIC_FRICTION, BOLT_DYNAMIC_FRICTION)
    visual = (
        sim_utils.PreviewSurfaceCfg(diffuse_color=spec.colour, metallic=0.6, roughness=0.35)
        if is_nut
        else sim_utils.PreviewSurfaceCfg(diffuse_color=BOLT_COLOUR, metallic=0.75, roughness=0.3)
    )
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{nut_prim_name(size_name) if is_nut else bolt_prim_name(size_name)}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=_IDENTITY_XYZW),
        spawn=ThreadedFastenerSpawnCfg(
            size_name=size_name,
            is_nut=is_nut,
            n_theta=72 if is_nut else 48,
            n_z=32 if is_nut else 48,
            visual_material=visual,
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=not is_nut),
            mass_props=sim_utils.MassCfg(mass=spec.mass_kg if is_nut else 1.0),
            collision_props=[
                UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_margin=0.0, contact_gap=contact_gap),
                MujocoCollisionCfg(condim=6, solref=REFSAFE_SOLREF, solimp=GRASP_SOLIMP),
            ],
            mesh_collision_props=NewtonSDFCollisionCfg(
                sdf_max_resolution=res,
                sdf_narrow_band_inner=-narrow_band_m,
                sdf_narrow_band_outer=narrow_band_m,
                sdf_padding=sdf_padding_m,
                hydroelastic_enabled=hydroelastic,
                hydroelastic_stiffness=kh,
            ),
            physics_material=_fastener_material(*friction, spec),
        ),
    )


def _make_robot_cfg() -> ArticulationCfg:
    """Build the Flexiv Rizon 4s + Sharpa Wave articulation config (USD path resolved at env startup)."""
    init_joints = {
        **{f"joint{i + 1}": math.radians(d) for i, d in enumerate((6.0, -55.0, 8.0, 125.0, 10.0, 200.0, 135.0))},
        **dict(
            zip(
                ACTIVE_JOINT_NAMES[7:],
                (0.528, 0.300, 0.161, -0.34, 0.022, 0.626, -0.34, 0.451, 0.302),
            )
        ),
        **CURLED_FINGERS_RAD,
    }
    hand_keys = (
        "right_thumb_CMC_(FE|AA)",
        "right_(thumb|index|middle|ring|pinky)_MCP_(FE|AA)",
        "right_thumb_IP",
        "right_(index|middle|ring|pinky)_PIP",
        "right_(index|middle|ring|pinky)_DIP",
        "right_pinky_CMC",
    )

    def _hand(vals: tuple[float, ...]) -> dict[str, float]:
        return dict(zip(hand_keys, vals))

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path="",
            articulation_props=NewtonArticulationCfg(self_collision_enabled=True),
            joint_drive_props={"/Physics/.*": [MujocoJointCfg(actuatorgravcomp=True)]},
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_joints),
        actuators={
            "rizon4s_arm": ImplicitActuatorCfg(
                joint_names_expr=["joint(1|2|3|4|5|6|7)"],
                joint_effort_limit={"joint(1|2)": 100.0, "joint(3|4)": 60.0, "joint(5|6|7)": 20.0},
                joint_velocity_limit=3.14,
                stiffness={"joint(1|2|3|4)": 300.0, "joint(5|6|7)": 100.0},
                damping={"joint(1|2|3|4)": 30.0, "joint(5|6|7)": 10.0},
                armature=0.1,
                friction=0.0,
            ),
            "sharpa_hand": ImplicitActuatorCfg(
                joint_names_expr=["right_.*"],
                joint_effort_limit=_hand((3.0, 2.0, 0.6, 0.6, 0.2, 0.5)),
                joint_velocity_limit=15.0,
                stiffness=_hand((50.0, 40.0, 15.0, 15.0, 5.0, 5.0)),
                damping=_hand((1.0, 0.8, 0.3, 0.3, 0.1, 0.1)),
                armature=_hand((0.005, 0.003, 0.001, 0.001, 0.0005, 0.0005)),
                friction=_hand((0.1, 0.1, 0.05, 0.05, 0.01, 0.01)),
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
                static_friction=TABLE_STATIC_FRICTION, dynamic_friction=TABLE_DYNAMIC_FRICTION, restitution=0.0
            ),
        ),
    )


@configclass
class NutThreadingSceneCfg(InteractiveSceneCfg):
    """Scene containing the Flexiv Rizon 4s + Sharpa Wave robot, tabletop, and dynamic fasteners."""

    num_envs: int = 1024
    env_spacing: float = 1.6
    ground: AssetBaseCfg = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = _make_robot_cfg()
    table: RigidObjectCfg = _make_table_cfg()


def make_tactile_sensor_cfgs(
    *, reference_search_m: float = 0.005, pool_size: int = 4
) -> tuple[TactileSensorCfg, TactileSensorCfg]:
    """Build thumb and index :class:`TactileSensorCfg` entries at env setup so dense taxel arrays stay out of YAML."""
    from .pinch_ik import load_taxel_layouts

    layouts = load_taxel_layouts()
    cfgs = [
        TactileSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{body}/{pad}",
            filter_shape_prim_expr=["{ENV_REGEX_NS}/Nut_.*/geometry/mesh"],
            taxel_points=layouts[f"{key}_points"],
            taxel_normals=layouts[f"{key}_normals"],
            reference_search=reference_search_m,
            grid_shape=(MAP_SIZE, MAP_SIZE),
            grid_mask=layouts[f"{key}_mask"],
            pool_size=pool_size,
        )
        for body, pad, key in (
            ("right_thumb_elastomer", "thumb_pad", "thumb"),
            ("right_index_elastomer", "index_pad", "finger"),
        )
    ]
    return cfgs[0], cfgs[1]


@configclass
class NutThreadingEnvCfg(DirectRLEnvCfg):
    """Configuration for hydroelastic tactile nut threading (CNN + MLP actor, privileged critic)."""

    # Timing: 120 Hz physics (4 MJWarp substeps), 30 Hz RL control (decimation = 4), 10 s episodes.
    decimation: int = 4
    episode_length_s: float = 10.0
    nut_sizes: tuple[str, ...] = DEFAULT_NUT_SIZES

    # Observation mode, tactile sensor & hydroelastic pad properties.
    enable_tactile_obs: bool = True
    enable_privileged_policy_obs: bool = False
    hydroelastic_contact: bool = True
    obs_stack: int = 4
    tactile_pool_size: int = 4  # 240x240 -> 60x60 maps
    tactile_encoding: str = "sharpa"  # "sharpa" (5/30 um up to 5.15 mm) or "linear"
    tactile_full_scale_m: float = 0.0015
    tactile_reference_search_m: float = 0.005
    pad_kh: float = SHARPA_PAD_KH
    nut_kh: float = SHARPA_COUNTERPART_KH
    pad_mu: float = 1.0
    pad_contact_gap: float = 0.0

    # Action filtering: delta joint targets (zero action holds pinch) with EMA & per-group slew limits.
    action_ema_alpha: float = 0.3
    arm_joint_slew_rate_rad_s: float = 0.05
    joint_slew_rate_rad_s: float = 3.14

    # Noise-blind reset randomization & observation noise.
    bolt_base_pos_e: tuple[float, float, float] = BOLT_BASE_POS_E
    reset_bolt_xy_jitter_m: float = 0.05
    reset_ik_seed_depth_m: float = 0.002
    cross_thread_insertion_m: float = 0.0005
    cross_thread_lateral_m: float = 0.0005
    reset_pinch_clearance_m: float = 0.0015
    reset_pinch_clearance_range_m: tuple[float, float] = (0.0005, 0.0040)
    reset_settle_steps: int = 0
    bolt_pos_noise_m: float = 0.005
    coarse_vision_bias_m: float = 0.010
    coarse_vision_jitter_m: float = 0.0025
    coarse_vision_max_error_m: float = 0.010

    # Friction DR (step 0) & 30M-step curriculums (tilt, non-hex share, thread torque resistance).
    grip_friction_range: tuple[float, float] = (0.6, 1.2)
    bolt_friction_range: tuple[float, float] = (0.25, 0.70)
    reset_tilt_start_deg: float = 1.0
    reset_tilt_max_deg: float = 24.0
    tilt_curriculum_steps: int = 30_000_000
    non_hex_fraction: float = 2.0 / 3.0
    non_hex_ramp_env_steps: tuple[float, float] = (6_000_000.0, 30_000_000.0)
    screw_torque_range_nm: tuple[float, float] = (0.002, 0.020)
    screw_torque_ref_diameter_m: float = 0.008
    screw_max_pinch_force_n: float = 6.0
    screw_torque_ramp_env_steps: tuple[float, float] = (15_000_000.0, 30_000_000.0)

    # Thread engagement, rewards & termination thresholds.
    engage_radial_tolerance_m: float = 0.0015
    engage_max_tilt_rad: float = math.radians(25.0)
    target_screw_turns: float = 7.0
    screw_progress_reward_scale: float = 25.0
    reach_reward_scale: float = 0.001
    reach_distance_sigma_m: float = 0.015
    screw_gate_inflection_m: float = 0.030
    screw_gate_sigma_m: float = 0.008
    max_tip_nut_distance_m: float = 0.15

    # Spaces finalized in sync_derived_fields() from nut_sizes and observation mode.
    action_space: int = len(ACTIVE_JOINT_NAMES)
    observation_space: int = 544
    state_space: int = 420

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                integrator="implicitfast",
                use_mujoco_contacts=False,
                nconmax=600,
                njmax=3664,
                iterations=100,
                ls_iterations=50,
                impratio=1.0,
                cone="pyramidal",
            ),
            collision_cfg=NewtonCollisionPipelineCfg(
                sdf_hydroelastic_config=HydroelasticSDFCfg(
                    reduce_contacts=True,
                    normal_matching=True,
                    anchor_contact=False,
                    pre_prune_contacts=True,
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

    def sync_derived_fields(self) -> None:
        """Reconcile per-size fastener scene entries, hydroelastic buffers, and observation/state dims."""
        if self.tactile_encoding not in ("sharpa", "linear"):
            raise ValueError(f"Unsupported tactile_encoding {self.tactile_encoding!r}; expected 'sharpa' or 'linear'.")
        if (
            isinstance(self.tactile_pool_size, bool)
            or not isinstance(self.tactile_pool_size, int)
            or self.tactile_pool_size <= 0
            or MAP_SIZE % self.tactile_pool_size != 0
            or MAP_SIZE // self.tactile_pool_size < MIN_TACTILE_CNN_MAP_SIZE
        ):
            raise ValueError(
                f"tactile_pool_size must be a positive integer divisor of {MAP_SIZE} producing at least "
                f"{MIN_TACTILE_CNN_MAP_SIZE}x{MIN_TACTILE_CNN_MAP_SIZE} maps, got {self.tactile_pool_size!r}."
            )
        self.action_space = len(ACTIVE_JOINT_NAMES)
        self.obs_stack = max(1, int(self.obs_stack))
        sizes = validate_nut_sizes(self.nut_sizes)
        self.nut_sizes = sizes
        self._populate_scene_fasteners(self.scene, sizes)
        self.observation_space, self.state_space = self._obs_state_dims(len(sizes))
        # Scale hydroelastic buffer fractions for smaller nut counts so single-nut scenes never overflow.
        if isinstance(self.sim.physics, NewtonCfg) and self.sim.physics.collision_cfg is not None:
            hydro_cfg = self.sim.physics.collision_cfg.sdf_hydroelastic_config
            if hydro_cfg is not None:
                num_spawned = len(sizes)
                min_frac = 0.35 if num_spawned == 1 else 0.35 * 3.0 / float(2 + num_spawned)
                hydro_cfg.buffer_fraction = max(float(hydro_cfg.buffer_fraction), min_frac)
                hydro_cfg.contact_buffer_fraction = max(float(hydro_cfg.contact_buffer_fraction), min_frac)

    def _populate_scene_fasteners(self, scene: NutThreadingSceneCfg, sizes: tuple[str, ...]) -> None:
        """Reconcile per-size dynamic nuts and kinematic bolts on *scene*, preserving unchanged entries."""
        keep = {f"{prefix}_{size.lower()}" for size in sizes for prefix in ("nut", "bolt")}
        for attr in list(scene.__dict__):
            if attr.startswith(("nut_", "bolt_")) and attr not in keep:
                delattr(scene, attr)
        bx, by, bz = self.bolt_base_pos_e
        for idx, size in enumerate(sizes):
            spec = get_metric_spec(size)
            key = size.lower()
            hydro_val = (
                copy.deepcopy(self.hydroelastic_contact)
                if isinstance(self.hydroelastic_contact, PresetCfg)
                else bool(self.hydroelastic_contact)
            )
            nut_attr, bolt_attr = f"nut_{key}", f"bolt_{key}"
            existing_nut = scene.__dict__.get(nut_attr)
            if existing_nut is None:
                nut_pos = (
                    (bx, by, bz + spec.bolt_tip_z_offset_m + 0.5 * spec.nut_height_m - 0.002)
                    if idx == 0
                    else parked_nut_pos(idx)
                )
                setattr(
                    scene,
                    nut_attr,
                    _make_fastener_cfg(size, nut_pos, is_nut=True, kh=self.nut_kh, hydroelastic=hydro_val),
                )
            else:
                existing_nut.spawn.mesh_collision_props.hydroelastic_enabled = hydro_val
            if bolt_attr not in scene.__dict__:
                bolt_pos = (bx, by, bz) if idx == 0 else parked_bolt_pos(idx)
                setattr(
                    scene,
                    bolt_attr,
                    _make_fastener_cfg(size, bolt_pos, is_nut=False, contact_gap=0.001, kh=self.nut_kh),
                )

    def _obs_state_dims(self, num_sizes: int) -> tuple[int, int]:
        """Compute ``(observation_space, state_space)`` for *num_sizes* fastener variants."""
        stack = max(1, int(self.obs_stack))
        priv_dim = 96 + num_sizes
        if self.enable_tactile_obs:
            return stack * (88 + 14 + 20 + 14), stack * priv_dim  # prop + bolt + nut/gates + 2x7 tactile patches
        if self.enable_privileged_policy_obs:
            return stack * (88 + 14 + priv_dim), 0  # privileged oracle baseline
        return stack * (88 + 14 + 20), stack * priv_dim  # no-tactile asymmetric baseline


def _make_env_preset(*, enable_tactile_obs: bool, enable_privileged_policy_obs: bool) -> NutThreadingEnvCfg:
    """Build a modality preset composable with contact mode (``hydroelastic`` / ``point``)."""
    return NutThreadingEnvCfg(
        enable_tactile_obs=enable_tactile_obs,
        enable_privileged_policy_obs=enable_privileged_policy_obs,
        hydroelastic_contact=preset(default=True, hydroelastic=True, point=False),
    )


@configclass
class NutThreadingEnvPresetsCfg(PresetCfg):
    """Composable observation-modality (``tactile``, ``no_tactile``, ``privileged``) and contact-mode presets."""

    tactile: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=True, enable_privileged_policy_obs=False)
    no_tactile: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=False, enable_privileged_policy_obs=False)
    privileged: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=False, enable_privileged_policy_obs=True)
    default: NutThreadingEnvCfg = tactile
