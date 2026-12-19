# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for hydroelastic tactile nut threading with Flexiv Rizon 4s + Sharpa Wave."""

from __future__ import annotations

import copy
import math

from isaaclab_newton.physics import HydroelasticSDFCfg, MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sensors import TactileSensorCfg
from isaaclab_newton.sim.schemas import (
    MujocoCollisionCfg,
    NewtonCollisionCfg,
    NewtonSDFCollisionCfg,
)
from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.physics.collision_filter import CollisionGroupCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg, preset

from isaaclab_assets import FlexivSharpaWaveAssets, load_flexiv_rizon4s_sharpa_wave_assets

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
    ThreadedFastenerSpawnCfg,
    bolt_prim_name,
    get_metric_spec,
    nut_prim_name,
    parked_fastener_pos,
    thread_sdf_resolution,
    validate_nut_sizes,
)
from .robot_cfg import ACTIVE_JOINT_NAMES, make_robot_cfg

TACTILE_MAP_SIZE: int = 240  # Native Sharpa Wave taxel grid width/height
_MIN_TACTILE_CNN_MAP_SIZE: int = 60  # Minimum spatial size for registered 4-layer CNN (k=[8,4,3,4], s=[4,2,1,1])

# Shared MuJoCo contact-solver parameters (shared between env cfg and pad world hook)
_CONTACT_TIMECONST_S: float = 2.0 * ((1.0 / 120.0) / 4.0)  # 2 * substep_dt = 0.004167 s (MuJoCo refsafe floor)
_REFSAFE_SOLREF: tuple[float, float] = (_CONTACT_TIMECONST_S, 1.0)
_GRASP_SOLIMP: tuple[float, float, float, float, float] = (0.98, 0.9999, 0.0001, 0.5, 2.0)
SHARPA_PAD_SOLREF: tuple[float, float] = (4.0 * _CONTACT_TIMECONST_S, 1.0)
SHARPA_PAD_PRIORITY: int = 2
PAD_SOLIMP: tuple[float, float, float, float, float] = (0.55, 0.985, 0.0025, 0.5, 2.0)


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
    kh: float = 8.59e9,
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
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
        spawn=ThreadedFastenerSpawnCfg(
            size_name=size_name,
            is_nut=is_nut,
            n_theta=72 if is_nut else 48,
            n_z=32 if is_nut else None,
            visual_material=visual,
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=not is_nut),
            mass_props=sim_utils.MassCfg(mass=spec.mass_kg if is_nut else 1.0),
            collision_props=[
                UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_margin=0.0, contact_gap=contact_gap),
                MujocoCollisionCfg(condim=6, solref=_REFSAFE_SOLREF, solimp=_GRASP_SOLIMP),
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


def _make_table_cfg() -> RigidObjectCfg:
    """Kinematic brushed-steel tabletop supporting the active upright bolt (top surface at z = 0.180 m)."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.62, 0.0, 0.165)),
        spawn=sim_utils.CuboidCfg(
            size=(0.24, 0.24, 0.03),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.42), metallic=0.5, roughness=0.4),
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=[
                UsdPhysicsCollisionCfg(collision_enabled=True),
                NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.0),
                MujocoCollisionCfg(condim=6, solref=_REFSAFE_SOLREF),
            ],
            physics_material=UsdPhysicsRigidBodyMaterialCfg(
                static_friction=TABLE_STATIC_FRICTION, dynamic_friction=TABLE_DYNAMIC_FRICTION, restitution=0.0
            ),
        ),
    )


def _make_scene_collision_filter(sizes: tuple[str, ...]) -> dict[str, CollisionGroupCfg]:
    """Declarative collision filters for fasteners, table, ground, intra-finger links, and palm/thumb-MC."""
    groups: dict[str, CollisionGroupCfg] = {
        "ground": CollisionGroupCfg(prim_path_exprs=("/World/defaultGroundPlane/.*",)),
        "table": CollisionGroupCfg(prim_path_exprs=("{ENV_REGEX_NS}/Table/.*",)),
        "bolts": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Bolt_.*/.*",),
            filtered_groups=("bolts", "table", "ground"),
        ),
        "nuts": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Nut_.*/.*",),
            filtered_groups=("nuts", "ground"),
        ),
        "palm": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Robot/Geometry/right_hand_C_MC/.*",),
            filtered_groups=("thumb_mc",),
        ),
        "thumb_mc": CollisionGroupCfg(prim_path_exprs=("{ENV_REGEX_NS}/Robot/Geometry/right_thumb_MC/.*",)),
        "thumb_pad": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Robot/.*/right_thumb_elastomer/thumb_pad",),
            filtered_groups=("finger_thumb", "ground", "index_pad"),
        ),
        "index_pad": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Robot/.*/right_index_elastomer/index_pad",),
            filtered_groups=("finger_index", "ground", "thumb_pad"),
        ),
    }
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        gname = f"finger_{finger}"
        groups[gname] = CollisionGroupCfg(
            prim_path_exprs=(f"{{ENV_REGEX_NS}}/Robot/Geometry/right_{finger}_.*",),
            filtered_groups=(gname,),
        )
    if len(sizes) > 1:
        for size in sizes:
            key = size.lower()
            other_nuts = tuple(f"nut_{other.lower()}" for other in sizes if other != size)
            groups[f"bolt_{key}"] = CollisionGroupCfg(
                prim_path_exprs=(f"{{ENV_REGEX_NS}}/{bolt_prim_name(size)}/.*",),
                filtered_groups=other_nuts,
            )
            groups[f"nut_{key}"] = CollisionGroupCfg(
                prim_path_exprs=(f"{{ENV_REGEX_NS}}/{nut_prim_name(size)}/.*",),
            )
    return groups


@configclass
class NutThreadingSceneCfg(InteractiveSceneCfg):
    """Scene containing the Flexiv Rizon 4s + Sharpa Wave robot, tabletop, and dynamic fasteners."""

    num_envs: int = 1024
    env_spacing: float = 1.6
    ground: AssetBaseCfg = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = make_robot_cfg()
    table: RigidObjectCfg = _make_table_cfg()


def make_tactile_sensor_cfgs(
    *,
    assets: FlexivSharpaWaveAssets | None = None,
    reference_search_m: float = 0.005,
    pool_size: int = 4,
) -> tuple[TactileSensorCfg, TactileSensorCfg]:
    """Build thumb and index :class:`TactileSensorCfg` entries at env setup so dense taxel arrays stay out of YAML."""
    from isaaclab_newton.sensors import load_taxel_layout

    resolved = assets or load_flexiv_rizon4s_sharpa_wave_assets()
    cfgs = []
    for body, pad, prefix in (
        ("right_thumb_elastomer", "thumb_pad", "thumb"),
        ("right_index_elastomer", "index_pad", "finger"),
    ):
        layout = load_taxel_layout(resolved.taxel_layouts_path, prefix=prefix)
        cfgs.append(
            TactileSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/.*/{body}/{pad}",
                filter_shape_prim_expr=["{ENV_REGEX_NS}/Nut_.*/mesh"],
                taxel_points=layout.points,
                taxel_normals=layout.normals,
                reference_search=reference_search_m,
                grid_shape=layout.grid_shape,
                grid_mask=layout.mask,
                pool_size=pool_size,
            )
        )
    return cfgs[0], cfgs[1]


# ---------------------------------------------------------------------------
# Grouped task sub-configs
# ---------------------------------------------------------------------------


@configclass
class TactileObsCfg:
    """Tactile sensor observation and spatial pooling settings."""

    enable: bool = True
    pool_size: int = 4  # 240x240 -> 60x60 maps
    reference_search_m: float = 0.005


@configclass
class ContactCfg:
    """Hydroelastic vs. point contact mode and elastomer/fastener contact parameters."""

    hydroelastic: bool = True
    pad_kh: float = 8.59e8  # Sharpa silicone elastomer pressure gradient [Pa/m]
    nut_kh: float = 8.59e9  # Rigid steel nut/bolt counterpart stiffness [Pa/m] (10x pad)
    pad_mu: float = 1.0
    pad_contact_gap: float = 0.0


@configclass
class ActionCfg:
    """Delta joint-target EMA filter and per-group slew-rate limits."""

    ema_alpha: float = 0.3
    arm_slew_rate_rad_s: float = 0.05
    finger_slew_rate_rad_s: float = 3.14


@configclass
class ResetCfg:
    """Noise-blind tabletop bolt placement, cross-thread nut seating, and pinch IK clearance."""

    bolt_base_pos_e: tuple[float, float, float] = (0.62, 0.0, 0.180)  # Seated on top of Table (z = 0.165 + 0.015)
    bolt_xy_jitter_m: float = 0.05
    ik_seed_depth_m: float = 0.002
    cross_thread_insertion_m: float = 0.0005
    cross_thread_lateral_m: float = 0.0005
    pinch_clearance_m: float = 0.0015
    pinch_clearance_range_m: tuple[float, float] = (0.0005, 0.0040)


@configclass
class VisionNoiseCfg:
    """Bounded coarse-vision bias and jitter applied to bolt-tip and nut positions."""

    bolt_pos_noise_m: float = 0.005
    coarse_bias_m: float = 0.010
    coarse_jitter_m: float = 0.0025
    coarse_max_error_m: float = 0.010


@configclass
class RandomizationCfg:
    """Per-episode friction DR (pads vs. fasteners) and implicit Coulomb thread resistance torque."""

    grip_friction_range: tuple[float, float] = (0.6, 1.2)
    bolt_friction_range: tuple[float, float] = (0.25, 0.70)
    screw_torque_range_nm: tuple[float, float] = (0.002, 0.020)
    screw_torque_ref_diameter_m: float = 0.008
    screw_max_pinch_force_n: float = 6.0


@configclass
class CurriculumCfg:
    """Global-env-step linear ramp windows ``(start_steps, end_steps)`` for tilt, nut shape, and thread torque."""

    tilt_start_deg: float = 1.0
    tilt_max_deg: float = 24.0
    tilt_ramp_env_steps: tuple[float, float] = (0.0, 30_000_000.0)
    non_hex_fraction: float = 2.0 / 3.0
    non_hex_ramp_env_steps: tuple[float, float] = (6_000_000.0, 30_000_000.0)
    screw_torque_ramp_env_steps: tuple[float, float] = (15_000_000.0, 30_000_000.0)


@configclass
class RewardCfg:
    """Thread engagement geometry, tightening reward shaping, and termination thresholds."""

    engage_radial_tolerance_m: float = 0.0015
    engage_max_tilt_rad: float = math.radians(25.0)
    target_screw_turns: float = 7.0
    screw_progress_scale: float = 25.0
    reach_scale: float = 0.001
    reach_distance_sigma_m: float = 0.015
    screw_gate_inflection_m: float = 0.030
    screw_gate_sigma_m: float = 0.008
    max_tip_nut_distance_m: float = 0.15


@configclass
class NutThreadingEnvCfg(DirectRLEnvCfg):
    """Configuration for hydroelastic tactile nut threading (CNN + MLP actor, privileged critic)."""

    # Timing: 120 Hz physics (4 MJWarp substeps), 30 Hz RL control (decimation = 4), 10 s episodes.
    decimation: int = 4
    episode_length_s: float = 10.0
    nut_sizes: tuple[str, ...] = DEFAULT_NUT_SIZES
    obs_stack: int = 4
    enable_privileged_policy_obs: bool = False

    # Grouped task configurations.
    tactile: TactileObsCfg = TactileObsCfg()
    contact: ContactCfg = ContactCfg()
    action: ActionCfg = ActionCfg()
    reset: ResetCfg = ResetCfg()
    vision_noise: VisionNoiseCfg = VisionNoiseCfg()
    randomization: RandomizationCfg = RandomizationCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    reward: RewardCfg = RewardCfg()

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
                    buffer_fraction=0.015,
                    buffer_mult_broad=20,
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

    def play_mode(self) -> None:
        """Evaluate the finished curriculum (full tilt, non-hex share, and thread resistance) from the first reset."""
        super().play_mode()
        self.curriculum.tilt_ramp_env_steps = (0.0, 0.0)
        self.curriculum.non_hex_ramp_env_steps = (0.0, 0.0)
        self.curriculum.screw_torque_ramp_env_steps = (0.0, 0.0)

    def sync_derived_fields(self) -> None:
        """Reconcile per-size fastener scene entries, collision filters, hydroelastic buffers, and spaces."""
        pool = self.tactile.pool_size
        if (
            isinstance(pool, bool)
            or not isinstance(pool, int)
            or pool <= 0
            or TACTILE_MAP_SIZE % pool != 0
            or TACTILE_MAP_SIZE // pool < _MIN_TACTILE_CNN_MAP_SIZE
        ):
            raise ValueError(
                f"tactile.pool_size must be a positive integer divisor of {TACTILE_MAP_SIZE} producing at least "
                f"{_MIN_TACTILE_CNN_MAP_SIZE}x{_MIN_TACTILE_CNN_MAP_SIZE} maps, got {pool!r}."
            )
        self.action_space = len(ACTIVE_JOINT_NAMES)
        self.obs_stack = max(1, int(self.obs_stack))
        sizes = validate_nut_sizes(self.nut_sizes)
        self.nut_sizes = sizes
        self._populate_scene_fasteners(self.scene, sizes)
        self.scene.collision_filter = _make_scene_collision_filter(sizes)
        self.observation_space, self.state_space = self._obs_state_dims(len(sizes))
        # Scale hydroelastic buffers for smaller nut counts so single-nut scenes never overflow.
        if isinstance(self.sim.physics, NewtonCfg) and self.sim.physics.collision_cfg is not None:
            hydro_cfg = self.sim.physics.collision_cfg.sdf_hydroelastic_config
            if hydro_cfg is not None:
                num_spawned = len(sizes)
                min_frac = 0.05 if num_spawned == 1 else max(0.015, 0.05 * 2.0 / float(1 + num_spawned))
                min_contact_frac = 0.15 if num_spawned == 1 else max(0.08, 0.15 * 2.0 / float(1 + num_spawned))
                hydro_cfg.buffer_fraction = max(float(hydro_cfg.buffer_fraction), min_frac)
                hydro_cfg.contact_buffer_fraction = max(float(hydro_cfg.contact_buffer_fraction), min_contact_frac)
                min_mult_broad = math.ceil(2.0 / (num_spawned * hydro_cfg.buffer_fraction))
                hydro_cfg.buffer_mult_broad = max(int(hydro_cfg.buffer_mult_broad), min_mult_broad)

    def _populate_scene_fasteners(self, scene: NutThreadingSceneCfg, sizes: tuple[str, ...]) -> None:
        """Reconcile per-size dynamic nuts and kinematic bolts on *scene*, propagating ``contact.nut_kh``."""
        keep = {f"{prefix}_{size.lower()}" for size in sizes for prefix in ("nut", "bolt")}
        for attr in list(scene.__dict__):
            if attr.startswith(("nut_", "bolt_")) and attr not in keep:
                delattr(scene, attr)

        cur_kh = float(self.contact.nut_kh)
        bx, by, bz = self.reset.bolt_base_pos_e
        for idx, size in enumerate(sizes):
            spec = get_metric_spec(size)
            key = size.lower()
            hydro_val = (
                copy.deepcopy(self.contact.hydroelastic)
                if isinstance(self.contact.hydroelastic, PresetCfg)
                else bool(self.contact.hydroelastic)
            )
            nut_attr, bolt_attr = f"nut_{key}", f"bolt_{key}"
            existing_nut = scene.__dict__.get(nut_attr)
            if existing_nut is None:
                nut_pos = (
                    (bx, by, bz + spec.bolt_tip_z_offset_m + 0.5 * spec.nut_height_m - 0.002)
                    if idx == 0
                    else parked_fastener_pos(idx, is_nut=True)
                )
                setattr(
                    scene,
                    nut_attr,
                    _make_fastener_cfg(size, nut_pos, is_nut=True, kh=cur_kh, hydroelastic=hydro_val),
                )
            else:
                mcp = existing_nut.spawn.mesh_collision_props
                mcp.hydroelastic_enabled = hydro_val
                mcp.hydroelastic_stiffness = cur_kh

            existing_bolt = scene.__dict__.get(bolt_attr)
            if existing_bolt is None:
                bolt_pos = (bx, by, bz) if idx == 0 else parked_fastener_pos(idx, is_nut=False)
                setattr(
                    scene,
                    bolt_attr,
                    _make_fastener_cfg(size, bolt_pos, is_nut=False, contact_gap=0.001, kh=cur_kh),
                )
            else:
                existing_bolt.spawn.mesh_collision_props.hydroelastic_stiffness = cur_kh

    def _obs_state_dims(self, num_sizes: int) -> tuple[int, int]:
        """Compute ``(observation_space, state_space)`` for *num_sizes* fastener variants."""
        stack = max(1, int(self.obs_stack))
        priv_dim = 96 + num_sizes
        if self.tactile.enable:
            return stack * (88 + 14 + 20 + 14), stack * priv_dim  # prop + bolt + nut/gates + 2x7 tactile patches
        if self.enable_privileged_policy_obs:
            return stack * (88 + 14 + priv_dim), 0  # privileged oracle baseline
        return stack * (88 + 14 + 20), stack * priv_dim  # no-tactile asymmetric baseline


def _make_env_preset(*, enable_tactile_obs: bool, enable_privileged_policy_obs: bool) -> NutThreadingEnvCfg:
    """Build a modality preset composable with contact mode (``hydroelastic`` / ``point``)."""
    return NutThreadingEnvCfg(
        tactile=TactileObsCfg(enable=enable_tactile_obs),
        contact=ContactCfg(hydroelastic=preset(default=True, hydroelastic=True, point=False)),
        enable_privileged_policy_obs=enable_privileged_policy_obs,
    )


@configclass
class NutThreadingEnvPresetsCfg(PresetCfg):
    """Composable observation-modality (``tactile``, ``no_tactile``, ``privileged``) and contact-mode presets."""

    tactile: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=True, enable_privileged_policy_obs=False)
    no_tactile: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=False, enable_privileged_policy_obs=False)
    privileged: NutThreadingEnvCfg = _make_env_preset(enable_tactile_obs=False, enable_privileged_policy_obs=True)
    default: NutThreadingEnvCfg = tactile
