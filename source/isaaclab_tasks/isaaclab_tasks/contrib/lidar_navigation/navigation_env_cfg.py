# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scan-only Nova Carter warehouse navigation with OvPhysX and OvRTX."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXLidarCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.manager_based_env_cfg import DefaultEventManagerCfg
from isaaclab.managers import (
    ActionTermCfg,
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

from . import mdp

if TYPE_CHECKING:
    from pxr import Sdf, Usd

LIDAR_OFFSET = (0.0, 0.0, 0.57)
"""Scanner position in chassis_link [m], directly above the drive axle and clear of the tower."""


@configclass
class _WarehouseCfg(sim_utils.SpawnerCfg):
    """Shared layout for the static colliders and the renderer's instanced scenery."""

    func: Callable | str = "{DIR}.navigation_env_cfg:_spawn_warehouse"

    # SimReady, CC BY 4.0. Use NVIDIA's mesh layers and NdotLight's standalone concrete barrier.
    rack_usd: str = "Industrial/Warehouse/Racks/Sm_Rack_Bulk_Storage_A03_01/2026.10.09/payloads/instances.usda"
    carton_usd: str = "Industrial/Warehouse/Containers/Sm_Box_Cardboard_A01_01/2026.10.08/payloads/instances.usda"
    barrier_usd: str = "OEMs/NdotLight/Concrete_Barrier/2026.11.10/concrete_barrier.usd"

    # Environment-local footprints [m]: center X, center Y, length along X, width along Y.
    racks = ((10.0, -2.6, 22.0, 1.0), (10.0, 2.6, 22.0, 1.0))
    pallets = ((3.0, -1.0, 0.8, 2.2), (9.8, -1.0, 0.9, 2.2), (13.2, 1.0, 0.8, 2.2), (20.0, 0.8, 0.9, 2.6))
    barriers = ((6.4, 1.0, 0.6, 2.2), (16.6, -1.0, 0.6, 2.2))
    exit_x: float = 22.0
    bays_per_row: int = 11
    rack_scale: float = 0.81
    shelf_heights = (0.217831, 1.308199)
    carton_size = (0.699435, 0.521152, 0.509927)
    kick_plate_height: float = 0.66
    divider_height: float = LIDAR_OFFSET[2]
    pallet_top: float = 1.04
    curb_height: float = 0.42
    floor_size = (38.0, 28.0, 0.12)
    lane_lines = (1.92, 3.28)


def _spawn_carter(prim_path: str, cfg: sim_utils.UsdFileCfg, translation=None, orientation=None, **kwargs) -> Usd.Prim:
    """Keep Carter's visual instances separate from its chassis and caster frame colliders."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    robot = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    # The USD puts convex hulls on Xforms, not geometry. Newton hides both visual subtrees
    # and OvPhysX needs concrete shapes. Leave the authored tire and caster colliders intact.
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for name in ("chassis_link", "caster_frame_base"):
        link = robot.GetChild(name)
        visual = link.GetChild("visual")
        visual.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        visual.RemoveAPI(UsdPhysics.CollisionAPI)
        extent = bounds.ComputeRelativeBound(visual, link).ComputeAlignedRange()
        collider = sim_utils.CuboidCfg(
            size=tuple(extent.GetSize()), visible=False, collision_props=sim_utils.UsdPhysicsCollisionCfg()
        )
        collider.func(f"{link.GetPath()}/Collider", collider, translation=tuple(extent.GetMidpoint()))

    # The merged tower binds materials on subsets without declaring MaterialBindingAPI.
    # Inherit the missing declarations so the chassis can remain a shared USD instance.
    stage = robot.GetStage()
    visual = robot.GetPrimAtPath("chassis_link/visual")
    bindings = stage.CreateClassPrim(robot.GetPath().AppendChild("TowerBindings"))
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(visual.GetChild("sensors"))):
        path = bindings.GetPath().AppendChild("sensors").AppendChild(subset.GetPrim().GetName())
        UsdShade.MaterialBindingAPI.Apply(stage.OverridePrim(path))
    visual.GetInherits().AddInherit(bindings.GetPath())
    return robot


@configclass
class WarehouseSceneCfg(InteractiveSceneCfg):
    """A warehouse aisle and a wheel-driven Nova Carter with one axle-centered lidar."""

    # All clones roll on one plane. The marked warehouse floor is visual only.
    floor = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg(visible=False))
    warehouse = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Warehouse", spawn=_WarehouseCfg(), cloning_contexts=())
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            func=_spawn_carter,
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/NVIDIA/NovaCarter/nova_carter.usd",
            # "None" keeps the tower mesh but omits Carter's cameras, IMUs and three native lidars.
            variants={"Physics": "physx", "Configuration": "No_Internals", "ROS": "Disabled", "Sensors": "None"},
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.002)),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["joint_wheel_left", "joint_wheel_right"],
                stiffness=0.0,
                damping=50.0,
                joint_effort_limit=18.0,
            ),
            # Retain the USD suspension and passive swivel and roller joints. Only the drive wheels get commands.
            "casters": ImplicitActuatorCfg(
                joint_names_expr=["joint_caster_.*", "joint_swing_.*"], stiffness=None, damping=None
            ),
        },
    )
    lidar = OVRTXLidarCfg(
        prim_path="{ENV_REGEX_NS}/Robot/chassis_link/Lidar",
        # Rotate the prim's -Z beam onto Carter's +X axis.
        offset=OVRTXLidarCfg.OffsetCfg(pos=LIDAR_OFFSET, rot=(0.5, -0.5, -0.5, 0.5)),
        scan_type="solidState",
        azimuth_deg=[float(i) for i in range(360)],
        elevation_deg=[0.0] * 360,
        fire_time_ns=[0] * 360,
        channel_id=list(range(360)),
        instant_lidar=True,
        tiled_subsampling=1,
        max_returns=1,
        far_range_m=8.0,
        return_processing_mode="directDetector",
    )
    contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_.*/geometry/mesh"],
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1100.0))

    def __post_init__(self) -> None:
        super().__post_init__()
        # Use one static box per obstacle. Only the renderer needs the detailed SimReady meshes.
        layout = self.warehouse.spawn
        for kind, footprints, height in (
            ("Rack", layout.racks, layout.kick_plate_height + 2.431 * layout.rack_scale),
            ("Pallet", layout.pallets, layout.pallet_top),
            ("Barrier", layout.barriers, layout.curb_height + 1.0),
        ):
            for index, (x, y, length, width) in enumerate(footprints):
                obstacle = AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Obstacle_{kind}_{index}",
                    init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, height / 2)),
                    spawn=sim_utils.CuboidCfg(
                        size=(length, width, height), visible=False, collision_props=sim_utils.UsdPhysicsCollisionCfg()
                    ),
                )
                setattr(self, f"{kind.lower()}_{index}", obstacle)


@configclass
class DifferentialDriveCfg(ActionTermCfg):
    """Nova Carter's tire radius and center-to-center drive wheel spacing [m]."""

    class_type: type = mdp.DifferentialDrive
    asset_name: str = "robot"
    wheel_radius: float = 0.14
    wheel_track: float = 0.4132

    def validate_config(self) -> None:
        """Reject wheel geometry that would produce invalid velocity targets."""
        if not all(math.isfinite(value) and value > 0 for value in (self.wheel_radius, self.wheel_track)):
            raise ValueError("Carter wheel radius and track must be finite and positive.")


@configclass
class ActionsCfg:
    """Forward speed and yaw-rate commands for the drive wheels."""

    drive = DifferentialDriveCfg()


@configclass
class ObservationsCfg:
    """The policy receives only the 360 lidar ranges, in azimuth order."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        ranges = ObservationTermCfg(func=mdp.ScanRanges)

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg(DefaultEventManagerCfg):
    """Start some training episodes in the passage between the last pallet and the rack."""

    practice_exit = EventTermCfg(
        func=mdp.practice_exit,
        mode="reset",
        params={
            "probability": 0.0,
            # Keep the entire base inside the free strip -2.1 < y < -0.5, including when angled.
            "pose_range": {"x": (19.1, 21.5), "y": (-1.55, -1.05), "yaw": (-0.5, 0.25)},
        },
    )


@configclass
class CurriculumCfg:
    """Fade short starts out by the midpoint of the default 400-update run."""

    exit_practice = CurriculumTermCfg(
        func=base_mdp.modify_term_cfg,
        params={
            "address": "events.practice_exit.params.probability",
            "modify_fn": base_mdp.set_value_linearly,
            "modify_params": {"initial_value": 0.5, "final_value": 0.0, "start_step": 1600, "end_step": 6400},
        },
    )


@configclass
class RewardsCfg:
    """Reward timely, collision-free progress through openings seen in the lidar scan."""

    progress = RewardTermCfg(func=mdp.progress, weight=1.0)
    corridor = RewardTermCfg(
        func=mdp.CorridorCost,
        weight=-1.0,
        params={"speed_weight": 3.0, "heading_weight": 1.5, "recovery_weight": 1.0, "stall_weight": 0.6},
    )
    elapsed = RewardTermCfg(func=base_mdp.is_alive, weight=-0.05)
    outcome = RewardTermCfg(func=mdp.outcome, weight=3.0)


@configclass
class TerminationsCfg:
    """End at an obstacle or the loading bay, with a separate time limit."""

    collision = TerminationTermCfg(func=mdp.obstacle_contact, params={"threshold": 0.0})
    left_aisle = TerminationTermCfg(func=mdp.left_aisle)
    reached_bay = TerminationTermCfg(func=mdp.reached_bay)
    time_out = TerminationTermCfg(func=base_mdp.time_out, time_out=True)


@configclass
class NavigationLidarEnvCfg(ManagerBasedRLEnvCfg):
    """Drive through the warehouse without clipping a rack or a blocker."""

    scene: WarehouseSceneCfg = WarehouseSceneCfg(num_envs=1024, env_spacing=40.0)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        physics=OvPhysxCfg(),
        dt=1 / 120,
        visualizer_cfgs=VisualizerCfg(
            # Share the lidar engine: a second RTX pipeline for Carter's MDL materials can fail to start.
            backend=MultiBackendVisualizerCfg(
                newton_rtx=NewtonGLBackendCfg(initial_renderer="rtx", rtx_renderer_cfg=scene.lidar.renderer_cfg)
            ),
            enable_live_plots=False,
            eye=(4.0, -17.0, 17.0),
            lookat=(11.0, 0.0, 0.0),
            cameras=[
                TrackingCameraCfg(
                    track_path="robot",
                    eye=(-2.0, -0.45, 2.65),
                    lookat=(0.95, 0.0, 0.04),
                    focal_length=16.5,
                    follow_heading=True,
                    heading_smoothing_time_constant=0.35,
                )
            ],
        ),
    )
    decimation: int = 4
    seed: int = 0
    episode_length_s: float = 30.0
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg | None = CurriculumCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        layout = self.scene.warehouse.spawn
        self.terminations.reached_bay.params = {"exit_x": layout.exit_x}
        self.terminations.left_aisle.params = {
            "start_x": min(x - length / 2 for x, _, length, _ in layout.racks),
            "half_width": min(abs(y) - width / 2 for _, y, _, width in layout.racks),
        }
        self.scene.contact.history_length = self.decimation
        self.sim.render_interval = self.decimation

    def play_mode(self) -> None:
        """Always evaluate and demonstrate the full course from the entrance."""
        super().play_mode()
        self.curriculum = None
        self.events.practice_exit = None

    def validate_config(self) -> None:
        """Require a complete scan and contact coverage over each control step."""
        contact = self.scene.contact
        if contact.update_period != 0.0 or contact.history_length < self.decimation:
            raise ValueError("Warehouse contacts must be sampled and retained for every physics step.")
        lidar = self.scene.lidar
        if lidar.output_frame_of_reference != "SENSOR":
            raise ValueError("Warehouse navigation requires lidar.output_frame_of_reference='SENSOR'.")
        if lidar.elements_coords_type != "CARTESIAN":
            raise ValueError("Warehouse navigation requires lidar.elements_coords_type='CARTESIAN'.")
        if (
            lidar.scan_type != "solidState"
            or lidar.max_returns != 1
            or lidar.tiled_subsampling not in (0, 1)
            or lidar.azimuth_deg != list(range(360))
            or lidar.elevation_deg != [0.0] * 360
            or len(lidar.fire_time_ns) != 360
            or len(lidar.channel_id) != 360
        ):
            raise ValueError(
                "Warehouse navigation requires 360 horizontal solid-state rays in azimuth order (0° to 359°),"
                " with one return per ray and no subsampling."
            )
        if not lidar.instant_lidar:
            raise ValueError("Warehouse navigation requires instant_lidar=True for complete scans at each step.")
        step_dt = self.sim.dt * self.decimation
        if not 0.0 <= lidar.update_period <= step_dt:
            raise ValueError(f"Warehouse lidar update_period must be between 0 and one control step ({step_dt:g} s).")


@sim_utils.clone
def _spawn_warehouse(prim_path: str, cfg: _WarehouseCfg, translation=None, orientation=None, **kwargs) -> Usd.Prim:
    """Batch the markings and supports by material and instance the stocked aisle once per world."""
    # Trimesh imports SciPy, which must stay out of pre-launch task discovery.
    import trimesh

    root = sim_utils.create_prim(prim_path, translation=translation, orientation=orientation)
    rack = _visual_prototype(root, cfg.rack_usd)
    carton = _visual_prototype(root, cfg.carton_usd)
    barrier = _visual_prototype(root, cfg.barrier_usd)
    stock = root.GetStage().CreateClassPrim(f"{prim_path}/StockPrototype").GetPath()
    parts = defaultdict(list)
    dark, white, wood = (0.014, 0.018, 0.03), (0.88, 0.91, 0.94), (0.24, 0.105, 0.035)
    quarter_turn = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))

    def box(color, center, size) -> None:
        parts[color].append(trimesh.creation.box(extents=size).apply_translation(center))

    def place(path: str, prototype: Sdf.Path, position=None, scale=None, orientation=None) -> None:
        prim = sim_utils.create_prim(path, translation=position, scale=scale, orientation=orientation)
        prim.GetReferences().AddInternalReference(prototype)
        prim.SetInstanceable(True)

    box((0.105, 0.13, 0.155), (11, 0, -cfg.floor_size[2] / 2), cfg.floor_size)
    for joint in range(-7, 30, 3):
        box(dark, (joint, 0, 0.0005), (0.014, cfg.floor_size[1], 0.001))
    for sign in (-1, 1):
        for line in cfg.lane_lines:
            box((0.95, 0.52, 0.012), (10, sign * line, 0.002), (23, 0.08, 0.004))
        for x in range(-2, 25, 3):
            box(white, (x, sign * 4.8, 0.002), (0.07, 2.8, 0.004))
        box(white, (cfg.exit_x + 1.5, sign * 1.96, 0.002), (3, 0.08, 0.004))
    box((0.012, 0.31, 0.21), (cfg.exit_x + 1.5, 0, 0.001), (3, 3.84, 0.002))
    box(white, (cfg.exit_x, 0, 0.003), (0.1, 4, 0.004))

    for row, (x, y, length, width) in enumerate(cfg.racks):
        box((0.018, 0.085, 0.25), (x, y, cfg.kick_plate_height / 2), (length, width, cfg.kick_plate_height))
        for bay in range(cfg.bays_per_row):
            center = x - length / 2 + (bay + 0.5) * length / cfg.bays_per_row
            path = f"{stock}/Rack_{row}_{bay}"
            place(path, rack, (center, y, cfg.kick_plate_height), scale=(cfg.rack_scale,) * 3)
            for level, height in enumerate(cfg.shelf_heights):
                for slot in range(3):
                    if level and (bay + slot) % 3 == 0:
                        continue
                    pos = (center + (slot - 1) * 0.6, y, cfg.kick_plate_height + height * cfg.rack_scale)
                    place(f"{path}_Box_{level}_{slot}", carton, pos, orientation=quarter_turn)

    # The full-width face of the 3 x 0.79 m barrier lies 0.15–0.24 m above its base before scaling.
    for index, (x, y, length, width) in enumerate(cfg.barriers):
        box(dark, (x, y, cfg.curb_height / 2), (length, width, cfg.curb_height))
        scale = (width / 3.0, length / 0.79, width / 3.0)
        place(f"{stock}/Barrier_{index}", barrier, (x, y, cfg.curb_height), scale=scale, orientation=quarter_turn)

    # The wooden divider closes the carton seams across the scan plane, including slight chassis pitch.
    box_length, box_width, box_height = cfg.carton_size
    for index, (x, y, length, width) in enumerate(cfg.pallets):
        box(wood, (x, y, 0.075), (length, width, 0.15))
        box(wood, (x, y, cfg.divider_height), (length, width, 0.08))
        count = round(width / box_width)
        pitch = width / count
        layers = ((0.15, cfg.divider_height - 0.04), (cfg.divider_height + 0.04, cfg.pallet_top))
        for level, (bottom, top) in enumerate(layers):
            scale = ((length - 0.02) / box_length, (pitch - 0.01) / box_width, (top - bottom) / box_height)
            for slot in range(count):
                pos = (x, y - width / 2 + (slot + 0.5) * pitch, bottom)
                place(f"{stock}/Pallet_{index}_Box_{level}_{slot}", carton, pos, scale=scale)
        for side in (-1, 1):
            strap = (x, y + side * width * 0.3, (cfg.pallet_top + 0.15) / 2)
            box(dark, strap, (length + 0.01, 0.045, cfg.pallet_top - 0.14))
            box(dark, (x, y + side * width * 0.24, 0.067), (length + 0.01, 0.42, 0.085))

    place(f"{prim_path}/Stock", stock)
    for index, (color, meshes) in enumerate(parts.items()):
        mesh = sim_utils.MeshFileCfg(
            mesh=sim_utils.MeshFileCfg.TrimeshObjectCfg(mesh=trimesh.util.concatenate(meshes)),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        )
        mesh.func(f"{prim_path}/Section_{index}", mesh)
    return root


def _visual_prototype(root: Usd.Prim, asset: str) -> Sdf.Path:
    """Copy a pinned SimReady mesh and its material bindings into a render-only USD class."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

    from isaaclab.utils.assets import retrieve_file_path

    url = f"{ISAAC_NUCLEUS_DIR}/SimReady/{asset}"
    source = Usd.Stage.Open(retrieve_file_path(url))
    if errors := source.GetCompositionErrors():
        raise RuntimeError(f"Could not compose the SimReady warehouse asset {url}: {errors}")
    # Each pinned asset has one mesh. Its parent contains the visual materials in both the
    # NVIDIA instance layers and the standalone NdotLight USD. Keep edits off the cached files.
    (geometry,) = (prim for prim in source.Traverse() if prim.IsA(UsdGeom.Mesh))
    layer = UsdUtils.FlattenLayerStack(source)
    mesh = layer.GetPrimAtPath(geometry.GetPath())
    model = mesh.nameParent
    # Disabled colliders and even unbound physics properties can change the OvPhysX clone route.
    for spec in (model, mesh):
        if spec.HasInfo("apiSchemas"):
            schemas = spec.GetInfo("apiSchemas").GetAppliedItems()
            visual = [name for name in schemas if not name.startswith(("Physics", "Physx"))]
            spec.SetInfo("apiSchemas", Sdf.TokenListOp.CreateExplicit(visual))
        for prop in list(spec.properties):
            if prop.name.startswith(("physics:", "physx")) or prop.name == "material:binding:physics":
                spec.RemoveProperty(prop)
    model.specifier = Sdf.SpecifierClass
    stage = root.GetStage()
    path = root.GetPath().AppendChild(model.name)
    Sdf.CopySpec(layer, model.path, stage.GetEditTarget().GetLayer(), path)

    # Newton GL needs scalars: use the mean roughness and metallic channels of the pinned maps.
    roughness = {"steel": 0.072, "wood": 1.0, "cardboard": 0.783, "Concrete_Cast": 0.393}
    for prim in Usd.PrimRange.AllPrims(stage.GetPrimAtPath(path)):
        if not prim.IsA(UsdShade.Material):
            continue
        prim.SetInstanceable(False)
        material = UsdShade.Material(prim)
        # Even MDL volume and displacement outputs can stall OvRTX alongside lidar.
        for output in material.GetOutputs():
            if output.GetBaseName().startswith("mdl:"):
                output.DisconnectSource()
        shader, _, _ = material.ComputeSurfaceSource()
        base = prim.GetAttribute("omni:simready:nonvisual:base").Get() or prim.GetName()
        for name, value in (("metallic", 0.0), ("roughness", roughness[base])):
            channel = shader.GetInput(name)
            channel.DisconnectSource()
            channel.Set(value)
    return path
