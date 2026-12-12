# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A wheeled rover with a bucket drum on an arm at each end, authored from boxes and cylinders.

The layout follows NASA's RASSOR excavator (Mueller et al., "Regolith Advanced Surface Systems Operations
Robot (RASSOR)", IEEE Aerospace Conference, 2013): a chassis, an arm with one joint at each end of it, and a
bucket drum at the tip of each arm. A drum is hollow. Its scoops are blades that spiral from the rim to the
middle: turned in the digging direction they cut the soil and carry it inward, where it stays; turned the
other way they let it out. The two drums turn in opposite directions, so their digging forces on the rover
cancel. The rover here drives on four wheels.

All bodies of the rear half are turned by half a turn about the vertical axis. The same joint command
therefore moves the front and the rear arm, or the front and the rear drum, as mirror images.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from collections.abc import Callable

from pxr import Gf, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

WHEEL_JOINTS = ["wheel_front_left", "wheel_front_right", "wheel_rear_left", "wheel_rear_right"]
"""Names of the wheel joints. A positive velocity rolls the rover forward."""
ARM_JOINTS = ["arm_front", "arm_rear"]
"""Names of the arm joints. A positive angle lowers the drum."""
DRUM_JOINTS = ["drum_front", "drum_rear"]
"""Names of the drum joints. A positive velocity digs, a negative one empties the drum."""


def spawn_bucket_drum_rover(
    prim_path: str,
    cfg: BucketDrumRoverCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Author the rover as a USD file for the given dimensions and spawn it.

    Args:
        prim_path: The prim path or pattern to spawn the rover at.
        cfg: The rover's dimensions and the settings of the USD file spawner.
        translation: The translation of the rover with respect to its parent prim [m].
        orientation: The orientation of the rover with respect to its parent prim, as (x, y, z, w).

    Returns:
        The spawned prim.
    """
    dimensions = {name: getattr(cfg, name) for name in _DIMENSIONS}
    digest = hashlib.sha1(repr(sorted(dimensions.items())).encode()).hexdigest()[:12]
    usd_path = os.path.join(tempfile.gettempdir(), f"isaaclab_bucket_drum_rover_{digest}.usda")
    if not os.path.exists(usd_path):
        _author_rover(usd_path, cfg)
    return sim_utils.spawn_from_usd(prim_path, cfg.replace(usd_path=usd_path), translation, orientation, **kwargs)


@configclass
class BucketDrumRoverCfg(sim_utils.UsdFileCfg):
    """Dimensions of the bucket drum rover. The origin is the middle of the chassis; X points forward."""

    func: Callable | str = spawn_bucket_drum_rover

    usd_path: str = ""
    """Set by the spawner to the USD file that it authors."""

    chassis_size: tuple[float, float, float] = (0.80, 0.44, 0.16)
    """Length, width and height of the chassis [m]."""
    chassis_mass: float = 26.0
    """Mass of the chassis [kg]."""

    wheel_radius: float = 0.22
    """Radius of the wheels [m]."""
    wheel_width: float = 0.08
    """Width of the wheels [m]."""
    wheel_mass: float = 2.0
    """Mass of one wheel [kg]."""
    wheel_base: float = 0.56
    """Distance between the front and the rear axle [m]."""
    wheel_track: float = 0.60
    """Distance between the left and the right wheels [m]."""
    axle_height: float = -0.06
    """Height of the axles with respect to the middle of the chassis [m]."""

    arm_length: float = 0.45
    """Distance from an arm's joint on the chassis to the axis of its drum [m]."""
    arm_height: float = 0.02
    """Height of the arm joints with respect to the middle of the chassis [m]."""
    arm_mass: float = 2.0
    """Mass of one arm [kg]."""

    drum_radius: float = 0.25
    """Outer radius of the drums [m]."""
    drum_width: float = 0.40
    """Width of the drums between their end caps [m]."""
    drum_mass: float = 7.0
    """Mass of one drum [kg]."""
    scoop_count: int = 3
    """Number of scoops around a drum."""
    scoop_sweep: float = math.radians(210.0)
    """Angle over which a scoop spirals from the rim to the middle of the drum [rad]."""
    scoop_inner_radius: float = 0.08
    """Radius at which the scoops end inside the drum [m]."""
    scoop_thickness: float = 0.03
    """Thickness of the scoops and of the drum's end caps [m]."""
    scoop_segments: int = 8
    """Number of flat plates that approximate one scoop."""


_DIMENSIONS = [
    name for name in BucketDrumRoverCfg.__dataclass_fields__ if name not in sim_utils.UsdFileCfg.__dataclass_fields__
]


def _author_rover(usd_path: str, cfg: BucketDrumRoverCfg) -> None:
    """Write the rover's bodies, shapes and joints to a USD file."""
    stage = Usd.Stage.CreateNew(usd_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/rover")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    half_turn = Gf.Quatf(0.0, 0.0, 0.0, 1.0)

    def body(name: str, position, mass: float, turned: bool = False) -> str:
        path = f"/rover/{name}"
        xform = UsdGeom.Xform.Define(stage, path)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
        if turned:
            xform.AddOrientOp().Set(half_turn)
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        UsdPhysics.MassAPI.Apply(xform.GetPrim()).CreateMassAttr(mass)
        return path

    def shape(geom, position, color, pitch: float = 0.0, scale=None) -> None:
        geom.AddTranslateOp().Set(Gf.Vec3d(*position))
        if pitch:
            geom.AddOrientOp().Set(Gf.Quatf(math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0))
        if scale is not None:
            geom.AddScaleOp().Set(Gf.Vec3f(*scale))
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())

    def box(parent: str, name: str, size, position, color, pitch: float = 0.0) -> None:
        cube = UsdGeom.Cube.Define(stage, f"{parent}/{name}")
        cube.CreateSizeAttr(1.0)
        shape(cube, position, color, pitch, scale=size)

    def disc(parent: str, name: str, radius: float, width: float, position, color) -> None:
        cylinder = UsdGeom.Cylinder.Define(stage, f"{parent}/{name}")
        cylinder.CreateRadiusAttr(radius)
        cylinder.CreateHeightAttr(width)
        cylinder.CreateAxisAttr("Y")
        shape(cylinder, position, color)

    def hinge(name: str, parent: str, child: str, position, turned: bool = False) -> None:
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/rover/joints/{name}")
        joint.CreateBody0Rel().SetTargets([parent])
        joint.CreateBody1Rel().SetTargets([child])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*position))
        joint.CreateLocalRot0Attr(half_turn if turned else Gf.Quatf(1.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
        joint.CreateAxisAttr("Y")
        UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular").CreateTypeAttr("force")

    UsdGeom.Scope.Define(stage, "/rover/joints")
    grey, dark, orange = (0.55, 0.57, 0.6), (0.12, 0.12, 0.13), (0.85, 0.45, 0.1)

    chassis = body("chassis", (0.0, 0.0, 0.0), cfg.chassis_mass)
    box(chassis, "hull", cfg.chassis_size, (0.0, 0.0, 0.0), grey)

    for end, x in (("front", 0.5 * cfg.wheel_base), ("rear", -0.5 * cfg.wheel_base)):
        for side, y in (("left", 0.5 * cfg.wheel_track), ("right", -0.5 * cfg.wheel_track)):
            wheel = body(f"wheel_{end}_{side}", (x, y, cfg.axle_height), cfg.wheel_mass)
            disc(wheel, "tire", cfg.wheel_radius, cfg.wheel_width, (0.0, 0.0, 0.0), dark)
            hinge(f"wheel_{end}_{side}", chassis, wheel, (x, y, cfg.axle_height))

    # The plates of an arm run outside the drum's end caps and inside the wheels.
    plate_y = 0.5 * cfg.drum_width + cfg.scoop_thickness + 0.02
    for end, direction in (("front", 1.0), ("rear", -1.0)):
        turned = direction < 0.0
        pivot = (direction * 0.5 * cfg.chassis_size[0], 0.0, cfg.arm_height)
        arm = body(f"arm_{end}", pivot, cfg.arm_mass, turned)
        for side, y in (("left", plate_y), ("right", -plate_y)):
            box(arm, f"plate_{side}", (cfg.arm_length, 0.02, 0.05), (0.5 * cfg.arm_length, y, 0.0), grey)
        hinge(f"arm_{end}", chassis, arm, pivot, turned)

        axis = (pivot[0] + direction * cfg.arm_length, 0.0, cfg.arm_height)
        drum = body(f"drum_{end}", axis, cfg.drum_mass, turned)
        for side, y in (("left", 1.0), ("right", -1.0)):
            cap_y = y * 0.5 * (cfg.drum_width + cfg.scoop_thickness)
            disc(drum, f"cap_{side}", cfg.drum_radius, cfg.scoop_thickness, (0.0, cap_y, 0.0), orange)
        for scoop in range(cfg.scoop_count):
            points = []
            for segment in range(cfg.scoop_segments + 1):
                fraction = segment / cfg.scoop_segments
                # The angle grows in the digging direction: the rim of a scoop leads and its inner end trails.
                angle = 2.0 * math.pi * scoop / cfg.scoop_count - cfg.scoop_sweep * fraction
                radius = cfg.drum_radius - (cfg.drum_radius - cfg.scoop_inner_radius) * fraction
                points.append((radius * math.cos(angle), -radius * math.sin(angle)))
            for segment, ((x0, z0), (x1, z1)) in enumerate(zip(points[:-1], points[1:])):
                length = math.hypot(x1 - x0, z1 - z0) + cfg.scoop_thickness
                box(
                    drum,
                    f"scoop_{scoop}_{segment}",
                    (length, cfg.drum_width, cfg.scoop_thickness),
                    (0.5 * (x0 + x1), 0.0, 0.5 * (z0 + z1)),
                    orange,
                    pitch=math.atan2(-(z1 - z0), x1 - x0),
                )
        hinge(f"drum_{end}", arm, drum, (cfg.arm_length, 0.0, 0.0))

    stage.GetRootLayer().Save()
