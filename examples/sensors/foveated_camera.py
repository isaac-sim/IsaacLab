# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Explore a cluttered scene through the experimental foveated camera.

The viewer shows the camera's image, the foveated camera's cortical view, covered at launch by a window that shows the
gaze on the viewing sphere beside that view; move or resize that window to see the viewer's own.
Use WASD or the arrow keys to move the camera, and Q/E to lower or raise it.
Drag with the left mouse button, or press I/K and J/L, to steer the gaze.
Below the side panel's Camera Source selector, gaze sliders follow the gaze and set it, a checkbox draws an eyeball at
the camera in the perspective view, and on Newton a foveation slider steps the CMF constant (cmf_a) through
--cmf_a_values. Press H to show or hide the viewer controls.
Use --target to choose where the retina looks at launch.

With --stereo, a Galbot G1 carries two eyes on its head in hybrid binocular gaze: a version, their shared line of
sight, and a vergence, the angle between their lines of sight, move the retinas, and the neck turns after the version.
Only the neck moves; every other joint holds a standing pose. The teacher's labels step both toward the fixation the
controls set. The eyes start free, 6.5 cm apart in front of the robot's face, each drawn as an eyeball. The viewer
opens on a perspective view that draws each eye's line of sight and the fixation point where they meet, and a window
shows both eyes' cortical views. The side panel's sliders set the version and the vergence, a button glides the
fixation onto the next object, checkboxes hide or show that overlay and the eyeballs, and a slider moves the eyes
apart, which changes their disparity; I/J/K/L, or a drag in the eyes' window, turn the version, and U/O converge and
diverge the eyes. The "Galbot G1 lenses" checkbox moves the eyes onto the robot's two lenses, 6 cm apart, where they
have no eyeballs and no separation slider, and clearing it frees them again. On Newton, a foveation slider steps both
eyes' cmf_a through --cmf_a_values. The camera menu also shows each eye.

.. code-block:: bash

    uv run --extra fovi isaaclab example foveated-camera
    uv run --extra fovi isaaclab example foveated-camera --stereo --target banana
    uv run --extra fovi --extra ovrtx isaaclab example foveated-camera renderer=ovrtx --viz newton
    # A large CMF constant gives the matched non-foveated retina, for comparison:
    uv run --extra fovi isaaclab example foveated-camera env.scene.eye.cmf_a_deg=1000
    # Other stops for the foveation slider, with the camera's own cmf_a added:
    uv run --extra fovi isaaclab example foveated-camera --cmf_a_values 0.2,2,20
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import gymnasium as gym
import torch
import warp as wp
from fovi.sensing.projection import gaze_rotation
from isaaclab_fovi.sensors import FoveatedCameraCfg
from isaaclab_fovi.sensors.gaze_controls import eyeball_checkbox
from isaaclab_fovi.sensors.native_grid import GRID_STYLE, native_grid_exit_uv
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, XPBDSolverCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_ov.renderers import OVRTXRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR, retrieve_file_path
from isaaclab.utils.math import (
    convert_camera_frame_orientation_convention,
    create_rotation_matrix_from_view,
    quat_apply,
    quat_apply_inverse,
    quat_from_matrix,
)
from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg, VisualizerCfg

from isaaclab_tasks.utils import preset, setup_preset_cli
from isaaclab_tasks.utils.hydra import resolve_task_config
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

if TYPE_CHECKING:
    # Importing the runtime classes loads USD, which must come from Kit when the selected backends start it.
    from isaaclab_fovi.sensors import FoveatedCamera

    from isaaclab.visualizers import BaseVisualizer

logger = logging.getLogger("isaaclab.examples.foveated_camera")

OFFSET = (0.5, 0.5)
"""Shift of the whole scene [m], which keeps the ground plane's origin marker behind the camera."""
EYE = (OFFSET[0], OFFSET[1], 0.35)
LOOK_AT = (OFFSET[0], OFFSET[1] + 1.0, 0.0)
YCB = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned"
# Docs overview layout: name, USD, azimuth left of centre [deg], distance [m].
OBJECTS = {
    "power_drill": (f"{YCB}/035_power_drill.usd", 80.0, 1.0),
    "foam_brick": (f"{YCB}/061_foam_brick.usd", 74.0, 1.1),
    "cracker_box": (f"{YCB}/003_cracker_box.usd", 64.0, 0.8),
    "banana": (f"{YCB}/011_banana.usd", 52.0, 0.38),
    "pitcher": (f"{YCB}/019_pitcher_base.usd", 40.0, 1.0),
    "tuna_can": (f"{YCB}/007_tuna_fish_can.usd", 30.0, 0.32),
    "sugar_box": (f"{YCB}/004_sugar_box.usd", 24.0, 0.6),
    "bowl": (f"{YCB}/024_bowl.usd", 13.0, 0.85),
    "mustard_bottle": (f"{YCB}/006_mustard_bottle.usd", 2.0, 0.5),
    "master_chef_can": (f"{YCB}/002_master_chef_can.usd", -10.0, 0.95),
    "soup_can": (f"{YCB}/005_tomato_soup_can.usd", -18.0, 0.38),
    "bleach": (f"{YCB}/021_bleach_cleanser.usd", -30.0, 0.85),
    "mug": (f"{YCB}/025_mug.usd", -42.0, 0.5),
    "toy_truck": (f"{ISAACLAB_NUCLEUS_DIR}/Objects/ToyTruck/toy_truck.usd", -54.0, 1.0),
    "marker": (f"{YCB}/040_large_marker.usd", -64.0, 0.4),
    "pudding_box": (f"{YCB}/008_pudding_box.usd", -74.0, 0.7),
    "clamp": (f"{YCB}/051_large_clamp.usd", -86.0, 0.45),
}

# An ideal equidistant fisheye (an OpenCV fisheye without distortion) whose 1024 px image spans 180 degrees.
FOCAL = 512.0 / (math.pi / 2)
FISHEYE = sim_utils.PinholeCameraCfg(
    clipping_range=(0.02, 100.0),
    distortion=sim_utils.OpenCvFisheyeDistortionCfg(fx=FOCAL, fy=FOCAL, cx=511.5, cy=511.5, image_size=(1024, 1024)),
)
PREVIEW_SIZE = 256
COMPARISON_WINDOW = "Foveated camera"
"""Title of the window that shows the viewing sphere beside the foveated camera's cortical view."""
STEREO_WINDOW = "Foveated eyes (left, right)"
"""Title of the window that shows both eyes' cortical views with --stereo."""
GALBOT_G1_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/Galbot/galbot_g1/galbot_g1.usda"
"""The Galbot G1 humanoid, whose head carries the two eyes with --stereo."""
STEREO_BASELINE = 0.065
"""Distance between the free eyes at launch [m], about a person's."""
STEREO_SEPARATION_RANGE = (0.02, 0.3)
"""Smallest and largest distance between the free eyes [m] the side panel's slider sets."""
GALBOT_HEAD_LINK = (
    "OmniChassis/base_link/omni_chassis_base_link/omni_chassis_leg_mount_link/leg_base_link/leg_link1/leg_link2/"
    "leg_link3/leg_link4/leg_link5/leg_end_effector_mount_link/torso_base_link/Head_Golf/torso_base_link/"
    "torso_head_mount_link/head_base_link/head_link1/head_link2"
)
"""Path of the Galbot G1's head link below the robot prim."""
GALBOT_BASE_LINK = "OmniChassis/base_link/omni_chassis_base_link/omni_chassis_leg_mount_link"
"""Path of the Galbot G1's root link, the parent of its base and legs in its joints, below the robot prim."""
GALBOT_BASELINE = 0.06
"""Distance between the Galbot G1's two lenses [m]."""
GALBOT_LENS_CENTRE = (0.098, -0.0493, 0.0)
"""The point between the Galbot G1's lenses in its head link [m]: FOVI-Dex's estimate from the head's mesh, not
measured extrinsics, moved 1 cm forward to just outside this asset's face plate, which reaches 9.4 cm."""
_GALBOT_EYE_TILT = math.radians(15.0)
GALBOT_EYE_ROT = tuple(
    value * math.sqrt(0.5)
    for value in (
        -math.sin(_GALBOT_EYE_TILT / 2),
        math.cos(_GALBOT_EYE_TILT / 2),
        math.sin(_GALBOT_EYE_TILT / 2),
        math.cos(_GALBOT_EYE_TILT / 2),
    )
)
"""Orientation (x, y, z, w) of both eyes in the Galbot G1's head link, ROS convention: optical +Z along the head's +X
and optical +X along its -Z, tilted 15 degrees down toward its +Y."""
FREE_EYE_FORWARD = 0.05
"""How far in front of the Galbot G1's lenses the free eyes sit [m], so their eyeballs clear its face."""
GALBOT_POSE = ((OFFSET[0], OFFSET[1] - 1.5, 0.0), (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))
"""Position [m] and orientation (x, y, z, w) of the Galbot G1, which faces +X, turned to face the objects along +Y. From
1.5 m behind the objects' centre its neck points the eyes within 2 degrees of every object."""
GALBOT_NECK_JOINTS = ("head_joint1", "head_joint2")
"""The neck's joints, pan and tilt: the robot's only joints that move."""
_GALBOT_ARM = (1.036, -1.458, -0.514, 1.116, -0.103, 0.0, 0.014)
GALBOT_BODY_POSE = {
    # Standing tall on nearly straight legs; the middle joint makes up the other two, so the torso stays level.
    "leg_joint1": math.radians(50.0),
    "leg_joint2": math.radians(122.5),
    "leg_joint3": math.radians(72.5),
    # Upper arms at the sides, elbows bent to hold the hands at the waist, wrists straight; the arms mirror each
    # other with the same angles.
    **{f"{side}_arm_joint{i}": angle for side in ("left", "right") for i, angle in enumerate(_GALBOT_ARM, start=1)},
}
"""Angles [rad] at which the Galbot G1's other joints are frozen; joints not named hold the asset's pose."""
GALBOT_JOINT_POS = {"head_joint1": 0.0, "head_joint2": 0.35}
"""The neck's home pose: facing ahead and tilted down as in FOVI-Dex."""
GALBOT_HEAD_SIGNS = (1.0, -1.0)
"""Signs of ``head_joint1`` and ``head_joint2`` for a turn of the eyes to the left and up."""
STEREO_STEER_DEG_PER_S = 15.0
"""How fast I/J/K/L turn the version with --stereo [deg/s]."""
STEREO_VERGE_DEG_PER_S = 3.0
"""How fast U/O change the vergence with --stereo [deg/s]."""
STEREO_VERSION_LIMIT = 88.0
"""Largest version tilt or pan with --stereo [deg], within the fisheye's 180 degree view."""
STEREO_VERGENCE_LIMIT = 25.0
"""Largest vergence with --stereo [deg]: the eyes fixate about 15 cm away."""
STEREO_GLIDE_DEG_PER_S = (20.0, 5.0)
"""How fast the version and the vergence glide to the next object with --stereo [deg/s]; both arrive together."""


def viewing_sphere_rays(screen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Trace the docs' oblique perspective view from behind the camera mount."""
    yaw, pitch = -0.55, 0.5
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    inverse = screen.new_tensor(((cy, sy * sp, -sy * cp), (0, cp, sp), (sy, -cy * sp, cy * cp)))
    eye = inverse @ screen.new_tensor((0, 0, -3)) + screen.new_tensor((0, 0, 0.4))
    rays = torch.cat((screen / 2.16, torch.ones_like(screen[..., :1])), dim=-1) @ inverse.T
    return eye, rays


def outline(mask: torch.Tensor) -> torch.Tensor:
    """A one-pixel inner edge of a projected region."""
    return mask & torch.nn.functional.max_pool2d((~mask)[None, None].float(), 3, 1, 1)[0, 0].bool()


def _cmf_a_values(text: str) -> tuple[float, ...]:
    """Parse comma-separated CMF constants [deg], each positive and finite."""
    try:
        values = tuple(float(value) for value in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}") from None
    if not all(0 < value < math.inf for value in values):
        raise argparse.ArgumentTypeError(f"expected positive, finite CMF constants, got {text!r}")
    return values


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    "--max_steps", type=int, default=-1, help="Number of render frames; -1 runs until the viewer closes."
)
parser.add_argument("--target", choices=OBJECTS, help="Set the initial gaze toward this object.")
parser.add_argument(
    "--stereo", action="store_true", help="Look through two foveated eyes that fixate one point together."
)
parser.add_argument(
    "--cmf_a_values",
    type=_cmf_a_values,
    metavar="DEG,DEG,...",
    help="Comma-separated CMF constants [deg] the foveation slider below the Camera Source selector steps through,"
    " with the camera's own added.",
)
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton"])
args_cli, overrides = setup_preset_cli(parser)
if args_cli.max_steps == 0 or args_cli.max_steps < -1:
    parser.error("--max_steps must be positive or -1.")


def _eye_rotation() -> torch.Tensor:
    """Return the camera mount's OpenGL orientation in the scene frame."""
    rotation = create_rotation_matrix_from_view(torch.tensor([EYE]), torch.tensor([LOOK_AT]), up_axis="Z")
    return quat_from_matrix(rotation)


def _add_clutter(scene_cfg: InteractiveSceneCfg) -> dict[str, tuple[float, float, float]]:
    """Place the docs assets on the ground and return their centres in the scene frame."""
    # USD comes from Kit when the selected backends start it, so it is imported once the simulation has launched.
    from pxr import Usd, UsdGeom

    centres = {}
    for name, (usd, azimuth, distance) in OBJECTS.items():
        stage = Usd.Stage.Open(retrieve_file_path(usd))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        bounds = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
        yaw = math.radians(azimuth + 180.0)
        angle = math.radians(azimuth)
        x = OFFSET[0] - distance * math.sin(angle)
        y = OFFSET[1] + distance * math.cos(angle)
        height = -bounds.GetMin()[2]
        asset = AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=sim_utils.UsdFileCfg(usd_path=usd),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(x, y, height),
                rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
            ),
        )
        setattr(scene_cfg, name, asset)
        centres[name] = (x, y, height + bounds.GetMidpoint()[2])
    return centres


@configclass
class FoveatedSceneCfg(InteractiveSceneCfg):
    """The cluttered fisheye scene from the foveated camera docs."""

    ground = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")
    # Newton cameras read a dome's intensity as linear radiance, while the RTX renderers expect hundreds.
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=preset(
            default=sim_utils.DomeLightCfg(intensity=1.0),
            newton_warp=sim_utils.DomeLightCfg(intensity=1.0),
            ovrtx=sim_utils.DomeLightCfg(intensity=900.0),
            isaacsim_rtx=sim_utils.DomeLightCfg(intensity=900.0),
        ),
    )
    # Keep one body below the ground for Newton's model.
    anchor = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Anchor",
        spawn=sim_utils.CuboidCfg(
            size=(0.01, 0.01, 0.01),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.001),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
    )
    eye = FoveatedCameraCfg(
        prim_path="{ENV_REGEX_NS}/Eye",
        data_types=["rgb"],
        renderer_cfg=MultiBackendRendererCfg(
            default=NewtonWarpRendererCfg(render_order="pixel_priority"),
            newton_warp=NewtonWarpRendererCfg(render_order="pixel_priority"),
            ovrtx=OVRTXRendererCfg(),
            isaacsim_rtx=IsaacRtxRendererCfg(),
        ),
        spawn=FISHEYE,
        foveated_res=128,
        mask_to_sensor_fov=True,
        offset=FoveatedCameraCfg.OffsetCfg(pos=EYE, rot=tuple(_eye_rotation()[0].tolist()), convention="opengl"),
    )


@configclass
class FoveatedExampleCfg(ManagerBasedEnvCfg):
    """A static scene; physics initializes it but never advances."""

    decimation = 1
    actions = {}
    observations = {}
    events = None
    ui_window_class_type = None
    scene: FoveatedSceneCfg = FoveatedSceneCfg(num_envs=1, env_spacing=0.0)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        physics=preset(
            default=NewtonCfg(solver_cfg=XPBDSolverCfg(), use_cuda_graph=False, load_visual_shapes=True),
            isaacsim_rtx=PhysxCfg(),
        ),
        visualizer_cfgs=VisualizerCfg(cameras=[SceneCameraCfg(prim_path="{ENV_REGEX_NS}/Eye")]),
    )


def gaze_toward(centre: tuple[float, float, float], camera_cfg: FoveatedCameraCfg) -> tuple[float, float]:
    """Return tilt and pan in degrees in the camera's optical frame."""
    offset = camera_cfg.offset
    mount = convert_camera_frame_orientation_convention(
        torch.tensor([offset.rot]), origin=offset.convention, target="ros"
    )
    delta = torch.tensor([centre]) - torch.tensor([offset.pos])
    x, y, z = quat_apply_inverse(mount, delta)[0].tolist()
    return -math.degrees(math.atan2(y, math.hypot(x, z))), -math.degrees(math.atan2(x, z))


def camera_comparison(
    camera: FoveatedCamera, overview: FoveatedCamera
) -> tuple[Callable[[], None], Callable[[torch.Tensor], wp.array]]:
    """Draw the lens and gaze on the viewing sphere used in the docs, beside the foveated camera's cortical view."""
    size, gap = PREVIEW_SIZE, 6
    divider = torch.tensor((25, 28, 32, 255), dtype=torch.uint8, device=camera.device).expand(size, gap, -1)

    coords = overview.sampling_coords
    pixels = torch.arange(size, device=camera.device)
    center = (pixels + 0.5) * (2 / size) - 1
    screen = torch.stack(torch.meshgrid(center, center, indexing="xy"), dim=-1)
    retina_disc = screen.square().sum(-1) <= 1
    gl_to_ros = screen.new_tensor((1, -1, -1))
    roll = math.radians(overview.cfg.image_rotation_deg)
    c, s = math.cos(roll), math.sin(roll)
    image_roll = screen.new_tensor(((c, -s, 0), (s, c, 0), (0, 0, 1)))
    eye, observer_rays = viewing_sphere_rays(screen)
    reference_pos, reference_q = (value[:1].clone() for value in camera.get_world_poses(convention="opengl"))
    world_axes = quat_apply(reference_q.expand(3, -1), torch.diag(gl_to_ros))
    lens_color = screen.new_tensor((20, 112, 102))
    gaze_color = screen.new_tensor((36, 84, 157))

    def prepare() -> None:
        overview.set_world_poses(*camera.get_world_poses(convention="opengl"), convention="opengl")
        if overview.supports_batch_update:
            overview.update_batch((overview,), 0.0)

    def compose(image: torch.Tensor) -> wp.array:
        """The view for one RGB cortical-view image of the foveated camera (H, W, 3): the viewing sphere, then that
        image."""
        # The retina may change its foveation at runtime, so its coordinates are read for every frame.
        retina_coords = camera.sampling_coords
        detail = torch.cat((image, torch.full_like(image[..., :1], 255)), dim=-1)

        # Transform the fixed observer into the live camera frame, independently of active gaze.
        position, orientation = camera.get_world_poses(convention="opengl")
        axes = quat_apply_inverse(orientation[:1].expand(3, -1), world_axes) * gl_to_ros
        offset = quat_apply_inverse(reference_q, position[:1] - reference_pos)[0] * gl_to_ros
        origin = (eye - 0.22 * torch.tanh(offset / 0.4)) @ axes
        rays = observer_rays @ axes
        a = rays.square().sum(-1)
        b = (rays * origin).sum(-1)
        discriminant = b.square() - a * (origin.square().sum() - 1)
        root = discriminant.clamp_min(0).sqrt()
        near_t, far_t = (-b - root) / a, (-b + root) / a
        near = origin + near_t[..., None] * rays
        far = origin + far_t[..., None] * rays
        _, near_valid = overview.camera_model.project(((near * gl_to_ros) @ image_roll.T) * gl_to_ros)
        _, far_valid = overview.camera_model.project(((far * gl_to_ros) @ image_roll.T) * gl_to_ros)
        near_hit = (discriminant >= 0) & (near_t > 0) & near_valid
        inside = (discriminant >= 0) & (far_t > 0) & far_valid & ~near_hit
        hit = near_hit | inside

        # The overview texture uses native x/y ordering. Its published image is upright.
        uv, texture_valid = native_grid_exit_uv(far * gl_to_ros, coords)
        texture = overview.data.output["rgb"].torch[0, ..., :3]
        uv = torch.stack((uv[..., 1], 1 - uv[..., 0]), dim=-1)
        ij = (uv * size).nan_to_num().long().clamp(0, size - 1)
        rgb = texture[ij[..., 1], ij[..., 0]].float()
        sampled = inside & texture_valid

        tilt, pan = camera.gaze_angles.torch[0].deg2rad().unbind()
        direction = torch.stack((-tilt.cos() * pan.sin(), -tilt.sin(), tilt.cos() * pan.cos()))
        alignment = (far * direction).sum(-1)
        if retina_coords.style == GRID_STYLE:
            rotation = gaze_rotation(direction, convention="pan_tilt")
            grid, _ = native_grid_exit_uv((far @ rotation) * gl_to_ros, retina_coords)
            radius = torch.linalg.vector_norm(2 * grid - 1, dim=-1)
        else:
            radius = torch.acos(alignment.clamp(-1, 1)) / math.radians(retina_coords.fov / 2)
        in_retina = radius <= 1.0

        # Match the docs: an untextured near shell, a faded peripheral texture, and independent lens/gaze edges.
        texel = 0.72 * rgb + 0.28 * 255
        texel = torch.where(in_retina[..., None], texel, 0.45 * texel + 0.55 * 255)
        shell = torch.where(near_hit, 218.0, 247.0)
        full = torch.where(sampled[..., None], texel, shell[..., None])
        if retina_coords.style == GRID_STYLE:
            cells = torch.floor(grid * 8)
            lines = torch.zeros_like(hit)
            lines[:, 1:] |= (cells[:, 1:] != cells[:, :-1]).any(-1)
            lines[1:, :] |= (cells[1:, :] != cells[:-1, :]).any(-1)
            lattice = sampled & in_retina & lines
            full = torch.where(lattice[..., None], torch.lerp(full, gaze_color, 0.42), full)
        fixation = alignment.masked_fill(~sampled, -torch.inf).argmax()
        row, col = fixation // size, fixation % size
        dot = (pixels[None, :] - col).square() + (pixels[:, None] - row).square() <= 9
        gaze_edge = outline(in_retina) | (dot & (alignment > 0.999))
        full = torch.where((sampled & gaze_edge)[..., None], gaze_color, full)
        full = torch.where(outline(hit)[..., None], lens_color, full)
        full = torch.cat((full.to(torch.uint8), torch.full_like(texture[..., :1], 255)), dim=-1)

        detail = detail.permute(2, 0, 1).unsqueeze(0)
        detail = torch.nn.functional.interpolate(detail, size=(size, size), mode="nearest")[0].permute(1, 2, 0)
        detail[..., :3].masked_fill_(~retina_disc[..., None], 0)
        return wp.from_torch(torch.cat((full, divider, detail), dim=1).contiguous())

    return prepare, compose


@sim_utils.clone
def spawn_fixed_galbot(prim_path: str, cfg: sim_utils.UsdFileCfg, *args, **kwargs):
    """Spawn the Galbot G1 with its base fixed to the world and every joint but the neck's frozen.

    Its articulation root is the asset's top Xform, which is not a rigid body, so ``fix_root_link`` cannot fix it; a
    fixed joint from the world to the root link, below that Xform, holds it instead. Each other moving joint becomes a
    fixed joint with the same bodies, frozen at its angle in :data:`GALBOT_BODY_POSE`: the demo turns only the neck,
    and the legs, arms, grippers and omni-wheels' nearly massless rollers would otherwise shake it.
    """
    from pxr import Gf, Usd, UsdPhysics

    from isaaclab.sim.schemas.schemas import create_world_fixed_joint

    prim = sim_utils.spawn_from_usd.__wrapped__(prim_path, cfg, *args, **kwargs)
    stage = prim.GetStage()
    create_world_fixed_joint(stage.GetPrimAtPath(f"{prim_path}/{GALBOT_BASE_LINK}"), stage)
    for part in list(Usd.PrimRange(prim)):
        if not part.IsA(UsdPhysics.Joint) or part.IsA(UsdPhysics.FixedJoint) or part.GetName() in GALBOT_NECK_JOINTS:
            continue
        joint = UsdPhysics.Joint(part)
        frozen = UsdPhysics.FixedJoint.Define(
            stage, part.GetPath().GetParentPath().AppendChild(f"{part.GetName()}_frozen")
        )
        frozen.CreateBody0Rel().SetTargets(joint.GetBody0Rel().GetTargets())
        frozen.CreateBody1Rel().SetTargets(joint.GetBody1Rel().GetTargets())
        for name in ("LocalPos0", "LocalPos1", "LocalRot1"):
            getattr(frozen, f"Create{name}Attr")(getattr(joint, f"Get{name}Attr")().Get())
        # A joint frozen at an angle keeps its first frame turned by that angle about the joint's axis.
        rot0, angle = joint.GetLocalRot0Attr().Get(), GALBOT_BODY_POSE.get(part.GetName(), 0.0)
        if angle:
            imag = [0.0, 0.0, 0.0]
            imag["XYZ".index(UsdPhysics.RevoluteJoint(part).GetAxisAttr().Get())] = math.sin(angle / 2)
            rot0 = rot0 * Gf.Quatf(math.cos(angle / 2), Gf.Vec3f(*imag))
        frozen.CreateLocalRot0Attr(rot0)
        part.SetActive(False)
    return prim


def eye_layout(separation: float, forward: float = 0.0) -> torch.Tensor:
    """Positions (left, right) [m] of the eyes in their shared mount's ROS frame, from the point between the Galbot G1's
    lenses: ``separation`` apart across their optical axes and ``forward`` along them, shape (2, 3)."""
    return torch.tensor([[-separation / 2, 0.0, forward], [separation / 2, 0.0, forward]])


def add_galbot_eyes(scene_cfg: FoveatedSceneCfg) -> None:
    """Add the Galbot G1 and split the eye into two free eyes on its head, :data:`STEREO_BASELINE` apart and
    :data:`FREE_EYE_FORWARD` in front of its lenses, with the same lens and retina, each marked by an eyeball."""
    position, orientation = GALBOT_POSE
    scene_cfg.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Galbot",
        # Nothing touches the robot, and its base's rollers resting on the ground make the solver diverge.
        spawn=sim_utils.UsdFileCfg(
            func=spawn_fixed_galbot,
            usd_path=GALBOT_G1_USD,
            collision_props={"/.*": [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False)]},
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=position, rot=orientation, joint_pos=GALBOT_JOINT_POS),
        # The USD's drive gains are far too stiff for the neck, which the gaze drives.
        actuators={
            "neck": ImplicitActuatorCfg(
                joint_names_expr=list(GALBOT_NECK_JOINTS), stiffness=40.0, damping=4.0, armature=0.02
            )
        },
    )
    head = f"{{ENV_REGEX_NS}}/Galbot/{GALBOT_HEAD_LINK}"
    in_head = quat_apply(torch.tensor([GALBOT_EYE_ROT]).expand(2, -1), eye_layout(STEREO_BASELINE, FREE_EYE_FORWARD))
    for name, prim, position in zip(
        ("eye", "right_eye"), ("LeftEye", "RightEye"), in_head + torch.tensor(GALBOT_LENS_CENTRE)
    ):
        offset = FoveatedCameraCfg.OffsetCfg(pos=tuple(position.tolist()), rot=GALBOT_EYE_ROT, convention="ros")
        setattr(scene_cfg, name, scene_cfg.eye.replace(prim_path=f"{head}/{prim}", offset=offset, debug_vis=True))


def ros_direction(angles_deg: torch.Tensor) -> torch.Tensor:
    """Line-of-sight directions for (tilt, pan) [deg] in a camera's ROS frame: +Z forward, +Y down."""
    tilt, pan = angles_deg.deg2rad().unbind(-1)
    return torch.stack((-tilt.cos() * pan.sin(), -tilt.sin(), tilt.cos() * pan.cos()), dim=-1)


def ros_angles(direction: torch.Tensor) -> torch.Tensor:
    """(tilt, pan) [deg] of directions in a camera's ROS frame; the inverse of :func:`ros_direction`."""
    x, y, z = direction.unbind(-1)
    return torch.stack((-torch.atan2(y, torch.hypot(x, z)), -torch.atan2(x, z)), dim=-1).rad2deg()


class StereoGaze:
    """The fixation the eyes should take, as a version, their shared line of sight (tilt, pan), and a vergence, the
    angle between their lines of sight, both from the eyes' mount with the head in its home pose.

    The eyes do not turn here: :meth:`fixation` is the world point the version and the vergence pick, and the
    binocular gaze action, led by its teacher, moves the eyes and, in hybrid gaze, the head onto it.
    """

    def __init__(self, left: FoveatedCamera, right: FoveatedCamera, layout: torch.Tensor) -> None:
        """Take the eyes, with the head in its home pose, and their :func:`eye_layout`."""
        self.eyes = (left, right)
        # Copies: the mounts are views of the cameras' buffers, which follow the head as it turns.
        home_quat, home_positions = (value.clone() for value in self.mounts())
        self.home_quat = home_quat
        """The eyes' shared mount (x, y, z, w), ROS convention, shape (1, 4), with the head in its home pose."""
        self.layout = layout.to(home_quat.device)
        """The eyes' positions [m] in their mount's frame from the point between the lenses, shape (2, 3)."""
        self.home_lenses = home_positions.mean(0) - self._turn(home_quat, self.layout).mean(0)
        """The point between the lenses [m] with the head in its home pose."""
        self.version = torch.zeros(2)
        """The shared line of sight (tilt, pan) [deg] from the home mount's optical axis."""
        self.vergence = 0.0
        """The angle between the lines of sight [deg]; zero keeps them parallel."""

    @staticmethod
    def _turn(quat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Turn points, shape (N, 3), from the mount's frame by the mount ``quat``, shape (1, 4)."""
        return quat_apply(quat.expand(len(points), -1), points)

    @property
    def home_positions(self) -> torch.Tensor:
        """The eyes' positions [m] with the head in its home pose, shape (2, 3)."""
        return self.home_lenses + self._turn(self.home_quat, self.layout)

    @property
    def home_centre(self) -> torch.Tensor:
        """The point between the eyes [m] with the head in its home pose."""
        return self.home_positions.mean(0)

    @property
    def separation(self) -> float:
        """The distance between the eyes [m]."""
        return float((self.layout[1] - self.layout[0]).norm())

    def place(self, layout: torch.Tensor) -> None:
        """Move the eyes on the head to an :func:`eye_layout`, wherever the head has turned, and keep the fixation."""
        point = self.fixation()
        quat, positions = self.mounts()
        lenses = positions.mean(0) - self._turn(quat, self.layout).mean(0)
        self.layout = layout.to(quat.device)
        for eye, position in zip(self.eyes, lenses + self._turn(quat, self.layout)):
            eye.set_world_poses(positions=position[None])
        self.look_at(point)

    def mounts(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The eyes' shared mount (x, y, z, w), ROS convention, shape (1, 4), and their positions [m], shape (2, 3)."""
        left, right = self.eyes
        quat = left.update_mount().torch[:1]
        right.update_mount()
        return quat, torch.stack((left.mount_pos_w.torch[0], right.mount_pos_w.torch[0]))

    def toward(self, point: torch.Tensor) -> tuple[torch.Tensor, float]:
        """The version (tilt, pan) [deg] and the vergence [deg] that fixate a world point [m] from the home pose: the
        version bisects the eyes' lines of sight to it, and the vergence is their angle, as the binocular teacher
        labels them."""
        quat, positions = self.home_quat, self.home_positions
        sight = torch.nn.functional.normalize(quat_apply_inverse(quat.expand(2, -1), point.to(quat.device) - positions))
        vergence = math.degrees(math.acos(min(1.0, float((sight[0] * sight[1]).sum()))))
        return ros_angles(sight.sum(0)).cpu(), vergence

    def fixation(self) -> torch.Tensor:
        """The world point [m] the version and the vergence pick: along the version from between the eyes, as far as
        the eyes' two lines of sight meet at the vergence."""
        half = math.radians(max(self.vergence, 0.05)) / 2
        distance = min(self.separation / 2 / math.tan(half), 20.0)
        direction = quat_apply(self.home_quat, ros_direction(self.version.to(self.home_quat.device))[None])[0]
        return self.home_centre + distance * direction

    def look_at(self, point: torch.Tensor) -> None:
        """Fixate a world point [m]."""
        version, vergence = self.toward(point)
        self.set(tuple(version.tolist()), vergence)

    def set(self, version: tuple[float, float] | None = None, vergence: float | None = None) -> None:
        """Set the version (tilt, pan) [deg] or the vergence [deg], within their limits."""
        if version is not None:
            self.version = torch.tensor(version, dtype=torch.float32).clamp(-STEREO_VERSION_LIMIT, STEREO_VERSION_LIMIT)
        if vergence is not None:
            self.vergence = min(max(vergence, 0.0), STEREO_VERGENCE_LIMIT)

    def steer(self, tilt_deg: float, pan_deg: float, vergence_deg: float = 0.0) -> bool:
        """Turn the version by (tilt, pan) [deg] and change the vergence [deg]; return whether either moved."""
        if not tilt_deg and not pan_deg and not vergence_deg:
            return False
        self.set(tuple((self.version + torch.tensor((tilt_deg, pan_deg))).tolist()), self.vergence + vergence_deg)
        return True


def lines_of_sight(
    eyes: tuple[FoveatedCamera, FoveatedCamera],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Each eye's line of sight from its current gaze, as segments (starts, ends), shape (2, 3) each, and the point
    nearest both, where they meet, or None when they do not converge in front of the eyes."""
    starts, directions = [], []
    for eye in eyes:
        quat = eye.update_mount().torch[:1]
        starts.append(eye.mount_pos_w.torch[0])
        directions.append(quat_apply(quat, ros_direction(eye.gaze_angles.torch[:1]))[0])
    (p, q), (u, v) = starts, directions
    # Closest points p + s u and q + t v of the two lines.
    w, b = p - q, float((u * v).sum())
    d, e = float((u * w).sum()), float((v * w).sum())
    denominator = 1.0 - b * b
    s = (b * e - d) / denominator if denominator > 1e-9 else -1.0
    t = (e - b * d) / denominator if denominator > 1e-9 else -1.0
    meeting = None
    lengths = (2.0, 2.0)
    if s > 0 and t > 0:
        meeting = 0.5 * (p + s * u + q + t * v)
        lengths = (s, t)
    starts = torch.stack(starts)
    ends = starts + torch.stack(directions) * starts.new_tensor(lengths)[:, None]
    return starts, ends, meeting


class StereoAnnotations:
    """Draw each eye's line of sight and, where they meet, the binocular fixation in the Newton viewers' perspective
    view."""

    COLOR = (0.0, 0.0, 0.0)
    """Color of the lines of sight and the fixation."""
    FIXATION_RADIUS = 0.008
    """Radius of the sphere at the fixation [m]."""

    def __init__(self, visualizers: list[BaseVisualizer]) -> None:
        self.windows = [newton_window(visualizer) for visualizer in visualizers]
        self.visible = True
        """Whether the viewers show the overlay; the side panel's checkbox toggles it."""
        self._arrays = None  # The logged arrays stay alive until the next frame replaces them.

    def draw(self, eyes: tuple[FoveatedCamera, FoveatedCamera]) -> None:
        if not self.visible:
            for window in self.windows:
                window.log_lines("/foveated/lines_of_sight", None, None, None, hidden=True)
                window.log_points("/foveated/fixation", None, hidden=True)
            return
        starts, ends, meeting = lines_of_sight(eyes)
        colors = starts.new_tensor((self.COLOR, self.COLOR))
        point = (meeting if meeting is not None else ends.mean(0))[None]
        point_color = colors[:1]
        self._arrays = [
            wp.from_torch(array.float().contiguous(), dtype=wp.vec3)
            for array in (starts, ends, colors, point, point_color)
        ]
        starts_wp, ends_wp, colors_wp, point_wp, point_color_wp = self._arrays
        for window in self.windows:
            window.log_lines("/foveated/lines_of_sight", starts_wp, ends_wp, colors_wp)
            window.log_points(
                "/foveated/fixation",
                point_wp,
                radii=self.FIXATION_RADIUS,
                colors=point_color_wp,
                hidden=meeting is None,
            )


def stereo_view(eyes: tuple[FoveatedCamera, FoveatedCamera]) -> Callable[[], wp.array]:
    """Return a function that composes both eyes' cortical views side by side (left, right)."""
    size, gap = PREVIEW_SIZE, 6
    device = eyes[0].device
    divider = torch.tensor((25, 28, 32, 255), dtype=torch.uint8, device=device).expand(size, gap, -1)
    center = (torch.arange(size, device=device) + 0.5) * (2 / size) - 1
    screen = torch.stack(torch.meshgrid(center, center, indexing="xy"), dim=-1)
    outside = screen.square().sum(-1) > 1

    def compose() -> wp.array:
        views = []
        for eye in eyes:
            image = eye.data.output["rgb"].torch[0, ..., :3]
            view = torch.cat((image, torch.full_like(image[..., :1], 255)), dim=-1).permute(2, 0, 1)[None]
            view = torch.nn.functional.interpolate(view, size=(size, size), mode="nearest")[0].permute(1, 2, 0)
            view[..., :3].masked_fill_(outside[..., None], 0)
            views.append(view)
        return wp.from_torch(torch.cat((views[0], divider, views[1]), dim=1).contiguous())

    return compose


def place_stereo_window():
    """A side-panel callback that puts the stereo window in the view's top-right corner once, where it leaves the
    perspective view and its annotations visible; afterwards its size and position are the user's."""
    placed = [False]

    def place(imgui) -> None:
        if placed[0] or imgui.internal.find_window_by_name(STEREO_WINDOW) is None:
            return
        placed[0] = True
        viewport = imgui.get_main_viewport()
        width, height = 2 * PREVIEW_SIZE + 6 + 24, PREVIEW_SIZE + 48
        right = viewport.work_pos.x + viewport.work_size.x
        imgui.set_window_pos(STEREO_WINDOW, imgui.ImVec2(right - width - 12, viewport.work_pos.y + 12))
        imgui.set_window_size(STEREO_WINDOW, imgui.ImVec2(width, height))

    return place


def newton_window(visualizer):
    """The window of a Newton visualizer, which shows the example's view. Isaac Lab's Newton raycast example reaches it
    the same way."""
    return visualizer._viewer


def comparison_image_hovered(imgui, name: str = COMPARISON_WINDOW, edge: float = 8.0) -> bool:
    """Whether the mouse is inside window ``name``'s image: below its title bar and away from its resize edges."""
    window = imgui.get_current_context().hovered_window
    if window is None or str(window.root_window.name) != name:
        return False
    root = window.root_window
    mouse = imgui.get_io().mouse_pos
    left, top = root.pos.x + edge, root.title_bar_rect().max.y
    right, bottom = root.pos.x + root.size.x - edge, root.pos.y + root.size.y - edge
    return left <= mouse.x <= right and top <= mouse.y <= bottom


def cover_view_with_comparison():
    """A side-panel callback that stretches the comparison window over the whole view beside the panel.

    It places the window once it exists, and again only when that view changes size, as while the viewer opens or when
    its window or side panel is resized; otherwise the window's size and position are the user's.
    """
    covered = [None]

    def cover(imgui) -> None:
        # The callback draws inside the side panel, whose right edge is where the view begins.
        viewport = imgui.get_main_viewport()
        left = imgui.get_window_pos().x + imgui.get_window_width()
        width = viewport.work_pos.x + viewport.work_size.x - left
        view = (left, viewport.work_pos.y, width, viewport.work_size.y)
        # Placing a window by name does nothing before its first frame.
        if view == covered[0] or imgui.internal.find_window_by_name(COMPARISON_WINDOW) is None:
            return
        covered[0] = view
        imgui.set_window_pos(COMPARISON_WINDOW, imgui.ImVec2(left, viewport.work_pos.y))
        imgui.set_window_size(COMPARISON_WINDOW, imgui.ImVec2(width, viewport.work_size.y))

    return cover


def main() -> None:
    """Render the docs scene and let the viewer drive the camera."""
    # Config-only registration reuses the standard preset and Hydra override resolver.
    gym.register(
        "FoveatedCameraExample",
        entry_point="isaaclab.envs:ManagerBasedEnv",
        kwargs={"env_cfg_entry_point": FoveatedExampleCfg},
    )
    cfg, _ = resolve_task_config("FoveatedCameraExample", None, overrides=overrides)
    if cfg.scene.eye.renderer_cfg.renderer_type == "ovrtx":
        print("Starting OVRTX. The first frame can take several minutes with a cold shader cache.", flush=True)
    with launch_simulation(cfg, args_cli):
        if args_cli.cmf_a_values is not None:
            # The panel's controls load USD, so they are imported once the simulation has launched.
            from isaaclab_fovi.sensors import ViewerGazeControls

            ViewerGazeControls.cmf_a_values = args_cli.cmf_a_values
        visualizer_types = {v.backend.visualizer_type for v in cfg.sim.visualizer_cfgs}
        if visualizer_types - {"newton"}:
            logger.warning(
                "The foveated-camera example's gaze keys and viewing-sphere window need the Newton visualizer"
                " (--viz newton). With %s, the gaze stays where it starts (see --target).",
                ", ".join(sorted(visualizer_types - {"newton"})),
            )
        if args_cli.stereo:
            run_stereo(cfg)
            return
        sim_utils.create_new_stage()
        sim = sim_utils.SimulationContext(cfg.sim)
        centres = _add_clutter(cfg.scene)
        compare = "newton" in visualizer_types
        if compare:
            cfg.scene.overview = cfg.scene.eye.replace(
                prim_path="{ENV_REGEX_NS}/Overview",
                foveated_res=PREVIEW_SIZE,
                foveated_style="warped_cartesian_as_grid",
                cmf_a_deg=1.0e5,
                retinal_window_fraction=1.0,
                fov_type="circular",
                radius_norm=2.0,
                pool_enabled=False,
                mask_to_sensor_fov=True,
                data_types=["rgb"],
            )
        scene = instantiate(cfg.scene)
        sim.register_interactive_scene(scene)
        sim.reset()
        viewers = [v for v in sim.visualizers if v.cfg.backend.visualizer_type == "newton"]
        camera = scene["eye"]
        angles = torch.zeros(scene.num_envs, 2, device=sim.device)
        if args_cli.target is not None:
            angles[:] = angles.new_tensor(gaze_toward(centres[args_cli.target], cfg.scene.eye))
            camera.set_gaze_angles(angles)
        if viewers:
            prepare, compose = camera_comparison(camera, scene["overview"])
            gaze = GazeSteering(camera, viewers)
            for viewer in viewers:
                viewer.register_ui_callback(cover_view_with_comparison(), position="side")

        last_gaze_update = time.monotonic()
        shown_frame = None  # The viewer's frame of the eye that the comparison window shows.
        shown_state = None  # The gaze and CMF constant it was drawn with.
        frame = 0
        while sim.is_running() and (args_cli.max_steps < 0 or frame < args_cli.max_steps):
            now = time.monotonic()
            if viewers and now - last_gaze_update >= 1 / 30:
                elapsed = min(now - last_gaze_update, 0.05)
                last_gaze_update = now
                viewer = viewers[0]
                tilt = int(viewer.is_key_down("i")) - int(viewer.is_key_down("k"))
                pan = int(viewer.is_key_down("j")) - int(viewer.is_key_down("l"))
                gaze.steer(tilt * 50 * elapsed, pan * 50 * elapsed)
            scene.update(sim.get_physics_dt())
            sim.render()
            if viewers:
                # The comparison is redrawn from the viewer's frame of the eye, only when that frame changes or the
                # gaze or foveation it overlays does. The viewer keeps showing one frame until the eye moves, its gaze
                # or foveation changes; re-rendering in between would show OVRTX's frame-to-frame sampling noise as
                # jitter.
                latest = viewers[0].current_image_view.frame.data
                state = (tuple(camera.gaze_angles.torch[0].tolist()), camera.cfg.cmf_a_deg)
                if latest is not None and (
                    shown_frame is None or state != shown_state or not torch.equal(wp.to_torch(latest), shown_frame)
                ):
                    shown_frame = wp.to_torch(latest).clone()
                    shown_state = state
                    prepare()
                    view = compose(shown_frame[..., :3])
                    for viewer in viewers:
                        newton_window(viewer).log_image(COMPARISON_WINDOW, view)
            if not sim.visualizers:
                # Without a viewer, explicitly request sensor data to render the frame.
                _ = camera.data
            frame += 1


class GazeSteering:
    """Steer the eye's gaze with the mouse and I/J/K/L.

    Left-dragging the viewer steers only the gaze, as I/J/K/L and the gaze sliders do; a drag that starts over
    the viewer's panels stays with them. The viewer itself moves the eye's mount with WASD/QE.
    """

    DRAG_DEG_PER_PIXEL = 0.15
    GAZE_LIMIT_DEG = 85.0
    WINDOW = COMPARISON_WINDOW
    """The window whose image a drag steers the gaze in."""
    STEER_ON_VIEW = True
    """Whether a drag on the bare view steers the gaze too; otherwise the viewer keeps it."""

    def __init__(self, camera: FoveatedCamera, visualizers: list[BaseVisualizer]) -> None:
        self.camera = camera
        self.visualizers = visualizers
        self.drag = [0.0, 0.0]
        self.press_over_panel = False
        for visualizer in visualizers:
            window = getattr(newton_window(visualizer), "renderer", None)
            native = getattr(window, "window", None)
            if native is not None:
                native.push_handlers(on_mouse_press=self._on_mouse_press, on_mouse_drag=self._on_mouse_drag)

    def steer(self, tilt_deg: float, pan_deg: float) -> None:
        """Turn the gaze by (tilt, pan) [deg], starting from wherever the sliders or a drag left it."""
        # Dragging right looks right (negative pan); dragging up looks up.
        pan_deg -= self.drag[0] * self.DRAG_DEG_PER_PIXEL
        tilt_deg += self.drag[1] * self.DRAG_DEG_PER_PIXEL
        self.drag = [0.0, 0.0]
        if not tilt_deg and not pan_deg:
            return
        # The camera's stored angles are writable; set_gaze_angles then publishes them.
        gaze = self.camera.gaze_angles.torch
        gaze.add_(gaze.new_tensor((tilt_deg, pan_deg))).clamp_(-self.GAZE_LIMIT_DEG, self.GAZE_LIMIT_DEG)
        self.camera.set_gaze_angles(gaze)
        for visualizer in self.visualizers:
            # The viewer shows the eye; a new gaze redraws it even while paused.
            visualizer.current_image_view.invalidate()

    def _on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> bool | None:
        """Decide where a left press's drag goes: inside the comparison image or on the bare view it steers the gaze;
        on any other panel, or on the comparison window's title bar or edges, it stays with the panel. Other buttons
        keep their usual handling."""
        from imgui_bundle import imgui
        from pyglet import event
        from pyglet.window import mouse

        if button != mouse.LEFT:
            return None
        self.press_over_panel = imgui.get_io().want_capture_mouse or not self.STEER_ON_VIEW
        if imgui.get_io().want_capture_mouse and comparison_image_hovered(imgui, self.WINDOW):
            self.press_over_panel = False
            # Keep ImGui from taking the press, which would drag the window instead of the gaze.
            return event.EVENT_HANDLED
        return None

    def _on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, modifiers: int) -> bool | None:
        """Collect left drags that started on the view."""
        from pyglet import event
        from pyglet.window import mouse

        if not buttons & mouse.LEFT or self.press_over_panel:
            return None
        self.drag[0] += dx
        self.drag[1] += dy
        return event.EVENT_HANDLED


class StereoSteering(GazeSteering):
    """Steer both eyes: I/J/K/L and drags in the eyes' window turn the version, U/O converge and diverge them, and the
    side panel's sliders set either. A drag on the perspective view stays with the viewer, which orbits its camera.

    The panel's "Gaze to next object" button glides both eyes onto the next object, left to right; steering by hand
    stops the glide. The "Galbot G1 lenses" checkbox moves the eyes onto the robot's lenses, without eyeballs, or back
    in front of its face, where they are free: a checkbox shows their eyeballs and a slider sets the distance between
    them.
    """

    DRAG_DEG_PER_PIXEL = 0.08
    WINDOW = STEREO_WINDOW
    STEER_ON_VIEW = False

    def __init__(
        self,
        stereo: StereoGaze,
        visualizers: list[BaseVisualizer],
        annotations: StereoAnnotations,
        targets: dict[str, torch.Tensor],
        target: str | None = None,
    ) -> None:
        super().__init__(stereo.eyes[0], visualizers)
        self.stereo = stereo
        self.on_lenses = False
        """Whether the eyes sit on the Galbot G1's lenses; otherwise they are free in front of its face."""
        self._free = (stereo.layout.clone(), stereo.eyes[0].shows_eyeball)
        """The free eyes' layout and whether they showed their eyeballs, restored when they leave the lenses."""
        self.annotations = annotations
        self.targets = targets
        """World centres [m] of the objects the button visits, in order."""
        self.target = target
        """The object the eyes glide to or last reached by the button, if any."""
        self._glide: tuple[torch.Tensor, float] | None = None
        """The version and the vergence the eyes glide to."""
        self._start_cmf_a = float(stereo.eyes[0].cfg.cmf_a_deg)
        """The eyes' starting CMF constant [deg], which stays a stop of the foveation slider."""
        for visualizer in visualizers:
            # The viewer offers no hook below its Camera Source selector that draws for every source, so the controls
            # follow its view controls, which end with that selector; without them they go in the side panel.
            window = newton_window(visualizer)
            draw_view_controls = getattr(window, "_view_controls", None)
            if draw_view_controls is None:
                visualizer.register_ui_callback(self._draw_sliders, position="side")
                continue

            def draw_below_camera_source(imgui, draw_view_controls=draw_view_controls) -> None:
                draw_view_controls(imgui)
                self._draw_sliders(imgui)

            window._view_controls = draw_below_camera_source

    def steer(self, tilt_deg: float, pan_deg: float, vergence_deg: float = 0.0, elapsed: float = 0.0) -> None:
        """Turn the version by (tilt, pan) [deg], plus any drag, and change the vergence [deg]; without either, glide
        ``elapsed`` [s] further toward the next object, if the button chose one."""
        pan_deg -= self.drag[0] * self.DRAG_DEG_PER_PIXEL
        tilt_deg += self.drag[1] * self.DRAG_DEG_PER_PIXEL
        self.drag = [0.0, 0.0]
        if self.stereo.steer(tilt_deg, pan_deg, vergence_deg):
            self._glide = None
            self._redraw()
        elif self._glide is not None:
            self._glide_by(elapsed)

    def gaze_to_next_object(self) -> None:
        """Start gliding both eyes onto the object after the current target."""
        names = list(self.targets)
        self.target = names[(names.index(self.target) + 1) % len(names) if self.target in names else 0]
        self._glide = self.stereo.toward(self.targets[self.target])

    def _glide_by(self, elapsed: float) -> None:
        """Move the version and the vergence toward the glide's end, both arriving together."""
        version, vergence = self._glide
        stereo = self.stereo
        to_version, to_vergence = version - stereo.version, vergence - stereo.vergence
        rate_version, rate_vergence = STEREO_GLIDE_DEG_PER_S
        remaining = max(float(to_version.norm()) / rate_version, abs(to_vergence) / rate_vergence)
        fraction = 1.0 if remaining <= elapsed else elapsed / remaining
        stereo.set(tuple((stereo.version + fraction * to_version).tolist()), stereo.vergence + fraction * to_vergence)
        if fraction == 1.0:
            self._glide = None
        self._redraw()

    def _redraw(self) -> None:
        for visualizer in self.visualizers:
            # A view of either eye redraws with the new gaze, even while paused.
            visualizer.current_image_view.invalidate()

    def _draw_sliders(self, imgui) -> None:
        """Draw the version and vergence sliders in the side panel."""
        stereo = self.stereo
        imgui.separator_text("Binocular gaze")
        changed, on_lenses = imgui.checkbox("Galbot G1 lenses", self.on_lenses)
        if imgui.is_item_hovered():
            imgui.set_tooltip(
                "Put the eyes on the robot's lenses, 6 cm apart, without eyeballs; cleared, they are free in front of"
                " its face."
            )
        if changed:
            self.set_on_lenses(on_lenses)
        tilt, pan = stereo.version.tolist()
        limit = STEREO_VERSION_LIMIT
        tilt_changed, tilt = imgui.slider_float("Version tilt", tilt, -limit, limit, "%.1f deg")
        pan_changed, pan = imgui.slider_float("Version pan", pan, -limit, limit, "%.1f deg")
        verge_changed, vergence = imgui.slider_float(
            "Vergence", stereo.vergence, 0.0, STEREO_VERGENCE_LIMIT, "%.2f deg"
        )
        if imgui.is_item_hovered():
            imgui.set_tooltip("The angle between the eyes' lines of sight; zero keeps them parallel.")
        if imgui.button("Center version"):
            tilt, pan, tilt_changed = 0.0, 0.0, True
        imgui.same_line()
        if imgui.button("Parallel"):
            vergence, verge_changed = 0.0, True
        if tilt_changed or pan_changed or verge_changed:
            self._glide = None
            stereo.set((tilt, pan), vergence)
            self._redraw()
        if imgui.button("Gaze to next object"):
            self.gaze_to_next_object()
        if self.target is not None:
            imgui.same_line()
            imgui.text(f"{'->' if self._glide is not None else 'at'} {self.target.replace('_', ' ')}")
        _, self.annotations.visible = imgui.checkbox("Show gaze overlay", self.annotations.visible)
        if imgui.is_item_hovered():
            imgui.set_tooltip("Draw the eyes' lines of sight and the fixation in the perspective view.")
        if not self.on_lenses:
            self._draw_free_eyes(imgui)
        self._draw_foveation(imgui)
        imgui.text("I/J/K/L: version   U/O: vergence")

    def _draw_free_eyes(self, imgui) -> None:
        """Draw the eyeballs' checkbox and the slider for the distance between the eyes."""
        eyes = self.stereo.eyes
        changed, shown = eyeball_checkbox(
            imgui,
            "Show eyeballs",
            eyes[0].shows_eyeball,
            eyes[0].eyeball_available,
            "Draw an eyeball at each eye in the perspective view, turned with its gaze.",
        )
        if changed:
            for eye in eyes:
                eye.set_debug_vis(shown)
        low, high = (1000 * value for value in STEREO_SEPARATION_RANGE)
        changed, separation = imgui.slider_float("Eye separation", 1000 * self.stereo.separation, low, high, "%.0f mm")
        if imgui.is_item_hovered():
            imgui.set_tooltip(
                "The distance between the eyes, which sets their disparity. The fixation stays where it is."
            )
        if changed:
            self._glide = None
            self.stereo.place(eye_layout(separation / 1000, FREE_EYE_FORWARD))
            self._redraw()

    def set_on_lenses(self, on_lenses: bool) -> None:
        """Move the eyes onto the Galbot G1's lenses and hide their eyeballs, or back to where the free eyes were."""
        if on_lenses == self.on_lenses:
            return
        eyes = self.stereo.eyes
        if on_lenses:
            self._free = (self.stereo.layout.clone(), eyes[0].shows_eyeball)
            layout, shown = eye_layout(GALBOT_BASELINE), False
        else:
            layout, shown = self._free
        self.on_lenses = on_lenses
        self._glide = None
        self.stereo.place(layout)
        for eye in eyes:
            eye.set_debug_vis(shown)
        self._redraw()

    def _draw_foveation(self, imgui) -> None:
        """Draw the CMF constant both eyes share: a slider over the foveation slider's stops where the renderer can
        change the retina while it runs, and otherwise the fixed value."""
        # The panel's controls load USD, so they are imported once the simulation has launched.
        from isaaclab_fovi.sensors import ViewerGazeControls

        eyes = self.stereo.eyes
        current = float(eyes[0].cfg.cmf_a_deg)
        if not eyes[0].supports_runtime_cmf_a:
            imgui.text(f"Foveation: cmf_a {current:g} deg (fixed)")
            if imgui.is_item_hovered():
                imgui.set_tooltip("Only the Newton Warp renderer changes the retina while it runs.")
            return
        values = sorted({float(value) for value in ViewerGazeControls.cmf_a_values} | {self._start_cmf_a, current})
        changed, index = imgui.slider_int(
            "Foveation", values.index(current), 0, len(values) - 1, f"cmf_a {current:g} deg"
        )
        if imgui.is_item_hovered():
            imgui.set_tooltip("Both eyes. Smaller cmf_a concentrates the samples at the fixation; larger spreads them.")
        if changed and values[index] != current:
            for eye in eyes:
                eye.set_cmf_a(values[index])
            self._redraw()


def match_gltf_colors(sim: sim_utils.SimulationContext, visualizers: list[BaseVisualizer]) -> None:
    """Give each Newton shape the base color of its glTF material, in every Newton model: the physics' on Newton, and
    each Newton viewer's, which on PhysX is a model of its own.

    Isaac Lab's Newton import takes shape colors from OmniPBR materials only, so shapes with glTF materials, as most of
    the Galbot G1's are, keep Newton's palette. The viewers and the Newton cameras read the model's colors as they draw.
    """
    from pxr import UsdShade

    owners = [sim.backend_manager, *visualizers]
    models = [getattr(getattr(owner, "backend", None), "model", None) for owner in owners]
    for model in {id(model): model for model in models if model is not None}.values():
        if getattr(model, "shape_color", None) is None:
            continue
        colors = model.shape_color.numpy()
        for index, label in enumerate(model.shape_label):
            prim = sim.stage.GetPrimAtPath(label)
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0] if prim else None
            shader = material.ComputeSurfaceSource("mdl")[0] if material else None
            factor = shader.GetInput("base_color_factor") if shader else None
            if factor and factor.Get() is not None:
                # The factor is linear; the model holds sRGB.
                colors[index] = [12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in factor.Get()]
        model.shape_color.assign(colors)


def run_stereo(cfg: FoveatedExampleCfg) -> None:
    """Look through two eyes on a Galbot G1's head in hybrid binocular gaze, free in front of its face or on its
    lenses: steer their fixation, show their cortical views and draw their lines of sight."""
    # The gaze terms and the environment load USD, so they are imported once the simulation has launched.
    from isaaclab_fovi.mdp import BinocularGazeActionCfg, GazeRigCfg, binocular_gaze_state

    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.envs.manager_based_env_cfg import DefaultEventManagerCfg
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg

    add_galbot_eyes(cfg.scene)
    # From beyond the objects and to one side, facing the robot's head over the scene.
    view = PerspectiveCameraCfg(
        eye=(OFFSET[0] + 2.3, OFFSET[1] + 1.1, 2.0), lookat=(OFFSET[0] - 0.1, OFFSET[1] - 0.3, 0.55)
    )
    centres = _add_clutter(cfg.scene)
    for visualizer_cfg in cfg.sim.visualizer_cfgs:
        # The viewer opens on the scene, where it draws the lines of sight; its camera menu offers each eye.
        visualizer_cfg.cameras = [
            view,
            SceneCameraCfg(prim_path=cfg.scene.eye.prim_path),
            SceneCameraCfg(prim_path=cfg.scene.right_eye.prim_path),
        ]
    # Physics steps for the gaze action: at 120 Hz with a 30 Hz action, without gravity, which would topple the
    # free-standing Galbot. Newton's MuJoCo solver drives its head joints.
    cfg.decimation = 4
    cfg.sim.dt = 1 / 120
    cfg.sim.render_interval = 4
    cfg.sim.gravity = (0.0, 0.0, 0.0)
    if isinstance(cfg.sim.physics, NewtonCfg):
        cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(), load_visual_shapes=True)

    @configclass
    class ActionsCfg:
        # The Galbot's neck turns after the version, carrying the eyes, on its lenses or not.
        gaze = BinocularGazeActionCfg(
            asset_name="eye",
            right_asset_name="right_eye",
            mode="hybrid",
            rig=GazeRigCfg(asset_name="robot", joint_names=GALBOT_NECK_JOINTS, joint_signs=GALBOT_HEAD_SIGNS),
        )

    @configclass
    class ObservationsCfg:
        @configclass
        class PolicyCfg(ObservationGroupCfg):
            gaze = ObservationTermCfg(func=binocular_gaze_state)

        policy = PolicyCfg()

    cfg.actions = ActionsCfg()
    # A manager-based environment needs an observation group, which the example does not read, and its reset events.
    cfg.observations = ObservationsCfg()
    cfg.events = DefaultEventManagerCfg()
    env = ManagerBasedEnv(cfg)
    env.reset()
    sim, scene = env.sim, env.scene
    viewers = [v for v in sim.visualizers if v.cfg.backend.visualizer_type == "newton"]
    match_gltf_colors(sim, viewers)
    gaze = env.action_manager.get_term("gaze")
    point = torch.zeros(env.num_envs, 3, device=env.device)
    labels = torch.zeros(env.num_envs, 4, device=env.device)
    point_wp, labels_wp = wp.from_torch(point, dtype=wp.vec3f), wp.from_torch(labels)
    # Let the Galbot's head settle in its home pose before the fixation's frame is read from it.
    for _ in range(10):
        env.step(torch.zeros(env.num_envs, 3, device=env.device))

    stereo = StereoGaze(scene["eye"], scene["right_eye"], eye_layout(STEREO_BASELINE, FREE_EYE_FORWARD))
    # The objects in the scene's order, from left to right of the eyes.
    targets = {name: torch.tensor(centre, device=sim.device) + scene.env_origins[0] for name, centre in centres.items()}
    if args_cli.target is not None:
        stereo.look_at(targets[args_cli.target])
    else:
        # Fixate 1 m straight ahead.
        stereo.set((0.0, 0.0), math.degrees(2 * math.atan(stereo.separation / 2)))
    if viewers:
        annotations = StereoAnnotations(viewers)
        steering = StereoSteering(stereo, viewers, annotations, targets, args_cli.target)
        compose = stereo_view(stereo.eyes)
        for viewer in viewers:
            viewer.register_ui_callback(place_stereo_window(), position="side")

    last_update = time.monotonic()
    shown_state = None  # The gazes and foveation the eyes' window was drawn with.
    frame = 0
    while sim.is_running() and (args_cli.max_steps < 0 or frame < args_cli.max_steps):
        now = time.monotonic()
        if viewers and now - last_update >= 1 / 30:
            elapsed = min(now - last_update, 0.05)
            last_update = now
            viewer = viewers[0]
            tilt = int(viewer.is_key_down("i")) - int(viewer.is_key_down("k"))
            pan = int(viewer.is_key_down("j")) - int(viewer.is_key_down("l"))
            converge = int(viewer.is_key_down("u")) - int(viewer.is_key_down("o"))
            step = STEREO_STEER_DEG_PER_S * elapsed
            steering.steer(tilt * step, pan * step, converge * STEREO_VERGE_DEG_PER_S * elapsed, elapsed)
        # The teacher's labels step the eyes, and in hybrid gaze the head, toward the fixation; an unseen point holds
        # them still.
        point.copy_(stereo.fixation()[None])
        gaze.teacher_labels(point_wp, labels_wp)
        env.step(labels[:, :3] * labels[:, 3:])
        if viewers:
            annotations.draw(stereo.eyes)
            # Redraw the eyes' window only when what it shows changes; re-rendering a still view would show OVRTX's
            # frame-to-frame sampling noise as jitter.
            state = tuple(
                (tuple(eye.gaze_angles.torch[0].tolist()), tuple(eye.mount_pos_w.torch[0].tolist()), eye.cfg.cmf_a_deg)
                for eye in stereo.eyes
            )
            if state != shown_state:
                shown_state = state
                view = compose()
                for viewer in viewers:
                    newton_window(viewer).log_image(STEREO_WINDOW, view)
        else:
            # Without a viewer, explicitly request sensor data to render the frame.
            for eye in stereo.eyes:
                _ = eye.data
        frame += 1


if __name__ == "__main__":
    main()
