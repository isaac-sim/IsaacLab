# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive hydroelastic tactile wheel demo with Flexiv Rizon 4s and Sharpa Wave.

A fixed horizontal 5-ring tactile wheel sits in front of a Flexiv Rizon 4s + Sharpa Wave robot holding
a pointing pose with the **index fingertip flat on the active ring**. Switch rings to explore five
robotic tactile sensing applications on a live 240x240 :class:`~isaaclab_newton.sensors.TactileSensor`
deformation map:

- **Ring 0 (Pattern decoding)**: raised ``ISAAC LAB 3`` embossed text (cf. Schneider et al., NeurIPS 2026).
- **Ring 1 (Holes & gaps)**: blind pits, axial keyway slots, and circumferential grooves.
- **Ring 2 (Precision assembly)**: hex/Phillips/Torx/slotted fastener heads, spur gears, PCB traces/vias,
  QFP ICs, and micro-pin headers.
- **Ring 3 (Surface textures)**: diamond knurl, one-way sawtooth ratchet, and helical thread.
- **Ring 4 (Human-Robot Interaction)**: 72 BPM radial artery pulse (cf. Almheiri et al., SII 2026) at
  ``0 deg`` and a synthetic Gabor ulnar-loop fingerprint relief at ``180 deg``.

Controls (click the Newton GL window first): ``1``..``5`` or ``left``/``right`` select ring, ``up``/``down``
adjust press depth (hold ``shift`` for fine steps), ``s`` toggles wheel spin. The side panel resets the camera,
flips Ring 4, sets the tactile colorbar range, and tunes the wheel/pad ``k_h`` ratio.

.. code-block:: bash

    uv run isaaclab demo tactile-wheel
    uv run isaaclab demo tactile-wheel --auto_demo
    uv run isaaclab demo tactile-wheel --ring 4
    uv run isaaclab demo tactile-wheel --colorbar_max_mm 3
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Callable
from dataclasses import MISSING, dataclass
from typing import ClassVar

import numpy as np
import torch
import trimesh
import warp as wp
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import HydroelasticSDFCfg, MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sensors import (
    HydroelasticPadSpec,
    TactileSensorCfg,
    TaxelLayout,
    colorize_deformation_map,
    load_taxel_layout,
    make_hydroelastic_pad_hook,
)
from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonCollisionCfg, NewtonSDFCollisionCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonGLVisualizer
from newton import ModelFlags
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from pxr import Gf, Sdf, Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.physics import CollisionGroupCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg, apply_articulation_root_properties
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.sim.spawners.spawner_cfg import RigidObjectSpawnerCfg
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.math import quat_from_matrix
from isaaclab.visualizers import VisualizerCfg

from isaaclab_assets import FLEXIV_RIZON4S_SHARPA_WAVE_CFG, load_flexiv_rizon4s_sharpa_wave_assets

logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ring", type=int, default=0, choices=range(5), help="Starting ring index (0..4).")
parser.add_argument("--pool_size", type=int, default=1, choices=(1, 2, 4), help="2D max-pooling factor on 240x240 map.")
parser.add_argument("--auto_demo", action="store_true", help="Cycle the index finger across all five rings.")
parser.add_argument("--max_steps", type=int, default=-1, help="Stop after this many steps; negative runs forever.")
parser.add_argument(
    "--colorbar_max_mm",
    type=float,
    default=1.4,
    help="Indentation [mm] shown as the brightest tactile color; deeper is clipped. Adjustable live in the side panel.",
)
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton"])
args_cli = parser.parse_args()
if args_cli.max_steps == 0 or args_cli.max_steps < -1:
    parser.error("--max_steps must be positive or -1.")
if not 0.2 <= args_cli.colorbar_max_mm <= 5.0:
    parser.error("--colorbar_max_mm must be in [0.2, 5.0].")

# ---------------------------------------------------------------------------
# User-facing simulation & hydroelastic defaults
# ---------------------------------------------------------------------------

SIM_DT = 1.0 / 60.0
PAD_KH = 2.0e7  # Compliant elastomer pad pressure gradient [Pa/m] (~2 N at 1 mm over 1 cm^2)
PAD_MU = 0.12  # Low sliding friction so the pad can slide over the wheel
WHEEL_KH = 2.0e8  # Wheel rings [Pa/m], 10x the pad so the pad takes most of the indentation
WHEEL_MU = 0.12  # Wheel surface friction
CAMERA_EYE = (0.71, 0.0, 0.330)
CAMERA_LOOKAT = (0.55, 0.0, 0.264)


def main() -> None:
    """Run the interactive 5-ring tactile wheel demo."""
    assets = load_flexiv_rizon4s_sharpa_wave_assets()
    index_layout = load_taxel_layout(assets.taxel_layouts_path, prefix="finger")

    sim_cfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        device=args_cli.device or "cuda:0",
        visualizer_cfgs=VisualizerCfg(
            eye=CAMERA_EYE,
            lookat=CAMERA_LOOKAT,
            backend=NewtonGLBackendCfg(
                enable_shadows=True,
                enable_sky=True,
                sky_upper_color=(0.03, 0.04, 0.06),
                sky_lower_color=(0.08, 0.10, 0.14),
                light_color=(1.0, 0.97, 0.92),
            ),
        ),
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                cone="elliptic",
                ls_iterations=50,
                integrator="implicitfast",
                use_mujoco_contacts=False,
                nconmax=1024,
                njmax=2400,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(
                sdf_hydroelastic_config=HydroelasticSDFCfg(),
            ),
            # 8 substeps (~2 ms each) and re-colliding every substep keep the soft pad
            # stable against the stiff spinning wheel. 0 would collide once per frame.
            num_substeps=8,
            collision_decimation=1,
            use_cuda_graph=True,
        ),
    )

    # Pointing hand posture: index finger straight & flat; other fingers and thumb curled clear of the wheel.
    arm_seed_rad = np.radians([0.0, 20.0, 0.0, 100.0, 0.0, 60.0, 0.0])
    init_joints = {
        **{f"joint{i + 1}": float(val) for i, val in enumerate(arm_seed_rad)},
        "right_index_MCP_FE": 0.0,
        "right_index_MCP_AA": 0.0,
        "right_index_PIP": 0.0,
        "right_index_DIP": 0.0,
        "right_thumb_CMC_FE": math.radians(-8.0),
        "right_thumb_CMC_AA": math.radians(15.0),
        "right_thumb_MCP_FE": math.radians(35.0),
        "right_thumb_MCP_AA": 0.0,
        "right_thumb_IP": math.radians(55.0),
        **{f"right_{f}_MCP_FE": math.radians(78.0) for f in ("middle", "ring", "pinky")},
        **{f"right_{f}_MCP_AA": 0.0 for f in ("middle", "ring", "pinky")},
        **{f"right_{f}_PIP": math.radians(88.0) for f in ("middle", "ring", "pinky")},
        **{f"right_{f}_DIP": math.radians(65.0) for f in ("middle", "ring", "pinky")},
        "right_pinky_CMC": math.radians(10.0),
    }
    # Critically damped (zeta = 1) arm gains, tuned without rotor inertia: the asset's lighter damping and the
    # USD's large arm armature (up to 3.17) both make the arm overshoot after each phase of a ring change.
    arm_actuators = FLEXIV_RIZON4S_SHARPA_WAVE_CFG.actuators
    robot_cfg = FLEXIV_RIZON4S_SHARPA_WAVE_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=FLEXIV_RIZON4S_SHARPA_WAVE_CFG.spawn.replace(usd_path=str(assets.usd_path)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_joints),
        actuators={
            **arm_actuators,
            "shoulder": arm_actuators["shoulder"].replace(damping={"joint1": 284.6, "joint2": 470.2}, armature=0.0),
            "elbow": arm_actuators["elbow"].replace(damping={"joint3": 159.4, "joint4": 220.8}, armature=0.0),
            "wrist": arm_actuators["wrist"].replace(
                stiffness=1800.0, damping={"joint5": 44.5, "joint6": 44.0, "joint7": 31.1}, armature=0.0
            ),
            "hand": arm_actuators["hand"].replace(joint_names_expr=["right_(thumb|middle|ring|pinky)_.*"]),
            # The probing finger is held stiff like a test-rig indenter; with Sharpa's softer gains and larger
            # armature from the USD, the wheel imprints shrink from ~1.6 mm to ~0.3 mm.
            "index": ImplicitActuatorCfg(
                joint_names_expr=["right_index_.*"], stiffness=96.0, damping=1.2, armature=2.0e-4
            ),
        },
    )

    ring_specs = TactileWheelBuilder.RING_SPECS
    hri_ring = TactileWheelBuilder.HRI_RING
    scene_cfg = TactileWheelSceneCfg(
        num_envs=1,
        env_spacing=2.0,
        robot=robot_cfg,
        tactile_index=TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*/right_index_elastomer/index_pad",
            filter_shape_prim_expr=[
                f"{{ENV_REGEX_NS}}/Wheel/ring_[0-{len(ring_specs) - 1}]/mesh",
                f"{{ENV_REGEX_NS}}/Wheel/ring_{hri_ring}_artery/mesh",
                f"{{ENV_REGEX_NS}}/Wheel/ring_{hri_ring}_fingerprint/mesh",
            ],
            taxel_points=index_layout.points,
            taxel_normals=index_layout.normals,
            reference_search=0.002,
            grid_shape=index_layout.grid_shape,
            grid_mask=index_layout.mask,
            pool_size=args_cli.pool_size,
        ),
    )
    scene_cfg.wheel.spawn = TactileWheelSpawnerCfg()

    # The USD fingertip collider is rigid. Replace it with a hydroelastic pad
    # (mesh + SDF) so the tactile sensor gets a pressure field from contact.
    attach_index_pad = make_hydroelastic_pad_hook(
        [
            HydroelasticPadSpec(
                body_suffix="right_index_elastomer",
                mesh_path=assets.finger_mesh_path,
                sdf_path=assets.finger_sdf_path,
                shape_name="index_pad",
                kh=PAD_KH,
                # Gap and solimp must match the wheel's colliders.
                gap=TactileWheelBuilder.CONTACT_GAP_M,
                mu=PAD_MU,
                disable_shape_substring="elastomer_HB1",
                solimp=TactileWheelBuilder.SOLIMP,
                priority=1,
            ),
        ]
    )

    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        with newton_builder_world_hook(attach_index_pad):
            scene: InteractiveScene = instantiate(scene_cfg, sim)
            sim.reset()

        robot = scene["robot"]
        wheel = scene["wheel"]
        tactile = scene["tactile_index"]
        for asset in (robot, wheel):
            asset.write_joint_position_to_sim_index(position=asset.data.default_joint_pos.torch)
            asset.write_joint_velocity_to_sim_index(velocity=asset.data.default_joint_vel.torch)
        scene.reset()
        sim.forward()

        ring_hover_q, ring_press_q = _solve_ring_arm_targets(
            sim,
            robot,
            scene_cfg.wheel,
            index_layout,
            hover_clearance_mm=TactileWheelController.HOVER_CLEARANCE_MM,
            press_max_mm=TactileWheelController.PRESS_MAX_MM,
        )
        controller = TactileWheelController(
            sim,
            robot,
            wheel,
            ring_hover_q,
            ring_press_q,
            start_ring=args_cli.ring,
            colorbar_max_mm=args_cli.colorbar_max_mm,
        )

        # Initialize the robot hovering above the starting ring, then lower smoothly into contact.
        q_start = robot.data.default_joint_pos.torch.clone()
        q_start[0, controller.arm_joint_ids] = torch.as_tensor(
            ring_hover_q[args_cli.ring], dtype=q_start.dtype, device=robot.device
        )
        robot.write_joint_position_to_sim_index(position=q_start)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_start))
        sim.forward()
        lower_steps = 15  # ~0.25 s ramp from hover into contact
        for i in range(lower_steps):
            frac = (i + 1) / lower_steps
            depth_mm = (1.0 - frac) * -controller.HOVER_CLEARANCE_MM + frac * controller.press_mm
            controller.apply_arm_target(controller.arm_target_rad(args_cli.ring, depth_mm))
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(SIM_DT)

        # Written by the main loop each step and read by the viewer's side-panel callback.
        latest_peak_mm = 0.0
        latest_img: np.ndarray | None = None
        gl_vis = next((v for v in sim.visualizers if isinstance(v, NewtonGLVisualizer)), None)  # None when headless
        if gl_vis is not None:
            # The demo's controls (s, arrow keys) would otherwise also move the camera.
            gl_vis.set_camera_keys_enabled(False)

            def _draw_side_panel(imgui) -> None:
                if imgui.button("Reset camera"):
                    gl_vis.set_camera_view(CAMERA_EYE, CAMERA_LOOKAT)
                imgui.separator()
                controller.draw_ui(imgui)
                if latest_img is not None:
                    gl_vis.log_image("Index Tactile Sensor", latest_img)

            gl_vis.register_ui_callback(_draw_side_panel, position="side")

        step = 0
        # Full 360-deg revolution on each spinning ring plus the ring-to-ring glide time.
        auto_demo_ring_steps = round((360.0 / controller.RING_SPEED_DEG_S + controller.TRANSIT_DURATION_S) / SIM_DT)
        log_steps = round(1.0 / SIM_DT)  # Log once per simulated second
        next_wall = time.perf_counter() + SIM_DT
        while sim.is_running() and (args_cli.max_steps < 0 or step < args_cli.max_steps):
            if args_cli.auto_demo:
                target_ring = (args_cli.ring + step // auto_demo_ring_steps) % len(ring_specs)
                controller.select_ring(target_ring)
                if target_ring == hri_ring and step % auto_demo_ring_steps == auto_demo_ring_steps // 2:
                    controller.toggle_ring4_station()
            elif gl_vis is not None:
                controller.poll_keyboard(gl_vis, SIM_DT)

            controller.step(SIM_DT)
            scene.write_data_to_sim()
            sim.step()
            step += 1
            scene.update(SIM_DT)

            should_log = step % log_steps == 0
            # Reading the tactile map waits on the GPU, so headless runs only do it on log steps.
            if gl_vis is not None or should_log:
                deform_m = tactile.data.deformation_map.torch[0, 0].cpu().numpy()
                valid_map = tactile.data.valid_map.torch[0, 0].cpu().numpy()
                latest_peak_mm = float(np.where(valid_map, deform_m, 0.0).max() * 1.0e3)

            if gl_vis is not None:
                name = ring_specs[controller.active_ring].name
                caption = f"Ring {controller.active_ring}: {name}"
                latest_img = _render_tactile_image(deform_m, valid_map, controller.colorbar_max_mm * 1.0e-3, caption)
                rem = next_wall - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)
                next_wall = max(next_wall + SIM_DT, time.perf_counter() + SIM_DT)

            if should_log:
                logger.info(
                    "step=%d ring=%d (%s) press=%.1f mm peak=%.2f mm",
                    step,
                    controller.active_ring,
                    ring_specs[controller.active_ring].name,
                    controller.press_mm,
                    latest_peak_mm,
                )

            # Print after the first full step so its kernel-load logs do not bury the controls.
            if step == 1 and gl_vis is not None and not args_cli.auto_demo:
                rule = "_" * 88
                print(
                    f"\n{rule}\n"
                    "Tactile wheel ready. Click the viewer window, then:\n"
                    "  1-5 or Left/Right   select a ring\n"
                    "  Up/Down             set press depth (hold Shift for fine steps)\n"
                    "  S                   toggle wheel spin\n"
                    "The side panel resets the camera, flips Ring 4, sets the colorbar range, and tunes k_h.\n"
                    f"{rule}\n",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# Scene configuration, IK target solver, and interactive controller
# ---------------------------------------------------------------------------


@configclass
class TactileWheelSceneCfg(InteractiveSceneCfg):
    """Scene with the welded 5-ring tactile wheel, pointing Rizon+Sharpa robot, and index TactileSensor."""

    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(color=(0.04, 0.05, 0.07)),
    )
    robot: ArticulationCfg = MISSING
    wheel: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Wheel",
        spawn=MISSING,
        # Wheel local frame: X_wheel = -Y_world (UP on tactile image), Y_wheel = +X_world (+theta -> LEFT->RIGHT),
        # Z_wheel = +Z_world (top surface at theta = +pi/2), i.e. -90 deg about world Z.
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.56, 0.0, 0.24),
            rot=(0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        actuators={
            "ring_spin": ImplicitActuatorCfg(
                joint_names_expr=["ring_.*_spin"],
                stiffness=25.0,
                damping=0.8,
                armature=0.002,
                joint_effort_limit=10.0,
                joint_velocity_limit=20.0,
            ),
            "artery_pulse": ImplicitActuatorCfg(
                joint_names_expr=["ring_.*_pulse"],
                stiffness=25000.0,
                damping=120.0,
                armature=0.05,
                joint_effort_limit=200.0,
                joint_velocity_limit=2.0,
            ),
        },
    )
    tactile_index: TactileSensorCfg = MISSING
    # Each group ignores the groups in ``filtered_groups``. Net effect: only the index pad and the wheel's rings and
    # attachments touch. The core shaft ignores the pad, and the pad ignores the rest of its own robot.
    collision_filter: dict[str, CollisionGroupCfg] = {
        "wheel": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Wheel/.*",),
            filtered_groups=("wheel", "robot"),
        ),
        "wheel_core": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Wheel/core_base/.*",),
            filtered_groups=("index_pad",),
        ),
        "robot": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Robot/(?!.*/index_pad$).*",),
            filtered_groups=("wheel", "index_pad"),
        ),
        "index_pad": CollisionGroupCfg(
            prim_path_exprs=("{ENV_REGEX_NS}/Robot/.*/right_index_elastomer/index_pad",),
            filtered_groups=("robot", "wheel_core"),
        ),
    }


def _solve_ring_arm_targets(
    sim: sim_utils.SimulationContext,
    robot: Articulation,
    wheel_cfg: ArticulationCfg,
    layout: TaxelLayout,
    *,
    hover_clearance_mm: float,
    press_max_mm: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Solve hover and deep-press 7-DoF arm targets per ring with ``DifferentialIKController``."""
    pad_row, pad_col = 120, 165  # Taxel at the centre of the flat palmar face (columns 120..210)
    tangent_half_span = 15  # Columns either side of the centre used to measure the pad's surface direction
    limit_margin_rad = 0.06  # Keep solutions this far inside the arm's joint limits
    max_iters = 40
    pos_tol_m = 5.0e-5
    ori_tol_rad = 1.0e-3

    # Build the pad's local frame (along-column tangent, along-row tangent, outward normal) at the centre taxel.
    grid_pts = np.full((*layout.grid_shape, 3), np.nan, dtype=np.float64)
    grid_nrm = np.full((*layout.grid_shape, 3), np.nan, dtype=np.float64)
    grid_pts[layout.mask] = layout.points
    grid_nrm[layout.mask] = layout.normals
    pad_center_local = grid_pts[pad_row, pad_col].copy()
    n_local = grid_nrm[pad_row, pad_col] / np.linalg.norm(grid_nrm[pad_row, pad_col])
    col_local = grid_pts[pad_row, pad_col + tangent_half_span] - grid_pts[pad_row, pad_col - tangent_half_span]
    col_local = col_local - np.dot(col_local, n_local) * n_local
    col_local /= np.linalg.norm(col_local)
    r_pad_in_body = np.column_stack([col_local, np.cross(n_local, col_local), n_local])
    # Map (col_local, row_local, n_local) -> (-X_world, +Y_world, -Z_world) so the pad lies flat on the wheel crown.
    r_body_target = np.diag([-1.0, 1.0, -1.0]) @ r_pad_in_body.T
    body_offset_w = r_body_target @ pad_center_local
    target_quat_w = quat_from_matrix(torch.as_tensor(r_body_target, dtype=torch.float32, device=robot.device))
    target_quat_w = target_quat_w.view(1, 4)

    pad_body_id = robot.body_names.index("right_index_elastomer")
    # Fixed-base Jacobians have no entry for the root body; floating-base ones have extra base-DoF columns.
    jacobi_body_id = pad_body_id - 1 if robot.is_fixed_base else pad_body_id
    arm_ids = [robot.joint_names.index(f"joint{k}") for k in range(1, 8)]
    jacobi_joint_ids = [j + robot.num_base_dofs for j in arm_ids]
    limits = robot.data.joint_pos_limits.torch[0, arm_ids]
    lo = limits[:, 0] + limit_margin_rad
    hi = limits[:, 1] - limit_margin_rad

    ik = DifferentialIKController(
        DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
            ik_params={"lambda_val": 0.05},
            joint_limit_avoidance_gain=0.08,
        ),
        num_envs=1,
        device=robot.device,
    )
    ik.set_joint_pos_limits(lo, hi)

    q_full = robot.data.default_joint_pos.torch.clone()
    q_seed = q_full[:, arm_ids].clamp(lo, hi)
    wheel_center_w = np.asarray(wheel_cfg.init_state.pos, dtype=np.float64)
    z_top = float(wheel_center_w[2] + TactileWheelBuilder.RING_RADIUS_M)
    hover_q: list[np.ndarray] = []
    press_q: list[np.ndarray] = []

    for x_c in TactileWheelBuilder.ring_axial_centers_m():
        y_ring = float(wheel_center_w[1] - x_c)
        for z_target, out_list in (
            (z_top + hover_clearance_mm * 1e-3, hover_q),
            (z_top - press_max_mm * 1e-3, press_q),
        ):
            target_body_pos = np.array([wheel_center_w[0], y_ring, z_target], dtype=np.float64) - body_offset_w
            cmd = torch.cat(
                (torch.as_tensor(target_body_pos, dtype=torch.float32, device=robot.device).view(1, 3), target_quat_w),
                dim=-1,
            )
            ik.set_command(cmd)
            q_arm = q_seed.clone()
            for _ in range(max_iters):
                q_full[:, arm_ids] = q_arm
                robot.write_joint_position_to_sim_index(position=q_full)
                sim.forward()
                ee_pos = robot.data.body_pos_w.torch[:, pad_body_id]
                ee_quat = robot.data.body_quat_w.torch[:, pad_body_id]
                jacobian = robot.data.body_link_jacobian_w.torch[:, jacobi_body_id, :, jacobi_joint_ids]
                q_arm = ik.compute(ee_pos, ee_quat, jacobian, q_arm).clamp(lo, hi)
                pos_err = float(torch.linalg.vector_norm(cmd[:, :3] - ee_pos).item())
                ori_err = 2.0 * math.acos(float(torch.sum(cmd[:, 3:] * ee_quat).abs().clamp(max=1.0).item()))
                if pos_err < pos_tol_m and ori_err < ori_tol_rad:
                    break
            out_list.append(q_arm[0].cpu().numpy().astype(np.float64))
            # Warm-start this ring's press solve and the next ring from the hover solution.
            if out_list is hover_q:
                q_seed = q_arm.clone()

    return hover_q, press_q


def _render_tactile_image(deform_m: np.ndarray, valid_map: np.ndarray, full_scale_m: float, caption: str) -> np.ndarray:
    """Colorize one ``(H, W)`` deformation map [m], draw a text caption, and append a depth colorbar below it."""
    img = Image.fromarray(colorize_deformation_map(deform_m, valid_map, full_scale_m=full_scale_m))
    min_display_px = 240
    if img.height < min_display_px or img.width < min_display_px:
        scale = math.ceil(max(min_display_px / img.height, min_display_px / img.width))
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    font = ImageFont.load_default(size=max(10, img.height // 18))
    ImageDraw.Draw(img).multiline_text((6, 4), caption, fill=(255, 255, 255), font=font, spacing=2)

    # Colorbar strip: gradient from 0 to full scale, with end labels underneath.
    margin = 8
    bar_h = max(8, img.height // 20)
    label_h = font.size + 4
    bar_w = img.width - 2 * margin
    ramp = np.tile(np.linspace(0.0, full_scale_m, bar_w, dtype=np.float32), (bar_h, 1))
    bar = Image.fromarray(colorize_deformation_map(ramp, np.ones_like(ramp, dtype=bool), full_scale_m=full_scale_m))
    out = Image.new("RGB", (img.width, img.height + margin + bar_h + label_h), (0, 0, 0))
    out.paste(img, (0, 0))
    bar_y = img.height + margin
    out.paste(bar, (margin, bar_y))
    draw = ImageDraw.Draw(out)
    label_y = bar_y + bar_h + 2
    draw.text((margin, label_y), "0 mm", fill=(255, 255, 255), font=font)
    max_label = f"{full_scale_m * 1e3:.2f} mm"
    draw.text((img.width - margin, label_y), max_label, fill=(255, 255, 255), font=font, anchor="ra")
    draw.text((img.width // 2, label_y), "indentation", fill=(200, 200, 200), font=font, anchor="ma")
    return np.asarray(out, dtype=np.uint8)


class TactileWheelController:
    """Coordinates smooth ring-to-ring glides, press depth, wheel spin, and live ``k_h`` stiffness tuning."""

    DEFAULT_PRESS_MM = 2.8
    PRESS_MIN_MM = -8.0
    PRESS_MAX_MM = 4.0
    HOVER_CLEARANCE_MM = 8.0
    RING_SPEED_DEG_S = 36.0
    PULSE_BPM = 72.0
    TRANSIT_DURATION_S = 0.7
    RING4_FLIP_DURATION_S = 1.1
    # Ring changes and the Ring 4 flip advance a normalized time u from 0 to 1 through three phases:
    # lift to hover [0, LIFT_END), glide at hover [LIFT_END, GLIDE_END), lower to press depth [GLIDE_END, 1].
    LIFT_END = 0.25
    GLIDE_END = 0.75
    KH_RATIO_MIN = 0.1
    KH_RATIO_MAX = 10.0
    COLORBAR_MIN_MM = 0.2
    COLORBAR_MAX_MM = 5.0

    def __init__(
        self,
        sim: sim_utils.SimulationContext,
        robot: Articulation,
        wheel: Articulation,
        ring_hover_q: list[np.ndarray],
        ring_press_q: list[np.ndarray],
        *,
        start_ring: int,
        colorbar_max_mm: float,
    ) -> None:
        self._robot = robot
        self._wheel = wheel
        self._ring_hover_q = ring_hover_q
        self._ring_press_q = ring_press_q
        self._ring_specs = TactileWheelBuilder.RING_SPECS
        self._hri_ring = TactileWheelBuilder.HRI_RING
        self._backend_manager = sim.backend_manager
        self._wheel_kh = wp.to_torch(
            wheel.root_view.get_attribute("shape_material_kh", self._backend_manager.backend.model)
        ).clone()
        arm_ids = [list(robot.joint_names).index(f"joint{k}") for k in range(1, 8)]
        self.arm_joint_ids = torch.tensor(arm_ids, dtype=torch.long, device=robot.device)
        self._arm_target_buf = robot.data.default_joint_pos.torch.clone()
        self._ring_ids = [wheel.joint_names.index(f"ring_{k}_spin") for k in range(len(self._ring_specs))]
        self._pulse_id = [wheel.joint_names.index(f"ring_{self._hri_ring}_pulse")]

        self.active_ring = start_ring
        self._target_ring = start_ring
        self.press_mm = self.DEFAULT_PRESS_MM
        self.kh_ratio: float = WHEEL_KH / PAD_KH
        self.colorbar_max_mm = colorbar_max_mm
        # Ring 4 never spins, so the fingertip feels the radial artery pulse in place; its flip button rotates it.
        self.spinning = True

        self._ring_targets = wheel.data.joint_pos.torch[:, self._ring_ids].clone()
        self._pulse_target = torch.zeros((1, 1), dtype=torch.float32, device=wheel.device)
        self._q_arm_prev = self.arm_target_rad(start_ring, self.press_mm)
        self._pulse_time_s = 0.0
        self._transit_t = 1.0
        self._ring4_flip_t = 1.0
        self._ring4_flip_from = 0.0
        self._ring4_flip_to = 0.0
        self._key_latch: dict[str, bool] = {}

    def arm_target_rad(self, ring_idx: int, press_mm: float) -> np.ndarray:
        """Interpolate 7-DoF arm joint targets [rad] for ``ring_idx`` at ``press_mm`` (negative = hover)."""
        press_frac = float(
            np.clip((press_mm + self.HOVER_CLEARANCE_MM) / (self.HOVER_CLEARANCE_MM + self.PRESS_MAX_MM), 0.0, 1.0)
        )
        return (1.0 - press_frac) * self._ring_hover_q[ring_idx] + press_frac * self._ring_press_q[ring_idx]

    @property
    def busy(self) -> bool:
        """Whether a ring change or Ring 4 flip is in progress (new requests are ignored until it finishes)."""
        return self._transit_t < 1.0 or self._ring4_flip_t < 1.0

    @property
    def hri_on_fingerprint(self) -> bool:
        """Whether Ring 4's target angle is nearer the fingerprint station (180 deg) than the pulse station (0 deg)."""
        angle = float(self._ring_targets[0, self._hri_ring].item()) % (2.0 * math.pi)
        return abs(angle - math.pi) < 0.5 * math.pi

    def select_ring(self, ring_idx: int) -> None:
        """Lift off the active ring, glide over, and lower onto ``ring_idx``."""
        if self.busy or ring_idx == self.active_ring:
            return
        self._target_ring = ring_idx
        self._transit_t = 0.0

    def toggle_ring4_station(self) -> None:
        """Lift, flip Ring 4 between Radial Pulse (0 deg) and Fingerprint (180 deg), and lower back down."""
        if self.busy:
            return
        cur = float(self._wheel.data.joint_pos.torch[0, self._ring_ids[self._hri_ring]].item())
        target_mod = 0.0 if self.hri_on_fingerprint else math.pi
        # Shortest signed rotation from the current angle to the target station.
        delta = ((target_mod - cur + math.pi) % (2.0 * math.pi)) - math.pi
        self._ring4_flip_from = cur
        self._ring4_flip_to = cur + delta
        self._ring4_flip_t = 0.0

    def set_kh_ratio(self, ratio: float) -> None:
        """Set the hydroelastic stiffness of every wheel shape to ``PAD_KH * ratio``."""
        self.kh_ratio = float(np.clip(ratio, self.KH_RATIO_MIN, self.KH_RATIO_MAX))
        self._wheel_kh.fill_(PAD_KH * self.kh_ratio)
        self._wheel.root_view.set_attribute(
            "shape_material_kh", self._backend_manager.backend.model, wp.from_torch(self._wheel_kh)
        )
        self._backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def apply_arm_target(self, q_arm: np.ndarray, qd_arm: np.ndarray | None = None) -> None:
        """Send 7-DoF arm joint position (and optional velocity) targets while holding the pointing hand posture."""
        self._arm_target_buf[0, self.arm_joint_ids] = torch.as_tensor(
            q_arm, dtype=self._arm_target_buf.dtype, device=self._arm_target_buf.device
        )
        self._robot.actuators.target_command.set_position_index(value=self._arm_target_buf)
        if qd_arm is not None:
            self._robot.actuators.target_command.set_velocity_index(
                value=torch.as_tensor(qd_arm, dtype=torch.float32, device=self._robot.device).view(1, -1),
                joint_ids=self.arm_joint_ids,
            )

    def poll_keyboard(self, vis: NewtonGLVisualizer, dt: float) -> None:
        """Handle ring selection, press depth, and the spin toggle from the Newton GL window."""
        n_rings = len(self._ring_specs)
        keys = [str(i + 1) for i in range(n_rings)] + ["right", "left", "s"]
        pressed: set[str] = set()
        for key in keys:
            down = vis.is_key_down(key)
            if down and not self._key_latch.get(key, False):
                pressed.add(key)
            self._key_latch[key] = down

        for idx in range(n_rings):
            if str(idx + 1) in pressed:
                self.select_ring(idx)
        if "right" in pressed:
            self.select_ring((self.active_ring + 1) % n_rings)
        if "left" in pressed:
            self.select_ring((self.active_ring - 1) % n_rings)
        if "s" in pressed:
            self.spinning = not self.spinning

        delta = (
            (float(vis.is_key_down("down")) - float(vis.is_key_down("up")))
            * (1.5 if vis.is_key_down("shift") else 6.0)
            * dt
        )
        if delta != 0.0:
            self.press_mm = float(np.clip(self.press_mm + delta, self.PRESS_MIN_MM, self.PRESS_MAX_MM))

    def step(self, dt: float) -> None:
        """Advance ring-transit interpolation, send arm/hand targets, and spin the active ring."""
        if self._transit_t < 1.0:
            self._transit_t = min(1.0, self._transit_t + dt / self.TRANSIT_DURATION_S)
            q_arm, _ = self._lift_move_lower(self._transit_t, self.active_ring, self._target_ring)
            if self._transit_t >= self.GLIDE_END:
                self.active_ring = self._target_ring
        elif self._ring4_flip_t < 1.0:
            self._ring4_flip_t = min(1.0, self._ring4_flip_t + dt / self.RING4_FLIP_DURATION_S)
            q_arm, glide_frac = self._lift_move_lower(self._ring4_flip_t, self._hri_ring, self._hri_ring)
            # The finger stays over Ring 4, so the "glide" phase is when the ring itself rotates underneath.
            if glide_frac is not None:
                flip_rad = self._ring4_flip_to - self._ring4_flip_from
                self._ring_targets[:, self._hri_ring] = self._ring4_flip_from + glide_frac * flip_rad
        else:
            q_arm = self.arm_target_rad(self.active_ring, self.press_mm)

        # Feeding the trajectory's velocity forward lets the damping track the motion instead of braking it,
        # so the arm neither lags the target during a ring change nor drifts past it when the target stops.
        qd_arm = (q_arm - self._q_arm_prev) / dt
        self._q_arm_prev = q_arm
        self.apply_arm_target(q_arm, qd_arm)
        if self.spinning and self.active_ring != self._hri_ring:
            # Negative theta scrolls Ring 0's embossed text right-to-left in natural reading order.
            self._ring_targets[:, self.active_ring] -= math.radians(self.RING_SPEED_DEG_S) * dt
        self._wheel.actuators.target_command.set_position_index(value=self._ring_targets, joint_ids=self._ring_ids)

        self._pulse_time_s += dt
        self._pulse_target[0, 0] = TactileWheelBuilder.radial_pulse_displacement_m(self._pulse_time_s, self.PULSE_BPM)
        self._wheel.actuators.target_command.set_position_index(value=self._pulse_target, joint_ids=self._pulse_id)

    def draw_ui(self, imgui) -> None:
        """Render ring switcher, press-depth slider, spin toggle, and live ``k_h`` slider in the sidebar."""
        imgui.text(f"Active ring: {self.active_ring} - {self._ring_specs[self.active_ring].name}")
        imgui.separator()
        imgui.text("Select ring (keys 1-5 or left/right):")
        for k, spec in enumerate(self._ring_specs):
            if imgui.button(f"{'> ' if k == self._target_ring else '  '}{k + 1}: {spec.name}##sel_ring_{k}"):
                self.select_ring(k)
        if self.active_ring == self._hri_ring:
            btn_label = "Show Radial Pulse (0 deg)" if self.hri_on_fingerprint else "Show Fingerprint (180 deg)"
            if imgui.button(f"{btn_label}##ring4_toggle"):
                self.toggle_ring4_station()

        imgui.separator()
        press_label = "Press depth [mm] (up/down)"
        # Negative item width leaves room on the right so the slider labels are not clipped.
        imgui.push_item_width(-(imgui.calc_text_size(press_label).x + imgui.get_style().item_inner_spacing.x))
        _, self.press_mm = imgui.slider_float(press_label, float(self.press_mm), self.PRESS_MIN_MM, self.PRESS_MAX_MM)
        _, self.colorbar_max_mm = imgui.slider_float(
            "Colorbar max [mm]",
            float(self.colorbar_max_mm),
            self.COLORBAR_MIN_MM,
            self.COLORBAR_MAX_MM,
            "%.2f",
            imgui.SliderFlags_.logarithmic | imgui.SliderFlags_.always_clamp,
        )
        _, self.spinning = imgui.checkbox("Spin ring (s)", self.spinning)
        changed_kh, new_ratio = imgui.slider_float(
            "k_h ratio (wheel/pad)",
            float(self.kh_ratio),
            self.KH_RATIO_MIN,
            self.KH_RATIO_MAX,
            "%.1f:1",
            imgui.SliderFlags_.logarithmic,
        )
        imgui.pop_item_width()
        if changed_kh:
            self.set_kh_ratio(new_ratio)

    def _lift_move_lower(self, u: float, r0: int, r1: int) -> tuple[np.ndarray, float | None]:
        """Return the arm target at phase time ``u`` moving from ring ``r0`` to ``r1``, and the glide fraction.

        The glide fraction is ``None`` while lifting, eases from 0 to 1 while gliding, and is 1 while lowering.
        Every phase is cosine-eased, so the finger comes to rest at each phase boundary instead of changing
        direction at full speed.
        """

        def ease(t: float) -> float:
            return 0.5 - 0.5 * math.cos(math.pi * t)

        hover = -self.HOVER_CLEARANCE_MM
        if u < self.LIFT_END:
            s = ease(u / self.LIFT_END)
            return self.arm_target_rad(r0, (1.0 - s) * self.press_mm + s * hover), None
        if u < self.GLIDE_END:
            s = ease((u - self.LIFT_END) / (self.GLIDE_END - self.LIFT_END))
            return (1.0 - s) * self.arm_target_rad(r0, hover) + s * self.arm_target_rad(r1, hover), s
        s = ease((u - self.GLIDE_END) / (1.0 - self.GLIDE_END))
        return self.arm_target_rad(r1, (1.0 - s) * hover + s * self.press_mm), 1.0


# ---------------------------------------------------------------------------
# Procedural 5-ring tactile wheel asset & USD spawner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RingSpec:
    """Declarative specification of one application ring on the horizontal tactile wheel."""

    name: str
    color: tuple[float, float, float]
    build_mesh: Callable[[TactileWheelBuilder], trimesh.Trimesh]


class TactileWheelBuilder:
    """Procedural mesh builder and USD articulation spawner for the 5-ring tactile wheel prop."""

    RING_RADIUS_M = 0.038  # Nominal outer surface radius of each ring
    RING_HALF_WIDTH_M = 0.011  # Axial half-width of each ring (22 mm full width)
    RING_PITCH_M = 0.028  # Center-to-center axial spacing between adjacent rings
    SDF_VOXEL_SIZE_M = 0.00045  # Ring SDF resolution, fine enough for sub-mm micro-patterns
    FINGERPRINT_SDF_VOXEL_SIZE_M = 0.00016  # Finer SDF for the fingerprint's 0.55 mm ridge pitch
    CONTACT_GAP_M = 0.001  # Newton contact gap for hydroelastic pad/wheel pairs
    # Lowering MuJoCo solimp d from default 0.95 to 0.05 preserves resting stiffness k_h while
    # preventing velocity-space kickback against the spinning curved wheel.
    SOLIMP = (0.05, 0.05, 0.001, 0.5, 2.0)

    @classmethod
    def ring_axial_centers_m(cls) -> tuple[float, ...]:
        """Return symmetric ring centres along wheel local X [m] (ring 0 at +X / -Y_world)."""
        n_rings = len(cls.RING_SPECS)
        return tuple((0.5 * (n_rings - 1) - k) * cls.RING_PITCH_M for k in range(n_rings))

    @staticmethod
    def spawn_from_cfg(
        prim_path: str,
        spawn_cfg: TactileWheelSpawnerCfg,
        translation: tuple[float, float, float] | None = None,
        orientation: tuple[float, float, float, float] | None = None,
        **kwargs,
    ) -> Usd.Prim:
        """Spawner entrypoint that builds and authors the welded 5-ring tactile wheel on USD."""
        return TactileWheelBuilder().spawn(prim_path, translation=translation, orientation=orientation)

    @staticmethod
    def radial_pulse_displacement_m(t_s: float, bpm: float) -> float:
        """Subtle biphasic radial artery heartbeat displacement [m] (gentle systolic + dicrotic wave)."""
        phi = (t_s * bpm / 60.0) % 1.0
        sig_sys = 0.040 if phi < 0.15 else 0.068
        return 0.00082 * math.exp(-0.5 * ((phi - 0.15) / sig_sys) ** 2) + 0.00050 * math.exp(
            -0.5 * ((phi - 0.40) / 0.080) ** 2
        )

    def spawn(
        self,
        prim_path: str,
        *,
        translation: tuple[float, float, float] | None = None,
        orientation: tuple[float, float, float, float] | None = None,
    ) -> Usd.Prim:
        """Author the welded wheel core, 5 independently spinning revolute rings, and Ring 4 attachments."""
        stage = sim_utils.utils.get_current_stage()
        sim_utils.utils.create_prim(
            prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage
        )
        ring_centers_m = self.ring_axial_centers_m()
        collision_props = [
            UsdPhysicsCollisionCfg(collision_enabled=True),
            NewtonCollisionCfg(contact_margin=0.0, contact_gap=self.CONTACT_GAP_M),
            MujocoCollisionCfg(solimp=self.SOLIMP),
        ]
        material = UsdPhysicsRigidBodyMaterialCfg(static_friction=WHEEL_MU, dynamic_friction=WHEEL_MU)
        ring_sdf = NewtonSDFCollisionCfg(
            sdf_target_voxel_size=self.SDF_VOXEL_SIZE_M,
            sdf_narrow_band_inner=-0.005,
            sdf_narrow_band_outer=0.005,
            sdf_padding=0.005,
            hydroelastic_enabled=True,
            hydroelastic_stiffness=WHEEL_KH,
        )

        def spawn_part(
            path: str,
            mesh: trimesh.Trimesh,
            *,
            mass: float,
            color: tuple[float, float, float],
            sdf: NewtonSDFCollisionCfg = ring_sdf,
            translation: tuple[float, float, float] | None = None,
            roughness: float = 0.28,
            metallic: float = 0.45,
        ) -> Usd.Prim:
            """Spawn one hydroelastic rigid wheel part from an in-memory mesh."""
            return sim_utils.spawn_from_mesh(
                path,
                sim_utils.MeshFileCfg(
                    mesh=sim_utils.MeshFileCfg.TrimeshObjectCfg(mesh=mesh),
                    collision_props=collision_props,
                    mesh_collision_props=sdf,
                    physics_material=material,
                    mass_props=sim_utils.MassCfg(mass=mass),
                    rigid_props=UsdPhysicsRigidBodyCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=color, roughness=roughness, metallic=metallic
                    ),
                ),
                translation=translation,
                stage=stage,
            )

        core_path = f"{prim_path}/core_base"
        core_prim = spawn_part(
            core_path,
            self._build_core_mesh(ring_centers_m),
            mass=0.5,
            color=(0.14, 0.15, 0.18),
            roughness=0.25,
            metallic=0.72,
        )
        UsdPhysics.ArticulationRootAPI.Apply(core_prim)

        for k, (spec, x_c) in enumerate(zip(self.RING_SPECS, ring_centers_m, strict=True)):
            ring_path = f"{prim_path}/ring_{k}"
            spawn_part(ring_path, spec.build_mesh(self), mass=0.04, color=spec.color, translation=(x_c, 0.0, 0.0))
            self._create_joint(
                stage, f"{prim_path}/joints/ring_{k}_spin", "revolute", core_path, ring_path, (x_c, 0.0, 0.0), axis="X"
            )

        # Ring 4 attachments: radially oscillating artery vessel (0 deg) and synthetic fingerprint pad (180 deg).
        hri_path = f"{prim_path}/ring_{self.HRI_RING}"
        artery_z0 = self.RING_RADIUS_M - 0.00385
        artery_path = f"{hri_path}_artery"
        artery_mesh = trimesh.creation.capsule(height=0.016, radius=0.00145, count=[16, 24])
        artery_mesh.apply_transform(trimesh.transformations.rotation_matrix(0.5 * math.pi, [1.0, 0.0, 0.0]))
        spawn_part(
            artery_path,
            artery_mesh,
            mass=0.01,
            color=(0.74, 0.34, 0.56),
            translation=(ring_centers_m[self.HRI_RING], 0.0, artery_z0),
        )
        self._create_joint(
            stage,
            f"{prim_path}/joints/ring_{self.HRI_RING}_pulse",
            "prismatic",
            hri_path,
            artery_path,
            (0.0, 0.0, artery_z0),
            axis="Z",
            limits=(-0.002, 0.003),
        )

        fp_z0 = -(self.RING_RADIUS_M - 0.00230)
        fp_path = f"{hri_path}_fingerprint"
        fp_sdf = NewtonSDFCollisionCfg(
            sdf_target_voxel_size=self.FINGERPRINT_SDF_VOXEL_SIZE_M,
            sdf_narrow_band_inner=-0.004,
            sdf_narrow_band_outer=0.004,
            sdf_padding=0.004,
            hydroelastic_enabled=True,
            hydroelastic_stiffness=WHEEL_KH,
        )
        spawn_part(
            fp_path,
            self._build_fingerprint_pad_mesh(),
            mass=0.01,
            color=self.RING_SPECS[self.HRI_RING].color,
            sdf=fp_sdf,
            translation=(ring_centers_m[self.HRI_RING], 0.0, fp_z0),
        )
        self._create_joint(
            stage,
            f"{prim_path}/joints/ring_{self.HRI_RING}_fingerprint_mount",
            "fixed",
            hri_path,
            fp_path,
            (0.0, 0.0, fp_z0),
        )

        if not apply_articulation_root_properties(core_path, [], stage=stage, fix_root_link=True):
            raise RuntimeError(f"Could not weld tactile wheel core at {core_path} to the world.")
        return stage.GetPrimAtPath(prim_path)

    @staticmethod
    def _create_joint(
        stage: Usd.Stage,
        prim_path: str,
        joint_type: str,
        body0_path: str,
        body1_path: str,
        local_pos0: tuple[float, float, float],
        *,
        axis: str | None = None,
        limits: tuple[float, float] | None = None,
    ) -> None:
        """Author a ``UsdPhysics`` fixed, revolute, or prismatic joint anchored at ``local_pos0`` in ``body0``."""
        joint_types = {
            "fixed": UsdPhysics.FixedJoint,
            "revolute": UsdPhysics.RevoluteJoint,
            "prismatic": UsdPhysics.PrismaticJoint,
        }
        if joint_type not in joint_types:
            raise ValueError(f"Unsupported joint_type {joint_type!r}; expected one of {tuple(joint_types)}.")
        joint = joint_types[joint_type].Define(stage, prim_path)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(body0_path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(body1_path)])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*local_pos0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        if axis is not None:
            joint.CreateAxisAttr().Set(axis)
        if limits is not None:
            joint.CreateLowerLimitAttr().Set(limits[0])
            joint.CreateUpperLimitAttr().Set(limits[1])

    @staticmethod
    def _revolution_mesh(xs_m: np.ndarray, thetas_rad: np.ndarray, r_grid_m: np.ndarray) -> trimesh.Trimesh:
        """Closed solid of revolution about X from a ``(len(xs), len(thetas))`` radius grid, with flat end caps."""
        na, nt = len(xs_m) - 1, len(thetas_rad)
        verts = np.stack(
            (
                np.repeat(xs_m[:, None], nt, axis=1),
                r_grid_m * np.cos(thetas_rad)[None, :],
                r_grid_m * np.sin(thetas_rad)[None, :],
            ),
            axis=-1,
        ).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(na), np.arange(nt), indexing="ij")
        v00, v01 = i * nt + j, i * nt + (j + 1) % nt
        v10, v11 = v00 + nt, v01 + nt
        side = np.concatenate(
            (np.stack((v00, v01, v11), -1).reshape(-1, 3), np.stack((v00, v11, v10), -1).reshape(-1, 3))
        )
        bot, top = len(verts), len(verts) + 1
        verts = np.vstack((verts, [[xs_m[0], 0.0, 0.0], [xs_m[-1], 0.0, 0.0]]))
        jj = np.arange(nt)
        caps = np.concatenate(
            (
                np.stack((np.full(nt, bot), (jj + 1) % nt, jj), -1),
                np.stack((np.full(nt, top), na * nt + jj, na * nt + (jj + 1) % nt), -1),
            )
        )
        mesh = trimesh.Trimesh(vertices=verts, faces=np.concatenate((side, caps)), process=True)
        mesh.fix_normals()
        return mesh

    @staticmethod
    def _slab_mesh(x_grid: np.ndarray, y_grid: np.ndarray, z_top: np.ndarray, z_bottom: float) -> trimesh.Trimesh:
        """Closed slab between a ``(Nx, Ny)`` heightfield ``z_top`` and a flat backing face at ``z_bottom``."""
        nx, ny = x_grid.shape
        n = nx * ny
        verts = np.vstack(
            (
                np.stack((x_grid, y_grid, z_top), -1).reshape(-1, 3),
                np.stack((x_grid, y_grid, np.full_like(z_top, z_bottom)), -1).reshape(-1, 3),
            )
        )
        ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
        t00, t01 = ii * ny + jj, ii * ny + jj + 1
        t10, t11 = t00 + ny, t01 + ny
        faces = [
            np.stack((t00, t10, t11), -1).reshape(-1, 3),
            np.stack((t00, t11, t01), -1).reshape(-1, 3),
            np.stack((t00 + n, t11 + n, t10 + n), -1).reshape(-1, 3),
            np.stack((t00 + n, t01 + n, t11 + n), -1).reshape(-1, 3),
        ]
        j_e, i_e = np.arange(ny - 1), np.arange(nx - 1)
        # Side walls along the four grid edges, wound so their normals face outward.
        for a0, a1, flip in (
            (j_e, j_e + 1, False),
            ((nx - 1) * ny + j_e, (nx - 1) * ny + j_e + 1, True),
            (i_e * ny, (i_e + 1) * ny, True),
            (i_e * ny + ny - 1, (i_e + 1) * ny + ny - 1, False),
        ):
            for tri in (np.stack((a0, a1, a1 + n), -1), np.stack((a0, a1 + n, a0 + n), -1)):
                faces.append(tri[:, ::-1] if flip else tri)
        mesh = trimesh.Trimesh(vertices=verts, faces=np.concatenate(faces), process=True)
        mesh.fix_normals()
        return mesh

    def _beveled_ring_mesh(self, xs_m: np.ndarray, thetas_rad: np.ndarray, r_grid_m: np.ndarray) -> trimesh.Trimesh:
        """Build a closed wheel-ring solid about local X with beveled axial rims."""
        bevel = np.clip(1.0 - (self.RING_HALF_WIDTH_M - np.abs(xs_m)) / 0.0014, 0.0, 1.0)
        return self._revolution_mesh(xs_m, thetas_rad, r_grid_m - (0.0010 * bevel**2)[:, None])

    def _ring_grid(
        self, r_base: float, nx: int = 113, nt: int = 960
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(xs, th, x_grid, th_grid, s_grid)`` polar surface coordinates for one ring."""
        half_w = self.RING_HALF_WIDTH_M
        xs = np.linspace(-half_w, half_w, nx)
        th = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)
        x_grid, th_grid = np.meshgrid(xs, th, indexing="ij")
        return xs, th, x_grid, th_grid, th_grid * r_base

    def _build_core_mesh(self, ring_centers_m: tuple[float, ...]) -> trimesh.Trimesh:
        """Central shaft, divider collars, and flared end-caps supporting all rings."""
        half_w = self.RING_HALF_WIDTH_M
        half_len = abs(ring_centers_m[0]) + half_w + 0.018
        xs = np.linspace(-half_len, half_len, 241)
        th = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
        r = np.full((len(xs), len(th)), 0.020)
        flutes = 0.0008 * (0.5 + 0.5 * np.cos(12.0 * th))[None, :]
        end_start = abs(ring_centers_m[0]) + half_w + 0.003
        t_end = np.clip((np.abs(xs)[:, None] - end_start) / 0.015, 0.0, 1.0)
        r = np.where(np.abs(xs)[:, None] > end_start, 0.032 + 0.009 * t_end + flutes * t_end, r)
        for c0, c1 in zip(ring_centers_m[:-1], ring_centers_m[1:], strict=True):
            r = np.where(np.abs(xs[:, None] - 0.5 * (c0 + c1)) <= 0.0018, 0.033, r)
        r[[0, -1], :] -= 0.001
        return self._revolution_mesh(xs, th, r)

    def _build_pattern_decoding_ring(self, text: str = "ISAAC LAB 3") -> trimesh.Trimesh:
        """Ring 0 (Pattern decoding): raised upright ``ISAAC LAB 3`` embossed text."""
        r_base = self.RING_RADIUS_M - 0.0016
        relief = 0.0016
        w_px, h_px = 2048, 220
        img = Image.new("L", (w_px, h_px), 0)
        draw = ImageDraw.Draw(img)
        phrase = f"{text}   ·   {text}   ·   "

        font_size = 112
        font = ImageFont.load_default(size=font_size)
        while font_size > 24 and draw.textbbox((0, 0), phrase, font=font, stroke_width=2)[2] > int(w_px * 0.96):
            font_size -= 4
            font = ImageFont.load_default(size=font_size)
        x0, y0, x1, y1 = draw.textbbox((0, 0), phrase, font=font, stroke_width=2)
        draw.text(
            ((w_px - (x1 - x0)) / 2.0 - x0, (h_px - (y1 - y0)) / 2.0 - y0),
            phrase,
            fill=255,
            font=font,
            stroke_width=2,
        )

        glyph = np.clip(gaussian_filter(np.asarray(img, np.float32) / 255.0, sigma=1.0, mode="wrap") * 1.35, 0.0, 1.0)
        xs, th, _, _, _ = self._ring_grid(r_base, nx=129, nt=1080)
        # Row 0 -> +X_wheel (UP on tactile map); start 'I' centered at theta = pi/2.
        half_w = self.RING_HALF_WIDTH_M
        th_shift = (th - 0.5 * math.pi) % (2.0 * math.pi)
        rows = np.clip(np.round((half_w - xs) / (2.0 * half_w) * (h_px - 1)).astype(int), 0, h_px - 1)
        cols = np.clip(np.round(th_shift / (2.0 * math.pi) * w_px).astype(int), 0, w_px - 1)
        return self._beveled_ring_mesh(xs, th, r_base + relief * glyph[np.ix_(rows, cols)])

    def _build_holes_gaps_ring(self) -> trimesh.Trimesh:
        """Ring 1 (Holes & gaps): compact 60-deg sectors (2x around wheel) of pits, keyway slots, and grooves."""
        r_base = self.RING_RADIUS_M
        xs, th, x_grid, th_grid, _ = self._ring_grid(r_base)
        th_half = th_grid % math.pi
        s_half = th_half * r_base
        span = (math.pi / 3.0) * r_base
        inner_x = np.abs(x_grid) < self.RING_HALF_WIDTH_M - 0.0016
        cut = np.zeros_like(x_grid)

        # Sector 0 (0-60 deg): staggered round blind holes.
        in_a = th_half < math.pi / 3.0
        for row, x_c in enumerate((-0.0036, 0.0, 0.0036)):
            for k in range(5):
                dx = x_grid - x_c
                ds = s_half - (k + 0.5 + 0.5 * (row % 2)) * span / 5.5
                bowl = 0.0020 * np.sqrt(np.clip(1.0 - (dx**2 + ds**2) / 0.0018**2, 0.0, 1.0))
                cut = np.where(in_a, np.maximum(cut, bowl), cut)

        # Sector 1 (60-120 deg): axial keyway slots; Sector 2 (120-180 deg): circumferential grooves.
        in_b = (th_half >= math.pi / 3.0) & (th_half < 2.0 * math.pi / 3.0)
        for k in range(5):
            slot = np.where((np.abs(s_half - (span + (k + 0.5) * span / 5.0)) < 0.0012) & inner_x, 0.0020, 0.0)
            cut = np.where(in_b, np.maximum(cut, slot), cut)
        grooves = 0.0016 * np.clip(np.cos(2.0 * math.pi * x_grid / 0.0028), 0.0, 1.0) ** 2
        cut = np.where((th_half >= 2.0 * math.pi / 3.0) & inner_x, np.maximum(cut, grooves), cut)
        return self._beveled_ring_mesh(xs, th, r_base - cut)

    def _build_assembly_ring(self) -> trimesh.Trimesh:
        """Ring 2 (Precision assembly): fastener heads, spur gears, PCB traces/vias, QFP ICs, and micro-pin headers."""
        relief_h = 0.0015
        r_base = self.RING_RADIUS_M - relief_h
        xs, th, x_grid, _, s_grid = self._ring_grid(r_base, nx=129, nt=1080)
        span = (2.0 * math.pi / 3.0) * r_base
        height = np.zeros_like(x_grid)

        # Sector 0 (0-120 deg): Miniature screw/bolt heads (7.6 mm OD): hex socket, Phillips, Torx 6-lobe, slotted.
        fasteners = ("hex", "phillips", "torx", "slotted", "hex", "phillips", "torx")
        r_head = 0.0038
        for k, kind in enumerate(fasteners):
            ds = s_grid - (k + 0.5) * span / len(fasteners)
            rad = np.hypot(x_grid, ds)
            ang = np.arctan2(x_grid, ds)
            if kind == "hex":
                recess = rad < 0.00185 / np.cos(((ang + math.pi / 6.0) % (math.pi / 3.0)) - math.pi / 6.0)
            elif kind == "phillips":
                recess = ((np.abs(x_grid) < 0.00070) & (np.abs(ds) < 0.00275)) | (
                    (np.abs(ds) < 0.00070) & (np.abs(x_grid) < 0.00275)
                )
            elif kind == "torx":
                recess = rad < (0.00175 + 0.00060 * np.cos(6.0 * ang))
            else:
                recess = (np.abs(x_grid) < 0.00075) & (rad < r_head - 0.0003)
            height = np.where((rad < r_head) & (~recess), relief_h, height)

        # Sector 1 (120-240 deg): Miniature spur gears (9.0 mm OD) with 10, 12, and 14 teeth.
        gears = (10, 12, 14, 10, 12, 14)
        for k, n_teeth in enumerate(gears):
            ds = s_grid - (span + (k + 0.5) * span / len(gears))
            rad = np.hypot(x_grid, ds)
            ang = np.arctan2(x_grid, ds)
            r_gear = 0.00390 + 0.00065 * np.clip(2.2 * np.cos(n_teeth * ang), -1.0, 1.0)
            height = np.where((rad < r_gear) & (rad > 0.00125), relief_h, height)

        # Sector 2 (240-360 deg): Multi-pitch PCB traces + vias, two QFP IC chips, and micro-pin headers.
        u_s = s_grid - 2.0 * span
        in_pcb = (u_s >= 0.0025) & (u_s <= 0.0325)
        jog = np.clip((u_s - 0.015) * 0.32, 0.0, 0.0011)
        for x_nom, half_w, has_via in (
            (-0.0038, 0.00046, True),
            (-0.0019, 0.00042, False),
            (-0.0002, 0.00038, True),
            (0.0013, 0.00035, False),
            (0.0026, 0.00033, True),
            (0.0038, 0.00030, False),
        ):
            height = np.where(in_pcb & (np.abs(x_grid - (x_nom + jog)) < half_w), relief_h, height)
            if has_via:
                for s_via, j_off in ((0.0080, 0.0), (0.0265, 0.0011)):
                    height = np.where(np.hypot(x_grid - (x_nom + j_off), u_s - s_via) < 0.00085, relief_h, height)

        for s_ic in (0.0415, 0.0535):
            ds = u_s - s_ic
            height = np.where((np.abs(x_grid) < 0.0021) & (np.abs(ds) < 0.0021), relief_h, height)
            for off in (-0.002025, -0.000675, 0.000675, 0.002025):
                lead_s = (np.abs(x_grid - off) < 0.00035) & (np.abs(ds) >= 0.0021) & (np.abs(ds) <= 0.0041)
                lead_x = (np.abs(ds - off) < 0.00035) & (np.abs(x_grid) >= 0.0021) & (np.abs(x_grid) <= 0.0041)
                height = np.where(lead_s | lead_x, relief_h, height)

        coarse_rows = (-0.0040, -0.0020, 0.0, 0.0020, 0.0040)
        fine_rows = (-0.00375, -0.00225, -0.00075, 0.00075, 0.00225, 0.00375)
        for col_i, s_pin in enumerate((0.0610, 0.0630, 0.0650, 0.0676, 0.0691, 0.0706, 0.0721, 0.0736)):
            pin_r, x_rows = (0.00054, fine_rows) if col_i >= 3 else (0.00068, coarse_rows)
            for x_pin in x_rows:
                dx = x_grid - x_pin
                ds = u_s - s_pin
                pin_cap = relief_h * np.sqrt(np.clip(1.0 - (dx**2 + ds**2) / pin_r**2, 0.0, 1.0))
                height = np.maximum(height, pin_cap)

        return self._beveled_ring_mesh(xs, th, r_base + gaussian_filter(height, sigma=0.55, mode=("nearest", "wrap")))

    def _build_surface_textures_ring(self) -> trimesh.Trimesh:
        """Ring 3 (Surface textures): diamond knurl, one-way sawtooth ratchet, and helical thread (120 deg each)."""
        r_base = self.RING_RADIUS_M - 0.0013
        xs, th, x_grid, th_grid, s_grid = self._ring_grid(r_base)
        knurl = 0.0014 * np.clip(
            np.sin(math.pi * (x_grid + s_grid) / 0.0026) * np.sin(math.pi * (x_grid - s_grid) / 0.0026), 0.0, 1.0
        )
        tooth = 0.0014 * ((s_grid / 0.0046) % 1.0)
        thread = 0.0013 * (0.5 + 0.5 * np.sin(2.0 * math.pi * (x_grid + 0.30 * s_grid) / 0.0032))
        sector = np.floor(th_grid / (2.0 * math.pi / 3.0)).astype(int)
        return self._beveled_ring_mesh(
            xs, th, r_base + np.where(sector == 0, knurl, np.where(sector == 1, tooth, thread))
        )

    def _build_hri_ring(self) -> trimesh.Trimesh:
        """Ring 4 (Human-Robot Interaction): wrist bed for pulse (0 deg) & recessed seat for fingerprint (180 deg)."""
        r_base = self.RING_RADIUS_M - 0.00215
        xs, th, x_grid, th_grid, _ = self._ring_grid(r_base, nx=129, nt=960)
        # Subtle anatomical tendon flanks on the pulse half (theta near +pi/2); recessed pocket around 180 deg (3*pi/2).
        in_wrist = th_grid < math.pi
        tendons = 0.00020 * np.exp(-0.5 * ((np.abs(x_grid) - 0.0060) / 0.0014) ** 2)
        d_fp = np.abs(((th_grid - 1.5 * math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
        fp_recess = -0.00055 * np.exp(-0.5 * (d_fp / 0.24) ** 2)
        return self._beveled_ring_mesh(xs, th, r_base + np.where(in_wrist, tendons, fp_recess))

    @staticmethod
    def _build_fingerprint_pad_mesh() -> trimesh.Trimesh:
        """Watertight high-resolution synthetic upright fingerprint relief mounted at Ring 4's 180-deg position."""
        size_x_m = 0.0184
        size_y_m = 0.0180
        nx = 197
        ny = 193
        pitch_m = 0.00055
        n_ori = 24
        x_m, y_m = np.meshgrid(
            np.linspace(-0.5 * size_x_m, 0.5 * size_x_m, nx),
            np.linspace(-0.5 * size_y_m, 0.5 * size_y_m, ny),
            indexing="ij",
        )
        dx_m = size_x_m / (nx - 1)
        dy_m = size_y_m / (ny - 1)

        # Upright portrait orientation (+u = apex at TOP, +v = LEFT) centered under the palmar contact zone.
        u_m = x_m
        v_m = -(y_m + 0.0020)
        a_u = 0.0075
        a_v = 0.0054
        # Procedurally synthesized Sherlock-Monro zero-pole field (1.35x zoom fits full apex-to-base anatomy).
        z = 1.35 * (u_m + 1j * v_m) * 1.0e3
        theta = 0.5 * np.angle((z - (0.85 + 0.20j)) / (z - (-3.3 - 2.4j))) + 0.5 * math.pi

        # 24-orientation iterative Gabor bank creates natural dermal ridges, bifurcations, core, and delta.
        k_rad = int(round(pitch_m * 2.2 / min(dx_m, dy_m)))
        ki, kj = np.mgrid[-k_rad : k_rad + 1, -k_rad : k_rad + 1]
        ku_m = ki * dx_m
        kv_m = -kj * dy_m
        kernels = []
        for a in np.linspace(0.0, math.pi, n_ori, endpoint=False):
            u_k = ku_m * math.cos(a) + kv_m * math.sin(a)
            v_k = -ku_m * math.sin(a) + kv_m * math.cos(a)
            g = np.exp(-0.5 * ((u_k / (pitch_m * 1.25)) ** 2 + (v_k / (pitch_m * 0.48)) ** 2)) * np.cos(
                2.0 * math.pi * v_k / pitch_m
            )
            kernels.append(g - g.mean())

        ori_f = (theta % math.pi) / math.pi * n_ori
        i0 = np.floor(ori_f).astype(int) % n_ori
        w1 = ori_f - np.floor(ori_f)
        i1 = (i0 + 1) % n_ori
        iy, ix = np.ogrid[:nx, :ny]
        rng = np.random.default_rng(11)
        field = rng.standard_normal((nx, ny))
        for _ in range(6):
            bank = np.stack([fftconvolve(field, kern, mode="same") for kern in kernels], axis=0)
            field = np.tanh(((1.0 - w1) * bank[i0, iy, ix] + w1 * bank[i1, iy, ix]) / (np.std(field) + 1e-8) * 1.45)

        ridges = (0.5 + 0.5 * np.tanh(field * 2.3)) * (
            1.0 - 0.10 * np.clip(gaussian_filter(rng.standard_normal((nx, ny)), sigma=0.9), 0.0, 1.0)
        )
        # Tapered upright silhouette with a transverse conforming cradle matching the robot fingerpad curvature.
        r2 = (u_m / a_u) ** 2 + (v_m / (a_v * (1.0 - 0.16 * np.clip(u_m / a_u, -1.0, 1.0)))) ** 2
        crease = 1.0 - 0.42 * np.exp(-0.5 * ((u_m + 0.76 * a_u) / 0.00038) ** 2)
        h_fp = gaussian_filter(np.clip(1.0 - r2, 0.0, 1.0) ** 0.30 * crease * (0.00030 + 0.00095 * ridges), sigma=0.35)
        cup_x = 0.0029 * np.clip((np.abs(x_m) / 0.0065) ** 2.15, 0.0, 1.45)
        z_out = -(h_fp + np.clip(1.0 - r2, 0.0, 1.0) ** 0.35 * cup_x)
        return TactileWheelBuilder._slab_mesh(x_m, y_m, z_out, 0.0026)

    RING_SPECS: ClassVar[tuple[RingSpec, ...]] = (
        RingSpec("Pattern decoding", (0.46, 0.72, 0.00), _build_pattern_decoding_ring),
        RingSpec("Holes & gaps", (0.20, 0.50, 0.85), _build_holes_gaps_ring),
        RingSpec("Precision assembly", (0.88, 0.36, 0.48), _build_assembly_ring),
        RingSpec("Surface textures", (0.85, 0.62, 0.20), _build_surface_textures_ring),
        RingSpec("Human-Robot Interaction", (0.58, 0.38, 0.82), _build_hri_ring),
    )
    HRI_RING: ClassVar[int] = 4  # Ring carrying the artery pulse (0 deg) and fingerprint (180 deg) attachments


@configclass
class TactileWheelSpawnerCfg(RigidObjectSpawnerCfg):
    """Spawner configuration for the welded horizontal tactile wheel."""

    func: Callable = TactileWheelBuilder.spawn_from_cfg
    """Callable that authors the 5-ring tactile wheel articulation on the USD stage."""


if __name__ == "__main__":
    main()
