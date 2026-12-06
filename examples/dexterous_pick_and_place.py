# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pick, transport, and place tabletop objects with multifingered hands across backends.

Multifingered grasping requires coordinated palm pose tracking and multi-contact finger
closure across rigid and deformable solvers. This example runs closed-loop task-space
differential inverse kinematics and palmar power-grasp sequencing on two articulated
manipulators bundled in ``isaaclab_assets``:

* ``kuka_allegro``: 7-DoF KUKA LBR iiwa7 arm with a 16-DoF Wonik Allegro Hand.
* ``g1_dex3``: Fixed-pelvis Unitree G1 humanoid upper body with 7-DoF Dex3 three-finger hands.

Command-line flags switch the physics engine (``newton_mjwarp``, ``ovphysx``,
``isaacsim_physx``), enable coupled rigid-deformable grasping (``newton_mjwarp_vbd`` via
:class:`~isaaclab_newton.physics.coupling.CouplerProxyCfg`), and select a kit-less camera
renderer (``newton_warp``, ``ovrtx``).

.. code-block:: bash

    # Interactive KUKA-Allegro example in the Newton OpenGL viewer
    uv run isaaclab example dexterous-pick-and-place --robot kuka_allegro

    # Unitree G1-Dex3 on kit-less Omniverse PhysX (single 500-step episode)
    uv run isaaclab example dexterous-pick-and-place --robot g1_dex3 --physics ovphysx --viz none --max_steps 500

    # Coupled MJWarp and VBD deformable cylinder grasp and transport
    uv run --extra tetrahedralization isaaclab example dexterous-pick-and-place \
        --robot kuka_allegro --physics newton_mjwarp_vbd --viz none --max_steps 500
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.app.logging_utils import configure_console_logging

parser = argparse.ArgumentParser(description="Multifingered dexterous pick-and-place across Isaac Lab backends.")
parser.add_argument(
    "--robot",
    default="kuka_allegro",
    choices=["kuka_allegro", "g1_dex3"],
    help="Dexterous manipulator configuration to run.",
)
parser.add_argument(
    "--physics",
    default="newton_mjwarp",
    choices=["newton_mjwarp", "ovphysx", "isaacsim_physx", "newton_mjwarp_vbd"],
    help="Physics backend (`newton_mjwarp_vbd` couples rigid MJWarp fingers with a VBD deformable target).",
)
parser.add_argument(
    "--renderer",
    default="none",
    choices=["none", "newton_warp", "ovrtx"],
    help="Optional kit-less camera renderer for RGB frame and video capture.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments to spawn.")
parser.add_argument("--max_steps", type=int, default=-1, help="Control step limit; -1 runs continuously.")
parser.add_argument("--youngs_modulus", type=float, default=3.5e5, help="Young's modulus [Pa] in VBD deformable mode.")
parser.add_argument(
    "--output_dir", type=Path, default=None, help="Optional directory for rendered frames, MP4, and JSON."
)
parser.add_argument("--render_width", type=int, default=1280, help="Camera width [px] when --renderer != none.")
parser.add_argument("--render_height", type=int, default=720, help="Camera height [px] when --renderer != none.")
add_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.visualizer is None:
    has_gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    args_cli.visualizer = ["newton"] if has_gui and not getattr(args_cli, "headless", False) else []

if args_cli.num_envs < 1:
    parser.error("--num_envs must be at least 1.")
if args_cli.max_steps == 0 or args_cli.max_steps < -1:
    parser.error("--max_steps must be positive or -1.")
if args_cli.renderer == "newton_warp" and args_cli.physics not in ("newton_mjwarp", "newton_mjwarp_vbd"):
    parser.error("--renderer newton_warp requires --physics newton_mjwarp or newton_mjwarp_vbd.")
if args_cli.renderer == "ovrtx":
    os.environ.setdefault("ISAAC_LAB_OVRTX_USE_OVSTAGE", "1")

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.assets.deformable_object import DeformableObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import instantiate, replace

from isaaclab_newton.physics import (  # isort: skip
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonSoftContactCfg,
    VBDSolverCfg,
)
from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg  # isort: skip
from isaaclab_isaacsim.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg  # isort: skip

from isaaclab_assets.robots.kuka_allegro import (  # isort: skip
    KUKA_ALLEGRO_CFG,
    KUKA_ALLEGRO_FRICTION_REPLACEMENTS,
)
from isaaclab_assets.robots.unitree import G129_CFG_WITH_DEX3_BASE_FIX  # isort: skip

if TYPE_CHECKING:
    from pxr import Usd

    from isaaclab.renderers import RendererCfg
    from isaaclab.scene import InteractiveScene

logger = logging.getLogger("isaaclab.examples.dexterous_pick_and_place")

SIM_DT = 1.0 / 240.0
DECIMATION = 2
CTRL_DT = SIM_DT * DECIMATION
CAPTURE_STRIDE = 2
CAPTURE_FPS = round(1.0 / (CAPTURE_STRIDE * CTRL_DT))


def run_demo(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
    spec: RobotTaskSpec,
    is_deformable: bool,
) -> dict[str, Any]:
    """Execute closed-loop multifingered pick, lift, lateral transport, placement, and retreat."""
    from isaaclab.utils.math import matrix_from_quat, quat_inv, subtract_frame_transforms

    device = sim.device
    num_envs = scene.num_envs
    robot = scene["robot"]
    env_origins = scene.env_origins

    arm_ids, _ = robot.find_joints(list(spec.arm_joint_exprs), preserve_order=True)
    hand_ids, _ = robot.find_joints(list(spec.hand_joint_names), preserve_order=True)
    arm_limits = robot.data.joint_pos_limits.torch[:, arm_ids]
    arm_lo = arm_limits[..., 0] + 0.03
    arm_hi = arm_limits[..., 1] - 0.03
    palm_body_idx = robot.find_bodies(spec.palm_body)[0][0]
    jacobi_body_idx = palm_body_idx - 1 if robot.is_fixed_base else palm_body_idx

    ik_controller = DifferentialIKController(
        DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
            ik_params={"lambda_val": 0.03},
        ),
        num_envs=num_envs,
        device=device,
    )

    q_open = torch.tensor(spec.hand_open, device=device, dtype=torch.float32).unsqueeze(0).expand(num_envs, -1)
    q_closed = torch.tensor(spec.hand_closed, device=device, dtype=torch.float32).unsqueeze(0).expand(num_envs, -1)
    palm_quat_w = (
        torch.tensor(spec.palm_quat_xyzw, device=device, dtype=torch.float32).unsqueeze(0).expand(num_envs, -1)
    )

    pick_w = env_origins + torch.tensor(spec.pick_pos, device=device, dtype=torch.float32)
    goal_w = env_origins + torch.tensor(spec.goal_pos, device=device, dtype=torch.float32)
    pre_off = torch.tensor(spec.pregrasp_offset, device=device, dtype=torch.float32)
    grasp_off = torch.tensor(spec.grasp_offset, device=device, dtype=torch.float32)
    lift_vec = torch.tensor((0.0, 0.0, spec.lift_height), device=device, dtype=torch.float32)

    p_pre = pick_w + pre_off
    p_grasp = pick_w + grasp_off
    p_lift = p_grasp + lift_vec
    p_carry = goal_w + grasp_off + lift_vec
    place_bias = (
        torch.tensor((0.0, 0.015, 0.001), device=device, dtype=torch.float32)
        if spec.name == "kuka_allegro"
        else torch.tensor((0.0, 0.020, -0.002), device=device, dtype=torch.float32)
    )
    p_place = goal_w + grasp_off + place_bias
    retreat_vec = (
        torch.tensor((-0.02, 0.008, 0.015), device=device, dtype=torch.float32)
        if spec.name == "kuka_allegro"
        else torch.tensor((-0.02, 0.0, 0.015), device=device, dtype=torch.float32)
    )
    p_retreat = (
        goal_w + pre_off + place_bias + retreat_vec if spec.name == "kuka_allegro" else goal_w + pre_off + retreat_vec
    )

    # Phase schedule: (name, step_count, start_palm_pos, end_palm_pos, start_grip, end_grip)
    schedule = (
        ("pregrasp", 50, p_pre, p_pre, 0.0, 0.0),
        ("insert", 65, p_pre, p_grasp, 0.0, 0.0),
        ("close", 55, p_grasp, p_grasp, 0.0, 1.0),
        ("lift", 65, p_grasp, p_lift, 1.0, 1.0),
        ("transport", 85, p_lift, p_carry, 1.0, 1.0),
        ("place", 70, p_carry, p_place, 1.0, 1.0),
        ("release", 40, p_place, p_place, 1.0, 0.0),
        ("retreat", 35, p_place, p_retreat, 0.0, 0.0),
        ("settle", 35, p_retreat, p_retreat, 0.0, 0.0),
    )
    episode_steps = sum(s[1] for s in schedule)

    cam_aov = "simple_shading_full_mdl" if args_cli.renderer == "ovrtx" else "rgb"
    capture_output = args_cli.output_dir is not None and args_cli.renderer != "none"
    mid_capture_step = ((50 + 65 + 55 + 65 + 42) // CAPTURE_STRIDE) * CAPTURE_STRIDE

    def reset_episode() -> torch.Tensor:
        scene.reset()
        q_init = robot.data.default_joint_pos.torch.clone()
        q_init[:, hand_ids] = q_open
        robot.write_joint_position_to_sim_index(position=q_init)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_init))
        sim.forward()
        scene.update(0.0)
        ik_controller.reset()
        # Converge elbow-up arm posture onto p_pre kinematically on rigid backends
        # (coupled VBD starts directly at the pre-solved default_joint_pos above).
        if not is_deformable:
            for _ in range(50):
                rp = robot.data.root_link_pos_w.torch
                rq = robot.data.root_link_quat_w.torch
                ep, eq = subtract_frame_transforms(
                    rp,
                    rq,
                    robot.data.body_link_pos_w.torch[:, palm_body_idx],
                    robot.data.body_link_quat_w.torch[:, palm_body_idx],
                )
                dp, dq = subtract_frame_transforms(rp, rq, p_pre, palm_quat_w)
                ik_controller.set_command(torch.cat([dp, dq], dim=-1))
                jw = robot.data.body_link_jacobian_w.torch[:, jacobi_body_idx, :, :][:, :, arm_ids]
                rbw = matrix_from_quat(quat_inv(rq))
                jb = jw.clone()
                jb[:, :3, :] = torch.bmm(rbw, jw[:, :3, :])
                jb[:, 3:, :] = torch.bmm(rbw, jw[:, 3:, :])
                qa = ik_controller.compute(ep, eq, jb, q_init[:, arm_ids])
                q_init[:, arm_ids] = torch.clamp(qa, arm_lo, arm_hi)
                robot.write_joint_position_to_sim_index(position=q_init)
                sim.forward()
                scene.update(0.0)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_init))
        robot.actuators.target_command.set_position_index(value=q_init)
        if not is_deformable:
            obj = scene["object"]
            pose = obj.data.default_root_pose.torch.clone()
            pose[:, :3] = pick_w
            obj.write_root_pose_to_sim_index(root_pose=pose)
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros((num_envs, 6), device=device))
        else:
            soft = scene["deformable"]
            nodal_state = soft.data.default_nodal_state_w.torch.clone()
            soft.write_nodal_state_to_sim_index(nodal_state)
        if args_cli.renderer != "none":
            eyes = env_origins + torch.tensor(spec.camera_eye, device=device, dtype=torch.float32)
            tgts = env_origins + torch.tensor(spec.camera_target, device=device, dtype=torch.float32)
            scene["camera"].set_world_poses_from_view(eyes, tgts)
        scene.write_data_to_sim()
        sim.forward()
        scene.update(0.0)
        ik_controller.reset()
        return q_init

    q_cmd = reset_episode()
    top_cap_mask: torch.Tensor | None = None
    bot_cap_mask: torch.Tensor | None = None
    if is_deformable:
        ref_pos = scene["deformable"].data.default_nodal_state_w.torch[..., :3]
        ref_z = ref_pos[..., 2]
        ref_span = (ref_z.max(dim=1, keepdim=True).values - ref_z.min(dim=1, keepdim=True).values).clamp(min=1e-6)
        top_cap_mask = (ref_z >= ref_z.max(dim=1, keepdim=True).values - 0.25 * ref_span).unsqueeze(-1)
        bot_cap_mask = (ref_z <= ref_z.min(dim=1, keepdim=True).values + 0.25 * ref_span).unsqueeze(-1)

    peak_lift_m = torch.zeros(num_envs, device=device)
    peak_contact_n = torch.zeros(num_envs, device=device)

    def current_object_z() -> torch.Tensor:
        if is_deformable:
            return scene["deformable"].data.nodal_pos_w.torch[..., 2].mean(dim=1).clone()
        return scene["object"].data.root_pos_w.torch[:, 2].clone()

    start_z = current_object_z()
    tag = f"{spec.name}_{args_cli.physics}_{args_cli.renderer}"
    mp4_path: Path | None = None
    last_captured_frame: np.ndarray | None = None
    captured_frame_count = 0

    with ExitStack() as stack:
        video_writer = None
        if capture_output and args_cli.output_dir is not None:
            import imageio.v2 as iio
            from PIL import Image

            args_cli.output_dir.mkdir(parents=True, exist_ok=True)
            mp4_path = args_cli.output_dir / f"{tag}.mp4"
            video_writer = stack.enter_context(
                iio.get_writer(mp4_path, fps=CAPTURE_FPS, codec="libx264", macro_block_size=None)
            )

        step_count = 0
        while sim.is_running() and (args_cli.max_steps < 0 or step_count < args_cli.max_steps):
            ep_t = step_count % episode_steps
            if ep_t == 0 and step_count > 0:
                q_cmd = reset_episode()
                start_z = current_object_z()
                peak_lift_m.zero_()
                peak_contact_n.zero_()

            # Resolve active manipulation phase and smoothly blended palm and finger targets.
            cursor = 0
            phase_name = schedule[-1][0]
            palm_des_w = p_retreat
            grip_frac = 0.0
            for name, duration, p0, p1, g0, g1 in schedule:
                if ep_t < cursor + duration:
                    alpha = _min_jerk_alpha((ep_t - cursor + 1) / duration)
                    phase_name = name
                    palm_des_w = p0 + alpha * (p1 - p0)
                    grip_frac = g0 + alpha * (g1 - g0)
                    break
                cursor += duration

            # Differential IK in root frame using backend-neutral body_link_jacobian_w.
            root_pos_w = robot.data.root_link_pos_w.torch
            root_quat_w = robot.data.root_link_quat_w.torch
            palm_pos_w = robot.data.body_link_pos_w.torch[:, palm_body_idx]
            palm_cur_quat_w = robot.data.body_link_quat_w.torch[:, palm_body_idx]

            ee_pos_b, ee_quat_b = subtract_frame_transforms(root_pos_w, root_quat_w, palm_pos_w, palm_cur_quat_w)
            des_pos_b, des_quat_b = subtract_frame_transforms(root_pos_w, root_quat_w, palm_des_w, palm_quat_w)
            ik_controller.set_command(torch.cat([des_pos_b, des_quat_b], dim=-1))

            jac_w = robot.data.body_link_jacobian_w.torch[:, jacobi_body_idx, :, :][:, :, arm_ids]
            rot_b_w = matrix_from_quat(quat_inv(root_quat_w))
            jac_b = jac_w.clone()
            jac_b[:, :3, :] = torch.bmm(rot_b_w, jac_w[:, :3, :])
            jac_b[:, 3:, :] = torch.bmm(rot_b_w, jac_w[:, 3:, :])

            q_arm_cur = robot.data.joint_pos.torch[:, arm_ids]
            q_arm_des = torch.clamp(ik_controller.compute(ee_pos_b, ee_quat_b, jac_b, q_arm_cur), arm_lo, arm_hi)

            q_cmd = q_cmd.clone()
            q_cmd[:, arm_ids] = q_arm_des
            q_cmd[:, hand_ids] = q_open + grip_frac * (q_closed - q_open)
            robot.actuators.target_command.set_position_index(value=q_cmd)

            for sub in range(DECIMATION):
                scene.write_data_to_sim()
                sim.step(render=(sub == DECIMATION - 1))
                scene.update(SIM_DT)

            if (
                video_writer is not None
                and args_cli.output_dir is not None
                and step_count < episode_steps
                and ep_t % CAPTURE_STRIDE == 0
            ):
                rgb = scene["camera"].data.output[cam_aov]
                arr = rgb.torch if hasattr(rgb, "torch") else rgb
                frame = arr[0, ..., :3].detach().cpu().numpy()
                if frame.dtype != np.uint8:
                    frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
                video_writer.append_data(frame)
                last_captured_frame = frame
                captured_frame_count += 1
                if ep_t == 0:
                    Image.fromarray(frame).save(args_cli.output_dir / f"{tag}_start.png")
                elif ep_t == mid_capture_step:
                    Image.fromarray(frame).save(args_cli.output_dir / f"{tag}_mid.png")

            if is_deformable:
                obj_pos_w = scene["deformable"].data.nodal_pos_w.torch.mean(dim=1)
            else:
                obj_pos_w = scene["object"].data.root_pos_w.torch
                net_f = scene["contacts"].data.net_forces_w.torch.norm(dim=-1).squeeze(-1)
                peak_contact_n = torch.maximum(peak_contact_n, net_f)

            peak_lift_m = torch.maximum(peak_lift_m, obj_pos_w[:, 2] - start_z)
            step_count += 1

            if step_count % 90 == 0 or ep_t + 1 == episode_steps:
                xy_err_mm = (obj_pos_w[:, :2] - goal_w[:, :2]).norm(dim=-1).mean().item() * 1e3
                logger.info(
                    "[%s | %s] step=%4d phase=%-9s peak_lift_mm=%6.1f goal_xy_err_mm=%6.1f",
                    spec.name,
                    args_cli.physics,
                    step_count,
                    phase_name,
                    peak_lift_m.mean().item() * 1e3,
                    xy_err_mm,
                )

    if last_captured_frame is not None and args_cli.output_dir is not None:
        from PIL import Image

        Image.fromarray(last_captured_frame).save(args_cli.output_dir / f"{tag}_end.png")

    final_pos_w = (
        scene["deformable"].data.nodal_pos_w.torch.mean(dim=1)
        if is_deformable
        else scene["object"].data.root_pos_w.torch
    )
    if is_deformable:
        assert top_cap_mask is not None and bot_cap_mask is not None
        nodal_w = scene["deformable"].data.nodal_pos_w.torch
        top_c = (nodal_w * top_cap_mask).sum(dim=1) / top_cap_mask.sum(dim=1).clamp(min=1)
        bot_c = (nodal_w * bot_cap_mask).sum(dim=1) / bot_cap_mask.sum(dim=1).clamp(min=1)
        axis_v = top_c - bot_c
        cos_tilt = (axis_v[:, 2] / axis_v.norm(dim=-1).clamp(min=1e-6)).clamp(-1.0, 1.0)
        final_tilt_deg = (torch.acos(cos_tilt) * (180.0 / torch.pi)).detach().cpu().tolist()
    else:
        rot_obj = matrix_from_quat(scene["object"].data.root_quat_w.torch)
        cos_tilt = rot_obj[:, 2, 2].clamp(-1.0, 1.0)
        final_tilt_deg = (torch.acos(cos_tilt) * (180.0 / torch.pi)).detach().cpu().tolist()

    goal_xy_err_mm = ((final_pos_w[:, :2] - goal_w[:, :2]).norm(dim=-1) * 1e3).detach().cpu().tolist()
    peak_lift_mm = (peak_lift_m * 1e3).detach().cpu().tolist()
    hand_clearance_mm = (
        ((robot.data.body_link_pos_w.torch[:, palm_body_idx] - final_pos_w).norm(dim=-1) * 1e3).detach().cpu().tolist()
    )

    metrics: dict[str, Any] = {
        "robot": spec.name,
        "physics": args_cli.physics,
        "renderer": args_cli.renderer,
        "num_envs": num_envs,
        "steps_executed": step_count,
        "peak_lift_mm": [round(float(x), 2) for x in peak_lift_mm],
        "final_goal_xy_error_mm": [round(float(x), 2) for x in goal_xy_err_mm],
        "final_tilt_deg": [round(float(x), 2) for x in final_tilt_deg],
        "final_palm_clearance_mm": [round(float(x), 2) for x in hand_clearance_mm],
        "peak_net_contact_force_n": (
            None if is_deformable else [round(float(x), 2) for x in peak_contact_n.detach().cpu().tolist()]
        ),
        "lifted_all": bool(all(x > 50.0 for x in peak_lift_mm)),
        "upright_all": bool(all(t < 5.0 for t in final_tilt_deg)),
        "placed_near_goal_all": bool(all(x < 40.0 and t < 5.0 for x, t in zip(goal_xy_err_mm, final_tilt_deg))),
    }

    if args_cli.output_dir is not None:
        args_cli.output_dir.mkdir(parents=True, exist_ok=True)
        if mp4_path is not None and captured_frame_count > 0:
            metrics["video_path"] = str(mp4_path)
            logger.info("Saved %d frames -> %s", captured_frame_count, mp4_path)
        (args_cli.output_dir / f"{tag}.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    return metrics


def main() -> None:
    """Configure physics and rendering backends, build the scene, and run the example."""
    configure_console_logging(vars(args_cli))
    spec = SPECS[args_cli.robot]
    is_deformable = args_cli.physics == "newton_mjwarp_vbd"

    launcher_args = argparse.Namespace(**vars(args_cli))
    if is_deformable:
        launcher_args.physics = "newton_mjwarp"

    sim_cfg = sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device)
    scene_cfg = _build_scene_cfg(spec, is_deformable, args_cli.renderer)

    with launch_simulation([sim_cfg, scene_cfg], launcher_args) as physics_cfg:
        if is_deformable:
            from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

            proxy_bodies = (
                [r"/World/envs/env_[^/]+/Robot/ee_link/.*"]
                if spec.name == "kuka_allegro"
                else [r"/World/envs/env_[^/]+/Robot/.*right_(wrist|hand)_.*"]
            )
            physics_cfg = NewtonCfg(
                solver_cfg=CouplerProxyCfg(
                    entries=[
                        CouplerEntryCfg(
                            name="rigid",
                            solver_cfg=MJWarpSolverCfg(
                                cone="elliptic",
                                ls_iterations=50,
                                integrator="implicitfast",
                                njmax=512,
                                nconmax=384,
                            ),
                            bodies=[r"/World/envs/env_[^/]+/Robot.*"],
                        ),
                        CouplerEntryCfg(
                            name="soft",
                            solver_cfg=VBDSolverCfg(
                                iterations=18,
                                rigid_body_contact_buffer_size=256,
                                rigid_body_particle_contact_buffer_size=4096,
                            ),
                            all_particles=True,
                            include_static_shapes=True,
                        ),
                    ],
                    proxies=[
                        CouplerProxyMappingCfg(
                            source="rigid",
                            destination="soft",
                            bodies=proxy_bodies,
                            collide_interval=1,
                            collision_pipeline=NewtonCollisionPipelineCfg(
                                enable_rigid_soft_full_surface_contact=True,
                            ),
                        )
                    ],
                    iterations=1,
                ),
                soft_contact_cfg=NewtonSoftContactCfg(
                    soft_contact_ke=4.5e4,
                    soft_contact_kd=3.5e-2,
                    soft_contact_mu=4.0,
                ),
                num_substeps=2,
            )
        elif isinstance(physics_cfg, NewtonCfg) and isinstance(physics_cfg.solver_cfg, MJWarpSolverCfg):
            physics_cfg.solver_cfg.integrator = "implicitfast"
            physics_cfg.solver_cfg.cone = "elliptic"
            physics_cfg.solver_cfg.impratio = 10.0
            physics_cfg.solver_cfg.iterations = 80
            physics_cfg.solver_cfg.ls_iterations = 50
            physics_cfg.solver_cfg.njmax = 512
            physics_cfg.solver_cfg.nconmax = 256
            physics_cfg.num_substeps = 2
        elif (
            physics_cfg is not None
            and spec.name == "kuka_allegro"
            and hasattr(physics_cfg, "legacy_joint_friction_replacements")
        ):
            physics_cfg = replace(physics_cfg, legacy_joint_friction_replacements=KUKA_ALLEGRO_FRICTION_REPLACEMENTS)

        if physics_cfg is not None:
            sim_cfg.physics = physics_cfg
        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view(eye=spec.camera_eye, target=spec.camera_target)
        scene = instantiate(scene_cfg)
        sim.register_interactive_scene(scene)
        sim.reset()
        logger.info("Setup complete for %s on %s.", spec.name, args_cli.physics)
        run_demo(sim, scene, spec, is_deformable)


@dataclass(frozen=True)
class RobotTaskSpec:
    """Per-embodiment workspace geometry, palm IK frame, and finger open/close postures.

    Attributes:
        name: Embodiment identifier matching the ``--robot`` flag.
        palm_body: Articulation body name tracked by task-space differential IK.
        arm_joint_exprs: Joint regex patterns controlled by the arm IK solver.
        hand_joint_names: Ordered finger joint names driven during grasp closure and release.
        hand_open: Open-hand joint position targets [rad].
        hand_closed: Closed-hand power-grasp joint position targets [rad].
        palm_quat_xyzw: Target palm orientation in world coordinates using ``(x, y, z, w)`` ordering.
        pregrasp_offset: World-aligned offset [m] from the object center to the pregrasp palm position.
        grasp_offset: World-aligned offset [m] from the object center to the palmar grasp position.
        lift_height: Vertical clearance [m] added above the grasp position during transport.
        table_center: Environment-local tabletop box center ``(x, y, z)`` [m].
        table_size: Tabletop box extents ``(dx, dy, dz)`` [m].
        pick_pos: Environment-local initial cylinder center ``(x, y, z)`` [m].
        goal_pos: Environment-local placement target center ``(x, y, z)`` [m].
        cyl_radius: Target cylinder radius [m].
        cyl_height: Target cylinder height [m].
        camera_eye: Environment-local camera eye position ``(x, y, z)`` [m].
        camera_target: Environment-local camera look-at target ``(x, y, z)`` [m].
    """

    name: str
    palm_body: str
    arm_joint_exprs: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    hand_open: tuple[float, ...]
    hand_closed: tuple[float, ...]
    palm_quat_xyzw: tuple[float, float, float, float]
    pregrasp_offset: tuple[float, float, float]
    grasp_offset: tuple[float, float, float]
    lift_height: float
    table_center: tuple[float, float, float]
    table_size: tuple[float, float, float]
    pick_pos: tuple[float, float, float]
    goal_pos: tuple[float, float, float]
    cyl_radius: float
    cyl_height: float
    camera_eye: tuple[float, float, float]
    camera_target: tuple[float, float, float]


KUKA_ALLEGRO_SPEC = RobotTaskSpec(
    name="kuka_allegro",
    palm_body="palm_link",
    arm_joint_exprs=("iiwa7_joint_[1-7]",),
    hand_joint_names=(
        "index_joint_0",
        "index_joint_1",
        "index_joint_2",
        "index_joint_3",
        "middle_joint_0",
        "middle_joint_1",
        "middle_joint_2",
        "middle_joint_3",
        "ring_joint_0",
        "ring_joint_1",
        "ring_joint_2",
        "ring_joint_3",
        "thumb_joint_0",
        "thumb_joint_1",
        "thumb_joint_2",
        "thumb_joint_3",
    ),
    hand_open=(
        0.0,
        -0.14,
        0.04,
        0.04,
        0.0,
        -0.14,
        0.04,
        0.04,
        0.0,
        -0.14,
        0.04,
        0.04,
        1.45,
        0.02,
        0.02,
        0.02,
    ),
    hand_closed=(
        0.0,
        0.91,
        0.98,
        0.83,
        0.0,
        0.91,
        0.98,
        0.83,
        0.0,
        0.91,
        0.98,
        0.83,
        1.45,
        0.74,
        0.90,
        0.90,
    ),
    # (-0.5, 0.5, -0.5, 0.5): +X_palm (fingers) -> -Y_w, +Z_palm (palmar normal) -> +X_w, -Y_palm (thumb/index) -> +Z_w.
    palm_quat_xyzw=(-0.5, 0.5, -0.5, 0.5),
    pregrasp_offset=(-0.145, 0.018, 0.010),
    grasp_offset=(-0.031, 0.018, 0.010),
    lift_height=0.155,
    table_center=(0.50, 0.02, 0.14),
    table_size=(0.48, 0.68, 0.28),
    pick_pos=(0.48, -0.10, 0.340),
    goal_pos=(0.48, 0.12, 0.340),
    cyl_radius=0.026,
    cyl_height=0.12,
    camera_eye=(1.10, -0.72, 0.78),
    camera_target=(0.44, 0.01, 0.38),
)

G1_DEX3_SPEC = RobotTaskSpec(
    name="g1_dex3",
    palm_body="right_hand_palm_link",
    arm_joint_exprs=(
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ),
    hand_joint_names=(
        "right_hand_index_0_joint",
        "right_hand_index_1_joint",
        "right_hand_middle_0_joint",
        "right_hand_middle_1_joint",
        "right_hand_thumb_0_joint",
        "right_hand_thumb_1_joint",
        "right_hand_thumb_2_joint",
    ),
    hand_open=(0.01, 0.01, 0.01, 0.01, 0.0, 0.60, -0.01),
    hand_closed=(0.90, 1.05, 0.90, 1.05, 0.0, -0.45, -1.00),
    palm_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
    pregrasp_offset=(-0.180, -0.045, 0.012),
    grasp_offset=(-0.076, -0.045, 0.012),
    lift_height=0.11,
    table_center=(0.42, -0.14, 0.42),
    table_size=(0.38, 0.60, 0.84),
    pick_pos=(0.35, -0.22, 0.900),
    goal_pos=(0.35, -0.06, 0.900),
    cyl_radius=0.024,
    cyl_height=0.12,
    camera_eye=(0.98, -0.78, 1.28),
    camera_target=(0.28, -0.14, 0.92),
)

SPECS: dict[str, RobotTaskSpec] = {
    "kuka_allegro": KUKA_ALLEGRO_SPEC,
    "g1_dex3": G1_DEX3_SPEC,
}


def _make_renderer_cfg(renderer_name: str) -> RendererCfg | None:
    """Instantiate the requested kit-less camera renderer configuration."""
    if renderer_name == "newton_warp":
        from isaaclab_newton.renderers import NewtonWarpRendererCfg

        return NewtonWarpRendererCfg(enable_shadows=True)
    if renderer_name == "ovrtx":
        from isaaclab_ov.renderers import OVRTXRendererCfg

        return OVRTXRendererCfg(enable_shadows=True, log_level="warn")
    return None


def _spawn_kuka_hand_colliders(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: object,
) -> Usd.Prim:
    """Compensate link gravity on KUKA-Allegro and bind hand friction for coupled VBD contact."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    from isaaclab.sim.spawners.from_files import spawn_from_usd

    use_vbd = args_cli.physics == "newton_mjwarp_vbd"
    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    for root_prim in sim_utils.find_matching_prims(prim_path):
        bound_mat, _ = UsdShade.MaterialBindingAPI(root_prim).ComputeBoundMaterial("physics")
        for p in Usd.PrimRange(root_prim):
            p_str = str(p.GetPath())
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                p.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
            if use_vbd and bound_mat and "/ee_link/" in p_str and "/collisions/" in p_str and p.IsA(UsdGeom.Gprim):
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(
                        bound_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
                    )
    return prim


def _spawn_g1_hand_colliders(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: object,
) -> Usd.Prim:
    """Promote wrist and hand ``/collisions`` Xforms onto child ``UsdGeom.Gprim`` colliders.

    Torso and leg ``/collisions`` prims remain untouched so ``UsdPhysics.FilteredPairsAPI``
    self-collision exclusions between adjacent hip and pelvis links stay active.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab.sim.spawners.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    for root_prim in sim_utils.find_matching_prims(prim_path):
        for p in Usd.PrimRange(root_prim):
            p_str = str(p.GetPath())
            if "_hand_" not in p_str and "_wrist_" not in p_str:
                continue
            if p_str.endswith("/collisions") and p.HasAPI(UsdPhysics.CollisionAPI):
                p.RemoveAPI(UsdPhysics.CollisionAPI)
            elif "/collisions/" in p_str and p.IsA(UsdGeom.Gprim):
                UsdPhysics.CollisionAPI.Apply(p)
                if p.IsA(UsdGeom.Mesh):
                    mc = UsdPhysics.MeshCollisionAPI.Apply(p)
                    mc.CreateApproximationAttr("convexHull")
    return prim


def _build_robot_cfg(spec: RobotTaskSpec, high_friction: UsdPhysicsRigidBodyMaterialCfg) -> ArticulationCfg:
    """Return an articulation configuration tuned for cross-backend task-space IK and grasping."""
    if spec.name == "kuka_allegro":
        cfg = replace(KUKA_ALLEGRO_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        cfg.spawn = replace(
            cfg.spawn,
            make_uninstanceable=True,
            physics_material=high_friction,
            func=_spawn_kuka_hand_colliders,
        )
        kuka_jp = {k: v for k, v in cfg.init_state.joint_pos.items() if not k.startswith("iiwa7_")}
        kuka_jp.update(
            {
                "iiwa7_joint_1": 0.7179,
                "iiwa7_joint_2": 0.4455,
                "iiwa7_joint_3": -0.3000,
                "iiwa7_joint_4": -2.0400,
                "iiwa7_joint_5": -1.1170,
                "iiwa7_joint_6": 1.6634,
                "iiwa7_joint_7": 0.3086,
            }
        )
        cfg.init_state = replace(cfg.init_state, joint_pos=kuka_jp)
        cfg.actuators = {
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["iiwa7_joint_[1-7]"],
                joint_effort_limit={
                    "iiwa7_joint_(1|2)": 176.0,
                    "iiwa7_joint_(3|4|5)": 110.0,
                    "iiwa7_joint_(6|7)": 40.0,
                },
                stiffness=1800.0,
                damping=90.0,
                armature=0.01,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["(index|middle|ring|thumb)_joint_[0-3]"],
                joint_effort_limit=1.9,
                stiffness=10.5,
                damping=0.50,
                armature=0.002,
            ),
        }
        return cfg

    # Unitree G1 29-DoF with Dex3 hands (fixed pelvis): zero initial leg angles + ImplicitActuatorCfg
    # keep hip/knee/ankle stationary (0.0 deg == 0.0 rad) across Newton MJWarp, OvPhysX, and VBD.
    cfg = replace(G129_CFG_WITH_DEX3_BASE_FIX, prim_path="{ENV_REGEX_NS}/Robot")
    cfg.spawn = replace(
        cfg.spawn,
        make_uninstanceable=True,
        physics_material=high_friction,
        func=_spawn_g1_hand_colliders,
        rigid_props=replace(cfg.spawn.rigid_props, disable_gravity=True),
    )
    joint_pos = {k: 0.0 for k in cfg.init_state.joint_pos}
    joint_pos.update(
        {
            "left_elbow_joint": -0.30,
            "right_shoulder_pitch_joint": 0.3109,
            "right_shoulder_roll_joint": -0.3186,
            "right_shoulder_yaw_joint": -0.2504,
            "right_elbow_joint": -0.1342,
            "right_wrist_roll_joint": 0.3855,
            "right_wrist_pitch_joint": -0.0852,
            "right_wrist_yaw_joint": 0.2785,
            "left_hand_index_0_joint": -0.12,
            "left_hand_index_1_joint": -0.12,
            "left_hand_middle_0_joint": -0.12,
            "left_hand_middle_1_joint": -0.12,
            "left_hand_thumb_0_joint": 0.0,
            "left_hand_thumb_1_joint": -0.20,
            "left_hand_thumb_2_joint": 0.14,
            "right_hand_index_0_joint": 0.01,
            "right_hand_index_1_joint": 0.01,
            "right_hand_middle_0_joint": 0.01,
            "right_hand_middle_1_joint": 0.01,
            "right_hand_thumb_0_joint": 0.0,
            "right_hand_thumb_1_joint": 0.60,
            "right_hand_thumb_2_joint": -0.01,
        }
    )
    cfg.init_state = replace(cfg.init_state, pos=(0.0, 0.0, 0.81), joint_pos=joint_pos)
    cfg.actuators = {
        "body_hold": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_.*",
                ".*_knee_joint",
                ".*_ankle_.*",
                "waist_.*",
                "left_shoulder_.*",
                "left_elbow_joint",
                "left_wrist_.*",
                "left_hand_.*",
            ],
            joint_effort_limit=200.0,
            stiffness=250.0,
            damping=25.0,
            armature=0.02,
        ),
        "right_arm": ImplicitActuatorCfg(
            joint_names_expr=list(spec.arm_joint_exprs),
            joint_effort_limit=60.0,
            stiffness=220.0,
            damping=26.0,
            armature=0.02,
        ),
        "right_hand": ImplicitActuatorCfg(
            joint_names_expr=list(spec.hand_joint_names),
            joint_effort_limit=2.6,
            stiffness=8.5,
            damping=0.70,
            armature=0.004,
        ),
    }
    return cfg


def _build_scene_cfg(spec: RobotTaskSpec, is_deformable: bool, renderer_name: str) -> InteractiveSceneCfg:
    """Construct the tabletop manipulation scene for the selected robot, physics mode, and renderer."""
    high_friction = UsdPhysicsRigidBodyMaterialCfg(static_friction=2.2, dynamic_friction=1.9, restitution=0.0)
    coll_props = [sim_utils.UsdPhysicsCollisionCfg(), PhysxCollisionCfg(contact_offset=0.002, rest_offset=0.0)]
    cam_aov = "simple_shading_full_mdl" if renderer_name == "ovrtx" else "rgb"

    scene_cfg = InteractiveSceneCfg(
        num_envs=args_cli.num_envs,
        env_spacing=2.6,
        lazy_sensor_update=False,
    )
    dome_intensity = 900.0 if renderer_name == "ovrtx" else 0.55
    sun_intensity = 1800.0 if renderer_name == "ovrtx" else 0.85
    scene_cfg.light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=dome_intensity, color=(0.78, 0.80, 0.84)),
    )
    scene_cfg.sun = AssetBaseCfg(
        prim_path="/World/SunLight",
        spawn=sim_utils.DistantLightCfg(intensity=sun_intensity, angle=0.53, color=(1.0, 0.98, 0.95)),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3251, 0.3251, 0.0, 0.8881)),
    )

    if is_deformable:
        scene_cfg.ground = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/GroundSlab",
            spawn=sim_utils.CuboidCfg(
                size=(2.4, 2.4, 0.08),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.28, 0.30, 0.34), roughness=0.65),
                physics_material=high_friction,
                collision_props=coll_props,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.04)),
        )
        scene_cfg.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=spec.table_size,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.74, 0.76, 0.79), roughness=0.55),
                physics_material=high_friction,
                collision_props=coll_props,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=spec.table_center),
        )
    else:
        kin_rigid = [
            sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            PhysxRigidBodyCfg(disable_gravity=True),
        ]
        scene_cfg.ground = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/GroundSlab",
            spawn=sim_utils.MeshCuboidCfg(
                size=(2.4, 2.4, 0.08),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.28, 0.30, 0.34), roughness=0.65),
                physics_material=high_friction,
                collision_props=coll_props,
                rigid_props=kin_rigid,
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.04)),
        )
        scene_cfg.table = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.MeshCuboidCfg(
                size=spec.table_size,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.74, 0.76, 0.79), roughness=0.55),
                physics_material=high_friction,
                collision_props=coll_props,
                rigid_props=kin_rigid,
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=spec.table_center),
        )

    # Visual-only placement target coaster on the tabletop so the cylinder rests flat on the table.
    table_top_z = spec.table_center[2] + 0.5 * spec.table_size[2]
    goal_pad_pos = (spec.goal_pos[0], spec.goal_pos[1], table_top_z + 0.0015)
    scene_cfg.goal_pad = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/GoalPad",
        cloning_contexts=None if args_cli.physics.startswith("newton") else (),
        spawn=sim_utils.CylinderCfg(
            radius=spec.cyl_radius * 1.65,
            height=0.003,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.68, 0.38), roughness=0.4),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=goal_pad_pos),
    )

    scene_cfg.robot = _build_robot_cfg(spec, high_friction)

    if is_deformable:
        nu = 0.32
        E = float(args_cli.youngs_modulus)
        k_mu = E / (2.0 * (1.0 + nu))
        k_lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        scene_cfg.deformable = DeformableObjectCfg(
            prim_path="{ENV_REGEX_NS}/DeformableObject",
            spawn=sim_utils.MeshCylinderCfg(
                radius=spec.cyl_radius,
                height=spec.cyl_height,
                edge_refinement=11.0,
                volume_deformable_props=[],
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.56, 0.88), roughness=0.35),
                physics_material=NewtonDeformableBodyMaterialCfg(
                    density=420.0,
                    k_mu=k_mu,
                    k_lambda=k_lam,
                    particle_radius=0.0025,
                ),
            ),
            init_state=DeformableObjectCfg.InitialStateCfg(pos=spec.pick_pos, rot=(0.0, 0.0, 0.0, 1.0)),
        )
    else:
        scene_cfg.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=sim_utils.MeshCylinderCfg(
                radius=spec.cyl_radius,
                height=spec.cyl_height,
                axis="Z",
                activate_contact_sensors=True,
                physics_material=high_friction,
                collision_props=[
                    *coll_props,
                    sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
                ],
                mass_props=sim_utils.MassCfg(mass=0.08),
                rigid_props=PhysxRigidBodyCfg(
                    solver_position_iteration_count=32,
                    solver_velocity_iteration_count=4,
                    max_depenetration_velocity=1.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.86, 0.26, 0.18), metallic=0.08, roughness=0.36
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=spec.pick_pos, rot=(0.0, 0.0, 0.0, 1.0)),
        )
        scene_cfg.contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            update_period=0.0,
            history_length=0,
            track_air_time=False,
        )

    if renderer_name != "none":
        scene_cfg.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            update_period=0.0,
            update_latest_camera_pose=True,
            width=args_cli.render_width,
            height=args_cli.render_height,
            data_types=[cam_aov],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=25.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 20.0),
            ),
            renderer_cfg=_make_renderer_cfg(renderer_name),
        )

    return scene_cfg


def _min_jerk_alpha(u: float) -> float:
    """Evaluate the minimum-jerk scalar interpolation polynomial on ``[0, 1]``."""
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


if __name__ == "__main__":
    main()
