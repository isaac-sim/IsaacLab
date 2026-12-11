# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment setup for the G1 terrain traversals."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv


class G1TerrainEnv(ManagerBasedRLEnv):
    """A fixed course with explicit resets and absolute joint position actions."""

    def reset(self, **kwargs):
        """Initialize solver and sensor buffers with a neutral airborne step before resetting."""
        result = super().reset(**kwargs)
        if self.cfg.warmup_height is None:
            return result
        robot = self.scene["robot"]
        pose = robot.data.root_pose_w.torch.clone()
        pose[:, 2] = self.cfg.warmup_height
        robot.write_root_pose_to_sim(pose)
        self.step(robot.data.default_joint_pos.torch.clone())
        return super().reset(**kwargs)

    def prepare_view(self) -> None:
        """Prepare scene appearance after initializing physics."""
        from pxr import Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

        from isaaclab.sim import bind_visual_material  # noqa: PLC0415

        stage = self.sim.stage
        for name, material_cfg in self.cfg.robot_visual_materials.items():
            material_cfg.func(f"/World/G1Looks/{name}", material_cfg)
        dark_parts = {
            "head_link",
            "pelvis",
            "left_hip_pitch_link",
            "right_hip_pitch_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        }
        for prim in Usd.PrimRange(stage.GetPrimAtPath(self.scene["robot"].cfg.spawn.spawn_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetName().startswith("imu_in_"):
                UsdGeom.Imageable(prim).MakeInvisible()
            if prim.GetName() == "visuals":
                prim.SetInstanceable(False)
                for part in prim.GetChildren():
                    if part.GetName() == "logo_link":
                        UsdGeom.Imageable(part).MakeInvisible()
                    else:
                        material = "/World/G1Looks/" + ("dark" if part.GetName() in dark_parts else "light")
                        bind_visual_material(part.GetPath(), material)
        self.sim.forward()
        self.scene.update(0.0)
        if self.cfg.scene.depth_camera is not None:
            self.scene["depth_camera"].update(0.0, force_recompute=True)
            terrain = stage.GetPrimAtPath(f"{self.cfg.scene.terrain.prim_path}/terrain")
            terrain.GetVariantSet("appearance").SetVariantSelection("visual")
