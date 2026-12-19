# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain randomization (pad/thread friction, implicit thread torque) and curriculum ramps."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import warp as wp
from newton import ModelFlags
from newton.solvers import SolverMuJoCo

from .geometry import MetricThreadSpec, bolt_prim_name, nut_prim_name
from .nut_threading_env_cfg import CurriculumCfg, RandomizationCfg


def ramp_progress(global_env_steps: float, window: tuple[float, float] | None) -> float:
    """Linear ramp in ``[0, 1]`` over ``window = (start_steps, end_steps)``; degenerate windows return ``1.0``."""
    if window is None or float(window[1]) <= float(window[0]):
        return 1.0
    lo, hi = float(window[0]), float(window[1])
    return max(0.0, min(1.0, (global_env_steps - lo) / (hi - lo)))


class DomainRandomizer:
    """Manages per-episode pad/fastener friction DR, MuJoCo thread resistance torque, and curriculum state."""

    def __init__(
        self,
        *,
        sim,
        num_envs: int,
        specs: tuple[MetricThreadSpec, ...],
        rand_cfg: RandomizationCfg,
        curr_cfg: CurriculumCfg,
        pad_mu: float,
        major_diam_m: torch.Tensor,
        across_flats_m: torch.Tensor,
        nut_height_m: torch.Tensor,
        device: torch.device | str,
    ) -> None:
        self._sim = sim
        self._num_envs = num_envs
        self._specs = specs
        self._rand_cfg = rand_cfg
        self._curr_cfg = curr_cfg
        self._major_diam_m = major_diam_m
        self._across_flats_m = across_flats_m
        self._nut_height_m = nut_height_m
        self._device = device
        self._nut_slots = torch.arange(len(specs), dtype=torch.long, device=device)

        self.has_grip_friction_dr = rand_cfg.grip_friction_range[1] > rand_cfg.grip_friction_range[0]
        self.has_bolt_friction_dr = rand_cfg.bolt_friction_range[1] > rand_cfg.bolt_friction_range[0]
        self.has_screw_torque_dr = rand_cfg.screw_torque_range_nm[1] > 0.0

        self.grip_friction = torch.full((num_envs,), float(pad_mu), dtype=torch.float32, device=device)
        self.bolt_friction = torch.full((num_envs,), 0.4, dtype=torch.float32, device=device)
        self.screw_torque_nm = torch.zeros(num_envs, dtype=torch.float32, device=device)

        self.current_tilt_max_deg = min(float(curr_cfg.tilt_start_deg), float(curr_cfg.tilt_max_deg))
        self.current_non_hex_frac = 0.0
        self.current_torque_scale = 0.0

        self.nut_spin_dofs: torch.Tensor | None = None
        self.dof_frictionloss: torch.Tensor | None = None

        self._bind_shape_tables()

    def _bind_shape_tables(self) -> None:
        model = self._sim.backend_manager.backend.model
        shape_world = model.shape_world.numpy()
        shape_labels = [str(lbl) for lbl in model.shape_label]

        def _bind_table(kind: str, fragments: Sequence[str]) -> torch.Tensor:
            table = [[-1] * len(fragments) for _ in range(self._num_envs)]
            for s_idx, lbl in enumerate(shape_labels):
                w = int(shape_world[s_idx])
                if 0 <= w < self._num_envs:
                    for col, frag in enumerate(fragments):
                        if frag in lbl:
                            if table[w][col] >= 0:
                                raise RuntimeError(
                                    f"Expected 1 {kind} shape matching {frag!r} in world {w}, "
                                    f"found multiple ({table[w][col]} and {s_idx})."
                                )
                            table[w][col] = s_idx
                            break
            missing = [
                (w, fragments[col]) for w in range(self._num_envs) for col in range(len(fragments)) if table[w][col] < 0
            ]
            if missing:
                raise RuntimeError(f"Failed to bind {kind} Newton shapes (first missing: {missing[:4]}).")
            return torch.tensor(table, dtype=torch.int32, device=self._device)

        self.pad_shapes = _bind_table("pad", ("/thumb_pad", "/index_pad"))
        self.nut_shapes = _bind_table("nut", [f"/{nut_prim_name(s.name)}/" for s in self._specs])
        self.bolt_shapes = _bind_table("bolt", [f"/{bolt_prim_name(s.name)}/" for s in self._specs])

        # Bind MuJoCo-Warp geom_friction indices so per-episode DR writes on GPU in place without
        # triggering SolverMuJoCo's ModelFlags.SHAPE_PROPERTIES host sync and contact fast-path invalidation.
        self.direct_geom_friction = False
        self.mjw_geom_friction: torch.Tensor | None = None
        self.pad_geoms: torch.Tensor | None = None
        self.nut_geoms: torch.Tensor | None = None
        self.bolt_geoms: torch.Tensor | None = None

        solver = self._sim.backend_manager.backend.solver
        if (
            isinstance(solver, SolverMuJoCo)
            and solver.mjw_model is not None
            and solver.mjc_geom_to_newton_shape is not None
        ):
            gf_torch = wp.to_torch(solver.mjw_model.geom_friction)
            if gf_torch.shape[0] >= self._num_envs:
                m2n_np = solver.mjc_geom_to_newton_shape.numpy()
                world_maps = [
                    {int(s_id): g_id for g_id, s_id in enumerate(m2n_np[w]) if s_id >= 0} for w in range(self._num_envs)
                ]

                def _shapes_to_geoms(shape_tbl: torch.Tensor) -> torch.Tensor:
                    s_np = shape_tbl.cpu().numpy()
                    g_np = np.array([[world_maps[w].get(int(s), -1) for s in s_np[w]] for w in range(self._num_envs)])
                    return torch.tensor(g_np, dtype=torch.long, device=self._device)

                pad_g = _shapes_to_geoms(self.pad_shapes)
                nut_g = _shapes_to_geoms(self.nut_shapes)
                bolt_g = _shapes_to_geoms(self.bolt_shapes)
                if bool((pad_g >= 0).all() and (nut_g >= 0).all() and (bolt_g >= 0).all()):
                    self.mjw_geom_friction = gf_torch
                    self.pad_geoms, self.nut_geoms, self.bolt_geoms = pad_g, nut_g, bolt_g
                    self.direct_geom_friction = True

    def _write_friction(
        self,
        env_ids: torch.Tensor,
        mu: torch.Tensor,
        shapes: torch.Tensor,
        geoms: torch.Tensor | None,
        *,
        with_torsional_rolling: bool,
    ) -> bool:
        """Write sliding (and optionally condim-6 torsional/rolling) friction to Newton shapes and MJWarp geoms."""
        model = self._sim.backend_manager.backend.model
        if model is None:
            return False
        mu_col = mu.unsqueeze(-1)
        prim_s = shapes[env_ids].long()
        wp.to_torch(model.shape_material_mu)[prim_s] = mu_col.expand_as(prim_s)
        if with_torsional_rolling:
            mu_tors = mu_col * (0.5 * self._across_flats_m.unsqueeze(0))
            mu_roll = mu_col * (2.0 * self._nut_height_m.unsqueeze(0))
            if model.shape_material_mu_torsional is not None:
                wp.to_torch(model.shape_material_mu_torsional)[prim_s] = mu_tors
            if model.shape_material_mu_rolling is not None:
                wp.to_torch(model.shape_material_mu_rolling)[prim_s] = mu_roll
        if not self.direct_geom_friction:
            return True
        gf, env_col, prim_g = self.mjw_geom_friction, env_ids.unsqueeze(-1), geoms[env_ids]
        gf[env_col, prim_g, 0] = mu_col.expand_as(prim_g)
        if with_torsional_rolling:
            gf[env_col, prim_g, 1] = mu_tors
            gf[env_col, prim_g, 2] = mu_roll
        return False

    def reset_episodes(self, env_ids: torch.Tensor, active_nut_idx: torch.Tensor, global_env_steps: float) -> None:
        """Sample per-episode pad/thread friction DR and curriculum-ramped thread resistance torque."""
        m = int(env_ids.numel())
        if m == 0:
            return
        dev = self._device
        shape_changed = False

        if self.has_grip_friction_dr:
            g_lo, g_hi = self._rand_cfg.grip_friction_range
            mu_grip = g_lo + torch.rand((m,), dtype=torch.float32, device=dev) * (g_hi - g_lo)
            self.grip_friction[env_ids] = mu_grip
            # Pads carry geom_priority=2 (so pad sliding mu sets pad-nut friction); nuts also scale condim-6 terms.
            shape_changed |= self._write_friction(
                env_ids, mu_grip, self.pad_shapes, self.pad_geoms, with_torsional_rolling=False
            )
            shape_changed |= self._write_friction(
                env_ids, mu_grip, self.nut_shapes, self.nut_geoms, with_torsional_rolling=True
            )

        if self.has_bolt_friction_dr:
            b_lo, b_hi = self._rand_cfg.bolt_friction_range
            mu_bolt = b_lo + torch.rand((m,), dtype=torch.float32, device=dev) * (b_hi - b_lo)
            self.bolt_friction[env_ids] = mu_bolt
            shape_changed |= self._write_friction(
                env_ids, mu_bolt, self.bolt_shapes, self.bolt_geoms, with_torsional_rolling=True
            )

        if shape_changed:
            self._sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

        if self.has_screw_torque_dr:
            self.current_torque_scale = ramp_progress(global_env_steps, self._curr_cfg.screw_torque_ramp_env_steps)
            t_lo, t_hi = self._rand_cfg.screw_torque_range_nm
            tau_raw = (
                t_lo + torch.rand((m,), dtype=torch.float32, device=dev) * (t_hi - t_lo)
            ) * self.current_torque_scale
            act = active_nut_idx[env_ids]
            if self._rand_cfg.screw_torque_ref_diameter_m > 0.0:
                tau_raw = tau_raw * self._major_diam_m[act] / float(self._rand_cfg.screw_torque_ref_diameter_m)
            tau_cap = (
                2.0
                * self.grip_friction[env_ids]
                * float(self._rand_cfg.screw_max_pinch_force_n)
                * (0.5 * self._across_flats_m[act])
            )
            self.screw_torque_nm[env_ids] = torch.minimum(tau_raw, tau_cap)
        else:
            self.current_torque_scale = 0.0
            self.screw_torque_nm[env_ids] = 0.0

    def _bind_thread_friction(self, sim_dt: float, num_substeps: int) -> None:
        backend = self._sim.backend_manager.backend
        solver = backend.solver
        if not isinstance(solver, SolverMuJoCo) or solver.mj_model is None or solver.mjw_model is None:
            raise RuntimeError("Thread resistance torque DR requires Newton's SolverMuJoCo backend.")
        model = backend.model
        body_world = model.body_world.numpy()
        mjc_body_to_newton = solver.mjc_body_to_newton.numpy()[0]
        dofs = []
        for spec in self._specs:
            suffix = f"/{nut_prim_name(spec.name)}"
            bodies = [b for b, lbl in enumerate(model.body_label) if body_world[b] == 0 and str(lbl).endswith(suffix)]
            if len(bodies) != 1:
                raise RuntimeError(f"Expected one world-0 Newton body ending in {suffix!r}, found {bodies}.")
            mjc_body = int(np.flatnonzero(mjc_body_to_newton == bodies[0])[0])
            jnt = int(solver.mj_model.body_jntadr[mjc_body])
            if jnt < 0 or int(solver.mj_model.jnt_type[jnt]) != 0:
                raise RuntimeError(f"{suffix} is not on a MuJoCo free joint.")
            dofs.append(int(solver.mj_model.body_dofadr[mjc_body]) + 5)
        self.nut_spin_dofs = torch.tensor(dofs, dtype=torch.long, device=self._device)
        substep_dt = float(sim_dt) / max(1, int(num_substeps))
        wp.to_torch(solver.mjw_model.dof_solref)[:, self.nut_spin_dofs] = torch.tensor(
            [2.0 * substep_dt, 1.0], device=self._device
        )
        wp.to_torch(solver.mjw_model.dof_solimp)[:, self.nut_spin_dofs] = torch.tensor(
            [0.9999, 0.9999, 0.001, 0.5, 2.0], device=self._device
        )
        self.dof_frictionloss = wp.to_torch(solver.mjw_model.dof_frictionloss)

    def apply_thread_friction(
        self,
        *,
        active_nut_idx: torch.Tensor,
        active_engaged: torch.Tensor,
        sim_dt: float,
        num_substeps: int,
    ) -> None:
        """Apply implicit Coulomb frictionloss to each env's active engaged nut spin DOF and zero inactive slots."""
        if not self.has_screw_torque_dr:
            return
        if self.nut_spin_dofs is None:
            self._bind_thread_friction(sim_dt, num_substeps)
        active_slot_engaged = active_engaged.unsqueeze(-1) & (
            self._nut_slots.unsqueeze(0) == active_nut_idx.unsqueeze(-1)
        )
        self.dof_frictionloss[: self._num_envs, self.nut_spin_dofs] = torch.where(
            active_slot_engaged, self.screw_torque_nm.unsqueeze(-1), 0.0
        )
