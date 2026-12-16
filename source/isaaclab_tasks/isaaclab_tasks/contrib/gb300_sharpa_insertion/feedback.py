# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Two-way coupling at the prescribed plug endpoint for pickup under gravity."""

import newton
import numpy as np
import warp as wp
from isaaclab_newton.physics import VBDSolver
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    evaluate_rod_bend_twist_force_hessian_z,
    evaluate_rod_stretch_shear_force_hessian,
)

from .endpoint import EndpointVBD


@wp.kernel
def _reaction(
    pairs: wp.array(dtype=wp.vec2i),
    joints: wp.array(dtype=int),
    children: wp.array(dtype=int),
    parent_frame: wp.array(dtype=wp.transform),
    child_frame: wp.array(dtype=wp.transform),
    com: wp.array(dtype=wp.vec3),
    q: wp.array(dtype=wp.transform),
    prev: wp.array(dtype=wp.transform),
    linear: wp.array(dtype=wp.vec3),
    angular: wp.array(dtype=wp.vec3),
    dofs: wp.array(dtype=int),
    kd: wp.array(dtype=float),
    dt: float,
    mapping: wp.array(dtype=int),
    loads: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    head, tip = pairs[i][0], pairs[i][1]
    j = joints[i]
    c = children[j]
    p0 = prev[tip] * parent_frame[j]
    c0 = prev[c] * child_frame[j]
    p1 = q[tip] * parent_frame[j]
    c1 = q[c] * child_frame[j]
    # After the final dual update, the elastic stretch/shear and bend/twist
    # loads are in the parent material frame. Add damping once using the same
    # joint frames and geometric rod Jacobian as the VBD solve.
    d = dofs[j]
    lin_kd = wp.vec3(kd[d], kd[d + 1], kd[d + 2])
    ang_kd = wp.vec3(kd[d + 3], kd[d + 4], kd[d + 5])
    zero = wp.vec3(0.0)
    force, arm, _, _, _ = evaluate_rod_stretch_shear_force_hessian(
        p1, c1, p0, c0, q[head], q[c], com[head], com[c], True, zero, zero, linear[j], lin_kd, True, dt
    )
    # Rest curvature cancels in the damping difference. Its contribution to
    # the elastic moment is already included in the angular dual.
    moment, _, _curvature, _ = evaluate_rod_bend_twist_force_hessian_z(
        wp.transform_get_rotation(p1),
        wp.transform_get_rotation(c1),
        zero,
        0.0,
        wp.transform_get_rotation(p0),
        wp.transform_get_rotation(c0),
        True,
        zero,
        zero,
        zero,
        zero,
        angular[j],
        ang_kd,
        True,
        dt,
    )
    loads[mapping[head]] = wp.spatial_vector(force, arm + moment)


class _Feedback(EndpointVBD):
    def __init__(self, model: newton.Model, **kwargs):
        super().__init__(model, **kwargs)
        joints = np.flatnonzero(model.joint_type.numpy() == int(newton.JointType.ROD))
        # Look up the first flexible span by joint topology, independent of
        # body numbering in the coupled solver view.
        tip_ids = self._endpoint_pairs.numpy()[:, 1]
        parents = model.joint_parent.numpy()[joints]
        by_parent = dict(zip(parents, joints, strict=True))
        if len(by_parent) != len(joints) or not np.isin(tip_ids, parents).all():
            raise ValueError("Expected one outgoing rod joint per cable endpoint")
        self._exit_joints = wp.array([int(by_parent[t]) for t in tip_ids], dtype=int, device=self.device)

    def coupling_harvest_proxy_wrenches(
        self,
        body_local_to_proxy_global: wp.array[int],
        out_body_f: wp.array[wp.spatial_vector],
        *,
        body_qd_before: wp.array[wp.spatial_vector],
        state: newton.State,
        state_out: newton.State,
        contacts: newton.Contacts | None,
        dt: float,
    ) -> None:
        """Return the first joint's reaction at the plug center of mass [N, N·m]."""
        out_body_f.zero_()
        wp.launch(
            _reaction,
            dim=len(self._endpoint_pairs),
            inputs=[
                self._endpoint_pairs,
                self._exit_joints,
                self.model.joint_child,
                self.model.joint_X_p,
                self.model.joint_X_c,
                self.model.body_com,
                state_out.body_q,
                self._coupling_body_q_prev_snapshot,
                self.joint_lambda_lin,
                self.joint_lambda_ang,
                self.model.joint_qd_start,
                self.model.joint_target_kd,
                dt,
                body_local_to_proxy_global,
                out_body_f,
            ],
            device=self.device,
        )


class FeedbackSolver(VBDSolver):
    """Prescribe the plug terminal and return the jacket reaction to the rigid plug."""

    solver_class = _Feedback
