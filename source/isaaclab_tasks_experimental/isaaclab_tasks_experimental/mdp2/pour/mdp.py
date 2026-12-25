# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of Franka pouring: cup geometry, filtered joint commands, particle summaries, safety and progress.

Unsafe states take precedence over particle delivery in every reward and termination.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import warp as wp
from isaaclab_experimental.mdp2 import Implementation, State, Term, TermContext

from isaaclab.utils.warp.math import quat_error_magnitude


@dataclass(frozen=True)
class CupGeometry:
    """Dimensions of one base-origin rectangular cup [m]."""

    inner_width: float
    inner_depth: float
    cavity_depth: float
    wall_thickness: float
    bottom_thickness: float

    @property
    def rim_height(self) -> float:
        """Cup rim height above its base [m]."""
        return self.bottom_thickness + self.cavity_depth

    @property
    def outer_half_extents(self) -> tuple[float, float, float]:
        """Half extents of the complete outer envelope [m]."""
        return (
            0.5 * self.inner_width + self.wall_thickness,
            0.5 * self.inner_depth + self.wall_thickness,
            0.5 * self.rim_height,
        )

    @property
    def inner_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Lower and upper cavity bounds in the cup frame [m]."""
        return (
            (-0.5 * self.inner_width, -0.5 * self.inner_depth, self.bottom_thickness),
            (0.5 * self.inner_width, 0.5 * self.inner_depth, self.rim_height),
        )


SOURCE_CUP_GEOMETRY = CupGeometry(0.042, 0.042, 0.110, 0.007, 0.009)
TARGET_CUP_GEOMETRY = CupGeometry(0.140, 0.140, 0.065, 0.009, 0.009)
CUP_GRASP_HEIGHT = 0.083
CUP_GRASP_TCP_QUAT_C = (0.0, 2.0**-0.5, 0.0, 2.0**-0.5)
MPM_COLLIDER_MARGIN = 0.004
TCP_OFFSET = (0.0, 0.0, 0.107)  # Franka tool point in the hand frame [m]


_GRASP_POINT = wp.constant(wp.vec3f(0.0, 0.0, CUP_GRASP_HEIGHT))
_GRASP_QUAT = wp.constant(wp.quatf(*CUP_GRASP_TCP_QUAT_C))


@wp.func
def _arm_delta(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    episode_length: wp.array(dtype=wp.int32),
    scale: float,
    alpha: float,
    delta: wp.array2d(dtype=float),
    filtered_step: wp.array(dtype=float),
) -> None:
    # Smooth once per control step, but apply the delta to the latest position at every physics step.
    step = float(episode_length[world])
    for i in range(joint_ids.shape[0]):
        if step != filtered_step[world]:
            delta[world, i] = wp.lerp(delta[world, i], scale * action[world, i], alpha)
        joint = joint_ids[i]
        joint_pos_target[world, joint] = joint_pos[world, joint] + delta[world, i]
    filtered_step[world] = step


arm_delta = Term(
    warp=_arm_delta,
    shape=("worlds", "joint_ids"),
    state={"delta": State(shape=("worlds", "joint_ids")), "filtered_step": State(initial=-1.0)},
)
"""Relative arm position commands [rad] with an exponential moving average."""


@wp.func
def _gripper(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    open_position: float,
    close_position: float,
    alpha: float,
) -> None:
    # The reset event restores the finger command, including any grasp preload.
    previous = joint_pos_target[world, joint_ids[0]]
    command = wp.where(action[world, 0] < 0.0, close_position, open_position)
    target = wp.lerp(previous, command, alpha)
    for i in range(joint_ids.shape[0]):
        joint_pos_target[world, joint_ids[i]] = target


gripper = Term(warp=_gripper, shape=("worlds", 1))
"""Symmetric finger target [m], filtered once per control step. Negative actions close the hand."""


@wp.func
def tcp_pose(hand_pose: wp.transformf, tcp_offset: wp.vec3f) -> wp.transformf:
    """Return the tool pose [m, xyzw] given a hand-frame offset [m]."""
    return wp.transformf(wp.transform_point(hand_pose, tcp_offset), wp.transform_get_rotation(hand_pose))


@wp.func
def _canonical(quat: wp.quatf) -> wp.quatf:
    return wp.where(quat[3] < 0.0, -quat, quat)


@wp.func
def grasp_error(cup_pose: wp.transformf, tcp_pose: wp.transformf) -> wp.quatf:
    """Return the TCP orientation relative to the nearest of four equivalent cup-side grasp frames."""
    relative = wp.quat_inverse(wp.transform_get_rotation(cup_pose)) * wp.transform_get_rotation(tcp_pose)
    nearest = wp.quat_inverse(_GRASP_QUAT) * relative
    for side in range(1, 4):
        turn = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), float(side) * 0.5 * wp.pi)
        error = wp.quat_inverse(turn * _GRASP_QUAT) * relative
        # The absolute scalar component is the cosine of half the angle to this grasp.
        if wp.abs(error[3]) > wp.abs(nearest[3]):
            nearest = error
    return _canonical(nearest)


@wp.func
def _observation_pose(pose: wp.transformf) -> wp.transformf:
    # A failed world's terminal observations must stay finite. Safety checks still see the raw state.
    if wp.isfinite(wp.transform_get_translation(pose)) and wp.isfinite(wp.transform_get_rotation(pose)):
        return pose
    return wp.transform_identity()


@wp.func
def _pose_element(pose: wp.transformf, element: int) -> float:
    pose = _observation_pose(pose)
    if element < 3:
        return wp.transform_get_translation(pose)[element]
    return _canonical(wp.transform_get_rotation(pose))[element - 3]


@wp.func
def _tool_pose(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    tcp_offset: wp.vec3f,
) -> float:
    hand = wp.transform_inverse(root_link_pose_w[world]) * body_link_pose_w[world, body_ids[0]]
    return _pose_element(tcp_pose(hand, tcp_offset), element)


tool_pose = Term(warp=_tool_pose, shape=("worlds", 7))
"""Tool pose [m, xyzw] in the robot base frame."""


@wp.func
def _cup_pose(
    world: int, element: int, pose_w: wp.array(dtype=wp.transformf), env_origins: wp.array(dtype=wp.vec3f)
) -> float:
    pose = pose_w[world]
    local = wp.transformf(
        wp.transform_get_translation(pose) - env_origins[world], wp.normalize(wp.transform_get_rotation(pose))
    )
    return _pose_element(local, element)


cup_pose = Term(warp=_cup_pose, shape=("worlds", 7))
"""Cup pose [m, xyzw] in the environment frame."""


@wp.func
def _tcp_to_grasp(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    cup_pose_w: wp.array(dtype=wp.transformf),
    tcp_offset: wp.vec3f,
) -> float:
    hand = _observation_pose(body_link_pose_w[world, body_ids[0]])
    cup = _observation_pose(cup_pose_w[world])
    tool = wp.transform_point(hand, tcp_offset)
    return (_GRASP_POINT - wp.transform_point(wp.transform_inverse(cup), tool))[element]


tcp_to_grasp = Term(warp=_tcp_to_grasp, shape=("worlds", 3))
"""Offset from the TCP to the grasp point in the source cup frame [m]."""


@wp.func
def _grasp_to_tcp_quat(
    world: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    cup_pose_w: wp.array(dtype=wp.transformf),
) -> float:
    hand = _observation_pose(body_link_pose_w[world, body_ids[0]])
    return grasp_error(_observation_pose(cup_pose_w[world]), hand)[element]


grasp_to_tcp_quat = Term(warp=_grasp_to_tcp_quat, shape=("worlds", 4))
"""Canonical orientation error of the tool relative to the nearest grasp."""


@wp.func
def _target_position(
    world: int, element: int, cup_pose_w: wp.array(dtype=wp.transformf), target_pose_w: wp.array(dtype=wp.transformf)
) -> float:
    cup = _observation_pose(cup_pose_w[world])
    target = _observation_pose(target_pose_w[world])
    return wp.transform_get_translation(wp.transform_inverse(cup) * target)[element]


target_position = Term(warp=_target_position, shape=("worlds", 3))
"""Receiver position in the source cup frame [m]."""


@wp.func
def _contact(
    world: int,
    finger: int,
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    joint = joint_ids[finger]
    return wp.max(0.0, joint_pos[world, joint] - joint_pos_target[world, joint])


contact = Term(warp=_contact, shape=("worlds", "joint_ids"))
"""Finger deflection against the position command [m]."""


@wp.func
def _time_remaining(
    world: int, episode_length: wp.array(dtype=wp.int32), episode_length_s: float, step_dt: float
) -> float:
    return wp.max(0.0, 1.0 - float(episode_length[world]) * step_dt / episode_length_s)


time_remaining = Term(warp=_time_remaining)
"""Fraction of the episode remaining for an episode duration and step size in [s]."""


_SOURCE_LO, _SOURCE_HI = (wp.constant(wp.vec3f(*v)) for v in SOURCE_CUP_GEOMETRY.inner_bounds)
_TARGET_LO, _TARGET_HI = (wp.constant(wp.vec3f(*v)) for v in TARGET_CUP_GEOMETRY.inner_bounds)
_SPILL_MARGIN = wp.constant(MPM_COLLIDER_MARGIN)


@wp.func
def inside(point: wp.vec3f, lower: wp.vec3f, upper: wp.vec3f, margin: float) -> bool:
    """Check inclusive box bounds with a margin [m] along each axis."""
    for axis in range(3):  # noqa: SIM110 - Warp does not support generator expressions.
        if not (lower[axis] - margin <= point[axis] and point[axis] <= upper[axis] + margin):
            return False
    return True


@wp.kernel
def _accumulate(
    positions: wp.array2d(dtype=wp.vec3f),
    velocities: wp.array2d(dtype=wp.vec3f),
    source: wp.array(dtype=wp.transformf),
    target: wp.array(dtype=wp.transformf),
    origins: wp.array(dtype=wp.vec3f),
    lower: wp.vec3f,
    upper: wp.vec3f,
    margin: float,
    table_height: float,
    sums: wp.array2d(dtype=float),
):
    world, particle = wp.tid()
    p = positions[world, particle]
    v = velocities[world, particle]
    local = p - origins[world]
    if not inside(local, lower, upper, 0.0) or not wp.isfinite(v):
        wp.atomic_add(sums, world, 16, 1.0)
        return

    # Source takes precedence even where the two expanded cavities overlap.
    in_source = inside(wp.transform_point(wp.transform_inverse(source[world]), p), _SOURCE_LO, _SOURCE_HI, margin)
    if in_source:
        wp.atomic_add(sums, world, 0, 1.0)
    elif inside(wp.transform_point(wp.transform_inverse(target[world]), p), _TARGET_LO, _TARGET_HI, margin):
        wp.atomic_add(sums, world, 1, 1.0)
        return
    elif local[2] <= table_height + wp.max(margin, _SPILL_MARGIN):
        wp.atomic_add(sums, world, 2, 1.0)
        return
    else:
        wp.atomic_add(sums, world, 15, 1.0)

    # Accumulate offsets, so distant worlds retain the same precision as world zero.
    start = wp.where(in_source, 3, 9)
    offset = p - wp.transform_get_translation(wp.where(in_source, source[world], target[world]))
    for axis in range(3):
        wp.atomic_add(sums, world, start + axis, offset[axis])
        wp.atomic_add(sums, world, start + 3 + axis, v[axis])


@wp.kernel
def _normalize(
    source: wp.array(dtype=wp.transformf),
    target: wp.array(dtype=wp.transformf),
    source_velocity: wp.array(dtype=wp.spatial_vectorf),
    count: int,
    sums: wp.array2d(dtype=float),
):
    w = wp.tid()
    for region in range(2):
        start = 3 + region * 6
        n = sums[w, wp.where(region == 0, 0, 15)]
        if n > 0.0:
            offset = wp.vec3f(sums[w, start], sums[w, start + 1], sums[w, start + 2]) / n
            vel = wp.vec3f(sums[w, start + 3], sums[w, start + 4], sums[w, start + 5]) / n
            if region == 0:
                twist = source_velocity[w]
                vel -= wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), offset)
            q = wp.transform_get_rotation(wp.where(region == 0, source[w], target[w]))
            x = wp.quat_rotate_inv(q, offset) / wp.where(region == 0, 0.12, 0.30)
            v = wp.quat_rotate_inv(q, vel) / 2.0
            for axis in range(3):
                sums[w, start + axis] = x[axis]
                sums[w, start + 3 + axis] = v[axis]
    for i in range(3):
        sums[w, i] /= float(count)
    sums[w, 15] /= float(count)


def _summarize(
    positions, velocities, source, target, source_velocity, origins, lower, upper, margin, table_height, out
):
    out.zero_()
    wp.launch(
        _accumulate,
        positions.shape,
        inputs=[
            positions,
            velocities,
            source,
            target,
            origins,
            wp.vec3f(*lower),
            wp.vec3f(*upper),
            margin,
            table_height,
        ],
        outputs=[out],
        device=out.device,
    )
    wp.launch(
        _normalize,
        positions.shape[0],
        inputs=[source, target, source_velocity, positions.shape[1], out],
        device=out.device,
    )


summary = Term(warp=_summarize, shape=("worlds", 17))
"""Particle statistics per world. Columns 0–2 are the source, delivered and spilled fractions.

Columns 3–5 and 6–8 are the mean position and velocity relative to the moving source cup, in its frame,
scaled by 0.12 m and 2 m/s. Columns 9–11 and 12–14 give the same quantities for airborne particles in the
fixed receiver frame, scaled by 0.30 m and 2 m/s. Column 15 is the airborne fraction. Column 16 counts
invalid particles and is used only for safety checks.
"""


@wp.func
def _features(world: int, column: int, summary: wp.array2d(dtype=float)) -> float:
    return summary[world, column]


@wp.func
def _cup_velocity(
    world: int, column: int, velocity: wp.array(dtype=wp.spatial_vectorf), radius: float, speed: float
) -> float:
    return velocity[world][column] * wp.where(column < 3, 1.0, radius) / speed


features = Term(warp=_features, shape=("worlds", 16))
cup_velocity = Term(warp=_cup_velocity, shape=("worlds", 6))


_SOURCE = wp.constant(wp.vec3f(*SOURCE_CUP_GEOMETRY.outer_half_extents))
_TARGET = wp.constant(wp.vec3f(*TARGET_CUP_GEOMETRY.outer_half_extents))


@wp.func
def cups_overlap(source: wp.transformf, target: wp.transformf, clearance: float) -> bool:
    """Test the two base-origin cup boxes for overlap in the source frame, including clearance [m]."""
    relative = wp.transform_inverse(source) * target
    offset = wp.transform_point(relative, wp.vec3f(0.0, 0.0, _TARGET[2])) - wp.vec3f(0.0, 0.0, _SOURCE[2])
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(relative))
    a = _SOURCE + wp.vec3f(0.5 * clearance)
    b = _TARGET + wp.vec3f(0.5 * clearance)
    absolute = wp.mat33f()
    for i in range(3):
        for j in range(3):
            absolute[i, j] = wp.abs(rotation[i, j]) + 1.0e-6
    for i in range(3):
        if wp.abs(offset[i]) > a[i] + wp.dot(absolute[i], b):
            return False
        if wp.abs(wp.dot(offset, wp.transpose(rotation)[i])) > b[i] + wp.dot(wp.transpose(absolute)[i], a):
            return False
    # Nine edge cross products complete the six face normals.
    for i in range(3):
        k = (i + 1) % 3
        last = (i + 2) % 3
        for j in range(3):
            m = (j + 1) % 3
            n = (j + 2) % 3
            distance = wp.abs(offset[last] * rotation[k, j] - offset[k] * rotation[last, j])
            radius_a = a[k] * absolute[last, j] + a[last] * absolute[k, j]
            radius_b = b[m] * absolute[i, n] + b[n] * absolute[i, m]
            if distance > radius_a + radius_b:
                return False
    return True


@wp.func
def _rigid_failure(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    limits: wp.array2d(dtype=wp.vec2f),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=int),
    origins: wp.array(dtype=wp.vec3f),
    source: wp.array(dtype=wp.transformf),
    target: wp.array(dtype=wp.transformf),
    velocity: wp.array(dtype=wp.spatial_vectorf),
    tcp_offset: wp.vec3f,
    clearance: float,
    joint_margin: float,
    max_joint_speed: float,
    max_speed: float,
    max_spin: float,
    lower: wp.vec3f,
    upper: wp.vec3f,
) -> float:
    for j in range(joint_pos.shape[1]):
        q = joint_pos[world, j]
        bounds = limits[world, j]
        if not (
            q >= bounds[0] - joint_margin
            and q <= bounds[1] + joint_margin
            and wp.abs(joint_vel[world, j]) <= max_joint_speed
        ):
            return 1.0
    tool = tcp_pose(body_link_pose_w[world, body_ids[0]], tcp_offset)
    for i in range(3):
        pose = wp.where(i == 0, tool, wp.where(i == 1, source[world], target[world]))
        if not inside(wp.transform_get_translation(pose) - origins[world], lower, upper, 0.0):
            return 1.0
        if not (wp.abs(wp.length(wp.transform_get_rotation(pose)) - 1.0) <= 0.1):
            return 1.0
    if not (
        wp.length(wp.spatial_top(velocity[world])) <= max_speed
        and wp.length(wp.spatial_bottom(velocity[world])) <= max_spin
    ):
        return 1.0
    return float(cups_overlap(source[world], target[world], clearance))


@wp.func
def _failure(world: int, rigid: wp.array(dtype=float), summary: wp.array2d(dtype=float), max_spill: float) -> float:
    return float(rigid[world] > 0.0 or summary[world, 16] > 0.0 or summary[world, 2] > max_spill)


def _validate_target_fraction(ctx: TermContext, fraction: float) -> None:
    if isinstance(fraction, bool) or not isinstance(fraction, Real) or not 0.0 < fraction <= 1.0:
        raise ValueError("The delivery fraction must be a number in (0, 1].")


@wp.func
def _target_fraction(world: int, command: wp.array(dtype=float), fraction: float):
    command[world] = fraction


@wp.func
def _success(
    world: int, summary: wp.array2d(dtype=float), failure: wp.array(dtype=float), fraction: wp.array(dtype=float)
) -> float:
    return float(failure[world] == 0.0 and summary[world, 1] >= fraction[world])


@wp.func
def _pulse(world: int, value: wp.array(dtype=float), step_dt: float) -> float:
    # Rewards integrate over the control period. Terminal pulses have a fixed integral.
    return value[world] / step_dt


rigid_failure = Term(warp=_rigid_failure)
failure = Term(warp=_failure)
target_fraction = Term(warp=_target_fraction, init=_validate_target_fraction)
success = Term(warp=_success)
pulse = Term(warp=_pulse)


_GRASP_WIDTH = wp.constant(2.0 * SOURCE_CUP_GEOMETRY.outer_half_extents[1])
_MOUTH = wp.constant(wp.vec3f(0.0, 0.0, SOURCE_CUP_GEOMETRY.rim_height))
_RIM_HEIGHT = wp.constant(TARGET_CUP_GEOMETRY.rim_height)


@wp.func
def _proximity(distance: float, radius: float) -> float:
    x = wp.clamp(1.0 - distance / radius, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@wp.func
def _potential(
    cup: wp.transformf,
    target: wp.transformf,
    tool: wp.transformf,
    distance: float,
    lift: float,
    width: float,
    command: float,
    contact: float,
) -> float:
    # Approach with an open hand. The opening bonus disappears at the grasp pose.
    angle = quat_error_magnitude(grasp_error(cup, tool), wp.quat_identity())
    pose = (1.0 - wp.tanh(distance / 0.2)) * (1.0 - 0.5 * wp.tanh(angle / 0.75))
    opening = wp.clamp((width - _GRASP_WIDTH) / (0.08 - _GRASP_WIDTH), 0.0, 1.0)
    approach = pose + 0.15 * (1.0 - pose) * opening

    # Both the measured closure and the commanded preload must support a physical grasp.
    preload = wp.clamp((0.04 - command) / (0.04 - 0.024), 0.0, 1.0)
    grasp = _proximity(distance, 0.025) * wp.min(1.0 - opening, preload) * contact
    grasp_lift = grasp * (0.4 + 0.6 * wp.clamp(lift / 0.1, 0.0, 1.0))

    # A tilted cup earns progress only with its mouth above and near the receiver.
    offset = wp.transform_point(cup, _MOUTH) - wp.transform_get_translation(target)
    radius = wp.length(wp.vec2f(offset[0], offset[1]))
    clearance = wp.clamp((offset[2] - _RIM_HEIGHT) / 0.15, 0.0, 1.0)
    alignment = 1.0 - wp.tanh(radius / 0.2)
    axis = wp.transform_vector(cup, wp.vec3f(0.0, 0.0, 1.0))
    tilt = wp.acos(wp.clamp(axis[2], -1.0, 1.0)) / wp.radians(140.0)
    aligned_tilt = _proximity(radius, 0.15) * wp.min(tilt, 1.0)
    return 0.20 * approach + grasp_lift * (0.30 + 0.25 * clearance * (alignment + aligned_tilt))


@wp.func
def _learning(
    world: int,
    success: wp.array(dtype=float),
    failure: wp.array(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    reset_info: wp.array2d(dtype=float),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    cup_pose_w: wp.array(dtype=wp.transformf),
    target_pose_w: wp.array(dtype=wp.transformf),
    joint_pos: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    env_origins: wp.array(dtype=wp.vec3f),
    tcp_offset: wp.vec3f,
    contact_min_deflection: float,
    step_dt: float,
    minimum_progress: float,
    minimum_episode_steps: int,
    dwell_time_s: float,
    baseline: wp.array(dtype=float),
    advanced: wp.array(dtype=float),
    lifted: wp.array(dtype=float),
    lost_grasp_dwell: wp.array(dtype=float),
) -> float:
    cup = cup_pose_w[world]
    tool = tcp_pose(body_link_pose_w[world, body_ids[0]], tcp_offset)
    lift = wp.transform_get_translation(cup)[2] - env_origins[world][2]
    distance = wp.length(wp.transform_get_translation(tool) - wp.transform_point(cup, _GRASP_POINT))
    left = joint_pos[world, joint_ids[0]]
    right = joint_pos[world, joint_ids[1]]
    width = left + right
    command = joint_pos_target[world, joint_ids[0]]
    deflection = wp.min(left - command, right - joint_pos_target[world, joint_ids[1]])
    contact = wp.clamp(deflection / contact_min_deflection, 0.0, 1.0)
    current = _potential(cup, target_pose_w[world], tool, distance, lift, width, command, contact)

    # The reset hook runs after restoring the scene, with the episode counter cleared.
    if episode_length[world] == 0:
        baseline[world] = current
        advanced[world] = 0.0
        lifted[world] = 0.0
        lost_grasp_dwell[world] = 0.0
        return 0.0

    # Grasp rows already demonstrate a lift. Losing contact for consecutive steps builds the critic's dwell signal.
    held = (
        distance <= 0.018
        and wp.abs(width - _GRASP_WIDTH) <= 0.006
        and command <= 0.027001
        and deflection >= contact_min_deflection
    )
    if reset_info[world, 1] > 0.0 or (held and lift >= 0.05):
        lifted[world] = 1.0
    if lifted[world] > 0.0 and not held:
        steps = wp.max(wp.ceil(dwell_time_s / step_dt), 1.0)
        lost_grasp_dwell[world] = wp.min(1.0, lost_grasp_dwell[world] + 1.0 / steps)
    else:
        lost_grasp_dwell[world] = 0.0

    # Require real progress from the measured baseline and the next milestone of the sampled row.
    # Only particle transfer can complete the last milestone, even on the first step.
    goal = wp.max(baseline[world] + minimum_progress, reset_info[world, 0])
    reached = goal < 1.0 - 1.0e-6 and current >= goal and episode_length[world] >= minimum_episode_steps
    if failure[world] == 0.0 and (reached or success[world] > 0.0):
        advanced[world] = 1.0
    return advanced[world]


learning = Term(
    warp=Implementation(compute=_learning, reset=_learning),
    params={"minimum_progress": 0.08, "minimum_episode_steps": 3, "dwell_time_s": 0.05},
    state={"baseline": State(), "advanced": State(), "lifted": State(), "lost_grasp_dwell": State()},
)
"""Latch safe advancement for reset sampling and track the normalized grasp-loss dwell over dwell_time_s [s].

The two columns of reset_info give the next milestone and whether the sampled state starts grasping.
"""
