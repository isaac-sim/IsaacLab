# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from math import pi as PI

import numpy as np
import pytest
import scipy.spatial.transform as scipy_tf
import torch

import isaaclab.utils.math as math_utils
from isaaclab.test.utils import DeviceScope, test_devices

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

DECIMAL_PRECISION = 5
"""Precision of the test.

This value is used since float operations are inexact. For reference:
https://github.com/pytorch/pytorch/issues/17678
"""


@pytest.mark.parametrize("device", test_devices())
def test_scale_unscale_transform(device):
    """Test scale_transform and unscale_transform."""
    size = (5, 4, 3)

    inputs = torch.tensor(range(math.prod(size)), device=device, dtype=torch.float32).reshape(size)

    # test with same size
    scale_same = 2.0
    lower_same = -scale_same * torch.ones(size, device=device)
    upper_same = scale_same * torch.ones(size, device=device)
    output_same = math_utils.scale_transform(inputs, lower_same, upper_same)
    expected_output_same = inputs / scale_same
    torch.testing.assert_close(output_same, expected_output_same)
    output_unscale_same = math_utils.unscale_transform(output_same, lower_same, upper_same)
    torch.testing.assert_close(output_unscale_same, inputs)

    # test with broadcasting
    scale_per_batch = 3.0
    lower_per_batch = -scale_per_batch * torch.ones(size[1:], device=device)
    upper_per_batch = scale_per_batch * torch.ones(size[1:], device=device)
    output_per_batch = math_utils.scale_transform(inputs, lower_per_batch, upper_per_batch)
    expected_output_per_batch = inputs / scale_per_batch
    torch.testing.assert_close(output_per_batch, expected_output_per_batch)
    output_unscale_per_batch = math_utils.unscale_transform(output_per_batch, lower_per_batch, upper_per_batch)
    torch.testing.assert_close(output_unscale_per_batch, inputs)

    # test offset between lower and upper
    lower_offset = -3.0 * torch.ones(size[1:], device=device)
    upper_offset = 2.0 * torch.ones(size[1:], device=device)
    output_offset = math_utils.scale_transform(inputs, lower_offset, upper_offset)
    expected_output_offset = (inputs + 0.5) / 2.5
    torch.testing.assert_close(output_offset, expected_output_offset)
    output_unscale_offset = math_utils.unscale_transform(output_offset, lower_offset, upper_offset)
    torch.testing.assert_close(output_unscale_offset, inputs)


@pytest.mark.parametrize("device", test_devices())
def test_saturate(device):
    "Test saturate of a tensor of differed shapes and device."
    size = (5, 4, 3)

    num_elements = math.prod(size)
    input = torch.tensor(range(num_elements), device=device, dtype=torch.float32).reshape(size)

    # testing with same size
    lower_same = -2.0 * torch.ones(size, device=device)
    upper_same = 2.0 * torch.ones(size, device=device)
    output_same = math_utils.saturate(input, lower_same, upper_same)
    assert torch.all(torch.greater_equal(output_same, lower_same)).item()
    assert torch.all(torch.less_equal(output_same, upper_same)).item()
    # testing with broadcasting
    lower_per_batch = -2.0 * torch.ones(size[1:], device=device)
    upper_per_batch = 3.0 * torch.ones(size[1:], device=device)
    output_per_batch = math_utils.saturate(input, lower_per_batch, upper_per_batch)
    assert torch.all(torch.greater_equal(output_per_batch, lower_per_batch)).item()
    assert torch.all(torch.less_equal(output_per_batch, upper_per_batch)).item()


@pytest.mark.parametrize("device", test_devices())
def test_normalize(device):
    """Test normalize of a tensor along its last dimension and check the norm of that dimension is close to 1.0."""
    size = (5, 4, 3)

    num_elements = math.prod(size)
    input = torch.tensor(range(num_elements), device=device, dtype=torch.float32).reshape(size)
    output = math_utils.normalize(input)
    norm = torch.linalg.norm(output, dim=-1)
    torch.testing.assert_close(norm, torch.ones(size[0:-1], device=device))


@pytest.mark.parametrize("device", test_devices())
def test_copysign(device):
    """Test copysign by copying a sign from both a negative and positive value and
    verify that the new sign is the same.
    """

    size = (10, 2)

    input_mag_pos = 2.0
    input_mag_neg = -3.0

    input = torch.tensor(range(20), device=device, dtype=torch.float32).reshape(size)
    value_pos = math_utils.copysign(input_mag_pos, input)
    value_neg = math_utils.copysign(input_mag_neg, input)
    torch.testing.assert_close(abs(input_mag_pos) * torch.ones_like(input), value_pos)
    torch.testing.assert_close(abs(input_mag_neg) * torch.ones_like(input), value_neg)

    input_neg_dim1 = input.clone()
    input_neg_dim1[:, 1] = -input_neg_dim1[:, 1]
    value_neg_dim1_pos = math_utils.copysign(input_mag_pos, input_neg_dim1)
    value_neg_dim1_neg = math_utils.copysign(input_mag_neg, input_neg_dim1)
    expected_value_neg_dim1_pos = abs(input_mag_pos) * torch.ones_like(input_neg_dim1)
    expected_value_neg_dim1_pos[:, 1] = -expected_value_neg_dim1_pos[:, 1]
    expected_value_neg_dim1_neg = abs(input_mag_neg) * torch.ones_like(input_neg_dim1)
    expected_value_neg_dim1_neg[:, 1] = -expected_value_neg_dim1_neg[:, 1]

    torch.testing.assert_close(expected_value_neg_dim1_pos, value_neg_dim1_pos)
    torch.testing.assert_close(expected_value_neg_dim1_neg, value_neg_dim1_neg)


@pytest.mark.parametrize("device", test_devices())
def test_is_identity_pose(device):
    """Test is_identity_pose method."""
    # Single row identity pose (xyzw format)
    identity_pos = torch.zeros(3, device=device)
    identity_rot = torch.tensor((0.0, 0.0, 0.0, 1.0), device=device)
    assert math_utils.is_identity_pose(identity_pos, identity_rot) is True

    # Modified single row pose (not identity)
    identity_pos = torch.tensor([1.0, 0.0, 0.0], device=device)
    identity_rot = torch.tensor((0.0, 1.0, 0.0, 1.0), device=device)
    assert math_utils.is_identity_pose(identity_pos, identity_rot) is False

    # Multi-row identity pose (xyzw format)
    identity_pos = torch.zeros(3, 3, device=device)
    identity_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], device=device)
    assert math_utils.is_identity_pose(identity_pos, identity_rot) is True

    # q and -q represent the same rotation, including within a batch.
    identity_rot[1] = -identity_rot[1]
    assert math_utils.is_identity_pose(identity_pos, identity_rot) is True
    assert math_utils.is_identity_pose(identity_pos[0], -identity_rot[0]) is True
    # A negative scalar component alone is not sufficient for identity.
    identity_rot[1] = torch.tensor([0.0, 0.0, 0.0, -2.0], device=device)
    assert math_utils.is_identity_pose(identity_pos, identity_rot) is False
    identity_rot[1] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=device)
    assert math_utils.is_identity_pose(identity_pos, identity_rot) is False

    # Modified multi-row pose (not identity)
    identity_pos = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device=device)
    identity_rot = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], device=device)
    assert math_utils.is_identity_pose(identity_pos, identity_rot) is False


@pytest.mark.parametrize("device", test_devices())
def test_axis_angle_from_quat_approximation(device):
    """Test the Taylor approximation from axis_angle_from_quat method.

    This test checks for unstable conversions where theta is very small, and finite gradients at the identity.
    """
    # Generate a small rotation quaternion
    # Small angle
    theta = torch.Tensor([0.0000001]).to(device)
    # Arbitrary normalized axis of rotation in rads, (x,y,z)
    axis = [-0.302286, 0.205494, -0.930803]
    # Generate quaternion in xyzw format: [qx, qy, qz, qw]
    qw = torch.cos(theta / 2)
    quat_vect = [d * torch.sin(theta / 2) for d in axis] + [qw]
    quaternion = torch.tensor(quat_vect, dtype=torch.float32, device=device)

    # Convert quaternion to axis-angle
    axis_angle_computed = math_utils.axis_angle_from_quat(quaternion)

    # Expected axis-angle representation
    axis_angle_expected = torch.tensor([theta * d for d in axis], dtype=torch.float32, device=device)

    # Assert that the computed values are close to the expected values
    torch.testing.assert_close(axis_angle_computed, axis_angle_expected)

    # both signs of the identity map to zero with d(rotation)/d(xyz) = 2 after sign canonicalization
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]], device=device, requires_grad=True)
    (grad,) = torch.autograd.grad(math_utils.axis_angle_from_quat(identity).sum(), identity)
    expected_grad = torch.tensor([[2.0, 2.0, 2.0, 0.0], [-2.0, -2.0, -2.0, 0.0]], device=device)
    torch.testing.assert_close(grad, expected_grad)


@pytest.mark.parametrize("device", test_devices())
def test_quat_error_magnitude(device):
    """Test quat_error_magnitude method."""
    # No rotation (xyzw format)
    q1 = torch.Tensor([0, 0, 0, 1]).to(device)
    q2 = torch.Tensor([0, 0, 0, 1]).to(device)
    expected_diff = torch.Tensor([0.0]).to(device)
    q12_diff = math_utils.quat_error_magnitude(q1, q2)
    assert math.isclose(q12_diff.item(), expected_diff.item(), rel_tol=1e-5)

    # PI/2 rotation around x (xyzw format)
    q1 = torch.Tensor([0, 0, 0, 1.0]).to(device)
    q2 = torch.Tensor([0.7071068, 0, 0, 0.7071068]).to(device)
    expected_diff = torch.Tensor([PI / 2]).to(device)
    q12_diff = math_utils.quat_error_magnitude(q1, q2)
    assert math.isclose(q12_diff.item(), expected_diff.item(), rel_tol=1e-5)

    # PI rotation around y (xyzw format)
    q1 = torch.Tensor([0, 0, 0, 1.0]).to(device)
    q2 = torch.Tensor([0.0, 1.0, 0, 0.0]).to(device)
    expected_diff = torch.Tensor([PI]).to(device)
    q12_diff = math_utils.quat_error_magnitude(q1, q2)
    assert math.isclose(q12_diff.item(), expected_diff.item(), rel_tol=1e-5)

    # Batched inputs (xyzw format)
    q1 = torch.stack(
        [torch.Tensor([0, 0, 0, 1]), torch.Tensor([0, 0, 0, 1.0]), torch.Tensor([0, 0, 0, 1.0])], dim=0
    ).to(device)
    q2 = torch.stack(
        [torch.Tensor([0, 0, 0, 1]), torch.Tensor([0.7071068, 0, 0, 0.7071068]), torch.Tensor([0.0, 1.0, 0, 0.0])],
        dim=0,
    ).to(device)
    expected_diff = (
        torch.stack([torch.Tensor([0.0]), torch.Tensor([PI / 2]), torch.Tensor([PI])], dim=0).flatten().to(device)
    )
    q12_diff = math_utils.quat_error_magnitude(q1, q2)
    torch.testing.assert_close(q12_diff, expected_diff)


@pytest.mark.parametrize("device", test_devices())
def test_quat_unique(device):
    """Test quat_unique method."""
    # Include positive, negative, and zero scalar parts (a half-turn).
    quats = torch.tensor([[0.6, 0.0, 0.0, 0.8], [-0.6, 0.0, 0.0, -0.8], [1.0, 0.0, 0.0, 0.0]], device=device)

    pos_real_quats = math_utils.quat_unique(quats)

    # The real part (w, at index 3 in xyzw format) must be nonnegative.
    assert torch.all(pos_real_quats[:, 3] >= 0).item()

    non_pos_indices = quats[:, 3] < 0
    # Check quaternion is negated if real part was negative
    torch.testing.assert_close(pos_real_quats[non_pos_indices], -quats[non_pos_indices])
    torch.testing.assert_close(pos_real_quats[~non_pos_indices], quats[~non_pos_indices])


@pytest.mark.parametrize("device", test_devices())
def test_quat_mul(device: str) -> None:
    """quat_mul matches scipy's rotation composition and keeps tiny components exact against the identity."""
    torch.manual_seed(0)
    q1 = math_utils.random_orientation(num=1024, device=device)
    q2 = math_utils.random_orientation(num=1024, device=device)
    expected = (scipy_tf.Rotation.from_quat(q1.cpu().numpy()) * scipy_tf.Rotation.from_quat(q2.cpu().numpy())).as_quat()
    expected = torch.tensor(expected, device=device, dtype=torch.float32)
    torch.testing.assert_close(math_utils.quat_unique(math_utils.quat_mul(q1, q2)), math_utils.quat_unique(expected))

    small = torch.tensor([[1e-12, 2e-12, -3e-12, 1.0]], device=device)
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    torch.testing.assert_close(math_utils.quat_mul(small, identity), small, atol=0.0, rtol=0.0)
    torch.testing.assert_close(math_utils.quat_mul(identity, small), small, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("origin", ["opengl", "ros", "world"])
@pytest.mark.parametrize("target", ["opengl", "ros", "world"])
def test_convention_converter(device, origin, target):
    """Check camera conventions and input shapes against known rotations, including native CUDA TF32."""
    previous_precision = torch.backends.cuda.matmul.fp32_precision
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        # Each convention describes the same two rotations; the second is the identity in ROS.
        quats = {
            "ros": torch.tensor(
                [[0.33985114, 0.82047325, -0.42470819, -0.17591989], [0.0, 0.0, 0.0, 1.0]], device=device
            ),
            "opengl": torch.tensor(
                [[0.17591988, 0.42470818, 0.82047324, 0.33985113], [1.0, 0.0, 0.0, 0.0]], device=device
            ),
            "world": torch.tensor(
                [[-0.27984815, -0.1159169, 0.88047623, -0.3647052], [0.5, -0.5, 0.5, 0.5]], device=device
            ),
        }
        # An asymmetric batch makes row-order errors visible across leading dimensions.
        indices = [0, 1, 0, 0, 1, 1, 0, 1]
        quat = quats[origin][indices]
        expected = quats[target][indices]
        for orientation, expected_orientation in (
            (quat, expected),
            (quat.reshape(2, 4, 4), expected.reshape(2, 4, 4)),
            (quat[0], expected[0]),
        ):
            actual = math_utils.convert_camera_frame_orientation_convention(orientation, origin, target)
            torch.testing.assert_close(actual, expected_orientation)
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous_precision


@pytest.mark.parametrize("device", test_devices())
def test_convert_quat(device):
    """Test convert_quat from "xyzw" to "wxyz" and back to "xyzw" and verify the correct rolling of the tensor.

    Also check the correct exceptions are raised for bad inputs for the quaternion and the 'to'.
    """
    size = (5, 3, 4)

    quat = torch.zeros(size, device=device)
    quat[..., 0] = 1.0

    value_default = math_utils.convert_quat(quat)
    expected_default = torch.zeros(size, device=device)
    expected_default[..., -1] = 1.0
    torch.testing.assert_close(expected_default, value_default)

    value_to_xyzw = math_utils.convert_quat(quat, to="xyzw")
    expected_to_xyzw = torch.zeros(size, device=device)
    expected_to_xyzw[..., -1] = 1.0
    torch.testing.assert_close(expected_to_xyzw, value_to_xyzw)

    value_to_wxyz = math_utils.convert_quat(quat, to="wxyz")
    expected_to_wxyz = torch.zeros(size, device=device)
    expected_to_wxyz[..., 1] = 1.0
    torch.testing.assert_close(expected_to_wxyz, value_to_wxyz)

    bad_quat = torch.zeros((10, 5), device=device)

    with pytest.raises(ValueError):
        math_utils.convert_quat(bad_quat)

    with pytest.raises(ValueError):
        math_utils.convert_quat(quat, to="xwyz")


@pytest.mark.parametrize("device", test_devices())
def test_quat_conjugate(device):
    """Test quat_conjugate by checking the sign of the imaginary part changes but the magnitudes stay the same."""

    quat = math_utils.random_orientation(1000, device=device)

    value = math_utils.quat_conjugate(quat)
    # In xyzw format: xyz is imaginary (indices 0-2), w is real (index 3)
    expected_imag = -quat[..., :3]
    expected_real = quat[..., 3]
    torch.testing.assert_close(expected_imag, value[..., :3])
    torch.testing.assert_close(expected_real, value[..., 3])


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize(
    "euler_angles",
    [
        [0.0, 0.0, 0.0],
        [math.pi / 2.0, 0.0, 0.0],
        [0.0, math.pi / 2.0, 0.0],
        [0.0, 0.0, math.pi / 2.0],
        [1.5708, -2.75, 0.1],
        [0.1, math.pi, math.pi / 2],
    ],
)
def test_quat_from_euler_xyz(device, euler_angles):
    """Test quat_from_euler_xyz against scipy."""
    num_envs = 10

    angles = torch.tensor(euler_angles, device=device).unsqueeze(0).repeat((num_envs, 1))
    quat_value = math_utils.quat_unique(math_utils.quat_from_euler_xyz(angles[:, 0], angles[:, 1], angles[:, 2]))
    # scipy's as_quat() already returns xyzw format, no conversion needed
    expected_quat = (
        torch.tensor(
            scipy_tf.Rotation.from_euler("xyz", euler_angles, degrees=False).as_quat(),
            device=device,
            dtype=torch.float,
        )
        .unsqueeze(0)
        .repeat((num_envs, 1))
    )
    torch.testing.assert_close(expected_quat, quat_value)


@pytest.mark.parametrize("device", test_devices())
def test_wrap_to_pi(device):
    """Test wrap_to_pi method."""
    # No wrapping needed
    angle = torch.Tensor([0.0]).to(device)
    expected_angle = torch.Tensor([0.0]).to(device)
    wrapped_angle = math_utils.wrap_to_pi(angle)
    torch.testing.assert_close(wrapped_angle, expected_angle)

    # Positive angle
    angle = torch.Tensor([PI]).to(device)
    expected_angle = torch.Tensor([PI]).to(device)
    wrapped_angle = math_utils.wrap_to_pi(angle)
    torch.testing.assert_close(wrapped_angle, expected_angle)

    # Negative angle
    angle = torch.Tensor([-PI]).to(device)
    expected_angle = torch.Tensor([-PI]).to(device)
    wrapped_angle = math_utils.wrap_to_pi(angle)
    torch.testing.assert_close(wrapped_angle, expected_angle)

    # Multiple angles
    angle = torch.Tensor([3 * PI, -3 * PI, 4 * PI, -4 * PI]).to(device)
    expected_angle = torch.Tensor([PI, -PI, 0.0, 0.0]).to(device)
    wrapped_angle = math_utils.wrap_to_pi(angle)
    torch.testing.assert_close(wrapped_angle, expected_angle)

    # Multiple angles from MATLAB docs
    # fmt: off
    angle = torch.Tensor([-2 * PI, - PI - 0.1, -PI, -2.8, 3.1, PI, PI + 0.001, PI + 1, 2 * PI, 2 * PI + 0.1]).to(device)
    expected_angle = torch.Tensor([0.0, PI - 0.1, -PI, -2.8, 3.1 , PI, -PI + 0.001, -PI + 1 , 0.0, 0.1]).to(device)
    # fmt: on
    wrapped_angle = math_utils.wrap_to_pi(angle)
    torch.testing.assert_close(wrapped_angle, expected_angle)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("shape", ((3,), (1024, 3)))
def test_skew_symmetric_matrix(device, shape):
    """Test skew_symmetric_matrix."""

    vec_rand = torch.zeros(shape, device=device)
    vec_rand.uniform_(-1000.0, 1000.0)

    if vec_rand.ndim == 1:
        vec_rand_resized = vec_rand.clone().unsqueeze(0)
    else:
        vec_rand_resized = vec_rand.clone()

    mat_value = math_utils.skew_symmetric_matrix(vec_rand)
    if len(shape) == 1:
        expected_shape = (1, 3, 3)
    else:
        expected_shape = (shape[0], 3, 3)

    torch.testing.assert_close(
        torch.zeros((expected_shape[0], 3), device=device), torch.diagonal(mat_value, dim1=-2, dim2=-1)
    )
    torch.testing.assert_close(-vec_rand_resized[:, 2], mat_value[:, 0, 1])
    torch.testing.assert_close(vec_rand_resized[:, 1], mat_value[:, 0, 2])
    torch.testing.assert_close(-vec_rand_resized[:, 0], mat_value[:, 1, 2])
    torch.testing.assert_close(vec_rand_resized[:, 2], mat_value[:, 1, 0])
    torch.testing.assert_close(-vec_rand_resized[:, 1], mat_value[:, 2, 0])
    torch.testing.assert_close(vec_rand_resized[:, 0], mat_value[:, 2, 1])


@pytest.mark.parametrize("device", test_devices())
def test_orthogonalize_perspective_depth(device):
    """Test for converting perspective depth to orthogonal depth."""
    # Create a sample perspective depth image (N, H, W)
    perspective_depth = torch.tensor([[[10.0, 0.0, 100.0], [0.0, 3000.0, 0.0], [100.0, 0.0, 100.0]]], device=device)

    # Create sample intrinsic matrix (3, 3)
    intrinsics = torch.tensor([[500.0, 0.0, 5.0], [0.0, 500.0, 5.0], [0.0, 0.0, 1.0]], device=device)

    # Convert perspective depth to orthogonal depth
    orthogonal_depth = math_utils.orthogonalize_perspective_depth(perspective_depth, intrinsics)

    # Manually compute expected orthogonal depth based on the formula for comparison
    expected_orthogonal_depth = torch.tensor(
        [[[9.9990, 0.0000, 99.9932], [0.0000, 2999.8079, 0.0000], [99.9932, 0.0000, 99.9964]]], device=device
    )

    # Assert that the output is close to the expected result
    torch.testing.assert_close(orthogonal_depth, expected_orthogonal_depth)


def test_orthogonalize_perspective_depth_respects_camera_skew() -> None:
    """Perspective range must use the calibrated ray, including intrinsic skew."""
    height, width = 3, 4
    depth = torch.arange(1, 25, dtype=torch.float64).reshape(2, height, width)
    intrinsics = torch.tensor(
        [
            [[4.0, 1.5, 0.7], [0.0, 3.0, 1.0], [0.0, 0.0, 1.0]],
            [[6.0, 0.0, 1.3], [0.0, 5.0, 0.8], [0.0, 0.0, 1.0]],
        ],
        dtype=torch.float64,
    )
    pixels = np.array([[u, v, 1.0] for v in range(height) for u in range(width)]).T
    rays = np.linalg.solve(intrinsics.numpy(), np.broadcast_to(pixels, (2, 3, height * width)))
    expected = depth.numpy() * (rays[:, 2] / np.linalg.norm(rays, axis=1)).reshape(2, height, width)
    actual = math_utils.orthogonalize_perspective_depth(depth, intrinsics)
    torch.testing.assert_close(actual, torch.from_numpy(expected))


@pytest.mark.parametrize("device", test_devices())
def test_unproject_depth(device):
    """Test unproject_depth against the pinhole camera model, including the first image row and column."""
    height, width = 3, 4
    fx, fy, cx, cy = 50.0, 40.0, 1.5, 1.0
    depth = torch.rand(height, width, device=device) + 0.5
    intrinsics = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device)

    points = math_utils.unproject_depth(depth, intrinsics)

    # points are ordered column by column: index = u * height + v
    expected = torch.tensor(
        [
            [(u - cx) * depth[v, u].item() / fx, (v - cy) * depth[v, u].item() / fy, depth[v, u].item()]
            for u in range(width)
            for v in range(height)
        ],
        device=device,
    )
    torch.testing.assert_close(points, expected)


@pytest.mark.parametrize("device", test_devices())
def test_project_points(device):
    """Test project_points against the pinhole camera model for unbatched and batched inputs."""
    fx, fy, cx, cy = 50.0, 40.0, 1.5, 1.0
    intrinsics = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device)
    points = torch.tensor([[0.2, -0.1, 2.0], [-0.4, 0.3, 4.0]], device=device)
    expected = torch.tensor(
        [[fx * x / z + cx, fy * y / z + cy, z] for x, y, z in points.tolist()],
        device=device,
    )

    # unbatched (P, 3) input returns (P, 3)
    torch.testing.assert_close(math_utils.project_points(points, intrinsics), expected)
    # a single-item batch (1, P, 3) keeps its batch dimension
    torch.testing.assert_close(math_utils.project_points(points[None], intrinsics[None]), expected[None])
    # a multi-item batch (N, P, 3) returns (N, P, 3), projecting each item with its own intrinsics
    batch_fx = [50.0, 60.0, 70.0]
    batch_intrinsics = torch.stack(
        [torch.tensor([[f, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device) for f in batch_fx]
    )
    batch_points = torch.stack([points * (i + 1) for i in range(len(batch_fx))])
    batch_expected = torch.tensor(
        [
            [[f * x / z + cx, fy * y / z + cy, z] for x, y, z in item.tolist()]
            for f, item in zip(batch_fx, batch_points)
        ],
        device=device,
    )
    torch.testing.assert_close(math_utils.project_points(batch_points, batch_intrinsics), batch_expected)


def test_interpolate_poses():
    """Test interpolate_poses function.

    This test checks the output from the :meth:`~isaaclab.utils.math_utils.interpolate_poses` function against
    the output from :func:`scipy.spatial.transform.Slerp` and :func:`np.linspace`.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    for _ in range(100):
        mat1 = math_utils.generate_random_transformation_matrix()
        mat2 = math_utils.generate_random_transformation_matrix()
        pos_1, rmat1 = math_utils.unmake_pose(mat1)
        pos_2, rmat2 = math_utils.unmake_pose(mat2)

        # Compute expected results using scipy's Slerp
        key_rots = scipy_tf.Rotation.from_matrix(np.array([rmat1, rmat2]))

        # Create a Slerp object and interpolate create the interpolated rotation matrices
        num_steps = np.random.randint(3, 51)
        key_times = [0, 1]
        slerp = scipy_tf.Slerp(key_times, key_rots)
        interp_times = np.linspace(0, 1, num_steps)
        expected_quat = slerp(interp_times).as_matrix()

        # Test interpolation against expected result using np.linspace
        expected_pos = np.linspace(pos_1, pos_2, num_steps)

        # interpolate_poses using interpolate_poses and quat_slerp
        interpolated_poses, _ = math_utils.interpolate_poses(
            math_utils.make_pose(pos_1, rmat1), math_utils.make_pose(pos_2, rmat2), num_steps - 2
        )
        result_pos, result_quat = math_utils.unmake_pose(interpolated_poses)

        # Assert that the result is almost equal to the expected quaternion
        np.testing.assert_array_almost_equal(result_quat, expected_quat, decimal=DECIMAL_PRECISION)
        np.testing.assert_array_almost_equal(result_pos, expected_pos, decimal=DECIMAL_PRECISION)


def test_interpolate_poses_perturbs_single_interior_point() -> None:
    """Perturb the only intermediate position while preserving both endpoints."""
    start = torch.eye(4)
    end = start.clone()
    end[0, 3] = 1.0

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        poses, num_steps = math_utils.interpolate_poses(start, end, num_steps=1, perturb=True)

    assert num_steps == 1
    torch.testing.assert_close(poses[[0, -1]], torch.stack([start, end]))
    x = poses[1, 0, 3].item()
    assert 0.25 <= x <= 0.75
    assert x != 0.5


def test_interpolate_poses_without_interpolation():
    """Test that interpolate_poses with num_steps=0 returns just the start and end poses."""
    pose_1 = math_utils.generate_random_transformation_matrix()
    pose_2 = math_utils.generate_random_transformation_matrix()

    poses, num_steps = math_utils.interpolate_poses(pose_1, pose_2, num_steps=0)

    assert num_steps == 0
    torch.testing.assert_close(poses, torch.stack([pose_1, pose_2]))


def test_pose_inv():
    """Test pose_inv function.

    This test checks the output from the :meth:`~isaaclab.utils.math_utils.pose_inv` function against
    the output from :func:`np.linalg.inv`. Two test cases are performed:

    1. Checking the inverse of a random transformation matrix matches Numpy's built-in inverse.
    2. Checking the inverse of a batch of random transformation matrices matches Numpy's built-in inverse.
    """
    # Check against a single matrix
    for _ in range(100):
        test_mat = math_utils.generate_random_transformation_matrix(pos_boundary=10, rot_boundary=(2 * np.pi))
        result = np.array(math_utils.pose_inv(test_mat))
        expected = np.linalg.inv(np.array(test_mat))
        np.testing.assert_array_almost_equal(result, expected, decimal=DECIMAL_PRECISION)

    # Check against a batch of matrices
    test_mats = torch.stack(
        [
            math_utils.generate_random_transformation_matrix(pos_boundary=10, rot_boundary=(2 * math.pi))
            for _ in range(100)
        ]
    )
    result = np.array(math_utils.pose_inv(test_mats))
    expected = np.linalg.inv(np.array(test_mats))
    np.testing.assert_array_almost_equal(result, expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("device", test_devices())
def test_quat_to_and_from_angle_axis(device):
    """Test that axis_angle_from_quat against scipy and that quat_from_angle_axis are the inverse of each other."""
    n = 1024
    q_rand = math_utils.quat_unique(math_utils.random_orientation(num=n, device=device))
    rot_vec_value = math_utils.axis_angle_from_quat(q_rand)
    # Our quaternions are already in xyzw format, which scipy expects
    rot_vec_scipy = torch.tensor(
        scipy_tf.Rotation.from_quat(q_rand.to(device="cpu").numpy()).as_rotvec(),
        device=device,
        dtype=torch.float32,
    )
    torch.testing.assert_close(rot_vec_scipy, rot_vec_value)
    # batched (..., 4) input keeps its leading dimensions
    torch.testing.assert_close(
        math_utils.axis_angle_from_quat(q_rand.reshape(n // 2, 2, 4)), rot_vec_scipy.reshape(n // 2, 2, 3)
    )
    axis = math_utils.normalize(rot_vec_value.clone())
    angle = torch.linalg.norm(rot_vec_value.clone(), dim=-1)
    q_value = math_utils.quat_unique(math_utils.quat_from_angle_axis(angle, axis))
    torch.testing.assert_close(q_rand, q_value)


@pytest.mark.parametrize("device", test_devices())
def test_quat_box_minus(device):
    """Test quat_box_minus method.

    Ensures that quat_box_minus correctly computes the axis-angle difference
    between two quaternions representing rotations around the same axis.
    """
    axis_angles = torch.tensor([0.0, 0.0, 1.0], device=device)
    angle_a = math.pi - 0.1
    angle_b = -math.pi + 0.1
    quat_a = math_utils.quat_from_angle_axis(torch.tensor([angle_a], device=device), axis_angles)
    quat_b = math_utils.quat_from_angle_axis(torch.tensor([angle_b], device=device), axis_angles)

    axis_diff = math_utils.quat_box_minus(quat_a, quat_b).squeeze(0)
    expected_diff = axis_angles * math_utils.wrap_to_pi(torch.tensor(angle_a - angle_b, device=device))
    torch.testing.assert_close(expected_diff, axis_diff, atol=1e-06, rtol=1e-06)


def test_quat_box_plus_small_increments() -> None:
    """Increments at and below the Taylor threshold keep their magnitude, with finite gradients at zero."""
    angles = torch.tensor([0.0, 1e-12, 1e-6, 1e-3], dtype=torch.float64)
    delta = torch.zeros(4, 3, dtype=torch.float64)
    delta[:, 0] = angles
    delta.requires_grad_()
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64).repeat(4, 1)
    result = math_utils.quat_box_plus(q, delta)
    expected = torch.stack([(angles / 2).sin(), *torch.zeros(2, 4, dtype=torch.float64), (angles / 2).cos()], dim=-1)
    torch.testing.assert_close(result, expected, atol=0.0, rtol=1e-12)
    result[:, :3].sum().backward()
    assert torch.isfinite(delta.grad).all()


@pytest.mark.parametrize("device", test_devices())
def test_quat_box_minus_and_quat_box_plus(device):
    """Test consistency of quat_box_plus and quat_box_minus.

    Checks that applying quat_box_plus to accumulate rotations and then using
    quat_box_minus to retrieve differences results in expected values.
    """

    # Perform closed-loop integration using quat_box_plus to accumulate rotations,
    # and then use quat_box_minus to compute the incremental differences between quaternions.
    # NOTE: Accuracy may decrease for very small angle increments due to numerical precision limits.
    for n in (2, 10, 100):
        # Define small incremental rotations around principal axes
        delta_angle = torch.tensor(
            [
                [0, 0, -math.pi / n],
                [0, -math.pi / n, 0],
                [-math.pi / n, 0, 0],
                [0, 0, math.pi / n],
                [0, math.pi / n, 0],
                [math.pi / n, 0, 0],
            ],
            device=device,
        )

        # Initialize quaternion trajectory starting from identity quaternion (xyzw format)
        quat_trajectory = torch.zeros((len(delta_angle), 2 * n + 1, 4), device=device)
        quat_trajectory[:, 0, :] = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device).repeat(len(delta_angle), 1)

        # Integrate incremental rotations forward to form a closed loop trajectory
        for i in range(1, 2 * n + 1):
            quat_trajectory[:, i] = math_utils.quat_box_plus(quat_trajectory[:, i - 1], delta_angle)

        # Validate the loop closure: start and end quaternions should be approximately equal
        torch.testing.assert_close(quat_trajectory[:, 0], quat_trajectory[:, -1], atol=1e-04, rtol=1e-04)

        # Validate that the differences between consecutive quaternions match the original increments
        for i in range(2 * n):
            delta_result = math_utils.quat_box_minus(quat_trajectory[:, i + 1], quat_trajectory[:, i])
            torch.testing.assert_close(delta_result, delta_angle, atol=1e-04, rtol=1e-04)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("t12_inputs", [True, False])
@pytest.mark.parametrize("q12_inputs", [True, False])
def test_combine_frame_transforms(device, t12_inputs, q12_inputs):
    """Test combine_frame_transforms such that inputs for delta translation and delta rotation
    can be :obj:`None` or specified.
    """
    n = 1024
    t01 = torch.zeros((n, 3), device=device)
    t01.uniform_(-1000.0, 1000.0)
    q01 = math_utils.quat_unique(math_utils.random_orientation(n, device=device))

    mat_01 = torch.eye(4, 4, device=device).unsqueeze(0).repeat(n, 1, 1)
    mat_01[:, 0:3, 3] = t01
    mat_01[:, 0:3, 0:3] = math_utils.matrix_from_quat(q01)

    mat_12 = torch.eye(4, 4, device=device).unsqueeze(0).repeat(n, 1, 1)
    if t12_inputs:
        t12 = torch.zeros((n, 3), device=device)
        t12.uniform_(-1000.0, 1000.0)
        mat_12[:, 0:3, 3] = t12
    else:
        t12 = None

    if q12_inputs:
        q12 = math_utils.quat_unique(math_utils.random_orientation(n, device=device))
        mat_12[:, 0:3, 0:3] = math_utils.matrix_from_quat(q12)
    else:
        q12 = None

    mat_expect = torch.einsum("bij,bjk->bik", mat_01, mat_12)
    expected_translation = mat_expect[:, 0:3, 3]
    expected_quat = math_utils.quat_from_matrix(mat_expect[:, 0:3, 0:3])
    translation_value, quat_value = math_utils.combine_frame_transforms(t01, q01, t12, q12)

    torch.testing.assert_close(expected_translation, translation_value, atol=1e-3, rtol=1e-5)
    torch.testing.assert_close(math_utils.quat_unique(expected_quat), math_utils.quat_unique(quat_value))


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("t02_inputs", [True, False])
@pytest.mark.parametrize("q02_inputs", [True, False])
def test_subtract_frame_transforms(device, t02_inputs, q02_inputs):
    """Test subtract_frame_transforms with specified and unspecified inputs for t02 and q02.

    This test verifies that :meth:`~isaaclab.utils.math_utils.subtract_frame_transforms` is the inverse operation
    to :meth:`~isaaclab.utils.math_utils.combine_frame_transforms`.
    ."""
    n = 1024
    t01 = torch.zeros((n, 3), device=device)
    t01.uniform_(-1000.0, 1000.0)
    q01 = math_utils.quat_unique(math_utils.random_orientation(n, device=device))

    mat_01 = torch.eye(4, 4, device=device).unsqueeze(0).repeat(n, 1, 1)
    mat_01[:, 0:3, 3] = t01
    mat_01[:, 0:3, 0:3] = math_utils.matrix_from_quat(q01)

    if t02_inputs:
        t02 = torch.zeros((n, 3), device=device)
        t02.uniform_(-1000.0, 1000.0)
        t02_expected = t02.clone()
    else:
        t02 = None
        t02_expected = torch.zeros((n, 3), device=device)

    if q02_inputs:
        q02 = math_utils.quat_unique(math_utils.random_orientation(n, device=device))
        q02_expected = q02.clone()
    else:
        q02 = None
        q02_expected = math_utils.default_orientation(n, device=device)

    t12_value, q12_value = math_utils.subtract_frame_transforms(t01, q01, t02, q02)
    t02_compare, q02_compare = math_utils.combine_frame_transforms(t01, q01, t12_value, q12_value)

    torch.testing.assert_close(t02_expected, t02_compare, atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(math_utils.quat_unique(q02_expected), math_utils.quat_unique(q02_compare))


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("rot_error_type", ("quat", "axis_angle"))
def test_compute_pose_error(device, rot_error_type):
    """Test compute_pose_error for different rot_error_type."""
    n = 1000
    t01 = torch.zeros((n, 3), device=device)
    t01.uniform_(-1000.0, 1000.0)
    t02 = torch.zeros((n, 3), device=device)
    t02.uniform_(-1000.0, 1000.0)
    q01 = math_utils.quat_unique(math_utils.random_orientation(n, device=device))
    q02 = math_utils.quat_unique(math_utils.random_orientation(n, device=device))

    diff_pos, diff_rot = math_utils.compute_pose_error(t01, q01, t02, q02, rot_error_type=rot_error_type)

    torch.testing.assert_close(t02 - t01, diff_pos)
    # the rotation error is R_02 * R_01^-1, computed independently with scipy
    rot_error = scipy_tf.Rotation.from_quat(q02.cpu().numpy()) * scipy_tf.Rotation.from_quat(q01.cpu().numpy()).inv()
    if rot_error_type == "axis_angle":
        expected_rot = torch.tensor(rot_error.as_rotvec(), device=device, dtype=torch.float32)
        torch.testing.assert_close(expected_rot, diff_rot, atol=1e-4, rtol=1e-4)
    else:
        expected_quat = torch.tensor(rot_error.as_quat(), device=device, dtype=torch.float32)
        torch.testing.assert_close(math_utils.quat_unique(expected_quat), math_utils.quat_unique(diff_rot))


@pytest.mark.parametrize("device", test_devices())
def test_rigid_body_twist_transform(device):
    """Test rigid_body_twist_transform method.

    Verifies correct transformation of twists (linear and angular velocity) between coordinate frames.
    """
    num_bodies = 100
    # Frame A to B
    t_AB = torch.randn((num_bodies, 3), device=device)
    q_AB = math_utils.random_orientation(num=num_bodies, device=device)

    # Twists in A in frame A
    v_AA = torch.randn((num_bodies, 3), device=device)
    w_AA = torch.randn((num_bodies, 3), device=device)

    # Get twists in B in frame B
    v_BB, w_BB = math_utils.rigid_body_twist_transform(v_AA, w_AA, t_AB, q_AB)

    # Get back twists in A in frame A
    t_BA = -math_utils.quat_rotate_inverse(q_AB, t_AB)
    q_BA = math_utils.quat_conjugate(q_AB)
    v_AA_, w_AA_ = math_utils.rigid_body_twist_transform(v_BB, w_BB, t_BA, q_BA)

    # Check
    torch.testing.assert_close(v_AA_, v_AA)
    torch.testing.assert_close(w_AA_, w_AA)

    # Analytic case: spinning about z at 1 rad/s, a frame offset by 1 m along x moves along +y.
    # Row 0 keeps the orientation; row 1 is rotated 90 deg about z, so +y in frame 0 is +x in frame 1.
    v0 = torch.zeros((2, 3), device=device)
    w0 = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], device=device)
    t01 = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=device)
    q01 = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, math.sin(PI / 4), math.cos(PI / 4)]], device=device)
    v1, w1 = math_utils.rigid_body_twist_transform(v0, w0, t01, q01)
    torch.testing.assert_close(v1, torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], device=device))
    torch.testing.assert_close(w1, w0)


@pytest.mark.parametrize("device", test_devices())
def test_yaw_quat(device):
    """
    Test for yaw_quat methods.
    """
    # 90-degree (pi/2 radians) rotations about the Y-axis (xyzw format)
    quat_input = torch.tensor([0, 0.7071, 0, 0.7071], device=device)
    cloned_quat_input = quat_input.clone()

    # Calculated output that the function should return (identity in xyzw)
    expected_output = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)

    # Compute the result using the existing implementation
    result = math_utils.yaw_quat(quat_input)

    # Verify original quat is not being modified
    torch.testing.assert_close(quat_input, cloned_quat_input)

    # check that the output is equivalent to the expected output
    torch.testing.assert_close(result, expected_output)


@pytest.mark.parametrize("device", test_devices())
def test_quat_slerp(device):
    """Test quat_slerp function.

    This test checks the output from the :meth:`~isaaclab.utils.math_utils.quat_slerp` function against
    the output from :func:`scipy.spatial.transform.Slerp`.
    """
    # Generate 100 random rotation matrices
    random_rotation_matrices_1 = [math_utils.generate_random_rotation() for _ in range(100)]
    random_rotation_matrices_2 = [math_utils.generate_random_rotation() for _ in range(100)]

    tau_values = np.random.rand(10)  # Random values in the range [0, 1]

    for rmat1, rmat2 in zip(random_rotation_matrices_1, random_rotation_matrices_2):
        # Convert the rotation matrices to quaternions
        q1 = scipy_tf.Rotation.from_matrix(rmat1).as_quat()  # (x, y, z, w)
        q2 = scipy_tf.Rotation.from_matrix(rmat2).as_quat()  # (x, y, z, w)

        # Compute expected results using scipy's Slerp
        key_rots = scipy_tf.Rotation.from_quat(np.array([q1, q2]))
        key_times = [0, 1]
        slerp = scipy_tf.Slerp(key_times, key_rots)

        q2_tensor = torch.tensor(q2, device=device)
        for tau in tau_values:
            expected = slerp(tau).as_quat()  # (x, y, z, w)
            result = math_utils.quat_slerp(torch.tensor(q1, device=device), q2_tensor, tau)
            # Assert that the result is almost equal to the expected quaternion
            np.testing.assert_array_almost_equal(result.cpu(), expected, decimal=DECIMAL_PRECISION)
        # the input quaternion is not modified when interpolating along the shorter arc
        np.testing.assert_array_equal(q2_tensor.cpu().numpy(), q2)


@pytest.mark.parametrize("device", test_devices())
def test_quat_slerp_batched_and_broadcasting(device) -> None:
    """Verify batched SLERP and tensor tau broadcasting against SciPy without mutating inputs."""
    rng = np.random.default_rng(42)
    num_pairs = 32
    q1_np = scipy_tf.Rotation.random(num_pairs, random_state=rng).as_quat()
    q2_np = scipy_tf.Rotation.random(num_pairs, random_state=rng).as_quat()
    # Explicitly orient even pairs into the opposite hemisphere and odd pairs into the same hemisphere.
    dots = (q1_np * q2_np).sum(axis=-1)
    flip = (np.arange(num_pairs) % 2 == 0) == (dots > 0.0)
    q2_np[flip] = -q2_np[flip]
    taus_np = rng.uniform(0.0, 1.0, size=num_pairs)

    expected = np.stack(
        [
            scipy_tf.Slerp([0.0, 1.0], scipy_tf.Rotation.from_quat(np.stack([a, b])))(t).as_quat()
            for a, b, t in zip(q1_np, q2_np, taus_np)
        ]
    )

    q1 = torch.tensor(q1_np, device=device, dtype=torch.float64)
    q2 = torch.tensor(q2_np, device=device, dtype=torch.float64)
    q2_orig = q2.clone()
    taus_1d = torch.tensor(taus_np, device=device, dtype=torch.float64)

    out_1d = math_utils.quat_slerp(q1, q2, taus_1d)
    out_2d = math_utils.quat_slerp(q1, q2, taus_1d.unsqueeze(-1))
    assert out_1d.shape == (num_pairs, 4)
    torch.testing.assert_close(out_1d, out_2d)
    np.testing.assert_array_almost_equal(out_1d.cpu().numpy(), expected, decimal=DECIMAL_PRECISION)
    torch.testing.assert_close(q2, q2_orig)

    # Single quaternion pair broadcast across a 1D tensor of interpolation times.
    t_grid = torch.linspace(0.0, 1.0, 5, device=device, dtype=torch.float64)
    out_grid = math_utils.quat_slerp(q1[0], q2[0], t_grid)
    expected_grid = scipy_tf.Slerp([0.0, 1.0], scipy_tf.Rotation.from_quat(np.stack([q1_np[0], q2_np[0]])))(
        t_grid.cpu().numpy()
    ).as_quat()
    assert out_grid.shape == (5, 4)
    np.testing.assert_array_almost_equal(out_grid.cpu().numpy(), expected_grid, decimal=DECIMAL_PRECISION)

    # Multi-dimensional batch broadcasting: (2, 1, 4) with (1, 3, 4) and column weights (3,) or (3, 1).
    out_nd = math_utils.quat_slerp(q1[:2].unsqueeze(1), q2[:3].unsqueeze(0), taus_1d[:3])
    out_nd_singleton = math_utils.quat_slerp(q1[:2].unsqueeze(1), q2[:3].unsqueeze(0), taus_1d[:3].unsqueeze(-1))
    expected_nd = np.stack(
        [
            [
                scipy_tf.Slerp([0.0, 1.0], scipy_tf.Rotation.from_quat(np.stack([q1_np[i], q2_np[j]])))(
                    taus_np[j]
                ).as_quat()
                for j in range(3)
            ]
            for i in range(2)
        ]
    )
    assert out_nd.shape == (2, 3, 4)
    torch.testing.assert_close(out_nd, out_nd_singleton)
    np.testing.assert_array_almost_equal(out_nd.cpu().numpy(), expected_nd, decimal=DECIMAL_PRECISION)

    # Row-broadcast weights (2, 1) with quaternion batches (2, 3, 4).
    q1_2x3 = q1[:6].reshape(2, 3, 4)
    q2_2x3 = q2[:6].reshape(2, 3, 4)
    out_row = math_utils.quat_slerp(q1_2x3, q2_2x3, taus_1d[:2].unsqueeze(-1))
    expected_row = np.stack(
        [
            [
                scipy_tf.Slerp([0.0, 1.0], scipy_tf.Rotation.from_quat(np.stack([q1_np[3 * i + j], q2_np[3 * i + j]])))(
                    taus_np[i]
                ).as_quat()
                for j in range(3)
            ]
            for i in range(2)
        ]
    )
    assert out_row.shape == (2, 3, 4)
    np.testing.assert_array_almost_equal(out_row.cpu().numpy(), expected_row, decimal=DECIMAL_PRECISION)


def test_quat_slerp_non_unit_edge_orientations_and_validation() -> None:
    """Normalize non-unit inputs, preserve scalar 1D endpoints, handle colinear pairs, and validate shapes."""
    q1_unit = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    q2_unit = torch.tensor([0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)], dtype=torch.float32)
    expected_mid = torch.tensor([0.0, 0.0, math.sin(math.pi / 8.0), math.cos(math.pi / 8.0)], dtype=torch.float32)

    # Legacy scalar 1D endpoints return the original input tensors unchanged.
    q1_scaled = q1_unit * 3.0
    q2_scaled = q2_unit * 0.5
    assert math_utils.quat_slerp(q1_scaled, q2_scaled, 0.0) is q1_scaled
    assert math_utils.quat_slerp(q1_scaled, q2_scaled, 1.0) is q2_scaled

    # Asymmetric non-unit scales must produce the same unit midpoint as normalized inputs.
    out_scaled = math_utils.quat_slerp(q1_scaled, q2_scaled, 0.5)
    torch.testing.assert_close(out_scaled, expected_mid, atol=1e-6, rtol=1e-6)

    # Identical, antipodal, and very small-angle pairs remain unit length along the shortest arc.
    tiny = 1.0e-5
    q_tiny = torch.tensor([0.0, 0.0, math.sin(tiny / 2.0), math.cos(tiny / 2.0)], dtype=torch.float32)
    batch_q1 = torch.stack([q1_unit, q1_unit, q1_unit])
    batch_q2 = torch.stack([q1_unit, -q1_unit, q_tiny])
    out_edge = math_utils.quat_slerp(batch_q1, batch_q2, 0.5)
    expected_tiny_mid = torch.tensor([0.0, 0.0, math.sin(tiny / 4.0), math.cos(tiny / 4.0)], dtype=torch.float32)
    torch.testing.assert_close(out_edge[0], q1_unit, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_edge[1], q1_unit, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_edge[2], expected_tiny_mid, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="shape"):
        math_utils.quat_slerp(torch.zeros(3), q2_unit, 0.5)
    with pytest.raises(ValueError, match="shape"):
        math_utils.quat_slerp(q1_unit, torch.zeros(2, 3), 0.5)


def test_quat_slerp_gradients_finite_and_accurate() -> None:
    """Keep autograd finite at identity/antipodal pairs and match finite differences via gradcheck."""
    q1 = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, 0.2, 0.3, 0.9],
            [0.1, -0.2, 0.3, 0.9],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    q2 = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],  # identical
            [0.0, 0.0, 0.0, -1.0],  # antipodal
            [-0.2, 0.4, -0.1, 0.88],  # general
            [0.2, -0.4, 0.1, -0.88],  # opposite hemisphere
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    tau = torch.tensor([0.35, 0.35, 0.65, 0.65], dtype=torch.float64, requires_grad=True)

    out = math_utils.quat_slerp(q1, q2, tau)
    out.sum().backward()
    assert q1.grad is not None and torch.isfinite(q1.grad).all()
    assert q2.grad is not None and torch.isfinite(q2.grad).all()
    assert tau.grad is not None and torch.isfinite(tau.grad).all()

    # Analytical gradients match numerical finite differences for identical and general pairs.
    q1_chk = q1.detach()[[0, 2]].clone().requires_grad_(True)
    q2_chk = q2.detach()[[0, 2]].clone().requires_grad_(True)
    tau_chk = tau.detach()[[0, 2]].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(math_utils.quat_slerp, (q1_chk, q2_chk, tau_chk), eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("device", test_devices())
def test_matrix_from_quat(device):
    """test matrix_from_quat against scipy."""
    # prepare random quaternions and vectors
    n = 1024
    # prepare random quaternions and vectors
    q_rand = math_utils.quat_unique(math_utils.random_orientation(num=n, device=device))
    rot_mat = math_utils.matrix_from_quat(quaternions=q_rand)
    # Our quaternions are already in xyzw format, which scipy expects
    rot_mat_scipy = torch.tensor(
        scipy_tf.Rotation.from_quat(q_rand.to(device="cpu").numpy()).as_matrix(),
        device=device,
        dtype=torch.float32,
    )
    torch.testing.assert_close(rot_mat_scipy.to(device=device), rot_mat)
    q_value = math_utils.quat_unique(math_utils.quat_from_matrix(rot_mat))
    torch.testing.assert_close(q_rand, q_value)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("euler_angles", [[0.0, 0.0, 0.0], [1.5708, -2.75, 0.1], [0.1, math.pi, math.pi / 2]])
@pytest.mark.parametrize(
    "convention", ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "ZYZ", "YZY", "XYX", "XZX", "ZXZ", "YXY")
)
def test_matrix_from_euler(device, euler_angles, convention):
    """Test matrix_from_euler against scipy for different permutations of the X,Y,Z euler angle conventions."""

    num_envs = 4
    angles = torch.tensor(euler_angles, device=device).unsqueeze(0).repeat((num_envs, 1))
    mat_value = math_utils.matrix_from_euler(angles, convention=convention)
    expected_mag = (
        torch.tensor(
            scipy_tf.Rotation.from_euler(convention, euler_angles, degrees=False).as_matrix(),
            device=device,
            dtype=torch.float,
        )
        .unsqueeze(0)
        .repeat((num_envs, 1, 1))
    )
    torch.testing.assert_close(expected_mag, mat_value)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize(
    "quat_shape,vec_shape",
    [
        ((1024,), (1024,)),
        ((128, 2, 4), (128, 2, 4)),
        ((), ()),
        ((1,), ()),
        ((), (2, 3)),
        ((2, 3), ()),
        ((2, 3), (2, 1)),
        ((2, 1), (3,)),
        ((2, 3), (3, 2)),
    ],
)
def test_quat_apply(device, inverse, quat_shape, vec_shape):
    """Rotations follow NumPy broadcasting and agree with SciPy, including strided inputs."""
    quat = math_utils.random_orientation(num=2 * math.prod(quat_shape), device=device)[::2].reshape(*quat_shape, 4)
    vec = math_utils.sample_uniform(-1000, 1000, (2 * math.prod(vec_shape), 3), device=device)[::2]
    vec = vec.reshape(*vec_shape, 3)
    apply = math_utils.quat_apply_inverse if inverse else math_utils.quat_apply
    try:
        shape = np.broadcast_shapes(quat_shape, vec_shape) + (3,)
    except ValueError:
        # Equal element counts do not make incompatible batch dimensions broadcastable.
        with pytest.raises((RuntimeError, torch.jit.Error)):
            apply(quat, vec)
        return

    # Broadcast with NumPy before flattening for SciPy versions that only accept a single batch axis.
    quat_np = np.broadcast_to(quat.cpu().numpy(), shape[:-1] + (4,)).reshape(-1, 4)
    vec_np = np.broadcast_to(vec.cpu().numpy(), shape).reshape(-1, 3)
    expected = scipy_tf.Rotation.from_quat(quat_np).apply(vec_np, inverse=inverse).reshape(shape)
    result = apply(quat, vec)
    # Float32 rotation of vectors up to 1000 can accumulate a few 1e-4 of absolute error.
    torch.testing.assert_close(result, torch.tensor(expected, device=device, dtype=vec.dtype), atol=5e-4, rtol=2e-4)


@pytest.mark.parametrize("device", test_devices())
def test_quat_inv(device):
    """Test for quat_inv method.

    For random unit and non-unit quaternions q, the Hamilton products
    q ⊗ q⁻¹ and q⁻¹ ⊗ q must both equal the identity quaternion (0,0,0,1)
    within numerical precision.
    """
    num = 2048

    # -------- non-unit sample (average ‖q‖ ≈ 10) --------
    q_nonunit = torch.randn(num, 4, device=device) * 5.0

    # -------- unit sample (‖q‖ = 1) --------
    q_unit = torch.randn(num, 4, device=device)
    q_unit = q_unit / q_unit.norm(dim=-1, keepdim=True)

    identity = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)  # xyzw format

    for q in (q_nonunit, q_unit):
        q_inv = math_utils.quat_inv(q)

        id_batch = identity.expand_as(q)

        # left and right products must both be identity
        torch.testing.assert_close(math_utils.quat_mul(q, q_inv), id_batch, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(math_utils.quat_mul(q_inv, q), id_batch, atol=1e-4, rtol=1e-4)


def test_interpolate_rotations():
    """Test interpolate_rotations function.

    This test checks the output from the :meth:`~isaaclab.utils.math_utils.interpolate_rotations` function against
    the output from :func:`scipy.spatial.transform.Slerp`.
    """
    # Generate NUM_ITERS random rotation matrices
    random_rotation_matrices_1 = [math_utils.generate_random_rotation() for _ in range(100)]
    random_rotation_matrices_2 = [math_utils.generate_random_rotation() for _ in range(100)]

    for rmat1, rmat2 in zip(random_rotation_matrices_1, random_rotation_matrices_2):
        # Compute expected results using scipy's Slerp
        key_rots = scipy_tf.Rotation.from_matrix(np.array([rmat1, rmat2]))

        # Create a Slerp object and interpolate create the interpolated matrices
        # Minimum 2 required because Interpolate_rotations returns one extra rotation matrix
        num_steps = np.random.randint(2, 51)
        key_times = [0, 1]
        slerp = scipy_tf.Slerp(key_times, key_rots)
        interp_times = np.linspace(0, 1, num_steps)
        expected = slerp(interp_times).as_matrix()

        # Test 1:
        # interpolate_rotations returns one extra rotation matrix hence num_steps-1
        result_quat = math_utils.interpolate_rotations(rmat1, rmat2, num_steps - 1, axis_angle=False)

        # Assert that the result is almost equal to the expected quaternion
        np.testing.assert_array_almost_equal(result_quat.cpu(), expected, decimal=DECIMAL_PRECISION)

        # Test 2:
        # Interpolate_rotations using axis_angle and ensure the result is still the same
        # interpolate_rotations returns one extra rotation matrix hence num_steps-1
        result_axis_angle = math_utils.interpolate_rotations(rmat1, rmat2, num_steps - 1, axis_angle=True)

        # Assert that the result is almost equal to the expected quaternion
        np.testing.assert_array_almost_equal(result_axis_angle.cpu(), expected, decimal=DECIMAL_PRECISION)


@pytest.mark.parametrize("axis_angle", [True, False])
def test_interpolate_rotations_small_angle_and_identity(axis_angle: bool) -> None:
    """Interpolate small rotations smoothly from R1 to R2 and preserve identity endpoints."""
    r1 = torch.eye(3, dtype=torch.float32)
    angle = 0.04  # previously hit the < 0.05 shortcut and dropped R1
    axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
    r2 = math_utils.matrix_from_quat(math_utils.quat_from_angle_axis(torch.tensor([angle]), axis))[0]

    steps = math_utils.interpolate_rotations(r1, r2, num_steps=4, axis_angle=axis_angle)
    assert steps.shape == (5, 3, 3)
    torch.testing.assert_close(steps[0], r1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(steps[-1], r2, atol=1e-6, rtol=1e-6)

    # Every step is a valid SO(3) matrix and advances uniformly by angle / 4.
    eye = torch.eye(3, dtype=torch.float32).expand_as(steps)
    torch.testing.assert_close(steps @ steps.transpose(-1, -2), eye, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(steps), torch.ones(5), atol=1e-5, rtol=1e-5)
    step_angles = torch.linalg.norm(
        math_utils.axis_angle_from_quat(math_utils.quat_from_matrix(steps[1:] @ steps[:-1].transpose(-1, -2))),
        dim=-1,
    )
    torch.testing.assert_close(step_angles, torch.full((4,), angle / 4.0), atol=1e-5, rtol=1e-5)

    # Identical orientations stay constant without dividing by zero.
    same = math_utils.interpolate_rotations(r2, r2, num_steps=3, axis_angle=axis_angle)
    torch.testing.assert_close(same, r2.unsqueeze(0).expand(4, 3, 3), atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="num_steps"):
        math_utils.interpolate_rotations(r1, r2, num_steps=0, axis_angle=axis_angle)


def test_euler_xyz_from_quat():
    """Test euler_xyz_from_quat function.

    This test checks the output from the :meth:`~isaaclab.utils.math_utils.euler_xyz_from_quat` function
    against the expected output for various quaternions.
    The test includes quaternions representing different rotations around the x, y, and z axes.
    The test is performed for both the default output range (-π, π] and the wrapped output range [0, 2π).
    Quaternions are in xyzw format.
    """
    quats = [
        torch.Tensor([[0.0, 0.0, 0.0, 1.0]]),  # 0° around x, y, z (identity)
        torch.Tensor(
            [
                [0.3826834, 0.0, 0.0, 0.9238795],  # 45° around x
                [0.0, -0.3826834, 0.0, 0.9238795],  # -45° around y
                [0.0, 0.0, -0.3826834, 0.9238795],  # -45° around z
            ]
        ),
        torch.Tensor(
            [
                [-0.7071068, 0.0, 0.0, 0.7071068],  # -90° around x
                [0.0, 0.0, -0.7071068, 0.7071068],  # -90° around z
            ]
        ),
        torch.Tensor(
            [
                [-0.9238795, 0.0, 0.0, 0.3826834],  # -135° around x
                [0.0, 0.0, -0.9238795, 0.3826834],  # -135° around z
            ]
        ),
    ]

    expected_euler_angles = [
        torch.Tensor([[0.0, 0.0, 0.0]]),  # identity
        torch.Tensor(
            [
                [torch.pi / 4, 0.0, 0.0],  # 45° about x
                [0.0, -torch.pi / 4, 0.0],  # -45° about y
                [0.0, 0.0, -torch.pi / 4],  # -45° about z
            ]
        ),
        torch.Tensor(
            [
                [-torch.pi / 2, 0.0, 0.0],  # -90° about x
                [0.0, 0.0, -torch.pi / 2],  # -90° about z
            ]
        ),
        torch.Tensor(
            [
                [-3 * torch.pi / 4, 0.0, 0.0],  # -135° about x
                [0.0, 0.0, -3 * torch.pi / 4],  # -135° about y
            ]
        ),
    ]

    # Test 1: default no-wrap range from (-π, π]
    for quat, expected in zip(quats, expected_euler_angles):
        output = torch.stack(math_utils.euler_xyz_from_quat(quat), dim=-1)
        torch.testing.assert_close(output, expected)

    # Test 2: wrap to [0, 2π)
    for quat, expected in zip(quats, expected_euler_angles):
        wrapped = expected % (2 * torch.pi)
        output = torch.stack(math_utils.euler_xyz_from_quat(quat, wrap_to_2pi=True), dim=-1)
        torch.testing.assert_close(output, wrapped)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize(
    "eye, up_axis",
    [((0.0, 5.0, 0.0), "Y"), ((0.0, 0.0, -5.0), "Z")],
    ids=["along_up_axis_y", "along_negative_up_axis"],
)
def test_create_rotation_matrix_from_view_lookat_along_up_axis(device, eye, up_axis):
    """Camera looking along (or against) the up axis should return a valid orthonormal frame."""
    eyes = torch.tensor([eye], device=device)
    targets = torch.tensor([[0.0, 0.0, 0.0]], device=device)
    R = math_utils.create_rotation_matrix_from_view(eyes, targets, up_axis=up_axis, device=device)
    identity = torch.eye(3, device=device).expand(1, 3, 3)
    torch.testing.assert_close(R @ R.transpose(-1, -2), identity, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(R), torch.ones(1, device=device), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", test_devices())
def test_create_rotation_matrix_from_view_batched_partial_failure(device):
    """Mixed batch with one degenerate row (eyes == targets) should produce an all-NaN row and a valid rotation."""
    eyes = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 5.0]], device=device)
    targets = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], device=device)
    R = math_utils.create_rotation_matrix_from_view(eyes, targets, up_axis="Z", device=device)
    assert torch.isnan(R[0]).all()
    torch.testing.assert_close(R[1] @ R[1].T, torch.eye(3, device=device), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(R[1]), torch.tensor(1.0, device=device), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize(
    "diagonal",
    [(0.0, 0.0, 1.0), (1.0, 1.0, -1.0), (1.01, 1.0, 1.0)],
    ids=["singular", "reflection", "non_orthonormal"],
)
def test_quat_from_matrix_invalid_returns_nan(device, diagonal):
    """quat_from_matrix on a singular, reflection (det = -1) or non-orthonormal matrix should signal NaN."""
    matrix = torch.diag(torch.tensor(diagonal, device=device)).unsqueeze(0)
    q = math_utils.quat_from_matrix(matrix)
    assert torch.isnan(q).all()


@pytest.mark.parametrize("device", test_devices())
def test_create_rotation_matrix_from_view_standard(device):
    """Off-axis and along-up float64 eyes give a float64 orthonormal frame whose z-axis points back to the eye."""
    eyes = torch.tensor([[3.0, 0.0, 4.0], [0.0, 0.0, 5.0]], device=device, dtype=torch.float64)
    targets = torch.zeros(2, 3, device=device, dtype=torch.float64)
    R = math_utils.create_rotation_matrix_from_view(eyes, targets, up_axis="Z", device=device)
    assert R.dtype == torch.float64
    identity = torch.eye(3, device=device, dtype=torch.float64).expand(2, 3, 3)
    torch.testing.assert_close(R @ R.transpose(-1, -2), identity, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(R), torch.ones(2, device=device, dtype=R.dtype), atol=1e-5, rtol=1e-5)
    # z_axis is back-of-camera in OpenGL convention: points from target to eye
    expected_z = torch.tensor([[0.6, 0.0, 0.8], [0.0, 0.0, 1.0]], device=device, dtype=R.dtype)
    torch.testing.assert_close(R[:, :, 2], expected_z, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", test_devices())
def test_create_rotation_matrix_from_view_non_finite_returns_nan(device):
    """Non-finite input (NaN or Inf in eyes/targets) should produce NaN rows."""
    eyes = torch.tensor([[float("nan"), 0.0, 0.0]], device=device)
    targets = torch.tensor([[0.0, 0.0, 0.0]], device=device)
    R = math_utils.create_rotation_matrix_from_view(eyes, targets, up_axis="Z", device=device)
    assert torch.isnan(R).all()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize(
    "mean, std, size",
    [
        (0.5, 0.2, 4096),
        (torch.tensor(0.5), torch.tensor(0.2), (4096,)),
        (0.5, torch.tensor([0.1, 0.2, 0.3]), (4096, 3)),
    ],
)
def test_sample_gaussian_shape_and_distribution(device, mean, std, size):
    """Draw independent samples of the requested shape, including CPU tensor parameters on CUDA."""
    torch.manual_seed(42)
    samples = math_utils.sample_gaussian(mean, std, size, device)
    assert samples.shape == ((size,) if isinstance(size, int) else size)
    assert samples.device == torch.device(device)
    actual_std, actual_mean = torch.std_mean(samples, dim=0)
    expected_mean = torch.as_tensor(mean, device=device).expand_as(actual_mean)
    expected_std = torch.as_tensor(std, device=device).expand_as(actual_std)
    torch.testing.assert_close(actual_mean, expected_mean, atol=0.02, rtol=0.0)
    torch.testing.assert_close(actual_std, expected_std, atol=0.02, rtol=0.0)


def test_sample_gaussian_parameters():
    """Broadcast integer per-row means at zero std and reject invalid shapes or negative std."""
    mean = torch.tensor([[0], [10]])
    samples = math_utils.sample_gaussian(mean, 0, (2, 3), "cpu")
    torch.testing.assert_close(samples, torch.tensor([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]]))
    # floating samples keep the mean's dtype
    assert (
        math_utils.sample_gaussian(torch.zeros(1), torch.ones(1, dtype=torch.float64), (3,), "cpu").dtype
        == torch.float32
    )

    for mean, std, match in ((torch.zeros(4), 1.0, "expand"), (0.0, torch.zeros(4), "expand"), (0.0, -1.0, "std")):
        with pytest.raises(RuntimeError, match=match):
            math_utils.sample_gaussian(mean, std, (3,), "cpu")


def test_sample_triangle_distribution():
    """Samples follow the symmetric triangular distribution on ``[lower, upper]`` with its mode at the midpoint."""
    lower, upper, num_bins = -2.0, 3.0, 10
    torch.manual_seed(0)
    samples = math_utils.sample_triangle(lower, upper, (500, 400), "cpu")
    assert samples.shape == (500, 400)
    assert samples.min() >= lower and samples.max() <= upper
    # compare bin masses with the analytic CDF: F(u) = 2u^2 for u <= 0.5 and 1 - 2(1 - u)^2 above,
    # where u is the sample normalized to [0, 1]
    edges = torch.linspace(0.0, 1.0, num_bins + 1, dtype=torch.float64)
    cdf = torch.where(edges <= 0.5, 2.0 * edges**2, 1.0 - 2.0 * (1.0 - edges) ** 2)
    expected_mass = cdf[1:] - cdf[:-1]
    normalized = ((samples - lower) / (upper - lower)).to(torch.float64).flatten()
    actual_mass = torch.histc(normalized, bins=num_bins, min=0.0, max=1.0) / normalized.numel()
    torch.testing.assert_close(actual_mass, expected_mass, atol=0.005, rtol=0.0)


def test_apply_delta_pose_zero_rotation_gradients():
    """A translation-only command preserves orientation with finite gradients, and tiny rotations still apply."""
    source_pos = torch.tensor([[1.0, 2.0, 3.0]])
    source_rot = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    delta = torch.tensor([[0.5, -0.5, 1.0, 0.0, 0.0, 0.0]], requires_grad=True)
    target_pos, target_rot = math_utils.apply_delta_pose(source_pos, source_rot, delta)
    torch.testing.assert_close(target_pos, torch.tensor([[1.5, 1.5, 4.0]]))
    torch.testing.assert_close(target_rot, source_rot)
    (target_pos.sum() + target_rot.sum()).backward()
    assert torch.isfinite(delta.grad).all()
    # a rotation at or below eps is applied rather than dropped
    small = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0e-7]], dtype=torch.float64)
    _, small_rot = math_utils.apply_delta_pose(source_pos.double(), source_rot.double(), small)
    applied = math_utils.axis_angle_from_quat(math_utils.quat_mul(small_rot, math_utils.quat_inv(source_rot.double())))
    torch.testing.assert_close(applied, small[:, 3:], atol=0.0, rtol=1.0e-6)
