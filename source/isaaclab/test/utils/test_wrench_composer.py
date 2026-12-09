# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Literal unit tests for :class:`isaaclab.utils.wrench_composer.WrenchComposer`.

CPU cases use a two-environment, two-body composer with hand-computed expected values. A body rotated a
quarter turn about +Z maps a world vector ``(x, y, z)`` to the body vector ``(y, -x, z)``; a half turn maps it to
``(-x, -y, z)``. A CUDA case checks replay of generated writers. Real-solver delivery is covered by
``test_wrench_composer_integration.py``.
"""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils.warp import ProxyArray
from isaaclab.utils.wrench_composer import WrenchComposer

pytestmark = pytest.mark.unit

_IDENTITY = (0.0, 0.0, 0.0, 1.0)
_QUARTER_TURN_Z = (0.0, 0.0, 2.0**-0.5, 2.0**-0.5)
_HALF_TURN_Z = (0.0, 0.0, 1.0, 0.0)
_METHODS = [
    "add_forces_and_torques_index",
    "add_forces_and_torques_mask",
    "set_forces_and_torques_index",
    "set_forces_and_torques_mask",
]


# ``(env, body)`` cell -> literal 3-vector or quaternion
_Cells = dict[tuple[int, int], tuple[float, ...]]


class _Asset(SimpleNamespace):
    """Weak-referenceable stand-in for a physics asset.

    ``types.SimpleNamespace`` itself does not support weak references, while a borrowing
    :class:`WrenchComposer` holds its asset through :class:`weakref.proxy`.
    """


# ---------------------------------------------------------------------------
# Literal fixture helpers
# ---------------------------------------------------------------------------


class _AssetData:
    """Body poses that :class:`WrenchComposer` reads when it composes into the body frame."""

    def __init__(self, com_pos_w: torch.Tensor, link_quat_w: torch.Tensor) -> None:
        self.set_pose(com_pos_w, link_quat_w)

    def set_pose(self, com_pos_w: torch.Tensor, link_quat_w: torch.Tensor) -> None:
        self.body_com_pos_w = ProxyArray(wp.from_torch(com_pos_w, dtype=wp.vec3f))
        self.body_link_quat_w = ProxyArray(wp.from_torch(link_quat_w, dtype=wp.quatf))


def _poses(
    com: _Cells | None = None, quat: _Cells | None = None, shape: tuple[int, int] = (2, 2)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CoM positions and link quaternions: zero and identity except for the given ``(env, body)`` cells."""
    com_pos_w = torch.zeros((*shape, 3))
    link_quat_w = torch.tensor(_IDENTITY).repeat(*shape, 1)
    for cell, value in (com or {}).items():
        com_pos_w[cell] = torch.tensor(value)
    for cell, value in (quat or {}).items():
        link_quat_w[cell] = torch.tensor(value)
    return com_pos_w, link_quat_w


def _make_composer(
    com: _Cells | None = None, quat: _Cells | None = None, *, supports_world_at_com: bool = False
) -> WrenchComposer:
    """Create a two-environment, two-body CPU composer with literal body poses."""
    asset = _Asset(num_instances=2, num_bodies=2, device="cpu", data=_AssetData(*_poses(com, quat)))
    # Mirror production, where the asset owns the composer: the composer borrows the asset weakly.
    # Keep the stand-in asset alive for the duration of the test.
    composer = WrenchComposer(asset, supports_world_at_com=supports_world_at_com, borrow=True)
    composer._asset_keepalive = asset
    return composer


def _grid(cells: _Cells, shape: tuple[int, int] = (2, 2)) -> torch.Tensor:
    """Return a ``(num_envs, num_bodies, 3)`` tensor that is zero except for the given ``(env, body)`` cells."""
    values = torch.zeros((*shape, 3))
    for cell, value in cells.items():
        values[cell] = torch.tensor(value)
    return values


def _vectors(values: torch.Tensor) -> wp.array:
    """Convert a contiguous ``(..., 3)`` tensor to a Warp vector array."""
    return wp.from_torch(values, dtype=wp.vec3f)


def _mask(values: list[bool]) -> wp.array:
    """Convert literal booleans to a CPU Warp mask array."""
    return wp.array(values, dtype=wp.bool, device="cpu")


def _apply_to_cell(composer: WrenchComposer, method: str, cell: tuple[int, int], is_global: bool, **vectors) -> None:
    """Apply literal ``forces``/``torques``/``positions`` to one ``(env, body)`` cell through any entry point."""
    env, body = cell
    if method.endswith("_index"):
        inputs = {name: _vectors(torch.tensor(value).reshape(1, 1, 3)) for name, value in vectors.items()}
        getattr(composer, method)(**inputs, env_ids=[env], body_ids=[body], is_global=is_global)
    else:
        # Fill the masked-out cells with a sentinel so a mask that leaks shows up in the result.
        inputs = {}
        for name, value in vectors.items():
            full = torch.full((2, 2, 3), 999.0)
            full[cell] = torch.tensor(value)
            inputs[name] = _vectors(full)
        env_mask, body_mask = _mask([i == env for i in range(2)]), _mask([i == body for i in range(2)])
        getattr(composer, method)(**inputs, env_mask=env_mask, body_mask=body_mask, is_global=is_global)


def _get_wrench_without_pose_reads(composer: WrenchComposer) -> tuple[wp.array, wp.array, bool]:
    """Read a fast-path wrench while rejecting the body-pose queries that composition needs."""
    with patch.object(composer._asset, "data", None):
        return composer.get_forces_and_torques()


def _assert_vectors(actual: wp.array | ProxyArray, expected: torch.Tensor, atol: float = 1.0e-6) -> None:
    """Compare a Warp vector buffer (or output proxy) with an expected tensor."""
    actual = actual.torch if isinstance(actual, ProxyArray) else wp.to_torch(actual)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0.0)


# ---------------------------------------------------------------------------
# Frames and composition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", _METHODS)
def test_local_wrench_at_position_composes_without_pose_reads(method: str) -> None:
    """Local forces at local offsets add ``cross(p, F)``; torque-only input ignores positions; no pose is read."""
    composer = _make_composer(quat={(1, 0): _QUARTER_TURN_Z}, supports_world_at_com=True)

    _apply_to_cell(
        composer, method, (1, 0), False, forces=(2.0, 0.0, 0.0), torques=(0.0, 0.0, 5.0), positions=(0.0, 3.0, 0.0)
    )
    _apply_to_cell(composer, method, (0, 1), False, torques=(1.0, 0.0, 0.0), positions=(0.0, 3.0, 0.0))

    force, torque, is_global = _get_wrench_without_pose_reads(composer)
    assert is_global is False
    _assert_vectors(force, _grid({(1, 0): (2.0, 0.0, 0.0)}))
    # cross((0, 3, 0), (2, 0, 0)) = (0, 0, -6) is added to the local torque (0, 0, 5).
    _assert_vectors(torque, _grid({(1, 0): (0.0, 0.0, -1.0), (0, 1): (1.0, 0.0, 0.0)}))


def test_add_accumulates_local_wrenches() -> None:
    composer = _make_composer()

    for force, torque in (((1.0, 2.0, 3.0), (0.0, 1.0, 0.0)), ((4.0, -1.0, 0.0), (2.0, 0.0, -3.0))):
        _apply_to_cell(composer, "add_forces_and_torques_index", (0, 1), False, forces=force, torques=torque)

    _assert_vectors(composer.out_force_b, _grid({(0, 1): (5.0, 1.0, 3.0)}))
    _assert_vectors(composer.out_torque_b, _grid({(0, 1): (2.0, 1.0, -3.0)}))


@pytest.mark.parametrize("method", _METHODS)
def test_global_wrench_at_com_uses_world_fast_path_or_rotates(method: str) -> None:
    """A world-at-CoM consumer receives the world wrench as-is; a body-frame consumer receives it rotated."""
    composers = [_make_composer(quat={(0, 0): _QUARTER_TURN_Z}, supports_world_at_com=s) for s in (True, False)]
    for composer in composers:
        _apply_to_cell(composer, method, (0, 0), True, forces=(2.0, 0.0, 0.0))
        # Positions are unused when only torques are supplied, so the wrench stays a world-at-CoM wrench.
        _apply_to_cell(composer, method, (1, 1), True, torques=(0.0, 3.0, 0.0), positions=(5.0, 5.0, 5.0))
    world_consumer, body_consumer = composers

    force, torque, is_global = _get_wrench_without_pose_reads(world_consumer)
    assert is_global is True
    _assert_vectors(force, _grid({(0, 0): (2.0, 0.0, 0.0)}))
    _assert_vectors(torque, _grid({(1, 1): (0.0, 3.0, 0.0)}))

    force, torque, is_global = body_consumer.get_forces_and_torques()
    assert is_global is False
    _assert_vectors(force, _grid({(0, 0): (0.0, -2.0, 0.0)}))
    _assert_vectors(torque, _grid({(1, 1): (0.0, 3.0, 0.0)}))
    # The body-frame outputs of a world-at-CoM composer hold the same rotated wrench.
    _assert_vectors(world_consumer.out_force_b, _grid({(0, 0): (0.0, -2.0, 0.0)}))


@pytest.mark.parametrize("method", _METHODS)
def test_global_force_at_position_uses_live_com_and_rotation(method: str) -> None:
    """World positions add torque about the live CoM of each body, even far from the origin."""
    composer = _make_composer(
        com={(0, 0): (1.0, 2.0, 3.0), (1, 1): (2000.0, 0.0, 1.0)},
        quat={(0, 0): _QUARTER_TURN_Z},
        supports_world_at_com=True,
    )
    _apply_to_cell(composer, method, (0, 0), True, forces=(2.0, 0.0, 0.0), positions=(1.0, 4.0, 3.0))
    _apply_to_cell(composer, method, (1, 1), True, forces=(0.0, 10.0, 0.0), positions=(2001.0, 0.0, 1.0))

    _assert_vectors(composer.global_force_w, _grid({(0, 0): (2.0, 0.0, 0.0), (1, 1): (0.0, 10.0, 0.0)}))
    force, torque, is_global = composer.get_forces_and_torques()
    assert is_global is False
    _assert_vectors(force, _grid({(0, 0): (0.0, -2.0, 0.0), (1, 1): (0.0, 10.0, 0.0)}))
    # Lever arms (0, 2, 0) and (1, 0, 0): world torques (0, 0, -4) and (0, 0, 10).
    _assert_vectors(torque, _grid({(0, 0): (0.0, 0.0, -4.0), (1, 1): (0.0, 0.0, 10.0)}), atol=1.0e-3)

    # Without new input, the next read uses the live pose: the CoM moved onto the force line and the body half-turned.
    composer._asset.data.set_pose(
        *_poses(com={(0, 0): (1.0, 4.0, 3.0), (1, 1): (2000.0, 0.0, 1.0)}, quat={(0, 0): _HALF_TURN_Z})
    )
    force, torque, is_global = composer.get_forces_and_torques()
    assert is_global is False
    _assert_vectors(force, _grid({(0, 0): (-2.0, 0.0, 0.0), (1, 1): (0.0, 10.0, 0.0)}))
    _assert_vectors(torque, _grid({(1, 1): (0.0, 0.0, 10.0)}), atol=1.0e-3)


def test_mixed_local_and_global_wrenches_compose_in_body_frame() -> None:
    composer = _make_composer(quat={(0, 0): _QUARTER_TURN_Z}, supports_world_at_com=True)

    _apply_to_cell(composer, "add_forces_and_torques_index", (0, 0), False, forces=(1.0, 0.0, 0.0))
    _apply_to_cell(composer, "add_forces_and_torques_index", (0, 0), True, forces=(2.0, 0.0, 0.0))

    _assert_vectors(composer.local_force_b, _grid({(0, 0): (1.0, 0.0, 0.0)}))
    _assert_vectors(composer.global_force_at_com_w, _grid({(0, 0): (2.0, 0.0, 0.0)}))
    force, _, is_global = composer.get_forces_and_torques()
    assert is_global is False
    _assert_vectors(force, _grid({(0, 0): (1.0, -2.0, 0.0)}))


# ---------------------------------------------------------------------------
# Selection, set, reset, and merge
# ---------------------------------------------------------------------------


def test_index_and_mask_selection_change_only_selected_cells() -> None:
    composer = _make_composer()

    composer.add_forces_and_torques_index(
        forces=_vectors(torch.tensor([[[1.0, 0.0, 0.0]]])), body_ids=torch.tensor([1]), env_ids=torch.tensor([0])
    )
    composer.add_forces_and_torques_mask(
        forces=_vectors(torch.tensor([[[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], [[30.0, 0.0, 0.0], [40.0, 0.0, 0.0]]])),
        env_mask=_mask([False, True]),
        body_mask=_mask([True, False]),
    )

    _assert_vectors(composer.out_force_b, _grid({(0, 1): (1.0, 0.0, 0.0), (1, 0): (30.0, 0.0, 0.0)}))


@pytest.mark.parametrize("env_dtype, body_dtype", [(torch.int32, torch.int64), (torch.int64, torch.int32)])
def test_index_dtypes_preserve_selected_wrench_cells(env_dtype: torch.dtype, body_dtype: torch.dtype) -> None:
    """Set, add, and reset selected cells with either index width."""
    asset = _Asset(num_instances=3, num_bodies=3, device="cpu", data=_AssetData(*_poses(shape=(3, 3))))
    composer = WrenchComposer(asset)
    env_ids = torch.tensor([2, 0], dtype=env_dtype)
    body_ids = torch.tensor([1, 2], dtype=body_dtype)
    reset_env_ids = env_ids[:1]
    set_forces_np = np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3)
    set_torques_np = set_forces_np + 20.0
    add_forces_np = np.full((2, 2, 3), 100.0, dtype=np.float32)
    add_torques_np = np.full((2, 2, 3), 200.0, dtype=np.float32)

    composer.set_forces_and_torques_index(
        forces=wp.from_numpy(set_forces_np, dtype=wp.vec3f, device="cpu"),
        torques=wp.from_numpy(set_torques_np, dtype=wp.vec3f, device="cpu"),
        env_ids=env_ids,
        body_ids=body_ids,
    )
    composer.add_forces_and_torques_index(
        forces=wp.from_numpy(add_forces_np, dtype=wp.vec3f, device="cpu"),
        torques=wp.from_numpy(add_torques_np, dtype=wp.vec3f, device="cpu"),
        env_ids=env_ids,
        body_ids=body_ids,
    )

    expected_forces = np.zeros((3, 3, 3), dtype=np.float32)
    expected_torques = np.zeros_like(expected_forces)
    expected_forces[np.ix_([2, 0], [1, 2])] = set_forces_np + add_forces_np
    expected_torques[np.ix_([2, 0], [1, 2])] = set_torques_np + add_torques_np
    np.testing.assert_array_equal(composer.local_force_b.numpy(), expected_forces)
    np.testing.assert_array_equal(composer.local_torque_b.numpy(), expected_torques)

    composer.reset(env_ids=reset_env_ids)
    expected_forces[2] = 0.0
    expected_torques[2] = 0.0
    np.testing.assert_array_equal(composer.local_force_b.numpy(), expected_forces)
    np.testing.assert_array_equal(composer.local_torque_b.numpy(), expected_torques)


def _fill_all_input_buffers(composer: WrenchComposer) -> None:
    """Give every cell a distinct contribution in each of the five input buffers."""

    def every_cell(value: tuple[float, float, float]) -> wp.array:
        return _vectors(torch.tensor(value).repeat(2, 2, 1))

    composer.add_forces_and_torques_index(
        forces=every_cell((0.0, 0.0, 1.0)), positions=every_cell((0.0, 1.0, 0.0)), is_global=True
    )
    composer.add_forces_and_torques_index(forces=every_cell((1.0, 0.0, 0.0)), is_global=True)
    composer.add_forces_and_torques_index(forces=every_cell((0.0, 1.0, 0.0)), torques=every_cell((0.0, 0.0, 1.0)))


# buffer -> per-cell value written by ``_fill_all_input_buffers``
_FILLED_BUFFERS = {
    "global_force_w": (0.0, 0.0, 1.0),
    "global_torque_w": (1.0, 0.0, 0.0),  # cross((0, 1, 0), (0, 0, 1))
    "global_force_at_com_w": (1.0, 0.0, 0.0),
    "local_force_b": (0.0, 1.0, 0.0),
    "local_torque_b": (0.0, 0.0, 1.0),
}


@pytest.mark.parametrize("method", ["set_forces_and_torques_index", "set_forces_and_torques_mask"])
def test_set_clears_every_buffer_of_targeted_environments_only(method: str) -> None:
    composer = _make_composer()
    _fill_all_input_buffers(composer)

    _apply_to_cell(composer, method, (0, 1), False, forces=(5.0, 0.0, 0.0))

    for name, value in _FILLED_BUFFERS.items():
        expected = _grid({(1, 0): value, (1, 1): value})
        if name == "local_force_b":
            expected[0, 1] = torch.tensor([5.0, 0.0, 0.0])
        _assert_vectors(getattr(composer, name), expected)


@pytest.mark.parametrize("selector, source_is_global", [("list", False), ("slice", True), ("mask", False)])
def test_partial_reset_zeros_only_selected_environments(selector: str, source_is_global: bool) -> None:
    """Partial resets keep the remaining merged wrench and its required body-frame composition."""
    composer = _make_composer(supports_world_at_com=True)
    composer.add_forces_and_torques_index(
        forces=_vectors(_grid({(0, 0): (1.0, 0.0, 0.0), (1, 0): (1.0, 0.0, 0.0)})), is_global=True
    )
    assert _get_wrench_without_pose_reads(composer)[2] is True
    source = _make_composer()
    source.add_forces_and_torques_index(
        forces=_vectors(_grid({(0, 0): (0.0, 2.0, 0.0), (1, 0): (0.0, 2.0, 0.0)})),
        positions=_vectors(_grid({(0, 0): (1.0, 0.0, 0.0), (1, 0): (1.0, 0.0, 0.0)})),
        is_global=source_is_global,
    )
    composer.add_raw_buffers_from(source)

    reset_selection = {
        "list": {"env_ids": [1]},
        "slice": {"env_ids": slice(1, None)},
        "mask": {"env_mask": _mask([False, True])},
    }
    composer.reset(**reset_selection[selector])

    assert composer.active
    assert composer._dirty
    force, torque, is_global = composer.get_forces_and_torques()
    assert is_global is False
    _assert_vectors(force, _grid({(0, 0): (1.0, 2.0, 0.0)}))
    # cross((1, 0, 0), (0, 2, 0)) = (0, 0, 2) about a CoM at the origin, in either frame.
    _assert_vectors(torque, _grid({(0, 0): (0.0, 0.0, 2.0)}))


@pytest.mark.parametrize("env_ids", [None, slice(None)], ids=["none", "full_slice"])
def test_full_reset_clears_every_buffer_and_frame_flag(env_ids: slice | None) -> None:
    composer = _make_composer(supports_world_at_com=True)
    _fill_all_input_buffers(composer)
    composer.get_forces_and_torques()
    assert composer.active

    composer.reset(env_ids=env_ids)

    assert not composer.active
    assert not composer._dirty
    for name in (*_FILLED_BUFFERS, "out_force_b", "out_torque_b"):
        _assert_vectors(getattr(composer, name), torch.zeros((2, 2, 3)))
    force, torque, is_global = _get_wrench_without_pose_reads(composer)
    assert is_global is False
    _assert_vectors(force, torch.zeros((2, 2, 3)))
    _assert_vectors(torque, torch.zeros((2, 2, 3)))
    # The frame flags were cleared too: a world-at-CoM wrench takes the world fast path again.
    _apply_to_cell(composer, "add_forces_and_torques_index", (0, 0), True, forces=(1.0, 0.0, 0.0))
    assert _get_wrench_without_pose_reads(composer)[2] is True


def test_raw_buffer_merge_accumulates_all_five_buffers_and_ignores_inactive_sources() -> None:
    # Alone, the world-at-CoM destination would take the world fast path.
    destination = _make_composer(supports_world_at_com=True)
    source = _make_composer()
    inactive_source = _make_composer()
    _apply_to_cell(destination, "add_forces_and_torques_index", (0, 0), True, forces=(2.0, 0.0, 0.0))
    _apply_to_cell(
        source, "add_forces_and_torques_index", (0, 0), False, forces=(1.0, 0.0, 0.0), torques=(0.0, 2.0, 0.0)
    )
    _apply_to_cell(source, "add_forces_and_torques_index", (0, 0), True, forces=(0.0, 0.0, 3.0))
    _apply_to_cell(
        source,
        "add_forces_and_torques_index",
        (0, 0),
        True,
        forces=(0.0, 4.0, 0.0),
        torques=(0.0, 0.0, 5.0),
        positions=(0.0, 0.0, 0.0),
    )
    # A raw write that never activated its composer must not be merged.
    wp.copy(inactive_source.local_force_b, _vectors(_grid({(1, 1): (8.0, 0.0, 0.0)})))
    assert not inactive_source.active

    destination.add_raw_buffers_from(source)
    destination.add_raw_buffers_from(inactive_source)

    _assert_vectors(destination.local_force_b, _grid({(0, 0): (1.0, 0.0, 0.0)}))
    _assert_vectors(destination.local_torque_b, _grid({(0, 0): (0.0, 2.0, 0.0)}))
    _assert_vectors(destination.global_force_w, _grid({(0, 0): (0.0, 4.0, 0.0)}))
    _assert_vectors(destination.global_force_at_com_w, _grid({(0, 0): (2.0, 0.0, 3.0)}))
    _assert_vectors(destination.global_torque_w, _grid({(0, 0): (0.0, 0.0, 5.0)}))
    # The merged frame flags (local input and world positions) require body-frame composition.
    force, torque, is_global = destination.get_forces_and_torques()
    assert is_global is False
    _assert_vectors(force, _grid({(0, 0): (3.0, 4.0, 3.0)}))
    _assert_vectors(torque, _grid({(0, 0): (0.0, 2.0, 5.0)}))

    # Merging an inactive source leaves an inactive destination inactive.
    empty_destination = _make_composer()
    empty_destination.add_raw_buffers_from(inactive_source)
    assert not empty_destination.active


# ---------------------------------------------------------------------------
# Lazy composition
# ---------------------------------------------------------------------------


def test_output_properties_compose_lazily_and_reflect_later_adds() -> None:
    """Reading an output composes pending input into the body frame; later adds are reflected by the next read."""
    composer = _make_composer(quat={(0, 1): _QUARTER_TURN_Z})
    _apply_to_cell(composer, "add_forces_and_torques_index", (0, 1), True, forces=(2.0, 0.0, 0.0))
    assert composer._dirty
    _assert_vectors(composer.out_force_b, _grid({(0, 1): (0.0, -2.0, 0.0)}))
    assert not composer._dirty

    _apply_to_cell(composer, "add_forces_and_torques_index", (0, 1), True, torques=(2.0, 0.0, 0.0))
    _assert_vectors(composer.out_torque_b, _grid({(0, 1): (0.0, -2.0, 0.0)}))
    _assert_vectors(composer.out_force_b, _grid({(0, 1): (0.0, -2.0, 0.0)}))
    # Composing again without new input is idempotent.
    composer.compose_to_body_frame()
    _assert_vectors(composer.out_force_b, _grid({(0, 1): (0.0, -2.0, 0.0)}))
    _assert_vectors(composer.out_torque_b, _grid({(0, 1): (0.0, -2.0, 0.0)}))


# ---------------------------------------------------------------------------
# Deprecated API and input validation
# ---------------------------------------------------------------------------


def test_deprecated_composed_wrench_properties_alias_the_outputs() -> None:
    composer = _make_composer()
    _apply_to_cell(
        composer, "add_forces_and_torques_index", (1, 0), False, forces=(1.0, 2.0, 3.0), torques=(4.0, 5.0, 6.0)
    )

    for deprecated_name, name, expected in (
        ("composed_force", "out_force_b", (1.0, 2.0, 3.0)),
        ("composed_torque", "out_torque_b", (4.0, 5.0, 6.0)),
    ):
        with pytest.warns(DeprecationWarning, match=f"{deprecated_name}.*is deprecated"):
            result = getattr(composer, deprecated_name)
        assert result is getattr(composer, name)
        _assert_vectors(result, _grid({(1, 0): expected}))


def test_deprecated_writers_warn_and_keep_add_and_set_behavior() -> None:
    composer = _make_composer()

    with pytest.warns(DeprecationWarning, match="add_forces_and_torques.*is deprecated"):
        composer.add_forces_and_torques(
            forces=_vectors(torch.tensor([[[3.0, 0.0, 0.0]]])),
            torques=_vectors(torch.tensor([[[0.0, 0.0, 2.0]]])),
            body_ids=[1],
            env_ids=[1],
        )
    _assert_vectors(composer.out_force_b, _grid({(1, 1): (3.0, 0.0, 0.0)}))
    _assert_vectors(composer.out_torque_b, _grid({(1, 1): (0.0, 0.0, 2.0)}))

    with pytest.warns(DeprecationWarning, match="set_forces_and_torques.*is deprecated"):
        composer.set_forces_and_torques(forces=_vectors(torch.tensor([[[4.0, 0.0, 0.0]]])), body_ids=[1], env_ids=[1])

    # The deprecated set replaces the earlier wrench of the targeted environment, torque included.
    _assert_vectors(composer.out_force_b, _grid({(1, 1): (4.0, 0.0, 0.0)}))
    _assert_vectors(composer.out_torque_b, torch.zeros((2, 2, 3)))


def test_empty_wrench_input_is_reported() -> None:
    composer = _make_composer()

    for method in ("add_forces_and_torques_index", "set_forces_and_torques_mask"):
        with pytest.warns(UserWarning, match="No forces or torques"):
            getattr(composer, method)()
    assert not composer.active


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_generated_writers_replay_changed_inputs_under_cuda_capture(device):
    """Real composer kernels replay all write variants without touching an unselected environment."""
    com, quat = _poses(shape=(3, 2))
    asset = _Asset(num_instances=3, num_bodies=2, device=device, data=_AssetData(com.to(device), quat.to(device)))
    composer = WrenchComposer(asset)
    with wp.ScopedDevice(device):
        composer.local_force_b.fill_(wp.vec3f(7.0))
        env_ids = wp.array([0], dtype=wp.int64)
        body_ids = wp.array([1], dtype=wp.int32)
        global_force = wp.array([[[0, 2, 0]]], dtype=wp.vec3f)
        global_position = wp.array([[[1, 0, 0]]], dtype=wp.vec3f)
        local_force = wp.full((3, 2), wp.vec3f(3, 0, 0))
        local_position = wp.full((3, 2), wp.vec3f(0, 1, 0))
        env_mask = wp.array([False, True, False], dtype=wp.bool)
        body_mask = wp.array([True, False], dtype=wp.bool)

        def write_and_compose():
            for method in (composer.set_forces_and_torques_index, composer.add_forces_and_torques_index):
                method(global_force, positions=global_position, env_ids=env_ids, body_ids=body_ids, is_global=True)
            for method in (composer.set_forces_and_torques_mask, composer.add_forces_and_torques_mask):
                method(local_force, positions=local_position, env_mask=env_mask, body_mask=body_mask)
            return composer.out_force_b, composer.out_torque_b

        write_and_compose()  # Warm up the specializations used by this execution path.
        with wp.ScopedCapture(device=device) as capture:
            force, torque = write_and_compose()
        global_force.fill_(wp.vec3f(0, 3, 0))
        local_force.fill_(wp.vec3f(4, 0, 0))
        wp.capture_launch(capture.graph)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(
            force.warp.numpy(), [[[0, 0, 0], [0, 6, 0]], [[8, 0, 0], [0, 0, 0]], [[7, 7, 7], [7, 7, 7]]]
        )
        np.testing.assert_allclose(
            torque.warp.numpy(), [[[0, 0, 0], [0, 0, 6]], [[0, 0, -8], [0, 0, 0]], [[0, 0, 0], [0, 0, 0]]]
        )

        # Selection values stay on the device: the same graph must visit different rows/columns.
        env_ids.fill_(2)
        body_ids.fill_(0)
        env_mask.assign(np.array([True, False, False]))
        body_mask.assign(np.array([False, True]))
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(
            force.warp.numpy(), [[[0, 0, 0], [8, 0, 0]], [[8, 0, 0], [0, 0, 0]], [[0, 6, 0], [0, 0, 0]]]
        )
        np.testing.assert_allclose(
            torque.warp.numpy(), [[[0, 0, 0], [0, 0, -8]], [[0, 0, -8], [0, 0, 0]], [[0, 0, 6], [0, 0, 0]]]
        )


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_recorded_wrench_work_applies_wrenches_written_after_capture(device):
    """Once used, a recorded merge, composition and reset no longer depend on host flags, as in a captured step."""
    com, quat = _poses(quat={(0, 0): _HALF_TURN_Z})
    asset = _Asset(num_instances=2, num_bodies=2, device=device, data=_AssetData(com.to(device), quat.to(device)))
    first_uses = []
    instantaneous = WrenchComposer(asset, on_first_use=lambda: first_uses.append("instantaneous"))
    permanent = WrenchComposer(asset, on_first_use=lambda: first_uses.append("permanent"))
    merged = WrenchComposer(asset, on_first_use=lambda: first_uses.append("merged"))
    with wp.ScopedDevice(device):
        local = wp.array([[[1.0, 0.0, 0.0]]], dtype=wp.vec3f)
        instantaneous.add_forces_and_torques_index(local, env_ids=[0], body_ids=[0])
        instantaneous.reset()
        permanent.add_forces_and_torques_index(
            wp.array([[[0.0, 2.0, 0.0]]], dtype=wp.vec3f), env_ids=[0], body_ids=[0], is_global=True
        )
        # a merge is a first use too, called once
        merged.add_raw_buffers_from(permanent)
        merged.add_raw_buffers_from(permanent)
        force = wp.zeros((2, 2), dtype=wp.vec3f)
        assert not instantaneous.active and instantaneous.pending is False

        def write():
            if instantaneous.pending:
                instantaneous.add_raw_buffers_from(permanent)
            wp.copy(force, instantaneous.get_forces_and_torques()[0])
            instantaneous.reset()

        with wp.ScopedCapture(device=device) as capture:
            write()
        # A wrench written after the capture reaches the next replay, and the replay clears it.
        instantaneous.add_forces_and_torques_index(local, env_ids=[0], body_ids=[0])
        wp.capture_launch(capture.graph)
        _assert_vectors(force, _grid({(0, 0): (1.0, -2.0, 0.0)}).to(device))
        wp.capture_launch(capture.graph)
        _assert_vectors(force, _grid({(0, 0): (0.0, -2.0, 0.0)}).to(device))
    assert first_uses == ["instantaneous", "permanent", "merged"]


@pytest.mark.parametrize(
    "name",
    [
        "set_forces_to_dual_buffers_index",
        "add_forces_to_dual_buffers_index",
        "set_forces_to_dual_buffers_mask",
        "add_forces_to_dual_buffers_mask",
        "set_forces_to_dual_buffers_index_kernel",
        "add_forces_to_dual_buffers_index_kernel",
    ],
)
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_deprecated_wrench_writers_preserve_launch_signatures(name, device):
    """Old imports warn about 3.2 and still route optional contributions into the original buffers."""
    from isaaclab.utils.warp import kernels

    with wp.ScopedDevice(device):
        indexed = "_index" in name
        env_ids = wp.array([1], dtype=wp.int64) if indexed else wp.array([False, True], dtype=wp.bool)
        body_ids = wp.array([0], dtype=wp.int32) if indexed else wp.array([True, False], dtype=wp.bool)
        with pytest.warns(DeprecationWarning, match=r"will be removed in Isaac Lab 3\.2"):
            kernel = getattr(kernels, name)
        if name.endswith("_kernel"):
            # Preserve Torch selectors as well as Warp arrays in the old selector helpers.
            kernel = kernel(wp.to_torch(env_ids), body_ids)
        assert isinstance(kernel, wp.Kernel)
        shape = (1, 1) if indexed else (2, 2)
        source_cell = (0, 0) if indexed else (1, 0)
        inputs = []
        for value in ((2, 0, 0), (0, 0, 3), (0, 1, 0)):
            values = np.full((*shape, 3), -9.0, dtype=np.float32)
            values[source_cell] = value
            inputs.append(wp.array(values, dtype=wp.vec3f))
        force, torque, position = inputs
        buffers = [wp.empty((2, 2), dtype=wp.vec3f) for _ in range(5)]
        # Literal expected contributions: cross((0, 1, 0), (2, 0, 0)) = (0, 0, -2).
        for is_global, f, t, p, contributions in (
            (True, force, torque, position, {0: (2, 0, 0), 1: (0, 0, 1)}),
            (True, force, torque, None, {2: (2, 0, 0), 1: (0, 0, 3)}),
            (False, force, torque, position, {3: (2, 0, 0), 4: (0, 0, 1)}),
            (False, None, torque, position, {4: (0, 0, 3)}),
            (True, force, None, position, {0: (2, 0, 0), 1: (0, 0, -2)}),
        ):
            for buffer in buffers:
                buffer.fill_(wp.vec3f(7.0))
            for _ in range(2):
                wp.launch(kernel, shape, inputs=[env_ids, body_ids, f, t, p, *buffers, is_global])
            for i, buffer in enumerate(buffers):
                expected = np.full((2, 2, 3), 7.0)
                if i in contributions:
                    value = np.array(contributions[i])
                    expected[1, 0] = 7.0 + 2 * value if name.startswith("add_") else value
                np.testing.assert_allclose(buffer.numpy(), expected)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_deprecated_wrench_composition_and_resets_preserve_launch_signatures(device):
    """Old composition, buffer addition and reset imports remain launchable until 3.2."""
    from isaaclab.utils.warp import kernels

    with pytest.warns(DeprecationWarning, match=r"will be removed in Isaac Lab 3\.2"):
        from isaaclab.utils.warp.kernels import add_raw_wrench_buffers, compose_wrench_to_body_frame

    with wp.ScopedDevice(device):
        sources = [
            wp.full((2, 2), wp.vec3f(*value)) for value in ((0, 2, 0), (0, 0, 10), (0, 1, 0), (4, 0, 0), (0, 0, 1))
        ]
        buffers = [wp.zeros((2, 2), dtype=wp.vec3f) for _ in range(7)]
        for _ in range(2):
            wp.launch(add_raw_wrench_buffers, (2, 2), inputs=[*sources, *buffers[:5]])
        positions = wp.full((2, 2), wp.vec3f(1, 0, 0))
        orientations = wp.full((2, 2), wp.quatf(*_QUARTER_TURN_Z))
        wp.launch(compose_wrench_to_body_frame, (2, 2), inputs=[*buffers[:5], positions, orientations, *buffers[5:]])
        np.testing.assert_allclose(buffers[5].numpy(), np.broadcast_to((14, 0, 0), (2, 2, 3)), atol=2e-6)
        np.testing.assert_allclose(buffers[6].numpy(), np.broadcast_to((0, 0, 18), (2, 2, 3)), atol=2e-6)

        for name, selection in (
            ("reset_wrench_composer_index", wp.array([1], dtype=wp.int64)),
            ("reset_wrench_composer_mask", wp.array([False, True], dtype=wp.bool)),
            ("reset_wrench_composer_index_kernel", wp.array([1], dtype=wp.int32)),
        ):
            with pytest.warns(DeprecationWarning, match=r"will be removed in Isaac Lab 3\.2"):
                kernel = getattr(kernels, name)
            if name.endswith("_kernel"):
                kernel = kernel(wp.to_torch(selection))
            for buffer in buffers:
                buffer.fill_(wp.vec3f(7.0))
            wp.launch(kernel, (len(selection), 2), inputs=[selection, *buffers])
            expected = np.full((2, 2, 3), 7.0)
            expected[1] = 0.0
            for buffer in buffers:
                np.testing.assert_array_equal(buffer.numpy(), expected)


def test_wrench_ownership_and_exclusive_writes(source_checkout_root):
    """Wrench kernels own composition and use ordinary writes for exclusive destinations."""
    import ast

    from isaaclab.utils.warp import wrench

    first = wrench.make_write_wrench(wp.int32, wp.int64)
    before = first.module.hash_module()
    assert isinstance(first, wp.Kernel)
    assert wrench.make_write_wrench(wp.int32, wp.int64) is first
    second = wrench.make_write_wrench(wp.int64, wp.int32, accumulate=True)
    assert first.module is not second.module
    assert first.module.hash_module() == before
    assert not hasattr(wrench, "IndexKernelDispatcher")
    assert not hasattr(wrench, "set_wrench_index")
    assert not hasattr(wrench, "add_wrench_index")
    assert not hasattr(wrench, "reset_wrench_composer_mask"), "Mask/index reset must share one factory"
    reset = wrench.make_reset_wrench(wp.bool)
    reset_hash = reset.module.hash_module()
    indexed_reset = wrench.make_reset_wrench(wp.int64)
    assert wrench.make_reset_wrench(wp.bool) is reset
    assert reset.module is not indexed_reset.module
    assert reset.module.hash_module() == reset_hash

    core = source_checkout_root / "source/isaaclab/isaaclab"
    owner = core / "utils/warp/wrench.py"
    assert owner.is_file()
    tree = ast.parse(owner.read_text())
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript))
        if isinstance(node, ast.FunctionDef) and node.name.lstrip("_").startswith("make_"):
            assert not node.name.endswith("_kernel"), node.name
        modules = [a.name for a in node.names] if isinstance(node, ast.Import) else []
        if isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
        assert not any(
            m.startswith(("isaaclab_newton", "isaaclab_isaacsim", "isaaclab_ov", "newton", "isaacsim")) for m in modules
        )
    generic = ast.parse((core / "utils/warp/kernels.py").read_text())
    assert not any(
        isinstance(n, ast.FunctionDef) and ("wrench" in n.name or "_forces_to_dual_buffers_" in n.name)
        for n in generic.body
    )


# ---------------------------------------------------------------------------
# Asset lifetime
# ---------------------------------------------------------------------------


def test_borrowing_composer_does_not_keep_its_asset_alive() -> None:
    """A borrowing composer must not keep its asset alive after the caller drops it.

    Every asset owns two borrowing composers. Cyclic GC is disabled to show that reference counting
    alone releases the asset.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        asset = _Asset(num_instances=2, num_bodies=2, device="cpu")
        asset.wrench_composer = WrenchComposer(asset, borrow=True)
        asset_ref = weakref.ref(asset)

        del asset
        assert asset_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_owning_composer_keeps_its_asset_alive() -> None:
    """A composer that does not borrow must keep its asset alive until the composer is dropped."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        asset = _Asset(num_instances=2, num_bodies=2, device="cpu")
        composer = WrenchComposer(asset)
        asset_ref = weakref.ref(asset)

        del asset
        assert asset_ref() is not None

        del composer
        assert asset_ref() is None
    finally:
        if was_enabled:
            gc.enable()
