# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for answering viewport picks from the OVRTX pick-hit output."""

from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ovrtx")

import ovrtx  # noqa: E402
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer  # noqa: E402

pytestmark = pytest.mark.ov


class _Mapping(dict):
    def unmap(self):
        pass


def test_pick_hits_resolve_through_the_prim_path_handle():
    # OVRTX resolves a PrimPath handle and rejects a raw integer.
    def resolve(path_id):
        assert isinstance(path_id, ovrtx.PrimPath)
        return f"/World/prim_{path_id.raw_id}"

    hits = SimpleNamespace(map=lambda device: _Mapping(primPath=np.array([[7], [0], [9], [7]], dtype=np.uint64)))
    frame = SimpleNamespace(render_vars={"pick_hit": hits})
    products = {"/product": SimpleNamespace(frames=[frame])}
    renderer = SimpleNamespace(backend=SimpleNamespace(renderer=SimpleNamespace(resolve_prim_path_id=resolve)))
    future: Future = Future()

    OVRTXRenderer._answer_picks(renderer, {"/product": ((0.0, 0.0, 1.0, 1.0), future)}, products)

    # An empty hit (zero) is skipped and a repeated prim is listed once, in hit order.
    assert future.result() == ["/World/prim_7", "/World/prim_9"]
