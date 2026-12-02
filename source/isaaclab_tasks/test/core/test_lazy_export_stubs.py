# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Verify ``_parse_stub`` routes every import kind of a lazy-export ``.pyi`` stub."""

import os
import tempfile

from isaaclab.utils.module import _parse_stub


def test_parse_stub_mixed_import_kinds():
    """All four import kinds in one stub are routed correctly.

    Repeated named imports from one package accumulate, and absolute named imports never reach the
    filtered stub, which lazy_loader receives and which only handles relative named imports.
    """
    fd, stub = tempfile.mkstemp(suffix=".pyi")
    with os.fdopen(fd, "w") as f:
        f.write(
            "from .local import thing\nfrom .wildmod import *\nfrom abs.pkg import *\nfrom abs.other import x, y\n"
            "from abs.more import z\nfrom abs.other import w\n"
        )
    filtered_path = None
    try:
        filtered_path, fallbacks, rel_wildcards, absolute_named = _parse_stub(stub)
        assert filtered_path is not None
        with open(filtered_path) as f:
            filtered = f.read()
    finally:
        if filtered_path is not None:
            os.unlink(filtered_path)
        os.unlink(stub)

    assert fallbacks == ["abs.pkg"]
    assert rel_wildcards == ["wildmod"]
    assert absolute_named == {"abs.other": ["x", "y", "w"], "abs.more": ["z"]}
    assert "thing" in filtered
    assert "abs" not in filtered
