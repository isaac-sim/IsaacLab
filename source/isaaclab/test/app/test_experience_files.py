# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the base experience file without launching the simulator."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

# ``.kit`` files repeat section headers, so they cannot be parsed as TOML.
_SECTION_RE = re.compile(r"^\s*\[+(?P<name>[^\[\]]+)\]+\s*$")
_DEPENDENCY_RE = re.compile(r'^\s*"(?P<name>[^"]+)"\s*=')


def test_base_experience_enables_native_storage(source_checkout_root: Path) -> None:
    """The base experience declares the extension that applies ``ISAACSIM_ASSET_ROOT``."""
    base_experience = (source_checkout_root / "apps" / "isaaclab.python.kit").read_text(encoding="utf-8")
    dependencies: set[str] = set()
    in_dependencies = False

    for line in base_experience.splitlines():
        section = _SECTION_RE.match(line)
        if section is not None:
            in_dependencies = section.group("name").strip() == "dependencies"
            continue
        if in_dependencies:
            dependency = _DEPENDENCY_RE.match(line)
            if dependency is not None:
                dependencies.add(dependency.group("name"))

    assert "isaacsim.storage.native" in dependencies
