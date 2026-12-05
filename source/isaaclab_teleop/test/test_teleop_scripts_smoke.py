# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static coverage for teleoperation script configuration."""

import re
from pathlib import Path

# Repository root: this file lives at source/isaaclab_teleop/test/<file>.py
ROOT = Path(__file__).resolve().parents[3]

# XR experience file whose dependencies decide whether ``--xr`` can start offline.
_XR_EXPERIENCE = ROOT / "apps" / "isaaclab.python.xr.openxr.kit"

# ``.kit`` files repeat section headers, so they cannot be parsed as TOML.
_SECTION_RE = re.compile(r"^\s*\[+(?P<name>[^\[\]]+)\]+\s*$")
_DEPENDENCY_RE = re.compile(r'^\s*"(?P<name>[^"]+)"\s*=')


def _kit_dependencies(experience: Path) -> set[str]:
    """Collect the extension names declared in an experience file's dependency sections.

    Scoped to ``[dependencies]`` tables so quoted keys elsewhere in the file (settings tables
    use them too) are not mistaken for extensions.
    """
    dependencies: set[str] = set()
    in_dependencies = False

    for line in experience.read_text(encoding="utf-8").splitlines():
        section = _SECTION_RE.match(line)
        if section is not None:
            in_dependencies = section.group("name").strip() == "dependencies"
            continue
        if in_dependencies:
            dependency = _DEPENDENCY_RE.match(line)
            if dependency is not None:
                dependencies.add(dependency.group("name"))

    return dependencies


def test_xr_experience_declares_only_shipped_extensions():
    """The XR experience depends on XR extensions Isaac Sim ships, not on a registry-only bundle.

    ``omni.kit.xr.bundle.generic`` is not shipped and resolves only from the Kit SDK registry, so
    depending on it aborted every ``--xr`` run that could not reach the registry.

    Static on purpose: a machine that reaches the registry caches the bundle on first use and
    loads it locally forever after, so a launch test cannot catch this once that cache is warm.
    """
    dependencies = _kit_dependencies(_XR_EXPERIENCE)

    assert "omni.kit.xr.system.openxr" in dependencies
    assert "omni.kit.xr.ui.window.profile" in dependencies, "omni.kit.xr.profile.ar's Kit 110 successor is missing"
    assert not [name for name in dependencies if name.startswith("omni.kit.xr.bundle.")], (
        "XR bundle meta-extensions are not shipped with Isaac Sim and resolve only from the Kit SDK registry"
    )
