# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adapt the installed OVStage USD population API to the pinned call signatures."""

from __future__ import annotations

from functools import cache
from importlib import metadata
from types import ModuleType, SimpleNamespace

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


def installed_version(package: str) -> Version | None:
    """Return the installed distribution version if present."""
    try:
        return Version(metadata.version(package))
    except metadata.PackageNotFoundError:
        return None


def require_1_0(package: str) -> None:
    """Require a wheel from the 1.0 series, including development builds."""
    version = installed_version(package)
    if version is None or (version.major, version.minor) != (1, 0):
        raise RuntimeError(
            f"The OV 1.0 runtime requires {package} 1.0, but {package} is {version or 'not installed'}. "
            "Install matching OV 1.0 wheels or restore the pinned environment."
        )


def check_wheel_requirements(package: str, dependencies: set[str]) -> None:
    """Check the selected OV wheel dependencies against installed versions."""
    for raw in metadata.requires(package) or ():
        requirement = Requirement(raw)
        name = canonicalize_name(requirement.name)
        if name not in dependencies or (requirement.marker is not None and not requirement.marker.evaluate()):
            continue
        version = installed_version(name)
        if version is None or not requirement.specifier.contains(version, prereleases=True):
            raise RuntimeError(
                f"{package} {installed_version(package)} requires {requirement}, "
                f"but {name} is {version or 'not installed'}. Install matching OV 1.0 wheels."
            )


def require_legacy_ovstage_for_ovphysx() -> None:
    """Reject the unsupported OVPhysX and OVStage 1.x pairing."""
    version = installed_version("ovstage")
    if version is not None and version.major >= 1:
        raise ValueError(
            f"OVPhysX is unsupported with ovstage {version}. "
            "Use Newton with the OV 1.0 wheels, or run OVPhysX in the pinned Isaac Lab environment."
        )


def rendering_domain() -> int:
    """Return the default population domain without importing the split USD wheel."""
    import ovstage

    # Rendering is bit 0 in both SDK versions.
    return ovstage.PopulationDomain.RENDERING if hasattr(ovstage, "PopulationDomain") else 1


@cache
def usd_population() -> ModuleType | SimpleNamespace:
    """Load the selected USD population API on first use."""
    version = installed_version("ovstage")
    if version is None or version.major < 1:
        import ovstage

        return ovstage.population

    require_1_0("ovstage")
    check_wheel_requirements("ovstage", {"ovfoundation"})
    if installed_version("ovstage-usd") is not None:
        require_1_0("ovstage-usd")
        check_wheel_requirements("ovstage-usd", {"ovstage", "ovfoundation"})

    import ovstage_usd
    from ovstage_usd import population

    namespace = SimpleNamespace(
        Desc=population.Desc,
        Selector=population.Selector,
        PrimPredicate=ovstage_usd.PrimPredicate,
        PropertyPredicate=ovstage_usd.PropertyPredicate,
        DEFAULT_TIME=population.DEFAULT_TIME,
        open_usd_from_string=population.open_from_string,
        open_usd_from_string_with_desc=population.open_from_string_with_desc,
        add_usd_reference_from_string=population.add_reference_from_string,
        remove_usd=population.remove_reference,
        apply_usd_changes=population.apply_changes,
    )
    # File-based population keeps large attribute values out of USDA text. Expose it only when the wheel has it.
    if hasattr(population, "open"):
        namespace.open_usd = population.open
    if hasattr(population, "open_with_desc"):
        namespace.open_usd_with_desc = population.open_with_desc
    return namespace
