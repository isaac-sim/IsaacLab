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


def rendering_domain() -> int:
    """Return the default population domain without importing the split USD wheel."""
    import ovstage

    # Rendering is bit 0 in both SDK versions.
    return ovstage.PopulationDomain.RENDERING if hasattr(ovstage, "PopulationDomain") else 1


@cache
def usd_population() -> ModuleType | SimpleNamespace:
    """Expose blocking USD population calls, including the resolved handle when adding a reference."""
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

    def blocking(call):
        # A stage must be populated before callers clone or seal it. Some 1.0
        # builds return the value directly, others return a pending operation.
        def run(*args, **kwargs):
            result = call(*args, **kwargs)
            return result.wait() if isinstance(result, population.Operation) else result

        return run

    return SimpleNamespace(
        Desc=population.Desc,
        Selector=population.Selector,
        PrimPredicate=ovstage_usd.PrimPredicate,
        PropertyPredicate=ovstage_usd.PropertyPredicate,
        DEFAULT_TIME=population.DEFAULT_TIME,
        open_usd_from_string=blocking(population.open_from_string),
        open_usd_from_string_with_desc=blocking(population.open_from_string_with_desc),
        add_usd_reference_from_string=blocking(population.add_reference_from_string),
        remove_usd=blocking(population.remove_reference),
        apply_usd_changes=blocking(population.apply_changes),
    )
