# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing the core framework."""

import importlib.metadata
import importlib.util
import os
import sys


def _expose_mujoco_usd_schemas():
    """Put the MuJoCo USD schemas on OpenUSD's plugin search path.

    ``mujoco-usd-converter`` ships them as a codeless schema plugin that it registers when the
    package is imported. OpenUSD builds its schema registry once, on the first schema query, and
    ignores plugins registered after that -- so MJCF conversion fails with "Cannot find a valid
    schema for ``MjcSceneAPI``" whenever anything touched a schema first. Adding the plugin to the
    search path lets OpenUSD find it while building the registry, so importing the converter late
    no longer matters.

    OpenUSD reads the search path while building the registry, so this only helps while the
    registry is still unbuilt. A host that queries a schema before importing Isaac Lab has to put
    the plugin directory on ``PXR_PLUGINPATH_NAME`` itself.
    """
    spec = importlib.util.find_spec("mujoco_usd_converter")
    if spec is None or spec.origin is None:
        return
    plugins = os.path.join(os.path.dirname(spec.origin), "plugins")
    if not os.path.isdir(plugins):
        return
    search_path = os.environ.get("PXR_PLUGINPATH_NAME", "")
    if plugins not in search_path.split(os.pathsep):
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(filter(None, (search_path, plugins)))


def _expose_newton_usd_schemas():
    """Put Newton's codeless USD schemas on OpenUSD's plugin search path.

    OpenUSD discovers codeless plugins from this path when it builds the schema
    registry. Expose the installed plugin during core initialization so kitless
    processes find it without importing ``newton_usd_schemas``, which eagerly
    imports ``pxr``. Core is the only lifecycle point guaranteed to precede direct
    OpenUSD use.
    """
    # TODO: Replace this wheel-layout probe with the host-safe discovery from
    # https://github.com/newton-physics/newton-usd-schemas/issues/90.
    spec = importlib.util.find_spec("newton_usd_schemas")
    if spec is None or spec.origin is None:
        return
    plugins = os.path.dirname(spec.origin)
    if not os.path.isfile(os.path.join(plugins, "plugInfo.json")):
        return
    search_path = os.environ.get("PXR_PLUGINPATH_NAME", "")
    if plugins not in search_path.split(os.pathsep):
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(filter(None, (plugins, search_path)))


def _expose_physx_usd_schemas() -> None:
    """Put the PhysX USD schemas the standalone importers apply on OpenUSD's plugin search path.

    The standalone URDF and MJCF importers apply PhysX schemas such as ``PhysicsJointStateAPI``
    and import ``physx-usd-schemas`` to register them when they are first loaded. Like the MuJoCo
    schemas above, that misses an already built schema registry, so converting an asset after
    anything has created a prim fails with "Cannot find a valid schema". The importer finds the
    exposed plugins already registered and skips its own registration.
    """
    # Uses standard-library calls only: the installation CLI imports this package before runtime
    # dependencies such as ``lazy_loader`` are installed.
    try:
        importlib.metadata.distribution("isaacsim-asset-isolated")
        provider = importlib.metadata.distribution("physx-usd-schemas")
    except importlib.metadata.PackageNotFoundError:
        return
    search_path = os.environ.get("PXR_PLUGINPATH_NAME", "")
    entries = search_path.split(os.pathsep)
    missing = []
    for module in ("PhysxSchema", "OmniUsdPhysicsDeformableSchema"):
        plugins = str(provider.locate_file(f"physx_usd_schemas/{module}/resources"))
        if os.path.isfile(os.path.join(plugins, "plugInfo.json")) and plugins not in entries:
            missing.append(plugins)
    if missing:
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(filter(None, (search_path, *missing)))


_expose_mujoco_usd_schemas()
_expose_newton_usd_schemas()
_expose_physx_usd_schemas()

# Isaac Lab uses MuJoCo only for physics, so turn off its renderer unless the user chose a backend. MuJoCo's default
# backend imports the Python ``glfw`` package, which loads a Wayland-only GLFW in a Wayland session and then breaks
# the ``imgui_bundle`` import of the Newton viewers (``undefined symbol: glfwGetX11Window``). The ``egl`` backend
# breaks the windowed viewers instead. The Isaac Lab Docker image sets the same default. Core initialization runs
# before Isaac Lab imports ``mujoco``, and processes started by the ``isaaclab`` CLI inherit the default.
os.environ.setdefault("MUJOCO_GL", "disable")


try:
    __version__ = importlib.metadata.version("isaaclab")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"


def main():
    """Run the ``isaaclab`` command through its compatibility dispatcher."""
    from .__main__ import main as _main

    sys.exit(_main())
