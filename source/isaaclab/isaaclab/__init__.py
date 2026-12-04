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

    Isaac Lab's Kit experiences must not also enable ``omni.usd.schema.mujoco``. The extension
    bundles a second plugin with the same name and reports its duplicate registration as an error.
    """
    plugins = None
    spec = importlib.util.find_spec("mujoco_usd_converter")
    if spec is not None and spec.origin is not None:
        plugins = os.path.join(os.path.dirname(spec.origin), "plugins")

    if plugins is None or not os.path.isdir(plugins):
        return
    search_path = os.environ.get("PXR_PLUGINPATH_NAME", "")
    if plugins not in search_path.split(os.pathsep):
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(filter(None, (search_path, plugins)))


def _expose_newton_usd_schemas():
    """Put Newton's codeless USD schemas on OpenUSD's plugin search path.

    OpenUSD discovers codeless plugins from this path when it builds the schema
    registry. Expose the installed plugin during core initialization so kitless
    processes find it without importing ``newton_usd_schemas``, which eagerly
    imports ``pxr``. Core is the only lifecycle point guaranteed to precede both
    direct OpenUSD use and the Kit launcher.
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
        # Prefer the project requirement over older copies bundled by Isaac Sim.
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(filter(None, (plugins, search_path)))


_expose_mujoco_usd_schemas()
_expose_newton_usd_schemas()


try:
    __version__ = importlib.metadata.version("isaaclab")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"


def main():
    """Run the ``isaaclab`` command through its compatibility dispatcher."""
    from .__main__ import main as _main

    sys.exit(_main())
