# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing the core framework."""

import importlib.machinery
import importlib.metadata
import importlib.util
import os
import sys


def _deprioritize_prebundle_paths():
    """Move Isaac Sim ``pip_prebundle`` and known conflicting extension directories to the end of ``sys.path``.

    Isaac Sim's ``setup_python_env.sh`` injects ``pip_prebundle`` directories
    onto ``PYTHONPATH``.  These contain older copies of packages like torch,
    warp, and nvidia-cudnn that shadow the versions installed by Isaac Lab,
    causing CUDA runtime errors.

    Additionally, certain Isaac Sim kit extensions (such as ``omni.warp.core``)
    bundle their own copies of Python packages that conflict with pip-installed
    versions.  When loaded by the extension system these paths can appear on
    ``sys.path`` before ``site-packages``, leading to version mismatches.

    Rather than removing these paths entirely (which would break packages like
    ``sympy`` that only exist in the prebundle), this function moves them to
    the **end** of ``sys.path`` so that pip-installed packages in
    ``site-packages`` take priority.

    The ``PYTHONPATH`` environment variable is also rewritten so that child
    processes inherit the corrected ordering.
    """

    # Extension directory fragments that are known to ship Python packages
    # which conflict with Isaac Lab's pip-installed versions.
    conflicting_fragments = (
        "pip_prebundle",
        "omni.warp.core",
        "omni.isaac.ml_archive",
        "omni.isaac.core_archive",
        "omni.kit.pip_archive",
        "isaacsim.pip.newton",
    )

    def should_demote(path: str) -> bool:
        normalized = path.replace("\\", "/").lower()
        return any(fragment in normalized for fragment in conflicting_fragments)

    def demote(paths: list[str]) -> tuple[list[str], list[str]]:
        """Split paths into the ones to keep in place and the ones to move to the end."""
        return [p for p in paths if not should_demote(p)], [p for p in paths if should_demote(p)]

    clean, demoted = demote(sys.path)
    if not demoted:
        return

    # Rebuild sys.path: originals first, then demoted at the very end.
    sys.path[:] = clean + demoted

    # Rewrite PYTHONPATH with the same ordering for subprocesses.
    if "PYTHONPATH" in os.environ:
        env_clean, env_demoted = demote(os.environ["PYTHONPATH"].split(os.pathsep))
        os.environ["PYTHONPATH"] = os.pathsep.join(env_clean + env_demoted)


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

    # Source Isaac Sim exposes this prebundle only after Kit starts, which is too late for the
    # schema registry. Its root is available earlier through the launcher environment.
    if plugins is None or not os.path.isdir(plugins):
        isaac_path = os.environ.get("ISAAC_PATH")
        if isaac_path is None:
            return
        plugins = os.path.join(
            isaac_path,
            "exts",
            "isaacsim.pip.newton",
            "pip_prebundle",
            "mujoco_usd_converter",
            "plugins",
        )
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


def _expose_physx_usd_schemas() -> None:
    """Put the PhysX USD schemas the standalone importers apply on OpenUSD's plugin search path.

    The standalone URDF and MJCF importers apply PhysX schemas such as ``PhysicsJointStateAPI``
    and import ``physx-usd-schemas`` to register them when they are first loaded. Like the MuJoCo
    schemas above, that misses an already built schema registry, so converting an asset after
    anything has created a prim fails with "Cannot find a valid schema". The importer finds the
    exposed plugins already registered and skips its own registration.

    Kit registers its own ``physxSchema`` plugin, so this applies only where the standalone
    importers run, which excludes environments with the Isaac Sim runtime.
    """
    # Mirrors ``isaaclab.utils.version.standalone_importers_available`` with standard-library calls
    # only: the installation CLI imports this package before runtime dependencies such as
    # ``lazy_loader`` are installed.
    try:
        importlib.metadata.distribution("isaacsim-asset-isolated")
        provider = importlib.metadata.distribution("physx-usd-schemas")
    except importlib.metadata.PackageNotFoundError:
        return
    # The Isaac Sim runtime ships ``isaacsim`` as a regular package, which hides the importers' namespace.
    # Source Isaac Sim puts that package on ``sys.path`` only after Kit starts, but sets ``ISAAC_PATH`` first.
    found = importlib.machinery.PathFinder().find_spec("isaacsim")
    if found is None or found.origin is not None or os.environ.get("ISAAC_PATH"):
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


_deprioritize_prebundle_paths()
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


# TODO(myurasov-nv): bootstrap_kernel() is ported from the internal GitLab wheel builder
# for backwards compatibility. It is not called currently, but may be needed if Isaac Sim
# requires explicit kernel bootstrapping before use. Remove once confirmed unnecessary.
def bootstrap_kernel():
    """Import Isaac Sim so it can initialize its kernel when available."""
    isaaclab_path = os.path.dirname(os.path.abspath(os.path.realpath(__file__)))
    if importlib.util.find_spec("isaacsim") is not None:
        import isaacsim  # noqa: F401

        if importlib.util.find_spec("carb") is not None:
            import carb

            carb.log_info(f"Isaac Lab path: {isaaclab_path}")


def main():
    """Run the ``isaaclab`` command through its compatibility dispatcher."""
    from .__main__ import main as _main

    sys.exit(_main())
