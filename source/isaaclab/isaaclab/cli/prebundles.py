# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keep container-provided Isaac Sim packages aligned with the uv environment."""

import os
import site
from pathlib import Path

from .utils import print_debug, print_info, print_warning

_PREBUNDLE_REPOINT_PACKAGES: list[str] = [
    "torch",
    "torchvision",
    "torchaudio",
    "nvidia",
    "newton",
    "newton_actuators",
    "warp",
    "mujoco_warp",
    "websockets",
    "viser",
    "imgui_bundle",
    "attr",
    "attrs",
]
"""Packages whose prebundled copies can shadow the uv environment on Kit's PYTHONPATH."""


def _force_remove(path: Path) -> None:
    """Remove a path using absolute syscalls; dir_fd-based rmtree fails on overlayfs lower layers."""
    if path.is_symlink() or path.is_file():
        os.unlink(path)
    elif path.is_dir():
        for child in path.iterdir():
            _force_remove(child)
        os.rmdir(path)


def repoint_prebundle_packages(isaacsim_path: Path, site_packages: Path) -> None:
    """Redirect the Linux image's prebundled packages to its locked Python environment."""
    if not isaacsim_path.is_dir() or not site_packages.is_dir():
        raise FileNotFoundError(f"Missing image installation or Python packages: {isaacsim_path}, {site_packages}")
    # rglob does not descend through directory symlinks into the extension cache.
    cache = Path.home() / ".local/share/ov/data/exts"
    roots = {path.resolve() for path in (isaacsim_path, isaacsim_path / "extscache", cache, cache / "v2")}
    prebundle_dirs = {path for root in roots for path in root.rglob("pip_prebundle")}

    # Extras are expanded as wheel trees nested below pip_prebundle.
    package_roots = prebundle_dirs | {
        path for prebundle_dir in prebundle_dirs for path in prebundle_dir.glob("*[[]*[]]/*") if path.is_dir()
    }
    # Kit adds this extension root directly to sys.path, bypassing pip_prebundle.
    # Its Warp tree also shares per-file symlinks with other bundled packages;
    # redirect the whole package so standalone Sim launches use the locked version.
    for extension_dir in ("exts", "extscache"):
        package_roots.update((isaacsim_path / extension_dir).glob("omni.warp.core*"))
    repointed = 0
    for package_root in package_roots:
        for pkg_name in _PREBUNDLE_REPOINT_PACKAGES:
            prebundled = package_root / pkg_name
            venv_pkg = site_packages / pkg_name

            if not venv_pkg.exists():
                continue
            if not prebundled.exists() and not prebundled.is_symlink():
                continue

            targets = [(prebundled, venv_pkg)]
            if pkg_name == "nvidia":
                # CUDA 13 wheels share cudnn/NCCL directories with older layouts,
                # but move the toolkit libraries into cu13/. Redirect Torch's
                # runtime directories while preserving Kit's CUDA 12 files:
                # Hydra links to cuda_nvrtc/lib/libnvrtc-builtins.so.12.8.
                if (venv_pkg / "cu13").is_dir():
                    if prebundled.is_symlink():
                        target = prebundled.resolve()
                        state = "current" if target == venv_pkg.resolve() else "stale or missing"
                        raise RuntimeError(
                            f"NVIDIA prebundle namespace link {prebundled} -> {target} has a {state} target. "
                            "A whole-namespace link cannot preserve Kit's CUDA 12 libraries with CUDA 13. "
                            "Restore a clean Isaac Sim installation (or rebuild the container image), then "
                            "rerun the installer. Do not just delete the link: the bundled libraries must be restored."
                        )
                    targets = [
                        (prebundled / name, venv_pkg / name)
                        for name in ("cu13", "cudnn", "cusparselt", "nccl", "nvshmem")
                        if (venv_pkg / name).is_dir()
                    ]
                elif not (venv_pkg / "cudnn").exists():
                    # Kit's interpreter may provide only nvidia-srl; replacing
                    # the namespace with it would remove the CUDA libraries.
                    print_debug(f"Skipping repoint of {prebundled}: {venv_pkg} lacks CUDA subpackages.")
                    continue

            for prebundled, venv_pkg in targets:
                try:
                    # Already repointed to the right place — nothing to do.
                    if prebundled.is_symlink() and prebundled.resolve() == venv_pkg.resolve():
                        continue
                    # Replace the prebundled copy (a stale symlink or a real directory)
                    # with a symlink to the active environment. We remove rather than
                    # rename-to-``.bak``: the env copy is the symlink target, so the
                    # prebundle content is redundant, and renaming a directory on an
                    # overlayfs lower layer (Docker image build) fails with ``EXDEV``.
                    _force_remove(prebundled)
                    prebundled.symlink_to(venv_pkg)
                    repointed += 1
                    print_debug(f"Repointed {prebundled} -> {venv_pkg}")
                except OSError as exc:
                    print_warning(f"Could not repoint {prebundled}: {exc} — skipping.")
    if repointed:
        print_info(
            f"Repointed {repointed} prebundled package(s) in Isaac Sim to the active environment's site-packages."
        )
    else:
        print_debug("All prebundled packages already up-to-date — nothing to repoint.")

    # Non-isaaclab launchers also need the environment's torch to avoid mismatched NCCL.
    if (site_packages / "torch").exists():
        shadowing = [
            package_root / "torch"
            for package_root in package_roots
            if (package_root / "torch").is_dir() and not (package_root / "torch").is_symlink()
        ]
        if shadowing:
            raise RuntimeError(
                "Failed to neutralize prebundled torch under Isaac Sim; the following would shadow the "
                "pip-installed torch and crash non-isaaclab launches:\n  " + "\n  ".join(str(p) for p in shadowing)
            )


if __name__ == "__main__":
    repoint_prebundle_packages(Path(os.environ["ISAACSIM_ROOT_PATH"]), Path(site.getsitepackages()[0]))
