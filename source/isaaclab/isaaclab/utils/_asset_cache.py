# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Process ownership of rewritten USD layer directories."""

import atexit
import contextlib
import getpass
import os
import re
import shutil
import stat
import threading
import uuid

from filelock import FileLock

_COPY_ROOTS: dict[str, tuple[str, int | None]] = {}
"""Download directory to this process's reserved root and held lifetime descriptor."""

_INHERITED_ROOTS: set[str] = set()
"""Materialized roots inherited across ``os.fork()``; classified as temporary but owned by an ancestor."""

_COPY_ROOTS_GUARD = threading.Lock()
_COPY_ROOT_LOCK = re.compile(r"[0-9a-f]{32}\.lock")
_USER = str(os.getuid()) if os.name != "nt" else uuid.uuid5(uuid.NAMESPACE_OID, getpass.getuser()).hex[:12]
_STAGING_DIR = f"isaaclab_usd_tmp_{_USER}"
_DIRECTORY_LOCK = "cleanup.lock"


def _normalize(path: str) -> str:
    """Return a case-normalized real filesystem path."""
    return os.path.normcase(os.path.realpath(path))


def _staging_dir(download_dir: str) -> str:
    """Ensure and validate this user's private temporary-root directory under ``download_dir``."""
    os.makedirs(download_dir, exist_ok=True)
    staging = os.path.join(download_dir, _STAGING_DIR)
    os.makedirs(staging, mode=0o700, exist_ok=True)
    if os.name != "nt":
        info = os.lstat(staging)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError(f"Untrusted rewritten USD staging directory: {staging}")
        if stat.S_IMODE(info.st_mode) != 0o700:
            os.chmod(staging, 0o700)
    return staging


def copy_root(download_dir: str, *, create: bool = False) -> str:
    """Reserve or materialize this process's temporary rewritten-USD root under ``download_dir``.

    When ``create`` is ``False``, reserves a per-process root path in memory without touching the
    filesystem. When ``create`` is ``True``, creates the per-user private staging directory, sweeps
    unlocked orphan roots left by terminated processes, acquires a lifetime lock for this process,
    and creates the root directory.

    Args:
        download_dir: Base directory under which this user's temporary staging directory is placed.
        create: Whether to sweep stale roots, lock the lifetime marker, and create the root on disk.

    Returns:
        Absolute path to this process's rewritten-USD root directory for ``download_dir``.
    """
    download_dir = os.path.abspath(download_dir)
    with _COPY_ROOTS_GUARD:
        root, descriptor = _COPY_ROOTS.get(download_dir, ("", None))
        if not root:
            root = os.path.join(download_dir, _STAGING_DIR, uuid.uuid4().hex)
        if create and descriptor is None:
            staging = _staging_dir(download_dir)
            # Creation and recovery share this lock: an unlocked new marker cannot be swept.
            with FileLock(os.path.join(staging, _DIRECTORY_LOCK)):
                for name in os.listdir(staging):
                    if _COPY_ROOT_LOCK.fullmatch(name):
                        _remove_copy_root(os.path.join(staging, name.removesuffix(".lock")))
                descriptor = _lock(root + ".lock")
                if descriptor is None:
                    raise RuntimeError(f"Unable to lock rewritten USD directory: {root}")
                try:
                    os.makedirs(root, mode=0o700)
                except BaseException:
                    _unlock_and_close(descriptor)
                    with contextlib.suppress(OSError):
                        os.remove(root + ".lock")
                    raise
        _COPY_ROOTS[download_dir] = (root, descriptor)
        return root


def owns(path: str) -> bool:
    """Check whether ``path`` lies inside a process-owned or inherited temporary copy root.

    Args:
        path: Local filesystem path to classify.

    Returns:
        ``True`` if ``path`` belongs to a temporary rewritten-USD directory created by this process
        or inherited across ``os.fork()``, otherwise ``False``.
    """
    resolved = _normalize(path)
    with _COPY_ROOTS_GUARD:
        roots = [root for root, descriptor in _COPY_ROOTS.values() if descriptor is not None]
        roots.extend(_INHERITED_ROOTS)
    return any(
        resolved == (norm := _normalize(root)) or resolved.startswith(norm + os.sep)
        for root in roots
    )


def _lock(path: str) -> int | None:
    """Return an exclusively locked descriptor owned by this user, or ``None`` if unavailable."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        if os.name != "nt" and os.fstat(descriptor).st_uid != os.getuid():
            os.close(descriptor)
            return None
        if os.name == "nt":
            import msvcrt  # noqa: PLC0415

            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        return None
    return descriptor


def _unlock_and_close(descriptor: int) -> None:
    """Release any Windows byte-range lock and close ``descriptor``."""
    if os.name == "nt":
        import msvcrt  # noqa: PLC0415

        with contextlib.suppress(OSError):
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    os.close(descriptor)


def _remove_copy_root(root: str, descriptor: int | None = None) -> None:
    """Remove an unused root while the caller holds its staging directory's coordination lock."""
    if descriptor is None:
        try:
            descriptor = _lock(root + ".lock")
        except OSError:
            return
        if descriptor is None:
            return
    try:
        if os.name != "nt":
            try:
                info = os.lstat(root)
            except FileNotFoundError:
                info = None
            except OSError:
                return
            if info is not None and (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()):
                return
        shutil.rmtree(root, ignore_errors=True)
    finally:
        _unlock_and_close(descriptor)
    # A failed deletion must remain discoverable for recovery after its readers have closed.
    if not os.path.lexists(root):
        with contextlib.suppress(OSError):
            os.remove(root + ".lock")


def _before_fork() -> None:
    """Serialize ``os.fork()`` with ``_COPY_ROOTS`` updates so child state is consistent."""
    _COPY_ROOTS_GUARD.acquire()


def _after_fork_in_parent() -> None:
    """Release the guard acquired prior to ``os.fork()``."""
    _COPY_ROOTS_GUARD.release()


def _after_fork_in_child() -> None:
    """Reset the child mutex, close inherited descriptors without unlocking, and retain classification."""
    global _COPY_ROOTS_GUARD
    for root, descriptor in _COPY_ROOTS.values():
        if descriptor is not None:
            _INHERITED_ROOTS.add(root)
            with contextlib.suppress(OSError):
                os.close(descriptor)
    _COPY_ROOTS.clear()
    _COPY_ROOTS_GUARD = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_in_parent,
        after_in_child=_after_fork_in_child,
    )


@atexit.register
def _remove_own_copy_roots() -> None:
    """Remove this process's materialized roots; forked children leave ancestor roots alone."""
    with _COPY_ROOTS_GUARD:
        owned = [
            (download_dir, root, descriptor)
            for download_dir, (root, descriptor) in list(_COPY_ROOTS.items())
            if descriptor is not None
        ]
        for download_dir, _, _ in owned:
            del _COPY_ROOTS[download_dir]
    for _, root, descriptor in owned:
        staging = os.path.dirname(root)
        if os.path.isdir(staging):
            try:
                if os.name != "nt":
                    info = os.lstat(staging)
                    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
                        _unlock_and_close(descriptor)
                        continue
                with FileLock(os.path.join(staging, _DIRECTORY_LOCK)):
                    _remove_copy_root(root, descriptor)
            except OSError:
                _unlock_and_close(descriptor)
        else:
            _unlock_and_close(descriptor)
