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
import threading
import uuid

from filelock import FileLock

_COPY_ROOTS: dict[str, tuple[int, str, int | None]] = {}
"""Download directory to owning PID, reserved root, and held descriptor."""

_COPY_ROOTS_GUARD = threading.Lock()
_COPY_ROOT_LOCK = re.compile(r"isaaclab_usd_[0-9a-f]{32}\.lock")
_USER = str(os.getuid()) if os.name != "nt" else uuid.uuid5(uuid.NAMESPACE_OID, getpass.getuser()).hex
_DIRECTORY_LOCK = f"isaaclab_usd_cleanup_{_USER}.lock"


def copy_root(download_dir: str, *, create: bool = False) -> str:
    """Reserve this process's copy directory, creating it and its lifetime lock on demand."""
    download_dir = os.path.abspath(download_dir)
    with _COPY_ROOTS_GUARD:
        owner, root, descriptor = _COPY_ROOTS.get(download_dir, (0, "", None))
        if owner != os.getpid():
            root = os.path.join(download_dir, f"isaaclab_usd_{uuid.uuid4().hex}")
            descriptor = None
        if create and descriptor is None:
            os.makedirs(download_dir, exist_ok=True)
            # Creation and recovery share this lock: an unlocked new marker cannot be swept.
            with FileLock(os.path.join(download_dir, _DIRECTORY_LOCK)):
                for name in os.listdir(download_dir):
                    if _COPY_ROOT_LOCK.fullmatch(name):
                        _remove_copy_root(os.path.join(download_dir, name.removesuffix(".lock")))
                descriptor = _lock(root + ".lock")
                if descriptor is None:
                    raise RuntimeError(f"Unable to lock rewritten USD directory: {root}")
                try:
                    os.makedirs(root)
                except BaseException:
                    _unlock_and_close(descriptor)
                    with contextlib.suppress(OSError):
                        os.remove(root + ".lock")
                    raise
        _COPY_ROOTS[download_dir] = (os.getpid(), root, descriptor)
        return root


def owns(path: str) -> bool:
    """Whether a path belongs to one of this process's temporary copy directories."""
    path = os.path.normcase(os.path.realpath(path))
    with _COPY_ROOTS_GUARD:
        return any(
            owner == os.getpid()
            and descriptor is not None
            and path.startswith(os.path.normcase(os.path.realpath(root)) + os.sep)
            for owner, root, descriptor in _COPY_ROOTS.values()
        )


def _lock(path: str) -> int | None:
    """Return an exclusively locked descriptor, or None if another process holds it."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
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
    """Remove an unused root while the caller holds its directory's coordination lock."""
    if descriptor is None:
        try:
            descriptor = _lock(root + ".lock")
        except OSError:
            return
        if descriptor is None:
            return
    try:
        shutil.rmtree(root, ignore_errors=True)
    finally:
        _unlock_and_close(descriptor)
    # A failed deletion must remain discoverable for recovery after its readers have closed.
    if not os.path.lexists(root):
        with contextlib.suppress(OSError):
            os.remove(root + ".lock")


@atexit.register
def _remove_own_copy_roots() -> None:
    """Remove this process's roots; forked children leave the parent's roots alone."""
    pid = os.getpid()
    with _COPY_ROOTS_GUARD:
        owned = [
            (download_dir, root, descriptor)
            for download_dir, (owner, root, descriptor) in list(_COPY_ROOTS.items())
            if owner == pid and descriptor is not None
        ]
        for download_dir, _, _ in owned:
            del _COPY_ROOTS[download_dir]
    for download_dir, root, descriptor in owned:
        if os.path.isdir(download_dir):
            with FileLock(os.path.join(download_dir, _DIRECTORY_LOCK)):
                _remove_copy_root(root, descriptor)
        else:
            _unlock_and_close(descriptor)
