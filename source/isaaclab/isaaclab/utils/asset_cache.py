# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVStorage byte cache of remote assets, and the lifetime of the local files it lends out.

Remote assets are cached in a content-addressed OVStorage byte cache under :func:`cache_directory`. Each lookup is
validated against the server's strong validator (ETag): a changed asset is downloaded again, and an asset the server
reports as missing is not served. While the server cannot be reached, the last version the cache proved for an
address is served. Assets the server reports without a strong validator are not cached and are downloaded on every
retrieval.

An :class:`AssetLease` lends out cached files. It pins them against eviction, presents them under their original names
and releases both when it closes.

OVStorage runs a native event loop and holds native lease handles. A process forked after OVStorage is first used
inherits the handles but not the threads serving them, and dropping an inherited handle releases the parent's lease.
Create processes that use remote assets with the ``"spawn"`` or ``"forkserver"`` start method, with :mod:`subprocess`,
or by forking before the first remote asset is accessed; a process forked that early lends files of its own. In a
process forked afterwards, accessing a remote asset raises :class:`RuntimeError` instead of hanging, and closing an
inherited lease does nothing. Nothing protects the parent from handles the forked process drops otherwise, for example
at interpreter exit.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import functools
import hashlib
import os
import re
import shutil
import threading
import uuid
from collections.abc import Coroutine, Mapping
from pathlib import Path
from typing import Any, BinaryIO

import ovstorage
from filelock import FileLock
from ovstorage.byte_cache import ByteCache
from ovstorage.plugin import PluginBackend
from ovstorage.redirect_follower import RedirectFollower

_MAX_CACHE_BYTES = 10 * 1024**3
"""Size target of the cache [bytes]. Eviction reclaims only entries that no lease pins, so the cache can exceed it."""

_INIT_PID: int | None = None
"""Process that started OVStorage. A process forked from it afterwards cannot use OVStorage."""

_LOCK = threading.Lock()
"""Guards the built stacks, the process leases, the leased sources and this process's view directory."""

_STACKS: dict[tuple[str, tuple[tuple[str, str], ...]], ovstorage.LayerBase] = {}
"""Built OVStorage stack of each backend connection."""

_PROCESS_LEASES: list[AssetLease] = []
"""Leases closed when the process or Kit exits."""

_PROCESS_LEASE: AssetLease | None = None
"""Lease of the files :func:`process_lease` lends until the process or Kit exits."""

_LEASED_SOURCES: dict[str, str] = {}
"""Source of each file an open lease presents."""

_VIEWS_OWNER: tuple[int, Path, BinaryIO] | None = None
"""Process owning the view directory, the directory, and the open lock that marks it as in use until it exits."""


def cache_directory() -> Path:
    """Directory of the asset cache and of the files leases present.

    The cache index is a SQLite database in write-ahead-log mode, which SQLite does not support on network file
    systems. Set ``XDG_CACHE_HOME`` to a local directory when the home directory is on one.

    Returns:
        ``isaaclab/ovstorage`` in ``$XDG_CACHE_HOME``, ``%LOCALAPPDATA%`` on Windows, or ``~/.cache``.
    """
    parent = os.getenv("XDG_CACHE_HOME") or os.getenv("LOCALAPPDATA") or Path.home() / ".cache"
    return Path(parent).absolute() / "isaaclab" / "ovstorage"


def stat(url: str, connection: tuple[str, Mapping[str, str]]) -> ovstorage.Info:
    """Ask the server for the current revision of a remote asset.

    Args:
        url: Remote asset URL.
        connection: OVStorage backend kind and connection configuration of the server holding the asset.

    Returns:
        The revision metadata the server reports.

    Raises:
        ovstorage.Error: When the server does not report the asset.
        RuntimeError: When the process was forked after OVStorage was first used.
    """
    stack = _stack(connection)
    return _run(stack.stat(url))


def fetch(url: str, connection: tuple[str, Mapping[str, str]]) -> ovstorage.LocalDelegate | bytes:
    """Return a cached copy of the current revision of a remote asset, downloading it when it is not cached.

    Concurrent downloads of the same asset, in this process or in others, wait for the first one.

    Args:
        url: Remote asset URL.
        connection: OVStorage backend kind and connection configuration of the server holding the asset.

    Returns:
        A delegate leasing the cached copy, which the caller closes, or the asset's contents when the server reports
        no strong validator and the asset cannot be cached.

    Raises:
        ovstorage.Error: When the asset cannot be downloaded, for example because the server does not have it.
        RuntimeError: When the process was forked after OVStorage was first used.
    """
    stack = _stack(connection)
    delegate = _cached_copy(stack, url)
    if delegate is not None:
        return delegate
    fill_locks = cache_directory() / "fills"
    fill_locks.mkdir(parents=True, exist_ok=True)
    # a fixed set of lock files: unrelated downloads that share one only wait for each other
    with FileLock(fill_locks / f"{hashlib.sha256(url.encode()).hexdigest()[:2]}.lock"):
        delegate = _cached_copy(stack, url)
        if delegate is not None:
            return delegate
        data, _ = _run(stack.read_bytes(url))
        delegate = _cached_copy(stack, url)
    return data if delegate is None else delegate


def is_cached(url: str, connection: tuple[str, Mapping[str, str]]) -> bool:
    """Return whether the cache can serve a remote asset without downloading it.

    While the server answers, only a copy of its current revision counts; while it cannot be reached, the last
    revision the cache proved does.

    Args:
        url: Remote asset URL.
        connection: OVStorage backend kind and connection configuration of the server holding the asset.

    Returns:
        Whether a cached copy can be served.

    Raises:
        RuntimeError: When the process was forked after OVStorage was first used.
    """
    try:
        delegate = _cached_copy(_stack(connection), url)
    except ovstorage.Error:
        return False
    if delegate is None:
        return False
    delegate.close()
    return True


def leased_source(path: str) -> str:
    """Return the source of a file an open lease of this process presents.

    Args:
        path: Local file path.

    Returns:
        URL or local path of the asset the file presents, or ``""`` when no open lease of this process presents the
        file.
    """
    # the leases a forked process inherits are its parent's, and so may be the lock guarding them
    if _forked_after_init():
        return ""
    with _LOCK:
        return _LEASED_SOURCES.get(os.path.abspath(path), "")


def process_lease() -> AssetLease:
    """Return the lease of files lent until the process or Kit exits.

    Returns:
        The open process lease, registered with :func:`register_process_lease` when it is created.

    Raises:
        RuntimeError: When the process was forked after OVStorage was first used.
    """
    global _PROCESS_LEASE
    _check_process()
    with _LOCK:
        if _PROCESS_LEASE is None:
            _PROCESS_LEASE = AssetLease()
            _PROCESS_LEASES.append(_PROCESS_LEASE)
        return _PROCESS_LEASE


def register_process_lease(lease: AssetLease) -> None:
    """Keep a lease open until the process or Kit exits.

    Args:
        lease: The lease, closed by :func:`close_process_leases`.

    Raises:
        RuntimeError: When the process was forked after OVStorage was first used.
    """
    _check_process()
    with _LOCK:
        _PROCESS_LEASES.append(lease)


def close_process_leases() -> None:
    """Close the leases registered with :func:`register_process_lease`.

    Runs at interpreter exit, and is called by Kit's launcher before Kit exits without running exit handlers. Leases
    lent afterwards are closed by a later call. This process's view directory is removed once no open lease has files
    in it; a directory left by a process that exited without closing its leases is removed by the next process that
    presents files. In a process forked after OVStorage was first used, this does nothing.
    """
    global _PROCESS_LEASE, _VIEWS_OWNER
    if _forked_after_init():
        return
    with _LOCK:
        leases = _PROCESS_LEASES[::-1]
        _PROCESS_LEASES.clear()
        _PROCESS_LEASE = None
    for lease in leases:
        lease.close()
    with _LOCK:
        if _VIEWS_OWNER is None or _VIEWS_OWNER[0] != os.getpid():
            return
        _, root, owner = _VIEWS_OWNER
        with FileLock(root.parent / ".lock"):
            try:
                root.rmdir()
            except OSError:
                return
            owner.close()
            root.with_name(f"{root.name}.lock").unlink(missing_ok=True)
        _VIEWS_OWNER = None


atexit.register(close_process_leases)


class AssetLease(contextlib.ExitStack):
    """Local files of retrieved assets, valid until the lease is closed.

    The lease pins the cached files it presents against eviction. It presents remote files under their original names,
    laid out like their server in a directory of its own, so that relative references between them resolve. A
    presented file shares its storage with the cache: do not modify it, and copy it to change it.

    Closing the lease removes its directory and releases its cached files. A lease is used in the process that created
    it; in a forked child, its methods raise :class:`RuntimeError` and closing it does nothing.

    Example:

    .. code-block:: python

        from isaaclab.utils.assets import lease_file_path

        with lease_file_path(url) as lease:
            data = parse(lease.path)
    """

    def __init__(self) -> None:
        super().__init__()
        self.path = ""
        """Local path of the leased asset, when the lease was created by
        :func:`~isaaclab.utils.assets.lease_file_path`."""
        self._pid = os.getpid()
        self._directory: Path | None = None
        self._presented: dict[str, tuple[str, str]] = {}
        self._presenting = threading.Lock()

    def __exit__(self, *exc_details: Any) -> bool:
        # the files and leases belong to the process the lease was created in
        if self._pid != os.getpid():
            return False
        return super().__exit__(*exc_details)

    @property
    def directory(self) -> Path:
        """Directory of the lease's files, created on first use and removed when the lease closes.

        Raises:
            RuntimeError: When used in a process other than the one that created the lease.
        """
        self._check_owner()
        with self._presenting:
            return self._get_directory()

    def presented(self, source: str) -> str:
        """Return the file the lease presents for a remote file.

        Args:
            source: URL of the remote file.

        Returns:
            Local path of the latest revision of the file the lease presents, or ``""`` when it presents none.

        Raises:
            RuntimeError: When used in a process other than the one that created the lease.
        """
        self._check_owner()
        with self._presenting:
            return self._presented.get(source, ("", ""))[0]

    def present(self, content: ovstorage.LocalDelegate | bytes, relative_path: str, source: str) -> str:
        """Present the contents of a remote file under its original name.

        A delegate's cached copy is linked, and the lease takes over the delegate. Contents are written to a file the
        lease owns. Presenting the cached copy a source already has in this lease closes the delegate and returns the
        earlier file; another revision of the source, or a file whose path is taken, is presented in a directory of its
        own.

        Args:
            content: Delegate leasing the cached copy, or contents the server reported without a strong validator.
            relative_path: Path of the file in the lease's directory, laid out like the server.
            source: URL of the remote file.

        Returns:
            Local path of the presented file.

        Raises:
            RuntimeError: When used in a process other than the one that created the lease.
        """
        self._check_owner()
        cached = content.path if isinstance(content, ovstorage.LocalDelegate) else ""
        with self._presenting:
            presented = self._presented.get(source)
            if presented is not None and cached and presented[1] == cached:
                content.close()
                return presented[0]
            path = self._get_directory() / relative_path
            # never write over a presented file: it may be a link to a cached copy
            if presented is not None or os.path.lexists(path):
                path = self._get_directory() / uuid.uuid4().hex / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cached:
                path.write_bytes(content)
            else:
                self.enter_context(content)
                try:
                    os.link(cached, path)
                except OSError:
                    # hard links need one file system that supports them; a copy lives as long as the lease
                    shutil.copyfile(cached, path)
            self._presented[source] = (str(path), cached)
        self.register(str(path), source)
        return str(path)

    def register(self, path: str, source: str) -> None:
        """Record the source of a file the lease presents, until the lease closes.

        Args:
            path: Local path of a file in the lease's directory.
            source: URL or local path of the asset the file presents.

        Raises:
            RuntimeError: When used in a process other than the one that created the lease.
        """
        self._check_owner()
        path = os.path.abspath(path)
        with _LOCK:
            _LEASED_SOURCES[path] = source
        self.callback(_forget_source, path)

    def _check_owner(self) -> None:
        if self._pid != os.getpid():
            raise RuntimeError(f"This lease belongs to process {self._pid} and cannot be used in a forked process.")

    def _get_directory(self) -> Path:
        if self._directory is None:
            directory = _views_root() / uuid.uuid4().hex
            directory.mkdir()
            self.callback(shutil.rmtree, directory, ignore_errors=True)
            self._directory = directory
        return self._directory


def _forked_after_init() -> bool:
    """Whether this process was forked from the process that started OVStorage."""
    return _INIT_PID is not None and os.getpid() != _INIT_PID


def _check_process() -> None:
    """Fail in a process forked after OVStorage was first used, before inherited locks and handles are touched."""
    if _forked_after_init():
        raise RuntimeError(
            f"OVStorage was started in process {_INIT_PID}, and this process ({os.getpid()}) was forked from it"
            " afterwards, so it cannot access remote assets. Create the process with the 'spawn' or 'forkserver'"
            " start method, or fork it before the first remote asset is accessed."
        )


def _reset_after_fork() -> None:
    """Give a process forked before OVStorage was first used lease state of its own.

    A process forked afterwards keeps the state it inherited: dropping the native handles in it would release the
    parent's leases.
    """
    global _LOCK, _PROCESS_LEASES, _PROCESS_LEASE, _LEASED_SOURCES, _VIEWS_OWNER
    if _INIT_PID is not None:
        return
    _LOCK = threading.Lock()
    _PROCESS_LEASES = []
    _PROCESS_LEASE = None
    _LEASED_SOURCES = {}
    _VIEWS_OWNER = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


@functools.cache
def _owned_loop() -> ovstorage.OwnedLoop:
    """Event loop thread driving every OVStorage stack, started with the first stack."""
    global _INIT_PID
    _INIT_PID = os.getpid()
    return ovstorage.OwnedLoop()


def _run(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run an OVStorage coroutine on the owned event loop and return its result."""
    return asyncio.run_coroutine_threadsafe(coroutine, _owned_loop().loop).result()


def _stack(connection: tuple[str, Mapping[str, str]]) -> ovstorage.LayerBase:
    """Return the cached stack serving a backend connection, building it on first use."""
    _check_process()
    kind, config = connection
    key = (kind, tuple(sorted(config.items())))
    with _LOCK:
        if key not in _STACKS:
            _STACKS[key] = _run(_compose(kind, config).build())
        return _STACKS[key]


def _compose(kind: str, config: Mapping[str, str]) -> ovstorage.Stack:
    """Byte cache over a backend connection, with misses reported instead of materialized."""
    request = ovstorage.ConnectionRequest(kind)
    for key, value in config.items():
        request.add_config(key, ovstorage.ConfigValue.string(value))
    directory = cache_directory()
    cache_config = {
        "cache_root": ovstorage.ConfigValue.string(str(directory / "blobs")),
        "state_root": ovstorage.ConfigValue.string(str(directory / "state")),
        "max_bytes": ovstorage.ConfigValue.int_(_MAX_CACHE_BYTES),
        "warm_delegates": ovstorage.ConfigValue.bool_(True),
        # an asset the reachable server reports as missing is not served from the cache
        "lost_backing_fallback": ovstorage.ConfigValue.bool_(False),
    }
    return (
        ovstorage.Stack(root="cache")
        .with_registry(ovstorage.PluginRegistry([str(ovstorage.bundled_plugins_dir())]))
        .wrapper(ByteCache("cache", "misses", cache_config))
        .wrapper(_CacheMisses(name="misses", layer_type="wrapper", inner="redirects"))
        .wrapper(RedirectFollower("redirects", "origin"))
        .backend(PluginBackend(kind, "origin"))
        .connection("origin", request)
    )


def _cached_copy(stack: ovstorage.LayerBase, url: str) -> ovstorage.LocalDelegate | None:
    """Lease the cached copy the byte cache validates for ``url``, or return ``None`` when it has none."""
    try:
        return _run(stack.materialize(url))
    except ovstorage.UnsupportedError:
        return None


def _views_root() -> Path:
    """This process's view directory, created on first use after removing those of exited processes."""
    global _VIEWS_OWNER
    _check_process()
    pid = os.getpid()
    with _LOCK:
        if _VIEWS_OWNER is not None and _VIEWS_OWNER[0] == pid:
            return _VIEWS_OWNER[1]
        views = cache_directory() / "views"
        views.mkdir(parents=True, exist_ok=True)
        with FileLock(views / ".lock"):
            owner = None
            entries = map(re.compile(r"(\d+)(\.lock)?").fullmatch, os.listdir(views))
            for name in {entry[1] for entry in entries if entry}:
                marker = views / f"{name}.lock"
                try:
                    lock = _lock_file(marker)
                except OSError:
                    continue
                # an unlocked marker belongs to an exited process, even one whose id this process reuses
                shutil.rmtree(views / name, ignore_errors=True)
                if name == str(pid):
                    owner = lock
                    continue
                lock.close()
                marker.unlink(missing_ok=True)
            if owner is None:
                owner = _lock_file(views / f"{pid}.lock")
            (views / str(pid)).mkdir(exist_ok=True)
        _VIEWS_OWNER = (pid, views / str(pid), owner)
        return _VIEWS_OWNER[1]


def _lock_file(path: Path) -> BinaryIO:
    """Lock a file without waiting; the lock lasts until the returned stream closes or the process exits.

    Raises:
        OSError: When another process holds the lock.
    """
    stream = open(path, "a+b")  # noqa: SIM115
    try:
        if os.name == "nt":
            import msvcrt  # noqa: PLC0415

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def _forget_source(path: str) -> None:
    with _LOCK:
        _LEASED_SOURCES.pop(path, None)


class _CacheMisses(ovstorage.LayerBase):
    """Wrapper below the byte cache that reports a materialize miss instead of downloading the asset.

    The byte cache materializes a hit without reaching this layer. A miss is filled with ``read_bytes``, because
    materializing through OVStorage 0.3.0's HTTP backend leaves its staging file behind.
    """

    async def materialize(self, address: str, **kwargs: Any) -> ovstorage.LocalDelegate:
        raise ovstorage.UnsupportedError(f"not cached: {address}")
