# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module that defines the host-server where assets and resources are stored.

By default, we use the Isaac Sim Nucleus Server for hosting assets and resources. This makes
distribution of the assets easier and makes the repository smaller in size code-wise.

For more information, please check information on `Omniverse Nucleus`_.

.. _Omniverse Nucleus: https://docs.omniverse.nvidia.com/nucleus/latest/overview/overview.html
"""

import asyncio
import atexit
import contextlib
import functools
import io
import json
import logging
import ntpath
import os
import posixpath
import re
import shutil
import tempfile
import threading
import uuid
import warnings
from collections.abc import Coroutine, Iterator, Sequence
from typing import Any, Literal, NotRequired, TypedDict
from urllib.parse import urlparse

import ovstorage
from filelock import FileLock
from ovstorage.plugin import PluginBackend
from ovstorage.redirect_follower import RedirectFollower

from ..paths import ISAACLAB_ROOT

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

# USDZ packages own their internal dependency layout and must not be rewritten.
_USD_EXTENSIONS = {".usd", ".usda", ".usdc"}


_KIT_EXPERIENCE_PATH = str(ISAACLAB_ROOT / "apps" / "isaaclab.python.kit")

# Isaac Sim resolves ``persistent.isaac.asset_root.default``, so it is read first. The
# legacy ``cloud`` setting is only consulted for experience files that predate it.
_KIT_ASSET_ROOT_SETTINGS = ("default", "cloud")


def _parse_kit_asset_root() -> str:
    """Parse the configured Isaac asset root.

    Returns:
        Value of ``persistent.isaac.asset_root.default``, or of the legacy
        ``persistent.isaac.asset_root.cloud``, from ``isaaclab.python.kit``.
    """
    with open(_KIT_EXPERIENCE_PATH) as f:
        lines = f.readlines()
    for setting in _KIT_ASSET_ROOT_SETTINGS:
        pattern = re.compile(rf'\s*persistent\.isaac\.asset_root\.{setting}\s*=\s*"([^"]*)"')
        for line in reversed(lines):  # read from the last line since it's the last setting defined
            m = pattern.match(line)
            if m:
                return m.group(1)
    return ""


_ASSET_REGION_PROFILE_ENV_VAR = "ISAACSIM_ASSET_REGION_PROFILE"
# Update this value when the China mirror moves to a new Isaac Sim asset release.
_ISAAC_SIM_ASSET_RELEASE = "6.2"
_CHINA_ASSET_ENDPOINT = "simready-cn.s3.oss-cn-shanghai.aliyuncs.com"
_US_ASSET_ENDPOINT = "omniverse-content-production.s3-us-west-2.amazonaws.com"
_US_ASSET_ROOT = _parse_kit_asset_root()


class _StorageProfile(TypedDict):
    """Asset root of a named asset region profile, and the CDN serving its object-storage endpoint."""

    asset_root: str
    endpoint: NotRequired[str]
    cdn_url: NotRequired[str]


_STORAGE_PROFILES: dict[str, _StorageProfile] = {
    "us": {
        "endpoint": _US_ASSET_ENDPOINT,
        "cdn_url": "https://dcb18d6mfegct.cloudfront.net/",
        "asset_root": _US_ASSET_ROOT,
    },
    "china": {
        "endpoint": _CHINA_ASSET_ENDPOINT,
        "cdn_url": "https://assets.simready.cn/",
        "asset_root": f"https://{_CHINA_ASSET_ENDPOINT}/Assets/Isaac/{_ISAAC_SIM_ASSET_RELEASE}",
    },
}


def _selected_storage_profile() -> tuple[str, _StorageProfile] | None:
    """Return the asset region profile selected by the environment, if it is known."""
    profile_name = os.getenv(_ASSET_REGION_PROFILE_ENV_VAR)
    if not profile_name:
        return None

    profile = _STORAGE_PROFILES.get(profile_name)
    if profile is None:
        logger.warning("Ignoring %s: no asset region profile named '%s'", _ASSET_REGION_PROFILE_ENV_VAR, profile_name)
        return None
    return profile_name, profile


def configure_asset_region_profile() -> None:
    """Deprecated: Isaac Lab's asset helpers apply the selected asset region profile themselves."""
    warnings.warn(
        "configure_asset_region_profile() is deprecated and has no effect: Isaac Lab's asset helpers apply the"
        " selected asset region profile themselves.",
        DeprecationWarning,
        stacklevel=2,
    )


def configure_storage_profile() -> None:
    """Deprecated: Isaac Lab's asset helpers apply the selected asset region profile themselves."""
    warnings.warn(
        "configure_storage_profile() is deprecated and has no effect: Isaac Lab's asset helpers apply the"
        " selected asset region profile themselves.",
        DeprecationWarning,
        stacklevel=2,
    )


_OVSTORAGE_LOCK = threading.Lock()
"""Guards the lazily built OVStorage stacks."""

_OVSTORAGE_STACKS: dict[str, ovstorage.LayerBase] = {}
"""Built OVStorage stack per URL origin, since each OVStorage connection serves one origin."""


@functools.cache
def _ovstorage_loop() -> ovstorage.OwnedLoop:
    """Event loop thread driving every OVStorage stack, started on first use."""
    return ovstorage.OwnedLoop()


def _ovstorage_run(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run an OVStorage coroutine on its event loop thread and return the result."""
    return asyncio.run_coroutine_threadsafe(coroutine, _ovstorage_loop().loop).result()


def _ovstorage_stack(url: str) -> ovstorage.LayerBase:
    """Return the OVStorage stack serving ``url``'s origin, building it on first use."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    with _OVSTORAGE_LOCK:
        if origin not in _OVSTORAGE_STACKS:
            if parsed.scheme == "omniverse":
                kind, config = "nucleus", {"server": parsed.netloc}
            else:
                # asset region profiles' object-storage endpoints are fetched through their CDNs: they are faster,
                # and the China endpoint refuses anonymous reads; addresses keep naming the endpoint
                cdn_url = next(
                    (p["cdn_url"] for p in _STORAGE_PROFILES.values() if p.get("endpoint") == parsed.netloc),
                    f"{origin}/",
                )
                kind, config = "http", {"prefix": f"{origin}/", "root_url": cdn_url}
            request = ovstorage.ConnectionRequest(kind)
            for key, value in config.items():
                request.add_config(key, ovstorage.ConfigValue.string(value))
            stack = (
                ovstorage.Stack(root="redirects")
                .with_registry(ovstorage.PluginRegistry([str(ovstorage.bundled_plugins_dir())]))
                .wrapper(RedirectFollower("redirects", "origin"))
                .backend(PluginBackend(kind, "origin"))
                .connection("origin", request)
            )
            _OVSTORAGE_STACKS[origin] = _ovstorage_run(stack.build())
        return _OVSTORAGE_STACKS[origin]


def _remote_stat(url: str) -> dict | None:
    """Revision metadata of ``url``, or ``None`` when the server does not report the file."""
    url = url.replace(os.sep, "/")
    try:
        info = _ovstorage_run(_ovstorage_stack(url).stat(url))
    except ovstorage.Error:
        # an unreachable server reads as unreported too, so offline runs keep using their local copies
        return None
    return {
        "hash": info.etag or "",
        "version": info.version or "",
        "size": info.size or 0,
        "modified_time": str(info.mtime_unix_nanos or ""),
    }


async def _materialize(stack: ovstorage.LayerBase, url: str, target: str) -> None:
    """Copy ``url`` to the local file ``target``, releasing OVStorage's lease on its local copy."""
    async with await stack.materialize(url) as delegate:
        shutil.copyfile(delegate.path, target)


def _remote_copy(url: str, target: str) -> None:
    """Download ``url`` to the local file ``target``.

    Raises:
        FileNotFoundError: When the server does not have the file.
        RuntimeError: When the download fails.
    """
    url = url.replace(os.sep, "/")
    try:
        _ovstorage_run(_materialize(_ovstorage_stack(url), url, target))
    except ovstorage.NotFoundError as exc:
        raise FileNotFoundError(f"Unable to find the file: {url}") from exc
    except ovstorage.Error as exc:
        raise RuntimeError(f"Unable to copy file: '{url}' ({exc})") from exc


def _remote_read(url: str) -> bytes:
    """Read the contents of ``url``.

    Raises:
        FileNotFoundError: When the server does not have the file.
    """
    url = url.replace(os.sep, "/")
    try:
        data, _ = _ovstorage_run(_ovstorage_stack(url).read_bytes(url))
    except ovstorage.NotFoundError as exc:
        raise FileNotFoundError(f"Unable to find the file: {url}") from exc
    return data


def _resolve_asset_root() -> str:
    """Resolve the configured Isaac asset root.

    The ``ISAACSIM_ASSET_ROOT`` environment variable follows the public Isaac Sim
    asset-root precedence. When it is unset, the asset root from the asset region profile
    named by ``ISAACSIM_ASSET_REGION_PROFILE`` is used. The kit file remains the fallback
    for kitless use.

    Returns:
        Value of ``ISAACSIM_ASSET_ROOT`` without its trailing separator, or the value
        selected by ``ISAACSIM_ASSET_REGION_PROFILE``, or the value configured in
        ``isaaclab.python.kit``.
    """
    # the value is used exactly as ``isaacsim.storage.native`` uses it, so both sides resolve
    # the same root; only the trailing separator is dropped, for ``/`` and for the documented
    # Windows ``\``
    asset_root = os.getenv("ISAACSIM_ASSET_ROOT")
    if asset_root:
        return asset_root.rstrip("/\\")

    selected_profile = _selected_storage_profile()
    if selected_profile is not None:
        return selected_profile[1]["asset_root"]

    return _parse_kit_asset_root()


NUCLEUS_ASSET_ROOT_DIR: str = _resolve_asset_root()
"""Path to the root directory on the Nucleus Server."""

NVIDIA_NUCLEUS_DIR: str = f"{NUCLEUS_ASSET_ROOT_DIR}/NVIDIA"
"""Path to the root directory on the NVIDIA Nucleus Server."""

ISAAC_NUCLEUS_DIR: str = f"{NUCLEUS_ASSET_ROOT_DIR}/Isaac"
"""Path to the ``Isaac`` directory on the NVIDIA Nucleus Server."""

ISAACLAB_NUCLEUS_DIR: str = f"{ISAAC_NUCLEUS_DIR}/IsaacLab"
"""Path to the ``Isaac/IsaacLab`` directory on the NVIDIA Nucleus Server."""

NEWTON_ASSET_DIR: str = os.environ.get(
    "NEWTON_ASSET_DIR", "https://raw.githubusercontent.com/newton-physics/newton-assets/main"
)
"""URL or local checkout directory of the Newton asset repository; resolve files with :func:`retrieve_file_path`."""

SIMREADY_SEARCH_SERVICE_ENDPOINT: str = "https://search.simready.omniverse.nvidia.com/"
"""Default SimReady USD-Search service endpoint."""

_MIRROR_FINGERPRINT_SUFFIX = ".isaaclab-cache.json"
"""Suffix of the sidecar file recording the remote revision a locally cached asset came from."""

_REMOTE_FINGERPRINTS: dict[str, dict] = {}
"""Successful remote metadata queries, refreshed by forced retrieval."""

_ANNOUNCED_MIRROR_DIRS: set[str] = set()
"""Cache directories already announced, so the banner is logged once per directory."""

_ANNOUNCED_MIRRORS: set[str] = set()
"""URLs already announced, so an asset consulted repeatedly is logged once."""

_ASSET_SOURCES: dict[str, tuple[str, str]] = {}
"""Original source and download directory of each managed copy."""

_COPY_ROOTS: dict[str, tuple[int, str, int | None]] = {}
"""Per download directory, the owning process, folder, and held lock descriptor (``None`` until the folder is
created) of this process's rewritten USD layers."""

_COPY_ROOTS_GUARD = threading.Lock()
"""Serializes creating the folders of rewritten USD layers across threads."""

_COPY_ROOT_LOCK = re.compile(r"isaaclab_usd_[0-9a-f]{32}\.lock")
"""Name of the lock that marks a folder of rewritten USD layers as in use."""


def _copy_root(download_dir: str, create: bool = False) -> str:
    """Folder under ``download_dir`` that holds this process's rewritten USD layers.

    The folder is created on first use with ``create``. Its lock is held for the life of the process, and forked
    children inherit it, so a folder whose lock is free belongs to processes that ended, including ones killed or
    exited without running exit handlers, as Kit's fast shutdown does. Such folders are removed before a new one is
    created. A process removes its own at exit.
    """
    with _COPY_ROOTS_GUARD:
        owner, root, lock = _COPY_ROOTS.get(download_dir, (None, "", None))
        if owner != os.getpid():
            root, lock = os.path.join(download_dir, f"isaaclab_usd_{uuid.uuid4().hex}"), None
        if create and lock is None:
            os.makedirs(download_dir, exist_ok=True)
            for name in os.listdir(download_dir):
                if _COPY_ROOT_LOCK.fullmatch(name):
                    _remove_copy_root(os.path.join(download_dir, name.removesuffix(".lock")))
            lock = _lock(root + ".lock")
            os.makedirs(root)
        _COPY_ROOTS[download_dir] = (os.getpid(), root, lock)
        return root


def _lock(path: str) -> int | None:
    """Take an exclusive lock on ``path``: its descriptor, or ``None`` when another process holds it.

    A raw descriptor rather than a :class:`FileLock`, which unlocks when collected: in a forked child, that would
    release the parent's lock.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.name == "nt":
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _remove_copy_root(root: str, lock: int | None = None) -> None:
    """Remove a folder of rewritten USD layers and its lock, taking the lock unless ``lock`` already holds it.

    A folder whose lock another process holds, or that cannot be opened, e.g. another user's in a shared temporary
    directory, is left alone.
    """
    if lock is None:
        try:
            lock = _lock(root + ".lock")
        except OSError:
            return
        if lock is None:
            return
    shutil.rmtree(root, ignore_errors=True)
    os.close(lock)
    with contextlib.suppress(OSError):
        os.remove(root + ".lock")


@atexit.register
def _remove_own_copy_roots() -> None:
    """Remove the rewritten USD layers of this process at exit; a forked child leaves its parent's alone."""
    for owner, root, lock in _COPY_ROOTS.values():
        if owner == os.getpid() and lock is not None:
            _remove_copy_root(root, lock)


def _mirror_path(url: str, download_dir: str) -> str:
    """Local path a remote ``url`` mirrors to under ``download_dir``, or ``""`` if not a URL.

    The scheme and host are part of the mirror layout so that two servers exposing the same
    path (for instance a cloud and an on-prem Nucleus) do not share a cache entry.
    """
    parsed = urlparse(url.replace(os.sep, "/"))
    if not parsed.scheme or not parsed.path:
        return ""
    # ':' (port separator) is not a valid path character on Windows
    netloc = parsed.netloc.replace(":", "_")
    mirrored = os.path.join(download_dir, parsed.scheme, netloc, *parsed.path.lstrip("/").split("/"))
    # a host is what distinguishes a remote URL from a Windows drive letter, which ``urlparse``
    # also reports as a scheme
    if parsed.netloc:
        _ASSET_SOURCES[os.path.abspath(mirrored)] = (url, download_dir)
    return mirrored


def unmirror_file_path(path: str) -> str:
    """Maps a locally cached asset copy back to the URL it was downloaded from.

    :func:`retrieve_file_path` hands callers a local copy of a remote asset, so a stage built
    from one records a path that only resolves on the machine holding the cache. An export of
    that stage can use this to name the source asset instead.

    Only copies this process located are known, so a locally authored path is never mistaken
    for a cached copy. A copy mirrored by an earlier run is still recognised, because retrieval
    walks the whole dependency tree even when every file is already cached.

    Args:
        path: Local filesystem path, typically an asset path read from a USD layer.

    Returns:
        The URL the copy was cached from, or ``""`` when this process did not cache it.
    """
    source, _ = _ASSET_SOURCES.get(os.path.abspath(path), ("", ""))
    return source if _is_remote_path(source) else ""


def _remote_fingerprint(url: str) -> dict | None:
    """Provider metadata identifying the revision of ``url`` the server currently holds.

    Every reported field is kept, because which ones a provider fills in varies: a Nucleus
    server reporting a content hash and an HTTP host reporting only a size and a modification
    time both yield a usable revision marker.

    Successful queries are reused until forced retrieval. Failed queries are not cached,
    so a missing file or an unreachable server can be retried.

    Args:
        url: Remote asset URL.

    Returns:
        The reported metadata, or ``None`` when the server does not report the file. That
        covers both a missing file and an unreachable server, which are not distinguished here.
    """
    if url not in _REMOTE_FINGERPRINTS:
        fingerprint = _remote_stat(url)
        if fingerprint is None:
            return None
        _REMOTE_FINGERPRINTS[url] = fingerprint
    return _REMOTE_FINGERPRINTS[url]


def _write_mirror_fingerprint(url: str, mirrored: str) -> None:
    """Record the remote revision a freshly cached copy was taken from."""
    fingerprint = _remote_fingerprint(url)
    if fingerprint is None:
        return
    try:
        with open(mirrored + _MIRROR_FINGERPRINT_SUFFIX, "w", encoding="utf-8") as f:
            json.dump(fingerprint, f)
    except OSError as exc:
        # a copy we cannot annotate is simply re-fetched on the next run
        logger.debug("Unable to record the asset cache fingerprint for '%s': %s", url, exc)


def _mirror_is_current(url: str, mirrored: str) -> bool:
    """Whether the locally cached copy of ``url`` still matches what the server holds.

    A copy with no recorded fingerprint counts as outdated, so copies left by earlier Isaac Lab
    versions are re-fetched once and annotated. When the answer cannot be obtained at all --
    an unreachable server, or a provider that reports no metadata -- the copy is used anyway
    and the missing guarantee is logged, so offline runs keep working.
    """
    remote = _remote_fingerprint(url)
    if remote is None:
        logger.warning(
            "Asset server did not respond for '%s'. Using the local copy at '%s', which may be out of date.",
            url,
            mirrored,
        )
        return True
    if not any(remote.values()):
        logger.warning(
            "Asset server reports no revision metadata for '%s'. Using the local copy at '%s' without a"
            " freshness check.",
            url,
            mirrored,
        )
        return True
    try:
        with open(mirrored + _MIRROR_FINGERPRINT_SUFFIX, encoding="utf-8") as f:
            return json.load(f) == remote
    except (OSError, ValueError):
        return False


def _announce_local_asset(url: str, mirrored: str, download_dir: str) -> None:
    """Announce, once per cache directory and once per asset, that a local copy is being used."""
    if download_dir not in _ANNOUNCED_MIRROR_DIRS:
        _ANNOUNCED_MIRROR_DIRS.add(download_dir)
        logger.warning(
            "Serving remote assets from the local cache under '%s'. Each copy is checked against the server"
            " before use; delete the directory to force a full re-download.",
            download_dir,
        )
    if url not in _ANNOUNCED_MIRRORS:
        _ANNOUNCED_MIRRORS.add(url)
        logger.info("Loading local copy of remote asset '%s' from '%s'.", url, mirrored)


def _usable_mirror(url: str, download_dir: str | None = None) -> str:
    """Local copy to serve ``url`` from, or ``""`` when it has to come from the server."""
    download_dir = download_dir or tempfile.gettempdir()
    mirrored = _mirror_path(url, download_dir)
    if not mirrored or not os.path.isfile(mirrored) or not _mirror_is_current(url, mirrored):
        return ""
    _announce_local_asset(url, mirrored, download_dir)
    return mirrored


def _store_mirror(url: str, data: bytes) -> None:
    """Cache a payload that was just read from the server, so later runs can reuse it."""
    mirrored = _mirror_path(url, tempfile.gettempdir())
    if not mirrored:
        return
    try:
        os.makedirs(os.path.dirname(mirrored), exist_ok=True)
        with FileLock(mirrored + ".lock"):
            temporary_path = f"{mirrored}.{uuid.uuid4().hex}.partial"
            try:
                with open(temporary_path, "wb") as f:
                    f.write(data)
                os.replace(temporary_path, mirrored)
            finally:
                with contextlib.suppress(OSError):
                    os.remove(temporary_path)
            _write_mirror_fingerprint(url, mirrored)
    except OSError as exc:
        logger.debug("Unable to cache the asset '%s' locally: %s", url, exc)


def check_file_path(path: str) -> Literal[0, 1, 2]:
    """Checks if a file exists on the Nucleus Server or locally.

    Args:
        path: The path to the file.

    Returns:
        The status of the file. Possible values are listed below.

        * :obj:`0` if the file does not exist
        * :obj:`1` if the file exists locally
        * :obj:`2` if the file exists on the Nucleus Server
    """
    if os.path.isfile(path):
        return 1

    # a locally cached copy that still matches the server answers this without a download
    if _usable_mirror(path):
        return 2

    return 2 if _remote_fingerprint(path) is not None else 0


def retrieve_file_path(path: str, download_dir: str | None = None, force_download: bool = False) -> str:
    """Retrieves the path to a file on the Nucleus Server or locally.

    USD layers are localized in the bound resolver context without modifying authored files or
    raw downloads. Each retrieval resolves dependencies afresh while reusing downloaded files.
    Rewritten layer copies are removed once the process that wrote them ends.
    Unresolved references retain their anchors; USD decides which the selected composition requires.
    MDL modules, UDIM textures, and USDZ contents keep their native loader's dependency handling.
    Localization does not validate composition or rendering readiness.

    Args:
        path: The path to the file.
        download_dir: Download directory. Defaults to the system's temporary directory, or the original
            cache directory when reusing a managed copy.
        force_download: Whether to force download the file from the Nucleus Server. This will overwrite
            the local file if it exists. Defaults to False.

    Returns:
        The path to the file on the local machine.

    Raises:
        FileNotFoundError: When the requested file cannot be resolved or found.
        RuntimeError: When a download fails or a resolved USD copy cannot be saved.
    """
    root, cached_dir = _ASSET_SOURCES.get(os.path.abspath(path), (path, ""))
    download_dir = os.path.abspath(download_dir or cached_dir or tempfile.gettempdir())
    if os.path.splitext(root)[1].lower() in _USD_EXTENSIONS:
        from pxr import Ar, Sdf, UsdShade, UsdUtils  # noqa: PLC0415

        resolver = Ar.GetResolver()
        if not _is_remote_path(root):
            resolved = resolver.Resolve(root)
            if not resolved:
                raise FileNotFoundError(f"Unable to resolve the file: {root}")
            root = str(resolved)
    root = root.replace(os.sep, "/") if _is_remote_path(root) else os.path.abspath(root)
    if force_download:
        _REMOTE_FINGERPRINTS.pop(root, None)
    localized = {}
    retrieval = uuid.uuid4().hex

    def localize(source: str) -> str:
        if source in localized:
            return localized[source]
        remote = _is_remote_path(source)
        # Read detached contents while the download lock protects the raw mirror.
        with _download_file(source, download_dir, force_download) as local_path:
            suffix = os.path.splitext(local_path)[1].lower()
            if suffix in _USD_EXTENSIONS:
                layer = Sdf.Layer.OpenAsAnonymous(local_path)

        localized[source] = local_path
        if suffix not in _USD_EXTENSIONS:
            return local_path

        # Reserve before descending so shared children and cycles have one destination.
        output = os.path.join(_copy_root(download_dir), retrieval, str(len(localized)), os.path.basename(local_path))
        localized[source] = output
        anchor = Ar.ResolvedPath(local_path)
        changed = False

        def rewrite(ref: str) -> str:
            nonlocal changed
            if not ref:
                return ref
            dependency = _resolve_reference_url(source, ref)
            identifier = ref if _is_remote_path(ref) else resolver.CreateIdentifier(ref, anchor)
            if UsdShade.UdimUtils.IsUdimIdentifier(ref):
                # Keep the pattern on its source, not on a partially populated mirror.
                resolved = dependency
                if not _is_remote_path(dependency):
                    resolved = UsdShade.UdimUtils.ResolveUdimPath(ref, Sdf.Layer.FindOrOpen(local_path)) or dependency
            else:
                if not _is_remote_path(dependency):
                    dependency = str(resolver.Resolve(identifier)) or identifier
                if force_download and dependency not in localized:
                    _REMOTE_FINGERPRINTS.pop(dependency, None)
                exists = check_file_path(dependency)
                if ref.endswith(".mdl"):
                    # Keep native module names; anchor explicit paths to the source, not the download mirror.
                    resolved = dependency if exists or identifier != ref else identifier
                elif exists:
                    resolved = localize(dependency)
                else:
                    resolved = dependency
            changed |= resolved != (_resolve_reference_url(local_path, ref) if remote else dependency)
            return resolved

        UsdUtils.ModifyAssetPaths(layer, rewrite)
        if changed:
            _copy_root(download_dir, create=True)
            os.makedirs(os.path.dirname(output))
            if not layer.Export(output):
                raise RuntimeError(f"Unable to save resolved USD layer: {output}")
            _ASSET_SOURCES[output] = (source, download_dir)
        else:
            localized[source] = local_path
        return localized[source]

    from ..app.loading_screen import report_activity

    report_activity("Loading assets")
    try:
        return localize(root)
    finally:
        report_activity(None)


@contextlib.contextmanager
def _download_file(source: str, download_dir: str, force_download: bool) -> Iterator[str]:
    """Yield a local file while holding its remote mirror's download lock."""
    if not _is_remote_path(source):
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Unable to find the file: {source}")
        yield source
        return
    target = _mirror_path(source, download_dir)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with FileLock(target + ".lock"):
        if force_download or not _usable_mirror(source, download_dir):
            temporary_path = f"{target}.{uuid.uuid4().hex}.partial"
            try:
                _remote_copy(source, temporary_path)
                os.replace(temporary_path, target)
                _write_mirror_fingerprint(source, target)
            finally:
                with contextlib.suppress(OSError):
                    os.remove(temporary_path)
        yield target


def read_file(path: str) -> io.BytesIO:
    """Reads a file from the Nucleus Server or locally.

    Args:
        path: The path to the file.

    Raises:
        FileNotFoundError: When the file not found locally or on Nucleus Server.

    Returns:
        The content of the file.
    """
    # check file status
    file_status = check_file_path(path)
    if file_status == 1:
        with open(path, "rb") as f:
            return io.BytesIO(f.read())
    elif file_status == 2:
        # Read the local copy when an earlier run already fetched this revision. Actuator
        # networks and similar payloads are read at every startup, so a remote read re-downloads
        # megabytes that :func:`retrieve_file_path` already cached.
        mirrored = _usable_mirror(path)
        if mirrored:
            with open(mirrored, "rb") as f:
                return io.BytesIO(f.read())

        data = _remote_read(path)
        # cache what was just downloaded, so the next run reads it from disk
        _store_mirror(path, data)
        return io.BytesIO(data)
    else:
        raise FileNotFoundError(f"Unable to find the file: {path}")


def search_simready_usd_paths(
    query: str | None = None,
    size_range: tuple[float, float] | None = None,
    mass_range: tuple[float, float] | None = None,
    features: Sequence[str] = (),
    exclude_features: Sequence[str] = (),
    limit: int = 100,
    service_endpoint: str = SIMREADY_SEARCH_SERVICE_ENDPOINT,
    **params: Any,
) -> list[str]:
    """Search the SimReady USD-Search service and return the matching USD asset paths in service order.

    The arguments are mapped onto the service's ``/search_hybrid`` request; any other request field of the
    service can be passed through :paramref:`params`. SimReady feature tags certify PhysX readiness only;
    validate assets under other physics backends before training on them.

    Args:
        query: Short description of the assets, matched on their names, paths, properties and generated
            descriptions. Defaults to None.
        size_range: Minimum and maximum extent [m] of the asset's bounding box along every axis.
        mass_range: Minimum and maximum mass [kg] authored in the asset's SimReady metadata.
        features: SimReady feature names that every match must have passed (e.g. ``FET003_BASE_PHYSX``).
        exclude_features: SimReady feature names that no match may have passed.
        limit: Maximum number of paths to return. Defaults to 100.
        service_endpoint: Base URL of the service.
        params: Further ``/search_hybrid`` request fields, sent as given.

    Returns:
        Asset paths under :data:`ISAAC_NUCLEUS_DIR`, at most :paramref:`limit` entries.

    Raises:
        requests.HTTPError: If the service rejects the request.
    """
    import requests  # noqa: PLC0415

    feature = "*validation__validated_features__*__{}__passed=~True"
    # the service indexes the whole Isaac asset bucket: search its SimReady folder, so limit counts SimReady assets
    request = {"file_extension_include": "usd*", "search_path": "/Isaac/SimReady/", "limit": limit, **params}
    if query:
        # text search only: in the SimReady folder the image-embedding search ranks unrelated assets first
        request["hybrid_text_query"] = query
    if size_range:
        for axis in "xyz":
            request[f"min_bbox_{axis}"], request[f"max_bbox_{axis}"] = size_range
    if mass_range:
        request["filter_by_properties_numeric"] = "simready_metadata_mass>={},simready_metadata_mass<={}".format(
            *mass_range
        )
    if features:
        request["filter_by_properties"] = ",".join(feature.format(name) for name in features)
    if exclude_features:
        request["exclude_filter_by_properties"] = ",".join(feature.format(name) for name in exclude_features)
    response = requests.post(f"{service_endpoint.rstrip('/')}/search_hybrid", json=request, timeout=60)
    response.raise_for_status()
    # keep the part under SimReady/ and use the configured root
    relative = [hit["source"]["path"].partition("/Isaac/SimReady/")[2] for hit in response.json()["hits"]]
    return [f"{ISAAC_NUCLEUS_DIR}/SimReady/{path}" for path in relative if path]


def _resolve_reference_url(base_url: str, ref: str) -> str:
    """Anchor a reference to its original URL or filesystem layer."""
    ref = ref.strip()
    if not ref:
        return ref

    parsed_ref = urlparse(ref)
    if parsed_ref.scheme:
        return ref

    base = urlparse(base_url)
    if not _is_remote_path(base_url):
        path_module = ntpath if ntpath.splitdrive(base_url)[0] else os.path
        base_dir = path_module.dirname(base_url)
        return path_module.normpath(path_module.join(base_dir, ref))

    base_dir = posixpath.dirname(base.path)
    if ref.startswith("/"):
        new_path = posixpath.normpath(ref)
    else:
        new_path = posixpath.normpath(posixpath.join(base_dir, ref))
    return f"{base.scheme}://{base.netloc}{new_path}"


def _is_remote_path(path: str) -> bool:
    """Return whether a path has a URL scheme rather than a Windows drive letter."""
    return len(urlparse(path).scheme) > 1 and not os.path.isabs(path)
