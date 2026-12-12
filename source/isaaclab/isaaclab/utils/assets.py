# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module that defines the host-server where assets and resources are stored.

By default, we use the Isaac Sim Nucleus Server for hosting assets and resources. This makes
distribution of the assets easier and makes the repository smaller in size code-wise.

Remote assets are served from a local cache, described in :mod:`isaaclab.utils.asset_cache`. Retrieved
files are lent: :func:`retrieve_file_path` lends them until the process exits, and :func:`lease_file_path`
until the returned lease is closed. Pass a download directory to :func:`retrieve_file_path` to save
independent copies that outlive the process instead.

For more information, please check information on `Omniverse Nucleus`_.

.. _Omniverse Nucleus: https://docs.omniverse.nvidia.com/nucleus/latest/overview/overview.html
"""

import contextlib
import filecmp
import io
import logging
import ntpath
import os
import posixpath
import re
import shutil
import uuid
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal, NotRequired, TypedDict
from urllib.parse import urlparse

import ovstorage
from filelock import FileLock

from ..paths import ISAACLAB_ROOT
from . import asset_cache
from .asset_cache import AssetLease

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
_ISAAC_SIM_ASSET_RELEASE = "6.3"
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

_ASSET_SOURCES: dict[str, tuple[str, str]] = {}
"""Source and download directory of each copy saved in a download directory."""


def get_asset_source(path: str, leased_only: bool = False) -> str:
    """Return the asset a local file retrieved by this process presents.

    :func:`retrieve_file_path` and :func:`lease_file_path` hand out local copies of remote assets and rewritten
    copies of USD layers. A stage built from them records paths that resolve only on this machine, and lent files only
    while their lease is open. An export of the stage can use this to name the source asset instead.

    Args:
        path: Local filesystem path, typically an asset path read from a USD layer.
        leased_only: Whether to consider only files of open leases, which are removed when their lease closes, and not
            copies saved in a download directory. Defaults to False.

    Returns:
        URL or local path of the source asset, or ``""`` when this process did not retrieve the file.
    """
    source = asset_cache.leased_source(path)
    if source or leased_only:
        return source
    return _ASSET_SOURCES.get(os.path.abspath(path), ("", ""))[0]


def unmirror_file_path(path: str) -> str:
    """Maps a locally cached asset copy back to the URL it was downloaded from.

    :func:`retrieve_file_path` hands callers a local copy of a remote asset, so a stage built
    from one records a path that only resolves on the machine holding the cache. An export of
    that stage can use this to name the source asset instead.

    Only copies this process located are known, so a locally authored path is never mistaken
    for a cached copy. A copy saved by an earlier run is still recognised, because retrieval
    walks the whole dependency tree even when every file is already cached.

    Args:
        path: Local filesystem path, typically an asset path read from a USD layer.

    Returns:
        The URL the copy was cached from, or ``""`` when this process did not cache it.
    """
    source = get_asset_source(path)
    return source if _is_remote_path(source) else ""


def check_file_path(path: str) -> Literal[0, 1, 2]:
    """Checks if a file exists on the Nucleus Server or locally.

    A remote file the server reports missing does not exist, even when an earlier version of it is cached or was lent
    earlier in the process; a lent file stays valid until the process exits. While the server cannot be reached, a
    remote file exists when the asset cache holds the last version it proved. The check never downloads the file.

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
    if not _is_remote_path(path):
        return 0
    url = path.replace(os.sep, "/")
    try:
        asset_cache.stat(url, _connection(url))
    except ovstorage.NotFoundError:
        return 0
    except ovstorage.Error:
        return 2 if asset_cache.is_cached(url, _connection(url)) else 0
    return 2


def lease_file_path(path: str) -> AssetLease:
    """Leases the path to a file on the Nucleus Server or locally.

    The file is localized as by :func:`retrieve_file_path`, but the local files are valid only until the returned
    lease is closed, which removes them and releases their cached copies. Do not modify the files; copy one to change
    it. A local file that needs no localization is returned as is.

    Args:
        path: The path to the file, or a path :func:`retrieve_file_path` or :func:`lease_file_path` returned.

    Returns:
        The lease, whose :attr:`~isaaclab.utils.asset_cache.AssetLease.path` is the path to the file on the local
        machine. Close it, or use it as a context manager, once the file has been read.

    Raises:
        FileNotFoundError: When the requested file cannot be resolved or found, including a remote file the server
            reports missing.
        RuntimeError: When a download fails or a resolved USD copy cannot be saved.
    """
    lease = AssetLease()
    try:
        lease.path = _localize(asset_cache.leased_source(path) or path, lambda: lease, None, False)
    except BaseException:
        lease.close()
        raise
    return lease


def retrieve_file_path(path: str, download_dir: str | None = None, force_download: bool = False) -> str:
    """Retrieves the path to a file on the Nucleus Server or locally.

    Remote files are served from the local asset cache, which checks a file against the server and downloads it only
    when it does not hold the server's version. Without a download directory, the returned file is borrowed until the
    process exits: do not modify it, and copy it to change it. Later retrievals in the process reuse the borrowed files
    without asking the server again, even when the server has changed or deleted them since. Use
    :func:`lease_file_path` to release the files earlier. With a download directory, remote files and rewritten USD
    layers are saved there as independent files that outlive the process.

    USD layers are localized in the bound resolver context without modifying authored files or
    raw downloads. Each retrieval resolves dependencies afresh while reusing downloaded files.
    Unresolved references retain their anchors; USD decides which the selected composition requires.
    Asset path expressions stay intact for USD to evaluate during composition.
    MDL modules, UDIM textures, and USDZ contents keep their native loader's dependency handling.
    Localization does not validate composition or rendering readiness.

    Args:
        path: The path to the file, or a path an earlier retrieval returned.
        download_dir: Directory to save remote files and rewritten USD layers in. Defaults to None, in which case the
            files are lent until the process exits, or saved in the directory an earlier retrieval of :paramref:`path`
            saved it in.
        force_download: Whether to check files borrowed earlier in the process against the server again, and to
            overwrite copies already saved in the download directory. Defaults to False, in which case borrowed files
            are reused, and a saved copy that matches the server's version is kept, and used while the server cannot be
            reached.

    Returns:
        The path to the file on the local machine.

    Raises:
        FileNotFoundError: When the requested file cannot be resolved or found, including a remote file the server
            reports missing.
        RuntimeError: When a download fails or a resolved USD copy cannot be saved.
    """
    source, saved_dir = _ASSET_SOURCES.get(os.path.abspath(path), (asset_cache.leased_source(path) or path, None))
    download_dir = os.path.abspath(download_dir) if download_dir else saved_dir
    return _localize(source, asset_cache.process_lease, download_dir, force_download)


def read_file(path: str) -> io.BytesIO:
    """Reads a file from the Nucleus Server or locally.

    A remote file is read from the local asset cache, which downloads it when it does not hold the server's version.

    Args:
        path: The path to the file.

    Raises:
        FileNotFoundError: When the file not found locally or on Nucleus Server.
        RuntimeError: When the remote file cannot be downloaded.

    Returns:
        The content of the file.
    """
    file_status = check_file_path(path)
    if file_status == 1:
        with open(path, "rb") as f:
            return io.BytesIO(f.read())
    if file_status == 0:
        raise FileNotFoundError(f"Unable to find the file: {path}")
    with _fetch(path.replace(os.sep, "/")) as content, open(content.path, "rb") as f:
        return io.BytesIO(f.read())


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


def _connection(url: str) -> tuple[str, dict[str, str]]:
    """OVStorage backend kind and connection configuration of the server holding ``url``."""
    parsed = urlparse(url)
    if parsed.scheme == "omniverse":
        return "nucleus", {"server": parsed.netloc}
    origin = f"{parsed.scheme}://{parsed.netloc}"
    # asset region profiles' object-storage endpoints are fetched through their CDNs: they are faster,
    # and the China endpoint refuses anonymous reads; addresses keep naming the endpoint
    cdn_url = next(
        (profile["cdn_url"] for profile in _STORAGE_PROFILES.values() if profile.get("endpoint") == parsed.netloc),
        f"{origin}/",
    )
    return "http", {"prefix": f"{origin}/", "root_url": cdn_url}


def _mirror_path(url: str) -> str:
    """Path of a local copy of ``url`` relative to the directory holding it, laid out like the server.

    The scheme and host are part of the layout so that two servers exposing the same path (for instance a cloud and
    an on-prem Nucleus) do not share a copy.
    """
    parsed = urlparse(url)
    # ':' (port separator) is not a valid path character on Windows
    netloc = parsed.netloc.replace(":", "_")
    return os.path.join(parsed.scheme, netloc, *posixpath.normpath("/" + parsed.path).lstrip("/").split("/"))


def _localize(path: str, lease: Callable[[], AssetLease], download_dir: str | None, force_download: bool) -> str:
    """Localize a file and the USD dependencies it needs.

    Remote files are presented by ``lease()``, or saved in ``download_dir`` when one is given.
    """
    root = path
    if os.path.splitext(root)[1].lower() in _USD_EXTENSIONS:
        from pxr import Ar, Sdf, UsdShade, UsdUtils  # noqa: PLC0415

        resolver = Ar.GetResolver()
        if not _is_remote_path(root):
            resolved = resolver.Resolve(root)
            if not resolved:
                raise FileNotFoundError(f"Unable to resolve the file: {root}")
            root = str(resolved)
    root = root.replace(os.sep, "/") if _is_remote_path(root) else os.path.abspath(root)
    copy_dir = ""
    localized = {}
    copies = {}

    def copy_path(source: str) -> str:
        # the directory of rewritten copies is chosen only once a layer needs one
        nonlocal copy_dir
        if not copy_dir:
            copy_dir = os.path.join(download_dir or lease().directory, f"isaaclab_usd_{uuid.uuid4().hex}")
        return os.path.join(copy_dir, copies[source])

    def lent(url: str) -> str:
        # a file the lease already lends is used without asking the server again, unless forced
        return lease().presented(url) if download_dir is None and not force_download else ""

    def local_file(source: str) -> str:
        if not _is_remote_path(source):
            if not os.path.isfile(source):
                raise FileNotFoundError(f"Unable to find the file: {source}")
            return source
        if download_dir is None:
            return lent(source) or lease().present(_fetch(source), _mirror_path(source), source)
        return _save(source, download_dir, force_download)

    def available_file(url: str) -> str:
        # the fetch asks the server whether the file exists, so it is not asked beforehand
        try:
            return local_file(url)
        except FileNotFoundError:
            return ""
        except RuntimeError:
            # a file the server cannot be asked about and the cache does not hold stays a reference
            if check_file_path(url):
                raise
            return ""

    def localize(source: str, required: bool = True) -> str:
        if source in localized:
            return copy_path(source) if source in copies else localized[source]
        remote = _is_remote_path(source)
        local_path = local_file(source) if required else available_file(source)
        localized[source] = local_path
        if os.path.splitext(local_path)[1].lower() not in _USD_EXTENSIONS:
            return local_path
        layer = Sdf.Layer.OpenAsAnonymous(local_path)

        # Reserve before descending so shared children and cycles have one destination.
        copies[source] = os.path.join(str(len(localized)), os.path.basename(local_path))
        anchor = Ar.ResolvedPath(local_path)
        changed = False

        def rewrite(ref: str) -> str:
            nonlocal changed
            # Older OpenUSD versions pass unevaluated expressions to the path rewrite callback.
            if not ref or Sdf.VariableExpression.IsExpression(ref):
                return ref
            dependency = _resolve_reference_url(source, ref)
            identifier = ref if _is_remote_path(ref) else resolver.CreateIdentifier(ref, anchor)
            if UsdShade.UdimUtils.IsUdimIdentifier(ref):
                # Keep the pattern on its source, not on a partially populated copy.
                resolved = dependency
                if not _is_remote_path(dependency):
                    resolved = UsdShade.UdimUtils.ResolveUdimPath(ref, Sdf.Layer.FindOrOpen(local_path)) or dependency
            else:
                if not _is_remote_path(dependency):
                    dependency = str(resolver.Resolve(identifier)) or identifier
                if ref.endswith(".mdl"):
                    exists = 2 if _is_remote_path(dependency) and lent(dependency) else check_file_path(dependency)
                    # Keep native module names; anchor explicit paths to the source, not the local copy.
                    resolved = dependency if exists or identifier != ref else identifier
                elif _is_remote_path(dependency):
                    resolved = localize(dependency, required=False) or dependency
                elif check_file_path(dependency):
                    resolved = localize(dependency)
                else:
                    resolved = dependency
            changed |= resolved != (_resolve_reference_url(local_path, ref) if remote else dependency)
            return resolved

        UsdUtils.ModifyAssetPaths(layer, rewrite)
        if not changed:
            del copies[source]
            return local_path
        output = copy_path(source)
        os.makedirs(os.path.dirname(output))
        if not layer.Export(output):
            raise RuntimeError(f"Unable to save resolved USD layer: {output}")
        if download_dir is None:
            lease().register(output, source)
        else:
            _ASSET_SOURCES[os.path.abspath(output)] = (source, download_dir)
        return output

    from ..app.loading_screen import report_activity

    report_activity("Loading assets")
    try:
        return localize(root)
    finally:
        report_activity(None)


def _fetch(url: str) -> ovstorage.LocalDelegate | asset_cache.DownloadedFile:
    """Return a local copy of the server's version of ``url``, which the caller closes.

    Raises:
        FileNotFoundError: When the server does not have the file.
        RuntimeError: When the download fails.
    """
    try:
        return asset_cache.fetch(url, _connection(url))
    except ovstorage.NotFoundError as exc:
        raise FileNotFoundError(f"Unable to find the file: {url}") from exc
    except ovstorage.Error as exc:
        raise RuntimeError(f"Unable to copy file: '{url}' ({exc})") from exc


def _save(url: str, download_dir: str, force_download: bool) -> str:
    """Save an independent copy of ``url`` in ``download_dir``, keeping a saved copy of the server's version.

    Saves of one copy, in this process or in others, take turns, so the copy holds the latest version fetched.

    Raises:
        FileNotFoundError: When the server does not have the file.
        RuntimeError: When the download fails, unless the server cannot be reached and a copy was saved before.
    """
    target = os.path.join(download_dir, _mirror_path(url))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with FileLock(f"{target}.lock"):
        try:
            content = asset_cache.fetch(url, _connection(url))
        except ovstorage.NotFoundError as exc:
            raise FileNotFoundError(f"Unable to find the file: {url}") from exc
        except ovstorage.Error as exc:
            # a saved copy stands in for the server only while the server cannot be reached
            if not os.path.isfile(target) or not _server_unreachable(url):
                raise RuntimeError(f"Unable to copy file: '{url}' ({exc})") from exc
            logger.warning(
                "Asset server did not respond for '%s'. Using the saved copy at '%s', which may be out of date.",
                url,
                target,
            )
        else:
            with content:
                if force_download or not os.path.isfile(target) or not filecmp.cmp(target, content.path, shallow=False):
                    _copy_atomically(content.path, target)
    _ASSET_SOURCES[os.path.abspath(target)] = (url, download_dir)
    return target


def _server_unreachable(url: str) -> bool:
    """Whether the server holding ``url`` cannot be reached at the moment."""
    try:
        asset_cache.stat(url, _connection(url))
    except ovstorage.TransientBucketError:
        return True
    except ovstorage.Error:
        return False
    return False


def _copy_atomically(source: str, target: str) -> None:
    """Replace ``target`` with an independent copy of ``source``, so readers never see a partial file."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    temporary_path = f"{target}.{uuid.uuid4().hex}.partial"
    try:
        shutil.copyfile(source, temporary_path)
        os.replace(temporary_path, target)
    finally:
        with contextlib.suppress(OSError):
            os.remove(temporary_path)
