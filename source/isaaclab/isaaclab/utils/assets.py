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

import atexit
import contextlib
import hashlib
import io
import logging
import ntpath
import os
import posixpath
import re
import shutil
import tempfile
import threading
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict
from urllib.parse import urlparse

import ovstorage
from ovstorage.plugin import PluginBackend
from ovstorage.redirect_follower import RedirectFollower

from ..paths import ISAACLAB_ROOT
from . import _asset_cache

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

_OVSTORAGE_STACKS: dict[tuple[str, Path | None], ovstorage.LayerBase] = {}
"""Built OVStorage stack per URL origin, since each OVStorage connection serves one origin."""


def _ovstorage_stack(url: str, *, cache_bytes: bool = False) -> ovstorage.LayerBase:
    """Return the OVStorage stack serving ``url``'s origin, building it on first use."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    directory = _asset_cache.cache_directory() if cache_bytes else None
    key = (origin, directory)
    with _OVSTORAGE_LOCK:
        if key not in _OVSTORAGE_STACKS:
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
            for name, value in config.items():
                request.add_config(name, ovstorage.ConfigValue.string(value))
            stack = (
                ovstorage.Stack(root="cache" if cache_bytes else "redirects")
                .with_registry(ovstorage.PluginRegistry([str(ovstorage.bundled_plugins_dir())]))
                .wrapper(RedirectFollower("redirects", "origin"))
                .backend(PluginBackend(kind, "origin"))
                .connection("origin", request)
            )
            if directory is not None:
                _asset_cache.wrap_reads(stack, directory)
            _OVSTORAGE_STACKS[key] = _asset_cache.run(stack.build())
        return _OVSTORAGE_STACKS[key]


def _remote_read(url: str, *, force_download: bool = False, lease: bool = False) -> bytes | ovstorage.LocalDelegate:
    """Read a remote file, optionally returning a lease on its cached bytes."""
    url = url.replace(os.sep, "/")
    try:
        stack = _ovstorage_stack(url, cache_bytes=not force_download)
        if lease and not force_download:
            delegate = _asset_cache.cached_delegate(stack, url)
            if delegate is not None:
                return delegate
        data, info = _asset_cache.run(stack.read_bytes(url))
        if lease and not force_download and info.etag_strength == "strong":
            delegate = _asset_cache.cached_delegate(stack, url)
            if delegate is not None:
                return delegate
        return data
    except ovstorage.NotFoundError as exc:
        raise FileNotFoundError(f"Unable to find the file: {url}") from exc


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

_LEASED_SOURCES: dict[str, str] = {}
_SAVED_SOURCES: dict[str, str] = {}


def get_asset_source(path: str, *, leased_only: bool = False) -> str:
    """Return the source of a localized path, or an empty string if its source is unknown.

    Pass leased_only=True to exclude permanent copies saved to an explicit download directory.
    """
    local = os.path.abspath(path)
    source = _LEASED_SOURCES.get(local, "")
    return source if source or leased_only else _SAVED_SOURCES.get(local, "")


def unmirror_file_path(path: str) -> str:
    """Return the URL a local copy was downloaded from, or an empty string."""
    source = get_asset_source(path)
    return source if _is_remote_path(source) else ""


def check_file_path(path: str) -> Literal[0, 1, 2]:
    """Return 1 for local files, 2 for available remote files, or 0 for missing files."""
    if os.path.isfile(path):
        return 1
    if not _is_remote_path(path):
        return 0
    url = path.replace(os.sep, "/")
    try:
        _asset_cache.run(_ovstorage_stack(url).stat(url))
        return 2
    except ovstorage.NotFoundError:
        return 0
    except ovstorage.Error:
        if _asset_cache.cache_directory().is_dir():
            try:
                delegate = _asset_cache.cached_delegate(_ovstorage_stack(url, cache_bytes=True), url)
            except ovstorage.Error:
                return 0
            if delegate is not None:
                with delegate:
                    return 2
        return 0


@contextlib.contextmanager
def lease_file_path(path: str, force_download: bool = False) -> Iterator[str]:
    """Yield a read-only local asset path and retain its USD dependencies until context exit.

    Keep the context open through deferred payload loads or until a subprocess using the path exits.
    Pass force_download=True to fetch fresh bytes from the provider.
    """
    lease = _asset_cache.AssetLease(_LEASED_SOURCES)
    try:
        yield _localize(path, force_download, lease)
    finally:
        lease.close()


def retrieve_file_path(path: str, download_dir: str | None = None, force_download: bool = False) -> str:
    """Retrieve a local path with USD dependencies resolved in the bound resolver context.

    With an explicit download directory the caller owns the saved files. Otherwise the returned
    path is read-only and available until process exit. Use lease_file_path to release it earlier.
    Pass force_download=True to fetch fresh bytes from the provider.
    """
    with contextlib.ExitStack() as lifetime:
        lease = _asset_cache.AssetLease(_LEASED_SOURCES)
        lifetime.callback(lease.close)
        result = _localize(path, force_download, lease, download_dir)
        if lease.active and download_dir is None:
            # A string can be handed to consumers that outlive the call.
            atexit.register(lifetime.pop_all().close)
        return result


def _save_download(root: Path, view: Path, directory: Path, localized: dict[str, str]) -> str:
    """Publish a caller-owned copy while the complete source tree is leased."""
    source = get_asset_source(str(root))
    if root.is_relative_to(view / "raw"):
        url = urlparse(source)
        parts = [url.scheme, url.netloc.replace(":", "_"), *url.path.strip("/").split("/")]
        if url.query or url.fragment or any(part in {"", ".", ".."} or ntpath.basename(part) != part for part in parts):
            parts = [hashlib.sha256(source.encode()).hexdigest(), root.name]
        target = directory.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            copied = shutil.copyfile(root, Path(temporary) / root.name)
            os.replace(copied, target)
        _SAVED_SOURCES[str(target)] = source
        return str(target)

    # Relative references make the numbered tree portable. Publish a complete revision atomically
    # so readers can still load deferred dependencies when a newer revision is downloaded.
    files = sorted(path for path in map(Path, localized.values()) if path.is_relative_to(view))
    revision = hashlib.sha256()
    for path in files:
        revision.update(os.fsencode(path.relative_to(view).as_posix()) + b"\0")
        revision.update(os.fsencode(get_asset_source(str(path))) + b"\0")
        with path.open("rb") as stream:
            revision.update(hashlib.file_digest(stream, "sha256").digest())
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / revision.hexdigest()
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            tree = Path(temporary) / "layers"
            for path in files:
                copy = tree / path.relative_to(view)
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, copy)
            try:
                tree.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    for path in files:
        _SAVED_SOURCES[str(target / path.relative_to(view))] = get_asset_source(str(path))
    return str(target / root.relative_to(view))


def _localize(path: str, force_download: bool, lease: _asset_cache.AssetLease, download_dir: str | None = None) -> str:
    root = get_asset_source(path, leased_only=not force_download) or path
    root_name = urlparse(root).path if _is_remote_path(root) else root
    if os.path.splitext(root_name)[1].lower() in _USD_EXTENSIONS:
        from pxr import Ar, Sdf, UsdShade, UsdUtils  # noqa: PLC0415

        resolver = Ar.GetResolver()
        if not _is_remote_path(root):
            resolved = resolver.Resolve(root)
            if not resolved:
                raise FileNotFoundError(f"Unable to resolve the file: {root}")
            root = str(resolved)
    root = root.replace(os.sep, "/") if _is_remote_path(root) else os.path.abspath(root)
    localized = {}
    copy_dir = str(lease.directory)

    def localize(source: str) -> str:
        if source in localized:
            return localized[source]
        remote = _is_remote_path(source)
        name = ntpath.basename(urlparse(source).path) if remote else os.path.basename(source)
        if remote:
            if name in {"", ".", ".."} or ":" in name:
                raise ValueError(f"Invalid asset filename in {source!r}")
            raw = lease.directory / "raw" / str(len(localized)) / name
            lease.publish(_remote_read(source, force_download=force_download, lease=True), raw, source)
            local_path = str(raw)
        else:
            if not os.path.isfile(source):
                raise FileNotFoundError(f"Unable to find the file: {source}")
            local_path = source

        suffix = os.path.splitext(name)[1].lower()
        localized[source] = local_path
        if suffix not in _USD_EXTENSIONS:
            return local_path

        # Reserve before descending so shared children and cycles have one destination.
        output = os.path.join(copy_dir, str(len(localized)), os.path.basename(local_path))
        localized[source] = output
        layer = Sdf.Layer.OpenAsAnonymous(local_path)
        anchor = Ar.ResolvedPath(local_path)
        changed = False

        def rewrite(ref: str) -> str:
            nonlocal changed
            if not ref:
                return ref
            dependency = _resolve_reference_url(source, ref)
            identifier = ref if _is_remote_path(ref) else resolver.CreateIdentifier(ref, anchor)
            if UsdShade.UdimUtils.IsUdimIdentifier(ref):
                # The native texture loader needs the original tile pattern.
                resolved = dependency
                if not _is_remote_path(dependency):
                    resolved = UsdShade.UdimUtils.ResolveUdimPath(ref, Sdf.Layer.FindOrOpen(local_path)) or dependency
            else:
                if not _is_remote_path(dependency):
                    dependency = str(resolver.Resolve(identifier)) or identifier
                if ref.endswith(".mdl"):
                    # The MDL loader resolves module names. Explicit paths retain their source anchor.
                    resolved = dependency if identifier != ref or check_file_path(dependency) else identifier
                elif _is_remote_path(dependency):
                    # An offline byte-cache hit can compose even when the provider cannot stat it.
                    try:
                        resolved = localize(dependency)
                    except FileNotFoundError:
                        resolved = dependency
                    except ovstorage.TransientBucketError:
                        if check_file_path(dependency):
                            raise
                        resolved = dependency
                elif check_file_path(dependency):
                    resolved = localize(dependency)
                else:
                    resolved = dependency
            changed |= resolved != (_resolve_reference_url(local_path, ref) if remote else dependency)
            if resolved.startswith(copy_dir + os.sep):
                return os.path.relpath(resolved, os.path.dirname(output)).replace(os.sep, "/")
            return resolved

        UsdUtils.ModifyAssetPaths(layer, rewrite)
        if changed:
            staging = Path(output).with_name(".staging-" + name)
            lease.prepare(staging)
            if not layer.Export(str(staging)):
                raise RuntimeError(f"Unable to save resolved USD layer: {output}")
            lease.publish(staging.read_bytes(), Path(output), source)
            staging.unlink()
        else:
            localized[source] = local_path
        return localized[source]

    from ..app.loading_screen import report_activity

    report_activity("Loading assets")
    try:
        result = localize(root)
        if download_dir is not None and Path(result).is_relative_to(lease.directory):
            return _save_download(Path(result), lease.directory, Path(download_dir).absolute(), localized)
        return result
    except ovstorage.Error as exc:
        raise RuntimeError(f"Unable to localize asset '{root}': {exc}") from exc
    finally:
        report_activity(None)


def read_file(path: str) -> io.BytesIO:
    """Reads a file from the Nucleus Server or locally.

    Args:
        path: The path to the file.

    Raises:
        FileNotFoundError: When the file not found locally or on Nucleus Server.

    Returns:
        The content of the file.
    """
    if _is_remote_path(path):
        return io.BytesIO(_remote_read(path))
    with open(path, "rb") as f:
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
