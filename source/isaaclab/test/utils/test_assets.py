# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import contextlib
import hashlib
import http.server
import importlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests

import isaaclab.utils.asset_cache as asset_cache
import isaaclab.utils.assets as assets_utils

pytestmark = pytest.mark.unit


def test_asset_root_environment_override_takes_precedence(monkeypatch):
    """Test the documented Isaac Sim asset-root environment override."""
    monkeypatch.setenv("ISAACSIM_ASSET_ROOT", "/tmp/isaacsim_assets/Assets/Isaac/X.Y/")
    monkeypatch.setenv("ISAACSIM_ASSET_REGION_PROFILE", "china")
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "/tmp/isaacsim_assets/Assets/Isaac/X.Y"


def test_asset_root_falls_back_to_kit_file(monkeypatch):
    """Test kitless asset-root resolution when the environment override is absent."""
    monkeypatch.delenv("ISAACSIM_ASSET_ROOT", raising=False)
    monkeypatch.delenv("ISAACSIM_ASSET_REGION_PROFILE", raising=False)
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "https://example.com/kit-assets"


def test_us_asset_root_is_parsed_from_kit_file(monkeypatch):
    """Test the US asset region profile initializes its root from the shipped experience."""
    monkeypatch.delenv("ISAACSIM_ASSET_ROOT", raising=False)
    monkeypatch.setenv("ISAACSIM_ASSET_REGION_PROFILE", "us")

    assert assets_utils._resolve_asset_root() == assets_utils._US_ASSET_ROOT


def test_asset_root_ignores_unknown_storage_profile(monkeypatch, caplog):
    """Test an unknown profile warns and falls back to the experience file."""
    monkeypatch.delenv("ISAACSIM_ASSET_ROOT", raising=False)
    monkeypatch.setenv("ISAACSIM_ASSET_REGION_PROFILE", "unknown")
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    with caplog.at_level(logging.WARNING, logger=assets_utils.logger.name):
        assert assets_utils._resolve_asset_root() == "https://example.com/kit-assets"

    assert "no asset region profile named 'unknown'" in caplog.text


def test_asset_root_environment_override_strips_windows_separator(monkeypatch):
    """Test the documented Windows form of the environment override."""
    monkeypatch.setenv("ISAACSIM_ASSET_ROOT", "C:\\assets\\Assets\\Isaac\\X.Y\\")
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "C:\\assets\\Assets\\Isaac\\X.Y"


def test_asset_root_ignores_empty_environment_override(monkeypatch):
    """Test an empty override falls back, matching when ``isaacsim.storage.native`` skips it."""
    monkeypatch.setenv("ISAACSIM_ASSET_ROOT", "")
    monkeypatch.delenv("ISAACSIM_ASSET_REGION_PROFILE", raising=False)
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "https://example.com/kit-assets"


def test_kit_asset_root_prefers_default_setting(tmp_path, monkeypatch):
    """Test the experience-file fallback reads the setting that Isaac Sim resolves."""
    kit_file = tmp_path / "isaaclab.python.kit"
    kit_file.write_text(
        "[settings]\n"
        'persistent.isaac.asset_root.default = "https://example.com/default-assets"\n'
        'persistent.isaac.asset_root.cloud = "https://example.com/cloud-assets"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(assets_utils, "_KIT_EXPERIENCE_PATH", str(kit_file))

    assert assets_utils._parse_kit_asset_root() == "https://example.com/default-assets"


def test_kit_asset_root_falls_back_to_cloud_setting(tmp_path, monkeypatch):
    """Test the experience-file fallback still reads legacy files without a default setting."""
    kit_file = tmp_path / "isaaclab.python.kit"
    kit_file.write_text(
        '[settings]\npersistent.isaac.asset_root.cloud = "https://example.com/cloud-assets"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(assets_utils, "_KIT_EXPERIENCE_PATH", str(kit_file))

    assert assets_utils._parse_kit_asset_root() == "https://example.com/cloud-assets"


def test_exported_asset_root_constants_follow_environment_override(monkeypatch):
    """Test the exported constants, not just the resolver, honor the environment override."""
    try:
        # patch in a nested context so leaving it cannot revert patches owned by other fixtures
        with monkeypatch.context() as patched_env:
            patched_env.setenv("ISAACSIM_ASSET_ROOT", "/tmp/isaacsim_assets/Assets/Isaac/X.Y")
            module = importlib.reload(assets_utils)

            assert module.NUCLEUS_ASSET_ROOT_DIR == "/tmp/isaacsim_assets/Assets/Isaac/X.Y"
            assert module.ISAAC_NUCLEUS_DIR == "/tmp/isaacsim_assets/Assets/Isaac/X.Y/Isaac"
            assert module.ISAACLAB_NUCLEUS_DIR == "/tmp/isaacsim_assets/Assets/Isaac/X.Y/Isaac/IsaacLab"
    finally:
        # the context restored the caller's environment, so a suite run with a real
        # ISAACSIM_ASSET_ROOT keeps resolving to it
        importlib.reload(assets_utils)


def test_exported_asset_root_constants_follow_china_storage_profile(monkeypatch):
    """Test kitless asset constants follow the selected China asset region profile."""
    try:
        with monkeypatch.context() as patched_env:
            patched_env.delenv("ISAACSIM_ASSET_ROOT", raising=False)
            patched_env.setenv("ISAACSIM_ASSET_REGION_PROFILE", "china")
            module = importlib.reload(assets_utils)

            root = "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/Assets/Isaac/6.3"
            assert root == module.NUCLEUS_ASSET_ROOT_DIR
            assert f"{root}/Isaac" == module.ISAAC_NUCLEUS_DIR
            assert f"{root}/Isaac/IsaacLab" == module.ISAACLAB_NUCLEUS_DIR
    finally:
        importlib.reload(assets_utils)


class _AssetServer:
    """Serve a directory over local HTTP with ETags, recording the requests it answers."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.requests: list[tuple[str, str]] = []
        self.validators: dict[str, str] = {}
        """Validator mode of a URL path: ``"weak"`` or ``"none"``; others get a strong ETag."""
        self.failing: set[str] = set()
        """URL paths whose downloads fail with a server error."""
        self._offline = threading.Event()
        self._connections: set[socket.socket] = set()
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def setup(self) -> None:
                super().setup()
                server._connections.add(self.connection)

            def do_HEAD(self) -> None:
                server._respond(self, body=False)

            def do_GET(self) -> None:
                server._respond(self, body=True)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def downloads(self, name: str | None = None) -> int:
        """Number of downloads answered, of the file ``name`` or of all files."""
        return sum(method == "GET" and name in (None, path.lstrip("/")) for method, path in self.requests)

    def stop(self) -> None:
        """Become unreachable, dropping established connections."""
        self._offline.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        for connection in list(self._connections):
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)

    def _respond(self, handler: http.server.BaseHTTPRequestHandler, body: bool) -> None:
        if self._offline.is_set():
            handler.close_connection = True
            return
        path = handler.path.split("?")[0]
        self.requests.append((handler.command, path))
        file = self.directory / path.lstrip("/")
        if not file.is_file():
            handler.send_response(404)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        if body and path in self.failing:
            handler.send_response(500)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        data = file.read_bytes()
        digest = hashlib.sha256(data).hexdigest()[:32]
        handler.send_response(200)
        mode = self.validators.get(path, "strong")
        if mode != "none":
            handler.send_header("ETag", f'"{digest}"' if mode == "strong" else f'W/"{digest}"')
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        if body:
            handler.wfile.write(data)


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    """Isolate the asset cache: an empty cache directory, and no files retrieved by other tests."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(assets_utils, "_ASSET_SOURCES", {})
    yield asset_cache.cache_directory()
    asset_cache._close_process_lease()


@pytest.fixture
def asset_server(tmp_path):
    """Serve the files of a directory over local HTTP with strong ETags."""
    served = tmp_path / "served"
    served.mkdir()
    server = _AssetServer(served)
    yield server
    if not server._offline.is_set():
        server.stop()


def test_check_file_path_nucleus(isolated_cache):
    """Test checking a file path on the Nucleus server."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 2


def test_check_file_path_invalid(isolated_cache):
    """Test checking an invalid file path."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_xyz.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 0


@pytest.mark.parametrize("remote", [False, True], ids=["local", "remote"])
def test_localized_usd_preserves_material_resource_anchors(isolated_cache, asset_server, tmp_path, remote):
    """MDL modules and sparse UDIM tiles retain their source, not a partial local copy."""
    from pxr import Sdf, Usd, UsdShade

    remote_layer = f"{asset_server.url}/Robots/example.usd"
    layer = (
        f'#usda 1.0\n(subLayers = [@{remote_layer}@])\ndef Shader "Material" {{\n'
        " asset info:mdl:sourceAsset = @./material.mdl@\n asset unresolved = @./missing.mdl@\n"
        " asset inputs:file = @texture.<UDIM>.png@\n}\n"
    )
    module = 'mdl 1.7;\nimport ::anno::*;\nexport material example() [[anno::description("wood.png")]] = material();\n'
    payloads = {"scene.usda": layer, "material.mdl": module, "texture.1002.png": "tile", "texture.1004.png": "tile"}
    local = tmp_path / "local"
    local.mkdir()
    for name, data in payloads.items():
        (local / name).write_text(data)
        (asset_server.directory / name).write_text(data)
    (asset_server.directory / "Robots").mkdir()
    (asset_server.directory / "Robots" / "example.usd").write_text('#usda 1.0\ndef Xform "Remote" {}\n')
    assert assets_utils.retrieve_file_path(str(local / "material.mdl")) == str(local / "material.mdl")

    source = f"{asset_server.url}/scene.usda" if remote else str(local / "scene.usda")
    result = assets_utils.retrieve_file_path(source)
    assert result != source
    stage = Usd.Stage.Open(result)
    material = stage.GetPrimAtPath("/Material")
    directory = asset_server.url if remote else str(local)
    assert material.GetAttribute("info:mdl:sourceAsset").Get().path == f"{directory}/material.mdl"
    assert material.GetAttribute("unresolved").Get().path == f"{directory}/missing.mdl"
    assert material.GetAttribute("inputs:file").Get().path == f"{directory}/texture.<UDIM>.png"
    if not remote:
        layer = Sdf.Layer.FindOrOpen(str(local / "scene.usda"))
        tiles = UsdShade.UdimUtils.ResolveUdimTilePaths("texture.<UDIM>.png", layer)
        assert [tile for _, tile in tiles] == ["1002", "1004"]


def test_resolve_reference_url_treats_windows_drive_as_local_path():
    """Resolve a relative dependency beside a local Windows layer instead of constructing a URL."""
    assert assets_utils._resolve_reference_url(r"C:\assets\scene.usda", "robot.usda") == r"C:\assets\robot.usda"


@pytest.mark.parametrize("layout", ["direct", "nested", "remote", "package"])
def test_local_usd_mirrors_remote_sublayer_without_editing_source(isolated_cache, asset_server, tmp_path, layout):
    """Compose local and remote dependency chains without editing the authored layers."""
    from pxr import Sdf, Usd

    remote_layer = f"{asset_server.url}/Robots/example.usd"
    layers = {
        "local.usda": '#usda 1.0\ndef Shader "local" {\n asset info:mdl:sourceAsset = @OmniPBR.mdl@\n}\n',
        "robot.usda": f"#usda 1.0\n(subLayers = [@{remote_layer}@, @local.usda@])\n",
        "scene.usda": "#usda 1.0\n(subLayers = [@robot.usda@])\n",
    }
    local = tmp_path / "local"
    local.mkdir()
    for name, content in layers.items():
        (local / name).write_text(content, encoding="utf-8")
    (asset_server.directory / "Robots").mkdir()
    (asset_server.directory / "Robots" / "example.usd").write_text('#usda 1.0\ndef Xform "cartpole" {}\n')
    (asset_server.directory / "scene.usda").write_text(layers["robot.usda"])
    (asset_server.directory / "local.usda").write_text(layers["local.usda"])
    source = {
        "direct": str(local / "robot.usda"),
        "nested": str(local / "scene.usda"),
        "remote": f"{asset_server.url}/scene.usda",
    }
    if layout == "package":
        package_path = asset_server.directory / "Robots" / "example.usdz"
        package_root = tmp_path / "package.usda"
        package_root.write_text('#usda 1.0\n(subLayers = [@local.usda@])\ndef Xform "cartpole" {}\n')
        with Sdf.ZipFileWriter.CreateNew(str(package_path)) as package:
            package.AddFile(str(package_root), "package.usda")
            package.AddFile(str(local / "local.usda"), "local.usda")
        source[layout] = f"{remote_layer}z"
    resolved_path = assets_utils.retrieve_file_path(source[layout])
    stage = Usd.Stage.Open(resolved_path)
    assert stage.GetPrimAtPath("/cartpole").IsValid()
    assert stage.GetPrimAtPath("/local").IsValid()
    assert stage.GetPrimAtPath("/local").GetAttribute("info:mdl:sourceAsset").Get().path == "OmniPBR.mdl"
    assert {name: (local / name).read_text(encoding="utf-8") for name in layers} == layers
    if layout == "package":
        assert Path(resolved_path).read_bytes() == package_path.read_bytes()
    for path in (resolved_path, source[layout]):
        stage = Usd.Stage.Open(assets_utils.retrieve_file_path(path))
        assert all(stage.GetPrimAtPath("/" + name).IsValid() for name in ("cartpole", "local"))
        assert not stage.GetCompositionErrors()


def test_local_usd_preserves_search_paths_and_relative_sublayers(isolated_cache, asset_server, tmp_path):
    """Resolve in context without requiring an unavailable, unselected variant."""
    from pxr import Ar, Sdf, Usd

    remote_layer = f"{asset_server.url}/Robots/example.usd"
    (asset_server.directory / "Robots").mkdir()
    (asset_server.directory / "Robots" / "example.usd").write_text('#usda 1.0\ndef Xform "remote" {}\n')
    source_dir = tmp_path / "source"
    search_dir = tmp_path / "search"
    source_dir.mkdir()
    search_dir.mkdir()
    source = source_dir / "scene.usda"
    source.write_text("#usda 1.0\n(subLayers = [@robot.usda@, @./child.usda@])\n", encoding="utf-8")
    (source_dir / "child.usda").write_text('#usda 1.0\ndef Xform "child" {}\n')
    layer = Sdf.Layer.FindOrOpen(str(source))
    prim = Sdf.PrimSpec(layer, "Variants", Sdf.SpecifierDef, "Xform")
    variants = Sdf.VariantSetSpec(prim, "model")
    Sdf.VariantSpec(variants, "available")
    missing = Sdf.VariantSpec(variants, "missing")
    missing.primSpec.referenceList.prependedItems = [Sdf.Reference("missing.usda")]
    prim.variantSetNameList.prependedItems = ["model"]
    prim.variantSelections["model"] = "available"
    layer.Save()
    for name in ("first", "second"):
        directory = search_dir / name
        directory.mkdir()
        (directory / "robot.usda").write_text(f'#usda 1.0\n(subLayers = [@{remote_layer}@])\ndef Xform "{name}" {{}}\n')
        context = Ar.ResolverContext(Ar.DefaultResolverContext([str(directory), str(source_dir)]))
        with Ar.ResolverContextBinder(context):
            resolved_path = assets_utils.retrieve_file_path(source.name)
            resolved_stage = Usd.Stage.Open(resolved_path, context)
            assert all(resolved_stage.GetPrimAtPath("/" + prim).IsValid() for prim in (name, "child", "remote"))
            assert not resolved_stage.GetCompositionErrors()

    # Neither the old files nor the resolver context change when nearer files become available.
    (source_dir / "robot.usda").write_text('#usda 1.0\ndef Xform "nearer" {}\n')
    (source_dir / "missing.usda").write_text('#usda 1.0\n(defaultPrim = "Root")\ndef Xform "Root" {\n int found = 1\n}')
    with Ar.ResolverContextBinder(context):
        resolved_stage = Usd.Stage.Open(assets_utils.retrieve_file_path(resolved_path), context)
        assert resolved_stage.GetPrimAtPath("/nearer").IsValid()
        variant = resolved_stage.GetPrimAtPath("/Variants")
        variant.GetVariantSet("model").SetVariantSelection("missing")
        assert variant.GetAttribute("found").Get() == 1
        assert not resolved_stage.GetCompositionErrors()


def test_a_local_usd_that_needs_no_copy_is_returned_without_a_usable_cache(isolated_cache, tmp_path, monkeypatch):
    """A local USD whose dependencies are all local is returned in place, even where the cache cannot be created."""
    (tmp_path / "not_a_directory").write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "not_a_directory" / "cache"))
    (tmp_path / "base.usda").write_text('#usda 1.0\ndef Xform "Base" {}\n')
    scene = tmp_path / "scene.usda"
    scene.write_text("#usda 1.0\n(subLayers = [@./base.usda@])\n")

    assert assets_utils.retrieve_file_path(str(scene)) == str(scene)
    with assets_utils.lease_file_path(str(scene)) as lease:
        assert lease.path == str(scene)


@pytest.mark.parametrize("failure", ["transfer", "missing"])
def test_retrieve_file_path_retries_incomplete_tree(isolated_cache, asset_server, failure):
    """A failed download raises, a missing dependency keeps its anchor, and a later retrieval completes the tree."""
    from pxr import Usd

    (asset_server.directory / "robot.usda").write_text("#usda 1.0\n(subLayers = [@child.usda@])\n")
    child = asset_server.directory / "child.usda"
    if failure == "transfer":
        child.write_text('#usda 1.0\ndef Xform "child" {}\n')
        asset_server.failing.add("/child.usda")
        with pytest.raises(RuntimeError):
            assets_utils.retrieve_file_path(f"{asset_server.url}/robot.usda")
        asset_server.failing.clear()
    else:
        assert not Usd.Stage.Open(assets_utils.retrieve_file_path(f"{asset_server.url}/robot.usda")).GetPrimAtPath(
            "/child"
        )
        child.write_text('#usda 1.0\ndef Xform "child" {}\n')

    stage = Usd.Stage.Open(assets_utils.retrieve_file_path(f"{asset_server.url}/robot.usda"))
    assert stage.GetPrimAtPath("/child").IsValid()


def test_http_assets_are_retrieved(isolated_cache, asset_server):
    """Test HTTP assets and their USD dependencies are downloaded and read, and missing ones reported."""
    from pxr import Usd

    served, root = asset_server.directory, asset_server.url
    (served / "robot.usda").write_text('#usda 1.0\n(subLayers = [@./base.usda@])\ndef Xform "Robot" {}\n')
    (served / "base.usda").write_text('#usda 1.0\ndef Xform "Base" {}\n')
    (served / "actuator.pt").write_bytes(b"network weights")

    assert assets_utils.check_file_path(f"{root}/robot.usda") == 2
    stage = Usd.Stage.Open(assets_utils.retrieve_file_path(f"{root}/robot.usda"))
    assert stage.GetPrimAtPath("/Robot").IsValid()
    assert stage.GetPrimAtPath("/Base").IsValid()
    assert assets_utils.read_file(f"{root}/actuator.pt").read() == b"network weights"
    # a missing asset is reported as absent rather than as a download failure
    assert assets_utils.check_file_path(f"{root}/missing.usda") == 0
    with pytest.raises(FileNotFoundError):
        assets_utils.retrieve_file_path(f"{root}/missing.usda")


def test_localized_usd_preserves_conditional_sublayer(isolated_cache, asset_server):
    """Keep a disabled sublayer expression evaluable when localizing a remote USD."""
    from pxr import Sdf, Usd

    served, root = asset_server.directory, asset_server.url
    expression = '`if(${ROS}, "./Payloads/Ros/ros.usd")`'
    layer = Sdf.Layer.CreateNew(str(served / "robot.usda"))
    layer.expressionVariables = {"ROS": False}
    layer.subLayerPaths = ["./base.usda", expression]
    layer.Save()
    (served / "base.usda").write_text('#usda 1.0\ndef Xform "Base" {}\n', encoding="utf-8")

    localized = assets_utils.retrieve_file_path(f"{root}/robot.usda")
    stage = Usd.Stage.Open(localized)
    assert not stage.GetCompositionErrors()
    assert stage.GetPrimAtPath("/Base").IsValid()
    assert expression in stage.GetRootLayer().subLayerPaths


@pytest.mark.parametrize("validator", ["strong", "weak", "none"])
def test_retrievals_are_checked_against_the_server(isolated_cache, asset_server, tmp_path, monkeypatch, validator):
    """Checked files are reused while the server holds them; others are downloaded again. No staging file is left."""
    spool = tmp_path / "spool"
    spool.mkdir()
    # OVStorage stages downloads in the system temporary directory
    monkeypatch.setenv("TMPDIR", str(spool))
    asset_server.validators["/robot.urdf"] = validator
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    url = f"{asset_server.url}/robot.urdf"

    first = assets_utils.retrieve_file_path(url)
    assert Path(first).name == "robot.urdf" and Path(first).read_text() == "<robot/>"
    (asset_server.directory / "robot.urdf").write_text('<robot name="changed"/>')
    # a file lent earlier in the process keeps its path, so USD and other consumers share one copy
    requests_before = len(asset_server.requests)
    assert assets_utils.retrieve_file_path(url) == first
    assert len(asset_server.requests) == requests_before

    changed = assets_utils.retrieve_file_path(url, force_download=True)
    assert Path(changed).read_text() == '<robot name="changed"/>'
    # a file lent earlier keeps its contents until the process exits
    assert Path(first).read_text() == "<robot/>"
    with assets_utils.lease_file_path(url) as lease:
        assert Path(lease.path).read_text() == '<robot name="changed"/>'
    assert assets_utils.read_file(url).read() == b'<robot name="changed"/>'
    assert asset_server.downloads("robot.urdf") == (2 if validator == "strong" else 4)
    assert list(spool.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="reads the peak resident set size of a Linux process")
def test_downloads_stream_to_disk(isolated_cache, asset_server):
    """Retrieving an uncached file does not hold it in memory."""
    size = 256 << 20
    (asset_server.directory / "policy.pt").write_bytes(os.urandom(size))
    # VmHWM is the peak of this process's own memory; ru_maxrss would include this test process's peak
    script = (
        "import sys\n"
        "import isaaclab.utils.assets as assets_utils\n"
        "def peak():\n"
        "    return next(int(line.split()[1]) for line in open('/proc/self/status') if line.startswith('VmHWM:'))\n"
        # build the stacks before measuring
        "assets_utils.check_file_path(sys.argv[1])\n"
        "before = peak()\n"
        "assets_utils.retrieve_file_path(sys.argv[1])\n"
        "print(peak() - before)\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script, f"{asset_server.url}/policy.pt"],
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ,
    )
    peak_growth = int(result.stdout.splitlines()[-1]) * 1024
    assert peak_growth < size / 2, f"peak resident set size grew by {peak_growth >> 20} MiB"


def test_a_file_the_server_deleted_is_not_served(isolated_cache, asset_server):
    """A remote file the reachable server reports missing is missing, though an earlier version is cached."""
    (asset_server.directory / "policy.pt").write_bytes(b"weights")
    url = f"{asset_server.url}/policy.pt"
    assets_utils.read_file(url)
    (asset_server.directory / "policy.pt").unlink()

    assert assets_utils.check_file_path(url) == 0
    for retrieve in (assets_utils.retrieve_file_path, assets_utils.lease_file_path, assets_utils.read_file):
        with pytest.raises(FileNotFoundError):
            retrieve(url)


def test_cached_files_stay_available_while_the_server_is_unreachable(isolated_cache, asset_server, tmp_path):
    """While the server cannot be reached, cached files are served and others are missing; checks never download.
    A cached USD tree keeps the remote reference of a dependency the cache does not hold."""
    from pxr import Usd

    (asset_server.directory / "warm.usda").write_text('#usda 1.0\ndef Xform "Warm" {}\n')
    (asset_server.directory / "cold.usda").write_text('#usda 1.0\ndef Xform "Cold" {}\n')
    (asset_server.directory / "scene.usda").write_text("#usda 1.0\n(subLayers = [@./warm.usda@, @./later.usda@])\n")
    warm, cold, scene = (f"{asset_server.url}/{name}.usda" for name in ("warm", "cold", "scene"))
    assets_utils.retrieve_file_path(scene)
    assert assets_utils.check_file_path(cold) == 2
    assert asset_server.downloads("cold.usda") == 0
    # another server exposing the same path does not share the cached copy
    other = _AssetServer(tmp_path)
    other.stop()

    asset_server.stop()
    assert assets_utils.check_file_path(warm) == 2
    assert Path(assets_utils.retrieve_file_path(warm)).read_text().endswith('"Warm" {}\n')
    assert assets_utils.read_file(warm).read().endswith(b'"Warm" {}\n')
    assert assets_utils.check_file_path(cold) == 0
    assert assets_utils.check_file_path(f"{other.url}/warm.usda") == 0
    with pytest.raises(RuntimeError):
        assets_utils.retrieve_file_path(cold)
    with assets_utils.lease_file_path(scene) as lease:
        stage = Usd.Stage.Open(lease.path)
        assert stage.GetPrimAtPath("/Warm").IsValid()
        assert stage.GetRootLayer().subLayerPaths[1] == f"{asset_server.url}/later.usda"


def test_concurrent_retrievals_download_a_file_once(isolated_cache, asset_server):
    """Concurrent retrievals of an uncached file share one download and one local file."""
    (asset_server.directory / "scene.usd").write_bytes(b"#usda 1.0\n")
    start = threading.Barrier(2)

    def retrieve(_) -> str:
        start.wait()
        return assets_utils.retrieve_file_path(f"{asset_server.url}/scene.usd")

    with ThreadPoolExecutor(max_workers=2) as executor:
        retrieved = list(executor.map(retrieve, range(2)))

    assert retrieved[0] == retrieved[1]
    assert asset_server.downloads("scene.usd") == 1


def test_lent_files_live_until_their_lease_closes(isolated_cache, asset_server):
    """A lease keeps its files and their sources until it closes; the cached copies remain for later retrievals."""
    from pxr import Usd

    (asset_server.directory / "robot.usda").write_text(
        '#usda 1.0\n(subLayers = [@./base.usda@])\ndef Xform "Robot" {}\n'
    )
    (asset_server.directory / "base.usda").write_text('#usda 1.0\ndef Xform "Base" {}\n')
    url = f"{asset_server.url}/robot.usda"

    with assets_utils.lease_file_path(url) as lease:
        assert Usd.Stage.Open(lease.path).GetPrimAtPath("/Base").IsValid()
        assert assets_utils.get_asset_source(lease.path, leased_only=True) == url
        assert assets_utils.unmirror_file_path(lease.path) == url
        files = [path for path in lease.directory.rglob("*") if path.is_file()]
    assert files and not any(path.exists() for path in files)
    assert assets_utils.get_asset_source(lease.path) == ""

    with assets_utils.lease_file_path(url):
        pass
    assert asset_server.downloads() == 2


def test_open_leases_keep_their_files_in_the_cache(isolated_cache, asset_server, monkeypatch):
    """Leases hold the cached copies of their files, not only links to them: until a lease closes, the cache keeps its
    files whatever else it stores, and other lookups read them without downloading them again."""
    monkeypatch.setattr(asset_cache, "_MAX_CACHE_BYTES", 3000)
    (asset_server.directory / "policy.pt").write_bytes(b"weights")
    (asset_server.directory / "robot.usda").write_text("#usda 1.0\n(subLayers = [@./base.usda@])\n")
    (asset_server.directory / "base.usda").write_text("#usda 1.0\n")
    fillers = []

    def read(name: str) -> None:
        assets_utils.read_file(f"{asset_server.url}/{name}")

    def fill_cache() -> None:
        # more distinct 1000-byte files than the cache keeps besides the files of open leases
        for _ in range(4):
            fillers.append(f"filler{len(fillers)}")
            (asset_server.directory / fillers[-1]).write_bytes(bytes([len(fillers)]) * 1000)
            read(fillers[-1])

    assets_utils.retrieve_file_path(f"{asset_server.url}/policy.pt")
    # borrowing the cached copy again releases the duplicate delegate, not the one holding the copy
    assets_utils.retrieve_file_path(f"{asset_server.url}/policy.pt", force_download=True)
    lease = assets_utils.lease_file_path(f"{asset_server.url}/robot.usda")
    fill_cache()
    for name in ("policy.pt", "robot.usda", "base.usda"):
        read(name)
    assert [asset_server.downloads(name) for name in ("policy.pt", "robot.usda", "base.usda")] == [1, 1, 1]

    lease.close()
    fill_cache()
    read("base.usda")
    read("policy.pt")
    assert asset_server.downloads("base.usda") == 2 and asset_server.downloads("policy.pt") == 1

    asset_cache._close_process_lease()
    fill_cache()
    read("policy.pt")
    assert asset_server.downloads("policy.pt") == 2


def test_presenting_a_file_never_writes_over_a_cached_copy(isolated_cache, asset_server):
    """Sources that share a local path, such as URLs differing in their query, are presented side by side."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    (asset_server.directory / "other.urdf").write_text('<robot name="other"/>')
    asset_server.validators["/other.urdf"] = "weak"
    url = f"{asset_server.url}/robot.urdf"
    connection = ("http", {"prefix": f"{asset_server.url}/", "root_url": f"{asset_server.url}/"})

    with asset_cache.AssetLease() as lease:
        cached = lease.present(asset_cache.fetch(url, connection), "robot.urdf", url)
        download = asset_cache.fetch(f"{asset_server.url}/other.urdf", connection)
        other = lease.present(download, "robot.urdf", f"{url}?revision=2")
        assert other != cached and Path(other).read_text() == '<robot name="other"/>'
        assert Path(cached).read_text() == "<robot/>"
        # the download the cache does not keep is removed once presented
        assert not Path(download.path).exists()


def test_a_file_that_cannot_be_presented_is_released(isolated_cache, asset_server, tmp_path, monkeypatch):
    """A download the lease fails to present does not stay behind."""
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setenv("TMPDIR", str(spool))
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    asset_server.validators["/robot.urdf"] = "weak"
    url = f"{asset_server.url}/robot.urdf"
    connection = ("http", {"prefix": f"{asset_server.url}/", "root_url": f"{asset_server.url}/"})

    with asset_cache.AssetLease() as lease:
        lease.present(asset_cache.fetch(url, connection), "robot.urdf", url)
        # the presented file takes the place of the directory the second file needs
        with pytest.raises(OSError):
            lease.present(asset_cache.fetch(url, connection), "robot.urdf/inner.urdf", f"{url}?inner")
        assert list(spool.iterdir()) == []


def test_download_dir_copies_are_independent_and_kept_while_current(isolated_cache, asset_server, tmp_path, caplog):
    """Copies saved in a download directory are the caller's own files, refreshed only when the server's differs."""
    (asset_server.directory / "policy.pt").write_bytes(b"weights v1")
    url = f"{asset_server.url}/policy.pt"
    download_dir = tmp_path / "downloads"

    saved = assets_utils.retrieve_file_path(url, str(download_dir))
    assert Path(saved).is_relative_to(download_dir) and Path(saved).read_bytes() == b"weights v1"
    # an independent file: writing it changes neither the cache nor files lent from it
    assert Path(saved).stat().st_nlink == 1
    assert assets_utils.get_asset_source(saved) == url and assets_utils.get_asset_source(saved, leased_only=True) == ""
    inode = Path(saved).stat().st_ino
    assert assets_utils.retrieve_file_path(url, str(download_dir)) == saved
    # a saved path passed back stays in its download directory
    assert assets_utils.retrieve_file_path(saved) == saved
    assert Path(saved).stat().st_ino == inode
    assert assets_utils.retrieve_file_path(saved, force_download=True) == saved
    assert Path(saved).read_bytes() == b"weights v1"

    (asset_server.directory / "policy.pt").write_bytes(b"weights v2")
    assert Path(assets_utils.retrieve_file_path(saved)).read_bytes() == b"weights v2"
    assert asset_server.downloads("policy.pt") == 2

    # a download that fails while the server answers is an error, not a reason to keep the saved copy
    (asset_server.directory / "policy.pt").write_bytes(b"weights v3")
    asset_server.failing.add("/policy.pt")
    with pytest.raises(RuntimeError):
        assets_utils.retrieve_file_path(saved)
    asset_server.failing.clear()

    # a saved copy the cache cannot serve is used while the server cannot be reached
    asset_server.validators["/config.yaml"] = "weak"
    (asset_server.directory / "config.yaml").write_text("gains: 1")
    config = assets_utils.retrieve_file_path(f"{asset_server.url}/config.yaml", str(download_dir))
    asset_server.stop()
    assert Path(assets_utils.retrieve_file_path(url, str(download_dir))).read_bytes() == b"weights v2"
    with caplog.at_level(logging.WARNING, logger=assets_utils.logger.name):
        assert assets_utils.retrieve_file_path(config) == config
    assert "may be out of date" in caplog.text


def test_rewritten_usd_layers_outlive_the_process_only_in_a_given_download_dir(isolated_cache, asset_server, tmp_path):
    """Test rewritten USD layers and their re-retrievals outlive exit only when a download directory was given."""
    from pxr import Usd

    (asset_server.directory / "base.usda").write_text('#usda 1.0\ndef Xform "Scene" {\n def Xform "Base" {}\n}\n')
    scene = tmp_path / "scene.usda"
    scene.write_text(
        f'#usda 1.0\n(defaultPrim = "Scene"\n subLayers = [@{asset_server.url}/base.usda@])\ndef Xform "Scene" {{}}\n',
        encoding="utf-8",
    )
    export_path = tmp_path / "export.usda"
    script = (
        "import json, sys\n"
        "from types import SimpleNamespace\n"
        "from pxr import Usd\n"
        "import isaaclab.utils.assets as assets_utils\n"
        "from isaaclab.sim.usd_export.base_usd_exporter import BaseUsdExporter\n"
        "from isaaclab.sim.utils.prims import add_usd_reference\n"
        "class Exporter(BaseUsdExporter):\n"
        "    compute_diff = staticmethod(lambda _: [])\n"
        "    _reduce_stage_to_environment = staticmethod(lambda _: None)\n"
        "lent = assets_utils.retrieve_file_path(sys.argv[1])\n"
        "reused_lent = assets_utils.retrieve_file_path(lent)\n"
        "kept = assets_utils.retrieve_file_path(sys.argv[1], sys.argv[2])\n"
        "stage = Usd.Stage.CreateInMemory()\n"
        "stage.SetDefaultPrim(stage.DefinePrim('/World', 'Xform'))\n"
        "add_usd_reference('/World/Scene', kept, stage=stage)\n"
        "reused_kept = stage.GetRootLayer().GetPrimAtPath('/World/Scene').referenceList.prependedItems[0].assetPath\n"
        "add_usd_reference('/World/Lent', lent, stage=stage)\n"
        "mock_scene = SimpleNamespace(\n"
        "    stage=stage, num_envs=1, env_ns='/World/envs', env_prim_paths=['/World/envs/env_0'],\n"
        "    articulations={}, rigid_objects={}, rigid_object_collections={},\n"
        "    deformable_objects={}, cable_objects={},\n"
        "    sim=SimpleNamespace(get_physics_step_count=lambda: 0, get_gravity=lambda: (0.0, 0.0, -9.81)),\n"
        "    cfg=SimpleNamespace(replicate_physics=False),\n"
        ")\n"
        "Exporter(mock_scene).export(sys.argv[3])\n"
        "print(json.dumps([lent, reused_lent, kept, reused_kept]))\n"
    )
    lent, reused_lent, kept, reused_kept = json.loads(
        subprocess.run(
            [sys.executable, "-c", script, str(scene), str(tmp_path / "kept"), str(export_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            env=os.environ,
        ).stdout.splitlines()[-1]
    )
    for path in (lent, reused_lent):
        assert Path(path).is_relative_to(isolated_cache) and not Path(path).exists()
    for path in (kept, reused_kept):
        assert path.startswith(str(tmp_path / "kept")) and Path(path).is_file()
    exported = Usd.Stage.Open(str(export_path))
    assert exported.GetPrimAtPath("/World/Scene/Base").IsValid()
    # the lent layer, removed with the process, is exported as the layer it was made from
    references = exported.GetRootLayer().GetPrimAtPath("/World/Lent").referenceList.prependedItems
    assert [reference.assetPath for reference in references] == [str(scene)]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_process_forked_after_first_use_neither_accesses_nor_releases_assets(isolated_cache, asset_server):
    """A child forked after remote assets were accessed fails instead of hanging, even on a lock another thread held
    during the fork, and leaves the parent's files."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    lent = assets_utils.retrieve_file_path(f"{asset_server.url}/robot.urdf")
    held, release = threading.Event(), threading.Event()

    def hold_the_cache_lock():
        with asset_cache._LOCK:
            held.set()
            release.wait()

    threading.Thread(target=hold_the_cache_lock, daemon=True).start()
    held.wait()
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            assets_utils.retrieve_file_path(f"{asset_server.url}/robot.urdf")
            outcome = b"retrieved"
        except RuntimeError:
            outcome = b"refused"
        asset_cache._close_process_lease()
        os.write(write, outcome)
        os._exit(0)
    release.set()
    os.close(write)
    deadline = time.monotonic() + 30
    while os.waitpid(pid, os.WNOHANG) == (0, 0):
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("the forked process hung")
        time.sleep(0.05)
    with os.fdopen(read, "rb") as child:
        assert child.read() == b"refused"
    assert Path(lent).read_text() == "<robot/>"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_a_process_forked_before_first_use_lends_files_of_its_own(isolated_cache, asset_server):
    """A child forked before remote assets were accessed keeps the files it retrieves when the parent cleans up."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "import isaaclab.utils.assets as assets_utils\n"
        "from isaaclab.utils import asset_cache\n"
        "asset_cache.process_lease().directory\n"
        "path_read, path_write = os.pipe()\n"
        "go_read, go_write = os.pipe()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    path = assets_utils.retrieve_file_path(sys.argv[1])\n"
        "    os.write(path_write, path.encode())\n"
        "    os.read(go_read, 1)\n"
        "    os._exit(0 if Path(path).read_text() == '<robot/>' else 1)\n"
        "os.close(path_write)\n"
        "os.read(path_read, 4096)\n"
        "asset_cache._close_process_lease()\n"
        "os.write(go_write, b'.')\n"
        "print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script, f"{asset_server.url}/robot.urdf"],
        capture_output=True,
        text=True,
        timeout=60,
        env=os.environ,
    )
    assert result.stdout.splitlines()[-1] == "0", result.stderr


def test_files_of_a_process_that_exited_without_cleanup_are_removed_by_the_next(isolated_cache, asset_server):
    """Files a killed process lent are removed by the next process presenting files, sparing live processes'."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    url = f"{asset_server.url}/robot.urdf"
    alive = assets_utils.retrieve_file_path(url)
    script = (
        "import os, sys\nimport isaaclab.utils.assets as assets_utils\n"
        "print(assets_utils.retrieve_file_path(sys.argv[1]), flush=True)\nos._exit(0)\n"
    )
    killed = subprocess.run(
        [sys.executable, "-c", script, url], check=True, capture_output=True, text=True, timeout=60, env=os.environ
    ).stdout.splitlines()[-1]
    assert Path(killed).exists()

    subprocess.run(
        [sys.executable, "-c", script.replace("os._exit(0)", ""), url], check=True, timeout=60, env=os.environ
    )
    assert not Path(killed).exists()
    assert Path(alive).read_text() == "<robot/>"


def test_region_profile_reads_through_its_cdn(isolated_cache, asset_server, monkeypatch):
    """Test an asset region profile's object-storage endpoint is read through its CDN, selected or not."""
    (asset_server.directory / "Assets").mkdir()
    (asset_server.directory / "Assets" / "robot.usda").write_text('#usda 1.0\ndef Xform "Robot" {}\n')
    profile = {
        "asset_root": "https://bucket.invalid/Assets",
        "endpoint": "bucket.invalid",
        "cdn_url": f"{asset_server.url}/",
    }
    monkeypatch.setitem(assets_utils._STORAGE_PROFILES, "test", profile)

    assert assets_utils.read_file("https://bucket.invalid/Assets/robot.usda").read().startswith(b"#usda 1.0")


@pytest.mark.parametrize(
    "path",
    [
        "/home/user/assets/example.usd",
        "Materials/dex_cube_mod.png",
        "OmniPBR.mdl",
        "",
        # an ordinary local layout is not read as a cache layout because of a directory name;
        # ``Omniverse`` is where Omniverse puts user projects by default
        "C:/Users/user/Omniverse/MyProject/scene.usd",
        "/data/omniverse/assets/robot.usd",
        "/mnt/nfs/OMNIVERSE/Library/Wood/oak.mdl",
        "/home/user/projects/https/site/logo.png",
    ],
)
def test_unmirror_file_path_leaves_paths_outside_the_cache_unclaimed(isolated_cache, path):
    """Test a locally authored asset path is not mistaken for a cached remote copy."""
    assert assets_utils.unmirror_file_path(path) == ""
    assert assets_utils.get_asset_source(path) == ""


def test_unmirror_file_path_recognises_a_copy_reported_with_forward_slashes(isolated_cache, asset_server, tmp_path):
    """Test a copy is recognised when USD reports it with forward slashes, as it does on Windows."""
    (asset_server.directory / "robot.usda").write_text("#usda 1.0\n")
    url = f"{asset_server.url}/robot.usda"
    saved = assets_utils.retrieve_file_path(url, str(tmp_path / "downloads"))
    lent = assets_utils.retrieve_file_path(url)

    for path in (saved, lent):
        assert assets_utils.unmirror_file_path(path.replace(os.sep, "/")) == url


def test_newton_asset_dir_uses_environment_override(tmp_path, monkeypatch):
    """Test that the Newton asset directory is defined from the environment."""
    repo_dir = tmp_path / "newton-assets"
    monkeypatch.setenv("NEWTON_ASSET_DIR", str(repo_dir))

    try:
        module = importlib.reload(assets_utils)
        assert str(repo_dir) == module.NEWTON_ASSET_DIR
    finally:
        monkeypatch.delenv("NEWTON_ASSET_DIR", raising=False)
        importlib.reload(assets_utils)


# -- SimReady USD-Search asset resolution.


def test_simready_search_maps_arguments_and_paths(monkeypatch):
    """Size, mass and features become service fields; hits keep service order under the asset root."""
    requests_sent = []
    hits = [{"source": {"path": f"/Assets/Isaac/6.3/Isaac/SimReady/{name}.usd"}} for name in ("B/b", "A/a")]

    def fake_post(url, json, timeout):
        requests_sent.append((url, json))
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"hits": hits})

    monkeypatch.setattr(requests, "post", fake_post)
    paths = assets_utils.search_simready_usd_paths(
        query="mug", size_range=(0.02, 0.15), mass_range=(0.005, 3.0), features=["F3"], exclude_features=["F4"], limit=2
    )
    assert paths == [f"{assets_utils.ISAAC_NUCLEUS_DIR}/SimReady/{name}.usd" for name in ("B/b", "A/a")]
    url, request = requests_sent[0]
    assert url.endswith("/search_hybrid") and request["limit"] == 2 and request["search_path"] == "/Isaac/SimReady/"
    assert request["hybrid_text_query"] == "mug" and "vector_queries" not in request
    assert [request[f"{bound}_bbox_{axis}"] for axis in "xyz" for bound in ("min", "max")] == [0.02, 0.15] * 3
    assert request["filter_by_properties_numeric"] == "simready_metadata_mass>=0.005,simready_metadata_mass<=3.0"
    assert request["filter_by_properties"] == "*validation__validated_features__*__F3__passed=~True"
    assert request["exclude_filter_by_properties"] == "*validation__validated_features__*__F4__passed=~True"
