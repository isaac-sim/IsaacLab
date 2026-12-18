# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import functools
import http.server
import importlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
import types
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests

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


def test_check_file_path_nucleus():
    """Test checking a file path on the Nucleus server."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 2


def test_check_file_path_invalid():
    """Test checking an invalid file path."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_xyz.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 0


@pytest.mark.parametrize("remote", [False, True], ids=["local", "remote"])
def test_localized_usd_preserves_material_resource_anchors(asset_cache, monkeypatch, remote):
    """MDL modules and sparse UDIM tiles retain their source, not a partial mirror."""
    from pxr import Sdf, Usd, UsdShade

    layer = (
        f'#usda 1.0\n(subLayers = [@{_REMOTE_URL}@])\ndef Shader "Material" {{\n'
        " asset info:mdl:sourceAsset = @./material.mdl@\n asset unresolved = @./missing.mdl@\n"
        " asset inputs:file = @texture.<UDIM>.png@\n}\n"
    )
    module = 'mdl 1.7;\nimport ::anno::*;\nexport material example() [[anno::description("wood.png")]] = material();\n'
    payloads = {"scene.usda": layer, "material.mdl": module, "texture.1002.png": "tile", "texture.1004.png": "tile"}
    for name, data in payloads.items():
        (asset_cache / name).write_text(data)
    assert assets_utils.retrieve_file_path(str(asset_cache / "material.mdl")) == str(asset_cache / "material.mdl")

    payloads = {f"https://example.com/{name}": data for name, data in payloads.items()}
    payloads[_REMOTE_URL] = '#usda 1.0\ndef Xform "Remote" {}\n'
    revision = {"hash": "abc123", "version": "", "size": 32, "modified_time": "2026-07-01 10:00:00"}
    _serve(monkeypatch, dict.fromkeys(payloads, revision))

    def copy(url, target_path):
        Path(target_path).write_text(payloads[url])

    monkeypatch.setattr(assets_utils, "_remote_copy", copy)
    source = "https://example.com/scene.usda" if remote else str(asset_cache / "scene.usda")
    result = assets_utils.retrieve_file_path(source)
    assert result != source
    stage = Usd.Stage.Open(result)
    material = stage.GetPrimAtPath("/Material")
    directory = "https://example.com" if remote else str(asset_cache)
    assert material.GetAttribute("info:mdl:sourceAsset").Get().path == f"{directory}/material.mdl"
    assert material.GetAttribute("unresolved").Get().path == f"{directory}/missing.mdl"
    assert material.GetAttribute("inputs:file").Get().path == f"{directory}/texture.<UDIM>.png"
    if not remote:
        layer = Sdf.Layer.FindOrOpen(str(asset_cache / "scene.usda"))
        tiles = UsdShade.UdimUtils.ResolveUdimTilePaths("texture.<UDIM>.png", layer)
        assert [tile for _, tile in tiles] == ["1002", "1004"]


def test_resolve_reference_url_treats_windows_drive_as_local_path():
    """Resolve a relative dependency beside a local Windows layer instead of constructing a URL."""
    assert assets_utils._resolve_reference_url(r"C:\assets\scene.usda", "robot.usda") == r"C:\assets\robot.usda"


_REMOTE_URL = "https://example.com/Assets/Isaac/Robots/example.usd"


@pytest.fixture
def asset_cache(tmp_path, monkeypatch):
    """Isolate the local asset cache: an empty cache directory and no state from other tests."""
    monkeypatch.setattr(assets_utils.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(assets_utils, "_REMOTE_FINGERPRINTS", {})
    monkeypatch.setattr(assets_utils, "_ANNOUNCED_MIRROR_DIRS", set())
    monkeypatch.setattr(assets_utils, "_ANNOUNCED_MIRRORS", set())
    monkeypatch.setattr(assets_utils, "_ASSET_SOURCES", {})
    return tmp_path


def _serve(monkeypatch, entries: dict[str, dict | None], payloads: dict[str, bytes] | None = None) -> None:
    """Fake the asset server: ``entries`` maps a URL to its reported metadata (``None`` = absent)."""

    def fake_stat(url):
        reported = entries.get(url)
        return None if reported is None else dict(reported)

    def fake_read(url):
        if payloads is None or url not in payloads:
            raise AssertionError(f"the server should not have been read for: {url}")
        return payloads[url]

    monkeypatch.setattr(assets_utils, "_remote_stat", fake_stat)
    monkeypatch.setattr(assets_utils, "_remote_read", fake_read)


def _cache_asset(cache_dir, url: str, payload: bytes, fingerprint: dict | None) -> Path:
    """Write a locally cached copy of ``url``, with its recorded remote revision."""
    mirrored = Path(assets_utils._mirror_path(url, str(cache_dir)))
    mirrored.parent.mkdir(parents=True, exist_ok=True)
    mirrored.write_bytes(payload)
    if fingerprint is not None:
        (mirrored.parent / (mirrored.name + assets_utils._MIRROR_FINGERPRINT_SUFFIX)).write_text(
            json.dumps(fingerprint), encoding="utf-8"
        )
    return mirrored


@pytest.mark.parametrize("layout", ["direct", "nested", "remote", "package"])
def test_local_usd_mirrors_remote_sublayer_without_editing_source(asset_cache, monkeypatch, layout):
    """Compose local and remote dependency chains without editing the authored layers."""
    from pxr import Sdf, Usd

    layers = {
        "local.usda": '#usda 1.0\ndef Shader "local" {\n asset info:mdl:sourceAsset = @OmniPBR.mdl@\n}\n',
        "robot.usda": f"#usda 1.0\n(subLayers = [@{_REMOTE_URL}@, @local.usda@])\n",
        "scene.usda": "#usda 1.0\n(subLayers = [@robot.usda@])\n",
    }
    for name, content in layers.items():
        (asset_cache / name).write_text(content, encoding="utf-8")
    root_url = "https://example.com/scene.usda"
    payloads = {
        _REMOTE_URL: '#usda 1.0\ndef Xform "cartpole" {}\n',
        root_url: layers["robot.usda"],
        "https://example.com/local.usda": layers["local.usda"],
    }
    revision = {"hash": "abc123", "version": "", "size": 32, "modified_time": "2026-07-01 10:00:00"}

    def fake_copy(url, target_path):
        if url not in payloads:
            raise FileNotFoundError(url)
        data = payloads[url]
        Path(target_path).write_bytes(data.encode() if isinstance(data, str) else data)

    monkeypatch.setattr(assets_utils, "_remote_copy", fake_copy)
    source = {"direct": str(asset_cache / "robot.usda"), "nested": str(asset_cache / "scene.usda"), "remote": root_url}
    if layout == "package":
        source[layout] = _REMOTE_URL + "z"
        package_path = asset_cache / "scene.usdz"
        package_root = asset_cache / "package.usda"
        package_root.write_text('#usda 1.0\n(subLayers = [@local.usda@])\ndef Xform "cartpole" {}\n')
        with Sdf.ZipFileWriter.CreateNew(str(package_path)) as package:
            package.AddFile(str(package_root), "package.usda")
            package.AddFile(str(asset_cache / "local.usda"), "local.usda")
        payloads[source[layout]] = package_path.read_bytes()
    _serve(monkeypatch, dict.fromkeys(payloads, revision))
    resolved_path = assets_utils.retrieve_file_path(source[layout])
    stage = Usd.Stage.Open(resolved_path)
    assert stage.GetPrimAtPath("/cartpole").IsValid()
    assert stage.GetPrimAtPath("/local").IsValid()
    assert stage.GetPrimAtPath("/local").GetAttribute("info:mdl:sourceAsset").Get().path == "OmniPBR.mdl"
    assert {name: (asset_cache / name).read_text(encoding="utf-8") for name in layers} == layers
    if layout == "package":
        assert Path(resolved_path).read_bytes() == payloads[source[layout]]
    for path in (resolved_path, source[layout]):
        stage = Usd.Stage.Open(assets_utils.retrieve_file_path(path))
        assert all(stage.GetPrimAtPath("/" + name).IsValid() for name in ("cartpole", "local"))
        assert not stage.GetCompositionErrors()


def test_local_usd_preserves_search_paths_and_relative_sublayers(asset_cache, monkeypatch):
    """Resolve in context without requiring an unavailable, unselected variant."""
    from pxr import Ar, Sdf, Usd

    source_dir = asset_cache / "source"
    search_dir = asset_cache / "search"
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
    revision = {"hash": "abc123", "version": "", "size": 32, "modified_time": "2026-07-01 10:00:00"}
    _serve(monkeypatch, {_REMOTE_URL: revision})

    def fake_copy(url, target_path):
        assert url == _REMOTE_URL
        Path(target_path).write_text('#usda 1.0\ndef Xform "remote" {}\n', encoding="utf-8")

    monkeypatch.setattr(assets_utils, "_remote_copy", fake_copy)
    for name in ("first", "second"):
        directory = search_dir / name
        directory.mkdir()
        (directory / "robot.usda").write_text(f'#usda 1.0\n(subLayers = [@{_REMOTE_URL}@])\ndef Xform "{name}" {{}}\n')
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


@pytest.mark.parametrize("failure", ["transfer", "missing"])
@pytest.mark.parametrize("force_download", [False, True])
def test_retrieve_file_path_retries_incomplete_tree(asset_cache, monkeypatch, failure, force_download):
    """Retry failed or unavailable dependencies; forced downloads also refresh revision metadata."""
    from pxr import Usd

    child_url = _REMOTE_URL.replace("example.usd", "child.usda")
    revision = {"hash": "abc123", "version": "", "size": 32, "modified_time": "2026-07-01 10:00:00"}
    root = b"#usda 1.0\n(subLayers = [@child.usda@])\n"
    mirrored = _cache_asset(asset_cache, _REMOTE_URL, root, revision)
    entries = {_REMOTE_URL: revision, child_url: revision if failure == "transfer" else None}
    _serve(monkeypatch, entries)
    fail_child = True

    def fake_copy(url, target_path):
        if url == _REMOTE_URL:
            Path(target_path).write_bytes(root)
            return
        if fail_child:
            raise RuntimeError("transfer failed")
        Path(target_path).write_text('#usda 1.0\ndef Xform "child" {}\n', encoding="utf-8")

    monkeypatch.setattr(assets_utils, "_remote_copy", fake_copy)
    if failure == "transfer":
        with pytest.raises(RuntimeError):
            assets_utils.retrieve_file_path(_REMOTE_URL)
    else:
        assets_utils.retrieve_file_path(_REMOTE_URL)
    fail_child = False
    entries[child_url] = revision
    if force_download:
        entries[_REMOTE_URL] = {**revision, "hash": "new-revision"}
    resolved = assets_utils.retrieve_file_path(str(mirrored), force_download=force_download)
    stage = Usd.Stage.Open(resolved)
    assert stage.GetPrimAtPath("/child").IsValid()
    assert json.loads(Path(str(mirrored) + assets_utils._MIRROR_FINGERPRINT_SUFFIX).read_text()) == entries[_REMOTE_URL]


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


@contextmanager
def _http_server(directory: Path, handler: type[_QuietHandler] = _QuietHandler) -> Iterator[str]:
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=directory)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()


@pytest.fixture
def http_assets(tmp_path):
    """Serve a directory over local HTTP."""
    served = tmp_path / "served"
    served.mkdir()
    with _http_server(served) as root:
        yield served, root


def test_http_assets_are_retrieved(asset_cache, http_assets):
    """Test HTTP assets and their USD dependencies are downloaded and read, and missing ones reported."""
    from pxr import Usd

    served, root = http_assets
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


def test_http_redirects_stay_on_the_same_origin(asset_cache, http_assets):
    """Follow a redirect to the same server, but refuse the same file on a different port."""
    served, other = http_assets
    (served / "weights.pt").write_bytes(b"network weights")

    class RedirectHandler(_QuietHandler):
        def send_head(self):
            if self.path not in redirects:
                return super().send_head()
            self.send_response(302)
            self.send_header("Location", redirects[self.path])
            self.end_headers()
            return None

    with _http_server(served, RedirectHandler) as root:
        redirects = {"/same": f"{root}/weights.pt", "/cross": f"{other}/weights.pt"}
        assert Path(assets_utils.retrieve_file_path(f"{root}/same")).read_bytes() == b"network weights"
        with pytest.raises(RuntimeError, match="redirect refused"):
            assets_utils.retrieve_file_path(f"{root}/cross")


def test_localized_usd_preserves_conditional_sublayer(asset_cache, http_assets):
    """Keep a disabled sublayer expression evaluable when localizing a remote USD."""
    from pxr import Sdf, Usd

    served, root = http_assets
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


def test_rewritten_usd_layers_outlive_the_process_only_in_a_given_download_dir(asset_cache, http_assets):
    """Test rewritten USD layers and their re-retrievals outlive exit only when a download directory was given."""
    from pxr import Usd

    served, root = http_assets
    (served / "base.usda").write_text('#usda 1.0\ndef Xform "Scene" {\n def Xform "Base" {}\n}\n')
    scene = asset_cache / "scene.usda"
    scene.write_text(
        f'#usda 1.0\n(defaultPrim = "Scene"\n subLayers = [@{root}/base.usda@])\ndef Xform "Scene" {{}}\n',
        encoding="utf-8",
    )
    (asset_cache / "tmp").mkdir()
    export_path = asset_cache / "export.usda"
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
        "temporary = assets_utils.retrieve_file_path(sys.argv[1])\n"
        "reused_temporary = assets_utils.retrieve_file_path(temporary)\n"
        "kept = assets_utils.retrieve_file_path(sys.argv[1], sys.argv[2])\n"
        "stage = Usd.Stage.CreateInMemory()\n"
        "stage.SetDefaultPrim(stage.DefinePrim('/World', 'Xform'))\n"
        "add_usd_reference('/World/Scene', kept, stage=stage)\n"
        "reused_kept = stage.GetRootLayer().GetPrimAtPath('/World/Scene').referenceList.prependedItems[0].assetPath\n"
        "mock_scene = SimpleNamespace(\n"
        "    stage=stage, num_envs=1, env_ns='/World/envs', env_prim_paths=['/World/envs/env_0'],\n"
        "    articulations={}, rigid_objects={}, rigid_object_collections={},\n"
        "    deformable_objects={}, cable_objects={},\n"
        "    sim=SimpleNamespace(get_physics_step_count=lambda: 0, get_gravity=lambda: (0.0, 0.0, -9.81)),\n"
        "    cfg=SimpleNamespace(replicate_physics=False),\n"
        ")\n"
        "Exporter(mock_scene).export(sys.argv[3])\n"
        "print(json.dumps([temporary, reused_temporary, kept, reused_kept]))\n"
    )
    temporary, reused_temporary, kept, reused_kept = json.loads(
        subprocess.run(
            [sys.executable, "-c", script, str(scene), str(asset_cache / "kept"), str(export_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "TMPDIR": str(asset_cache / "tmp")},
        ).stdout.splitlines()[-1]
    )
    for path in (temporary, reused_temporary):
        assert path.startswith(str(asset_cache / "tmp")) and not Path(path).exists()
    for path in (kept, reused_kept):
        assert path.startswith(str(asset_cache / "kept")) and Path(path).is_file()
    assert Usd.Stage.Open(str(export_path)).GetPrimAtPath("/World/Scene/Base").IsValid()


def test_region_profile_reads_through_its_cdn(asset_cache, http_assets, monkeypatch):
    """Read each region's object-storage URLs through its own CDN, selected or not."""
    served, root = http_assets
    # Serve each CDN hostname as a local directory, without reusing connections to the live hosts.
    monkeypatch.setattr(assets_utils, "_OVSTORAGE_STACKS", {})
    for region in ("us", "china"):
        profile = assets_utils._STORAGE_PROFILES[region]
        monkeypatch.setitem(profile, "cdn_url", f"{root}/{profile['cdn_url'].removeprefix('https://')}")

    for endpoint, cdn in (
        ("omniverse-content-production.s3-us-west-2.amazonaws.com", "dcb18d6mfegct.cloudfront.net"),
        ("simready-cn.s3.oss-cn-shanghai.aliyuncs.com", "assets.simready.cn"),
    ):
        directory = served / cdn / "Assets"
        directory.mkdir(parents=True)
        (directory / "asset.bin").write_bytes(cdn.encode())
        assert assets_utils.read_file(f"https://{endpoint}/Assets/asset.bin").read() == cdn.encode()


def test_read_file_uses_the_local_copy_when_it_matches_the_server(asset_cache, monkeypatch):
    """Test an unchanged remote asset is read from disk instead of downloaded again."""
    revision = {"hash": "abc123", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", revision)
    # no payload is served, so any read from the server fails the test
    _serve(monkeypatch, {_REMOTE_URL: revision})

    assert assets_utils.read_file(_REMOTE_URL).read() == b"cached bytes"


def test_read_file_refetches_when_the_server_copy_changed(asset_cache, monkeypatch):
    """Test a changed remote asset is downloaded again rather than served stale."""
    stale = {"hash": "abc123", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    current = {"hash": "def456", "version": "", "size": 11, "modified_time": "2026-07-29 10:00:00"}
    mirrored = _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", stale)
    _serve(monkeypatch, {_REMOTE_URL: current}, payloads={_REMOTE_URL: b"fresh bytes"})

    assert assets_utils.read_file(_REMOTE_URL).read() == b"fresh bytes"
    # the refreshed copy is cached under the new revision, so the next run reads it from disk
    assert mirrored.read_bytes() == b"fresh bytes"
    fingerprint = mirrored.parent / (mirrored.name + assets_utils._MIRROR_FINGERPRINT_SUFFIX)
    assert json.loads(fingerprint.read_text(encoding="utf-8")) == current


def test_local_copy_without_a_recorded_revision_is_refetched(asset_cache, monkeypatch):
    """Test copies left by earlier versions are re-fetched once instead of trusted blindly."""
    _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", fingerprint=None)
    current = {"hash": "def456", "version": "", "size": 11, "modified_time": "2026-07-29 10:00:00"}
    _serve(monkeypatch, {_REMOTE_URL: current}, payloads={_REMOTE_URL: b"fresh bytes"})

    assert assets_utils.read_file(_REMOTE_URL).read() == b"fresh bytes"


def test_retrieve_file_path_serializes_cold_cache_population(asset_cache, monkeypatch):
    """Test concurrent ranks reuse the mirror populated by the first rank."""
    revision = {"hash": "abc123", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    _serve(monkeypatch, {_REMOTE_URL: revision})
    copy_count = 0
    active_copies = 0
    max_active_copies = 0
    counter_lock = threading.Lock()
    mirrored = Path(assets_utils._mirror_path(_REMOTE_URL, str(asset_cache)))

    def fake_copy(url, target_path):
        nonlocal copy_count, active_copies, max_active_copies
        assert url == _REMOTE_URL
        assert Path(target_path) != mirrored
        with counter_lock:
            copy_count += 1
            active_copies += 1
            max_active_copies = max(max_active_copies, active_copies)
        time.sleep(0.05)
        Path(target_path).write_bytes(b"#usda 1.0\n")
        with counter_lock:
            active_copies -= 1

    monkeypatch.setattr(assets_utils, "_remote_copy", fake_copy)
    start = threading.Barrier(2)

    def retrieve() -> str:
        start.wait()
        return assets_utils.retrieve_file_path(_REMOTE_URL, str(asset_cache))

    with ThreadPoolExecutor(max_workers=2) as executor:
        retrieved = list(executor.map(lambda _: retrieve(), range(2)))

    assert retrieved == [str(mirrored)] * 2
    assert mirrored.read_bytes() == b"#usda 1.0\n"
    assert copy_count == 1
    assert max_active_copies == 1


def test_size_and_modification_time_identify_a_revision(asset_cache, monkeypatch):
    """Test providers that report no hash still get a freshness check.

    The local file provider reports only a size and a modification time, and HTTP hosts
    behave the same way, so the check cannot rely on a content hash being available.
    """
    revision = {"hash": "", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", revision)
    _serve(monkeypatch, {_REMOTE_URL: revision})
    assert assets_utils._usable_mirror(_REMOTE_URL)

    assets_utils._REMOTE_FINGERPRINTS.clear()
    _serve(monkeypatch, {_REMOTE_URL: {**revision, "modified_time": "2026-07-29 10:00:00"}})
    assert not assets_utils._usable_mirror(_REMOTE_URL)


def test_unreachable_server_falls_back_to_the_local_copy(asset_cache, monkeypatch, caplog):
    """Test offline runs keep working, with the missing freshness guarantee announced."""
    revision = {"hash": "abc123", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", revision)
    _serve(monkeypatch, {_REMOTE_URL: None})

    with caplog.at_level(logging.WARNING, logger=assets_utils.logger.name):
        assert assets_utils.read_file(_REMOTE_URL).read() == b"cached bytes"

    assert "did not respond" in caplog.text
    assert "may be out of date" in caplog.text


def test_server_without_revision_metadata_is_announced(asset_cache, monkeypatch, caplog):
    """Test a provider reporting nothing to compare cannot silently serve a stale copy."""
    _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", {"hash": "", "version": "", "size": 0, "modified_time": ""})
    _serve(monkeypatch, {_REMOTE_URL: {"hash": "", "version": "", "size": 0, "modified_time": ""}})

    with caplog.at_level(logging.WARNING, logger=assets_utils.logger.name):
        assert assets_utils.read_file(_REMOTE_URL).read() == b"cached bytes"

    assert "no revision metadata" in caplog.text


def test_two_hosts_serving_the_same_path_do_not_share_a_local_copy(asset_cache, monkeypatch):
    """Test a cloud and an on-prem server exposing the same layout get separate cache entries.

    The on-prem server is unreachable, the case where an unrelated copy would otherwise be
    accepted without a freshness check.
    """
    revision = {"hash": "abc123", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    on_prem_url = _REMOTE_URL.replace("example.com", "nucleus.example-lab.com")
    _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", revision)
    _serve(monkeypatch, {_REMOTE_URL: revision, on_prem_url: None})

    assert not assets_utils._usable_mirror(on_prem_url)
    assert assets_utils.check_file_path(on_prem_url) == 0


def test_using_local_copies_is_announced_once_per_cache_directory(asset_cache, monkeypatch, caplog):
    """Test the announcement is visible at the default log level without one line per asset."""
    revision = {"hash": "abc123", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    other_url = _REMOTE_URL.replace("example.usd", "other.usd")
    _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", revision)
    _cache_asset(asset_cache, other_url, b"cached bytes", revision)
    _serve(monkeypatch, {_REMOTE_URL: revision, other_url: revision})

    with caplog.at_level(logging.INFO, logger=assets_utils.logger.name):
        assets_utils.read_file(_REMOTE_URL)
        assets_utils.read_file(other_url)

    banners = [record for record in caplog.records if record.levelno == logging.WARNING]
    per_asset = [record for record in caplog.records if record.levelno == logging.INFO]
    assert len(banners) == 1
    assert str(asset_cache) in banners[0].getMessage()
    assert len(per_asset) == 2
    assert {_REMOTE_URL, other_url} == {record.args[0] for record in per_asset}


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/Assets/Isaac/6.0/Isaac/Props/Blocks/DexCube/Materials/dex_cube_mod.png",
        "http://example.com/Assets/example.usd",
        "omniverse://nucleus.example-lab.com:3009/Assets/example.usd",
    ],
)
def test_unmirror_file_path_recovers_the_url_a_copy_was_cached_from(asset_cache, url):
    """Test a cached copy names the asset it came from, so exports do not carry local paths."""
    assert assets_utils.unmirror_file_path(assets_utils._mirror_path(url, str(asset_cache))) == url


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
def test_unmirror_file_path_leaves_paths_outside_the_cache_unclaimed(asset_cache, path):
    """Test a locally authored asset path is not mistaken for a cached remote copy."""
    assert assets_utils.unmirror_file_path(path) == ""


def test_unmirror_file_path_does_not_claim_a_windows_drive_letter_path(asset_cache):
    """Test a drive letter, which ``urlparse`` also reports as a scheme, is not read as a URL."""
    mirrored = assets_utils._mirror_path("C:/Users/user/assets/robot.usd", str(asset_cache))

    assert assets_utils.unmirror_file_path(mirrored) == ""


def test_unmirror_file_path_recognises_a_copy_reported_with_forward_slashes(asset_cache):
    """Test a copy is recognised when USD reports it with forward slashes, as it does on Windows."""
    url = "https://example.com/Assets/Isaac/example.usd"
    mirrored = assets_utils._mirror_path(url, str(asset_cache))

    assert assets_utils.unmirror_file_path(mirrored.replace(os.sep, "/")) == url


def test_unmirror_file_path_recognises_a_copy_cached_by_an_earlier_run(asset_cache, monkeypatch):
    """Test a warm cache still names its source, since no download happens to record it."""
    revision = {"hash": "abc123", "version": "", "size": 12, "modified_time": "2026-07-01 10:00:00"}
    mirrored = _cache_asset(asset_cache, _REMOTE_URL, b"cached bytes", revision)
    # no payload is served, so the URL is recovered without the asset being downloaded again
    _serve(monkeypatch, {_REMOTE_URL: revision})
    assets_utils.read_file(_REMOTE_URL)

    assert assets_utils.unmirror_file_path(str(mirrored)) == _REMOTE_URL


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
