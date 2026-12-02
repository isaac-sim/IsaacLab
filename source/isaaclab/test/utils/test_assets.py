# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import functools
import gc
import hashlib
import http.server
import importlib
import logging
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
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

            root = "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/Assets/Isaac/6.2"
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
    _serve(monkeypatch, {url: data.encode() for url, data in payloads.items()})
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
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


def _serve(monkeypatch, payloads: dict[str, bytes]) -> None:
    def read(url, **kwargs):
        try:
            return payloads[url]
        except KeyError as exc:
            raise FileNotFoundError(url) from exc

    local_check = assets_utils.check_file_path
    monkeypatch.setattr(assets_utils, "_remote_read", read)
    monkeypatch.setattr(
        assets_utils,
        "check_file_path",
        lambda path: (2 if path in payloads else 0) if "://" in path else local_check(path),
    )


@pytest.mark.parametrize("layout", ["direct", "nested", "remote", "package"])
def test_local_usd_localizes_remote_sublayer_without_editing_source(asset_cache, monkeypatch, layout):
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
    _serve(
        monkeypatch,
        {url: data.encode() if isinstance(data, str) else data for url, data in payloads.items()},
    )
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
    _serve(monkeypatch, {_REMOTE_URL: b'#usda 1.0\ndef Xform "remote" {}\n'})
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


def test_retrieve_file_path_retries_incomplete_tree(asset_cache, monkeypatch):
    """A missing dependency can become available on a later retrieval."""
    from pxr import Sdf, Usd

    payloads = {_REMOTE_URL: b"#usda 1.0\n(subLayers = [@child.usda@])\n"}
    _serve(monkeypatch, payloads)
    with assets_utils.lease_file_path(_REMOTE_URL) as first:
        child_url = _REMOTE_URL.replace("example.usd", "child.usda")
        assert child_url in Sdf.Layer.FindOrOpen(first).subLayerPaths
        payloads[child_url] = b'#usda 1.0\ndef Xform "Child" {}\n'
        with assets_utils.lease_file_path(first) as second:
            stage = Usd.Stage.Open(second)
            assert stage.GetPrimAtPath("/Child").IsValid()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        path = Path(self.translate_path(self.path))
        if path.is_file():
            self.send_header("ETag", f'"{hashlib.sha256(path.read_bytes()).hexdigest()}"')
        super().end_headers()

    def log_message(self, format, *args):
        pass


@pytest.fixture
def http_assets(tmp_path):
    """Serve a directory over local HTTP."""
    served = tmp_path / "served"
    served.mkdir()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_QuietHandler, directory=served))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield served, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_http_assets_are_retrieved(asset_cache, http_assets):
    """Test HTTP assets and their USD dependencies are downloaded and read, and missing ones reported."""
    from pxr import Usd

    served, root = http_assets
    (served / "robot.usda").write_text('#usda 1.0\n(subLayers = [@./base.usda@])\ndef Xform "Robot" {}\n')
    (served / "base.usda").write_text('#usda 1.0\ndef Xform "Base" {}\n')
    (served / "actuator.pt").write_bytes(b"network weights")

    assert assets_utils.check_file_path(f"{root}/robot.usda") == 2
    with assets_utils.lease_file_path(f"{root}/robot.usda") as path:
        stage = Usd.Stage.Open(path)
        assert stage.GetPrimAtPath("/Robot").IsValid()
        assert stage.GetPrimAtPath("/Base").IsValid()
        del stage
    assert not Path(path).exists()
    assert assets_utils.read_file(f"{root}/actuator.pt").read() == b"network weights"
    assert not list(asset_cache.glob("http/**/actuator.pt"))
    # a missing asset is reported as absent rather than as a download failure
    assert assets_utils.check_file_path(f"{root}/missing.usda") == 0
    with pytest.raises(FileNotFoundError):
        assets_utils.retrieve_file_path(f"{root}/missing.usda")


@pytest.mark.kitless
def test_stage_retains_leased_payload_across_crash_recovery(asset_cache, http_assets):
    """A subsequent process recovers abandoned paths without invalidating a live stage."""
    from pxr import Usd

    from isaaclab.sim.utils.prims import add_usd_reference

    served, root = http_assets
    (served / "scene.usda").write_text(
        f'#usda 1.0\n(defaultPrim="Robot")\ndef Xform "Robot" {{\n def "Link" (payload=@{root}/body.usda@) {{}}\n}}\n'
    )
    (served / "body.usda").write_text('#usda 1.0\n(defaultPrim="Body")\ndef Cube "Body" {}\n')
    url = f"{root}/scene.usda"
    stage = Usd.Stage.CreateInMemory(load=Usd.Stage.LoadNone)
    robot = add_usd_reference("/Robot", url, stage=stage)
    live = Path(robot.GetMetadata("references").GetAppliedItems()[0].assetPath)
    child = """
import os, sys
from isaaclab.utils.assets import retrieve_file_path
print(retrieve_file_path(sys.argv[1]), flush=True)
if sys.argv[2] == "crash":
    os._exit(0)
"""

    def run_child(mode):
        result = subprocess.run(
            [sys.executable, "-c", child, url, mode], check=True, capture_output=True, text=True, timeout=60
        )
        return Path(result.stdout.strip().splitlines()[-1])

    abandoned = run_child("crash")
    assert abandoned.is_file()
    assert not run_child("normal").exists()
    assert not abandoned.exists()
    stage.Load("/Robot/Link")
    assert stage.GetPrimAtPath("/Robot/Link").GetTypeName() == "Cube"
    del robot, stage
    gc.collect()
    assert not live.exists()


def test_region_profile_reads_through_its_cdn(asset_cache, http_assets, monkeypatch):
    """Test an asset region profile's object-storage endpoint is read through its CDN, selected or not."""
    served, root = http_assets
    (served / "Assets").mkdir()
    (served / "Assets" / "robot.usda").write_text('#usda 1.0\ndef Xform "Robot" {}\n')
    profile = {"asset_root": "https://bucket.invalid/Assets", "endpoint": "bucket.invalid", "cdn_url": f"{root}/"}
    monkeypatch.setitem(assets_utils._STORAGE_PROFILES, "test", profile)

    assert assets_utils.read_file("https://bucket.invalid/Assets/robot.usda").read().startswith(b"#usda 1.0")


def test_overlapping_leases_refresh_and_preserve_prior_revision(asset_cache, http_assets):
    """Readers share a validated blob and can finish using it after the provider changes."""
    served, root = http_assets
    asset = served / "weights.bin"
    url = f"{root}/{asset.name}"
    asset.write_bytes(b"old")
    with assets_utils.lease_file_path(url) as first:
        with assets_utils.lease_file_path(url) as second:
            assert Path(second).read_bytes() == b"old"
        assert assets_utils.unmirror_file_path(first) == url
        assert assets_utils.unmirror_file_path(second) == ""
        asset.write_bytes(b"new")
        assert assets_utils.read_file(url).read() == b"new"
        with assets_utils.lease_file_path(url, force_download=True) as updated:
            assert Path(updated).read_bytes() == b"new"
        assert Path(first).read_bytes() == b"old"
    assert not Path(first).exists()


def test_cache_pressure_evicts_a_download_after_its_lease_closes(asset_cache, http_assets, monkeypatch):
    """An active file survives eviction pressure. A released file can be evicted and fetched again."""
    served, root = http_assets
    monkeypatch.setattr(assets_utils._asset_cache, "_MAX_CACHE_BYTES", 16 * 1024)
    requests = []
    get = _QuietHandler.do_GET

    def record_get(handler):
        requests.append(handler.path)
        get(handler)

    monkeypatch.setattr(_QuietHandler, "do_GET", record_get)

    def lease(index):
        (served / f"{index}.bin").write_bytes(bytes([index]) * 4096)
        return assets_utils.lease_file_path(f"{root}/{index}.bin")

    with lease(0) as path:
        for index in range(1, 8):
            with lease(index):
                pass
        with lease(0) as other:
            assert Path(path).read_bytes() == Path(other).read_bytes() == bytes(4096)
        assert requests.count("/0.bin") == 1
    for index in range(8, 16):
        with lease(index):
            pass
    with lease(0) as path:
        assert Path(path).read_bytes() == bytes(4096)
    assert requests.count("/0.bin") == 2


def test_explicit_download_preserves_a_complete_usd_revision(asset_cache, http_assets):
    """Concurrent downloads publish one persistent revision, with usable dependencies after a refresh."""
    from pxr import Usd

    served, root = http_assets
    (served / "scene.usda").write_text("#usda 1.0\n(subLayers = [@body.usda@])\n")
    body = served / "body.usda"
    body.write_text('#usda 1.0\ndef Cube "Body" {}\n')
    destination = asset_cache / "export"
    url = f"{root}/scene.usda"

    def download():
        return assets_utils.retrieve_file_path(url, str(destination))

    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(download) for _ in range(2)]
        first, second = (job.result() for job in jobs)
    assert first == second
    assert Path(first).is_relative_to(destination)
    body.write_text('#usda 1.0\ndef Sphere "Body" {}\n')
    updated = download()
    for path, expected in [(first, "Cube"), (updated, "Sphere")]:
        stage = Usd.Stage.Open(path)
        assert stage.GetPrimAtPath("/Body").GetTypeName() == expected
    weights = served / "weights.bin"
    weights.write_bytes(b"checkpoint")
    saved = Path(assets_utils.retrieve_file_path(f"{root}/{weights.name}", str(destination)))
    assert saved.is_relative_to(destination)
    assert saved.read_bytes() == b"checkpoint"
    weights.unlink()
    with assets_utils.lease_file_path(str(saved)) as local:
        assert local == str(saved)
        assert not assets_utils.get_asset_source(local, leased_only=True)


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
    hits = [{"source": {"path": f"/Assets/Isaac/6.2/Isaac/SimReady/{name}.usd"}} for name in ("B/b", "A/a")]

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
