# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the artifact boundary that package metadata and PATH checks cannot cover."""

import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from check_bundled_dependencies import Scanner

SCRIPT = Path(__file__).with_name("check_bundled_dependencies.py")


@pytest.fixture
def native_payload(tmp_path):
    """Build a renamed shared object with the same diagnostic provenance as embedded libav."""
    source = tmp_path / "codec.c"
    source.write_text(
        'const char *codec_source = "../../third_party/ffmpeg/libavcodec/h264dec.c";\n'
        "int avcodec_send_packet(void *context, void *packet) { return context == packet; }\n"
    )
    output = tmp_path / "opaque.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(output)], check=True)
    return output.read_bytes()


def inspect(root: Path) -> dict:
    """Inspect the fixture in process. The Docker test covers CLI exit status and report serialization."""
    scanner = Scanner()
    scanner.tree(root)
    return scanner.report


def test_embedded_codec_in_renamed_native_module_is_rejected(tmp_path, native_payload):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "opaque.so").write_bytes(native_payload)
    report = inspect(root)
    assert not report["errors"]
    assert any(item.get("implementation_markers") for item in report["findings"])


@pytest.mark.parametrize("offset", [10 * 1024 * 1024, 4 * 1024 * 1024 - 5])
def test_marker_after_clean_prefix_or_across_chunk_boundary_is_found(tmp_path, offset):
    """Large native files are searched chunk by chunk; a clean prefix or a chunk seam must not hide libav."""
    root = tmp_path / "artifact"
    root.mkdir()
    # Starts with an ELF magic so the file is inspected as native code; no FFmpeg text before the marker.
    (root / "big.so").write_bytes(b"\x7fELF" + b"\0" * (offset - 4) + b"\0avcodec_send_packet\0" + b"\0" * 1024)
    report = inspect(root)
    assert not report["errors"]
    assert any("avcodec_send_packet" in item.get("implementation_markers", []) for item in report["findings"])


def test_payload_inside_nested_compressed_archive_is_rejected(tmp_path, native_payload):
    root = tmp_path / "artifact"
    root.mkdir()
    inner = io.BytesIO()
    with tarfile.open(fileobj=inner, mode="w:gz") as archive:
        member = tarfile.TarInfo("geometry/opaque.so")
        member.size = len(native_payload)
        archive.addfile(member, io.BytesIO(native_payload))
    with zipfile.ZipFile(root / "geometry.whl", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("vendor.tar.gz", inner.getvalue())
    report = inspect(root)
    assert not report["errors"]
    assert report["findings"][0]["path"].endswith("!geometry/opaque.so")


def test_external_tool_diagnostics_and_python_adapters_are_not_payloads(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    source = tmp_path / "helper.c"
    source.write_text(
        'const char *message = "FFmpeg version is unsupported; set ffmpeg_path";\n'
        "extern unsigned avcodec_version(void);\n"
        "unsigned query_version(void) { return avcodec_version(); }\n"
    )
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(root / "helper.so")], check=True)
    (root / "ffmpeg.py").write_text('"""Optional external FFmpeg adapter."""\n')
    report = inspect(root)
    assert not report["findings"] and not report["errors"]
    assert "avcodec_version" in report["references"][0]["references"]


@pytest.mark.parametrize("payload", [b"PK\x03\x04truncated", b"7z\xbc\xaf\x27\x1cunsupported"])
def test_unreadable_archive_fails_closed(tmp_path, payload):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "broken.archive").write_bytes(payload)
    assert inspect(root)["errors"]


def test_corrupt_archive_member_fails_inspection(tmp_path):
    """Even non-native members must be read to the end to verify their checksums."""
    root = tmp_path / "artifact"
    root.mkdir()
    path = root / "data.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.txt", b"x" * 65536 + b"original")
    path.write_bytes(path.read_bytes().replace(b"original", b"modified"))
    assert inspect(root)["errors"]


def test_deleted_payload_in_lower_image_layer_is_rejected(tmp_path, native_payload):
    """A clean merged rootfs must not hide payload bytes still distributed in an older layer."""
    if not shutil.which("docker"):
        pytest.skip("Docker is unavailable")
    if subprocess.run(["docker", "info"], capture_output=True).returncode:
        pytest.skip("Docker daemon is unavailable")
    (tmp_path / "opaque.so").write_bytes(native_payload)
    (tmp_path / "empty").write_bytes(b"")
    (tmp_path / "Dockerfile").write_text(
        "FROM scratch\nCOPY opaque.so /hidden/opaque.so\nCOPY empty /hidden/opaque.so\n"
    )
    result = subprocess.run(["docker", "build", "-q", str(tmp_path)], check=True, text=True, capture_output=True)
    image = result.stdout.strip().splitlines()[-1]
    try:
        output = tmp_path / "report.json"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--image", image, "--output", str(output)],
            capture_output=True,
            text=True,
        )
        report = json.loads(output.read_text())
        assert result.returncode == 1, result.stdout + result.stderr
        assert not report["errors"]
        assert any(item.get("implementation_markers") for item in report["findings"])
    finally:
        subprocess.run(["docker", "image", "rm", image], check=True, capture_output=True)


@pytest.mark.parametrize("compression", ["gzip", "zstd"])
def test_compressed_image_archive_includes_small_empty_layer(native_payload, compression):
    """Containerd exports compressed layers; even a tiny empty layer must match RootFS."""
    import zstandard

    layers = []
    for payload in (zstandard.ZstdCompressor().compress(native_payload), b""):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            member = tarfile.TarInfo("hidden/opaque.so")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        layers.append(buffer.getvalue())
    # Keep the outer decoder active while the inner zstd stream is read.
    layers[0] += bytes(2 * 1024 * 1024)
    encode = gzip.compress if compression == "gzip" else zstandard.ZstdCompressor().compress
    assert len(encode(layers[-1])) < 1024
    image_archive = io.BytesIO()
    with tarfile.open(fileobj=image_archive, mode="w") as archive:
        for index, layer in enumerate(layers):
            encoded = encode(layer)
            member = tarfile.TarInfo(f"blobs/sha256/layer-{index}")
            member.size = len(encoded)
            archive.addfile(member, io.BytesIO(encoded))
    expected = ["sha256:" + hashlib.sha256(layer).hexdigest() for layer in layers]
    image_archive.seek(0)
    scanner = Scanner()
    scanner.layers(image_archive)
    assert scanner.report["layers"] == expected
    assert not scanner.report["errors"]
    assert any(item.get("implementation_markers") for item in scanner.report["findings"])


def test_payload_inside_deb_data_archive_is_rejected(tmp_path, native_payload):
    root = tmp_path / "artifact"
    root.mkdir()
    data = tmp_path / "data.tar.xz"
    with tarfile.open(data, "w:xz") as archive:
        member = tarfile.TarInfo("opt/geometry/opaque.so")
        member.size = len(native_payload)
        archive.addfile(member, io.BytesIO(native_payload))
    subprocess.run(["ar", "rcs", str(root / "opaque.deb"), str(data)], check=True)
    report = inspect(root)
    assert not report["errors"]
    assert report["findings"][0]["path"].endswith("!opt/geometry/opaque.so")


def test_layer_reports_bad_member_and_scans_remaining_files(native_payload: bytes) -> None:
    layer = io.BytesIO()
    with tarfile.open(fileobj=layer, mode="w") as archive:
        for name, payload in (("broken.zip", b"PK\x03\x04truncated"), ("opaque.so", native_payload)):
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    layer.seek(0)
    scanner = Scanner()
    with tarfile.open(fileobj=layer, mode="r|") as archive:
        scanner.tar(archive, "layer:")
    assert [error["path"] for error in scanner.report["errors"]] == ["layer:broken.zip"]
    assert scanner.report["findings"][0]["path"] == "layer:opaque.so"


def test_renamed_native_payload_in_7zip_asset_is_rejected(tmp_path, native_payload):
    encoder = shutil.which("7zz") or shutil.which("7z")
    assert encoder, "7-Zip is required to validate the external archive decoder"
    root = tmp_path / "artifact"
    root.mkdir()
    (tmp_path / "opaque.so").write_bytes(native_payload)
    subprocess.run(
        [encoder, "a", "-t7z", str(root / "material.sbsar"), "opaque.so"], cwd=tmp_path, check=True, capture_output=True
    )
    report = inspect(root)
    assert not report["errors"]
    assert any("material.sbsar!opaque.so" in item["path"] for item in report["findings"])
