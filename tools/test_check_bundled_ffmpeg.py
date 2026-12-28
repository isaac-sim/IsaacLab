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

SCRIPT = Path(__file__).with_name("check_bundled_ffmpeg.py")


@pytest.fixture
def native_payload(tmp_path):
    """Build a renamed shared object with the same diagnostic provenance as embedded libav."""
    compiler = shutil.which("cc")
    assert compiler, "A C compiler is required to test native-code artifact inspection"
    source = tmp_path / "codec.c"
    source.write_text(
        'const char *codec_source = "../../third_party/ffmpeg/libavcodec/h264dec.c";\n'
        "int avcodec_send_packet(void *context, void *packet) { return context == packet; }\n"
    )
    output = tmp_path / "opaque.so"
    subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(output)], check=True)
    return output.read_bytes()


def inspect(root: Path, output: Path):
    """Invoke the public CLI and return its status and persisted findings."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--output", str(output)],
        capture_output=True,
        text=True,
    )
    return result.returncode, json.loads(output.read_text())


def test_embedded_codec_in_renamed_native_module_is_rejected(tmp_path, native_payload):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "opaque.so").write_bytes(native_payload)
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 1
    assert not report["errors"]
    assert any(item.get("implementation_markers") for item in report["findings"])


# The scanner reads a 512-byte header, then 4 MiB chunks; the second offset straddles the first seam.
@pytest.mark.parametrize("offset", [10 * 1024 * 1024, 512 + 4 * 1024 * 1024 - 5])
def test_marker_after_clean_prefix_or_across_chunk_boundary_is_found(tmp_path, offset):
    """Large native files are searched chunk by chunk; a clean prefix or a chunk seam must not hide libav."""
    root = tmp_path / "artifact"
    root.mkdir()
    # Starts with an ELF magic so the file is inspected as native code; no FFmpeg text before the marker.
    (root / "big.so").write_bytes(b"\x7fELF" + b"\0" * (offset - 4) + b"\0avcodec_send_packet\0" + b"\0" * 1024)
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 1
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
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 1
    assert not report["errors"]
    assert any("vendor.tar.gz!decompressed!geometry/opaque.so" in item["path"] for item in report["findings"])


def test_external_tool_diagnostics_and_python_adapters_are_not_payloads(tmp_path):
    compiler = shutil.which("cc")
    assert compiler, "A C compiler is required to test native-code artifact inspection"
    root = tmp_path / "artifact"
    root.mkdir()
    source = tmp_path / "helper.c"
    source.write_text('const char *message = "FFmpeg version is unsupported; set ffmpeg_path";\n')
    subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(root / "helper.so")], check=True)
    (root / "ffmpeg.py").write_text('"""Optional external FFmpeg adapter."""\n')
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 0
    assert not report["findings"] and not report["errors"]
    assert len(report["references"]) == 1


@pytest.mark.parametrize("payload", [b"PK\x03\x04truncated", b"7z\xbc\xaf\x27\x1cunsupported"])
def test_unreadable_archive_fails_closed(tmp_path, payload):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "broken.archive").write_bytes(payload)
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 1
    assert report["errors"]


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
def test_compressed_image_archive_includes_small_empty_layer(tmp_path, native_payload, monkeypatch, compression):
    """Containerd exports compressed layers; even a tiny empty layer must match RootFS."""
    import check_bundled_ffmpeg as scanner_module
    import zstandard

    layers = []
    for payload in (native_payload, b""):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            member = tarfile.TarInfo("hidden/opaque.so")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        layers.append(buffer.getvalue())
    encode = gzip.compress if compression == "gzip" else zstandard.ZstdCompressor().compress
    assert len(encode(layers[-1])) < 1024
    image_archive = tmp_path / "image.tar"
    with tarfile.open(image_archive, "w") as archive:
        for index, layer in enumerate(layers):
            encoded = encode(layer)
            member = tarfile.TarInfo(f"blobs/sha256/layer-{index}")
            member.size = len(encoded)
            archive.addfile(member, io.BytesIO(encoded))
    expected = ["sha256:" + hashlib.sha256(layer).hexdigest() for layer in layers]
    info = {"Id": "sha256:fixture", "Architecture": "amd64", "RootFS": {"Layers": expected}}
    monkeypatch.setattr(scanner_module.subprocess, "check_output", lambda *args, **kwargs: json.dumps([info]))
    popen = subprocess.Popen

    def save_image(command, **kwargs):
        assert command == ["docker", "image", "save", info["Id"]]
        return popen(["cat", str(image_archive)], **kwargs)

    monkeypatch.setattr(scanner_module.subprocess, "Popen", save_image)
    scanner = scanner_module.Scanner()
    scanner.image("fixture")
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
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 1
    assert not report["errors"]
    assert any(
        "opaque.deb!data.tar.xz!decompressed!opt/geometry/opaque.so" in item["path"] for item in report["findings"]
    )


def test_zstandard_compressed_native_payload_is_rejected(tmp_path, native_payload):
    import zstandard

    root = tmp_path / "artifact"
    root.mkdir()
    (root / "geometry.bin.zst").write_bytes(zstandard.ZstdCompressor().compress(native_payload))
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 1
    assert not report["errors"]
    assert any("!decompressed" in item["path"] for item in report["findings"])


def test_renamed_native_payload_in_7zip_asset_is_rejected(tmp_path, native_payload):
    encoder = shutil.which("7zz") or shutil.which("7z")
    assert encoder, "7-Zip is required to validate the external archive decoder"
    root = tmp_path / "artifact"
    root.mkdir()
    (tmp_path / "opaque.so").write_bytes(native_payload)
    subprocess.run(
        [encoder, "a", "-t7z", str(root / "material.sbsar"), "opaque.so"], cwd=tmp_path, check=True, capture_output=True
    )
    status, report = inspect(root, tmp_path / "report.json")
    assert status == 1
    assert not report["errors"]
    assert any("material.sbsar!opaque.so" in item["path"] for item in report["findings"])
