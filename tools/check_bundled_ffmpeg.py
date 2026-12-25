# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reject standalone or embedded FFmpeg/libav payloads in distributed container layers.

Package-license metadata cannot identify statically linked dependencies. Inspect native files and
nested archives instead (ZIP, TAR, ar/deb, gzip, xz, bzip2 and Zstandard). Zstandard
requires the ``zstandard`` Python module; 7z/RAR/CAB/cpio require system libarchive.
Missing decoders fail the scan.
Generic FFmpeg mentions are reported separately: external-tool adapters,
codec descriptions and license notices are not evidence of a bundled implementation. This is a
signature-based artifact check, not proof against deliberately concealed or unrecognizable code.

``--image`` scans every layer, including content deleted by later layers. With overlay2 and a Python
venv in the image, a network-disabled helper reads the immutable layer store through a read-only
mount. Other image stores use Docker's portable image archive (which can require substantial
additional temporary disk space). ``--root`` inspects an already extracted artifact tree.

CI runs ``--image`` against the freshly built kit-less image through
``docker/test/test_image_no_bundled_ffmpeg.py``. That test is the ``verify-test-path`` input of
``ecr-build-push-pull`` in ``.github/workflows/kitless-docker.yml``, so any finding or unreadable archive fails the
build before the image is tagged or pushed. The kit-less image builds on plain ubuntu:24.04, so every layer belongs to
this repository and no baseline is needed. Kit-based images are not scanned.
"""

from __future__ import annotations

import argparse
import bz2
import ctypes
import ctypes.util
import gzip
import hashlib
import json
import lzma
import os
import re
import stat
import subprocess
import tarfile
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

# These identify implementation files, libav ABI symbols, or versioned libav shared libraries.
# Do not use the generic "FFmpeg version " prefix: Rerun has an external-tool version diagnostic.
_IMPLEMENTATION = (
    b"avcodec_send_packet",
    b"avcodec_receive_frame",
    b"avcodec_find_decoder",
    b"avcodec_alloc_context3",
    b"avformat_open_input",
    b"avcodec_configuration",
    b"avcodec_version",
    b"avformat_version",
    b"avutil_version",
    b"avfilter_version",
    b"avdevice_version",
    b"avresample_version",
    b"swscale_version",
    b"swresample_version",
    b"postproc_version",
    b"sws_getContext",
    b"third_party/ffmpeg/",
    b"/libavcodec/",
    b"/libavutil/",
    b"/libavformat/",
    b"/libavfilter/",
    b"/libavdevice/",
    b"/libavresample/",
    b"/libpostproc/",
    b"/libswscale/",
    b"/libswresample/",
    b"LIBAVCODEC_",
    b"LIBAVFORMAT_",
    b"LIBAVUTIL_",
    b"LIBAVFILTER_",
    b"LIBAVDEVICE_",
    b"LIBAVRESAMPLE_",
    b"LIBSWRESAMPLE_",
    b"LIBSWSCALE_",
    b"LIBPOSTPROC_",
    b"libavcodec.so.",
    b"libavformat.so.",
    b"libavutil.so.",
    b"libavfilter.so.",
    b"libavdevice.so.",
    b"libavresample.so.",
    b"libswscale.so.",
    b"libswresample.so.",
    b"libpostproc.so.",
)
_REFERENCES = (b"ffmpeg", b"FFmpeg", b"FFMPEG", b"libavcodec", b"libavformat", b"libavutil")
# Lowercase substrings, at least one of which occurs in every marker above (and in "ffmpeg version").
# Checking these first keeps the scan of multi-GB native libraries cheap; the assertion keeps them in sync.
_ANCHORS = (
    b"avcodec",
    b"avformat",
    b"avutil",
    b"avfilter",
    b"avdevice",
    b"avresample",
    b"swscale",
    b"swresample",
    b"postproc",
    b"sws_getcontext",
    b"ffmpeg",
    b"libav",
    b"libsw",
)
assert all(any(a in m.lower() for a in _ANCHORS) for m in _IMPLEMENTATION + _REFERENCES)
_PAYLOAD_NAME = re.compile(
    r"(^|[/:!])((ffmpeg|ffprobe|ffplay|ffserver|avconv|avprobe|avplay|avserver)([-./]|$)|"
    r"lib(avcodec|avformat|avutil|avfilter|avdevice|avresample|swscale|swresample|postproc)([-./]|$))",
    re.I,
)
_VERSION = re.compile(rb"(?i:ffmpeg version) (?:n?-?\d|git-)")
_CHUNK = 4 * 1024 * 1024
_EXTERNAL_ARCHIVES = (b"7z\xbc\xaf\x27\x1c", b"Rar!\x1a\x07", b"MSCF", b"070701", b"070702")
_UNSUPPORTED_ARCHIVES = (
    b"\x04\x22\x4d\x18",
    b"\x1f\x9d",
    b"hsqs",
)


# Exact reviewed non-code asset; never exempt a filename or archive extension.
_REVIEWED_ASSETS = {
    "d8ce8a0dd9e5300513c7a09d615a6928fdd606a52da90c0f9d57afc6fe4ab789": {
        "name": "Stone_tiles.sbsar",
        "reason": (
            "Legacy 7z 0.3 material archive rejected by libarchive; independently CRC-tested and extracted with 7-Zip. "
            "Members are only a Substance material assembly, XML metadata and PNG preview. "
            "No native module or FFmpeg/libav markers; exact member hashes are recorded below."
        ),
        "members": {
            "assemblies/content/0000/Stone_tiles.sbsar.xml": {
                "sha256": "cbce911b24ddcf897e2e0b0ae63e7a65c009cbd974989ccece621fc43ab502a6",
                "bytes": 13062,
            },
            "assemblies/content/0000/Stone_tiles.sbsar.sbsasm": {
                "sha256": "808f350aec3f94f12cdfed64f4788c321535168c0dbf2dd77ec377fef8c6d890",
                "bytes": 40112,
            },
            "assemblies/content/0000/icon1066050213.png": {
                "sha256": "3902f14daeec0efdf1300700bdf7f8a2f6f16b400364cb73bee287d3eda62b6d",
                "bytes": 519076,
            },
        },
    }
}


class _Reader:
    """Replay a probed header and optionally hash all bytes of an archive stream."""

    def __init__(self, stream: BinaryIO, prefix: bytes = b"", digest=None):
        self.stream = stream
        self.prefix = prefix
        self.digest = digest

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            data = self.prefix + self.stream.read()
            self.prefix = b""
        else:
            data, self.prefix = self.prefix[:size], self.prefix[size:]
            if len(data) < size:
                data += self.stream.read(size - len(data))
        if self.digest is not None:
            self.digest.update(data)
        return data


class _MemberReader:
    """Keep a recursively decoded ar member from reading into the next member."""

    def __init__(self, stream: BinaryIO, size: int):
        self.stream = stream
        self.remaining = size

    def read(self, size: int = -1) -> bytes:
        size = self.remaining if size < 0 else min(size, self.remaining)
        data = self.stream.read(size)
        if size and not data:
            raise EOFError("Truncated ar member")
        self.remaining -= len(data)
        return data


class _ArchiveReader:
    """Stream the current libarchive entry without extracting paths to disk."""

    def __init__(self, library, archive):
        self.library = library
        self.archive = archive

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            chunks = []
            while chunk := self.read(_CHUNK):
                chunks.append(chunk)
            return b"".join(chunks)
        buffer = ctypes.create_string_buffer(size)
        count = self.library.archive_read_data(self.archive, buffer, size)
        if count < 0:
            raise OSError(self.library.archive_error_string(self.archive).decode(errors="replace"))
        return buffer.raw[:count]


class Scanner:
    """Collect payload findings, weak references, coverage and unreadable archive errors."""

    def __init__(self):
        self.report = {
            "files": 0,
            "native_files": 0,
            "native_bytes": 0,
            "archives": 0,
            "layers": [],
            "reviewed_assets": [],
            "findings": [],
            "references": [],
            "errors": [],
        }

    def file(self, stream: BinaryIO, path: str, size: int, depth: int = 0):
        """Inspect one artifact without loading native code or following filesystem links."""
        self.report["files"] += 1
        if _PAYLOAD_NAME.search(path) and not path.endswith((".py", ".pyc", ".pyi")):
            self.report["findings"].append({"path": path, "reason": "FFmpeg/libav payload filename"})
        header = stream.read(512)
        if header.startswith(b"!<arch>\n"):
            try:
                self.ar(_Reader(stream, header), path, depth)
            except Exception as exc:
                self.report["errors"].append({"path": path, "error": str(exc)})
        elif header.startswith((b"\x7fELF", b"MZ", b"\0asm", b"BC\xc0\xde")):
            self.report["native_files"] += 1
            digest = hashlib.sha256()
            found = set()
            excerpts = []
            version = False
            previous = b""
            chunk = header
            while chunk:
                digest.update(chunk)
                self.report["native_bytes"] += len(chunk)
                data = previous + chunk
                # Most chunks contain no FFmpeg text at all; skip the full marker search for them.
                lowered = data.lower()
                if any(anchor in lowered for anchor in _ANCHORS):
                    version |= _VERSION.search(data) is not None
                    for marker in _IMPLEMENTATION + _REFERENCES:
                        if marker in found:
                            continue
                        offset = data.find(marker)
                        if offset >= 0:
                            found.add(marker)
                            left = max(data.rfind(b"\0", 0, offset), offset - 100) + 1
                            right = data.find(b"\0", offset)
                            right = min(right if right >= 0 else len(data), offset + 200)
                            excerpts.append(data[left:right].decode(errors="replace"))
                previous = data[-512:]
                chunk = stream.read(_CHUNK)
            if found or version:
                strong = sorted(marker.decode() for marker in found if marker in _IMPLEMENTATION)
                item = {
                    "path": path,
                    "size": size,
                    "sha256": digest.hexdigest(),
                    "implementation_markers": strong,
                    "version_identification": version,
                    "references": sorted(marker.decode() for marker in found if marker in _REFERENCES),
                    "excerpts": excerpts,
                }
                self.report["findings" if strong or version else "references"].append(item)
        elif (
            header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"\x1f\x8b", b"\xfd7zXZ\0", b"BZh", b"\x28\xb5\x2f\xfd"))
            or header[257:262] == b"ustar"
        ):
            self.report["archives"] += 1
            if depth >= 32:
                self.report["errors"].append({"path": path, "error": "Archive nesting exceeds 32 levels"})
                return
            try:
                if header.startswith(b"PK"):
                    with tempfile.TemporaryFile() as spool:
                        spool.write(header)
                        while chunk := stream.read(_CHUNK):
                            spool.write(chunk)
                        spool.seek(0)
                        with zipfile.ZipFile(spool) as archive:
                            for member in archive.infolist():
                                if not member.is_dir():
                                    with archive.open(member) as inner:
                                        self.file(inner, path + "!" + member.filename, member.file_size, depth + 1)
                elif header.startswith((b"\x1f\x8b", b"\xfd7zXZ\0", b"BZh", b"\x28\xb5\x2f\xfd")):
                    reader = _Reader(stream, header)
                    with ExitStack() as stack:
                        if header.startswith(b"\x1f\x8b"):
                            decoded = stack.enter_context(gzip.GzipFile(fileobj=reader))
                        elif header.startswith(b"\xfd7zXZ\0"):
                            decoded = stack.enter_context(lzma.LZMAFile(reader))
                        elif header.startswith(b"BZh"):
                            decoded = stack.enter_context(bz2.BZ2File(reader))
                        else:
                            import zstandard

                            decoded = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(reader))
                        self.file(decoded, path + "!decompressed", -1, depth + 1)
                        while decoded.read(_CHUNK):
                            pass  # Also validate trailing compressed data and checksums.
                else:
                    with tarfile.open(fileobj=_Reader(stream, header), mode="r|", bufsize=1024 * 1024) as archive:
                        self.tar(archive, path + "!", depth + 1)
            except Exception as exc:
                self.report["errors"].append({"path": path, "error": str(exc)})

        elif header.startswith(_EXTERNAL_ARCHIVES):
            try:
                self.external_archive(_Reader(stream, header), path, depth)
            except Exception as exc:
                self.report["errors"].append({"path": path, "error": str(exc)})
        elif header.startswith(_UNSUPPORTED_ARCHIVES):
            self.report["errors"].append(
                {"path": path, "error": "Unsupported archive format; cannot certify its contents"}
            )

    def external_archive(self, stream: BinaryIO, path: str, depth: int):
        """Decode 7z/RAR/CAB/cpio assets with the system libarchive, including Substance archives."""
        self.report["archives"] += 1
        if depth >= 32:
            raise ValueError("Archive nesting exceeds 32 levels")
        # Some old Substance archives are valid 7z 0.3 but not readable by libarchive.
        # Accept only independently unpacked, reviewed content hashes recorded above.
        digest = hashlib.sha256()
        with tempfile.TemporaryFile() as spool:
            while chunk := stream.read(_CHUNK):
                digest.update(chunk)
                spool.write(chunk)
            checksum = digest.hexdigest()
            if checksum in _REVIEWED_ASSETS:
                self.report["reviewed_assets"].append({"path": path, "sha256": checksum, **_REVIEWED_ASSETS[checksum]})
                return
            spool.seek(0)
            self._decode_external_archive(spool, path, depth)

    def _decode_external_archive(self, stream: BinaryIO, path: str, depth: int):
        """Inspect an external archive after handling exact reviewed material assets."""
        library = ctypes.CDLL(ctypes.util.find_library("archive") or "libarchive.so.13")
        pointer = ctypes.c_void_p
        signatures = (
            ("archive_read_new", pointer, []),
            ("archive_read_support_filter_all", ctypes.c_int, [pointer]),
            ("archive_read_support_format_all", ctypes.c_int, [pointer]),
            ("archive_read_open_filename", ctypes.c_int, [pointer, ctypes.c_char_p, ctypes.c_size_t]),
            ("archive_read_next_header", ctypes.c_int, [pointer, ctypes.POINTER(pointer)]),
            ("archive_entry_pathname", ctypes.c_char_p, [pointer]),
            ("archive_entry_size", ctypes.c_longlong, [pointer]),
            ("archive_entry_filetype", ctypes.c_uint, [pointer]),
            ("archive_read_data", ctypes.c_ssize_t, [pointer, pointer, ctypes.c_size_t]),
            ("archive_error_string", ctypes.c_char_p, [pointer]),
            ("archive_read_free", ctypes.c_int, [pointer]),
        )
        for name, result, arguments in signatures:
            function = getattr(library, name)
            function.restype = result
            function.argtypes = arguments
        with tempfile.NamedTemporaryFile() as temporary:
            while chunk := stream.read(_CHUNK):
                temporary.write(chunk)
            temporary.flush()
            archive = library.archive_read_new()
            if not archive:
                raise MemoryError("Cannot allocate libarchive reader")
            try:
                library.archive_read_support_filter_all(archive)
                library.archive_read_support_format_all(archive)
                if library.archive_read_open_filename(archive, os.fsencode(temporary.name), 1024 * 1024) != 0:
                    raise OSError(library.archive_error_string(archive).decode(errors="replace"))
                entry = pointer()
                while True:
                    status = library.archive_read_next_header(archive, ctypes.byref(entry))
                    if status == 1:  # ARCHIVE_EOF
                        break
                    if status != 0:
                        raise OSError(library.archive_error_string(archive).decode(errors="replace"))
                    name = library.archive_entry_pathname(entry).decode(errors="replace")
                    if library.archive_entry_filetype(entry) == stat.S_IFREG:
                        reader = _ArchiveReader(library, archive)
                        self.file(reader, path + "!" + name, library.archive_entry_size(entry), depth + 1)
                        while reader.read(_CHUNK):
                            pass
            finally:
                library.archive_read_free(archive)

    def ar(self, stream: BinaryIO, path: str, depth: int):
        """Inspect static-library/deb members, including compressed data.tar members."""
        self.report["archives"] += 1
        if depth >= 32:
            raise ValueError("Archive nesting exceeds 32 levels")
        stream.read(8)
        names = b""
        while header := stream.read(60):
            if len(header) != 60 or header[58:] != b"`\n":
                raise ValueError("Invalid ar member header")
            size = int(header[48:58])
            if size < 0:
                raise ValueError("Invalid negative ar member size")
            member = _MemberReader(stream, size)
            name = header[:16].decode(errors="replace").strip()
            if name == "//":
                names = member.read()
            elif name not in ("/", "/SYM64/"):
                if name.startswith("#1/"):
                    name = member.read(int(name[3:])).decode(errors="replace").rstrip("\0")
                elif name.startswith("/") and name[1:].isdigit():
                    name = names[int(name[1:]) :].split(b"/\n", 1)[0].decode(errors="replace")
                else:
                    name = name.rstrip("/")
                self.file(member, path + "!" + name, member.remaining, depth + 1)
            while member.read(_CHUNK):
                pass
            if size % 2 and len(stream.read(1)) != 1:
                raise ValueError("Truncated ar padding")

    def tar(self, archive: tarfile.TarFile, prefix: str, depth: int = 0):
        """Inspect regular archive members and named payload links without extracting paths."""
        for member in archive:
            path = prefix + member.name
            if member.isfile():
                self.file(archive.extractfile(member), path, member.size, depth)
            elif (member.issym() or member.islnk()) and _PAYLOAD_NAME.search(path):
                self.report["findings"].append({"path": path, "reason": "FFmpeg/libav link", "target": member.linkname})

    def tree(self, root: Path, prefix: str = ""):
        """Inspect a filesystem tree, collecting read errors instead of silently skipping files."""

        def walk_error(exc):
            self.report["errors"].append({"path": str(root), "error": str(exc)})

        for folder, _, files in os.walk(root, followlinks=False, onerror=walk_error):
            for name in files:
                filename = Path(folder) / name
                path = prefix + str(filename.relative_to(root))
                try:
                    mode = filename.lstat().st_mode
                    if stat.S_ISREG(mode):
                        with filename.open("rb") as stream:
                            self.file(stream, path, filename.stat().st_size)
                    elif stat.S_ISLNK(mode) and _PAYLOAD_NAME.search(path):
                        self.report["findings"].append(
                            {"path": path, "reason": "FFmpeg/libav link", "target": os.readlink(filename)}
                        )
                except Exception as exc:
                    self.report["errors"].append({"path": path, "error": str(exc)})

    def layers(self, info: dict):
        """Read all immutable overlay2 directories associated with an inspected image."""
        graph = info["GraphDriver"]
        if graph["Name"] != "overlay2":
            raise ValueError("The layer-directory worker requires overlay2")
        lower = graph["Data"].get("LowerDir", "")
        roots = list(reversed(lower.split(":"))) if lower else []
        roots.append(graph["Data"]["UpperDir"])
        expected = info["RootFS"]["Layers"]
        if len(roots) != len(expected):
            raise ValueError("Image layer-directory coverage does not match RootFS")
        store = Path(roots[-1]).parent.parent.resolve(strict=True)
        self.report.update(image_id=info["Id"], architecture=info["Architecture"], expected_layers=expected)
        for root, digest in zip(roots, expected):
            directory = Path(root).resolve(strict=True)
            if not directory.is_relative_to(store) or directory.name != "diff":
                raise ValueError(f"Image layer outside the read-only store: {root}")
            self.tree(directory, digest + ":")
            self.report["layers"].append(digest)
            print(f"Scanned layer {len(self.report['layers'])}/{len(expected)}", flush=True)

    def image(self, image: str):
        """Inspect a local image without executing its application or native dependencies."""
        info = json.loads(subprocess.check_output(["docker", "image", "inspect", image], text=True))[0]
        self.report.update(
            image_id=info["Id"], architecture=info["Architecture"], expected_layers=info["RootFS"]["Layers"]
        )
        venv = next(
            (entry.split("=", 1)[1] for entry in info["Config"].get("Env", []) if entry.startswith("VIRTUAL_ENV=")), ""
        )
        if info.get("GraphDriver", {}).get("Name") == "overlay2" and venv:
            store = Path(info["GraphDriver"]["Data"]["UpperDir"]).parent.parent
            with tempfile.TemporaryDirectory(prefix="ffmpeg-scan-") as temporary:
                directory = Path(temporary)
                (directory / "image.json").write_text(json.dumps(info))
                output = directory / "report.json"
                output.touch()
                command = [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--user",
                    "0",
                    "--entrypoint",
                    venv + "/bin/python",
                    "--mount",
                    f"type=bind,source={store},target={store},readonly",
                    "--mount",
                    f"type=bind,source={Path(__file__).resolve()},target=/check_ffmpeg.py,readonly",
                    "--mount",
                    f"type=bind,source={directory},target=/scan",
                    info["Id"],
                    "/check_ffmpeg.py",
                    "--layers-json",
                    "/scan/image.json",
                    "--output",
                    "/scan/report.json",
                ]
                result = subprocess.run(command)
                if not output.stat().st_size:
                    raise RuntimeError(f"Layer scanner failed before producing a report (exit {result.returncode})")
                self.report = json.loads(output.read_text())
                if result.returncode not in (0, 1) or self.report.get("image_id") != info["Id"]:
                    raise RuntimeError("Layer scanner failed or returned the wrong image identity")
                if result.returncode and not (self.report["findings"] or self.report["errors"]):
                    raise RuntimeError("Layer scanner exited unsuccessfully without an explanation")
            return
        process = subprocess.Popen(["docker", "image", "save", info["Id"]], stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=1024 * 1024) as outer:
                for member in outer:
                    if not member.isfile():
                        continue
                    stream = outer.extractfile(member)
                    header = stream.read(512)
                    if not (
                        header[257:262] == b"ustar"
                        or header == b"\0" * 512
                        or header.startswith((b"\x1f\x8b", b"\x28\xb5\x2f\xfd"))
                    ):
                        continue
                    decoded = _Reader(stream, header)
                    if header.startswith(b"\x1f\x8b"):
                        decoded = gzip.GzipFile(fileobj=decoded)
                    elif header.startswith(b"\x28\xb5\x2f\xfd"):
                        import zstandard

                        decoded = zstandard.ZstdDecompressor().stream_reader(decoded)
                    digest = hashlib.sha256()
                    reader = _Reader(decoded, digest=digest)
                    with tarfile.open(fileobj=reader, mode="r|", bufsize=1024 * 1024) as archive:
                        self.tar(archive, member.name + ":")
                    while reader.read(_CHUNK):
                        pass
                    self.report["layers"].append("sha256:" + digest.hexdigest())
            if process.wait() != 0:
                raise RuntimeError("docker image save failed")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                process.wait()
        if set(self.report["layers"]) != set(info["RootFS"]["Layers"]):
            raise ValueError("Image archive coverage does not match RootFS layers")


def main() -> int:
    """Write an inspection report and fail on payload findings or incomplete inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Local Docker image; inspect every distributed layer")
    source.add_argument("--root", type=Path, help="Extracted artifact directory")
    source.add_argument("--layers-json", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True, help="JSON report (also written on failure)")
    args = parser.parse_args()
    scanner = Scanner()
    try:
        if args.image:
            scanner.image(args.image)
        elif args.layers_json:
            scanner.layers(json.loads(args.layers_json.read_text()))
        else:
            if not args.root.is_dir():
                raise ValueError(f"Artifact directory does not exist: {args.root}")
            scanner.tree(args.root)
    except Exception as exc:
        scanner.report["errors"].append({"error": str(exc)})
    report = scanner.report
    report["status"] = "failed" if report["findings"] or report["errors"] else "passed"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"FFmpeg inspection {report['status']}: {report['native_files']} native files, "
        f"{len(report['findings'])} findings, {len(report['errors'])} errors, "
        f"{len(report['references'])} textual-reference candidates. Report: {args.output}"
    )
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
