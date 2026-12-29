# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inspect every Docker layer or an extracted tree for bundled native dependencies.

Run with uv run --no-project --with-requirements tools/bundled_dependencies.txt tools/check_bundled_dependencies.py.
The scanner reads image bytes without executing them. Signatures are evidence, not proof of absence.
"""

from __future__ import annotations

import argparse
import bz2
import ctypes
import gzip
import hashlib
import json
import lzma
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import BinaryIO

import hyperscan
import tomllib
import zstandard
from elftools.elf.elffile import ELFFile
from libarchive import ffi
from libarchive.read import new_archive_read

POLICY = tomllib.loads(Path(__file__).with_name("bundled_dependencies.toml").read_text())
CHUNK = 4 * 1024 * 1024
ARCHIVES = (
    b"!<arch>\n",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"7z\xbc\xaf\x27\x1c",
    b"Rar!\x1a\x07",
    b"MSCF",
    b"070701",
    b"070702",
)
DECODERS = {
    b"\x1f\x8b": lambda stream: gzip.GzipFile(fileobj=stream),
    b"\xfd7zXZ\0": lzma.LZMAFile,
    b"BZh": bz2.BZ2File,
    b"\x28\xb5\x2f\xfd": zstandard.ZstdDecompressor().stream_reader,
}


def decoder_for(header: bytes):
    """Choose a decompressor from the content, independent of the file extension."""
    return next((fn for magic, fn in DECODERS.items() if header.startswith(magic)), None)


class Reader:
    """Replay a probed header and optionally hash all bytes of an archive stream."""

    def __init__(self, stream: BinaryIO, prefix: bytes = b"", digest=None):
        self.stream = stream
        self.prefix = prefix
        self.digest = digest

    def read(self, size: int = -1) -> bytes:
        data, self.prefix = (self.prefix, b"") if size < 0 else (self.prefix[:size], self.prefix[size:])
        if size < 0 or len(data) < size:
            data += self.stream.read(-1 if size < 0 else size - len(data))
        if self.digest is not None:
            self.digest.update(data)
        return data


def archive_members(stream: BinaryIO):
    """Read raw status codes because libarchive-c otherwise logs checksum warnings as success."""
    with new_archive_read(filter_name="none") as archive:
        # Python buffering can put the underlying descriptor ahead of the logical position.
        fd = stream.fileno()
        os.lseek(fd, 0, os.SEEK_SET)
        status = ffi.read_open_fd(archive, fd, 65536)
        if status != ffi.ARCHIVE_OK:
            raise ffi.archive_error(archive, status)
        entry = ctypes.c_void_p()
        buffer = ctypes.create_string_buffer(65536)
        while (status := ffi.read_next_header(archive, ctypes.byref(entry))) != ffi.ARCHIVE_EOF:
            if status != ffi.ARCHIVE_OK:
                raise ffi.archive_error(archive, status)
            if stat.S_ISDIR(ffi.entry_filetype(entry)):
                continue
            name = os.fsdecode(ffi.entry_pathname(entry))
            link = ffi.entry_symlink(entry) or ffi.entry_hardlink(entry)
            if link:
                yield name, None, os.fsdecode(link)
                continue
            with tempfile.SpooledTemporaryFile(max_size=CHUNK) as member:
                while count := ffi.read_data(archive, buffer, len(buffer)):
                    if count < 0:
                        raise ffi.archive_error(archive, count)
                    member.write(buffer[:count])
                member.seek(0)
                yield name, member, None


def imported_markers(binary: BinaryIO, markers: list[str]) -> set[str]:
    """An ELF import or DT_NEEDED entry alone doesn't establish that the library was bundled."""
    elf = ELFFile(binary)
    symbols = elf.get_section_by_name(".dynsym")
    imports = {sym.name for sym in symbols.iter_symbols() if sym["st_shndx"] == "SHN_UNDEF"} if symbols else set()
    dynamic = elf.get_section_by_name(".dynamic")
    if dynamic:
        for tag in dynamic.iter_tags("DT_NEEDED"):
            imports.update(text for text in markers if tag.needed.startswith(text.lower().rstrip("_")))
    return imports


class Scanner:
    """Scan each file once against all configured signatures."""

    def __init__(self) -> None:
        self.report = {"files": 0, "native_files": 0, "native_bytes": 0, "archives": 0}
        self.report.update(layers=[], reviewed_assets=[], findings=[], references=[], errors=[])
        self.rules = POLICY["dependencies"]
        self.names = {name: re.compile(rule["filename"], re.I) for name, rule in self.rules.items()}
        self.patterns = []
        expressions = []
        for name, rule in self.rules.items():
            for text in rule["markers"] + rule["symbols"] + rule["libraries"] + rule["references"]:
                self.patterns.append((name, text))
                expressions.append(re.escape(text).encode())
            self.patterns.append((name, rule["version"]))
            expressions.append(rule["version"].encode())
        self.db = hyperscan.Database()
        ids = list(range(len(expressions)))
        self.db.compile(expressions=expressions, ids=ids, flags=[hyperscan.HS_FLAG_SINGLEMATCH] * len(ids))

    def native(self, binary: BinaryIO, path: str, header: bytes) -> None:
        """Scan signatures in one pass. Only matching ELF candidates need their symbol tables read."""
        self.report["native_files"] += 1
        digest = hashlib.sha256()
        hits = {}
        previous = b""

        def record(index, start, end, flags, context):
            name, text = self.patterns[index]
            excerpt = data[max(0, end - 64) : end + 64].strip(b"\0").decode(errors="replace")
            hits.setdefault(name, {}).setdefault(text, excerpt)

        while chunk := binary.read(CHUNK):
            digest.update(chunk)
            data = previous + chunk
            self.db.scan(data, match_event_handler=record)
            previous = data[-512:]
        size = binary.tell()
        self.report["native_bytes"] += size
        for name, matches in hits.items():
            rule = self.rules[name]
            version = rule["version"] in matches
            strong = matches.keys() - rule["references"] - {rule["version"]}
            if strong and header.startswith((b"\x7fELF\x01", b"\x7fELF\x02")):
                strong -= imported_markers(binary, rule["libraries"])
            result = "findings" if strong or version else "references"
            self.report[result].append(
                {
                    "dependency": name,
                    "path": path,
                    "size": size,
                    "sha256": digest.hexdigest(),
                    "implementation_markers": sorted(strong),
                    "version_identification": version,
                    "references": sorted(matches.keys() - strong - {rule["version"]}),
                    "excerpts": list(matches.values()),
                }
            )

    def file(
        self, stream: BinaryIO | None, path: str, depth: int = 0, target: str | None = None, *, streaming: bool = False
    ) -> None:
        """Visit a file or link without ever following archive paths."""
        for name, pattern in self.names.items():
            if pattern.search(path) and not path.endswith((".py", ".pyc", ".pyi")):
                self.report["findings"].append(
                    dict(path=path, dependency=name, reason="Payload filename", target=target)
                )
        if stream is None:
            return
        self.report["files"] += 1
        header = stream.read(512)
        native = header.startswith((b"\x7fELF", b"MZ", b"\0asm", b"BC\xc0\xde"))
        if header.startswith((b"\x04\x22\x4d\x18", b"\x1f\x9d", b"hsqs")):
            raise ValueError(f"Unsupported archive format at {path}")
        decoder = decoder_for(header)
        if not native:
            if not decoder and not header.startswith(ARCHIVES) and header[257:262] != b"ustar":
                return
            if depth >= 32:
                raise ValueError(f"Archive nesting exceeds 32 levels at {path}")
            self.report["archives"] += 1
        if decoder:
            with decoder(Reader(stream, header)) as decoded:
                self.file(decoded, path + "!decompressed", depth + 1, streaming=True)
                while decoded.read(CHUNK):
                    pass
            return
        # Only forward-only input (Docker layers and compressed streams) needs a seekable copy.
        with tempfile.SpooledTemporaryFile(max_size=CHUNK) if streaming else nullcontext(stream) as src:
            if streaming:
                src.write(header)
                shutil.copyfileobj(stream, src, CHUNK)
            src.seek(0)
            if native:
                self.native(src, path, header)
                return
            if header.startswith(b"7z"):
                checksum = hashlib.file_digest(src, "sha256").hexdigest()
                if checksum in POLICY["reviewed_assets"]:
                    self.report["reviewed_assets"].append(
                        dict(path=path, sha256=checksum, **POLICY["reviewed_assets"][checksum])
                    )
                    return
                src.seek(0)
            for name, member, link in archive_members(src):
                self.file(member, path + "!" + name, depth + 1, link)

    def tar(self, archive: tarfile.TarFile, prefix: str) -> None:
        """Stream Docker layers without materializing a second copy of the image."""
        for member in archive:
            if member.isfile():
                self.file(archive.extractfile(member), prefix + member.name, streaming=True)
            elif member.issym() or member.islnk():
                self.file(None, prefix + member.name, target=member.linkname)

    def tree(self, root: Path) -> None:
        """Inspect a filesystem tree, collecting read errors instead of silently skipping files."""

        def walk_error(exc):
            self.report["errors"].append({"path": str(root), "error": str(exc)})

        for folder, _, files in os.walk(root, followlinks=False, onerror=walk_error):
            for name in files:
                filename = Path(folder) / name
                path = str(filename.relative_to(root))
                try:
                    mode = filename.lstat().st_mode
                    if stat.S_ISREG(mode):
                        with filename.open("rb") as stream:
                            self.file(stream, path)
                    elif stat.S_ISLNK(mode):
                        self.file(None, path, target=os.readlink(filename))
                except Exception as exc:
                    self.report["errors"].append({"path": path, "error": str(exc)})

    def image(self, image: str) -> None:
        """Inspect a local image without executing its application or native dependencies."""
        info = json.loads(subprocess.check_output(["docker", "image", "inspect", image], text=True))[0]
        self.report.update(
            image_id=info["Id"], architecture=info["Architecture"], expected_layers=info["RootFS"]["Layers"]
        )
        with subprocess.Popen(["docker", "image", "save", info["Id"]], stdout=subprocess.PIPE) as process:
            self.layers(process.stdout)
        if process.returncode:
            raise RuntimeError("docker image save failed")
        if set(self.report["layers"]) != set(info["RootFS"]["Layers"]):
            raise ValueError("Image archive coverage does not match RootFS layers")

    def layers(self, stream: BinaryIO) -> None:
        """Hash uncompressed Docker layers including the bytes beyond the TAR end marker."""
        with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as outer:
            for member in outer:
                if not member.isfile():
                    continue
                blob = outer.extractfile(member)
                header = blob.read(512)
                decoder = decoder_for(header)
                if not decoder and header[257:262] != b"ustar" and header != b"\0" * 512:
                    continue
                layer = Reader(blob, header)
                decoded = decoder(layer) if decoder else layer
                digest = hashlib.sha256()
                reader = Reader(decoded, digest=digest)
                with tarfile.open(fileobj=reader, mode="r|", bufsize=1024 * 1024) as archive:
                    self.tar(archive, member.name + ":")
                while reader.read(CHUNK):
                    pass
                self.report["layers"].append("sha256:" + digest.hexdigest())


def main() -> int:
    """Write an inspection report and fail on payload findings or incomplete inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Local Docker image; inspect every distributed layer")
    source.add_argument("--root", type=Path, help="Extracted artifact directory")
    parser.add_argument("--output", type=Path, required=True, help="JSON report (also written on failure)")
    args = parser.parse_args()
    scanner = Scanner()
    try:
        if args.image:
            scanner.image(args.image)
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
        f"Dependency inspection {report['status']}: {report['native_files']} native files, "
        f"{len(report['findings'])} findings, {len(report['errors'])} errors, "
        f"{len(report['references'])} textual-reference candidates. Report: {args.output}"
    )
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
