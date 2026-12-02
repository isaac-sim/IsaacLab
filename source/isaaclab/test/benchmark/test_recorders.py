# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for benchmark recorder classes."""

import builtins
import sys
import types

import pytest
import torch

from isaaclab.benchmark.capture import capture_hardware, capture_resources, capture_versions
from isaaclab.benchmark.recorders.record_cpu_info import CPUInfoRecorder
from isaaclab.benchmark.recorders.record_gpu_info import GPUInfoRecorder
from isaaclab.benchmark.recorders.record_memory_info import MemoryInfoRecorder
from isaaclab.benchmark.recorders.record_version_info import VersionInfoRecorder

# Benchmark tests run in the nightly tier.
pytestmark = [pytest.mark.benchmark, pytest.mark.nightly]


def _versions(recorder: VersionInfoRecorder) -> dict:
    """Package versions as the schema capture reads them from the recorder metadata."""
    metadata = {entry.name: entry.data for entry in recorder.get_data().metadata}
    return {name.removesuffix("_version"): data for name, data in metadata.items() if name.endswith("_version")}


def test_real_recorders_feed_the_schema_capture():
    """The capture reads recorder output by name, so a renamed measurement would silently read as a default."""
    recorders = {
        "CPUInfo": CPUInfoRecorder(),
        "GPUInfo": GPUInfoRecorder(),
        "MemoryInfo": MemoryInfoRecorder(),
        "VersionInfo": VersionInfoRecorder(),
    }
    for _ in range(3):
        for recorder in recorders.values():
            recorder.update()
    benchmark = types.SimpleNamespace(_manual_recorders=recorders)

    hardware = capture_hardware(benchmark)
    assert hardware.cpu_count > 0 and hardware.cpu_name != "unknown" and hardware.ram_gb > 0
    assert len(hardware.gpu_devices) == torch.cuda.device_count()
    resources = capture_resources(benchmark)
    assert 0 < resources.ram_gb.mean <= resources.ram_gb.peak
    if torch.cuda.is_available():
        assert resources.gpu_mem_gb.peak > 0
    versions = capture_versions(benchmark)
    assert versions.isaaclab != "unknown" and versions.torch == torch.__version__


# ==============================================================================
# CPUInfoRecorder Tests
# ==============================================================================


# ==============================================================================
# GPUInfoRecorder Tests
# ==============================================================================


class TestGPUInfoRecorder:
    """Tests for GPUInfoRecorder."""

    @pytest.fixture
    def recorder(self):
        """Create a GPUInfoRecorder fixture."""
        return GPUInfoRecorder()

    def test_mem_peak_tracks_running_max(self, monkeypatch):
        """Feed the recorder a scripted memory sequence; peak must match the max."""
        import torch

        from isaaclab.benchmark.recorders.record_gpu_info import GPUInfoRecorder

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

        class _FakeProps:
            name = "FakeGPU"
            total_memory = 80 * 1024**3
            major = 9
            minor = 0
            multi_processor_count = 132

        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: _FakeProps())

        rec = GPUInfoRecorder()
        mem_peak_rows = [m for m in rec.get_data().measurements if "Memory" in m.name and "peak" in m.name.lower()]
        assert mem_peak_rows, "expected a GPU memory peak row before any update"
        assert mem_peak_rows[0].value == 0.0

        # Bypass nvml / nvidia-smi entirely and drive memory_allocated.
        scripted_mem = iter([10 * 1024**3, 50 * 1024**3, 30 * 1024**3])  # 10 GB, 50 GB, 30 GB
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i: next(scripted_mem))
        rec._nvml_available = False
        rec._nvidia_smi_available = False

        for _ in range(3):
            rec.update()

        data = rec.get_data()
        mem_peak_rows = [m for m in data.measurements if "Memory" in m.name and "peak" in m.name.lower()]
        assert mem_peak_rows, "expected a GPU memory peak row"
        # 50 GB is the max.
        assert mem_peak_rows[0].value == 50.0, f"expected 50.0 GB peak, got {mem_peak_rows[0].value}"


# ==============================================================================
# MemoryInfoRecorder Tests
# ==============================================================================


class TestMemoryInfoRecorder:
    """Tests for MemoryInfoRecorder."""

    @pytest.fixture
    def recorder(self):
        """Create a MemoryInfoRecorder fixture."""
        return MemoryInfoRecorder()

    def test_rss_peak_tracks_running_max(self, monkeypatch):
        """Test that RSS peak tracks the running maximum and Welford stats match the samples."""
        import psutil

        from isaaclab.benchmark.recorders.record_memory_info import MemoryInfoRecorder

        # Scripted RSS sequence; peak must equal the max seen so far.
        scripted_values = [100 * 1024**3, 200 * 1024**3, 150 * 1024**3]  # bytes
        scripted_iter = iter(scripted_values)

        class _FakeMemInfo:
            def __init__(self, rss):
                self.rss = rss
                self.vms = rss  # mirror so VMS also moves

        def _fake_memory_info(self):  # noqa: ARG001 — bound method, self is the process
            return _FakeMemInfo(next(scripted_iter))

        monkeypatch.setattr(psutil.Process, "memory_info", _fake_memory_info)

        rec = MemoryInfoRecorder()
        rss_peak = next(m for m in rec.get_data().measurements if m.name == "System Memory RSS peak")
        assert rss_peak.value == 0.0

        rec.update()
        runtime = rec._memory_runtime_info
        # A single sample has no spread.
        assert runtime["rss_std"] == 0
        assert runtime["vms_std"] == 0
        for _ in scripted_values[1:]:
            rec.update()

        # Mean of 100/200/150 GiB is 150 GiB; the sample standard deviation is 50 GiB.
        runtime = rec._memory_runtime_info
        assert runtime["rss_mean"] == pytest.approx(150 * 1024**3)
        assert runtime["rss_std"] == pytest.approx(50 * 1024**3)

        data = rec.get_data()
        rss_peak = next(m for m in data.measurements if m.name == "System Memory RSS peak")
        # The recorder emits GB; input was in bytes. 200 GiB -> 200.0 after rounding.
        assert rss_peak.value == 200.0, f"expected peak=200.0 GB, got {rss_peak.value}"

        vms_peak = next(m for m in data.measurements if m.name == "System Memory VMS peak")
        assert vms_peak.value == 200.0


# ==============================================================================
# VersionInfoRecorder Tests
# ==============================================================================


class TestVersionInfoRecorder:
    """Tests for VersionInfoRecorder."""

    @pytest.fixture
    def recorder(self):
        """Create a VersionInfoRecorder fixture."""
        return VersionInfoRecorder()

    @pytest.mark.parametrize("versions_by_distribution", [{"ovrtx": "0.3.1", "ovphysx": "0.5.9"}, {}])
    def test_captures_renderer_runtime_versions(self, monkeypatch, versions_by_distribution):
        """Renderer runtime versions are recorded when installed and null otherwise."""
        monkeypatch.setattr(
            VersionInfoRecorder,
            "_get_pkg_version",
            lambda _self, distribution: versions_by_distribution.get(distribution),
        )

        recorder = VersionInfoRecorder()
        versions = _versions(recorder)
        metadata = {entry.name: entry.data for entry in recorder.get_data().metadata}
        for distribution in ("ovrtx", "ovphysx"):
            assert versions[distribution] == versions_by_distribution.get(distribution)
            assert metadata[f"{distribution}_version"] == versions_by_distribution.get(distribution)

    def test_captures_active_kit_versions(self, monkeypatch, tmp_path):
        """Test that versions are captured from an active Kit runtime."""
        isaac_path = tmp_path / "isaacsim"
        isaac_path.mkdir()
        (isaac_path / "VERSION").write_text("6.0.0-test")
        monkeypatch.setenv("ISAAC_PATH", str(isaac_path))

        omni = types.ModuleType("omni")
        kit = types.ModuleType("omni.kit")
        app = types.ModuleType("omni.kit.app")
        app.get_app = lambda: types.SimpleNamespace(get_build_version=lambda: "110.1.1-test")
        omni.kit = kit
        kit.app = app
        monkeypatch.setitem(sys.modules, "omni", omni)
        monkeypatch.setitem(sys.modules, "omni.kit", kit)
        monkeypatch.setitem(sys.modules, "omni.kit.app", app)

        versions = _versions(VersionInfoRecorder())

        assert versions["kit"] == "110.1.1-test"
        assert versions["isaacsim"] == "6.0.0-test"

    def test_captures_isaacsim_version_without_isaac_path(self, monkeypatch):
        """Test that an active Kit runtime provides the Isaac Sim application version."""
        monkeypatch.delenv("ISAAC_PATH", raising=False)

        omni = types.ModuleType("omni")
        kit = types.ModuleType("omni.kit")
        app = types.ModuleType("omni.kit.app")
        app.get_app = lambda: types.SimpleNamespace(get_kit_version=lambda: "110.1.1-test")
        omni.kit = kit
        kit.app = app
        isaacsim = types.ModuleType("isaacsim")
        core = types.ModuleType("isaacsim.core")
        version = types.ModuleType("isaacsim.core.version")
        version.get_version = lambda: ("6.0.0", "rc.59", "6", "0", "0", "rc", "59", "main.0.test")
        isaacsim.core = core
        core.version = version
        monkeypatch.setitem(sys.modules, "omni", omni)
        monkeypatch.setitem(sys.modules, "omni.kit", kit)
        monkeypatch.setitem(sys.modules, "omni.kit.app", app)
        monkeypatch.setitem(sys.modules, "isaacsim", isaacsim)
        monkeypatch.setitem(sys.modules, "isaacsim.core", core)
        monkeypatch.setitem(sys.modules, "isaacsim.core.version", version)
        monkeypatch.setitem(sys.modules, "carb", types.ModuleType("carb"))

        versions = _versions(VersionInfoRecorder())

        assert versions["isaacsim"] == "6.0.0-rc.59+main.0.test"

    def test_records_null_kit_versions_without_active_kit(self, monkeypatch):
        """Test that Kit versions are null when no Kit runtime is active."""
        monkeypatch.delenv("ISAAC_PATH", raising=False)

        omni = types.ModuleType("omni")
        kit = types.ModuleType("omni.kit")
        app = types.ModuleType("omni.kit.app")
        app.get_app = lambda: None
        omni.kit = kit
        kit.app = app
        isaacsim = types.ModuleType("isaacsim")
        isaacsim.__version__ = "should-not-be-recorded"
        carb = types.ModuleType("carb")
        monkeypatch.setitem(sys.modules, "omni", omni)
        monkeypatch.setitem(sys.modules, "isaacsim", isaacsim)
        monkeypatch.setitem(sys.modules, "carb", carb)
        monkeypatch.setitem(sys.modules, "omni.kit", kit)
        monkeypatch.setitem(sys.modules, "omni.kit.app", app)

        versions = _versions(VersionInfoRecorder())

        assert versions["kit"] is None
        assert versions["isaacsim"] is None

    def test_records_null_kit_versions_without_importing_kit(self, monkeypatch):
        """Test that Kitless runs do not import the Kit application module."""
        monkeypatch.delenv("ISAAC_PATH", raising=False)
        for module_name in ("omni.kit.app", "omni.kit", "omni"):
            monkeypatch.delitem(sys.modules, module_name, raising=False)

        kit_imports = []
        original_import = builtins.__import__

        def import_without_kit(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "omni.kit.app":
                kit_imports.append(name)
                raise AssertionError("Kit must not be imported for Kitless runs")
            return original_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", import_without_kit)

        versions = _versions(VersionInfoRecorder())

        assert kit_imports == []
        assert versions["kit"] is None
        assert versions["isaacsim"] is None
