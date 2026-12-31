# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Execute source-provenance checks against distinct checkout and cached code."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

if __package__:
    from .source_revision import prepare_manifest
else:
    from source_revision import prepare_manifest

LAUNCHER = Path(__file__).with_name("source_revision.py")
TASK = Path("source/isaaclab_tasks/isaaclab_tasks/fixture_task.py")
IMPORT_MAP = TASK.with_name("__init__.pyi")
RUNTIME_MODULE = "isaaclab.benchmark.entrypoints.runtime"
RUNTIME_PATH = Path("source/isaaclab/isaaclab/benchmark/entrypoints/runtime.py")
TIMER_PATH = Path("source/isaaclab/isaaclab/utils/timer.py")


class SourceRevisionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.checkout = self.directory / "checkout"
        self.checkout.mkdir()
        self._git("init", "--quiet")
        self._write(".gitignore", "__pycache__/\n")
        for name in (
            "source/isaaclab/isaaclab/__init__.py",
            "source/isaaclab/isaaclab/benchmark/__init__.py",
            "source/isaaclab/isaaclab/benchmark/entrypoints/__init__.py",
            "source/isaaclab/isaaclab/utils/__init__.py",
            "source/isaaclab_tasks/isaaclab_tasks/__init__.py",
        ):
            self._write(name, "")
        self._write("source/isaaclab/isaaclab/benchmark/__init__.pyi", "from .entrypoints.runtime import run\n")
        self._write(TIMER_PATH, "FPS = 100.0\n")
        self._write(
            "source/isaaclab/isaaclab/cli/__init__.py",
            """
            import sys

            def cli():
                from isaaclab.benchmark.entrypoints import runtime
                runtime.run(sys.argv[1:])
            """,
        )
        self._write(
            "source/isaaclab/isaaclab/benchmark/entrypoints/runtime.py",
            """
            import json
            import sys
            from pathlib import Path

            def run(argv):
                from isaaclab.utils.timer import FPS
                from isaaclab_tasks import fixture_task
                sys.modules["isaaclab_tasks.deprecated_fixture_task"] = fixture_task
                marker = fixture_task.observed()
                output = Path(argv[argv.index("--output_path") + 1])
                output.mkdir(parents=True, exist_ok=True)
                result = {
                    "executed_revision": marker,
                    "runtime": {"total_fps": {"mean": FPS}},
                }
                (output / "benchmark_runtime_fixture.json").write_text(json.dumps(result))
            """,
        )
        self._write(IMPORT_MAP, "from .fixture_task import observed\n")
        self._task("A")
        self.commit_a = self._commit()
        self.cached = self.directory / "cached-image"
        shutil.copytree(self.checkout / "source", self.cached / "source")
        (self.cached / TASK).write_text("def observed():\n    return 'C'\n")

    def _write(self, relative, contents):
        destination = self.checkout / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(textwrap.dedent(contents).lstrip("\n"))

    def _task(self, marker):
        self._write(TASK, f"def observed():\n    return {marker!r}\n")

    def _git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.checkout), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    def _commit(self):
        self._git("add", ".")
        self._git(
            "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "--quiet", "-m", "Fixture"
        )
        return self._git("rev-parse", "HEAD")

    def _environment(self, roots=None):
        environment = dict(os.environ)
        environment.pop("PYTHONPYCACHEPREFIX", None)
        cache = self.directory / "dependency-cache"
        cache.mkdir(exist_ok=True)
        environment["PERF_DEPENDENCY_CACHE"] = str(cache)
        environment["PYTHONPATH"] = os.pathsep.join(
            str(root / "source" / package)
            for root in (roots or [self.checkout])
            for package in ("isaaclab", "isaaclab_tasks")
        )
        return environment

    def _invoke(self, operation, *arguments, roots=None):
        launcher = [sys.executable, str(LAUNCHER), operation, "--checkout-root", str(self.checkout)]
        return subprocess.run(
            launcher + list(map(str, arguments)),
            cwd=self.directory,
            env=self._environment(roots),
            capture_output=True,
            text=True,
        )

    def _prepare(self, name="manifest", *args, measurement=None, success=True):
        path = self.directory / f"{name}.json"
        measurement_args = ["--measurement_manifest", measurement] if measurement else []
        process = self._invoke("prepare", "--output", path, *measurement_args, *args)
        self.assertEqual(process.returncode == 0, success, process.stdout + process.stderr)
        if success:
            self.assertEqual(json.loads(path.read_text())["commit"], self._git("rev-parse", "HEAD"))
        return path, process

    def _snapshot(self, name="measurement"):
        output = self.directory / name
        process = self._invoke("snapshot", "--output-dir", output)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        return output / "measurement-manifest.json"

    def _overlay(self, measurement):
        shutil.rmtree(self.checkout / "source/isaaclab/isaaclab/benchmark")
        for relative in json.loads(measurement.read_text())["files"]:
            destination = self.checkout / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(measurement.parent / relative, destination)

    def _run(self, manifest, name, *, roots=None, success=True):
        output = self.directory / name
        verifier_args = ["--manifest", manifest, "--output-dir", output]
        benchmark_args = ["benchmark", "runtime", "--output_path", output]
        process = self._invoke("run", *verifier_args, "--", *benchmark_args, roots=roots)
        self.assertEqual(process.returncode == 0, success, process.stdout + process.stderr)
        sidecar_path = output / "source-revision.json"
        sidecar = json.loads(sidecar_path.read_text())
        self.assertEqual(sidecar["status"], "verified" if success else "failed")
        return output, sidecar

    def _assert_verified(self, output, sidecar, marker, commit):
        self.assertEqual(sidecar["schema_version"], 4)
        self.assertEqual(sidecar["bytecode_policy"], "fresh_process_cache")
        self.assertEqual(sidecar["commit"], commit)
        self.assertEqual(sidecar["mismatches"], [])
        result_path = output / "benchmark_runtime_fixture.json"
        data = result_path.read_bytes()
        result = json.loads(data)
        self.assertEqual(result["executed_revision"], marker)
        self.assertEqual(
            sidecar["outputs"],
            [{"path": result_path.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}],
        )
        modules = {item["name"]: item for item in sidecar["modules"]}
        self.assertIn(RUNTIME_MODULE, modules)
        task = modules["isaaclab_tasks.fixture_task"]
        self.assertEqual(task["relative_path"], TASK.as_posix())
        self.assertEqual(modules["isaaclab_tasks.deprecated_fixture_task"]["relative_path"], TASK.as_posix())
        return result

    def test_source_verification_workflow(self):
        manifest_a, _ = self._prepare("manifest-a", "--commit", self.commit_a)
        self.assertEqual(prepare_manifest(self.checkout, self.commit_a), json.loads(manifest_a.read_text()))
        with self.assertRaisesRegex(ValueError, "differs from expected commit"):
            prepare_manifest(self.checkout, "0" * 40)
        with self.subTest(case="cached package origin is rejected"):
            output, sidecar = self._run(manifest_a, "stale", success=False, roots=[self.cached, self.checkout])
            self.assertTrue(any(item["module"] == "isaaclab_tasks.fixture_task" for item in sidecar["mismatches"]))
            result = json.loads((output / "benchmark_runtime_fixture.json").read_text())
            self.assertEqual(result["executed_revision"], "C")
        with self.subTest(case="host checkout and measurement content checks"):
            self._git("config", "diff.autoRefreshIndex", "false")
            os.utime(self.checkout / TASK, (1700000000, 1700000000))
            self.assertEqual(self._git("diff", "--name-only", "HEAD", "--", TASK.as_posix()), TASK.as_posix())
            measurement = self._snapshot()
            manifest, _ = self._prepare("measurement-source", measurement=measurement)
            self.assertEqual(
                prepare_manifest(
                    self.checkout, self.commit_a, measurement_manifest=json.loads(measurement.read_text())
                ),
                json.loads(manifest.read_text()),
            )
            self._git("config", "core.filemode", "true")
            (self.checkout / TASK).chmod(0o755)
            self.assertIn("mode change", self._git("diff", "--summary", "HEAD", "--", TASK.as_posix()))
            self._prepare("permission-only", measurement=measurement)
            stub = Path("source/isaaclab/isaaclab/benchmark/__init__.pyi")
            for name, path in (
                ("shared workload", TASK),
                ("workload import map", IMPORT_MAP),
                ("measurement resource", stub),
            ):
                with self.subTest(change=name):
                    self._git("checkout", "--force", "--detach", self.commit_a)
                    (self.checkout / path).write_text(
                        "def observed():\n    return 'B'\n" if path == TASK else "# changed exports\n"
                    )
                    output, sidecar = self._run(manifest, name, success=path != stub)
                    if path == stub:
                        self.assertTrue(any(item.get("path") == path.as_posix() for item in sidecar["mismatches"]))
                    else:
                        if path == TASK:
                            (self.checkout / path).chmod(0o755)
                            result = json.loads((output / "benchmark_runtime_fixture.json").read_text())
                            self.assertEqual(result["executed_revision"], "B")
                        checked = self._invoke("check", "--manifest", manifest, "--output-dir", output)
                        self.assertNotEqual(checked.returncode, 0, checked.stdout + checked.stderr)
                        proof = json.loads((output / "source-revision.json").read_text())
                        self.assertEqual(proof["status"], "failed")
                        self.assertTrue(any(path.as_posix() in item["reason"] for item in proof["mismatches"]))
                    if path == TASK:
                        (self.checkout / path).chmod(0o644)
                        self._git("add", path.as_posix())
                    _, process = self._prepare(name + "-dirty", measurement=measurement, success=False)
                    self.assertIn(path.as_posix(), process.stderr)
        with self.subTest(case="revision B overrides cached packages and stale bytecode"):
            self._git("checkout", "--force", "--detach", self.commit_a)
            task = self.checkout / TASK
            os.utime(task, (1700000000, 1700000000))
            subprocess.run([sys.executable, "-m", "py_compile", str(task)], check=True, env=self._environment())
            original_size = task.stat().st_size
            self._task("B")
            self.assertEqual(task.stat().st_size, original_size)
            os.utime(task, (1700000000, 1700000000))
            commit_b = self._commit()
            # Confirm that an ordinary import loads stale bytecode before testing the fix.
            uncorrected = subprocess.run(
                [sys.executable, "-c", "from isaaclab_tasks.fixture_task import observed; print(observed())"],
                cwd=self.directory,
                env=self._environment(),
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(uncorrected.stdout.strip(), "A")
            _, process = self._prepare("wrong-commit", "--commit", self.commit_a, success=False)
            self.assertIn(self.commit_a, process.stderr)
            manifest, _ = self._prepare("manifest", "--commit", commit_b)
            output, proof = self._run(manifest, "fresh-bytecode", roots=[self.checkout, self.cached])
            self._assert_verified(output, proof, "B", commit_b)
            self.assertFalse(list((self.directory / "dependency-cache").rglob("fixture_task*.pyc")))
            task.chmod(0o755)
            checked = self._invoke("check", "--manifest", manifest, "--output-dir", output)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertEqual(json.loads((output / "source-revision.json").read_text()), proof)
        with self.subTest(case="shared measurement overlays both workload revisions"):
            (self.checkout / "source/isaaclab/isaaclab/benchmark/__init__.pyi").unlink()
            self._write(TIMER_PATH, "FPS = 150.0\n")
            runtime = self.checkout / RUNTIME_PATH
            runtime.write_text(
                runtime.read_text()
                .replace("def run(argv):", "def measure(**kwargs):\n    return kwargs['fps'] * 2\n\ndef run(argv):")
                .replace('"mean": FPS', '"mean": measure(**{"fps": FPS})')
            )
            commit_b = self._commit()
            measurement = self._snapshot()
            expected = json.loads(measurement.read_text())
            for marker, commit in (("A", self.commit_a), ("B", commit_b)):
                with self.subTest(workload=marker):
                    self._git("checkout", "--force", "--detach", commit)
                    manifest, _ = self._prepare(f"manifest-{marker}", measurement=measurement)
                    self._overlay(measurement)
                    output, proof = self._run(manifest, f"result-{marker}", roots=[self.checkout, self.cached])
                    result = self._assert_verified(output, proof, marker, commit)
                    self.assertEqual(result["runtime"]["total_fps"]["mean"], 300.0)
                    self.assertEqual(proof["measurement_digest"], expected["digest"])
            self._task("C")
            self._commit()
            later = json.loads(self._snapshot("later-measurement").read_text())
            self.assertNotEqual(later["commit"], expected["commit"])
            self.assertEqual(later["digest"], expected["digest"])
        with self.subTest(case="unchanged output cannot verify another run"):
            self._write(
                "source/isaaclab/isaaclab/cli/__init__.py",
                "def cli():\n    import isaaclab.benchmark.entrypoints.runtime\n",
            )
            self._commit()
            manifest, _ = self._prepare("no-output")
            _, proof = self._run(manifest, "fresh-bytecode", success=False)
            self.assertEqual(proof["outputs"], [])
            self.assertTrue(any("produced no runtime JSON output" in item["reason"] for item in proof["mismatches"]))


if __name__ == "__main__":
    unittest.main()
