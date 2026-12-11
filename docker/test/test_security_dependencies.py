# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Dependency-selection regressions that also run without the simulation runtime."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestSecurityDependencies(unittest.TestCase):
    def test_centralized_requirements_select_security_updates(self):
        with (REPO_ROOT / "pyproject.toml").open("rb") as file:
            project = tomllib.load(file)["project"]
        self.assertIn("gitpython>=3.2.1", project["dependencies"])
        self.assertIn("hydra-core>=1.4.0rc3", project["dependencies"])
        self.assertIn("pillow>=13.0.0", project["dependencies"])
        self.assertIn("transformers==5.17.0", project["dependencies"])
        self.assertIn("urllib3>=2.8.0", project["dependencies"])
        self.assertIn("pyarrow==23.0.1", project["optional-dependencies"]["rerun"])
        self.assertIn("PyJWT[crypto]>=2.15.1,<3", project["optional-dependencies"]["isaacsim"])
        self.assertIn("virtualenv>=21.17.0", project["optional-dependencies"]["rlinf"])

    def test_wheel_metadata_preserves_dependency_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pyproject.toml"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools/wheel_builder/gen_pyproject.py"),
                    str(REPO_ROOT / "pyproject.toml"),
                    str(output),
                    "3.0.0",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with output.open("rb") as file:
                project = tomllib.load(file)["project"]
            self.assertIn("gitpython>=3.2.1", project["dependencies"])
            self.assertIn("hydra-core>=1.4.0rc3", project["dependencies"])
            self.assertIn("pillow>=13.0.0", project["dependencies"])
            self.assertIn("transformers==5.17.0", project["dependencies"])
            self.assertIn("urllib3>=2.8.0", project["dependencies"])
            self.assertIn("pyarrow==23.0.1", project["optional-dependencies"]["all"])
            self.assertIn("PyJWT[crypto]>=2.15.1,<3", project["optional-dependencies"]["isaacsim"])
            self.assertIn("virtualenv>=21.17.0", project["optional-dependencies"]["rlinf"])

    def test_lock_contains_security_updates(self):
        with (REPO_ROOT / "uv.lock").open("rb") as file:
            packages = {p["name"]: p["version"] for p in tomllib.load(file)["package"]}
        for name, version in {
            "aiohttp": "3.14.5",
            "certifi": "2026.11.20",
            "gitpython": "3.2.1",
            "msgpack": "1.2.4",
            "packaging": "26.3",
            "pillow": "13.0.0",
            "pyarrow": "23.0.1",
            "pyjwt": "2.15.1",
            "soupsieve": "4.1.3",
            "tensordict": "0.15.7",
            "tokenizers": "0.23.3",
            "torchrl": "0.15.0",
            "transformers": "5.17.0",
            "urllib3": "2.8.0",
            "virtualenv": "21.17.0",
        }.items():
            with self.subTest(package=name):
                self.assertGreaterEqual(tuple(map(int, packages[name].split("."))), tuple(map(int, version.split("."))))

    def test_contract_workflows_use_hash_locked_dependencies(self):
        requirements = REPO_ROOT / "docker/test/requirements.txt"
        self.assertTrue(requirements.is_file())
        for name in ("build.yaml", "kitless-docker.yml"):
            with self.subTest(workflow=name):
                text = (REPO_ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
                self.assertIn("uv pip sync --require-hashes --only-binary :all:", text)
                self.assertIn("docker/test/requirements.txt", text)
                self.assertNotIn("--with pytest", text)
                self.assertIn('"${contract_env}/bin/python" -m pytest', text)

    def test_curobo_avoids_get_pip_bootstrap(self):
        text = (REPO_ROOT / "docker/Dockerfile.curobo").read_text(encoding="utf-8")
        self.assertNotIn("raw.githubusercontent.com/pypa/get-pip", text)
        self.assertNotIn('python3 "${bootstrap_dir}/get-pip.py"', text)
        self.assertNotIn("site-packages/pip*", text)
        self.assertIn("uv sync --frozen --inexact", text)


if __name__ == "__main__":
    unittest.main()
