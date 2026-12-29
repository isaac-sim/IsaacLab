# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise license decisions at the pip-licenses and Trivy report boundaries."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from check_licenses import check


@pytest.mark.parametrize("license_name, status", [("MIT", 0), ("GPL-3.0", 1)])
def test_cli_exit_status(tmp_path: Path, license_name: str, status: int) -> None:
    report = tmp_path / "licenses.json"
    report.write_text(json.dumps([{"Name": "unreviewed", "Version": "1", "License": license_name}]))
    script = Path(__file__).with_name("check_licenses.py")
    assert subprocess.run([sys.executable, script, report]).returncode == status


def test_grouped_exceptions_respect_package_and_license():
    rules = [{"packages": ["one", "two"], "license": "Custom", "license_aliases": ["Alternate"]}]
    report = [
        {"Name": "one", "Version": "1", "License": "Custom"},
        {"Name": "two", "Version": "1", "License": "Alternate"},
    ]
    assert check(report, rules) == 0
    report[0]["Name"] = "other"
    report[1]["License"] = "Unreviewed"
    assert check(report, rules) == 2


def image_report(version: str, license_name: str = "GPL-3.0") -> dict:
    package = {"Name": "lib", "Version": version}
    finding = {"PkgName": "lib", "Name": license_name}
    return {
        "Results": [
            {"Class": "os-pkgs", "Packages": [package]},
            {"Class": "lang-pkgs", "Target": "Python"},
            {"Class": "license", "Target": "OS Packages", "Licenses": [finding]},
        ]
    }


def test_image_inheritance_requires_same_version_and_license():
    base = image_report("1")
    assert check(image_report("1"), [], base) == 0
    assert check(image_report("2"), [], base) == 1
    assert check(image_report("1", "Other"), [], base) == 1
    incomplete = image_report("1")
    incomplete["Results"].pop(1)
    with pytest.raises(ValueError, match="inventory"):
        check(incomplete, [], base)


def test_image_reviews_use_selected_license_and_linkage():
    rule = {
        "packages": ["lib"],
        "package_type": "OS Packages",
        "license": "GPL-3.0",
        "usage": "runtime_dependency",
        "interaction": "same_process_static",
        "linkage": "static",
    }
    image, base = image_report("2"), image_report("1")
    assert check(image, [rule], base) == 1
    rule["selected_license"] = "LGPL-3.0"
    assert check(image, [rule], base) == 1
    rule.update(relinking_materials="objects", relinking_instructions="README")
    assert check(image, [rule], base) == 0
