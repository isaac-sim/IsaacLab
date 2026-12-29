# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check pip-licenses or Trivy package reports against the reviewed dependency policy."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

EXCEPTIONS = Path(__file__).resolve().parents[1] / ".github/workflows/license-exceptions.json"
PYTHON_LICENSE_SUBSTRINGS = ("MIT", "Apache", "BSD", "ISC", "zlib")
IMAGE_LICENSES = {
    "0bsd",
    "apache-2.0",
    "apache-2.0 and cnri-python",
    "apache-2.0 and mit",
    "apache-2.0 or bsd-2-clause",
    "apache-2.0 with llvm-exception",
    "bsd-0-clause",
    "bsd-1-clause",
    "bsd-2-clause",
    "bsd-2-clause and apache-2.0 with llvm-exception",
    "bsd-2-clause-netbsd",
    "bsd-3-clause",
    "bsd-3-clause and 0bsd and mit and zlib and cc0-1.0",
    "bsd-4-clause",
    "bsd-4-clause-uc",
    "cc0-1.0",
    "isc",
    "mit",
    "mit or apache-2.0",
    "mit/x11",
    "x11",
    "zlib",
}
INTERACTIONS = {
    "standalone_process",
    "standalone_process_dependency",
    "not_loaded",
    "build_input",
    "same_process_dynamic",
    "same_process_static",
}


def trivy_findings(report: dict, *, base: bool = False) -> set[tuple]:
    """Join package licenses to their inventories. Loose-file licenses have no package identity."""
    results = report["Results"]
    if not base and not {"os-pkgs", "lang-pkgs"} <= {r["Class"] for r in results}:
        raise ValueError("Trivy must inventory both OS and language packages")
    versions = {}
    for result in results:
        if result["Class"] in {"os-pkgs", "lang-pkgs"}:
            kind = "OS Packages" if result["Class"] == "os-pkgs" else result["Target"]
            for package in result.get("Packages") or []:
                versions[kind.lower(), package["Name"].lower()] = package.get("Version") or ""
    findings = set()
    for result in results:
        if result["Class"] == "license":
            kind = result["Target"]
            for item in result.get("Licenses") or []:
                if name := item.get("PkgName"):
                    version = versions.get((kind.lower(), name.lower()), "")
                    category = item.get("Category") or "null"
                    severity = item.get("Severity") or "null"
                    findings.add((kind, name, version, item["Name"], category, severity))
    if not findings:
        raise ValueError("Trivy found no package licenses")
    return findings


def declaration_error(rule: dict, license_name: str) -> str | None:
    """Check how the reviewed component is used in the distributed image."""
    if not rule.get("usage"):
        return "Reviewed exception is missing usage"
    interaction = rule.get("interaction")
    if interaction not in INTERACTIONS:
        return "Reviewed exception has missing or invalid interaction"
    text = license_name.lower()
    if "lgpl" in text or "lesser general public license" in text:
        if rule.get("linkage") == "static" and not (
            rule.get("relinking_materials") and rule.get("relinking_instructions")
        ):
            return "Statically linked LGPL component lacks relinking materials"
    elif ("gpl" in text or "general public license" in text) and interaction.startswith("same_process_"):
        return "GPL component is declared in the Isaac Lab process"
    return None


def check(report: list | dict, rules: list[dict], base: dict | None = None) -> int:
    """Print the CI summary and return the violation count for either inventory format."""
    image = base is not None
    normalize = str.lower if image else str
    exceptions = {}
    for rule in rules:
        licenses = [rule["license"], *rule.get("license_aliases", [])]
        accepted = None if rule["license"] is None else set(map(normalize, licenses))
        for package in rule["packages"]:
            key = (rule.get("package_type", "Python"), normalize(package))
            if key in exceptions:
                raise ValueError(f"Duplicate license declaration for {key}")
            exceptions[key] = (rule, accepted)

    inherited = set()
    if image:
        findings = trivy_findings(report)
        inherited = {tuple(map(str.lower, row[:4])) for row in trivy_findings(base, base=True)}
    else:
        findings = [("Python", p["Name"], p["Version"], p["License"], "", "") for p in report]
        if not findings:
            raise ValueError("pip-licenses found no packages")

    counts = Counter()
    reviewed = set()
    violations = []
    for row in sorted(findings):
        kind, name, version, license_name, *_ = row
        license_id = normalize(license_name)
        if image and not version:
            violations.append((*row, "Package is missing from Trivy's version inventory"))
            continue
        if image and tuple(map(str.lower, row[:4])) in inherited:
            counts["inherited"] += 1
            continue
        if name.lower().startswith("nvidia"):
            counts["nvidia"] += 1
            continue
        # pip-licenses emits free-form labels. Trivy requires an exact expression match.
        allowed = license_id in IMAGE_LICENSES if image else any(s in license_id for s in PYTHON_LICENSE_SUBSTRINGS)
        if allowed:
            counts["allowed"] += 1
            continue
        rule, accepted = exceptions.get((kind, normalize(name)), (None, None))
        if rule is None or (accepted is not None and license_id not in accepted):
            violations.append((*row, "No reviewed exception"))
            continue
        if image:
            effective = rule.get("selected_license") or license_name
            if error := declaration_error(rule, effective):
                violations.append((*row, error))
                continue
            reviewed.add((kind, name, version, effective, rule["usage"], rule["interaction"]))
        counts["reviewed"] += 1

    print(f"## {'Docker' if image else 'Python'} dependency license check\n")
    if violations:
        print(f"**Failed.** Found {len(violations)} unapproved dependency license finding(s).")
    else:
        message = (
            "No unapproved dependency licenses were introduced by the Isaac Lab image."
            if image
            else "All packages were checked."
        )
        print(f"**Passed.** {message}")
    print("\n| Result | Count |\n|---|---:|")
    print(f"| Total package-license findings | {len(findings)} |")
    if image:
        print(f"| Inherited at the same version from the base image | {counts['inherited']} |")
    print(f"| Allowed permissive licenses | {counts['allowed']} |")
    print(f"| NVIDIA package policy | {counts['nvidia']} |")
    print(f"| Reviewed exceptions | {counts['reviewed']} |")
    print(f"| Violations | {len(violations)} |")
    for title, columns, rows in (
        ("Reviewed dependency declarations", "Effective license | Usage | Interaction", sorted(reviewed)),
        ("Unapproved licenses", "License | Category | Severity | Reason", violations),
    ):
        if rows:
            print(f"\n### {title}\n")
            print(f"| Package type | Package | Version | {columns} |")
            print("|" + "---|" * len(rows[0]))
            for row in rows:
                print("| " + " | ".join(row) + " |")
    return len(violations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="pip-licenses JSON, or a Trivy image report with --base")
    parser.add_argument("--base", type=Path, help="Trivy report for the parent image")
    args = parser.parse_args()
    base = json.loads(args.base.read_text()) if args.base else None
    raise SystemExit(bool(check(json.loads(args.report.read_text()), json.loads(EXCEPTIONS.read_text()), base)))
