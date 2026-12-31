#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Parse a JUnit XML report and print a markdown summary (for $GITHUB_STEP_SUMMARY)."""

import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
if root.tag not in ("testsuite", "testsuites"):
    sys.exit("::error::Expected a JUnit report")

passed, failed, errored, skipped, unreliable = [], [], [], [], []
total_time = 0.0


def safe_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


for tc in root.iter("testcase"):
    classname = tc.get("classname", "")
    tc_name = tc.get("name", "unknown")
    name = f"{classname}.{tc_name}" if classname else tc_name
    t = safe_float(tc.get("time", 0))
    total_time += t
    problem = tc.find("failure")
    if problem is None:
        problem = tc.find("error")
    if problem is not None:
        message = (problem.get("message") or problem.text or "").strip()
        (failed if problem.tag == "failure" else errored).append((name, t, message))
        first_line = message.partition("\n")[0][:200]
        annotation = f"{name} — {first_line}"
        escaped = annotation.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error::{escaped}", file=sys.stderr)
    elif (skip_el := tc.find("skipped")) is not None:
        result = (name, t, skip_el.get("message", ""))
        if skip_el.get("type") == "pytest.xfail":
            unreliable.append(result)
        else:
            skipped.append(result)
    else:
        passed.append((name, t))

mins, secs = divmod(total_time, 60)
time_str = f"{int(mins)}m:{secs:.0f}s"


def sanitize_msg(msg, max_len=300):
    """Collapse newlines, escape pipe characters, and truncate for markdown tables."""
    return msg.replace("\n", " ").replace("\r", "").replace("|", "\\|")[:max_len]


def fmt_name(name):
    """Format a test name for markdown: strip ``source.`` prefix, allow word-breaking."""
    if name.startswith("source."):
        name = name[len("source.") :]
    # Insert zero-width spaces after dots and brackets so tables can wrap.
    return name.replace(".", ".\u200b").replace("[", "[\u200b").replace("]", "]\u200b")


if failed or errored:
    print(f"🔴 {len(failed) + len(errored)} FAILED, {len(passed)} PASSED ({time_str})")
elif not passed and not skipped and not unreliable:
    print("🟠 No test cases found in report")

if failed or errored:
    print("")
    print("| Status | Test | Time | Message |")
    print("|--------|------|------|---------|")
    for name, t, msg in sorted(failed, key=lambda x: x[1], reverse=True):
        print(f"| ASSERTION | {fmt_name(name)} | {t:.1f}s | {sanitize_msg(msg)} |")
    for name, t, msg in sorted(errored, key=lambda x: x[1], reverse=True):
        print(f"| ERROR | {fmt_name(name)} | {t:.1f}s | {sanitize_msg(msg)} |")

if passed:
    print(f"\n<details><summary>🟢 {len(passed)} PASSED ({time_str})</summary>")
    print("")
    print("<br>")
    print("")
    print("| Test | Time |")
    print("|------|------|")
    for name, t in sorted(passed, key=lambda x: x[1], reverse=True):
        print(f"| {fmt_name(name)} | {t:.1f}s |")
    print("")
    print("</details>")

if skipped:
    print(f"\n<details><summary>🟠 {len(skipped)} SKIPPED</summary>")
    print("")
    print("<br>")
    print("")
    print("| Test | Reason |")
    print("|------|--------|")
    for name, t, msg in skipped:
        print(f"| {fmt_name(name)} | {sanitize_msg(msg)} |")
    print("")
    print("</details>")

if unreliable:
    print(f"\n<details><summary>🟡 {len(unreliable)} UNRELIABLE (XFAIL)</summary>")
    print("")
    print("<br>")
    print("")
    print("| Test | Reason |")
    print("|------|--------|")
    for name, t, msg in unreliable:
        print(f"| {fmt_name(name)} | {sanitize_msg(msg)} |")
    print("")
    print("</details>")

if any(
    prop.get("name", "").startswith(("diff_pct:", "ssim:", "threshold:", "img_result:", "img_golden:"))
    for prop in root.iter("property")
):
    print("\n")
    print("🔵 GOLDEN vs ACTUAL report is attached as artifact (at the bottom of this page).")

if failed or errored:
    sys.exit(1)
if any(int(s.get(k, "0")) for s in root.iter() if s.tag in ("testsuite", "testsuites") for k in ("errors", "failures")):
    sys.exit("::error::JUnit reports failures without matching test cases")
