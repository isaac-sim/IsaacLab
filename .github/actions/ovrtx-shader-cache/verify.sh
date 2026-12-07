#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Host-side gate for the writeback: an empty directory means the warmer's
# selected tests never exercised the OVRTX render path, leaving it to compile
# cold on every consumer. Fail rather than let a green check imply coverage;
# warm-ovrtx-cache is continue-on-error, so this reports without breaking the
# push build. tools/verify_ovrtx_shader_cache.py is the in-container mount check.
#
# Reads FILES, the file count report.sh emitted.

set -euo pipefail

files="${FILES:-0}"
if [ "$files" -eq 0 ]; then
  echo "::error::OVRTX shader cache is empty - the selected tests did not exercise the OVRTX render path"
  exit 1
fi

echo "OVRTX shader cache populated: ${files} file(s)"
