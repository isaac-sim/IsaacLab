#!/usr/bin/env bash

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

echo "------------------------------------------------------------"
echo "WARNING: This script is deprecated and will be removed in the future. Please use 'docker/container.py' instead."
printf '%s\n\n' '------------------------------------------------------------'

# obtain current directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# call the python script
python3 "${SCRIPT_DIR}/container.py" "${@:1}"
