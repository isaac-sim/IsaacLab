#!/usr/bin/env bash

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# print warning of deprecated script in yellow, in color only on a terminal
if [ -t 1 ] && [ -z "$NO_COLOR" ]; then
    yellow="\e[33m"
    reset="\e[0m"
else
    yellow=""
    reset=""
fi
echo -e "${yellow}------------------------------------------------------------"
echo -e "WARNING: This script is deprecated and will be removed in the future. Please use 'docker/container.py' instead."
echo -e "------------------------------------------------------------${reset}\n"

# obtain current directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# call the python script
python3 "${SCRIPT_DIR}/container.py" "${@:1}"
