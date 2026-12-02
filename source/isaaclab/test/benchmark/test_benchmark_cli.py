# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for benchmark CLI value validation."""

import argparse

import pytest

from isaaclab.benchmark.cli import parse_non_negative_int, parse_positive_int

# Benchmark tests run in the nightly tier.
pytestmark = pytest.mark.nightly


@pytest.mark.parametrize("argument_type", [parse_non_negative_int, parse_positive_int])
def test_integer_parsers_report_native_conversion_errors(argument_type, capsys):
    parser = argparse.ArgumentParser()
    parser.add_argument("--value", type=argument_type)

    with pytest.raises(SystemExit):
        parser.parse_args(["--value", "invalid"])

    assert f"argument --value: invalid {argument_type.__name__} value: 'invalid'" in capsys.readouterr().err
