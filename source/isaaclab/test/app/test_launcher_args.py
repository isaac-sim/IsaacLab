# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The public launcher CLI must be usable before any optional runtime is imported."""

import subprocess
import sys
import textwrap

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_launcher_arguments_without_runtime_packages():
    """Parse standalone and legacy options when importing a runtime would fail."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import argparse
            import importlib.abc
            import sys

            class NoRuntime(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {
                        'isaaclab_isaacsim', 'isaacsim', 'isaaclab_newton', 'isaaclab_ov',
                        'torch', 'ovphysx', 'ovrtx',
                    }:
                        raise ModuleNotFoundError(f'Runtime imported during CLI setup: {fullname}')

            sys.meta_path.insert(0, NoRuntime())
            from isaaclab.app import add_launcher_args

            parser = argparse.ArgumentParser()
            parser.add_argument('input')
            sys.argv = ['convert.py', 'robot.urdf', '--kit_args', '--/log/level=error']
            add_launcher_args(parser)
            defaults = parser.parse_args(['robot.urdf'])
            assert defaults.device == ('cpu' if sys.platform == 'darwin' else 'cuda:0')
            assert not hasattr(defaults, 'device_explicit')
            assert not hasattr(defaults, 'visualizer_explicit')
            assert not hasattr(defaults, 'max_visible_envs')
            assert defaults.visualizer is None
            assert not defaults.deterministic
            assert parser.parse_args().kit_args == '--/log/level=error'

            args = parser.parse_args([
                'robot.urdf', '--device', 'cuda:1', '--viz', 'newton,viser',
                '--deterministic', '--max_visible_envs', '8',
            ])
            assert args.device == 'cuda:1' and args.device_explicit
            assert args.visualizer == ['newton', 'viser'] and args.visualizer_explicit
            assert args.deterministic and args.max_visible_envs == 8
            assert '--device' in parser.format_help()
        """),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
