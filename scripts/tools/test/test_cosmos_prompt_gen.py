# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Cosmos prompt generation script."""

import itertools
import json
import sys

import pytest

from scripts.tools.cosmos.cosmos_prompt_gen import main

_TEMPLATES = {
    "lighting": ["with bright lighting", "with dim lighting"],
    "color": ["in warm colors", "in cool colors"],
    "style": ["in a realistic style", "in an artistic style"],
    "empty_section": [],
    "invalid_section": "not a list",
}
_VALID_PROMPTS = {" ".join(parts) for parts in itertools.product(*list(_TEMPLATES.values())[:3])}


@pytest.mark.parametrize(("num_prompts", "output_arg"), [(1, None), (3, "out.txt")])
def test_main_writes_one_prompt_per_line_from_list_sections(tmp_path, monkeypatch, num_prompts, output_arg):
    """Each prompt picks one option per list section and skips empty or non-list sections."""
    templates = tmp_path / "templates.json"
    templates.write_text(json.dumps(_TEMPLATES))
    argv = ["cosmos_prompt_gen.py", "--templates_path", str(templates), "--num_prompts", str(num_prompts)]
    if output_arg is not None:
        argv += ["--output_path", output_arg]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)

    main()

    lines = (tmp_path / (output_arg or "prompts.txt")).read_text().splitlines()
    assert len(lines) == num_prompts
    assert set(lines) <= _VALID_PROMPTS
