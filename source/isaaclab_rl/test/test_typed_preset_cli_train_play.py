# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""End-to-end test that typed preset selectors reach the resolver from each
unified train/play entrypoint.

The unified ``scripts/reinforcement_learning/{train,play}.py`` dispatchers route
to backend modules under ``isaaclab_rl.entrypoints.backends`` via
``--rl_library``. Each entrypoint must wire :func:`setup_preset_cli` and pass its
remainder through to Hydra so that user-typed ``physics=NAME`` /
``renderer=NAME`` / ``presets=NAME`` tokens reach
:func:`~isaaclab_tasks.utils.hydra.register_task`, which parses them directly.
If an entrypoint dropped the remainder (or routed the token to Hydra as a raw
override), the token would hit Hydra as a struct override against a
non-existent top-level key and raise ``Key 'physics' is not in struct`` -- the
original symptom of the #5715 regression.

This test runs each entrypoint in-process through the unified dispatcher with
``physics=does_not_exist`` and asserts that the resolver's own ``Unknown preset(s)``
error is raised rather than Hydra's struct error (which would mean the token was not
routed to ``register_task``). Resolve fails before any Kit/sim launch.

``rlinf`` is intentionally excluded: those scripts manage their own
``GlobalHydra`` instance and have never been integrated with the typed
preset CLI.
"""

from __future__ import annotations

import pytest

from isaaclab_rl.entrypoints.dispatch import run_cli

_ENTRYPOINT_CASES = [
    (action, library) for action in ("train", "play") for library in ("rl_games", "rsl_rl", "sb3", "skrl", "torchrl")
]


@pytest.mark.parametrize("action,library", _ENTRYPOINT_CASES)
def test_typed_preset_reaches_resolver(action: str, library: str) -> None:
    """``physics=<unknown>`` must reach the resolver, not crash Hydra's struct check.

    Confirms that the dispatched entrypoint wired ``setup_preset_cli`` and passed its remainder
    through, so the typed selector reached ``register_task``, which raised its own
    ``Unknown preset(s)`` error against the deliberately invalid name.
    """
    with pytest.raises(ValueError, match=r"Unknown preset\(s\): does_not_exist"):
        run_cli(action, ["--rl_library", library, "--task=Isaac-Cartpole", "physics=does_not_exist"])
