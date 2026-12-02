# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for ManagerCallSwitch config loading, mode resolution, and dispatch."""

from __future__ import annotations

import json
import os
import unittest

import warp as wp
from isaaclab_experimental.deprecated.utils.manager_call_switch import ManagerCallMode, ManagerCallSwitch


@wp.kernel
def _add_one(a: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32)):
    i = wp.tid()
    b[i] = a[i] + 1.0


# ======================================================================
# Config loading
# ======================================================================


class TestConfigLoading(unittest.TestCase):
    """Tests for ManagerCallSwitch config parsing from dict, JSON, env var, and None."""

    def test_none_uses_default(self):
        switch = ManagerCallSwitch(cfg_source=None)
        self.assertEqual(switch.get_mode_for_manager("RewardManager"), ManagerCallMode.WARP_CAPTURED)

    def test_dict_per_manager_override(self):
        """Per-manager keys override 'default'; a dict missing 'default' inherits DEFAULT_CONFIG."""
        cases = [
            ({"default": 1}, ManagerCallMode.WARP_NOT_CAPTURED, ManagerCallMode.WARP_NOT_CAPTURED),
            ({"default": 2, "RewardManager": 0}, ManagerCallMode.STABLE, ManagerCallMode.WARP_CAPTURED),
            ({"RewardManager": 0}, ManagerCallMode.STABLE, ManagerCallMode.WARP_CAPTURED),
        ]
        for cfg, reward_mode, action_mode in cases:
            with self.subTest(cfg=cfg):
                switch = ManagerCallSwitch(cfg_source=cfg)
                self.assertEqual(switch.get_mode_for_manager("RewardManager"), reward_mode)
                self.assertEqual(switch.get_mode_for_manager("ActionManager"), action_mode)

    def test_env_var_fallback(self):
        """A JSON string config is parsed, and with cfg_source=None it is read from MANAGER_CALL_CONFIG."""
        cfg_str = json.dumps({"default": 1, "ObservationManager": 0})
        switch = ManagerCallSwitch(cfg_source=cfg_str)
        self.assertEqual(switch.get_mode_for_manager("ObservationManager"), ManagerCallMode.STABLE)
        self.assertEqual(switch.get_mode_for_manager("RewardManager"), ManagerCallMode.WARP_NOT_CAPTURED)

        old = os.environ.get(ManagerCallSwitch.ENV_VAR)
        try:
            os.environ[ManagerCallSwitch.ENV_VAR] = json.dumps({"default": 0})
            switch = ManagerCallSwitch(cfg_source=None)
            self.assertEqual(switch.get_mode_for_manager("RewardManager"), ManagerCallMode.STABLE)
        finally:
            if old is None:
                os.environ.pop(ManagerCallSwitch.ENV_VAR, None)
            else:
                os.environ[ManagerCallSwitch.ENV_VAR] = old

    def test_invalid_mode_value_raises(self):
        with self.assertRaises(ValueError):
            ManagerCallSwitch(cfg_source={"default": 99})
        with self.assertRaises(TypeError):
            ManagerCallSwitch(cfg_source={"default": "fast"})


# ======================================================================
# Mode resolution and capping
# ======================================================================


class TestModeResolution(unittest.TestCase):
    """Tests for mode resolution, MAX_MODE_OVERRIDES, and dynamic capturability."""

    def test_max_mode_override_caps_default(self):
        """Scene is capped to WARP_NOT_CAPTURED by MAX_MODE_OVERRIDES."""
        switch = ManagerCallSwitch(cfg_source={"default": 2})
        # Scene has a static cap of WARP_NOT_CAPTURED
        self.assertEqual(
            switch.get_mode_for_manager("Scene"),
            ManagerCallMode.WARP_NOT_CAPTURED,
        )
        # Other managers should not be capped
        self.assertEqual(
            switch.get_mode_for_manager("RewardManager"),
            ManagerCallMode.WARP_CAPTURED,
        )

    def test_max_modes_kwarg(self):
        """max_modes kwarg should cap managers beyond MAX_MODE_OVERRIDES."""
        switch = ManagerCallSwitch(
            cfg_source={"default": 2},
            max_modes={"RewardManager": ManagerCallMode.WARP_NOT_CAPTURED},
        )
        self.assertEqual(
            switch.get_mode_for_manager("RewardManager"),
            ManagerCallMode.WARP_NOT_CAPTURED,
        )

    def test_register_manager_capturability_downgrades(self):
        """register_manager_capturability(False) should cap a manager to WARP_NOT_CAPTURED."""
        switch = ManagerCallSwitch(cfg_source={"default": 2})
        self.assertEqual(switch.get_mode_for_manager("RewardManager"), ManagerCallMode.WARP_CAPTURED)

        switch.register_manager_capturability("RewardManager", capturable=False)
        self.assertEqual(
            switch.get_mode_for_manager("RewardManager"),
            ManagerCallMode.WARP_NOT_CAPTURED,
        )

    def test_register_capturability_does_not_upgrade(self):
        """Once capped to NOT_CAPTURED, a later capturable=True registration must not lift the cap."""
        switch = ManagerCallSwitch(cfg_source={"default": 2})
        switch.register_manager_capturability("RewardManager", capturable=True)
        self.assertEqual(switch.get_mode_for_manager("RewardManager"), ManagerCallMode.WARP_CAPTURED)
        switch.register_manager_capturability("RewardManager", capturable=False)
        switch.register_manager_capturability("RewardManager", capturable=True)
        self.assertEqual(
            switch.get_mode_for_manager("RewardManager"),
            ManagerCallMode.WARP_NOT_CAPTURED,
        )

    def test_mode_0_not_affected_by_cap(self):
        """A manager explicitly set to STABLE (0) should stay at 0 even with cap at 1."""
        switch = ManagerCallSwitch(cfg_source={"default": 2, "RewardManager": 0})
        switch.register_manager_capturability("RewardManager", capturable=False)
        self.assertEqual(switch.get_mode_for_manager("RewardManager"), ManagerCallMode.STABLE)


# ======================================================================
# Stage dispatch
# ======================================================================


class TestStageDispatch(unittest.TestCase):
    """Tests for call_stage routing through stable / warp-eager / warp-captured paths."""

    def test_stable_mode_calls_stable_fn(self):
        switch = ManagerCallSwitch(cfg_source={"default": 0})
        called = {"stable": False, "warp": False}

        def stable_fn():
            called["stable"] = True
            return "stable_result"

        def warp_fn():
            called["warp"] = True
            return "warp_result"

        result = switch.call_stage(
            stage="RewardManager_compute",
            warp_call={"fn": warp_fn},
            stable_call={"fn": stable_fn},
        )
        self.assertTrue(called["stable"])
        self.assertFalse(called["warp"])
        self.assertEqual(result, "stable_result")

        with self.assertRaises(ValueError):
            switch.call_stage(stage="RewardManager_compute", warp_call={"fn": warp_fn}, stable_call=None)

    def test_warp_eager_mode_calls_warp_fn(self):
        """WARP_NOT_CAPTURED calls the warp fn exactly once per call (no warm-up, no stable call)."""
        switch = ManagerCallSwitch(cfg_source={"default": 1})
        called = {"stable": 0, "warp": 0}

        def stable_fn():
            called["stable"] += 1
            return "stable_result"

        def warp_fn():
            called["warp"] += 1
            return "warp_result"

        call = {"stage": "RewardManager_compute", "warp_call": {"fn": warp_fn}, "stable_call": {"fn": stable_fn}}
        result = switch.call_stage(**call)
        self.assertEqual(called, {"stable": 0, "warp": 1}, "Eager mode should call the warp fn exactly once")
        self.assertEqual(result, "warp_result")

        switch.call_stage(**call)
        self.assertEqual(called["warp"], 2, "Eager mode should call fn again each time")

    def test_output_transform(self):
        """call_stage forwards args/kwargs and the 'output' key transforms the return value."""
        switch = ManagerCallSwitch(cfg_source={"default": 1})

        def warp_fn(a, b, key=None):
            return [a, b, key]

        result = switch.call_stage(
            stage="RewardManager_compute",
            warp_call={"fn": warp_fn, "args": (1, 2), "kwargs": {"key": "val"}, "output": tuple},
        )
        self.assertEqual(result, (1, 2, "val"))


class TestStageDispatchCaptured(unittest.TestCase):
    """Tests for WARP_CAPTURED mode (requires GPU)."""

    def setUp(self):
        self.device = "cuda:0"

    def test_captured_warmup_call_count(self):
        """WARP_CAPTURED first call should invoke fn exactly 2 times (warm-up + capture)."""
        switch = ManagerCallSwitch(cfg_source={"default": 2})
        src = wp.zeros(4, dtype=wp.float32, device=self.device)
        dst = wp.zeros(4, dtype=wp.float32, device=self.device)
        call_count = [0]

        def warp_fn():
            call_count[0] += 1
            wp.launch(_add_one, dim=4, inputs=[src, dst], device=self.device)
            return dst

        # First call_stage: warm-up (1) + capture (2)
        switch.call_stage(stage="RewardManager_compute", warp_call={"fn": warp_fn})
        self.assertEqual(call_count[0], 2, "First captured call should invoke fn twice (warm-up + capture)")

        # Second call_stage: replay only — no new fn invocation
        switch.call_stage(stage="RewardManager_compute", warp_call={"fn": warp_fn})
        self.assertEqual(call_count[0], 2, "Replay should not invoke fn again")

        # Third call_stage: still replay
        switch.call_stage(stage="RewardManager_compute", warp_call={"fn": warp_fn})
        self.assertEqual(call_count[0], 2)

        # invalidate_graphs forces a re-warm-up + re-capture
        switch.invalidate_graphs()
        switch.call_stage(stage="RewardManager_compute", warp_call={"fn": warp_fn})
        self.assertEqual(call_count[0], 4)


# ======================================================================
# resolve_manager_class
# ======================================================================


class TestResolveManagerClass(unittest.TestCase):
    """Tests for resolve_manager_class."""

    def test_stable_resolves_to_isaaclab_managers(self):
        switch = ManagerCallSwitch(cfg_source={"default": 0})
        cls = switch.resolve_manager_class("RewardManager")
        self.assertTrue(cls.__module__.startswith("isaaclab.managers"))
        # mode_override bypasses the config for class resolution
        switch = ManagerCallSwitch(cfg_source={"default": 2})
        cls = switch.resolve_manager_class("RewardManager", mode_override=ManagerCallMode.STABLE)
        self.assertTrue(cls.__module__.startswith("isaaclab.managers"))

    def test_warp_resolves_to_experimental_managers(self):
        switch = ManagerCallSwitch(cfg_source={"default": 1})
        cls = switch.resolve_manager_class("RewardManager")
        self.assertTrue(cls.__module__.startswith("isaaclab_experimental"))


# ======================================================================
# Manager name parsing
# ======================================================================


class TestManagerNameParsing(unittest.TestCase):
    """Tests for stage name → manager name extraction."""

    def test_invalid_stage_name_raises(self):
        switch = ManagerCallSwitch(cfg_source={"default": 1})
        with self.assertRaises(ValueError):
            switch.call_stage(stage="nounderscore", warp_call={"fn": lambda: None})


if __name__ == "__main__":
    unittest.main()
