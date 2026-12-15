# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Module for handling instruction displays in Isaac Lab environments."""

import logging
from typing import TYPE_CHECKING, Any

from pxr import Gf

from isaaclab.envs.mimic_env_cfg import MimicEnvCfg

if TYPE_CHECKING:
    from ..isaac_teleop_cfg import IsaacTeleopCfg

logger = logging.getLogger(__name__)


def log_teleop_controls(teleop_cfg: "IsaacTeleopCfg") -> None:
    """Log session hotkeys and the standard controls of the resolved device.

    Args:
        teleop_cfg: Resolved Capture configuration. The built-in SE(3) keyboard and
            SpaceMouse application names select their device instructions, including when
            no device was requested on the command line. Other application names receive
            a documentation link instead of guessed bindings for a custom pipeline.
    """
    logger.info("Isaac Capture control keys: [B] start/resume  [P] pause  [R] reset and pause (B resumes)")
    logger.info("Focus the visualizer window for keyboard input.")
    if teleop_cfg.app_name == "IsaacLabKeyboardSe3":
        logger.info("Keyboard translation: X W/S, Y A/D, Z Q/E")
        logger.info("Keyboard rotation: X Z/X, Y T/G, Z C/V")
        logger.info("[K] toggle gripper/suction (when enabled by the task)")
    elif teleop_cfg.app_name == "IsaacLabSpaceMouseSe3":
        logger.info("SpaceMouse: push/pull the knob to translate; tilt/twist to rotate")
        logger.info("Left button: toggle gripper/suction (when enabled by the task)")
        logger.info("Right button: reset and pause; press B in the visualizer window to resume")
    logger.info(
        "Device controls: https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/how-to/keyboard_teleoperation.html"
    )


class InstructionDisplay:
    """Handles instruction display for different teleop devices."""

    def __init__(self, xr: bool):
        self.xr = xr

        if self.xr:
            from isaaclab.ui.xr_widgets import show_instruction

            self._display_subtask = lambda text: show_instruction(
                text, "/_xr/stage/xrCamera", Gf.Vec3f(1.25, 0.3, -2), target_prim_path="/subtask_instruction"
            )
            self._display_demo = lambda text: show_instruction(
                text, "/_xr/stage/xrCamera", Gf.Vec3f(-1.25, 0.3, -2), target_prim_path="/demo_complete"
            )
        else:
            # without labels (no Kit window) each new message is logged instead
            self.subtask_label = None
            self.demo_label = None
            self._logged_text = {}
            self._display_subtask = lambda text: self._set_text("subtask", self.subtask_label, text)
            self._display_demo = lambda text: self._set_text("demo", self.demo_label, text)

    def _set_text(self, slot: str, label, text: str) -> None:
        if label is not None:
            label.text = text
        elif self._logged_text.get(slot) != text:
            # Subtask instructions repeat every step; log each message once when it changes.
            self._logged_text[slot] = text
            logger.info(text)

    def set_labels(self, subtask_label, demo_label):
        """Set the instruction labels for non-handtracking displays."""
        self.subtask_label = subtask_label
        self.demo_label = demo_label

    def show_subtask(self, text):
        """Display subtask instruction."""
        self._display_subtask(text)

    def show_demo(self, text):
        """Display demo completion message."""
        self._display_demo(text)


def show_subtask_instructions(
    instruction_display: InstructionDisplay, prev_subtasks: dict, obv: dict, env_cfg: Any
) -> None:
    """
    Detect changes in subtasks and display the changes.

    Args:
        instruction_display: Display handler for showing instructions
        prev_subtasks: Previous subtask terms
        obv: Current observation with subtask terms
        env_cfg: Environment configuration containing subtask descriptions
    """
    if not isinstance(env_cfg, MimicEnvCfg):
        return
    subtasks = obv[0].get("subtask_terms")
    if subtasks is None:
        return

    # Currently only supports one end effector
    eef_name = list(env_cfg.subtask_configs.keys())[0]
    subtask_configs = env_cfg.subtask_configs[eef_name]

    all_false = True
    for subtask_config in subtask_configs:
        term_signal = subtask_config.subtask_term_signal
        if term_signal is None:
            continue

        current_state = subtasks[term_signal].item()
        prev_state = prev_subtasks.get(term_signal, False)

        if current_state:
            all_false = False

        # Show message when state changes from False to True
        if current_state and not prev_state:
            instruction_display.show_subtask(f"Next objective: {subtask_config.next_subtask_description}")

        # Update the previous state
        prev_subtasks[term_signal] = current_state

    # If all tasks are false, show the first task's description
    if all_false and subtask_configs:
        first_task = subtask_configs[0]
        instruction_display.show_subtask(f"Current objective: {first_task.description}")
