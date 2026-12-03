# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminal output of the native OVRTX messages.

OVRTX prints its native messages to the terminal and writes them to its log file. A camera sensor above the
renderer buffer limit fails its first frame, and OVRTX prints errors for it, also when a smaller group of
environments then renders. This module keeps these messages in the log file only.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .ovrtx_shader_cache import acquire_settings_applier

if TYPE_CHECKING:
    from ovrtx import RendererConfig

logger = logging.getLogger(__name__)

# OVRTX reads the terminal level once per process, when the first renderer starts. The log file has its own level.
TERMINAL_LEVEL_SETTING = "--/log/outputStreamLevel=Fatal"

# Whether OVRTX prints to the terminal itself, as the first renderer of the process chose. None before that choice.
_log_to_terminal: bool | None = None


def prepare_native_log(config: RendererConfig, log_file_path: str, log_to_terminal: bool | None) -> None:
    """Keep the native OVRTX messages below fatal out of the terminal, unless ``log_to_terminal`` is set.

    Call it before each OVRTX renderer of the process starts. OVRTX reads the terminal level once, when the first
    renderer starts, so the first call decides. A later call with another choice only warns.

    Args:
        config: The configuration the renderer will be constructed with. See :func:`acquire_settings_applier`.
        log_file_path: The log file that keeps the messages. Without it, OVRTX prints to the terminal.
        log_to_terminal: Whether OVRTX prints its messages to the terminal itself. None keeps the native terminal
            output without a choice of the caller, so a later call with another choice does not warn.
    """
    global _log_to_terminal
    has_choice = log_to_terminal is not None
    log_to_terminal = log_to_terminal is not False or not log_file_path
    if _log_to_terminal is not None:
        if has_choice and log_to_terminal != _log_to_terminal:
            logger.warning(
                "OVRTX reads its terminal output once per process, and the first renderer chose log_to_terminal=%s."
                " The log_to_terminal=%s of a later renderer has no effect.",
                _log_to_terminal,
                log_to_terminal,
            )
        return
    _log_to_terminal = log_to_terminal
    if log_to_terminal:
        return
    apply_setting = acquire_settings_applier(config)
    if apply_setting is None:
        cause = "has no settings extension"
    elif not apply_setting(TERMINAL_LEVEL_SETTING):
        cause = "rejected the terminal log level"
    else:
        logger.info(
            "OVRTX writes its messages to the log file %s and prints only fatal messages to the terminal."
            " Set log_to_terminal=True in the OVRTX renderer configuration to print all of them to the terminal.",
            log_file_path,
        )
        return
    _log_to_terminal = True
    logger.warning(
        "This OVRTX runtime %s, so OVRTX prints its messages to the terminal. The log file %s also has them.",
        cause,
        log_file_path,
    )
