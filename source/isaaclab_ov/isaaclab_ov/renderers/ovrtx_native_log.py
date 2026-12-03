# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminal output of the native OVRTX messages.

OVRTX prints its native messages to the terminal and writes them to its log file. A camera sensor above the
renderer buffer limit fails its first frame, and OVRTX prints errors for it, also when a smaller group of
environments then renders. This module receives the native warnings and errors through the OVRTX log callback and
prints them with the Python logger, so the renderer can hold back the messages of a failed first frame. The log file
keeps every message.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import threading
from typing import TYPE_CHECKING

from .ovrtx_shader_cache import acquire_settings_applier

if TYPE_CHECKING:
    from ovrtx import RendererConfig

logger = logging.getLogger(__name__)

# OVRTX reads the terminal level once per process, when the first renderer starts. The log file has its own level.
# The native terminal output keeps the fatal messages, so the callback leaves them out.
TERMINAL_LEVEL_SETTING = "--/log/outputStreamLevel=Fatal"

# Severities of ovx_log_severity_t in ovx/logging_types.h.
_OVX_LOG_WARNING = 0
_OVX_LOG_FATAL = 2
_LOG_LEVELS = {-2: logging.DEBUG, -1: logging.INFO, 0: logging.WARNING, 1: logging.ERROR}

# A flush waits at most this long for messages that OVRTX has not delivered yet [ns].
_FLUSH_TIMEOUT_NS = 1_000_000_000


class _OvxString(ctypes.Structure):
    """ovx_string_t. The text has no terminating zero."""

    _fields_ = [("ptr", ctypes.c_void_p), ("length", ctypes.c_size_t)]


class _LogMessage(ctypes.Structure):
    """ovx_log_message_t up to ``message``. Every OVRTX version has the fields up to ``message``."""

    _fields_ = [
        ("thisSize", ctypes.c_size_t),
        ("severity", ctypes.c_int),
        ("libraryName", _OvxString),
        ("channel", _OvxString),
        ("timestampNs", ctypes.c_uint64),
        ("elapsedTimeNs", ctypes.c_uint64),
        ("filePath", _OvxString),
        ("lineNumber", ctypes.c_uint32),
        ("functionName", _OvxString),
        ("processId", ctypes.c_uint32),
        ("threadId", ctypes.c_uint32),
        ("sequenceNumber", ctypes.c_uint64),
        ("message", _OvxString),
    ]


class _Timeout(ctypes.Structure):
    """ovrtx_timeout_t."""

    _fields_ = [("time_out_ns", ctypes.c_uint64)]


_LogCallback = ctypes.CFUNCTYPE(None, ctypes.POINTER(_LogMessage), ctypes.c_void_p)

_lock = threading.Lock()
# Whether OVRTX prints to the terminal itself, as the first renderer of the process chose. None before that choice.
_log_to_terminal: bool | None = None
# The native library while the callback is installed.
_lib: ctypes.CDLL | None = None
# Messages that a NativeMessageHold holds back, or None when messages print at once.
_held: list[tuple[int, str]] | None = None


def _text(string: _OvxString) -> str:
    return ctypes.string_at(string.ptr, string.length).decode("utf-8", "replace") if string.ptr else ""


def _receive(level: int, text: str) -> None:
    """Print a native message, or hold it back."""
    with _lock:
        if _held is not None:
            _held.append((level, text))
            return
    logger.log(level, text)


def _on_message(message, _user_data) -> None:
    """Receive one native message, on the native thread that logs it."""
    try:
        fields = message.contents
        if fields.severity >= _OVX_LOG_FATAL:
            return
        _receive(_LOG_LEVELS.get(fields.severity, logging.ERROR), f"[{_text(fields.channel)}] {_text(fields.message)}")
    except Exception:  # noqa: BLE001 - an exception must not reach the native caller.
        pass


# The native library keeps a pointer to this object, so it must live until the callback is removed.
_callback = _LogCallback(_on_message)
# A NULL function pointer removes the callback. ctypes does not convert None for a function pointer argument.
_NO_CALLBACK = _LogCallback()


def _load_log_functions() -> ctypes.CDLL | None:
    """Return the native library that :func:`acquire_settings_applier` loaded, with its log functions declared.

    Returns:
        The library, or None if it has no log callback functions.
    """
    from ovrtx._src import bindings as ovrtx_bindings

    lib = ovrtx_bindings._ovrtx_loader._lib
    if not (hasattr(lib, "ovrtx_set_log_callback") and hasattr(lib, "ovrtx_flush_log")):
        return None
    lib.ovrtx_set_log_callback.argtypes = [ctypes.c_int, ctypes.c_void_p, _LogCallback, ctypes.c_void_p]
    lib.ovrtx_set_log_callback.restype = ovrtx_bindings.ovrtx_result_t
    lib.ovrtx_flush_log.argtypes = [_Timeout]
    lib.ovrtx_flush_log.restype = ovrtx_bindings.ovrtx_result_t
    return lib


def _set_callback(lib: ctypes.CDLL, callback: _LogCallback) -> bool:
    """Install the callback for warnings and above, or remove it with :data:`_NO_CALLBACK`.

    Returns:
        Whether OVRTX accepted the call.
    """
    return lib.ovrtx_set_log_callback(_OVX_LOG_WARNING, None, callback, None).status == 0


def _remove_callback() -> None:
    """Remove the callback before the interpreter shuts down. Later messages go to the log file only."""
    global _lib
    if _lib is not None:
        _set_callback(_lib, _NO_CALLBACK)
        _lib = None


def _flush() -> None:
    """Wait for the messages that the native threads logged before this call."""
    lib = _lib
    if lib is not None:
        lib.ovrtx_flush_log(_Timeout(_FLUSH_TIMEOUT_NS))


def prepare_native_log(config: RendererConfig, log_file_path: str, log_to_terminal: bool | None) -> None:
    """Print the native OVRTX warnings and errors with the Python logger, unless ``log_to_terminal`` is set.

    The native terminal output then shows only fatal messages. Call it before each OVRTX renderer of the process
    starts. OVRTX reads the terminal level once, when the first renderer starts, so the first call decides. A later
    call with another choice only warns.

    Args:
        config: The configuration the renderer will be constructed with. See :func:`acquire_settings_applier`.
        log_file_path: The log file that keeps every message. Without it, OVRTX prints to the terminal itself.
        log_to_terminal: Whether OVRTX prints its messages to the terminal itself. None keeps the native terminal
            output without a choice of the caller, so a later call with another choice does not warn.
    """
    global _lib, _log_to_terminal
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
    lib = _load_log_functions() if apply_setting is not None else None
    if apply_setting is None:
        cause = "has no settings extension"
    elif lib is None or not _set_callback(lib, _callback):
        cause = "has no log callback"
    elif not apply_setting(TERMINAL_LEVEL_SETTING):
        # With the native terminal output, each message would print twice.
        _set_callback(lib, _NO_CALLBACK)
        cause = "rejected the terminal log level"
    else:
        _lib = lib
        atexit.register(_remove_callback)
        logger.info(
            "Isaac Lab prints the OVRTX warnings and errors. The log file %s keeps the OVRTX messages."
            " Set log_to_terminal=True in the OVRTX renderer configuration to let OVRTX print to the terminal itself.",
            log_file_path,
        )
        return
    _log_to_terminal = True
    logger.warning(
        "This OVRTX runtime %s, so OVRTX prints its messages to the terminal itself. The log file %s also has them.",
        cause,
        log_file_path,
    )


class NativeMessageHold:
    """Hold back the native messages in a ``with`` block.

    At the end of the block, the held messages print. If the block ends without an exception, the messages up to
    the last :meth:`mark_failure` stay out of the terminal. The log file has them. Without the callback, or inside
    another hold, the hold has no effect.

    Args:
        enabled: Whether to hold back the messages. False gives a hold without effect.
    """

    def __init__(self, enabled: bool = True):
        self._enabled = enabled
        self._active = False
        self._num_failure_messages = 0

    def mark_failure(self) -> None:
        """Mark the messages so far as the messages of a failure that the block recovers from."""
        if not self._active:
            return
        _flush()
        with _lock:
            self._num_failure_messages = len(_held)

    def __enter__(self) -> NativeMessageHold:
        global _held
        with _lock:
            self._active = self._enabled and _lib is not None and _held is None
            if self._active:
                _held = []
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        global _held
        if not self._active:
            return
        try:
            _flush()
        finally:
            with _lock:
                held, _held = _held, None
        if exc_type is None:
            held = held[self._num_failure_messages :]
        for level, text in held:
            logger.log(level, text)
