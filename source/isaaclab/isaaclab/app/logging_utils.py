# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend-agnostic application of the Python logging level.

The logging intent expressed by the ``--verbose`` / ``--info`` CLI arguments must be
honored by every simulation backend, not just the Kit-based one. Keeping the application
here (rather than inside :class:`~isaaclab_isaacsim.app.KitLauncher`) lets the kitless launch path
apply the same level without constructing Kit.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from typing import IO, Literal, TextIO

from ..utils.logger import ColoredFormatter

_INFO_HANDLER_NAME = "isaaclab_info_stream"
_FALLBACK_HANDLER_NAME = "isaaclab_fallback_stream"


@contextmanager
def force_log_level(level: int):
    """Context manager that temporarily lowers the root logger and its handlers to *level*, then restores them.

    Args:
        level: The logging level to enforce inside the block (e.g. :data:`logging.INFO`).
    """
    root = logging.getLogger()
    saved_root = root.level
    saved_handlers = [(h, h.level) for h in root.handlers]
    root.setLevel(level)
    for h, _ in saved_handlers:
        h.setLevel(level)
    try:
        yield
    finally:
        root.setLevel(saved_root)
        for h, saved in saved_handlers:
            h.setLevel(saved)


def apply_python_logging_level(level: int) -> None:
    """Apply a Python logging level to the root logger and its handlers.

    Args:
        level: The logging level to apply.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for handler in root_logger.handlers:
        handler.setLevel(level)


def resolve_python_logging_level(args: dict | None = None) -> int:
    """Return the level requested with ``--verbose`` / ``--info``, also read from ``sys.argv``.

    The root logger's level is not used because :func:`ensure_console_handlers` lowers it to INFO.

    Args:
        args: Parsed launcher arguments. Defaults to None, in which case only ``sys.argv`` is inspected.

    Returns:
        :data:`logging.DEBUG` for ``--verbose``, :data:`logging.INFO` for ``--info``, otherwise
        :data:`logging.WARNING`.
    """
    args = {} if args is None else args
    if args.get("verbose", False) or "--verbose" in sys.argv:
        return logging.DEBUG
    if args.get("info", False) or "--info" in sys.argv:
        return logging.INFO
    return logging.WARNING


def ensure_console_handlers(level: int, fallback: bool = True) -> None:
    """Print Isaac Lab INFO records on stdout and, when no other handler does, warnings on stderr.

    On a terminal, the warnings print in yellow and the errors in red, so they stand out from the output of native
    libraries. Redirected output stays plain, and the ``NO_COLOR`` environment variable turns the colors off.

    Lowers the root logger to INFO so that Isaac Lab INFO records are created. Pass ``fallback=False`` once
    another handler prints warnings, such as Kit's log bridge. Safe to call repeatedly.

    Args:
        level: The requested Python logging level, e.g. from :func:`resolve_python_logging_level`.
        fallback: Whether to print warnings on stderr when no other handler is configured.
    """
    root = logging.getLogger()
    handlers = {handler.name: handler for handler in root.handlers}
    if not fallback and _FALLBACK_HANDLER_NAME in handlers:
        root.removeHandler(handlers.pop(_FALLBACK_HANDLER_NAME))
    if level > logging.WARNING:
        return
    info_handler = handlers.get(_INFO_HANDLER_NAME)
    if info_handler is None:
        info_handler = StdStreamHandler("stdout")
        info_handler.name = _INFO_HANDLER_NAME
        info_handler.addFilter(_is_isaaclab_info)
        info_handler.setFormatter(logging.Formatter("[INFO]: %(message)s"))
        root.addHandler(info_handler)
    # apply_python_logging_level() sets every root handler to the requested level; this one stays at INFO
    info_handler.setLevel(logging.INFO)
    has_other_handlers = any(name not in (_INFO_HANDLER_NAME, _FALLBACK_HANDLER_NAME) for name in handlers)
    if fallback and not has_other_handlers:
        fallback_handler = handlers.get(_FALLBACK_HANDLER_NAME)
        if fallback_handler is None:
            fallback_handler = StdStreamHandler("stderr")
            fallback_handler.name = _FALLBACK_HANDLER_NAME
            fallback_handler.addFilter(lambda record: not _is_isaaclab_info(record))
            formatter = ColoredFormatter if _supports_color(fallback_handler.stream) else logging.Formatter
            fallback_handler.setFormatter(formatter("[%(levelname)s]: %(message)s"))
            root.addHandler(fallback_handler)
        fallback_handler.setLevel(level)
    root.setLevel(min(level, logging.INFO))


def configure_console_logging(args: dict | None = None) -> int:
    """Apply the ``--verbose`` / ``--info`` level and set up the console handlers for an entry point.

    Command-line entry points call this first so that messages logged before a simulation runtime
    starts reach the console.

    Args:
        args: Parsed launcher arguments. Defaults to None, in which case only ``sys.argv`` is inspected.

    Returns:
        The applied logging level.
    """
    level = resolve_python_logging_level(args)
    apply_python_logging_level(level)
    ensure_console_handlers(level)
    return level


def _is_isaaclab_info(record: logging.LogRecord) -> bool:
    """Return whether *record* is an INFO record from an Isaac Lab logger."""
    return record.levelno == logging.INFO and record.name.startswith("isaaclab")


class StdStreamHandler(logging.StreamHandler):
    """Stream handler that writes to whatever ``sys.stdout`` or ``sys.stderr`` is when each record is emitted.

    A handler that bound the stream when installed under a temporary redirection, such as a notebook hiding
    simulation output in a temporary file, would keep writing to that file after it is closed.

    Args:
        stream_name: The :mod:`sys` attribute to write to.
    """

    def __init__(self, stream_name: Literal["stdout", "stderr"]) -> None:
        # skip StreamHandler.__init__, which binds a fixed stream
        logging.Handler.__init__(self)
        self.stream_name = stream_name
        self._stream: TextIO | None = None

    @property
    def stream(self) -> TextIO:
        """The stream given to :meth:`setStream`, otherwise the current ``sys.<stream_name>``."""
        return getattr(sys, self.stream_name) if self._stream is None else self._stream

    @stream.setter
    def stream(self, stream: TextIO) -> None:
        self._stream = stream


def _supports_color(stream: IO[str]) -> bool:
    """Return whether text written to a stream can use ANSI colors.

    ``NO_COLOR`` turns the colors off. ``FORCE_COLOR`` turns them on for output that is not a terminal but shows
    colors, such as CI logs. Otherwise, only a terminal other than ``TERM=dumb`` gets colors, so that files and
    pipes get no escape codes.
    """
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return os.environ.get("TERM") != "dumb" and hasattr(stream, "isatty") and stream.isatty()
