# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check what the terminal of an output stream supports.

The ``isaaclab`` CLI imports this module before the runtime dependencies are installed, so it uses only the
standard library.
"""

import os
from typing import IO


def supports_color(stream: IO[str]) -> bool:
    """Return whether text written to a stream can use ANSI colors.

    Files and pipes get no escape codes, because the codes make the text hard to read there. The ``NO_COLOR``
    environment variable and ``TERM=dumb`` also turn the colors off.

    Args:
        stream: The output stream.

    Returns:
        True if the stream is a terminal that can show colors.
    """
    return (
        hasattr(stream, "isatty")
        and stream.isatty()
        and not os.environ.get("NO_COLOR")
        and os.environ.get("TERM") != "dumb"
    )
