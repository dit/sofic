"""Inline diagrams in terminals that support the kitty graphics protocol.

The protocol is specified at https://sw.kovidgoyal.net/kitty/graphics-protocol/.
"""

from __future__ import annotations

import base64
import math
import os
import struct
from typing import TextIO

# Graphviz points per terminal row: 11pt node labels then come out about as tall as the terminal's text.
_POINTS_PER_ROW = 14
# Largest base64 payload of one escape sequence.
_CHUNK = 4096


def supports_kitty_graphics(stream: TextIO) -> bool:
    """Whether ``stream`` is a kitty or Ghostty terminal outside tmux and screen.

    Multiplexers drop the protocol's escape sequences unless configured to pass them through.
    """
    env = os.environ
    if "TMUX" in env or "STY" in env or not stream.isatty():
        return False
    return (
        env.get("TERM") in ("xterm-kitty", "xterm-ghostty")
        or env.get("TERM_PROGRAM") == "ghostty"
        or "KITTY_WINDOW_ID" in env
    )


def terminal_graph_attr(stream: TextIO) -> dict[str, str]:
    """Graphviz ``dpi`` and ``size`` matching a diagram to the terminal's text and window.

    Empty when the terminal does not report its size in pixels.
    """
    try:
        import fcntl
        import termios

        winsize = fcntl.ioctl(stream.fileno(), termios.TIOCGWINSZ, bytes(8))
    except (ImportError, OSError, ValueError):
        return {}
    rows, _, width, height = struct.unpack("4H", winsize)
    if rows < 3 or not width or not height:
        return {}
    row = height / rows
    dpi = round(72 * row / _POINTS_PER_ROW)
    # Fit the window, leaving two rows for the prompt; Graphviz rounds pixel sizes up.
    width_in = math.floor(1000 * width / dpi) / 1000
    height_in = math.floor(1000 * (height - 2 * row) / dpi) / 1000
    return {"dpi": str(dpi), "size": f"{width_in},{height_in}"}


def kitty_image(png: bytes) -> str:
    """Escape sequences that display ``png`` at the cursor."""
    data = base64.standard_b64encode(png).decode("ascii")
    chunks = [data[i : i + _CHUNK] for i in range(0, len(data), _CHUNK)]
    parts = []
    for i, chunk in enumerate(chunks):
        keys = "a=T,f=100,q=2," if i == 0 else ""  # transmit and display a PNG, without replies
        more = int(i < len(chunks) - 1)
        parts.append(f"\x1b_G{keys}m={more};{chunk}\x1b\\")
    return "".join(parts)
