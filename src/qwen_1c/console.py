"""Console-only encoding fallback; stored model/data files stay UTF-8."""
from __future__ import annotations

import builtins
import sys


def safe_print(*objects, sep=" ", end="\n", file=None, flush=False):
    """Preserve text where possible, escape unsupported glyphs on legacy consoles."""
    stream = sys.stdout if file is None else file
    if stream is None:
        return
    sep = " " if sep is None else sep
    end = "\n" if end is None else end
    if not isinstance(sep, str) or not isinstance(end, str):
        raise TypeError("sep and end must be strings or None")
    text = sep.join(str(value) for value in objects) + end
    encoding = getattr(stream, "encoding", None)
    if encoding:
        # Preflight the complete line, avoiding a partially written line on error.
        text = text.encode(encoding, errors="backslashreplace").decode(encoding)
    builtins.print(text, end="", file=stream, flush=flush)
