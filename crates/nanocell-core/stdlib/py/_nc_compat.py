"""Internal Monty compatibility helpers invoked lazily by Nanocell's AST rewriter."""

import io as _io
import sys as _sys
from pathlib import Path as _Path
import _nanocell_runtime as _nc_rt

__all__ = [
    "_nc_path_read_text",
    "_nc_path_write_text",
    "_nc_sys_exit",
    "_nc_sys_stderr_buffer_write",
    "_nc_sys_stderr_write",
    "_nc_sys_stdin",
    "_nc_sys_stdout_buffer_write",
    "_nc_sys_stdout_write",
]

_STDIN_STREAM = None


def _is_utf8(encoding):
    if encoding is None:
        return True
    return str(encoding).lower().replace("_", "-") in ("utf-8", "utf8")


def _nc_path_write_text(obj, data, encoding=None, errors=None, newline=None):
    if not isinstance(obj, _Path):
        kwargs = {}
        if encoding is not None:
            kwargs["encoding"] = encoding
        if errors is not None:
            kwargs["errors"] = errors
        if newline is not None:
            kwargs["newline"] = newline
        return obj.write_text(data, **kwargs)
    if not isinstance(data, str):
        raise TypeError(f"data must be str, not {type(data).__name__}")
    text = data
    if newline is not None and newline != "" and newline != "\n":
        text = text.replace("\n", newline)
    if _is_utf8(encoding) and errors is None:
        return obj.write_text(text)
    raw = text.encode(encoding or "utf-8", errors or "strict")
    obj.write_bytes(raw)
    return len(text)


def _nc_path_read_text(obj, encoding=None, errors=None, newline=None):
    if not isinstance(obj, _Path):
        kwargs = {}
        if encoding is not None:
            kwargs["encoding"] = encoding
        if errors is not None:
            kwargs["errors"] = errors
        if newline is not None:
            kwargs["newline"] = newline
        return obj.read_text(**kwargs)
    if _is_utf8(encoding) and errors is None and newline is None:
        return obj.read_text()
    raw = obj.read_bytes()
    text = raw.decode(encoding or "utf-8", errors or "strict")
    if newline is None:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _nc_sys_exit(code=0):
    if code is None:
        raise SystemExit("0")
    if isinstance(code, bool):
        raise SystemExit("1" if code else "0")
    raise SystemExit(str(code))


class _NcStdinStream(_io.StringIO):
    """In-memory text stream backing `sys.stdin` in Monty executions."""

    def __init__(self, text):
        _io.StringIO.__init__(self, text)
        self.encoding = "utf-8"
        self.errors = "strict"
        self.buffer = _io.BytesIO(text.encode("utf-8"))

    def isatty(self):
        return False


def _nc_sys_stdin():
    global _STDIN_STREAM
    if _STDIN_STREAM is None:
        _STDIN_STREAM = _NcStdinStream(_nc_rt.stdin_text())
    return _STDIN_STREAM


def _nc_sys_stdout_write(s):
    if not isinstance(s, str):
        raise TypeError(f"write() argument must be str, not {type(s).__name__}")
    print(s, end="")
    return len(s)


def _nc_sys_stdout_buffer_write(b):
    if isinstance(b, str):
        raise TypeError("a bytes-like object is required, not 'str'")
    raw = bytes(b)
    print(raw.decode("utf-8", "replace"), end="")
    return len(raw)


def _nc_sys_stderr_write(s):
    if not isinstance(s, str):
        raise TypeError(f"write() argument must be str, not {type(s).__name__}")
    print(s, end="", file=_sys.stderr)
    return len(s)


def _nc_sys_stderr_buffer_write(b):
    if isinstance(b, str):
        raise TypeError("a bytes-like object is required, not 'str'")
    raw = bytes(b)
    print(raw.decode("utf-8", "replace"), end="", file=_sys.stderr)
    return len(raw)
