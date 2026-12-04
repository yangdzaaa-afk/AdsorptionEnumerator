"""Explicit UTF-8 boundaries for isolated JSON workers, independent of locale."""

import sys


def configure_utf8_stdio():
    """Pin worker pipes only; do not alter the application's global locale."""
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")
    reconfigure = getattr(sys.stderr, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="backslashreplace")
