"""Keep cyclic Tk cleanup on the Python main thread during a GUI session.

Tk objects can survive ``destroy()`` in Python reference cycles. Automatic
cyclic collection from a scientific worker would then finalize their Tcl
interpreter on that worker. A caller owns this context outside the complete
Tk lifetime, drops its application/root references after all workers finish,
and only then closes the context. Destroy events deliberately do not release
the guard, because those objects are still live in the destroy callback.
"""

from __future__ import annotations

import gc
import threading
import weakref


_owners = set()
_originally_enabled = None


def _require_main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Tk garbage-collection ownership must stay on the main thread.")


class MainThreadGC:
    """Temporarily replace automatic cyclic GC with main-thread collections.

    ``attach(root)`` schedules periodic collection while Tk is running. It
    does not retain the root or bind to destruction. The final ``close()``
    collects once more and restores the previous automatic-GC state after
    the last concurrent guard closes. Ordinary reference-count cleanup is
    unaffected; workers must still avoid owning or calling Tk objects.
    """

    def __init__(self, root=None, *, interval_ms=1000):
        if int(interval_ms) != interval_ms or interval_ms < 1:
            raise ValueError("GC collection interval must be a positive integer.")
        self.interval_ms = int(interval_ms)
        self._initial_root = weakref.ref(root) if root is not None else None
        self._root = None
        self._timer = None
        self._active = False

    def __enter__(self):
        global _originally_enabled
        _require_main_thread()
        if self._active:
            return self
        if not _owners:
            _originally_enabled = gc.isenabled()
        _owners.add(id(self))
        self._active = True
        gc.disable()
        gc.collect()
        if self._initial_root is not None:
            root = self._initial_root()
            self._initial_root = None
            if root is not None:
                self.attach(root)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def attach(self, root):
        """Use an existing root's timer; call only inside the active context."""
        _require_main_thread()
        if not self._active:
            raise RuntimeError("Enter MainThreadGC before attaching a Tk root.")
        self._cancel_timer()
        self._root = weakref.ref(root) if root is not None else None
        self._schedule()
        return self

    def _schedule(self):
        root = self._root() if self._root is not None else None
        if not self._active or root is None:
            return
        try:
            self._timer = root.after(self.interval_ms, self._collect)
        except Exception:
            # A destroyed Tk root has no event loop. Final collection and GC
            # restoration still belong to the enclosing context's close().
            self._timer = None

    def _collect(self):
        _require_main_thread()
        self._timer = None
        if not self._active:
            return
        gc.collect()
        self._schedule()

    def _cancel_timer(self):
        root = self._root() if self._root is not None else None
        timer, self._timer = self._timer, None
        if root is not None and timer is not None:
            try:
                root.after_cancel(timer)
            except Exception:
                pass  # Root destruction already removes its pending timers.

    def close(self):
        """Collect after Tk/worker teardown and restore automatic GC once."""
        global _originally_enabled
        _require_main_thread()
        if not self._active:
            return
        self._cancel_timer()
        self._root = None
        self._initial_root = None
        self._active = False
        try:
            gc.collect()
        finally:
            _owners.discard(id(self))
            if not _owners:
                restore_enabled, _originally_enabled = _originally_enabled, None
                if restore_enabled:
                    gc.enable()
                else:
                    gc.disable()
