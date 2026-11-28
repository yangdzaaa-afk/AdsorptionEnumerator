"""Main-window shutdown waits for queue workers to flush their final state."""

from adsorption_support import gui
from adsorption_support.queue_panel import QueuePanel


class _Root:
    def __init__(self):
        self.callbacks = []
        self.destroyed = False

    def after(self, _delay, callback):
        self.callbacks.append(callback)
        return len(self.callbacks)

    def after_cancel(self, _identifier):
        return None

    def destroy(self):
        self.destroyed = True


class _Queue:
    def __init__(self):
        self._running = True
        self._closed = False


def _closing_app(root, queue):
    app = object.__new__(gui.AdsorptionApp)
    app.root = root
    app._closing = True
    app._destroyed = False
    app.running = False
    app._selection_busy = False
    app._native_process = None
    app._queue_panels = [queue]
    app._queue_close_wait_id = None
    app._poll_id = "poll"
    app._cancel_native_poll = lambda: None
    return app


def test_main_close_waits_for_queue_to_finish_before_destroying_root():
    root = _Root()
    queue = _Queue()
    app = _closing_app(root, queue)

    app._maybe_finish_close()
    assert not root.destroyed
    assert len(root.callbacks) == 1

    queue._running = False
    queue._closed = True
    root.callbacks.pop()()
    assert root.destroyed
    assert app._destroyed


def test_closed_queue_panel_can_be_closed_again_without_touching_tk():
    panel = object.__new__(QueuePanel)
    panel._closed = True
    # This is the path used when both a child-window close and the main-window
    # close protocol observe the same panel.
    QueuePanel.close(panel)


def test_direct_frame_destroy_cancels_pending_poll(monkeypatch):
    panel = object.__new__(QueuePanel)
    panel._closed = False
    panel._after = "queue-poll"
    cancelled = []
    destroyed = []
    panel.after_cancel = cancelled.append
    monkeypatch.setattr(gui.ttk.Frame, "destroy", lambda value: destroyed.append(value))

    QueuePanel.destroy(panel)

    assert cancelled == ["queue-poll"]
    assert panel._after is None
    assert panel._closed
    assert destroyed == [panel]
