"""GC ownership tests use fake event loops and never initialize native Tk."""

import threading
from unittest.mock import Mock

import pytest

from adsorption_support import tk_lifecycle


class FakeRoot:
    def __init__(self):
        self.callbacks = {}
        self.next_timer = 0
        self.cancelled = []

    def after(self, delay, callback):
        assert delay > 0
        self.next_timer += 1
        timer = str(self.next_timer)
        self.callbacks[timer] = callback
        return timer

    def after_cancel(self, timer):
        self.cancelled.append(timer)
        self.callbacks.pop(timer, None)

    def tick(self):
        timer = next(iter(self.callbacks))
        self.callbacks.pop(timer)()


@pytest.fixture
def fake_gc(monkeypatch):
    # Isolate the simulated manager from a real outer GUI-test session guard.
    monkeypatch.setattr(tk_lifecycle, "_owners", set())
    monkeypatch.setattr(tk_lifecycle, "_originally_enabled", None)
    state = {"enabled": True}
    fake = Mock()
    fake.isenabled.side_effect = lambda: state["enabled"]
    fake.disable.side_effect = lambda: state.update(enabled=False)
    fake.enable.side_effect = lambda: state.update(enabled=True)
    monkeypatch.setattr(tk_lifecycle, "gc", fake)
    yield fake, state
    assert not tk_lifecycle._owners


def test_collects_on_main_timer_then_restores_original_state(fake_gc):
    fake, state = fake_gc
    root = FakeRoot()
    with tk_lifecycle.MainThreadGC(root, interval_ms=10) as owner:
        assert not state["enabled"]
        assert fake.collect.call_count == 1
        root.tick()
        assert fake.collect.call_count == 2
        assert len(root.callbacks) == 1
        assert owner._active
    assert state["enabled"]
    assert fake.collect.call_count == 3
    assert not root.callbacks
    owner.close()
    assert fake.collect.call_count == 3


def test_attach_after_enter_and_replace_root_cancels_previous_timer(fake_gc):
    first, second = FakeRoot(), FakeRoot()
    with tk_lifecycle.MainThreadGC() as owner:
        owner.attach(first)
        owner.attach(second)
        assert not first.callbacks
        assert len(first.cancelled) == 1
        assert len(second.callbacks) == 1
    assert not second.callbacks


def test_multiple_owners_can_close_out_of_order_without_early_enable(fake_gc):
    fake, state = fake_gc
    first = tk_lifecycle.MainThreadGC().__enter__()
    second = tk_lifecycle.MainThreadGC().__enter__()
    first.close()
    assert not state["enabled"]
    second.close()
    assert state["enabled"]
    assert fake.enable.call_count == 1


def test_previously_disabled_gc_stays_disabled_and_exception_propagates(fake_gc):
    fake, state = fake_gc
    state["enabled"] = False
    with pytest.raises(ValueError, match="caller"):
        with tk_lifecycle.MainThreadGC():
            raise ValueError("caller")
    assert not state["enabled"]
    fake.enable.assert_not_called()


def test_destroyed_root_does_not_restore_gc_before_context_closes(fake_gc):
    fake, state = fake_gc
    root = FakeRoot()
    with tk_lifecycle.MainThreadGC(root):
        root.after = Mock(side_effect=RuntimeError("destroyed root"))
        root.after_cancel = Mock(side_effect=RuntimeError("destroyed root"))
        root.tick()
        assert not state["enabled"]
    assert state["enabled"]
    assert fake.collect.call_count == 3


def test_worker_cannot_enter_attach_collect_or_close(fake_gc):
    fake, _ = fake_gc
    errors = []
    root = FakeRoot()
    with tk_lifecycle.MainThreadGC(root) as owner:
        before = fake.collect.call_count

        def worker():
            for call in (tk_lifecycle.MainThreadGC().__enter__, lambda: owner.attach(root),
                         owner._collect, owner.close):
                try:
                    call()
                except RuntimeError as error:
                    errors.append(str(error))

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert len(errors) == 4
        assert fake.collect.call_count == before
        assert owner._active


def test_attach_requires_active_context_and_interval_is_valid(fake_gc):
    with pytest.raises(RuntimeError, match="Enter"):
        tk_lifecycle.MainThreadGC().attach(FakeRoot())
    for interval in (0, -1, 1.5):
        with pytest.raises(ValueError, match="interval"):
            tk_lifecycle.MainThreadGC(interval_ms=interval)
