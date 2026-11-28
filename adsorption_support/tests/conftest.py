"""Collect closed Tk object cycles on the thread that created their interpreter."""

import gc

import pytest


@pytest.fixture(autouse=True)
def isolated_task_history(monkeypatch, tmp_path):
    from adsorption_support import task_store

    monkeypatch.setattr(task_store, "default_store_path", lambda: tmp_path / "task-history.json")


@pytest.fixture(scope="session", autouse=True)
def tk_gc_session(request):
    # Repeated Tk roots intentionally exercise lifecycle bugs. Without this
    # outer scope, a later scientific/queue worker can collect the previous
    # test's closed interpreter and Tcl terminates the entire process.
    native_ui = any(item.path.name.startswith(("test_gui", "test_queue"))
                    for item in request.session.items)
    if not native_ui:
        yield
        return
    from adsorption_support.tk_lifecycle import MainThreadGC

    with MainThreadGC():
        yield
        gc.collect()
