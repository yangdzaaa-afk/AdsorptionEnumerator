"""Measure the desktop browser and its VTK viewport with a large test catalog."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform
from statistics import median
import tempfile
from time import perf_counter

from verify_desktop_interaction import native_window_capture, wait_for


def prepare_catalog(source, target, count):
    from adsorption_support.result_selection import safe_candidate_path

    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        samples = [(row, safe_candidate_path(source, row["file"]).read_bytes()) for row in reader]
    if len({row["binding_mode"] for row, _ in samples}) < 2:
        raise ValueError("Use a sample task with at least two binding modes")

    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    metadata["stats"] = {"accepted": count, "attempted": count}
    metadata["performance_fixture"] = {"rows": count, "source_structures": len(samples)}
    (target / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    with (target / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for index in range(count):
            row, geometry = samples[index % len(samples)]
            name = f"candidate_{index + 1:05d}.vasp"
            (target / name).write_bytes(geometry)
            writer.writerow({**row, "candidate_id": index + 1, "file": name})
    return len(samples)


def browse_catalog(target, count, evidence):
    from adsorption_support import gui, task_store
    from adsorption_support.result_selection import load_run
    from adsorption_support.tk_lifecycle import MainThreadGC

    task_store.default_store_path = lambda: target / "test-task-history.json"
    defaults = dict(gui.DEFAULTS, poscar="", adsorbate="", output=str(target / "unused"))
    timings = {"keyboard": [], "page": [], "filter": []}
    errors = []
    with MainThreadGC() as guard:
        root = gui.tk.Tk()
        guard.attach(root)
        root.report_callback_exception = lambda _kind, error, _tb: errors.append(str(error))
        app = gui.create_app(root, lambda **_kwargs: {}, defaults)
        root.geometry("+12+12")
        root.lift()
        root.update()
        view = app.embedded_preview

        def wait_for_frame(revision):
            wait_for(root, lambda: view._revision > revision and view._image is not None and not view._message_visible)
            file = app._result_rows[app._current_index]["file"]
            assert Path(view._path) == target / file

        def measure(name, action):
            revision = view._revision
            start = perf_counter()
            action()
            root.update_idletasks()
            table = perf_counter()
            wait_for_frame(revision)
            timings[name].append({"table_ms": round((table - start) * 1000, 2),
                                  "frame_ms": round((perf_counter() - start) * 1000, 2)})

        try:
            revision = view._revision
            start = perf_counter()
            app._run_selection_task("open", lambda: load_run(target))
            wait_for(root, lambda: not app._selection_busy, timeout=90)
            open_ms = round((perf_counter() - start) * 1000, 2)
            assert len(app._result_rows) == count and not app.result["missing_files"]
            assert len(app.tree.get_children()) == app.page_size
            wait_for_frame(revision)
            initial_frame_ms = round((perf_counter() - start) * 1000, 2)

            app.toggle_checked()
            checked = app._checked_files.copy()
            for _ in range(10):
                measure("keyboard", lambda: app._browser_key("Down"))
            for _ in range(5):
                measure("page", app.next_button.invoke)

            modes = [mode for mode in app.mode_combo.cget("values") if mode != "全部"]
            for mode in modes[:2] * 3:
                def filter_mode():
                    app.mode_combo.set(mode)
                    app._filter_changed()

                measure("filter", filter_mode)
                assert 0 < len(app._visible_rows()) < count
            assert app._checked_files == checked and not errors, errors
            native_window_capture(root)().save(evidence / "catalog-performance.png")
        finally:
            app.close()

    summaries = {name: {key: {"median": round(median(s[key] for s in samples), 2),
                              "max": max(s[key] for s in samples)} for key in ("table_ms", "frame_ms")}
                 for name, samples in timings.items()}
    return {"open_table_ms": open_ms, "open_first_frame_ms": initial_frame_ms,
            "measurements": timings, "summaries": summaries, "callback_errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Result from the Cu(111) desktop replay")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--rows", type=int, default=20_000)
    args = parser.parse_args()
    if args.rows < 2_000:
        parser.error("at least 2,000 rows are needed for the paging exercise")
    args.evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="adsorb-catalog-perf-") as workspace:
        target = Path(workspace).resolve()
        sources = prepare_catalog(args.result.resolve(), target, args.rows)
        record = browse_catalog(target, args.rows, args.evidence)
    record.update(platform=platform.platform(), rows=args.rows, source_structures=sources)
    report = json.dumps(record, ensure_ascii=False, indent=2)
    (args.evidence / "catalog-performance.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
