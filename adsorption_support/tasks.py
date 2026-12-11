"""Sequential, restartable-input batch generation without GUI dependencies."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid

from .task_store import atomic_json, default_task_name, file_label, reuse_settings


QUEUE_VERSION = "adsorption-queue-1"


def load_queue_record(path):
    """Read the completed queue state saved by the current task format."""
    path = Path(path).expanduser().resolve(strict=True)
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema_version") != QUEUE_VERSION
            or record.get("status") not in ("completed", "completed_with_errors", "cancelled")
            or not isinstance(record.get("items"), list) or not record["items"]):
        raise ValueError("队列记录缺少当前格式的完成状态。")
    for index, item in enumerate(record["items"], start=1):
        if (not isinstance(item, dict) or type(item.get("index")) is not int or item["index"] != index
                or not isinstance(item.get("settings"), dict)
                or not all(isinstance(item.get(field), str) for field in ("name", "input", "poscar", "status"))
                or not all(item.get(field) is None or isinstance(item[field], str) for field in ("output", "error"))):
            raise ValueError(f"队列记录的第 {index} 项无效。")
    return {**record, "queue_record": str(path)}


def run_queue(inputs, settings, generate_callback, *, cancel_event=None, on_update=None, output=None):
    """Run molecule inputs/pair dictionaries one at a time, preserving failures.

    A string item replaces only ``adsorbate``. A dictionary may replace
    ``adsorbate``, ``poscar``, ``name`` and/or ``settings``; its effective
    configuration is recorded before generation. Each item gets a unique
    output root, and an error in one item does not prevent the next item.
    Call this function from the GUI's worker thread; it creates no threads.
    """
    items = list(inputs)
    if not items:
        raise ValueError("队列中至少需要一个分子或表面-分子配对。")
    cancel_event = cancel_event or threading.Event()
    root = Path(output or settings.get("output") or "adsorption_output").expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = root / f"queue_{stamp}_{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    record = {"schema_version": QUEUE_VERSION, "status": "running", "output": str(directory),
              "created_utc": datetime.now(timezone.utc).isoformat(), "items": []}
    for index, item in enumerate(items, start=1):
        entry = {"adsorbate": item} if isinstance(item, str) else dict(item)
        config = deepcopy(dict(settings))
        for field, change in (("adsorbate", "molecule"), ("poscar", "surface")):
            if field in entry and entry[field] != settings.get(field):
                config = reuse_settings(config, change=change, value=entry[field])
        overrides = entry.get("settings") or {}
        if "options" in overrides:
            config["options"] = {**config.get("options", {}), **overrides["options"]}
        config.update({key: value for key, value in overrides.items() if key != "options"})
        for key in ("adsorbate", "poscar"):
            if key in entry:
                config[key] = entry[key]
        name = str(entry.get("name") or default_task_name(config))
        config["output"] = str(directory / f"{index:03d}_{file_label(name)}")
        record["items"].append({"index": index, "name": name, "input": str(config.get("adsorbate", "")),
                                "poscar": str(config.get("poscar", "")), "status": "pending",
                                "output": None, "error": None, "settings": config})
    path = directory / "queue.json"

    def publish(item=None):
        atomic_json(path, record)
        if on_update is not None:
            on_update(deepcopy(record if item is None else item))

    publish()
    for item in record["items"]:
        if cancel_event.is_set():
            item["status"] = "not_started"
            continue
        item["status"] = "running"
        publish(item)
        config = deepcopy(item["settings"])
        # GUI-only names cannot become unexpected generator keyword args.
        for key in ("task_name", "queue_inputs", "identity"):
            config.pop(key, None)
        try:
            result = generate_callback(**config, cancel_event=cancel_event)
            status = result.get("stats", {}).get("status", "completed")
            backend_status = result.get("backend", {}).get("status")
            if backend_status in {"failed", "completed_with_errors", "completed_with_model_skips"}:
                status = "backend_incomplete"
            elif backend_status == "cancelled":
                status = "cancelled"
            item.update(status=status, output=result.get("output"), result=result)
            if backend_status is not None:
                item["backend_status"] = backend_status
        except Exception as error:
            item.update(status="failed", error=f"{type(error).__name__}: {error}")
        publish(item)
    if cancel_event.is_set():
        record["status"] = "cancelled"
    elif any(item["status"] in {"failed", "no_valid_candidates", "backend_incomplete"} for item in record["items"]):
        record["status"] = "completed_with_errors"
    else:
        record["status"] = "completed"
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    publish()
    return {**record, "queue_record": str(path)}
