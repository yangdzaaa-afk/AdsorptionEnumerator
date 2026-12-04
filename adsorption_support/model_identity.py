"""Content identity is independent of registration names and runtime wrappers.

Only identical artifacts and compatible, explicit loader conditioning are
deduplicated. Different serializations are not inferred to be independent or
equivalent models. These identities grant no applicability qualification.
"""

import hashlib
import json
from pathlib import Path, PurePosixPath
import sys


VERSION = "model-identities-1"


def _identity(kind, value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return kind + ":" + hashlib.sha256(encoded).hexdigest()


def _tree_hash(rows):
    result = hashlib.sha256()
    for name, digest in sorted(rows):
        encoded = name.encode("utf-8")
        result.update(len(encoded).to_bytes(8, "big"))
        result.update(encoded)
        result.update(bytes.fromhex(digest))
    return result.hexdigest()


def _artifact(config, digest, catalog):
    if catalog is None:
        if digest is None:
            return None
        directory = config["kind"] == "shared_umlp" and config.get("adapter") == "m3gnet"
        return {"format": "sha256-tree" if directory else "sha256-file", "sha256": digest}
    entry, rows = catalog["entry"], catalog["manifest"]
    relative = entry["relative_path"]
    if len(rows) == 1 and rows[0]["path"] == relative:
        return {"format": "sha256-file", "sha256": rows[0]["sha256"]}
    directory = not any(row["path"] == relative for row in rows)
    parent = PurePosixPath(relative) if directory else PurePosixPath(relative).parent
    content = [(PurePosixPath(row["path"]).relative_to(parent).as_posix(), row["sha256"]) for row in rows]
    return {"format": "sha256-tree", "sha256": _tree_hash(content)}


def _conditioning(config, catalog):
    kind = config["kind"]
    family = "matgl" if kind == "shared_umlp" and config.get("adapter") == "m3gnet" else (
        config.get("adapter") if kind == "shared_umlp" else kind)
    if catalog is None:
        values = {key: config[key] for key in ("head", "task", "checkpoint_version") if config.get(key) is not None}
        if kind == "mace":
            values["head"] = config.get("head") or "automatic-default"
        return family, values
    entry = catalog["entry"]
    family = entry["model_id"]
    values = {key: entry[key] for key in ("head", "ensemble_member") if entry.get(key) is not None}
    if entry.get("model_modal") is not None:
        values["modal"] = entry["model_modal"]
    if family == "mace":
        if entry["variant"] == "mp" and entry.get("available_heads") == ["default"] and entry.get("head") is None:
            values = {"head": "automatic-default"}
        else:
            # Do not equate distinct convenience loaders or ambiguous multihead
            # defaults merely because their serialized artifact is shared.
            values.update(loader_variant=entry["variant"], available_heads=entry.get("available_heads"))
    return family, values


def model_identity(config, digest=None, *, catalog=None, adapter_sha256=None):
    artifact = _artifact(config, digest, catalog)
    family, conditioning = _conditioning(config, catalog)
    correction = config.get("dispersion")
    if correction:
        correction = {"functional": correction["functional"], "damping": correction.get("damping", "d3bj"),
                      "three_body": correction.get("three_body", False)}
    artifact_id = _identity("artifact", artifact) if artifact else None
    scientific = {"artifact_id": artifact_id, "family": family, "conditioning": conditioning,
                  "correction": correction}
    runtime = {key: config.get(key) for key in ("kind", "python", "device", "dtype", "adapter", "adapter_root",
        "catalog_root", "expected_adapter_sha256", "expected_runtime_sha256", "container_runtime")}
    runtime["adapter_sha256"] = adapter_sha256 or (catalog or {}).get("adapter_sha256")
    runtime["python"] = str(Path(config.get("python") or sys.executable).expanduser().absolute())
    registration = {key: value for key, value in config.items() if key not in {"threads", "timeout"}}
    for key in ("path", "python", "adapter_root", "catalog_root"):
        if registration.get(key):
            path = Path(registration[key]).expanduser()
            registration[key] = str(path.absolute() if key == "python" else path.resolve())
    ensemble = None
    if catalog and family == "aimnet2":
        companion = next((row["sha256"] for row in catalog["manifest"]
                          if PurePosixPath(row["path"]).name == "config.json"), None)
        if companion:
            ensemble = _identity("ensemble", {"family": family, "configuration_sha256": companion,
                "directory": str(Path(catalog["path"]).parent)})
    return {"version": VERSION, "artifact_id": artifact_id, "artifact": artifact,
        "artifact_verified": bool(digest) if catalog is None else catalog["weights_verified"],
        "scientific_model_id": _identity("model", scientific) if artifact_id else None,
        "scientific_specification": scientific, "runtime_id": _identity("runtime", runtime),
        "registration_id": _identity("registration", registration), "ensemble_id": ensemble,
        "ensemble_member": (catalog or {}).get("entry", {}).get("ensemble_member"),
        "independence_established": False, "interface_accuracy_validated": False}
