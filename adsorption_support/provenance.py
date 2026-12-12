"""Small, deterministic provenance helpers for adsorption runs.

The functions in this module deliberately use only the Python standard
library.  In particular, ``replay_argv`` returns argument tokens and never
invokes a subprocess; callers can display or save the command for a later
manual replay.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import platform
import sys


PROVENANCE_SCHEMA_VERSION = "adsorption-provenance-1"


def file_identity(path):
    """Return a stable identity for a local input/source file."""
    path = Path(path).expanduser().resolve()
    digest = sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "size_bytes": size}


def freeze_selection(run, candidate_ids, output, *, selection_policy, context=None):
    """Bind an explicit ordered choice to immutable generation and input bytes.

    Plain original POSCARs are supported; edited or transformed exports need
    a separately verified transformation chain, rather than a guessed link.
    """
    run = Path(run).expanduser().resolve()
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    context = dict(context or {})
    origin = "independent_slab_smiles" if str(metadata.get("input", "")).startswith("smiles:") else "other_molecular_input"
    factual = {"seed": metadata.get("seed"), "raw_pose_budget": metadata.get("sampling", {}).get("max_candidates"),
               "input_origin": origin}
    slab_hash = metadata.get("input_files", {}).get("poscar", {}).get("sha256")
    smiles = metadata.get("identity", {}).get("canonical_smiles")
    if slab_hash and smiles:
        factual["input_sha256"] = sha256(json.dumps({"slab_sha256": slab_hash, "smiles": smiles},
                                                   sort_keys=True).encode()).hexdigest()
    for key, value in factual.items():
        if key in context and context[key] != value:
            raise ValueError(f"冻结选样上下文 {key} 与生成记录不一致。")
        context[key] = value
    ledger = run / Path(metadata.get("candidate_ledger", "candidate_ledger.jsonl")).name
    ids = list(candidate_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("选样顺序中有重复候选编号。")
    requested = set(ids)
    rows = {}
    with ledger.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("candidate_id") in requested and row.get("file") and not row.get("reason"):
                if row["candidate_id"] in rows:
                    raise ValueError("候选台账编号重复。")
                rows[row["candidate_id"]] = row
    if set(rows) != requested:
        raise ValueError("部分选样候选不在保留台账中。")
    entries = []
    for rank, cid in enumerate(ids, 1):
        row = rows[cid]
        source = (run / row["file"]).resolve()
        if not source.is_relative_to(run):
            raise ValueError("候选文件越出源任务目录。")
        identity = file_identity(source)
        if not row.get("source_file_sha256") or row["source_file_sha256"] != identity["sha256"]:
            raise ValueError("源 POSCAR 缺少生成时散列或已被修改；不能认证来源链。")
        entries.append({"rank": rank, "candidate_id": cid, "sampled_id": row.get("sampled_id"),
                        "source_file": identity, "expected_input_sha256": identity["sha256"]})
    result = {"schema_version": "adsorption-selection-lineage-1", "metadata": file_identity(metadata_path),
              "candidate_ledger": file_identity(ledger), "selection_policy": selection_policy,
              "context": context, "entries": entries,
              "scope": "ordered_original_candidates;no_unverified_coordinate_transform"}
    with Path(output).open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def verify_selection_lineage(reference, attempts, *, base=Path(".")):
    """Verify selection order, original ledger membership and VASP input hashes."""
    reasons, manifest = [], {}
    try:
        if not isinstance(reference, dict) or not reference.get("sha256"):
            raise ValueError("缺少冻结选样清单及散列。")
        path = (Path(base) / reference["path"]).resolve()
        if file_identity(path)["sha256"] != reference["sha256"]:
            raise ValueError("选样清单散列不符。")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != "adsorption-selection-lineage-1":
            raise ValueError("选样清单版本不支持。")
        for key in ("metadata", "candidate_ledger"):
            if file_identity(manifest[key]["path"])["sha256"] != manifest[key]["sha256"]:
                raise ValueError("源生成元数据或候选台账已改变。")
        entries = manifest["entries"]
        if len(attempts) > len(entries):
            raise ValueError("DFT 尝试数超出冻结选样顺序。")
        ids = [entry["candidate_id"] for entry in entries]
        if len(ids) != len(set(ids)) or [entry["rank"] for entry in entries] != list(range(1, len(entries) + 1)):
            raise ValueError("冻结选样编号或顺序不完整。")
        with Path(manifest["candidate_ledger"]["path"]).open(encoding="utf-8") as handle:
            retained = {row["candidate_id"]: row for row in map(json.loads, handle)
                        if row.get("file") and not row.get("reason")}
        for entry, attempt in zip(entries, attempts, strict=False):
            cid = entry["candidate_id"]
            row = retained.get(cid, {})
            source = file_identity(entry["source_file"]["path"])
            if (attempt.get("candidate_id") != cid or attempt.get("expected_input_sha256") != entry["expected_input_sha256"]
                    or source["sha256"] != entry["expected_input_sha256"]
                    or row.get("source_file_sha256") != source["sha256"]
                    or row.get("file") != Path(entry["source_file"]["path"]).name):
                raise ValueError("候选台账、实际选样顺序或 DFT 输入散列不一致。")
    except (OSError, ValueError, KeyError, TypeError) as error:
        reasons.append(str(error))
    return {"verified": not reasons, "reasons": reasons, "context": manifest.get("context", {}),
            "selection_policy": manifest.get("selection_policy"), "scope": "ordered_original_candidate_to_DFT_input"}


def package_versions(names=("numpy", "scipy", "pymatgen", "ase", "rdkit")):
    """Resolve installed package versions without importing optional packages."""
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def source_hashes(root, *, script="adsorption-C.py", package="adsorption_support"):
    """Hash the source files that define a generated result."""
    root = Path(root).expanduser().resolve()
    paths = [root / script, *sorted((root / package).glob("*.py"))]
    return {
        path.relative_to(root).as_posix(): file_identity(path)["sha256"]
        for path in paths if path.is_file()
    }


def replay_argv(config, *, script=None, python=None):
    """Build executable argv tokens for a saved effective configuration.

    The returned list is data only.  It is safe to persist in JSON and leaves
    all quoting to the eventual caller's command runner.
    """
    # Keep one mapping for the GUI/task store and for generation metadata so
    # a saved replay command cannot silently drift from the public parser.
    from adsorption_support.task_store import cli_argv

    root = Path(__file__).resolve().parent.parent
    return cli_argv(config, script=script or root / "adsorption-C.py",
                    python=python or sys.executable)


def generation_provenance(poscar, source, *, effective_config=None, root=None, surface_identity=None):
    """Create the reusable metadata block attached to a generation report."""
    poscar = Path(poscar).expanduser().resolve()
    source = dict(source or {})
    inputs = {"poscar": surface_identity or file_identity(poscar)}
    if source.get("resolved_as") == "local_file" and source.get("source"):
        inputs["molecule_file"] = source.get("source_file_identity") or file_identity(source["source"])
    root = Path(root or Path(__file__).resolve().parent.parent).expanduser().resolve()
    config = deepcopy(dict(effective_config or {}))
    script = root / "adsorption-C.py"
    return {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "input_files": inputs,
        "software": {
            "version": "3.9",
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
            "source_hash_basis": "on_disk_source_at_generation",
            "source_sha256": source_hashes(root),
        },
        "effective_config": config,
        "replay_argv": replay_argv(config, script=script),
    }
