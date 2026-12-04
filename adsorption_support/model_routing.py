"""Conservative, versioned applicability checks before any model inference.

Profiles describe permitted exploratory use, never independent accuracy validation.
Element coverage alone cannot admit an adsorption interface.
"""

from copy import deepcopy
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .model_artifacts import adapter_digest, checkpoint_digest, checkpoint_present


VERSION = "model-applicability-1.2"
MACE_SOURCE = "https://huggingface.co/mace-foundations/mace-mh-1"
CHGNET_SOURCE = "https://github.com/CederGroupHub/chgnet"
PROFILES = {
    "public-catalog-unqualified": {"kind": "public_catalog", "system": "unqualified",
        "reference": "unverified", "evidence": "explicit public model catalog; adsorption domain not established"},
    "mace-mh1-omat-pbe": {"kind": "mace", "head": "omat_pbe", "system": "bulk",
        "reference": "PBE/PBE+U", "evidence": MACE_SOURCE},
    "mace-mh1-oc20-pbe": {"kind": "mace", "head": "oc20_usemppbe", "system": "adsorption",
        "reference": "PBE", "evidence": MACE_SOURCE,
        # A deliberately small operational allowlist, not the OC20 training
        # inventory or a claim of DFT accuracy for every matching interface.
        "adsorbate_smiles": ["[C-]#[O+]", "O=C=O", "O", "N", "N#N", "C", "[H][H]"],
        "adsorbate_elements": ["H", "C", "N", "O"],
        "substrate_elements": ["Ag", "Au", "Cu", "Pd", "Pt", "Al", "Zn", "Cd"],
        "max_atoms": 2000},
    "mace-mh1-omol": {"kind": "mace", "head": "omol", "system": "molecule",
        "reference": "wB97M-V", "evidence": MACE_SOURCE},
    "chgnet-mptrj": {"kind": "chgnet", "system": "bulk", "reference": "PBE/PBE+U",
        "evidence": CHGNET_SOURCE},
    "chgnet-r2scan": {"kind": "chgnet", "system": "bulk", "reference": "r2SCAN",
        "evidence": CHGNET_SOURCE},
    "nep89-unqualified": {"kind": "nep", "system": "unqualified",
        "reference": "unverified", "evidence": "installed GPUMD nep89_20250409; interface scope unverified"},
    "deepmd-water": {"kind": "deepmd", "system": "bulk", "reference": "unverified",
        "evidence": "installed CP2K DeePMD/water_dpa2.pth; water example, not an adsorption potential"},
    "deepmd-dpa31-omat": {"kind": "deepmd", "head": "Omat24", "system": "bulk", "reference": "PBE/PBE+U",
        "evidence": "shared kb-atst DPA-3.1-3M checkpoint with explicit Omat24 head"},
}
for _name, _adapter, _reference in (
    ("umlp-tece-oam", "tece", "OAM; reference unverified"),
    ("umlp-tace-oam", "tece", "OAM; reference unverified"),
    ("umlp-nequix-mp", "nequix", "PBE/PBE+U"),
    ("umlp-prophet-oame", "prophet", "OAME-MBD; reference unverified"),
    ("umlp-m3gnet-matpes-pbe", "m3gnet", "PBE"),
    ("umlp-dpa4-mptrj", "dpa4", "PBE/PBE+U"),
    ("umlp-dpa41-oam", "dpa4", "OAM; reference unverified"),
    ("umlp-equflash-oam", "equflash", "OAM; reference unverified"),
):
    PROFILES[_name] = {"kind": "shared_umlp", "adapter": _adapter, "system": "bulk", "reference": _reference,
        "evidence": "explicit shared uMLPs registry and installed material checkpoint; interface domain not established"}


def profile_for(config):
    name = config.get("profile")
    if name:
        if name not in PROFILES:
            raise ValueError(f"未知模型适用域 profile：{name}")
        if config.get("applicability"):
            raise ValueError("内置 profile 不可同时用 applicability 扩大适用域。")
        profile = deepcopy(PROFILES[name])
        if profile["kind"] != config["kind"] or (profile.get("head") and profile["head"] != config.get("head")):
            raise ValueError("模型种类／head 与适用域声明不匹配。")
        if profile.get("adapter") and profile["adapter"] != config.get("adapter"):
            raise ValueError("共享模型 adapter 与适用域声明不匹配。")
        return profile
    profile = config.get("applicability")
    if profile is None:
        return None
    required = {"system", "reference", "evidence", "substrate_elements", "adsorbate_elements", "adsorbate_smiles", "max_atoms"}
    if not isinstance(profile, dict) or set(profile) != required:
        raise ValueError("自定义 applicability 需要 system/reference/evidence/substrate_elements/adsorbate_elements/adsorbate_smiles/max_atoms。")
    if profile["system"] not in {"adsorption", "bulk", "molecule", "unqualified"}:
        raise ValueError("未知模型体系用途。")
    if any(not isinstance(profile[k], str) or not profile[k].strip() for k in ("reference", "evidence")):
        raise ValueError("模型适用域必须记录参考方法和证据。")
    from ase.data import atomic_numbers
    for key in ("substrate_elements", "adsorbate_elements"):
        if not isinstance(profile[key], list) or not profile[key] or any(e not in atomic_numbers for e in profile[key]):
            raise ValueError(f"{key} 必须为非空元素列表。")
    if not isinstance(profile["adsorbate_smiles"], list) or not profile["adsorbate_smiles"]:
        raise ValueError("自定义界面模型需要明确的吸附物 SMILES 清单。")
    for smiles in profile["adsorbate_smiles"]:
        canonical_smiles(smiles)
    if isinstance(profile["max_atoms"], bool) or not isinstance(profile["max_atoms"], int) or profile["max_atoms"] < 1:
        raise ValueError("模型 max_atoms 必须为正整数。")
    return deepcopy(profile)


def canonical_smiles(smiles):
    from rdkit import Chem
    graph = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if graph is None:
        raise ValueError("分子图缺失或 SMILES 无效。")
    return Chem.MolToSmiles(Chem.RemoveHs(graph), isomericSmiles=True)


def context_from_atoms(atoms):
    """Require explicit atom roles and molecular identity for interface calls."""
    tags = atoms.get_tags()
    identity = atoms.info.get("adsorption_identity", {})
    return {"system": "adsorption", "atom_count": len(atoms),
        "periodic": bool(np.any(atoms.pbc)), "roles_known": bool(np.any(tags == 2) and np.any(tags != 2)),
        "substrate_elements": sorted(set(np.array(atoms.get_chemical_symbols())[tags != 2])),
        "adsorbate_elements": sorted(set(np.array(atoms.get_chemical_symbols())[tags == 2])),
        "adsorbate_composition": dict(Counter(np.array(atoms.get_chemical_symbols())[tags == 2])),
        "identity": deepcopy(identity),
        "magnetic_state_requested": bool(np.any(atoms.get_initial_magnetic_moments())) or
            identity.get("combined_system_magnetic_state") is not None,
        "charge_requested": atoms.info.get("charge", 0), "spin_requested": atoms.info.get("spin", 1)}


def applicability_reasons(config, context):
    profile = profile_for(config)
    if profile is None:
        return ["缺少训练用途与适用域声明；元素覆盖不能代替界面适用性。"]
    reasons = []
    if profile["system"] != context["system"]:
        return [{"bulk": "体相材料模型，未声明适用于吸附界面。", "molecule": "纯分子模型，不能用于周期金属表面。"}.get(
            profile["system"], "尚未核实吸附界面适用域。")]
    if not context["periodic"] or not context["roles_known"]:
        reasons.append("缺少周期表面／吸附物原子角色。")
    for key in ("substrate_elements", "adsorbate_elements"):
        missing = set(context[key]) - set(profile[key])
        if missing:
            reasons.append(("表面" if key.startswith("substrate") else "吸附物") + "元素超出声明：" + ", ".join(sorted(missing)))
    if context["atom_count"] > profile["max_atoms"]:
        reasons.append("体系原子数超过此模型配置的处理范围。")
    identity = context["identity"]
    if (identity.get("molecular_charge") != 0 or identity.get("spin_multiplicity") not in {None, 1}
            or context["magnetic_state_requested"] or context["charge_requested"] != 0 or context["spin_requested"] != 1):
        reasons.append("电荷未知、带电或指定磁态／多重度；当前适配器不表达该电子态。")
    try:
        smiles = canonical_smiles(identity.get("canonical_smiles"))
        if smiles not in {canonical_smiles(s) for s in profile["adsorbate_smiles"]}:
            reasons.append("吸附物分子图不在此模型的保守适用清单中。")
        from rdkit import Chem
        graph = Chem.MolFromSmiles(smiles)
        if dict(Counter(a.GetSymbol() for a in Chem.AddHs(graph).GetAtoms())) != context["adsorbate_composition"]:
            reasons.append("吸附物原子组成与分子图不一致。")
        if any(a.GetNumRadicalElectrons() for a in graph.GetAtoms()):
            reasons.append("自由基需要经核实的电子态模型。")
    except ValueError:
        reasons.append("缺少可核对的吸附物分子图。")
    if config.get("dispersion") and profile["reference"] not in {"PBE", "PBE/PBE+U"}:
        reasons.append("附加 PBE 色散修正与模型参考方法不匹配。")
    return reasons


def route_options(run, settings, *, injected=False, log=None):
    """Filter each model independently, preserving configured order among matches."""
    if injected or not settings.models:
        return settings, {"version": VERSION, "decisions": [], "test_injection": injected}
    from pymatgen.io.vasp.inputs import Poscar
    from .single_point import accepted_rows, safe_source, scoring_atoms
    run = Path(run).resolve()
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    row = next(accepted_rows(run / Path(metadata.get("candidate_ledger", "candidate_ledger.jsonl")).name), None)
    context = None
    if row:
        structure = Poscar.from_file(safe_source(run, row["file"]), check_for_potcar=False).structure
        context = context_from_atoms(scoring_atoms(structure, metadata, None))
    from .catalog_models import CatalogSnapshot
    from .model_identity import model_identity
    decisions, selected, seen, snapshots = [], [], {}, {}
    primary_reference = None
    for config in settings.models:
        reasons = applicability_reasons(config, context) if context else ["没有可计算的候选结构。"]
        if not config.get("enabled", True):
            reasons.insert(0, "已停用：" + config["disabled_reason"])
        path = Path(config["path"]).expanduser()
        catalog_identity, source_hash, actual_hash = None, None, None
        validation_state, metadata_verifiable = None, None
        if config["kind"] == "public_catalog":
            try:
                root = str(Path(config["catalog_root"]).expanduser().resolve())
                if root not in snapshots:
                    snapshots[root] = CatalogSnapshot(root)
                catalog_identity = snapshots[root].resolve(config["weight_ref"],
                    **{key: config[key] for key in ("path", "python", "expected_sha256", "expected_catalog_sha256", "expected_adapter_sha256", "expected_runtime_sha256")},
                    verify_weights=not reasons)
                present = catalog_identity["file_present"]
                source_hash = catalog_identity["adapter_sha256"]
                actual_hash = catalog_identity["weights_sha256"] if catalog_identity["weights_verified"] else None
                validation_state = catalog_identity["validation_state"]
                metadata_verifiable = True
            except (OSError, ValueError, KeyError) as error:
                present = getattr(error, "file_present", None)
                validation_state = getattr(error, "validation_state", "metadata_unverifiable")
                metadata_verifiable = getattr(error, "metadata_verifiable", False)
                label = "公共模型权重核验失败：" if metadata_verifiable else "公共模型目录核验失败："
                reasons.append(label + str(error))
        else:
            present = checkpoint_present(config)
            validation_state = "present_unverified" if present else "weights_missing"
        if present is False:
            reasons.append("本地权重缺失。")
        if config.get("python") and not Path(config["python"]).is_file():
            reasons.append("模型专用解释器缺失。")
        if config.get("kind") == "shared_umlp":
            try:
                source_hash = adapter_digest(config["adapter_root"])
                if config.get("expected_adapter_sha256") and source_hash != config["expected_adapter_sha256"]:
                    reasons.append("共享适配器源码散列与注册记录不同。")
            except (OSError, ValueError):
                reasons.append("共享适配器目录缺失或不完整。")
        if config["kind"] != "public_catalog":
            actual_hash = checkpoint_digest(path) if present and not reasons else None
            if actual_hash:
                validation_state = "verified"
        if actual_hash and config.get("expected_sha256") and actual_hash != config["expected_sha256"]:
            reasons.append("权重散列与注册记录不同。")
            validation_state = "weights_integrity_failed"
        reference = (profile_for(config) or {}).get("reference")
        dispersion = config.get("dispersion")
        correction = {"functional": dispersion["functional"], "damping": dispersion.get("damping", "d3bj"),
            "three_body": dispersion.get("three_body", False)} if dispersion else None
        reference_signature = (reference, json.dumps(correction, sort_keys=True))
        identity = model_identity(config, actual_hash, catalog=catalog_identity, adapter_sha256=source_hash)
        key = identity["scientific_model_id"]
        if not reasons and key in seen:
            reasons.append("与已选模型使用相同权重、head 和色散设置，不重复计算。")
        if not reasons and primary_reference is not None and reference_signature != primary_reference:
            reasons.append("参考方法与主模型不同，不混入同一轮能量筛选。")
        if not reasons:
            selected.append(config)
            seen[key] = identity["registration_id"]
            primary_reference = reference_signature
        decision = {"name": config.get("name", path.name), "kind": config["kind"], "path": str(path),
            "profile": config.get("profile"), "reference": reference,
            "head_or_task": (catalog_identity["entry"].get("model_modal") or catalog_identity["entry"]["variant"])
                if catalog_identity else config.get("head") or config.get("task") or config.get("adapter"), "dispersion": correction,
            "adapter_sha256": source_hash,
            "file_present": present, "load_verified_this_run": False,
            "validation_state": validation_state, "metadata_verifiable": metadata_verifiable,
            "decision": "excluded" if reasons else "primary" if len(selected) == 1 else "reviewer",
            "reasons": reasons or ["符合已声明的保守适用域；本轮仍为探索性模型筛选。"],
            "checkpoint_sha256": actual_hash, "identity": identity}
        if key in seen and seen[key] != identity["registration_id"]:
            decision["duplicate_of_registration_id"] = seen[key]
        if catalog_identity is not None:
            decision["catalog"] = {key: catalog_identity[key] for key in ("catalog_sha256", "runtime_wrapper_sha256", "weights_digest_algorithm", "catalog_status", "weights_verified")}
            decision["weight_ref"] = config["weight_ref"]
        decisions.append(decision)
    report = {"version": VERSION, "input": context, "decisions": decisions,
        "requested_count": len(settings.models), "selected_count": len(selected),
        "fallback": "geometry_only" if not selected else None, "accuracy_validated": False,
        "model_independence_established": False,
        "catalog_snapshots": [snapshot.summary() for snapshot in snapshots.values()]}
    if log:
        for message in routing_messages(report):
            log(message)
    return replace(settings, models=tuple(selected)), report


def routing_messages(report):
    """Bound default verbosity when a shared catalog has many excluded models."""
    decisions = report.get("decisions", [])
    if not decisions:
        return []
    labels = {"excluded": "跳过", "primary": "主筛选", "reviewer": "独立复核"}
    def describe(item):
        return f"模型分流：{item['name']} → {labels[item['decision']]}；" + "；".join(item["reasons"])
    if len(decisions) <= 8:
        return [describe(item) for item in decisions]
    excluded = [item for item in decisions if item["decision"] == "excluded"]
    messages = [f"模型分流：注册 {len(decisions)} 个，适用 {len(decisions)-len(excluded)} 个，跳过 {len(excluded)} 个。"]
    messages.extend(describe(item) for item in decisions if item["decision"] != "excluded")
    for reasons, count in Counter("；".join(item["reasons"]) for item in excluded).items():
        messages.append(f"跳过 {count} 个模型：{reasons}")
    return messages


def attach_routing(result, report):
    """Keep the full decision trace beside every result, including fallback."""
    from .task_store import atomic_json
    result["model_routing"] = report
    loaded = {(m.get("checkpoint_sha256"), m.get("head_or_task")) for m in result.get("models", [])}
    registrations = {m["identity"]["registration_id"] for m in result.get("models", []) if m.get("identity")}
    reused = result.get("score_reuse", {}).get("model_evaluations_this_round") == 0
    for decision in report.get("decisions", []):
        matched = bool(decision["decision"] != "excluded" and (
            decision.get("identity", {}).get("registration_id") in registrations or
            decision.get("checkpoint_sha256") and
            (decision.get("checkpoint_sha256"), decision.get("head_or_task")) in loaded))
        decision["load_verified_this_run"] = matched and not reused
        if reused and matched:
            decision["load_evidence_reused"] = True
    path = Path(result["manifest"])
    atomic_json(path, {k: v for k, v in result.items() if k != "manifest"})
    recommendations = path.parent.parent / "recommendations.json"
    if recommendations.is_file():
        data = json.loads(recommendations.read_text(encoding="utf-8"))
        if data.get("manifest") == str(path.relative_to(path.parent.parent)):
            atomic_json(recommendations, {**data, "model_routing": report})
    return result
