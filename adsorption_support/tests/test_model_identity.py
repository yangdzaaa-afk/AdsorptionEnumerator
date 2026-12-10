"""Cross-interface duplicates and operation-local catalog snapshots."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.catalog_import import catalog_configurations
from adsorption_support.model_artifacts import file_digest
from adsorption_support.model_routing import attach_routing, route_options
from adsorption_support.model_worker import load_model
from adsorption_support.tests import test_catalog_models
from adsorption_support.tests.test_public_catalog_integration import configure
from adsorption_support.tests.test_single_point import geometric_run


installed = test_catalog_models.installed


def eligible(config):
    result = deepcopy(config)
    result.pop("profile", None)
    result["applicability"] = {"system": "adsorption", "reference": "synthetic fixture only",
        "evidence": "protocol fixture; no scientific checkpoint or DFT validation",
        "substrate_elements": ["Cu"], "adsorbate_elements": ["C", "O"],
        "adsorbate_smiles": ["[C-]#[O+]"], "max_atoms": 1000}
    return result


def mace_catalog(installed):
    configure(installed)
    installed["entry"].update(model_id="mace", variant="mp", available_heads=["default"], model_modal=None)
    installed["save"]()
    return eligible(catalog_configurations(installed["root"])[0])


def routed(tmp_path, models):
    run = geometric_run(tmp_path / "source")
    return route_options(run["output"], BackendOptions.from_dict({"models": models}))


def test_same_mace_checkpoint_through_native_and_public_interfaces_is_one_model(installed, tmp_path):
    public = mace_catalog(installed)
    native = eligible({"kind": "mace", "path": str(installed["path"]), "name": "native alias"})
    selected, report = routed(tmp_path, [native, public])
    assert selected.models == (native,)
    assert "不重复计算" in "；".join(report["decisions"][1]["reasons"])
    first, second = report["decisions"]
    assert second["checkpoint_sha256"] == public["expected_sha256"]
    assert first["identity"]["artifact_id"] == second["identity"]["artifact_id"]
    assert first["identity"]["scientific_model_id"] == second["identity"]["scientific_model_id"]
    assert first["identity"]["runtime_id"] != second["identity"]["runtime_id"]
    assert first["identity"]["registration_id"] != second["identity"]["registration_id"]


def test_catalog_aliases_of_same_bytes_and_conditioning_do_not_become_reviewers(installed, tmp_path):
    mace_catalog(installed)
    alias = deepcopy(installed["entry"])
    alias["weight_ref"] = "a-different-registration"
    installed["catalog"]["models"].append(alias)
    installed["save"]()
    models = [eligible(model) for model in catalog_configurations(installed["root"])]
    selected, report = routed(tmp_path, models)
    assert len(selected.models) == 1
    assert report["decisions"][1]["duplicate_of_registration_id"] == report["decisions"][0]["identity"]["registration_id"]


def test_same_artifact_with_distinct_explicit_heads_remains_distinct(installed, tmp_path):
    first = eligible({"kind": "mace", "path": str(installed["path"]), "head": "head-A"})
    second = {**first, "head": "head-B"}
    selected, report = routed(tmp_path, [first, second])
    assert len(selected.models) == 2
    a, b = [row["identity"] for row in report["decisions"]]
    assert a["artifact_id"] == b["artifact_id"]
    assert a["scientific_model_id"] != b["scientific_model_id"]
    assert not report["model_independence_established"]


def test_same_public_weights_with_different_modal_selection_remain_distinct(installed, tmp_path):
    configure(installed)
    alias = deepcopy(installed["entry"])
    alias.update(weight_ref="other-modal", model_modal="r2scan")
    installed["catalog"]["models"].append(alias)
    installed["save"]()
    selected, report = routed(tmp_path, [eligible(m) for m in catalog_configurations(installed["root"])])
    assert len(selected.models) == 2
    first, second = [row["identity"] for row in report["decisions"]]
    assert first["artifact_id"] == second["artifact_id"]
    assert first["scientific_model_id"] != second["scientific_model_id"]


def test_metadata_pin_failure_is_not_reported_as_missing_weights(installed, tmp_path):
    public = mace_catalog(installed)
    public["expected_adapter_sha256"] = "0" * 64
    selected, report = routed(tmp_path, [public])
    assert not selected.models
    decision = report["decisions"][0]
    assert decision["file_present"] is None
    assert decision["validation_state"] == "metadata_unverifiable"
    assert decision["metadata_verifiable"] is False
    assert "目录核验失败" in "；".join(decision["reasons"])
    assert "本地权重缺失" not in decision["reasons"]


@pytest.mark.parametrize("change,state,present", [("missing", "weights_missing", False),
    ("size", "weights_integrity_failed", True), ("sha", "weights_integrity_failed", True)])
def test_weight_absence_and_integrity_failure_remain_separate_from_metadata(installed, tmp_path, change, state, present):
    public = mace_catalog(installed)
    content = installed["path"].read_bytes()
    if change == "missing":
        installed["path"].unlink()
    elif change == "size":
        installed["path"].write_bytes(content + b"x")
    else:
        installed["path"].write_bytes(bytes([content[0] ^ 1]) + content[1:])
    selected, report = routed(tmp_path, [public])
    assert not selected.models
    decision = report["decisions"][0]
    assert decision["file_present"] is present
    assert decision["validation_state"] == state
    assert decision["metadata_verifiable"] is True
    assert not any("目录核验失败" in reason for reason in decision["reasons"])


def test_one_routing_call_parses_each_catalog_and_fingerprints_adapter_once(installed, tmp_path, monkeypatch):
    configure(installed)
    for number in range(3):
        alias = deepcopy(installed["entry"])
        alias["weight_ref"] = f"other-{number}"
        installed["catalog"]["models"].append(alias)
    installed["save"]()
    models = catalog_configurations(installed["root"])
    import adsorption_support.catalog_models as module
    calls = {"parse": 0, "adapter": 0, "weight_hash": 0}
    parse, adapter, digest = module.load_catalog, module._adapter_identity, module.file_digest

    def load(*args):
        calls["parse"] += 1
        return parse(*args)

    def fingerprint(*args):
        calls["adapter"] += 1
        return adapter(*args)

    def hashed(path):
        calls["weight_hash"] += Path(path) == installed["path"]
        return digest(path)

    monkeypatch.setattr(module, "load_catalog", load)
    monkeypatch.setattr(module, "_adapter_identity", fingerprint)
    monkeypatch.setattr(module, "file_digest", hashed)
    selected, _ = routed(tmp_path, models)
    assert not selected.models
    assert calls == {"parse": 1, "adapter": 1, "weight_hash": 0}


@pytest.mark.parametrize("missing_identity", [False, True])
def test_loaded_public_model_requires_current_registration_identity(installed, tmp_path, missing_identity):
    public = mace_catalog(installed)
    _, report = routed(tmp_path, [public])
    _, identity = load_model(public)
    if missing_identity:
        identity.pop("identity")
    manifest = tmp_path / "result.json"
    result = {"manifest": str(manifest), "models": [identity]}
    attach_routing(result, report)
    assert report["decisions"][0]["load_verified_this_run"] is not missing_identity
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved["model_routing"]["decisions"][0]["load_verified_this_run"] is not missing_identity
    result["score_reuse"] = {"model_evaluations_this_round": 0}
    attach_routing(result, report)
    assert not report["decisions"][0]["load_verified_this_run"]
    assert report["decisions"][0]["load_evidence_reused"] is not missing_identity


def test_matgl_three_file_artifact_matches_public_and_shared_interfaces(installed, tmp_path):
    configure(installed)
    folder = installed["platform"] / "models/matgl/test"
    folder.mkdir(parents=True)
    paths = []
    for name in ("model.json", "model.pt", "state.pt"):
        path = folder / name
        path.write_bytes(name.encode())
        paths.append(path)
    installed["entry"].update(model_id="matgl", relative_path=folder.relative_to(installed["platform"]).as_posix(),
                               model_modal=None)
    installed["catalog"]["files"] = [{"path": p.relative_to(installed["platform"]).as_posix(),
        "sha256": file_digest(p), "bytes": p.stat().st_size} for p in paths]
    installed["save"]()
    code = installed["root"] / "code"
    (code / "umlp/backends").mkdir(parents=True)
    (code / "umlp/registry.py").write_text("# fixture", encoding="utf-8")
    (code / "umlp/backends/base.py").write_text("# fixture", encoding="utf-8")
    public = eligible(catalog_configurations(installed["root"])[0])
    shared = eligible({"kind": "shared_umlp", "adapter": "m3gnet", "adapter_root": str(code), "path": str(folder)})
    selected, report = routed(tmp_path, [shared, public])
    assert selected.models == (shared,)
    assert report["decisions"][0]["identity"]["artifact_id"] == report["decisions"][1]["identity"]["artifact_id"]


@pytest.mark.parametrize("change", ["adapter", "catalog", "wrapper", "new_helper"])
def test_operation_snapshot_rejects_changes_instead_of_reusing_stale_metadata(installed, change):
    from adsorption_support.catalog_models import CatalogSnapshot
    snapshot = CatalogSnapshot(installed["root"])
    snapshot.resolve("7net-test", verify_weights=False)
    path = {"adapter": installed["adapter"], "catalog": installed["root"] / "catalog.json",
            "wrapper": installed["wrapper"], "new_helper": installed["root"] / "code/new_helper.py"}[change]
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n# changed during this operation\n")
    with pytest.raises(ValueError, match="快照"):
        snapshot.resolve("7net-test", verify_weights=False)


def test_snapshot_does_not_cache_successful_weight_verification(installed):
    from adsorption_support.catalog_models import CatalogSnapshot
    snapshot = CatalogSnapshot(installed["root"])
    snapshot.resolve("7net-test")
    original = installed["path"].read_bytes()
    installed["path"].write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="散列"):
        snapshot.resolve("7net-test")


def test_separate_operations_read_new_metadata_instead_of_using_global_cache(installed):
    from adsorption_support.catalog_models import CatalogSnapshot
    first = CatalogSnapshot(installed["root"]).resolve("7net-test", verify_weights=False)
    installed["entry"]["status"] = "failed"
    installed["save"]()
    second = CatalogSnapshot(installed["root"]).resolve("7net-test", verify_weights=False)
    assert first["catalog_status"] == "passed" and second["catalog_status"] == "failed"
    assert first["catalog_sha256"] != second["catalog_sha256"]


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="POSIX public runtime wrapper fixture")
def test_staged_identity_uses_container_runtime_and_checks_catalog_source(installed, tmp_path, monkeypatch):
    import sys
    import shlex
    from adsorption_support.staged_screening import input_identity
    from adsorption_support.tests.test_public_catalog_integration import container_settings
    configure(installed)
    # The public host wrapper deliberately cannot run inside this fixture.
    installed["wrapper"].write_text("#!/bin/sh\nexit 91\n", encoding="utf-8")
    runtime = container_settings(installed)
    python = Path(runtime["materials"]["python"])
    python.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + ' "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    model = eligible(catalog_configurations(installed["root"], runtime)[0])
    run = geometric_run(tmp_path / "staged-source")
    metadata = json.loads(Path(run["metadata"]).read_text(encoding="utf-8"))
    settings = BackendOptions.from_dict({"models": [model], "model_mode": "screen_relax"})
    monkeypatch.setenv("SINGULARITY_CONTAINER", runtime["materials"]["container"])
    assert len(input_identity(Path(run["output"]), metadata, settings)) == 64
    with installed["adapter"].open("a", encoding="utf-8") as stream:
        stream.write("\n# changed after registration\n")
    with pytest.raises(ValueError, match="散列"):
        input_identity(Path(run["output"]), metadata, settings)
