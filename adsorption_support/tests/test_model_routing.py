"""Applicability counterexamples and no-inference geometry fallback."""

from copy import deepcopy
import json
from pathlib import Path

from ase import Atoms
import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.model_routing import applicability_reasons, context_from_atoms, route_options
from adsorption_support.models import LocalModelCalculator
from adsorption_support.refinement import refine_result
from adsorption_support.result_catalog import screening_summary
from adsorption_support.result_selection import load_run
from adsorption_support.tests.test_single_point import geometric_run


@pytest.fixture
def requires_real_soap():
    pytest.importorskip("dscribe", reason="真实 SOAP fallback 集成测试需要 requirements-backend.txt")


def model(path="unused"):
    return {"kind": "mace", "path": str(path), "head": "oc20_usemppbe", "profile": "mace-mh1-oc20-pbe"}


def context():
    atoms = Atoms("AgCO", positions=[[0, 0, 0], [0, 0, 2], [0, 0, 3.15]], cell=[8, 8, 20], pbc=True)
    atoms.set_tags([1, 2, 2])
    atoms.info["adsorption_identity"] = {"canonical_smiles": "[C-]#[O+]", "molecular_charge": 0,
        "spin_multiplicity": None}
    return context_from_atoms(atoms)


def test_small_closed_shell_surface_profile_matches_without_claiming_spin():
    value = context()
    assert not applicability_reasons(model(), value)
    assert value["identity"]["spin_multiplicity"] is None


@pytest.mark.parametrize("config,reason", [
    ({"kind": "mace", "head": "omat_pbe", "profile": "mace-mh1-omat-pbe"}, "体相"),
    ({"kind": "mace", "head": "omol", "profile": "mace-mh1-omol"}, "纯分子"),
    ({"kind": "chgnet", "profile": "chgnet-mptrj"}, "体相"),
    ({"kind": "nep", "profile": "nep89-unqualified"}, "尚未核实"),
    ({"kind": "mace"}, "缺少训练用途"),
])
def test_element_coverage_does_not_admit_bulk_or_molecular_models(config, reason):
    assert reason in "；".join(applicability_reasons(config, context()))


@pytest.mark.parametrize("change,reason", [
    ({"substrate_elements": ["Fe"]}, "表面元素"),
    ({"adsorbate_elements": ["F"]}, "吸附物元素"),
    ({"atom_count": 2001}, "原子数"),
    ({"periodic": False}, "周期表面"),
    ({"roles_known": False}, "原子角色"),
    ({"magnetic_state_requested": True}, "电子态"),
    ({"charge_requested": -1}, "电子态"),
    ({"spin_requested": 3}, "电子态"),
    ({"adsorbate_composition": {"C": 1, "O": 2}}, "组成"),
])
def test_runtime_input_limits(change, reason):
    assert reason in "；".join(applicability_reasons(model(), {**context(), **change}))


@pytest.mark.parametrize("identity", [
    {"molecular_charge": None}, {"molecular_charge": 1}, {"spin_multiplicity": 2},
    {"canonical_smiles": "n1ccccc1"}, {"canonical_smiles": None},
])
def test_pyridine_unknown_graph_charge_and_radical_states_are_not_forced(identity):
    value = context()
    value["identity"].update(identity)
    assert applicability_reasons(model(), value)


def test_profile_head_and_custom_scope_cannot_silently_widen():
    with pytest.raises(ValueError, match="head"):
        BackendOptions.from_dict({"models": [{**model(), "head": "omat_pbe"}]})
    with pytest.raises(ValueError, match="扩大适用域"):
        BackendOptions.from_dict({"models": [{**model(), "applicability": {"system": "adsorption"}}]})


def test_per_model_routing_excludes_duplicates_checks_hashes_and_references(tmp_path):
    result = geometric_run(tmp_path / "source")
    checkpoint = tmp_path / "test.weights"
    checkpoint.write_bytes(b"nonphysical fixture, not loaded")
    first = model(checkpoint)
    mismatch = {**first, "expected_sha256": "0" * 64}
    bulk = {**first, "head": "omat_pbe", "profile": "mace-mh1-omat-pbe"}
    custom = deepcopy(first)
    del custom["profile"]
    custom["applicability"] = {"system": "adsorption", "reference": "r2SCAN", "evidence": "test fixture",
        "substrate_elements": ["Cu"], "adsorbate_elements": ["C", "O"],
        "adsorbate_smiles": ["[C-]#[O+]"], "max_atoms": 1000}
    custom["head"] = "test-r2scan"
    settings = BackendOptions.from_dict({"models": [bulk, mismatch, first, first, custom]})
    selected, report = route_options(result["output"], settings)
    assert selected.models == (first,)
    assert [r["decision"] for r in report["decisions"]] == ["excluded", "excluded", "primary", "excluded", "excluded"]
    assert "散列" in str(report["decisions"][1]["reasons"])
    assert "不重复计算" in str(report["decisions"][3]["reasons"])
    assert "参考方法" in str(report["decisions"][4]["reasons"])


@pytest.mark.parametrize("mode", ["single_point", "screen_relax", "direct_relax"])
@pytest.mark.usefixtures("requires_real_soap")
def test_no_applicable_model_preserves_sources_and_publishes_chinese_fallback(tmp_path, monkeypatch, mode):
    result = geometric_run(tmp_path / "source")
    original = {p: Path(p).read_bytes() for p in result["files"]}
    def forbidden(*args, **kwargs):
        raise AssertionError("inapplicable model must never start a worker")
    for module in ("models", "refinement", "single_point", "staged_screening"):
        monkeypatch.setattr(f"adsorption_support.{module}.LocalModelCalculator", forbidden)
    messages = []
    record = refine_result(result["output"], {"site_backends": ["native"], "model_mode": mode,
        "models": [{"kind": "chgnet", "path": "/missing", "profile": "chgnet-mptrj"}]}, log=messages.append)
    assert record["status"] == "completed" and record["recommended"]
    assert not record["models"] and record["model_routing"]["fallback"] == "geometry_only"
    assert any("ML 已跳过" in message for message in messages)
    assert not any("没有本地模型配置" in message for message in messages)
    assert original == {p: Path(p).read_bytes() for p in result["files"]}
    saved = json.loads(Path(record["manifest"]).read_text(encoding="utf-8"))
    assert saved["model_routing"] == record["model_routing"]
    reopened, rows, _ = load_run(result["output"])
    assert "本体系无匹配模型" in "\n".join(screening_summary(reopened, rows))


def test_calculator_rechecks_actual_input_before_any_evaluate_request():
    from ase.calculators.calculator import Calculator
    calculator = LocalModelCalculator.__new__(LocalModelCalculator)
    Calculator.__init__(calculator)
    calculator.config = {"kind": "chgnet", "profile": "chgnet-mptrj"}
    calculator._request = lambda request: pytest.fail("must reject before inference")
    with pytest.raises(ValueError, match="体相"):
        calculator.calculate(Atoms("AgCO", cell=[8, 8, 20], pbc=True))


@pytest.mark.usefixtures("requires_real_soap")
def test_reselection_rejects_replaced_weights_even_without_expected_checksum(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from adsorption_support.model_routing import checkpoint_digest
    from adsorption_support.single_point import reselect_result
    from adsorption_support.tests.test_single_point import CoordinateScore
    result = geometric_run(tmp_path / "source")
    checkpoint = tmp_path / "mock.weights"
    checkpoint.write_bytes(b"independent mechanics fixture")
    @contextmanager
    def engine(config, **kwargs):
        from adsorption_support.model_identity import model_identity
        calculator = CoordinateScore()
        calculator.model_info = {"name": "nonphysical-test", "checkpoint_sha256": checkpoint_digest(checkpoint),
            "head_or_task": "oc20_usemppbe", "identity": model_identity(config, checkpoint_digest(checkpoint))}
        yield calculator
    monkeypatch.setattr("adsorption_support.single_point.LocalModelCalculator", engine)
    record = refine_result(result["output"], {"site_backends": ["native"], "model_mode": "single_point",
        "models": [model(checkpoint)], "selection_budget": 2})
    assert record["status"] == "completed", record.get("error")
    assert record["model_routing"]["decisions"][0]["load_verified_this_run"]
    checkpoint.write_bytes(b"changed model must not reuse old energy")
    with pytest.raises(ValueError, match="模型权重已改变"):
        reselect_result(result["output"])


def test_large_catalog_groups_repeated_skip_messages_and_preserves_individual_decisions():
    from adsorption_support.model_routing import routing_messages
    decisions = [{"name": f"bulk-{i}", "decision": "excluded", "reasons": ["材料用途未声明界面适用域"]} for i in range(17)]
    decisions.insert(0, {"name": "surface-head", "decision": "primary", "reasons": ["符合声明"]})
    lines = routing_messages({"decisions": decisions})
    assert len(lines) == 3 and "注册 18 个" in lines[0] and "surface-head" in lines[1]
    assert "跳过 17 个模型" in lines[2] and len(decisions) == 18
