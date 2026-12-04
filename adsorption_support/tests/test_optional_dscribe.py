"""Core geometry works without DScribe; real SOAP remains an explicit dependency."""

import builtins
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

import numpy as np
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support import provenance
from adsorption_support.backend_config import BackendOptions
from adsorption_support.descriptors import interface_features
from adsorption_support.refinement import refine_result
from adsorption_support.result_selection import export_selected, load_run
from adsorption_support.staged_screening import input_identity
from adsorption_support.tests.test_single_point import geometric_run
from adsorption_support.tests.test_staged_screening import settings, stable_model
from adsorption_support.workflow import validate_runtime


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def without_dscribe(monkeypatch):
    """Hide installed DScribe just as in the core-only dependency environment."""
    original_import, original_version, original_spec = builtins.__import__, importlib.metadata.version, importlib.util.find_spec
    queries = {"imports": [], "metadata": []}

    def import_module(name, *args, **kwargs):
        if name == "dscribe" or name.startswith("dscribe."):
            queries["imports"].append(name)
            raise ImportError("DScribe deliberately absent in core-only test")
        return original_import(name, *args, **kwargs)

    def version(name):
        if name.lower() == "dscribe":
            queries["metadata"].append(name)
            raise importlib.metadata.PackageNotFoundError(name)
        return original_version(name)

    monkeypatch.setattr(builtins, "__import__", import_module)
    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(provenance, "version", version)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "dscribe" else original_spec(name, *a, **k))
    return queries


@pytest.fixture
def program():
    spec = importlib.util.spec_from_file_location("optional_dscribe_program", ROOT / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("backend", [None, {"site_backends": ["native"], "postprocess": False}])
def test_core_generation_dedup_and_export_remain_real_without_dscribe(tmp_path, program, without_dscribe, backend):
    result = program.generate(ROOT / "adsorption_support/examples/POSCAR_Cu111", "name:CO", tmp_path / "core",
        offline=True, make_plot=False, optimize=False, site_types=["ontop"], log=lambda _: None,
        options={"conformers": 1, "off_symmetry": 0, "free_orientations": 0,
                 "max_denticity": 1, "binding_kinds": ["single"], "distance_scales": [1.],
                 "azimuths": [0, 90], "tilts": [0, 45], "rolls": [0], "budget_per_stratum": 4}, backend=backend)
    assert result["stats"]["status"] == "completed" and result["stats"]["duplicate"] > 0
    assert result["files"] and "backend" not in result
    catalog, rows, metadata = load_run(result["output"])
    assert "backend_refinement" not in metadata and not catalog.get("refinement_runs")
    source_hashes = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in result["files"]}
    exported = export_selected(result["output"], rows[:2], tmp_path / "export", layout="directories")
    _, restored, _ = load_run(exported["output"])
    assert len(restored) == min(2, len(rows))
    assert len(exported["files"]) == len(restored)
    for filename in exported["files"]:
        assert np.isfinite(Poscar.from_file(filename, check_for_potcar=False).structure.cart_coords).all()
    assert source_hashes == {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in result["files"]}
    assert not without_dscribe["imports"]


def test_stage_identity_records_missing_optional_metadata_without_requiring_import(tmp_path, without_dscribe):
    result = geometric_run(tmp_path / "source")
    root = Path(result["output"])
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert provenance.package_versions(("ase", "dscribe"))["dscribe"] is None
    value = input_identity(root, metadata, BackendOptions.from_dict(settings()), injected=True)
    assert len(value) == 64 and int(value, 16) >= 0
    assert "dscribe" in without_dscribe["metadata"] and not without_dscribe["imports"]


def test_real_soap_without_dscribe_has_no_unlabelled_descriptor_fallback(without_dscribe):
    with pytest.raises(ValueError, match="DScribe"):
        interface_features(None, [], [])
    assert without_dscribe["imports"]


def test_requested_soap_is_preflight_error_but_disabled_postprocessing_is_valid(without_dscribe):
    with pytest.raises(ValueError, match="DScribe"):
        validate_runtime({"backend": {"site_backends": ["native"], "postprocess": True}})
    validate_runtime({"backend": {"site_backends": ["native"], "postprocess": False}})
    validate_runtime({"backend": None})


def test_direct_soap_refinement_failure_preserves_all_original_candidates(tmp_path, without_dscribe):
    result = geometric_run(tmp_path / "source")
    before = {path: Path(path).read_bytes() for path in result["files"]}
    record = refine_result(result["output"], {"site_backends": ["native"], "selection_budget": 2})
    assert record["status"] == "failed" and "DScribe" in record["error"]
    assert not record["models"] and not record["recommended"]
    assert before == {path: Path(path).read_bytes() for path in result["files"]}
    assert "descriptor" not in record


def test_staged_mechanics_can_use_explicit_nonphysical_descriptor_injection(tmp_path, monkeypatch, without_dscribe):
    # This is an intentionally labelled software fixture, never a substitute
    # returned by production interface_features when DScribe is unavailable.
    calls = []

    def test_features(slab, symbols, candidates, *, feature_store=None, **kwargs):
        features = feature_store if feature_store is not None else []
        for candidate in candidates:
            features.append({"vectors": np.zeros((len(symbols), 1)),
                             "labels": [("test_fixture", symbol) for symbol in symbols]})
        calls.append(len(candidates))
        return features, {"implementation": "explicit_nonphysical_test_descriptor", "qualified": False}

    for module in ("refinement", "single_point", "staged_screening"):
        monkeypatch.setattr(f"adsorption_support.{module}.interface_features", test_features)
    result = geometric_run(tmp_path / "source")
    record = refine_result(result["output"], settings(), calculator_factory=stable_model)
    assert record["status"] == "completed", record.get("error")
    assert calls and not without_dscribe["imports"]
    initial = json.loads((Path(result["output"]) / record["prescreen"]).read_text(encoding="utf-8"))
    assert initial["descriptor"]["implementation"] == "explicit_nonphysical_test_descriptor"
    assert not initial["descriptor"]["qualified"]
    assert record["model_routing"].get("test_injection") or initial["model_routing"].get("test_injection")
