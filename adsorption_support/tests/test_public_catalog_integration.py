"""Catalog registration, clean-runtime workers and conservative routing."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from ase import Atoms
import numpy as np
import pytest

from adsorption_support.backend_config import BackendOptions, load_backend_config
from adsorption_support.catalog_import import catalog_configurations, merge_catalog
from adsorption_support.catalog_models import catalog_worker_runtime, resolve_catalog_model
from adsorption_support.model_routing import applicability_reasons, context_from_atoms, route_options
from adsorption_support.model_worker import load_model
from adsorption_support.models import LocalModelCalculator
from adsorption_support.tests import test_catalog_models
from adsorption_support.tests.test_single_point import geometric_run


installed = test_catalog_models.installed


def configure(installed):
    installed["wrapper"].write_text(
        "#!/bin/sh\nunset PYTHONPATH\nexec " + shlex.quote(sys.executable) + ' "$@"\n', encoding="utf-8")
    installed["adapter"].write_text(
        "from ase.calculators.lj import LennardJones\n"
        "def calculator(name, **kwargs):\n"
        "    return LennardJones()\n", encoding="utf-8")
    return catalog_configurations(installed["root"])[0]


def permitted(config):
    config = deepcopy(config)
    config.pop("profile")
    config["applicability"] = {"system": "adsorption", "reference": "synthetic test only",
        "evidence": "Lennard-Jones protocol fixture, no scientific ML weights",
        "substrate_elements": ["Cu"], "adsorbate_elements": ["Ar"],
        "adsorbate_smiles": ["[Ar]"], "max_atoms": 100}
    return config


def atoms():
    result = Atoms("CuAr", positions=[[0, 0, 0], [0, 0, 2]], cell=[10, 10, 20], pbc=True)
    result.set_tags([1, 2])
    result.info["adsorption_identity"] = {"canonical_smiles": "[Ar]", "molecular_charge": 0,
                                          "spin_multiplicity": 1}
    return result


def test_registration_is_frozen_and_does_not_admit_an_interface(installed):
    config = configure(installed)
    assert config["kind"] == "public_catalog" and config["threads"] == 1
    assert set(config) >= {"expected_sha256", "expected_catalog_sha256", "expected_adapter_sha256",
                           "expected_runtime_sha256", "catalog_root", "weight_ref"}
    assert "尚未核实" in "；".join(applicability_reasons(config, context_from_atoms(atoms())))
    assert BackendOptions.from_dict({"models": [config]}).models == (config,)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX clean-environment wrapper fixture")
def test_public_worker_bootstraps_source_after_wrapper_clears_pythonpath(installed):
    config = permitted(configure(installed))
    with LocalModelCalculator(config) as calculator:
        source = atoms()
        source.calc = calculator
        assert np.isfinite(source.get_potential_energy())
        assert source.get_forces().shape == (2, 3)
        assert calculator.model_info["weight_ref"] == config["weight_ref"]
        assert calculator.model_info["weights_verified"]
        assert calculator.model_info["load_verified_this_run"]
        assert not calculator.model_info["qualified"]
        assert not calculator.model_info["supports_thread_tuning"]
        process = calculator.process
    assert process.poll() is not None


def test_worker_uses_manifest_identity_instead_of_generic_checkpoint_hash(installed):
    config = configure(installed)
    _, identity = load_model(config)
    assert identity["checkpoint_sha256"] == config["expected_sha256"]
    assert identity["checkpoint_sha256"] != identity["declared_weights_sha256"]


@pytest.mark.parametrize("artifact", ["adapter", "wrapper"])
def test_changed_runtime_or_source_is_rejected_before_starting_worker(installed, monkeypatch, artifact):
    config = configure(installed)
    with installed[artifact].open("a", encoding="utf-8") as stream:
        stream.write("\n# changed after registration\n")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must reject before spawn"))
    with pytest.raises(ValueError, match="散列"):
        LocalModelCalculator(config)


def test_merge_preserves_mode_order_existing_scope_and_is_idempotent(installed):
    new = configure(installed)
    old = {"kind": "mace", "path": "/explicit/existing.model", "profile": "mace-mh1-oc20-pbe",
           "head": "oc20_usemppbe"}
    original = BackendOptions(model_mode="single_point", models=(old,), selection_budget=7).as_dict()
    merged = merge_catalog(original, installed["root"])
    assert merged["model_mode"] == "single_point" and merged["selection_budget"] == 7
    assert merged["models"] == (old, new) and original["models"] == (old,)
    merged["models"] = (old, permitted(new))
    assert merge_catalog(merged, installed["root"]) == merged
    with installed["adapter"].open("a", encoding="utf-8") as stream:
        stream.write("\n# identity change\n")
    with pytest.raises(ValueError, match="身份已改变"):
        merge_catalog(merged, installed["root"])


def test_relative_catalog_paths_restore_from_config_directory(installed, tmp_path):
    config = configure(installed)
    for key in ("path", "python", "catalog_root"):
        config[key] = str(Path(config[key]).relative_to(tmp_path))
    file = tmp_path / "配置.json"
    file.write_text(json.dumps({"models": [config]}), encoding="utf-8")
    restored = load_backend_config(file).models[0]
    assert restored["catalog_root"] == str(installed["root"])
    assert restored["python"] == str(installed["wrapper"])


@pytest.mark.parametrize("change", [{"device": "cuda"}, {"threads": 11}, {"head": "other"},
                                   {"expected_catalog_sha256": None}])
def test_catalog_config_rejects_unbound_or_unsupported_overrides(installed, change):
    config = configure(installed)
    with pytest.raises(ValueError):
        BackendOptions.from_dict({"models": [{**config, **change}]})


def test_catalog_fields_do_not_silently_apply_to_other_model_kinds(installed):
    config = configure(installed)
    with pytest.raises(ValueError):
        BackendOptions.from_dict({"models": [{**config, "kind": "mace"}]})


def test_registered_models_are_routed_before_loading_and_record_bound_identity(installed, tmp_path):
    config = configure(installed)
    run = geometric_run(tmp_path / "geometric-source")
    settings = BackendOptions.from_dict({"models": [config]})
    selected, report = route_options(run["output"], settings)
    assert not selected.models and report["fallback"] == "geometry_only"
    decision = report["decisions"][0]
    assert decision["file_present"] and not decision["load_verified_this_run"]
    assert decision["catalog"]["catalog_status"] == "passed"
    assert not decision["catalog"]["weights_verified"]
    allowed = deepcopy(config)
    allowed.pop("profile")
    allowed["applicability"] = {"system": "adsorption", "reference": "synthetic test only",
        "evidence": "injected nonphysical protocol fixture", "substrate_elements": ["Cu"],
        "adsorbate_elements": ["C", "O"], "adsorbate_smiles": ["[C-]#[O+]"], "max_atoms": 1000}
    settings = BackendOptions.from_dict({"models": [allowed, allowed]})
    selected, report = route_options(run["output"], settings)
    assert selected.models == (allowed,)
    assert report["decisions"][0]["catalog"]["weights_verified"]
    assert "不重复计算" in "；".join(report["decisions"][1]["reasons"])
    assert not report["accuracy_validated"]


def test_import_cli_creates_a_new_config_and_refuses_overwrite(installed, tmp_path):
    configure(installed)
    output = tmp_path / "登记.json"
    command = [sys.executable, str(Path(__file__).parents[2] / "tools/import_model_catalog.py"),
               "--catalog-root", str(installed["root"]), "--output", str(output)]
    environment = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    first = subprocess.run(command, capture_output=True, encoding="utf-8", env=environment)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["models_loaded"] == 0
    before = output.read_bytes()
    again = subprocess.run(command, capture_output=True, encoding="utf-8", env=environment)
    assert again.returncode != 0 and output.read_bytes() == before


def container_settings(installed):
    interpreter = installed["root"] / "envs/materials/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("placeholder for runtime selection tests", encoding="utf-8")
    return {"materials": {"container": str(installed["root"] / "runtime.sif"), "python": str(interpreter),
                          "environment": {"DGLBACKEND": "pytorch"}}}


def test_container_alternative_is_explicit_and_bound_to_model_runtime(installed):
    configure(installed)
    runtimes = container_settings(installed)
    config = catalog_configurations(installed["root"], runtimes)[0]
    resolved = resolve_catalog_model(installed["root"], config["weight_ref"], verify_weights=False)
    environment = {"SINGULARITY_CONTAINER": runtimes["materials"]["container"]}
    executable, identity = catalog_worker_runtime(config, resolved, environment)
    assert executable == runtimes["materials"]["python"]
    assert environment["DGLBACKEND"] == "pytorch" and environment["UMLP_RUNTIME"] == "materials"
    assert identity["mode"] == "declared_existing_container"
    assert catalog_worker_runtime(config, resolved, {})[0] == config["python"]
    with pytest.raises(ValueError, match="不匹配"):
        catalog_worker_runtime(config, resolved, {"SINGULARITY_CONTAINER": "/other/runtime.sif"})
    config["container_runtime"]["python"] = sys.executable
    with pytest.raises(ValueError, match="已登记运行环境"):
        catalog_worker_runtime(config, resolved, environment)


@pytest.mark.parametrize("change", [{"environment": {"PYTHONPATH": "/unbound"}},
                                   {"python": "relative-python"}, {"container": "relative.sif"}])
def test_container_environment_cannot_change_import_paths_or_use_relative_paths(installed, change):
    configure(installed)
    runtimes = container_settings(installed)
    runtimes["materials"].update(change)
    with pytest.raises(ValueError):
        catalog_configurations(installed["root"], runtimes)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX runtime interpreter fixture")
def test_existing_container_runtime_executes_worker_without_launching_another_container(installed, monkeypatch):
    configure(installed)
    runtimes = container_settings(installed)
    interpreter = Path(runtimes["materials"]["python"])
    # A symlink in a synthetic venv without pyvenv.cfg would bypass the
    # installed test environment; keep its configured interpreter intact.
    interpreter.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + ' "$@"\n', encoding="utf-8")
    interpreter.chmod(0o755)
    config = permitted(catalog_configurations(installed["root"], runtimes)[0])
    monkeypatch.setenv("SINGULARITY_CONTAINER", runtimes["materials"]["container"])
    with LocalModelCalculator(config) as calculator:
        source = atoms()
        source.calc = calculator
        assert np.isfinite(source.get_potential_energy())
        assert calculator.model_info["execution_runtime"]["mode"] == "declared_existing_container"
