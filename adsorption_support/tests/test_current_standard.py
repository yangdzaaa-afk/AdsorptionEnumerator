"""Current scientific rules are shared; obsolete inputs are rejected, not migrated."""
from copy import deepcopy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path

from ase.build import fcc111
import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from rdkit import Chem

from adsorption_support import binding, site_catalog
from adsorption_support.conformers import build_conformers
from adsorption_support.contact_quality import fields, target_metrics
from adsorption_support.geometry import SamplingOptions
from adsorption_support.selection_groups import grouped_plan, training_plan
from adsorption_support.task_store import TaskStore
from adsorption_support.tests.test_binding import atom, from_smiles, options, site


@pytest.fixture
def program():
    spec = importlib.util.spec_from_file_location("current_standard_program", Path(__file__).parents[2] / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_entry_points_share_typed_scientific_defaults(program, tmp_path, monkeypatch):
    pytest.importorskip("tkinter", reason="GUI defaults require Tk; the CLI engine has independent headless tests")
    from adsorption_support import gui
    from adsorption_support.terminal_ui import TerminalApp
    monkeypatch.delenv("ADSORPTION_BACKEND_CONFIG", raising=False)
    surface = tmp_path / "POSCAR"
    surface.touch()
    desktop = gui.parse_settings({**gui.DEFAULTS, "poscar": str(surface), "output": str(tmp_path / "out")})
    cli = program.cli_settings(program.parser().parse_args(["--poscar", str(surface), "name:CO2"]))
    app = TerminalApp(program.generate, program.resolve, program.formula, cli, store_path=tmp_path / "tasks.json")
    try:
        expected = asdict(SamplingOptions())
        for config in (desktop, cli, app.config):
            assert asdict(SamplingOptions.from_dict(config["options"])) == expected
            assert config.get("backend") is None
    finally:
        app._temporary.cleanup()


@pytest.mark.parametrize("flag", ["--height", "--heights", "--site-symmetry", "--resample-reference"])
def test_removed_cli_fields_are_rejected(program, flag):
    with pytest.raises(SystemExit):
        program.parser().parse_args([flag])


@pytest.mark.parametrize("values", [{"pipeline": "legacy_grid_v2"}, {"conformer_policy": "legacy"},
                                    {"heights": [2.]}, {"reference_geometry": False}])
def test_removed_scientific_fields_do_not_select_another_engine(values):
    with pytest.raises(ValueError):
        SamplingOptions.from_dict(values)


def test_task_store_requires_current_format_and_keeps_valid_current_state(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"schema_version": "adsorption-tasks-1", "defaults": {"conformers": 1}}), encoding="utf-8")
    before = path.read_bytes()
    assert TaskStore(path).load()["store_error"]
    assert path.read_bytes() == before
    current = TaskStore(tmp_path / "current.json")
    settings = {"options": asdict(SamplingOptions()), "adsorbate": "name:CO2"}
    current.save_defaults(settings)
    assert current.load()["defaults"] == json.loads(json.dumps(settings))


def test_retained_smiles_reference_serializes_actual_3d_coordinates():
    molecule = from_smiles("CCO")
    output, _ = build_conformers(molecule, "CCO", count=1)
    graph = Chem.MolFromMolBlock(output[0].properties["source_molblock"], removeHs=False)
    np.testing.assert_allclose(graph.GetConformer().GetPositions(), molecule.cart_coords, atol=5e-5)


def test_single_site_targets_are_solved_once_per_scale_and_pose_records_are_independent(monkeypatch):
    original = binding.solve_contact_position
    calls = []
    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(binding, "solve_contact_position", count)
    molecule = from_smiles("CO")
    mode = {"kind": "single", "anchors": (1,), "denticity": 1}
    poses = list(binding.iter_binding_poses(molecule, [site([atom(0, [0, 0, 0])])], [mode],
        options(azimuths=(0, 90), tilts=(0, 45, 90), rolls=(0, 90), distance_scales=(.9, 1.))))
    assert len(poses) > len(calls) == 2
    before = deepcopy(poses[1]["contacts"])
    poses[0]["contacts"][0]["interval"][0] = 99
    assert poses[1]["contacts"] == before


def test_verified_catalog_reuse_matches_direct_generation_without_symmetry_reanalysis(program, tmp_path, monkeypatch):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    path = tmp_path / "POSCAR"
    Poscar(slab).write_file(path)
    library = site_catalog.analyze_substrate(path, directory=tmp_path / "catalog")
    settings = {"conformers": 1, "off_symmetry": 0, "free_orientations": 0,
                "max_denticity": 1, "binding_kinds": ["single"], "budget_per_stratum": 1,
                "max_candidates": 20, "similarity_tol": .2}
    direct = program.generate(path, "name:CO", tmp_path / "direct", options=settings, make_plot=False, log=lambda _: None)
    monkeypatch.setattr("adsorption_support.geometry.SpacegroupAnalyzer", lambda *a, **k: pytest.fail("catalog symmetry must be reused"))
    cached = program.generate(path, "name:CO", tmp_path / "cached", options={**settings, "site_catalog": library["path"]},
                              make_plot=False, log=lambda _: None)
    assert direct["stats"] == cached["stats"]
    for key in ("slab_tolerance_angstrom",):
        first = json.loads(Path(direct["metadata"]).read_text(encoding="utf-8"))
        second = json.loads(Path(cached["metadata"]).read_text(encoding="utf-8"))
        assert first["deduplication"][key] == second["deduplication"][key]
    assert [Path(p).read_bytes() for p in direct["files"]] == [Path(p).read_bytes() for p in cached["files"]]


def test_rehashed_catalog_with_invalid_atom_mapping_is_rejected():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    payload = site_catalog.build_catalog(slab, site_catalog.site_parameters())
    operations = payload["diagnostics"]["symmetry_operations"]["1e-05"]["operations"]
    operations[0]["mapping"]["images"][0][0] = 1
    payload["content_sha256"] = site_catalog.digest({k: v for k, v in payload.items() if k != "content_sha256"})
    with pytest.raises(ValueError, match="残差"):
        site_catalog.validate_catalog(payload, slab)


def test_low_energy_lost_contact_cannot_replace_preserved_target_and_training_keeps_both():
    candidates = [{"candidate_id": 1, "energy_eV": -100., "contact_status": "contact_lost"},
                  {"candidate_id": 2, "energy_eV": 0., "contact_status": "contact_preserved"}]
    features = [{"vectors": np.ones((1, 2)), "labels": ["O"]} for _ in candidates]
    plan = grouped_plan(candidates, features, 1, .1)
    assert plan["indices"] == [1] and len(plan["groups"]) == 2
    assert set(training_plan(candidates, features, 2)["indices"]) == {0, 1}


def test_endpoint_quality_uses_original_targets_and_unknown_is_not_preserved():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(1, 1, 3), vacuum=10))
    point = slab[-1].coords + [0, 0, 8]
    metrics = target_metrics(slab, [point], [{"surface_index": len(slab)-1, "molecule_index": 0,
                                            "interval": [1.8, 2.2], "image": [0, 0, 0]}])
    assert fields({"contact_status": "contact_preserved", "endpoint_metrics": metrics})["contact_status"] == "contact_lost"
    assert fields({})["contact_status"] == "unknown"
