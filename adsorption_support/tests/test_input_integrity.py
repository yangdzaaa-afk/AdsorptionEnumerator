"""Public-path regressions for the Cu(111) review counterexamples."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
from rdkit import Chem
import pytest

from adsorption_support import drawing_chemistry as drawing
from adsorption_support.geometry import SamplingOptions
from adsorption_support.identity import MoleculeFileChanged
from adsorption_support.input_preflight import prepare_surface_preview
from adsorption_support.provenance import file_identity
from adsorption_support.screening import ContactScreen
from adsorption_support.surface_input import read_surface_structure


ROOT = Path(__file__).resolve().parents[2]
CU = ROOT / "adsorption_support/examples/POSCAR_Cu111"


@pytest.fixture(scope="module")
def program():
    spec = importlib.util.spec_from_file_location("review_inputs", ROOT / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(program, root, molecule, **kw):
    return program.generate(
        CU,
        str(molecule),
        root,
        make_plot=False,
        site_types=("ontop",),
        options={
            "max_candidates": 4,
            "fit_evaluation_budget": 0,
            "conformers": 1,
            "budget_per_stratum": 1,
            "free_orientations": 0,
            "off_symmetry": 0,
            "max_denticity": 1,
            "distance_scales": [1.0],
            "azimuths": [0.0],
            "tilts": [0.0],
            "rolls": [0.0],
            **kw.pop("options", {}),
        },
        **kw,
    )


def test_unknown_species_never_turns_into_a_hydrogen_substrate(tmp_path):
    path = tmp_path / "任意文件名"
    rows = CU.read_text(encoding="utf-8").splitlines()
    del rows[5]
    path.write_text("\n".join(rows), encoding="utf-8")
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="元素"):
        read_surface_structure(path)
    rows[8:] = [line + " Cu" for line in rows[8:]]
    path.write_text("\n".join(rows), encoding="utf-8")
    assert read_surface_structure(path).formula == "Cu12"


@pytest.mark.parametrize("trial", [False, True])
def test_same_size_surface_replacement_stops_before_writing(program, tmp_path, trial):
    from adsorption_support.gui import small_trial_config
    from adsorption_support.input_preflight import SurfaceFileChanged, surface_request_key

    path = tmp_path / "POSCAR"
    data = CU.read_bytes()
    path.write_bytes(data)
    stat = path.stat()
    key = surface_request_key(path, "1,1,1", "slab")
    check = prepare_surface_preview(path, (1, 1, 1), "slab", "top", tmp_path, 1)["check"]
    config = {"poscar": path, "adsorbate": "name:CO", "make_plot": False, "output": tmp_path / "out",
              "confirmed_surface_file": check["source_file_identity"],
              "options": {"max_candidates": 2, "conformers": 1}}
    if trial:
        config = small_trial_config(config)
    path.write_bytes(data.replace(b"Cu", b"Ni"))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert surface_request_key(path, "1,1,1", "slab") == key
    with pytest.raises(SurfaceFileChanged, match="基底文件内容已变化"):
        program.generate(**config)
    assert not config["output"].exists()
    path.write_bytes(data)
    result = program.generate(**config)
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert result["files"] and metadata["input_files"]["poscar"] == file_identity(path)
    assert "confirmed_surface_file" not in metadata["effective_config"]


@pytest.mark.parametrize("flags", ["T T t", "T T", "?", ""])
def test_invalid_flags_require_correction(tmp_path, flags):
    path = tmp_path / "POSCAR"
    path.write_text(CU.read_text(encoding="utf-8").replace("T   T   T", flags), encoding="utf-8")
    with pytest.raises(ValueError, match="约束|有效 POSCAR"):
        read_surface_structure(path)


def test_surface_overlap_and_partial_constraints(tmp_path):
    path = tmp_path / "POSCAR"
    path.write_text(CU.read_text(encoding="utf-8").replace("T   T   T", "T T F"), encoding="utf-8")
    data = prepare_surface_preview(path, (1, 1, 1), "slab", "top", tmp_path, 1)
    assert "部分约束 8" in data["status"] and "Cu12" in data["status"]
    slab = read_surface_structure(path)
    slab.replace(11, "Cu", slab[10].frac_coords + [0.01, 0.0, 0.0], properties=slab[11].properties)
    Poscar(slab).write_file(path)
    with pytest.raises(ValueError, match="严重重叠"):
        prepare_surface_preview(path, (1, 1, 1), "manual", "top", tmp_path, 2)


def test_particle_has_no_planar_clearance_requirement(tmp_path):
    data = prepare_surface_preview(CU, (1, 1, 1), "particle", "both", tmp_path, 1)
    assert data["check"]["ok"] and "非周期" in data["check"]["summary"]
    assert data["check"]["diagnostic"]["effective_pbc"] == [False] * 3


@pytest.mark.parametrize("goal", ["training_data", "structure_search"])
@pytest.mark.parametrize("perturb", [False, True])
def test_short_input_rejected_before_placement_and_repair(program, tmp_path, goal, perturb):
    xyz = tmp_path / "short.xyz"
    xyz.write_text("2\nCO\nC 0 0 0\nO 0 0 .10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="分子内部.*#1.*#2.*0.10000"):
        run(
            program,
            tmp_path / "out",
            xyz,
            options={"training_perturbations": perturb},
            backend={"research_goal": goal, "screening_strategy": "geometry"},
        )
    assert not list(tmp_path.rglob("*.vasp"))


def test_bad_variants_cannot_be_fixed_by_rigid_transform():
    screen = ContactScreen(read_surface_structure(CU), SamplingOptions())
    pose = {"coords": np.array([[0, 0, 14], [0, 0, 14.1]]), "normal": [0, 0, 1], "contacts": []}
    variants = list(screen.variants(pose, ["C", "O"]))
    assert len(variants) == 1
    assert variants[0]["reason"] == "collision" and "extreme_internal_overlap" in variants[0]["flags"]
    pose["coords"][1, 2] = 15.0
    assert next(screen.variants(pose, ["C", "O"]))["reason"] is None


def test_short_periodic_contact_flag_is_not_a_collision():
    slab = Structure(Lattice.orthorhombic(3.5, 8, 20), ["Cu"], [[0, 0, 0.25]])
    coords = np.array([[0, 0, 9], [1.1, 0, 9]])
    reason, flags, metrics = ContactScreen(slab, SamplingOptions()).evaluate(coords, ["C", "O"], [])
    assert reason is None and "periodic_image_close_contact" in flags
    pair = metrics["closest_self_image"]
    i, j = np.array(pair["atom_pair"]) - 1
    delta = coords[j] + pair["image"] @ slab.lattice.matrix - coords[i]
    assert np.linalg.norm(delta) == pytest.approx(pair["distance"])
    assert pair["distance"] == pytest.approx(2.4)


@pytest.mark.parametrize("raw,gas,other", [("CO", "CO", "CH4O"), ("NO", "NO", "H3NO")])
def test_explicit_diatomic_choices_agree(program, tmp_path, raw, gas, other):
    def resolve(value):
        return program.resolve(value, tmp_path / "cache.json", offline=True, optimize=False)

    for read in (resolve, drawing.drawing_from_source):
        with pytest.raises(ValueError, match=f"name:{raw}"):
            read(raw)
    for text, expected in ((f"name:{raw}", gas), (f"smiles:{raw}", other)):
        assert program.formula(resolve(text)[0]) == expected
        assert drawing.inspect_drawing(drawing.drawing_from_source(text))["formula"] == expected
    assert program.cli(["--cli", raw, "--poscar", str(CU), "--output-dir", str(tmp_path), "--offline"]) == 2


def _write_graph_sdf(path, graph):
    molecule = drawing.graph_from_drawing(graph)
    molecule.SetProp("AdsorptionSpinMultiplicity", str(graph["spin_multiplicity"]))
    molecule.SetProp("AdsorptionAnchors", " ".join(str(i + 1) for i in graph["anchors"]))
    with Chem.SDWriter(str(path)) as writer:
        writer.write(molecule)


def test_mapped_oxygen_reference_can_be_explicitly_overridden(program, tmp_path):
    _, source = program.resolve("smiles:[O:1]=[O:2]", tmp_path / "cache", True, optimize=False)
    assert source["identity"]["spin_multiplicity"] == 3
    assert source["identity"]["canonical_smiles"] == "[O:1]=[O:2]"
    graph = drawing.drawing_from_source("O₂")
    graph["spin_multiplicity"] = 1
    path = tmp_path / "oxygen.sdf"
    _write_graph_sdf(path, graph)
    identity = program.resolve(str(path), tmp_path / "cache", True)[1]["identity"]
    assert identity["spin_multiplicity"] == 1 and "multiplicity_reference" not in identity


def test_direct_sdf_keeps_user_state_and_anchor_as_in_canvas(program, tmp_path):
    graph = drawing.drawing_from_source("O=CO")
    graph.update(anchors=[0], spin_multiplicity=1)
    path = tmp_path / "anchors.sdf"
    _write_graph_sdf(path, graph)
    result = run(program, tmp_path / "out", path)
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["molecular_spin_multiplicity"] == 1
    assert meta["identity"]["hydrogens_added"] == 2
    assert meta["sampling"]["anchors"] == "1" and meta["effective_config"]["options"]["anchors"] == "1"
    rows = [
        json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()
    ]
    assert result["files"] and all(row["anchor_indices"] == [1] for row in rows if row["file"])
    for opts in ({"anchors": "2"}, {"molecular_multiplicity": 3}):
        with pytest.raises(ValueError, match="冲突"):
            run(program, tmp_path / "other", path, options=opts)


def test_same_path_same_size_and_timestamp_cannot_bypass_preview(program, tmp_path):
    path = tmp_path / "current.xyz"
    path.write_text("2\nCO\nC 0 0 0\nO 0 0 1.14\n", encoding="utf-8")
    stat = path.stat()
    _, source = program.resolve(str(path), tmp_path / "cache", True)
    confirmed = source["source_file_identity"]
    path.write_text("2\nOH\nO 0 0 0\nH 0 0 0.98\n", encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    with pytest.raises(MoleculeFileChanged):
        run(program, tmp_path / "out", path, confirmed_molecule_file=confirmed)
    assert not list(tmp_path.rglob("*.vasp"))


def test_input_hash_comes_from_parsed_bytes(program, tmp_path, monkeypatch):
    path = tmp_path / "current.xyz"
    path.write_text("2\nCO\nC 0 0 0\nO 0 0 1.14\n", encoding="utf-8")
    initial = file_identity(path)
    read = program.molecule_from_file

    def replace_after_snapshot(snapshot, **kwargs):
        path.write_text("2\nOH\nO 0 0 0\nH 0 0 0.98\n", encoding="utf-8")
        return read(snapshot, **kwargs)

    monkeypatch.setattr(program, "molecule_from_file", replace_after_snapshot)
    result = run(program, tmp_path / "out", path, confirmed_molecule_file=initial)
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["formula"] == "CO" and meta["input_files"]["molecule_file"] == initial
    assert file_identity(path) != initial


def test_multiple_frames_require_selection(program, tmp_path):
    path = tmp_path / "trajectory.xyz"
    path.write_text("2\nCO\nC 0 0 0\nO 0 0 1.14\n" * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="多帧"):
        program.resolve(str(path), tmp_path / "cache", True)
    path = tmp_path / "trajectory.pdb"
    path.write_text("MODEL        1\nENDMDL\nMODEL        2\nENDMDL\n", encoding="utf-8")
    with pytest.raises(ValueError, match="多个 MODEL"):
        program.resolve(str(path), tmp_path / "cache", True)


def test_no_implicit_soap(program, monkeypatch):
    monkeypatch.delenv("ADSORPTION_BACKEND_CONFIG", raising=False)
    args = ["--cli", "name:CO", "--research-goal", "training_data"]
    assert (
        program.cli_settings(program.parser().parse_args(args))["backend"]["screening_strategy"] == "geometry"
    )
    args.extend(["--screening-strategy", "full_ml"])
    assert (
        program.cli_settings(program.parser().parse_args(args))["backend"]["screening_strategy"] == "full_ml"

    )
