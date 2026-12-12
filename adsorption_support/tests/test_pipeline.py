"""End-to-end regressions using a real small Cu(111) slab model."""

import csv
import importlib.util
import json
from pathlib import Path
import threading

from ase.build import fcc111
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from adsorption_support.viewer_scene import build_scene
from adsorption_support.conformers import build_conformers


@pytest.fixture(scope="module")
def program():
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_pipeline_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def slab_input(tmp_path):
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab = AseAtomsAdaptor.get_structure(atoms)
    flags = [[False] * 3 if atom.tag == 3 else [True] * 3 for atom in atoms]
    slab.add_site_property("selective_dynamics", flags)
    path = tmp_path / "POSCAR"
    Poscar(slab).write_file(path)
    return path, slab


def read_metadata(result):
    return json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_cross_boundary_target_images_are_explicit_and_replayable(program, tmp_path):
    from ase.io import read, write
    from adsorption_support.coverage_assessment import coverage_details
    from adsorption_support.site_catalog import analyze_substrate, site_parameters

    slab = read(Path(__file__).parents[1] / "examples/POSCAR_Cu111", format="vasp").repeat((3, 1, 1))
    slab[8].symbol = "Ag"
    poscar = tmp_path / "POSCAR"
    write(poscar, slab, format="vasp", direct=True)
    library = analyze_substrate(poscar, directory=tmp_path / "library", parameters=site_parameters())
    ids = [s["site_id"] for s in library["catalog"]["sites"] if s["site_type"] == "ontop"
           and s["surface_atoms"][0]["index"] in {8, 33}]
    assert len(ids) == 2
    options = dict(site_catalog=library["path"], selected_site_ids=ids, anchors="1,4", required_anchor_indices=[1, 4],
                   binding_kinds=["cross_center"], off_symmetry=0, conformers=3, distance_scales=[1.],
                   azimuths=[0.], rolls=[0., 90.], tilts=[0.], max_candidates=16, fit_evaluation_budget=15000)

    def generate(**extra):
        return program.generate(poscar, "smiles:NCCN", tmp_path / "results", make_plot=False,
                                options={**options, **extra})

    empty = generate(site_selection_mode="combination", site_combinations=[ids])
    assert empty["stats"]["sampled"] == 0
    diagnostic = empty["coverage_assessment"]["site_constraints"]
    assert "最近像" in diagnostic["guidance"]
    report = coverage_details(empty["coverage_assessment"])
    assert "池外双齿指派" in report and "Ag#9" in report and diagnostic["guidance"] in report
    assert diagnostic["spans"][0]["catalog_A"] == pytest.approx(12.7632774)
    assert diagnostic["spans"][0]["nearest_A"] == pytest.approx(2.55265548)
    bridge = next(s for s in library["catalog"]["sites"] if s["site_type"] == "bridge"
                  and {a["index"] for a in s["surface_atoms"]} == {8, 33})
    cli = ["--site-catalog", library["path"], "--site-ids", bridge["site_id"]]
    assert program.cli_settings(program.parser().parse_args(cli))["options"]["site_selection_mode"] == "pool"
    reference = program.parser().parse_args([*cli, "--site-selection-mode", "reference"])
    assert program.cli_settings(reference)["options"]["site_selection_mode"] == "reference"
    wrong = generate(selected_site_ids=[bridge["site_id"]])
    assert not wrong["files"] and wrong["stats"]["sampled"] == 0
    wrong_scope = wrong["coverage_assessment"]["site_constraints"]
    assert wrong_scope["filtered_before_sampling"]["poses_outside_selected_sites"] > 0
    assert "桥位" in wrong_scope["guidance"]
    for mode, combos in (("pool", []), ("combination", [ids])):
        result = generate(site_selection_mode=mode, site_combinations=combos, site_image_policy="nearest")
        assert result["files"]
        meta = read_metadata(result)
        restored = program.cli_settings(program.parser().parse_args(meta["replay_argv"][2:]))
        assert restored["options"]["site_image_policy"] == "nearest"
        assert meta["coverage_assessment"]["site_constraints"]["spans"][0]["used_A"] == pytest.approx(2.55265548)
        for row in read_table(result["csv"]):
            partners = {e["surface_index"]: np.array(e["image"]) for e in json.loads(row["expected_contacts"])}
            assert set(partners) == {8, 33}
            np.testing.assert_array_equal(partners[8] - partners[33], [1, 0, 0])

    # Translate the same slab by a/2. The selected tops are now adjacent
    # within one cell, so the catalog frame must reproduce the same geometry.
    slab.translate(slab.cell[0] / 2)
    slab.wrap()
    poscar = tmp_path / "translated.vasp"
    write(poscar, slab, format="vasp", direct=True)
    shifted = analyze_substrate(poscar, directory=tmp_path / "library", parameters=site_parameters())
    joined = [s["site_id"] for s in shifted["catalog"]["sites"] if s["site_type"] == "ontop"
              and s["surface_atoms"][0]["index"] in {8, 33}]
    control = generate(site_catalog=shifted["path"], selected_site_ids=joined, site_selection_mode="combination",
                       site_combinations=[joined])
    for source, target in zip(result["files"], control["files"], strict=True):
        original, translated = read(source), read(target)
        np.testing.assert_array_equal(original.numbers, translated.numbers)
        np.testing.assert_allclose(original.cell, translated.cell)
        delta = translated.get_scaled_positions(wrap=False) - original.get_scaled_positions(wrap=False) - [.5, 0, 0]
        delta[:, :2] -= np.rint(delta[:, :2])
        np.testing.assert_allclose(delta @ original.cell, 0., atol=1e-7)


def small_options(**overrides):
    return {
        "pipeline": "periodic_contact_v3",
        "conformer_policy": "reference_only",
        "max_denticity": 1, "off_symmetry": 0, "free_orientations": 0,
        "binding_kinds": ["single"], "budget_per_stratum": 2,
        "conformers": 1,
        "azimuths": [0, 180],
        "tilts": [0, 90, 180],
        "rolls": [0],
        "max_candidates": 5000,
        **overrides,
    }


def test_co2_pipeline_counts_grouping_role_map_and_constraints(program, slab_input, tmp_path):
    poscar, slab = slab_input
    result = program.generate(
        poscar, "CO2", tmp_path / "results", site_types=["ontop", "bridge", "hollow"],
        offline=True, make_plot=False, options=small_options(distance_scales=[.65, 1.]),
    )
    stats = result["stats"]
    assert stats["status"] == "completed"
    assert stats["sampled"] <= stats["estimated_total"] <= stats["attempted"]
    assert stats["accepted"] > 0
    assert stats["duplicate"] > 0
    assert stats["collision"] > 0
    reasons = ["duplicate", "collision", "periodic_collision", "below_surface", "outside_cell", "invalid", "extreme_interface_overlap", "nuclear_coincidence"]
    assert stats["attempted"] == stats["accepted"] + sum(stats[k] for k in reasons)

    metadata = read_metadata(result)
    rows = read_table(result["csv"])
    rejected = read_table(result["rejections_csv"])
    assert len(result["files"]) == len(rows) == stats["accepted"]
    assert len(rows) + len(rejected) == stats["attempted"]
    substrate_indices = [i - 1 for i in metadata["substrate_poscar_indices"]]
    adsorbate_indices = [i - 1 for i in metadata["adsorbate_poscar_indices"]]
    assert sorted(substrate_indices + adsorbate_indices) == list(range(len(slab) + 3))
    assert set(substrate_indices).isdisjoint(adsorbate_indices)

    first_file = Path(result["files"][0])
    parsed = Poscar.from_file(first_file, check_for_potcar=False)
    structure = parsed.structure
    # POSCAR species blocks are unique rather than the old repeated O C O.
    species_line = first_file.read_text(encoding="utf-8").splitlines()[5].split()
    assert len(species_line) == len(set(species_line))
    assert [structure[i].specie.symbol for i in adsorbate_indices] == ["O", "C", "O"]
    # Supercell construction may wrap existing atoms by lattice a/b. Their
    # positions and ordering must still agree exactly modulo those periods.
    fractional_delta = structure.frac_coords[substrate_indices] - slab.frac_coords
    fractional_delta[:, :2] -= np.round(fractional_delta[:, :2])
    np.testing.assert_allclose(fractional_delta @ slab.lattice.matrix, 0, atol=1e-9)
    np.testing.assert_array_equal(
        [parsed.selective_dynamics[i] for i in substrate_indices],
        slab.site_properties["selective_dynamics"],
    )
    assert all(all(parsed.selective_dynamics[i]) for i in adsorbate_indices)
    row = rows[0]
    assert structure[int(json.loads(row["anchor_poscar_indices"])[0]) - 1].specie.symbol in {"C", "O"}
    assert metadata["surface_optimized"] is False
    assert metadata["adsorption_energy_calculated"] is False
    if result["xlsx"] is None:
        assert "xlsxwriter" in metadata["report_note"]


def test_cancel_event_saves_partial_counts_and_cancelled_metadata(program, slab_input, tmp_path):
    poscar, _ = slab_input
    stop = threading.Event()

    def progress(done, total, stats):
        if done >= 10:
            stop.set()

    result = program.generate(
        poscar, "CO2", tmp_path / "cancel", offline=True, make_plot=False,
        site_types=["ontop"], options=small_options(), cancel_event=stop, progress=progress,
    )
    assert result["stats"]["status"] == "cancelled"
    assert result["stats"]["sampled"] == 10
    assert result["stats"]["sampled"] < result["stats"]["estimated_total"]
    assert read_metadata(result)["stats"]["status"] == "cancelled"
    assert len(read_table(result["csv"])) == result["stats"]["accepted"]
    assert len(read_table(result["csv"])) + len(read_table(result["rejections_csv"])) == result["stats"]["attempted"]


def test_all_rejected_reports_no_valid_candidates(program, slab_input, tmp_path):
    poscar, _ = slab_input
    result = program.generate(
        poscar, "CO2", tmp_path / "clashes", offline=True,
        make_plot=False, site_types=["ontop"],
        options=small_options(azimuths=[0], tilts=[0], distance_scales=[.01]),
    )
    assert result["stats"]["status"] == "no_valid_candidates"
    assert result["files"] == []
    assert result["stats"]["accepted"] == 0
    assert result["stats"]["extreme_interface_overlap"] == result["stats"]["attempted"] > 0
    assert read_metadata(result)["stats"]["status"] == "no_valid_candidates"


def test_repeated_run_never_overwrites_previous_run(program, slab_input, tmp_path):
    poscar, _ = slab_input
    values = dict(offline=True, make_plot=False, site_types=["ontop"],
                  options=small_options(azimuths=[0], tilts=[90]))
    output = tmp_path / "repeat"
    first = program.generate(poscar, "CO2", output, **values)
    snapshots = {path: Path(path).read_bytes() for path in first["files"]}
    first_metadata = Path(first["metadata"]).read_bytes()
    second = program.generate(poscar, "CO2", output, **values)
    assert first["output"] != second["output"]
    assert snapshots
    for path, data in snapshots.items():
        assert Path(path).read_bytes() == data
    assert Path(first["metadata"]).read_bytes() == first_metadata
    assert first["stats"] == second["stats"]


def test_cache_keeps_smiles_case_and_explicit_kind_separate(program, tmp_path):
    cache = tmp_path / "cache.json"
    expectations = [
        ("smiles:CO", "CH4O", 6),
        ("name:CO", "CO", 2),
        ("smiles:CO", "CH4O", 6),
        ("smiles:C", "CH4", 5),
        ("C", "C", 1),
        ("smiles:C", "CH4", 5),
        ("smiles:CC", "C2H6", 8),
        ("smiles:c1ccccc1", "C6H6", 12),
    ]
    for value, molecular_formula, count in expectations:
        molecule, _ = program.resolve(value, cache, offline=True, optimize=False)
        assert program.formula(molecule) == molecular_formula
        assert len(molecule) == count


def test_molecular_formula_is_not_reduced_to_empirical_formula(program):
    molecule = program.molecule_from_smiles("CC(=O)O", optimize=False)
    assert len(molecule) == 8
    assert program.formula(molecule) == "C2H4O2"


def test_inchi_is_resolved_offline_and_repeated_cache_is_consistent(program, tmp_path):
    value = "InChI=1S/CH4/h1H4"
    cache = tmp_path / "inchi_cache.json"
    first, first_metadata = program.resolve(value, cache, offline=True, optimize=False)
    second, second_metadata = program.resolve(value, cache, offline=True, optimize=False)
    assert len(first) == len(second) == 5
    assert program.formula(first) == program.formula(second) == "CH4"
    assert first_metadata["resolved_as"] == "inchi"
    assert second_metadata["resolved_as"] == "cache"
    assert first_metadata["smiles"] == second_metadata["smiles"] == "C"
    np.testing.assert_allclose(first.cart_coords, second.cart_coords, atol=1e-8)


@pytest.mark.parametrize("suffix", [".mol", ".sdf", ".pdb"])
def test_explicit_graph_local_files_feed_conformer_sampler_and_pipeline(
    program, slab_input, tmp_path, suffix
):
    graph = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(graph, randomSeed=61453) == 0
    assert AllChem.MMFFOptimizeMolecule(graph, maxIters=500) == 0
    molecule_path = tmp_path / f"ethanol{suffix}"
    if suffix == ".sdf":
        with Chem.SDWriter(str(molecule_path)) as writer:
            writer.write(graph)
    elif suffix == ".pdb":
        Chem.MolToPDBFile(graph, str(molecule_path))
    else:
        Chem.MolToMolFile(graph, str(molecule_path))

    molecule, metadata = program.resolve(
        str(molecule_path), tmp_path / "local_cache.json", offline=True, optimize=False
    )
    assert len(molecule) == 9
    assert program.formula(molecule) == "C2H6O"
    assert metadata["resolved_as"] == "local_file"
    conformers, conformer_metadata = build_conformers(
        molecule, metadata["smiles"], count=3, seed=61453, optimize=True
    )
    assert conformer_metadata["graph_status"] == "provided_by_local_file"
    assert len(conformers) >= 1
    assert all(len(conformer) == 9 for conformer in conformers)

    poscar, _ = slab_input
    result = program.generate(
        poscar, str(molecule_path), tmp_path / "local_output",
        offline=True, make_plot=False, site_types=["ontop"],
        options=small_options(conformers=3, anchors="3", azimuths=[0], tilts=[0]),
    )
    assert result["stats"]["status"] == "completed"
    assert len(result["files"]) >= 1
    assert read_metadata(result)["adsorbate_atom_count"] == 9
    assert read_metadata(result)["conformers"]["graph_status"] == "provided_by_local_file"


def test_pipeline_counts_are_invariant_under_global_slab_rotation(program, slab_input, tmp_path):
    poscar, slab = slab_input
    rotation = Rotation.from_euler("xyz", [28, 33, 17], degrees=True).as_matrix()
    tilted = Structure(
        Lattice(slab.lattice.matrix @ rotation.T),
        slab.species,
        slab.cart_coords @ rotation.T,
        coords_are_cartesian=True,
        site_properties=slab.site_properties,
    )
    rotated_path = tmp_path / "POSCAR_rotated"
    Poscar(tilted).write_file(rotated_path)
    values = dict(
        site_types=["ontop", "bridge", "hollow"], offline=True, make_plot=False,
        options=small_options(distance_scales=[.65, 1.]),
    )
    original_run = program.generate(poscar, "CO2", tmp_path / "unrotated", **values)
    rotated_run = program.generate(rotated_path, "CO2", tmp_path / "rotated", **values)
    assert original_run["stats"] == rotated_run["stats"]
    original_metadata, rotated_metadata = read_metadata(original_run), read_metadata(rotated_run)
    assert original_metadata["site_counts"] == rotated_metadata["site_counts"]
    assert original_metadata["symmetry_operation_count"] == rotated_metadata["symmetry_operation_count"]
    np.testing.assert_allclose(
        rotated_metadata["surface_normal"], rotation @ original_metadata["surface_normal"], atol=1e-8
    )


@pytest.mark.parametrize(
    "adsorbate,anchor,expected_bond_count",
    [("CO2", "2", 2), ("smiles:CCO", "3", 8)],
)
def test_explicit_molecular_bonds_match_generated_poscar_role_map(
    program, slab_input, tmp_path, monkeypatch, adsorbate, anchor, expected_bond_count
):
    poscar, _ = slab_input
    result = program.generate(
        poscar, adsorbate, tmp_path / "bond_metadata",
        offline=True, make_plot=False, site_types=["ontop"],
        options=small_options(anchors=anchor, azimuths=[0], tilts=[90] if adsorbate == "CO2" else [0]),
    )
    assert result["stats"]["accepted"] >= 1
    metadata = read_metadata(result)
    bonds = metadata["adsorbate_bonds"]
    assert len(bonds) == expected_bond_count
    adsorbate_indices = set(metadata["adsorbate_poscar_indices"])
    substrate_indices = set(metadata["substrate_poscar_indices"])
    assert adsorbate_indices.isdisjoint(substrate_indices)
    structure = Poscar.from_file(result["files"][0], check_for_potcar=False).structure
    element_pairs = []
    for bond in bonds:
        assert bond["i"] in adsorbate_indices and bond["j"] in adsorbate_indices
        pair = tuple(sorted((structure[bond["i"] - 1].specie.symbol, structure[bond["j"] - 1].specie.symbol)))
        element_pairs.append(pair)
        if adsorbate == "CO2":
            assert pair == ("C", "O")
            assert bond["order"] == 2.0
    if adsorbate != "CO2":
        assert element_pairs.count(("C", "H")) == 5
        assert element_pairs.count(("H", "O")) == 1
        assert all(bond["order"] == 1.0 for bond in bonds)
    scene = build_scene(Path(result["files"][0]), Path(result["metadata"]))
    assert scene["bond_source"] == "provided"
    assert len(scene["bonds"]) == expected_bond_count


def test_local_graph_inference_failure_uses_geometric_viewer_fallback_only_for_adsorbate(
    program, slab_input, tmp_path, monkeypatch
):
    poscar, _ = slab_input
    molecule_path = tmp_path / "local_co2.xyz"
    molecule_path.write_text("3\nCO2 coordinates without explicit bonds\nO -1.16 0 0\nC 0 0 0\nO 1.16 0 0\n", encoding="utf-8")

    def unavailable_bond_orders(*args, **kwargs):
        raise ValueError("simulated local bond-order inference failure")

    monkeypatch.setattr(
        "adsorption_support.conformers.rdDetermineBonds.DetermineBondOrders", unavailable_bond_orders
    )
    result = program.generate(
        poscar, str(molecule_path), tmp_path / "unknown_graph",
        offline=True, make_plot=False, site_types=["ontop"],
        options=small_options(anchors="2", azimuths=[0], tilts=[90]),
    )
    assert result["stats"]["accepted"] >= 1
    metadata = read_metadata(result)
    assert metadata["conformers"]["graph_status"] == "inference_failed"
    ledger = Path(result["metadata"]).parent / "candidate_ledger.jsonl"
    assert all("molecular_graph_unverified" in json.loads(line)["flags"]
               for line in ledger.read_text(encoding="utf-8").splitlines())
    assert metadata["adsorbate_bonds"] is None
    scene = build_scene(Path(result["files"][0]), Path(result["metadata"]))
    assert scene["bond_source"] == "geometric_inferred"
    assert len(scene["bonds"]) == 2
    adsorbate_indices = {index - 1 for index in metadata["adsorbate_poscar_indices"]}
    for bond in scene["bonds"]:
        assert bond["i"] in adsorbate_indices and bond["j"] in adsorbate_indices
        assert bond["source"] == "inferred"
        assert bond["order"] == 1.0
