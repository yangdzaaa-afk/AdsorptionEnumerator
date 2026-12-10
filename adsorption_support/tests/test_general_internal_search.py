"""Independent molecular inputs test internal search, H identity and finite budgets."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Molecule, Structure
from rdkit import Chem
from rdkit.Chem import AllChem

from adsorption_support.adaptive_sampling import AdaptiveSampler
from adsorption_support.binding import terminal_hydrogen_poses, replay_training_coords
from adsorption_support.conformers import build_conformers
from adsorption_support.equivalence import ContactEquivalence
from adsorption_support.geometry import SamplingOptions
from adsorption_support.search_benchmark import materialize_suite


ROOT = Path(__file__).resolve().parents[2]


def molecule(smiles):
    graph = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(graph, randomSeed=52) == 0
    return Molecule([atom.GetSymbol() for atom in graph.GetAtoms()], graph.GetConformer().GetPositions(),
                    properties={"source_molblock": Chem.MolToMolBlock(graph), "reference_geometry": {"source": "independent_SMILES"}})


@pytest.mark.parametrize("smiles", ["CCCC", "OCCO", "OC1CCCCC1"])
def test_exact_reference_coexists_with_independent_atom_mapped_ensemble(smiles):
    original = molecule(smiles)
    output, metadata = build_conformers(original, None, count=10, optimize=False, seed=23,
        rmsd_threshold=.05, reference_policy="reference_ensemble")
    assert 2 <= len(output) <= 10
    np.testing.assert_array_equal(output[0].cart_coords, original.cart_coords)
    assert all(row.species == original.species for row in output)
    assert [row.properties["conformer_id"] for row in output] == list(range(len(output)))
    assert metadata["reference_geometry_preserved"] and not metadata["energy_window_applied"]
    repeated, repeat_metadata = build_conformers(original, None, count=10, optimize=False, seed=23,
        rmsd_threshold=.05, reference_policy="reference_ensemble")
    assert metadata == repeat_metadata
    for first, second in zip(output, repeated, strict=True):
        np.testing.assert_array_equal(first.cart_coords, second.cart_coords)
    reference, _ = build_conformers(original, None, count=10, reference_policy="reference_only")
    assert len(reference) == 1


def test_terminal_oh_hydrogen_moves_while_heavy_atoms_and_anchor_stay_fixed():
    original = molecule("CCO")
    pose = {"coords": original.cart_coords+np.array([5., 5., 8.]), "normal": [0, 0, 1],
            "mode": {"kind": "single", "anchors": (2,)}, "contacts": []}
    children = list(terminal_hydrogen_poses(pose, 12, original, 3))
    oh = [row for row in children if row["internal_proposal"]["motion"]["bond"][1] == 2]
    assert len(oh) == 2
    heavy = [i for i, site in enumerate(original) if site.specie.symbol != "H"]
    for row in oh:
        np.testing.assert_array_equal(row["coords"][heavy], pose["coords"][heavy])
        proposal = row["internal_proposal"]
        np.testing.assert_allclose(replay_training_coords(pose["coords"], proposal), row["coords"])
        for i in proposal["motion"]["moving_atoms"]:
            assert np.linalg.norm(row["coords"][i]-row["coords"][2]) == pytest.approx(np.linalg.norm(pose["coords"][i]-pose["coords"][2]))
            assert np.linalg.norm(row["coords"][i]-pose["coords"][i]) > .1
    slab = Structure(Lattice.orthorhombic(12, 12, 30), ["Ag", "Ag"], [[5, 5, 4], [7, 5, 4]], coords_are_cartesian=True)
    strict = ContactEquivalence(slab, original, .002)
    assert strict.match_or_add(pose["coords"], [], side="top", file="reference") is None
    assert strict.match_or_add(oh[0]["coords"], [], side="top", file="OH-rotated") is None
    hydrogen = oh[0]["internal_proposal"]["motion"]["moving_atoms"][0]
    protected = {**pose, "mode": {"kind": "single", "anchors": (hydrogen,)}}
    assert not any(row["internal_proposal"]["motion"]["bond"][1] == 2 for row in terminal_hydrogen_poses(protected, 12, original, 3))


def test_soft_chemical_branch_cannot_exceed_its_shared_raw_allowance():
    streams = [{"key": [i], "mode": {"kind": "single", "anchors": [i], "chemical_exploration": i < 5}}
               for i in range(10)]
    sampler = AdaptiveSampler(streams, 20, 20, seed=23, chemical_exploration_limit=3)
    draws = []
    while (index := sampler.next_stream()) is not None:
        draws.append(index)
        sampler.feedback(index, accepted=True)
    assert len(draws) == 20
    assert sum(index < 5 for index in draws) <= 3
    assert sampler.summary()["chemical_exploration"]["sampled"] == sum(index < 5 for index in draws)


def test_surface_internal_search_and_coverage_are_replayable_in_the_same_budget(tmp_path):
    spec = importlib.util.spec_from_file_location("general_internal_program", ROOT/"adsorption-C.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    result = app.generate(ROOT/"adsorption_support/examples/POSCAR_Cu111", "smiles:CCO", tmp_path,
        offline=True, make_plot=False, optimize=False,
        options={"conformers": 2, "conformer_policy": "reference_ensemble", "terminal_hydrogen_rotations": 3,
                 "chemical_exploration_fraction": .1, "search_strategy": "adaptive", "max_candidates": 40,
                 "budget_per_stratum": 8, "off_symmetry": 0, "max_denticity": 1, "binding_kinds": ["single"],
                 "distance_scales": [1.], "free_orientations": 0})
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    coverage = json.loads((Path(result["output"])/"coverage.json").read_text(encoding="utf-8"))
    assert coverage == meta["coverage_assessment"]
    assert coverage["plan"]["raw_sampled"] == result["stats"]["sampled"] <= 40
    assert coverage["potential_energy_surface_coverage"] is None and coverage["DFT_basin_recall"] is None
    assert coverage["chemical_rules"]["exploration_draws"] <= 4
    assert sum(coverage["geometry"]["rejection_counts_including_strict_duplicates"].values()) == result["stats"]["attempted"]-result["stats"]["accepted"]
    assert meta["surface_internal_sampling"]["sampled"] > 0
    ledger = [json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    assert any(row.get("internal_proposal") for row in ledger if row.get("file"))
    argv = meta["replay_argv"]
    args = app.parser().parse_args(argv[3:])
    assert args.conformer_policy == "reference_ensemble" and args.terminal_hydrogen_rotations == 3


def test_frozen_internal_suite_includes_six_surface_classes_and_sealed_splits(tmp_path):
    path = materialize_suite(tmp_path/"inputs", suite="internal6")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert len(manifest["cases"]) == 6
    assert {row["split"] for row in manifest["cases"]} == {"development", "holdout"}
    assert len({row["recipe"]["builder"] for row in manifest["cases"]}) == 6
    assert all(row["reference_kind"].endswith("no_DFT_reference") for row in manifest["cases"])


def test_invalid_internal_options_do_not_silently_activate_search():
    with pytest.raises(ValueError):
        SamplingOptions.from_dict({"chemical_exploration_fraction": .1})
    with pytest.raises(ValueError):
        SamplingOptions.from_dict({"terminal_hydrogen_rotations": 5})
