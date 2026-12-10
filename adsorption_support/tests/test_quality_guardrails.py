"""Contact preservation, qualified energy ranking and explicit boundary rules."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.binding import terminal_hydrogen_poses
from adsorption_support.conformers import build_conformers
from adsorption_support.energy import _system
from adsorption_support.geometry import SamplingOptions, boundary_conditions, unwrap_slab
from adsorption_support.screening import ContactScreen
from adsorption_support.surface_input import inspect_surface
from adsorption_support.tests.test_conformers import from_smiles


@pytest.mark.parametrize("policy", ["legacy", "auto_ensemble", "reference_ensemble", "resample", "reference_only"])
@pytest.mark.parametrize("smiles", ["[NH4+]", "[CH2]CCC", "[C-]#[O+]"])
def test_every_conformer_policy_blocks_unqualified_force_fields(policy, smiles, monkeypatch):
    molecule = from_smiles(smiles)
    def forbidden(*args, **kwargs):
        pytest.fail("An electronically unqualified force field must not be optimized")
    monkeypatch.setattr("adsorption_support.conformers._optimize", forbidden)
    output, metadata = build_conformers(molecule, smiles, count=4, reference_policy=policy,
                                       preserve_reference=False)
    assert output and not metadata["force_field_qualification"]["electronic_eligible"]
    assert all(m.properties.get("energy_kcal_mol") is None for m in output)
    if policy in {"reference_ensemble", "reference_only", "auto_ensemble"}:
        np.testing.assert_array_equal(output[0].cart_coords, molecule.cart_coords)


def test_explicit_spin_state_is_checked_even_with_a_closed_shell_graph(monkeypatch):
    molecule = from_smiles("CC")
    molecule.properties["electronic_state"] = {"spin_multiplicity": 3}
    monkeypatch.setattr("adsorption_support.conformers._optimize", lambda *a: pytest.fail("triplet not qualified"))
    _, metadata = build_conformers(molecule, "CC", count=3, reference_policy="resample")
    assert "open_shell_species_unqualified" in metadata["force_field_qualification"]["reasons"]


def test_nonconverged_low_energy_cannot_replace_converged_rmsd_representative(monkeypatch):
    def outcome(graph, cid, *args):
        return {"conformer_id": int(cid), "force_field": "MMFF94", "kept": False,
                "energy_kcal_mol": -1000. if cid == 0 else 10.,
                "optimization_status": "not_converged" if cid == 0 else "converged"}
    monkeypatch.setattr("adsorption_support.conformers._optimize", outcome)
    output, metadata = build_conformers(from_smiles("CCCC"), "CCCC", count=2,
        rmsd_threshold=100., preserve_reference=False, reference_policy="resample")
    assert len(output) == 1 and output[0].properties["conformer_id"] == 1
    records = {r["conformer_id"]: r for r in metadata["conformers"]}
    assert not records[0]["energy_comparable"]
    assert records[0]["duplicate_of"] == 1
    assert records[0]["energy_kcal_mol"] == -1000.


def test_zero_gas_rotors_do_not_disable_terminal_hydrogen_proposals():
    molecule = from_smiles("CO")
    output, metadata = build_conformers(molecule, "CO", count=64, reference_policy="auto_ensemble")
    freedoms = metadata["molecular_freedoms"]
    assert freedoms["conventional_rotatable_bonds"] == 0
    assert metadata["budget_allocation"]["allocated"] == 1
    assert freedoms["terminal_hydrogen_groups"]
    parent = {"coords": output[0].cart_coords, "mode": {"anchors": (1,)}, "contacts": [], "normal": [0, 0, 1]}
    proposals = list(terminal_hydrogen_poses(parent, 1, output[0], 3))
    assert proposals
    for pose in proposals:
        np.testing.assert_array_equal(pose["coords"][:2], parent["coords"][:2])


def test_geometry_only_repair_never_counts_as_preserved_bidentate_contact():
    slab = Structure(Lattice.cubic(30), ["Cu", "Cu"], [[0, 0, 5], [10, 0, 5]], coords_are_cartesian=True)
    contacts = [{"molecule_index": i, "surface_index": i, "image": [0, 0, 0],
                 "interval": [1.8, 2.3], "target_distance": 2.} for i in range(2)]
    pose = {"coords": np.array([[0., 0, 7], [2., 0, 7]]), "normal": [0, 0, 1],
            "contacts": contacts, "flags": [], "mode": {"kind": "pair", "anchors": (0, 1)}}
    screen = ContactScreen(slab, SamplingOptions())
    rows = list(screen.variants(pose, ["O", "O"]))
    assert rows[0]["metrics"]["geometry_valid"]
    assert rows[0]["metrics"]["contact_status"] == "contact_lost"
    assert len(rows) == 10
    assert any(r["reason"] is None for r in rows[1:])
    assert all(not r["repair"]["success"] for r in rows[1:])
    assert all(r["metrics"]["preserved_anchor_count"] < 2 for r in rows[1:])
    for row in rows:
        assert np.linalg.norm(row["coords"][0] - row["coords"][1]) == pytest.approx(2.)


def test_successful_repair_restores_contact_and_preserves_original_and_substrate():
    slab = Structure(Lattice.cubic(20), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    screen = ContactScreen(slab, SamplingOptions())
    pose = {"coords": np.array([[0., 0, 6.2]]), "normal": [0, 0, 1], "flags": [],
            "contacts": [{"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0],
                          "interval": [1.8, 2.3], "target_distance": 2.}]}
    before = deepcopy(pose)
    rows = list(screen.variants(pose, ["O"]))
    assert rows[-1]["repair"]["success"]
    assert rows[-1]["metrics"]["contact_status"] == "contact_preserved"
    assert rows[-1]["metrics"]["geometry_valid"]
    np.testing.assert_array_equal(pose["coords"], before["coords"])
    np.testing.assert_array_equal(slab.cart_coords, [[0, 0, 5]])


def test_repair_refits_share_the_existing_fit_budget():
    options = SamplingOptions()
    options._generation_work = {"fit_evaluation_budget": 0, "fit_evaluations": 0}
    slab = Structure(Lattice.cubic(20), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    screen = ContactScreen(slab, options)
    pose = {"coords": np.array([[0., 0, 6.2]]), "normal": [0, 0, 1], "flags": [],
            "contacts": [{"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0],
                          "interval": [1.8, 2.3], "target_distance": 2.}]}
    rows = list(screen.variants(pose, ["O"]))
    assert len(rows) == 1 and screen.repair_stop_reason == "fit_budget_exhausted"
    assert options._generation_work["fit_evaluations"] == 0


def test_single_anchor_tilt_clears_body_collision_without_losing_anchor():
    slab = Structure(Lattice.cubic(20), ["Cu", "Cu"], [[0, 0, 5], [3, 0, 6.4]], coords_are_cartesian=True)
    screen = ContactScreen(slab, SamplingOptions())
    pose = {"coords": np.array([[0., 0, 7.], [1.5, 0, 7.], [3., 0, 7.]]),
            "mode": {"kind": "single", "anchors": (0,)}, "normal": [0, 0, 1], "flags": [],
            "contacts": [{"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0],
                          "interval": [1.8, 2.3], "target_distance": 2.}]}
    rows = list(screen.variants(pose, ["O", "C", "H"]))
    assert rows[0]["reason"] == "collision"
    assert rows[-1]["repair"]["success"]
    assert rows[-1]["repair"]["method"].startswith("anchored_tilt")
    assert rows[-1]["metrics"]["contact_status"] == "contact_preserved"
    assert 1.8 <= np.linalg.norm(rows[-1]["coords"][0] - slab[0].coords) <= 2.3
    initial = np.linalg.norm(pose["coords"][:, None] - pose["coords"][None, :], axis=-1)
    repaired = np.linalg.norm(rows[-1]["coords"][:, None] - rows[-1]["coords"][None, :], axis=-1)
    np.testing.assert_allclose(repaired, initial, atol=1e-10)


def test_adaptive_repair_budget_exhaustion_still_writes_consistent_ledger(tmp_path):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("quality_budget_program", root / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    result = program.generate(root / "adsorption_support/examples/POSCAR_Cu111", "C", tmp_path,
        offline=True, optimize=False, make_plot=False, log=lambda _: None, site_types=["ontop"],
        options={"search_strategy": "adaptive", "conformers": 1, "max_denticity": 1, "max_candidates": 1,
            "binding_kinds": ["single"], "off_symmetry": 0, "fit_evaluation_budget": 0,
            "distance_scales": [.25], "chemistry_policy": "geometry"})
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert metadata["stats"]["status"] == "fit_budget_exhausted"
    assert metadata["adaptive_search"]["sampled"] == metadata["stats"]["sampled"] == 1
    assert metadata["generation_work"]["fit_evaluations"] == 0
    assert Path(metadata["candidate_ledger"]).is_file()


@pytest.mark.parametrize("pbc", [(False, False, False), (True, True, False), (True, True, True)])
def test_calculator_and_screening_respect_explicit_boundaries(pbc):
    from ase.calculators.emt import EMT
    slab = Structure(Lattice(np.diag([2., 8., 20.]), pbc=pbc), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    coords = np.array([[0, 0, 9], [1.9, 0, 9]])
    atoms = _system(slab, coords, ["C", "C"], EMT())
    assert tuple(atoms.pbc) == pbc
    assert tuple(boundary_conditions(slab)["calculator_pbc"]) == pbc
    if pbc != (True, True, True):
        from adsorption_support.site_catalog import structure_signature
        periodic = Structure(Lattice(slab.lattice.matrix), slab.species, slab.cart_coords, coords_are_cartesian=True)
        assert structure_signature(periodic) != structure_signature(slab)
    if not pbc[2]:
        outside = slab.copy()
        outside.translate_sites([0], [0, 0, -30], frac_coords=False, to_unit_cell=False)
        np.testing.assert_array_equal(unwrap_slab(outside).cart_coords, outside.cart_coords)
    reason, _, _ = ContactScreen(slab, SamplingOptions()).evaluate(coords, ["C", "C"], [])
    assert reason == ("periodic_collision" if pbc[0] else None)
    if not pbc[0]:
        with pytest.raises(ValueError, match="非周期"):
            inspect_surface(slab, mode="manual")


def test_batch_neighbor_queries_match_per_atom_kernel_on_skew_periodic_images():
    class PerAtom(ContactScreen):
        def _neighbors(self, points, centers, radius):
            frac = self.slab.lattice.get_fractional_coords(points)
            for i, center in enumerate(centers):
                for _, d, j, image in self.slab.lattice.get_points_in_sphere(frac, center, radius):
                    yield i, d, j, image
    slab = Structure([[3., 0, 0], [2.8, 1.1, 0], [.3, .2, 20.]], ["Cu", "O"],
                     [[-.2, 0, 5], [1.5, .5, 5.5]], coords_are_cartesian=True)
    batch, reference = ContactScreen(slab, SamplingOptions()), PerAtom(slab, SamplingOptions())
    for _ in range(80):
        coords = np.random.default_rng(_).normal(size=(3, 3)) + [0, 0, 7]
        first = batch.evaluate(coords, ["O", "C", "O"], [])
        second = reference.evaluate(coords, ["O", "C", "O"], [])
        assert first[:2] == second[:2]
        assert first[2]["min_surface_distance"] == pytest.approx(second[2]["min_surface_distance"])
        assert first[2]["min_image_distance"] == pytest.approx(second[2]["min_image_distance"])
        assert len(first[2]["additional_close_contacts"]) == len(second[2]["additional_close_contacts"])
    assert batch.diagnostics["evaluations"] == 80
    assert batch.diagnostics["neighbor_batch_requests"] == 160
