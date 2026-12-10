"""Distance policies must reach actual poses, ledgers and reproducible inputs."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

from ase.build import fcc111
from ase.data import atomic_numbers, covalent_radii, vdw_radii
import numpy as np
from pymatgen.core import Molecule
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from rdkit import Chem
from scipy.spatial.distance import pdist

from adsorption_support.binding import iter_binding_poses
from adsorption_support.geometry import SamplingOptions
from adsorption_support.task_store import cli_argv
from adsorption_support.tests.test_binding import atom, from_smiles, options, site
from adsorption_support.tests.test_chemistry_e2e import slab_fixture
from adsorption_support.tests.test_joint_matching import prepared, slab_sites


def radius_sum(first, second, table):
    return float(table[atomic_numbers[first]] + table[atomic_numbers[second]])


def bare_site(element="Cu"):
    return site([atom(0, [0, 0, 0], element, target_distance=None)])


@pytest.fixture(scope="module")
def program():
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("contact_distance_pipeline", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_contacts(pose, molecule, endpoints, basis, tolerance=1e-5):
    assert pose["contacts"]
    for edge in pose["contacts"]:
        prior = edge["distance_prior"]
        assert prior["policy"] == "auto" and prior["basis"] == basis
        assert prior["elements"][0] == molecule[edge["molecule_index"]].specie.symbol
        endpoint = next(value for value in endpoints if value["index"] == edge["surface_index"]
                        and value["image"] == edge["image"])
        actual = np.linalg.norm(pose["coords"][edge["molecule_index"]] - endpoint["coordinate"])
        assert actual == pytest.approx(edge["target_distance"], abs=tolerance)
        assert edge["target_distance"] == prior["target_distance"]
        assert edge["interval"] == prior["interval"]


@pytest.mark.parametrize("interaction,table,basis", [
    (None, covalent_radii, "covalent_sum"),
    ("weak_atomic_contact", vdw_radii, "vdw_sum"),
])
def test_single_contact_uses_selected_radius_channel_in_actual_geometry(interaction, table, basis):
    molecule = Molecule(["N"], [[0, 0, 0]])
    mode = {"kind": "single", "anchors": (0,), "denticity": 1}
    if interaction:
        mode["interaction_type"] = interaction
    surface = bare_site("Ag")
    poses = list(iter_binding_poses(molecule, [surface], [mode],
                                   options(distance_policy="auto", distance_scales=(.85, 1., 1.15))))
    assert len(poses) == 3
    for pose in poses:
        assert_contacts(pose, molecule, surface["surface_atoms"], basis)
        assert pose["coords"][0, 2] == pytest.approx(radius_sum("N", "Ag", table) * pose["distance_scale"])


def test_bridge_solves_atom_pair_distances_instead_of_using_them_as_height():
    molecule = Molecule(["O"], [[0, 0, 0]])
    surface = site([atom(0, [-1.3, 0, 0], target_distance=None),
                    atom(1, [1.3, 0, 0], target_distance=None)])
    mode = {"kind": "single", "anchors": (0,), "denticity": 1}
    pose = next(iter_binding_poses(molecule, [surface], [mode], options(distance_policy="auto")))
    target = radius_sum("O", "Cu", covalent_radii)
    assert_contacts(pose, molecule, surface["surface_atoms"], "covalent_sum")
    assert pose["coords"][0, 2] == pytest.approx(np.sqrt(target**2 - 1.3**2), abs=1e-7)
    assert pose["coords"][0, 2] < target


@pytest.mark.parametrize("kind", ["pi", "ring"])
@pytest.mark.parametrize("weak", [False, True])
def test_cooperative_faces_use_actual_atom_pair_priors_and_stay_rigid(kind, weak):
    molecule = from_smiles("C=C" if kind == "pi" else "c1ccccc1")
    anchors = tuple(i for i, value in enumerate(molecule) if value.specie.symbol == "C")
    mode = {"kind": kind, "anchors": anchors, "denticity": 2 if kind == "pi" else 1}
    if weak:
        mode["interaction_type"] = "weak_face"
    surface = bare_site()
    poses = list(iter_binding_poses(molecule, [surface], [mode], options(distance_policy="auto")))
    assert poses
    for pose in poses:
        assert_contacts(pose, molecule, surface["surface_atoms"], "vdw_sum" if weak else "covalent_sum", .03)
        np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)


def test_free_clearance_checks_each_atom_and_records_the_limiting_vdw_pair():
    molecule = Molecule(["C", "H"], [[0, 0, 1.1], [0, 0, 0]])
    mode = {"kind": "free", "anchors": (), "denticity": 0}
    surface = bare_site()
    poses = list(iter_binding_poses(molecule, [surface], [mode],
                                   options(distance_policy="auto", free_orientations=12), seed=9))
    assert len(poses) == 12
    targets = np.array([radius_sum(symbol, "Cu", vdw_radii) for symbol in ("C", "H")])
    for pose in poses:
        residual = np.linalg.norm(pose["coords"], axis=1) - targets
        assert residual.min() == pytest.approx(0., abs=1e-6)
        assert np.all(residual >= -1e-6)
        assert pose["contacts"] == []
        plan = pose["distance_plan"]
        assert plan["policy"] == "auto" and plan["pairs_checked"] == 2
        limiting = plan["limiting_clearance"]
        assert limiting["distance_prior"]["basis"] == "vdw_sum"
        assert residual[limiting["molecule_index"]] == pytest.approx(0., abs=1e-6)


@pytest.mark.parametrize("kind,coords", [
    ("pair", [[-.8, 0, 0], [.8, 0, 0]]),
    ("triple", [[-.8, 0, 0], [.8, 0, 0], [0, 1., 0]]),
])
def test_multidentate_radius_constraints_preserve_internal_geometry(kind, coords):
    molecule = Molecule(["O"] * len(coords), coords)
    mode = {"kind": kind, "anchors": tuple(range(len(coords))), "denticity": len(coords),
            "requested_contact_pattern": "chelate_same_center" if kind == "pair" else "three_same_center"}
    surface = bare_site()
    poses = list(iter_binding_poses(molecule, [surface], [mode],
                                   options(distance_policy="auto", max_denticity=3)))
    assert poses
    for pose in poses:
        assert_contacts(pose, molecule, surface["surface_atoms"], "covalent_sum", 2e-5)
        np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)


@pytest.mark.parametrize("smiles", ["CO", "CN"])
def test_trusted_neutral_donor_uses_real_oxide_endpoint_and_metal_differently(smiles):
    molecule, modes, analysis = prepared(smiles)
    _, sites, surface = slab_sites()
    mode = next(value for value in modes if value["kind"] == "single" and value["anchors"] == (1,))
    configuration = options(distance_policy="auto", _molecular_analysis=analysis, _surface_analysis=surface)
    for index, basis in ((0, "covalent_sum"), (2, "vdw_sum")):
        pose = next(iter_binding_poses(molecule, [sites[index]], [mode], configuration))
        assert_contacts(pose, molecule, sites[index]["surface_atoms"], basis)
        assert pose["contacts"][0]["distance_prior"]["environment_nonbonded"] is (index == 2)
    uncertain = deepcopy(analysis)
    uncertain["hard_filter_active"] = False
    pose = next(iter_binding_poses(molecule, [sites[2]], [mode],
                                  options(distance_policy="auto", _molecular_analysis=uncertain, _surface_analysis=surface)))
    assert_contacts(pose, molecule, sites[2]["surface_atoms"], "covalent_sum")


def test_cross_center_pair_uses_environment_of_actual_endpoints_not_reference_site():
    molecule, _, analysis = prepared("NCCN")
    _, sites, surface = slab_sites()
    mode = {"kind": "pair", "anchors": (0, 3), "denticity": 2,
            "requested_contact_pattern": "cross_center"}
    poses = list(iter_binding_poses(molecule, [sites[0], sites[2]], [mode],
                                   options(distance_policy="auto", _molecular_analysis=analysis, _surface_analysis=surface)))
    pose = next(value for value in poses if [edge["surface_index"] for edge in value["contacts"]] == [0, 2])
    priors = [edge["distance_prior"] for edge in pose["contacts"]]
    assert [prior["basis"] for prior in priors] == ["covalent_sum", "vdw_sum"]
    assert [prior["surface_role"] for prior in priors] == ["metal_center", "oxide_oxygen"]
    for edge in pose["contacts"]:
        endpoint = sites[edge["surface_index"]]["surface_atoms"][0]
        actual = np.linalg.norm(pose["coords"][edge["molecule_index"]] - endpoint["coordinate"])
        assert actual == pytest.approx(edge["target_distance"], abs=1e-5)
    np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)


def test_both_hydrogen_bond_directions_use_H_acceptor_distance():
    from adsorption_support.matching import add_surface_donor_modes
    molecule = from_smiles("O")
    hydrogen = next(i for i, value in enumerate(molecule) if value.specie.symbol == "H")
    forward = {"kind": "single", "anchors": (hydrogen,), "denticity": 1,
               "interaction_type": "hydrogen_bond", "donor_index": 0}
    target = bare_site("O")
    pose = next(iter_binding_poses(molecule, [target], [forward], options(distance_policy="auto")))
    assert_contacts(pose, molecule, target["surface_atoms"], "hydrogen_bond_H_acceptor")
    assert pose["contacts"][0]["target_distance"] == 1.9
    molecule, modes, analysis = prepared("N")
    _, sites, surface = slab_sites()
    reverse = [mode for mode in add_surface_donor_modes(modes, analysis)
               if mode.get("interaction_type") == "surface_hydrogen_bond"]
    pose = next(iter_binding_poses(molecule, [sites[5]], reverse,
                                  options(distance_policy="auto", _molecular_analysis=analysis, _surface_analysis=surface)))
    assert_contacts(pose, molecule, sites[5]["surface_atoms"], "hydrogen_bond_H_acceptor")
    assert pose["contacts"][0]["surface_donor_index"] == 4


def test_old_explicit_scales_keep_legacy_policy_and_old_weak_geometry():
    assert SamplingOptions.from_dict().distance_policy == "auto"
    old = SamplingOptions.from_dict({"distance_scales": [.85, 1., 1.15]})
    assert old.distance_policy == "legacy"
    assert SamplingOptions.from_dict({"distance_scales": [1.], "distance_policy": "auto"}).distance_policy == "auto"
    molecule = Molecule(["N"], [[0, 0, 0]])
    mode = {"kind": "single", "anchors": (0,), "denticity": 1, "interaction_type": "weak_atomic_contact"}
    surface = bare_site("Ag")
    poses = list(iter_binding_poses(molecule, [surface], [mode], old))
    for pose in poses:
        expected = radius_sum("N", "Ag", covalent_radii) * 1.45 * pose["distance_scale"]
        assert pose["coords"][0, 2] == pytest.approx(expected, abs=1e-12)
        assert pose["contacts"][0]["distance_prior"]["version"] == "contact-distance-1.0"


def test_small_pipeline_persists_policy_contact_plans_and_replay_tokens(tmp_path, program):
    source = tmp_path / "POSCAR"
    Poscar(slab_fixture("Cu111")).write_file(source)
    result = program.generate(source, "smiles:CO", tmp_path / "results", offline=True,
                              optimize=False, make_plot=False, site_types=["ontop"], log=lambda _: None,
                              options={"distance_policy": "auto", "distance_scales": [1.], "conformers": 1,
                                       "max_denticity": 1, "binding_kinds": ["single", "free"],
                                       "azimuths": [0.], "tilts": [0.], "rolls": [0.], "off_symmetry": 0,
                                       "free_orientations": 1, "budget_per_stratum": 1, "max_candidates": 500})
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert result["files"]
    assert metadata["contact_distance_policy"]["policy"] == "auto"
    assert metadata["contact_distance_policy"]["version"] == "contact-distance-2.1"
    assert metadata["scientific_defaults_version"] == "periodic-contact-distance-3.9.2+quality-1"
    ledger = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    contacts = [edge for row in ledger for edge in row["expected_contacts"]]
    assert contacts and all(edge["distance_prior"]["policy"] == "auto" for edge in contacts)
    assert any(row.get("distance_plan", {}).get("policy") == "auto" for row in ledger if row.get("distance_plan"))
    argv = cli_argv(metadata["effective_config"])
    assert argv[argv.index("--distance-policy") + 1] == "auto"
    assert program.parser().parse_args(argv[2:]).distance_policy == "auto"


@pytest.mark.parametrize("surface_name,smiles,kinds,denticity", [
    ("Ag111", "c1ccncc1", ["single", "ring", "free"], 1),
    ("Cu111", "[C-]#[O+]", ["single", "free"], 1),
    ("MgO100", "CO", ["single", "free"], 1),
    ("MgO100", "[O-]C=O", ["single", "chelate_same_center", "cross_center", "free"], 2),
    ("graphene", "c1ccccc1", ["ring", "free"], 1),
])
def test_auto_distance_real_surface_molecule_matrix_roundtrips_without_extra_scales(
        tmp_path, program, surface_name, smiles, kinds, denticity):
    if surface_name == "Ag111":
        slab = AseAtomsAdaptor.get_structure(fcc111("Ag", size=(3, 3, 3), vacuum=8.))
        slab.add_site_property("selective_dynamics", [[index >= len(slab) // 2] * 3 for index in range(len(slab))])
    else:
        slab = slab_fixture(surface_name)
        if surface_name in {"MgO100", "graphene"}:
            slab.make_supercell((2, 2, 1))
    source = tmp_path / "POSCAR"
    Poscar(slab).write_file(source)
    scales = [.85, 1., 1.15]
    result = program.generate(source, "smiles:" + smiles, tmp_path / "results", offline=True,
                              optimize=False, make_plot=False, site_types=["ontop"], log=lambda _: None,
                              options={"distance_policy": "auto", "distance_scales": scales, "conformers": 1,
                                       "max_denticity": denticity, "binding_kinds": kinds,
                                       "azimuths": [0.], "tilts": [0.], "rolls": [0.], "off_symmetry": 0,
                                       "free_orientations": 1, "budget_per_stratum": 1, "max_candidates": 5000})
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert result["files"], f"no retained initial poses for {surface_name}/{smiles}: {result['stats']}"
    assert metadata["contact_distance_policy"]["version"] == "contact-distance-2.1"
    assert metadata["sampling"]["distance_policy"] == "auto"
    assert metadata["sampling"]["distance_scales"] == scales
    ledger = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    assert {row["distance_scale"] for row in ledger} == set(scales)
    assert all(np.isfinite(row["coords"]).all() for row in ledger)
    for row in ledger:
        if row["expected_contacts"]:
            assert all(edge["distance_prior"]["policy"] == "auto" for edge in row["expected_contacts"])
        else:
            assert row["distance_plan"]["policy"] == "auto"
            assert row["distance_plan"]["limiting_clearance"]["distance_prior"]["basis"] in {"vdw_sum", "legacy_weak_fallback"}
    reference = Chem.MolFromMolBlock(metadata["molecular_graph_molblock"], removeHs=False)
    expected_internal = pdist(reference.GetConformer().GetPositions())
    adsorbate_indices = np.array(metadata["adsorbate_poscar_indices"]) - 1
    substrate_indices = np.array(metadata["substrate_poscar_indices"]) - 1
    retained = {row["file"]: row for row in ledger if row["file"]}
    for filename in result["files"]:
        written = Poscar.from_file(filename, check_for_potcar=False).structure
        assert np.isfinite(written.cart_coords).all()
        np.testing.assert_allclose(pdist(written.cart_coords[adsorbate_indices]), expected_internal, atol=2e-3)
        np.testing.assert_allclose(written.cart_coords[adsorbate_indices], retained[Path(filename).name]["coords"], atol=1e-8)
        periodic_differences = slab.lattice.get_all_distances(written.frac_coords[substrate_indices], slab.frac_coords)
        np.testing.assert_allclose(np.diag(periodic_differences), 0., atol=1e-8)
        np.testing.assert_array_equal(np.array(written.site_properties["selective_dynamics"])[substrate_indices],
                                      slab.site_properties["selective_dynamics"])


def test_replay_of_old_configuration_without_policy_is_explicitly_legacy(program):
    argv = cli_argv({"poscar": "/tmp/POSCAR", "adsorbate": "smiles:CO", "options": {"distance_scales": [.85, 1., 1.15]}})
    assert argv[argv.index("--distance-policy") + 1] == "legacy"
    parsed = program.parser().parse_args(argv[2:])
    assert parsed.distance_policy == "legacy"
    assert parsed.distance_scales == [.85, 1., 1.15]
