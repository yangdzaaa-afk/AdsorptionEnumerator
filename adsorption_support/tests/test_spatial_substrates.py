"""3D site proposals must reach the shared generator, screening and export."""
import importlib.util
import json
from pathlib import Path

from ase.cluster import Icosahedron
import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.geometry import SamplingOptions
from adsorption_support.site_backends import enumerate_joint_sites
from adsorption_support.site_catalog import analyze_substrate, load_catalog
from adsorption_support.surface_input import read_surface_structure


def particle():
    atoms = Icosahedron("Ag", 2)
    atoms.center(vacuum=10)
    return AseAtomsAdaptor.get_structure(atoms)


def test_native_particle_exposes_sides_bottom_and_edges_without_buried_center():
    slab = particle()
    sites, info = enumerate_joint_sites(slab, off_symmetry=0)
    assert sites and {s["site_type"] for s in sites} == {"ontop", "bridge", "hollow"}
    tops = [s for s in sites if s["site_type"] == "ontop"]
    assert {s["surface_atoms"][0]["index"] for s in tops} == set(range(1, 13))
    normals = np.vstack([s["normals"] for s in tops])
    assert np.min(normals[:, 2]) < -.9 and np.max(normals[:, 2]) > .9
    assert info["backends"]["catkit"]["top"]["status"] == "unsupported"
    assert all(a["image"] == [0, 0, 0] for s in sites for a in s["surface_atoms"])
    assert all(e["accessibility"]["path"] == "continuous_outward_ray" for s in sites
               for d in s["direction_evidence"] for e in d["observations"])


def test_particle_catalog_and_generation_share_exact_sites_and_nonperiodic_boundaries(tmp_path):
    script = Path(__file__).parents[2]/"adsorption-C.py"
    spec = importlib.util.spec_from_file_location("particle_program", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    path = tmp_path/"POSCAR"
    Poscar(particle()).write_file(path)
    analyzed = analyze_substrate(path, directory=tmp_path/"catalog", mode="particle")
    slab = read_surface_structure(path, mode="particle")
    sites, _ = load_catalog(analyzed["path"], slab, side="top", off_symmetry=0, seed=61453)
    assert sites
    options = {"geometry_mode": "particle", "off_symmetry": 0, "conformers": 1,
        "conformer_policy": "reference_only", "max_denticity": 1, "max_candidates": 20,
        "budget_per_stratum": 1, "site_catalog": analyzed["path"], "free_orientations": 0}
    result = program.generate(path, "smiles:CO", tmp_path/"output", offline=True, make_plot=False, options=options)
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert metadata["boundary_conditions"]["geometry_search_pbc"] == [False]*3
    assert metadata["site_backends"]["catalog_reused"]
    assert result["files"]
    for file in result["files"]:
        written = Poscar.from_file(file, check_for_potcar=False).structure
        indices = [i-1 for i in metadata["substrate_poscar_indices"]]
        np.testing.assert_allclose(written.cart_coords[indices], slab.cart_coords, atol=1e-8)
    assert metadata["export_screening_work"]["evaluations"] > 0
    assert SamplingOptions.from_dict(options).geometry_mode == "particle"


@pytest.mark.parametrize("backend", ["acat", "autoadsorbate"])
def test_real_optional_particle_backends_preserve_atomic_identity(backend):
    root = Path(__file__).parents[2]/".backends"/"site-tools"
    if not (root/backend).is_dir() and importlib.util.find_spec(backend) is None:
        pytest.skip("optional site package is absent")
    slab = particle()
    sites, info = enumerate_joint_sites(slab, backends=("native", backend), off_symmetry=0)
    result = info["backends"][backend]["top"]
    assert result["status"] == "completed", result
    assert result["proposals"] > 0
    assert any(backend in s["sources"] for s in sites)
    for site in sites:
        for atom in site["surface_atoms"]:
            np.testing.assert_allclose(atom["coordinate"], slab[atom["index"]].coords)
            assert atom["element"] == slab[atom["index"]].specie.symbol


def test_particle_distance_kernels_do_not_invent_periodic_images():
    from adsorption_support.geometry import GeometryLattice
    lattice = GeometryLattice(np.eye(3)*20, pbc=(False, False, False))
    distance, image = lattice.get_distance_and_image([.5, .5, .5], [-.5, .5, .5])
    assert distance == pytest.approx(20.)
    assert image.tolist() == [0, 0, 0]
    assert lattice.get_all_distances([[.5, .5, .5]], [[-.5, .5, .5]])[0, 0] == pytest.approx(20.)
    assert not lattice.get_points_in_sphere([[.5, .5, .5]], [-10, 10, 10], 1)


def test_acat_does_not_silently_remove_oxygen_from_substrate():
    slab = particle()
    slab.replace(1, "O")
    sites, info = enumerate_joint_sites(slab, backends=("native", "acat"), off_symmetry=0)
    assert info["backends"]["acat"]["top"]["status"] == "unsupported"
    assert any(a["element"] == "O" and a["index"] == 1 for s in sites for a in s["surface_atoms"])


def test_spatial_particle_is_rotation_covariant_and_preserves_real_distortion():
    from scipy.spatial.transform import Rotation
    from pymatgen.core import Structure, Lattice
    slab = particle()
    slab.translate_sites([1], [.08, .03, -.02], frac_coords=False)
    matrix = Rotation.from_rotvec([.17, -.31, .23]).as_matrix()
    rotated = Structure(Lattice(slab.lattice.matrix @ matrix.T, pbc=(False, False, False)),
                        slab.species, slab.cart_coords @ matrix.T, coords_are_cartesian=True)
    before = slab.cart_coords.copy()
    first, _ = enumerate_joint_sites(slab, backends=("native",), off_symmetry=0)
    second, _ = enumerate_joint_sites(rotated, backends=("native",), off_symmetry=0)
    def key(site):
        return tuple(sorted(atom["index"] for atom in site["surface_atoms"]))
    lookup = {key(site): site for site in second}
    assert {key(site) for site in first} == set(lookup)
    for site in first:
        other = lookup[key(site)]
        np.testing.assert_allclose(np.asarray(site["coordinate"]) @ matrix.T, other["coordinate"], atol=1e-7)
        for direction in site["normals"]:
            assert any(np.linalg.norm(np.asarray(direction) @ matrix.T-n) < 1e-7 for n in other["normals"])
    np.testing.assert_array_equal(slab.cart_coords, before)


def test_particle_scoring_and_real_soap_use_nonperiodic_boundaries():
    pytest.importorskip("dscribe")
    from pymatgen.core import Structure
    from adsorption_support.descriptors import interface_features
    from adsorption_support.single_point import scoring_atoms
    slab = particle()
    coords = slab.cart_coords[1]+[0., 0., 2.]
    features, info = interface_features(slab, ["O"], [{"coords": [coords]}])
    assert len(features) == 1 and info["periodic_axes"] == [False]*3
    combined = Structure(slab.lattice, list(slab.species)+["O"], np.vstack((slab.cart_coords, coords)),
                         coords_are_cartesian=True)
    metadata = {"substrate_poscar_indices": list(range(1, len(slab)+1)),
                "adsorbate_poscar_indices": [len(combined)], "sampling": {"geometry_mode": "particle"}}
    atoms = scoring_atoms(combined, metadata, None)
    assert not atoms.pbc.any()


def test_particle_export_checks_substrate_periodic_copies_too():
    from pymatgen.core import Structure, Lattice
    from adsorption_support.screening import ContactScreen
    boxed = Structure(Lattice.cubic(2.), ["Ag"], [[.5, .5, .5]])
    with pytest.raises(ValueError, match="周期副本重叠"):
        ContactScreen(boxed, SamplingOptions(geometry_mode="particle", collision_scale=.8))


def test_external_worker_publishes_one_error_object_for_nonfinite_data(monkeypatch, capsys):
    import io
    from adsorption_support import site_worker
    monkeypatch.setattr(site_worker.sys, "stdin", io.StringIO("{}"))
    monkeypatch.setattr(site_worker, "catkit_sites", lambda _: {"sites": [{"coordinate": [float("nan"), 0, 0]}]})
    assert site_worker.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and "ValueError" in result["error"]
