"""Real site coverage, independent ASF, persistent reuse and endpoint checks."""
from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

from ase.build import fcc111, fcc100
from ase.io import write
import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor
import pytest

from adsorption_support import site_catalog
from adsorption_support.site_backends import enumerate_joint_sites


def test_asf_complete_fcc111_sites_and_conservative_symmetry_classes():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(4, 4, 3), vacuum=10))
    payload = site_catalog.build_catalog(slab, site_catalog.site_parameters(off_symmetry=0))
    assert payload["summary"]["by_type"] == {"ontop": 16, "bridge": 48, "hollow": 32}
    assert payload["summary"]["symmetry_groups"] == 4
    assert len(payload["sites"]) == 96
    assert not payload["summary"]["symmetry_reduction"]
    assert payload["summary"]["coverage_fraction"] is None
    assert any(set(s["sources"]) == {"native", "pymatgen"} for s in payload["sites"])


def test_asf_square_normalization_preserves_true_fourfold_holes():
    slab = AseAtomsAdaptor.get_structure(fcc100("Ag", size=(2, 2, 3), vacuum=10))
    sites, _ = enumerate_joint_sites(slab, backends=("pymatgen",), off_symmetry=0)
    assert Counter(s["site_type"] for s in sites) == {"ontop": 4, "bridge": 8, "hollow": 4}
    assert all(len(s["surface_atoms"]) == 4 for s in sites if s["site_type"] == "hollow")


def test_asf_does_not_inherit_native_exposure_omission(monkeypatch):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    monkeypatch.setattr("adsorption_support.site_backends.enumerate_periodic_sites", lambda *a, **k: [])
    sites, info = enumerate_joint_sites(slab, backends=("pymatgen",), off_symmetry=0)
    assert Counter(s["site_type"] for s in sites) == {"ontop": 4, "bridge": 12, "hollow": 8}
    assert info["surface_selection"]["pymatgen"] == "independent_ASF_height"


@pytest.mark.parametrize("angle", [0., .63])
def test_asf_rotated_both_sides_retain_exact_atom_images(angle):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    from pymatgen.core import Structure
    slab = Structure(slab.lattice.matrix @ rotation.T, slab.species, slab.cart_coords @ rotation.T,
                     coords_are_cartesian=True)
    sites, _ = enumerate_joint_sites(slab, backends=("pymatgen",), off_symmetry=0, side="both")
    assert Counter(s["side"] for s in sites) == {"top": 24, "bottom": 24}
    for site in sites:
        for atom in site["surface_atoms"]:
            np.testing.assert_allclose(atom["coordinate"], slab[atom["index"]].coords + np.array(atom["image"]) @ slab.lattice.matrix, atol=1e-8)


def test_alloy_environment_and_symmetry_do_not_merge_different_elements():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    slab.replace(8, "Ag")
    payload = site_catalog.build_catalog(slab, site_catalog.site_parameters())
    groups = {}
    for site in payload["sites"]:
        composition = tuple(sorted(Counter(a["element"] for a in site["surface_atoms"]).items()))
        prior = groups.setdefault(site["symmetry_group"], composition)
        assert composition == prior
    assert len({s["environment_group"] for s in payload["sites"] if s["site_type"] == "bridge"}) >= 2


def test_independent_catalog_continues_with_explicit_backend_failure(monkeypatch):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    def unavailable(*args, **kwargs):
        raise ImportError("controlled unavailable CatKit")
    monkeypatch.setattr("adsorption_support.site_backends._catkit", unavailable)
    payload = site_catalog.build_catalog(slab, site_catalog.site_parameters(backends=("native", "pymatgen", "catkit")))
    assert len(payload["sites"]) == 24
    assert payload["diagnostics"]["backends"]["catkit"]["top"]["status"] == "failed"
    assert "unavailable" in payload["diagnostics"]["backends"]["catkit"]["top"]["reason"]


def test_manual_candidate_retains_parent_catalog_and_exact_periodic_atoms():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    payload = site_catalog.build_catalog(slab, site_catalog.site_parameters())
    before = deepcopy(payload)
    edited = site_catalog.add_manual_site(payload, [{"index": 8, "image": [1, 0, 0]}],
                                           displacement=(.11, .04, .2))
    assert payload == before
    assert len(edited["sites"]) == len(payload["sites"]) + 1
    manual = next(s for s in edited["sites"] if s["sources"] == ["manual"])
    assert manual["surface_atoms"][0]["index"] == 8
    assert 8 in manual["exposed_surface_indices"]
    assert manual["direction_evidence"][0]["observations"][0]["sources"] == ["manual"]
    atom = manual["surface_atoms"][0]
    np.testing.assert_allclose(atom["coordinate"], slab[8].coords + np.array(atom["image"]) @ slab.lattice.matrix)
    assert edited["diagnostics"]["manual_edits"][0]["parent_catalog_sha256"] == payload["content_sha256"]
    assert len(site_catalog.validate_catalog(edited, slab)) == 25


def test_catalog_cache_reuse_and_mismatch_checks(tmp_path, monkeypatch):
    path = tmp_path / "POSCAR"
    write(path, fcc111("Cu", size=(2, 2, 3), vacuum=10), format="vasp")
    first = site_catalog.analyze_substrate(path, directory=tmp_path / "cache")
    assert not first["cache_hit"]
    def fail(*args, **kwargs):
        raise AssertionError("a valid cache must not enumerate again")
    monkeypatch.setattr(site_catalog, "enumerate_joint_sites", fail)
    second = site_catalog.analyze_substrate(path, directory=tmp_path / "cache")
    assert second["cache_hit"] and first["path"] == second["path"]
    slab, _, _ = site_catalog.prepare_substrate(path)
    sites, _ = site_catalog.load_catalog(first["path"], slab, off_symmetry=0, seed=61453, side="top")
    assert len(sites) == 24
    with pytest.raises(ValueError, match="参数"):
        site_catalog.load_catalog(first["path"], slab, seed=17)
    slab.translate_sites([0], [.01, 0, 0], frac_coords=False)
    with pytest.raises(ValueError, match="不匹配"):
        site_catalog.load_catalog(first["path"], slab)
    tampered = deepcopy(first["catalog"])
    tampered["sites"][0]["surface_atoms"][0]["image"] = [0, 0, 3]
    with pytest.raises(ValueError, match="校验"):
        site_catalog.validate_catalog(tampered, slab)


def test_real_generation_reuses_only_selected_pool_without_molecule_dependency(tmp_path, monkeypatch):
    path = tmp_path / "POSCAR"
    write(path, fcc111("Cu", size=(2, 2, 3), vacuum=10), format="vasp")
    result = site_catalog.analyze_substrate(path, directory=tmp_path / "cache")
    top = next(s for s in result["catalog"]["sites"] if s["site_type"] == "ontop")
    spec = importlib.util.spec_from_file_location("catalog_generation", Path(__file__).parents[2] / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    monkeypatch.setattr("adsorption_support.site_backends.enumerate_joint_sites", lambda *a, **k: pytest.fail("catalog must be reused"))
    output = program.generate(path, "name:CO", tmp_path / "out", offline=True, make_plot=False,
        log=lambda _: None, options={"conformers": 1, "off_symmetry": 0, "max_candidates": 80,
            "site_catalog": result["path"], "selected_site_ids": [top["site_id"]],
            "binding_kinds": ["single"], "max_denticity": 1, "budget_per_stratum": 2})
    metadata = json.loads(Path(output["metadata"]).read_text(encoding="utf-8"))
    assert len(metadata["sites"]) == 1
    assert metadata["sites"][0]["site_id"] == top["site_id"]
    assert metadata["site_backends"]["catalog_reused"]
