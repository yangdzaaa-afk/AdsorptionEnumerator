"""Evidence levels, unconstrained force provenance and geometric change reports."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from adsorption_support.backend_config import BackendOptions
from adsorption_support.endpoint_review import qualify_endpoint, review_endpoint
from adsorption_support.energy import pre_relax, constraint_summary, constraint_text
from adsorption_support.tests.test_energy import HarmonicCalculator, MODEL


def test_raw_fixed_atom_forces_are_retained_separately_without_extra_model_calls():
    slab = Structure(Lattice.cubic(20), ["Cu"], [[0., 0., 0.]], coords_are_cartesian=True,
                     site_properties={"selective_dynamics": [[False]*3]})
    class Counting(HarmonicCalculator):
        calls = 0
        def calculate(self, *args, **kwargs):
            self.calls += 1
            super().calculate(*args, **kwargs)
    calculator = Counting([[1., 0., 0.], [0., 0., 2.]])
    result = pre_relax(slab, [[0., 0., 3.]], ["O"], calculator, model_info=MODEL,
                       max_steps=8, maxstep=.02, fmax=1e-6,
                       initial_contacts=[{"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0]}])
    assert calculator.calls == len(result["trajectory"])
    selected = [row for row in result["trajectory"] if "forces_eV_per_angstrom" in row]
    assert {row["step"] for row in selected} == {0, 1, 4, 8}
    for row in selected:
        np.testing.assert_allclose(row["forces_eV_per_angstrom"][0], [1., 0., 0.])
        np.testing.assert_allclose(row["constrained_forces_eV_per_angstrom"][0], [0., 0., 0.])
        assert row["force_regions"]["fixed_substrate"]["raw_max_eV_per_angstrom"] == 1.
    assert result["constraints"]["fully_fixed_substrate_atoms"] == 1


@pytest.mark.parametrize("status,converged,reviewed", [("step_limit", False, False), ("converged", True, True), ("failed", False, False)])
def test_numerical_and_reviewed_levels_never_imply_dft(status, converged, reviewed):
    result = qualify_endpoint({"status": status, "numerical_converged": converged, "trajectory": [{"energy_eV": -1.}]},
                              {"passed": True, "findings": []})
    assert result["ML_reviewed"] is reviewed
    assert result["recommendable_endpoint"] is reviewed
    assert result["DFT_validated"] is False
    assert result["geometry_valid"] is True


def test_missing_constraints_are_reported_without_creating_fixed_atoms():
    slab = Structure(Lattice.cubic(20), ["Cu"], [[0., 0., 0.]], coords_are_cartesian=True)
    assert constraint_summary(slab, 2)["movable_substrate_atoms"] == 1
    assert "全部基底原子可移动" in constraint_text(slab, 2)
    assert not slab.site_properties.get("selective_dynamics")


def test_connected_molecule_can_have_internal_deformation_without_a_bond_event():
    slab = Structure(Lattice.cubic(20), ["Cu"], [[0., 0., 0.]], coords_are_cartesian=True)
    initial = np.array([[0., 0., 2.], [.96, 0., 2.], [-.24, .93, 2.]])
    changed = initial.copy()
    changed[1, 0] += .04
    review = review_endpoint(slab, initial, ["O", "H", "H"], np.vstack((slab.cart_coords, changed)),
                             [{"i": 0, "j": 1}, {"i": 0, "j": 2}], BackendOptions().admission)
    assert "molecular_connectivity_changed" not in review["findings"]
    assert review["internal_geometry_change"]["max_relative_bond_length_change"] > .04
    assert not review["internal_geometry_change"]["strain_energy_calculated"]


@pytest.mark.parametrize("mode", ["direct_relax", "screen_relax"])
def test_both_real_workflow_paths_keep_step_limit_endpoints_out_of_reviewed_recommendations(tmp_path, mode):
    pytest.importorskip("dscribe")
    from adsorption_support.refinement import refine_result
    from adsorption_support.tests.test_single_point import geometric_run, options, model_factory
    source = geometric_run(tmp_path/"source")
    result = refine_result(source["output"], {**options(), "model_mode": mode, "relaxation": {"max_steps": 0}},
                           calculator_factory=model_factory)
    assert result["status"] in {"completed", "no_qualified_endpoints"}, result.get("error")
    endpoints = [row for row in result["candidates"] if row.get("file")]
    assert endpoints and all(row["status"] == "step_limit" for row in endpoints)
    assert all(not row["qualification"]["ML_reviewed"] and not row["admitted"] for row in endpoints)
    assert not any(row.get("state") == "pre_relaxed" for row in result["recommended"])
