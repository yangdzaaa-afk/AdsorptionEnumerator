"""Reactive geometry remains reviewable without becoming an intact-state result."""

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.endpoint_review import classify_endpoint, review_endpoint, qualify_endpoint
from adsorption_support.result_catalog import view_rows, in_category


def review(symbols, initial, final, bonds, *, events=()):
    slab = Structure(Lattice.cubic(20), ["O"], [[0., 0., 0.]], coords_are_cartesian=True)
    return review_endpoint(slab, initial, symbols, np.vstack((slab.cart_coords, final)), bonds,
                           BackendOptions().admission, events=events)


def test_intact_adsorption_migration_and_nonconvergence_are_separate():
    checked = review(["N", "O"], [[0., 0., 2.], [1.4, 0., 2.]], [[0., 0., 2.], [1.4, 0., 2.]], [{"i": 0, "j": 1}])
    assert classify_endpoint(checked, numerical_converged=True)["category"] == "intact_endpoint"
    migrated = classify_endpoint(checked, numerical_converged=True, events=[{"event": "contact_mode_change"}])
    assert migrated["category"] == "contact_migrated_endpoint" and not migrated["reactive"]
    assert classify_endpoint(checked, numerical_converged=False)["category"] == "unconverged_endpoint"


def test_no_dissociation_remains_reactive_and_outside_intact_recommendations():
    checked = review(["N", "O"], [[0., 0., 2.], [1.4, 0., 2.]], [[0., 0., 2.], [3.59, 0., 2.]], [{"i": 0, "j": 1}])
    outcome = classify_endpoint(checked, numerical_converged=True)
    assert outcome["category"] == "dissociated_endpoint" and outcome["reactive"] and not outcome["nonphysical"]
    assert not qualify_endpoint({"status": "converged", "numerical_converged": True,
                                 "trajectory": [{"energy_eV": -10}]}, checked)["recommendable_endpoint"]


@pytest.mark.parametrize("donor,distance", [("O", .98), ("N", 1.03)])
def test_oh_and_nh_transfer_to_surface_is_distinct_from_heavy_bond_loss(donor, distance):
    checked = review([donor, "H"], [[0., 0., 3.], [0., 0., 3.+distance]], [[0., 0., 3.], [0., 0., .98]], [{"i": 0, "j": 1}])
    outcome = classify_endpoint(checked, numerical_converged=False)
    assert outcome["category"] == "hydrogen_transfer_endpoint" and outcome["reactive"]
    assert outcome["numerical_converged"] is False


def test_nonphysical_overlap_has_its_own_view_and_is_never_called_reactive():
    checked = review(["N", "O"], [[0., 0., 2.], [1.4, 0., 2.]], [[0., 0., .01], [3.59, 0., 2.]], [{"i": 0, "j": 1}])
    outcome = classify_endpoint(checked, numerical_converged=True)
    assert outcome["category"] == "nonphysical_endpoint" and not outcome["reactive"]
    assert outcome["nonphysical"]


def test_recovered_connectivity_is_history_not_current_dissociation():
    event = {"event": "internal_dissociation"}
    checked = review(["N", "O"], [[0., 0., 2.], [1.4, 0., 2.]], [[0., 0., 2.], [1.4, 0., 2.]], [{"i": 0, "j": 1}], events=[event])
    outcome = classify_endpoint(checked, numerical_converged=True, events=[event])
    assert outcome["category"] == "reactive_history_endpoint"
    assert outcome["reactive"] and not checked["passed"]


def test_desorption_requires_final_missing_contact_and_trajectory_evidence():
    event = {"event": "desorption_trend"}
    checked = review(["N"], [[0., 0., 2.]], [[0., 0., 6.]], [], events=[event])
    assert classify_endpoint(checked, events=[event])["category"] == "desorption_endpoint"
    intact = review(["N"], [[0., 0., 2.]], [[0., 0., 2.]], [])
    assert classify_endpoint(intact, events=[event])["category"] != "desorption_endpoint"


def test_reactive_browser_and_filters_keep_numerical_state_independent():
    rows = [{"candidate_id": 1, "endpoint_classification": {"category": "dissociated_endpoint", "reactive": True}},
            {"candidate_id": 2, "endpoint_classification": {"category": "nonphysical_endpoint", "nonphysical": True}}]
    assert view_rows(rows, "reactive") == [rows[0]]
    assert view_rows(rows, "nonphysical") == [rows[1]]
    assert in_category(rows[0], "内部断键")
    assert not in_category(rows[1], "内部断键")


def test_reactive_endpoint_survives_staged_run_browser_and_export(tmp_path, monkeypatch):
    pytest.importorskip("dscribe")
    from pathlib import Path
    from adsorption_support.refinement import refine_result
    from adsorption_support.result_selection import load_run, export_selected
    from adsorption_support.tests.test_staged_screening import stable_model, settings
    from adsorption_support.tests.test_single_point import geometric_run
    from adsorption_support.energy import pre_relax
    from adsorption_support.terminal_results import ResultBrowser
    def dissociated(slab, coords, symbols, calculator, **kwargs):
        result = pre_relax(slab, coords, symbols, calculator, **kwargs)
        result["positions"][-1][0] += 3.5
        return result
    monkeypatch.setattr("adsorption_support.staged_screening.pre_relax", dissociated)
    source = geometric_run(tmp_path/'source')
    record = refine_result(source['output'], settings(), calculator_factory=stable_model)
    assert record['status'] == 'no_qualified_endpoints' and not record['recommended']
    catalog, rows, _ = load_run(source['output'])
    reactive = view_rows(rows, 'reactive', active=catalog['active_refinement'])
    assert reactive and all(not row['admitted'] and row['endpoint_classification']['reactive'] for row in reactive)
    assert all(Path(source['output'], row['file']).is_file() for row in reactive)
    browser = ResultBrowser(source['output'], write=lambda _: None)
    browser.command('view reactive')
    assert len(browser.visible()) == len(reactive)
    exported = export_selected(source['output'], reactive, tmp_path/'export')
    _, copied, _ = load_run(exported['output'])
    assert len(copied) == len(reactive)
    assert all(row['endpoint_classification']['reactive'] and not row['qualification']['recommendable_endpoint'] for row in copied)
