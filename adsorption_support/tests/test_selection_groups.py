"""Scientific invariants for label-independent, reversible similarity groups."""

from copy import deepcopy

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.descriptors import interface_features, soap_distance
from adsorption_support.selection_groups import grouped_plan, internal_difference, pose_summary


def feature(angle):
    return {"vectors":np.array([[np.cos(angle),np.sin(angle)]]), "labels":[("adsorbate","C")]}


def row(cid, energy=0., angle=0., height=2.):
    return {"candidate_id":cid,"energy_eV":energy,"binding_mode":f"arbitrary{cid}",
            "geometry_summary":{"kind":"planar","label":"平躺","angle_degrees":angle,
                                "height_angstrom":height,"side":"top"}}


def test_global_endpoints_group_by_current_geometry_not_contact_history():
    rows = [dict(row(i, .02*i), status="evaluated", contact_status=state)
            for i, state in enumerate(("contact_lost", "contact_preserved"))]
    for r in rows:
        r["geometry_summary"]["contact_signature"] = [(0, "Ag"), (0, "Ag")]
    features = [feature(0), feature(0)]
    assert len(grouped_plan(rows, features, 2, 0.)["groups"]) == 2
    result = grouped_plan(rows, features, 2, 0., prefer_target_contacts=False)
    assert result["indices"] == [0]
    assert result["groups"][0]["member_count"] == 2
    assert rows[0]["contact_status"] == "contact_lost"
    rows[1]["energy_eV"] = 1.
    assert len(grouped_plan(rows, features, 2, 0., prefer_target_contacts=False)["groups"]) == 2
    rows[1]["energy_eV"] = .02
    rows[1]["geometry_summary"]["contact_signature"].pop()
    assert len(grouped_plan(rows, features, 2, 0., prefer_target_contacts=False)["groups"]) == 2


def test_actual_partner_signature_distinguishes_chelate_from_two_periodic_centers():
    from adsorption_support.staged_screening import _partner_signature
    slab = Structure(Lattice.cubic(4), ["Ag"], [[0, 0, 0]])
    a = {"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0]}
    b = dict(a, molecule_index=1)
    shared = _partner_signature([a, b], [1, 1], slab)
    distinct = _partner_signature([a, dict(b, image=[1, 0, 0])], [1, 1], slab)
    assert shared != distinct
    assert distinct == _partner_signature([b, dict(a, image=[-1, 0, 0])], [1, 1], slab)


def test_same_geometry_is_identical_despite_changed_expected_contact_count():
    pytest.importorskip("dscribe")
    slab=Structure(Lattice.orthorhombic(8,8,20),["Ag","Ag"],[[.25,.5,.3],[.75,.5,.3]])
    first={"coords":[[2,4,8],[2,4,9.2]],"expected_contacts":[{"surface_index":0}]}
    second=deepcopy(first)
    second["expected_contacts"].append({"surface_index":1})
    features, info=interface_features(slab,["C","O"],[first,second])
    assert len(features[0]["labels"]) == len(features[1]["labels"]) == 2
    assert soap_distance(*features) < 1e-12
    assert info["version"] == "interface-soap-1.1"


def test_incomparable_center_sets_raise_instead_of_inventing_distance():
    with pytest.raises(ValueError,match="相同的分子组成"):
        soap_distance(feature(0),{"vectors":np.ones((1,2)),"labels":[("adsorbate","O")]})


def test_lowest_energy_direct_groups_have_no_label_quota_or_padding():
    rows=[row(1,.1),row(2,0.),row(3,.2)]
    plan=grouped_plan(rows,[feature(.01),feature(0),feature(.02)],20,.1)
    assert plan["indices"] == [1]
    assert plan["group_count"] == 1 and plan["unfilled_slots"] == 19
    assert plan["groups"][0]["member_count"] == 3
    assert plan["groups"][0]["representative_candidate_id"] == 2
    for member in plan["groups"][0]["members"]:
        assert member["soap_distance"] <= .08


def test_groups_are_direct_not_transitive_chains_and_ignore_input_order():
    rows=[row(1,0),row(2,.1),row(3,.2)]
    features=[feature(0),feature(.07),feature(.14)]
    first=grouped_plan(rows,features,20,0)
    second=grouped_plan(rows[::-1],features[::-1],20,0)
    def groups(plan):
        return [sorted(m["candidate_id"] for m in g["members"]) for g in plan["groups"]]
    assert groups(first) == groups(second) == [[1,2],[3]]


@pytest.mark.parametrize("change", [{"angle":30.},{"height":2.6}])
def test_soap_alone_cannot_merge_different_tilt_or_height(change):
    plan=grouped_plan([row(1),row(2,.1,**change)],[feature(0),feature(0)],20,0)
    assert plan["group_count"] == 2 and len(plan["indices"]) == 2


def test_bounded_exploration_does_not_force_high_energy_class_representatives():
    rows=[row(1,0),row(2,.7),row(3,2.4)]
    plan=grouped_plan(rows,[feature(0),feature(.4),feature(.8)],20,.1)
    assert plan["indices"] == [0,1]
    assert plan["selection_details"][1]["selection_tier"] == "exploration"
    assert plan["groups"][2]["excluded_reason"] == "outside_energy_windows"


def test_internal_fit_does_not_merge_different_conformations_or_chirality():
    a=np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3.]])
    b=a.copy()
    b[:,0]*=-1
    assert internal_difference(a,a+3,None) < 1e-12
    assert internal_difference(a,b,None) > .15


def test_pose_summary_is_invariant_to_whole_system_translation_and_rotation():
    from scipy.spatial.transform import Rotation
    slab=Structure(Lattice.orthorhombic(8,8,20),["Ag"],[[0,0,6]],coords_are_cartesian=True)
    coords=np.array([[3,3,8],[4,3,8],[4,4,8],[3,4,8]])
    original=pose_summary(coords,slab,["C"]*4)
    rotation=Rotation.from_euler("xyz",[23,17,41],degrees=True).as_matrix()
    moved=Structure(Lattice(slab.lattice.matrix@rotation.T),slab.species,
                    (slab.cart_coords+[1,2,3])@rotation.T,coords_are_cartesian=True)
    current=pose_summary((coords+[1,2,3])@rotation.T,moved,["C"]*4)
    assert original["label"] == current["label"] == "平躺"
    assert original["height_angstrom"] == pytest.approx(current["height_angstrom"])
    assert current["angle_degrees"] == pytest.approx(0,abs=1e-5)


def test_generation_labels_do_not_change_groups_or_score_shortlist():
    from adsorption_support.single_point import descriptor_ids
    rows=[row(i,i*.02,angle=i*10) for i in range(8)]
    for item in rows:
        item.update(status='evaluated',contact_class='arbitrary-class',expected_contacts=[])
    changed=deepcopy(rows)
    for i,item in enumerate(changed):
        item.update(binding_mode='another-mode',budget_group=f'tag{i}',contact_class=f'class{i}',
                    expected_contacts=[{'surface_index':j} for j in range(i)])
    features=[feature(i*.04) for i in range(8)]
    one=grouped_plan(rows,features,4,.1)
    two=grouped_plan(changed,features,4,.1)
    assert one['indices']==two['indices']
    assert [[m['candidate_id'] for m in g['members']] for g in one['groups']]==[[m['candidate_id'] for m in g['members']] for g in two['groups']]
    assert descriptor_ids(rows,4)==descriptor_ids(changed,4)
