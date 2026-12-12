"""Small, answer-independent checks for hypotheses, geometry and a user-sized shortlist."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adsorption_support import coverage_assessment as audit
from adsorption_support.desktop_settings import recommended_values
from adsorption_support.selection_groups import geometry_plan
from tools.compare_search import load_program


def test_recommended_settings_keep_experiment_and_cost_caps():
    constraints = dict(anchors="1,4", required_anchor_indices="1,4", molecular_charge="-1",
                       molecular_multiplicity="1", surface_side="bottom", selected_site_ids="Ag,Cu",
                       site_selection_mode="combination", site_catalog="existing.json",
                       site_combinations='[["Ag","Cu"]]', binding_kinds=("cross_center",),
                       distance_scales="1", tilts="30", max_candidates="64", off_symmetry="0",
                       fit_evaluation_budget="500", training_perturbations=True)
    new = recommended_values(dict(constraints, search_strategy="adaptive"))
    assert new["search_strategy"] == "stratified"
    assert {k:new[k] for k in constraints} == constraints


def test_empty_and_unvisited_branches_are_not_combined_with_sampled_pairs():
    def stream(pattern):
        return dict(mode=dict(kind="pair", anchors=(0, 2), requested_contact_pattern=pattern),
                    conformer=SimpleNamespace(properties={}))
    streams = [stream("chelate_same_center"), stream("cross_center"), stream("cross_center")]
    coverage = [dict(key=i, sampled=int(i == 0), observed_sites=set(), generator_exhausted=i == 1)
                for i in range(3)]
    stats = dict(status="completed", estimated_total=1, sampled=1, accepted=1, duplicate=0, attempted=1)
    assessment = audit.assess_search([], streams, coverage, stats,
        dict(requested_count=64, generated_count=1, kept_count=1), dict(excluded_mode_count=0, excluded_modes=[]))
    detail = audit.coverage_details(assessment)
    assert "跨中心双齿" in detail and "锚点 1,3" in detail
    assert "0 个起点" in detail and "判空 1" in detail and "未访问 1" in detail
    assert sum(item["raw_sampled"] for item in assessment["hypotheses"]) == 1
    site = dict(site_id="s1", site_type="hollow", site_index=4, coordinate=[1., 2., 3.])
    visits = audit.DirectionVisits([site])
    visits.observe(dict(site=site, mode=streams[0]["mode"], contacts=[]))
    assessment["physical_visits"] = json.loads(json.dumps(visits.summary()))
    assert "空穴位 4 · 双齿同中心 · 锚点 1,3 · s1 · (1.000, 2.000, 3.000) Å" in audit.coverage_details(assessment)


def test_manual_lock_counts_toward_budget_and_new_tags():
    rows = [dict(candidate_id=i, contact_status="contact_preserved", distance_scale=1.0,
                 contact_class="Ag" if i < 3 else "Cu", flags=[]) for i in range(1, 4)]
    selected = geometry_plan(rows, 2, "structure_search", locked_indices=[1])
    assert selected["indices"] == [1, 2]
    assert selected["reasons"][1] == "manual_choice"
    assert geometry_plan(rows, 4, "training_data", locked_indices=[2])["unfilled_slots"] == 1
    with pytest.raises(ValueError):
        geometry_plan(rows, 1, "structure_search", locked_indices=[1, 2])


def test_geometry_search_prefers_nominal_clean_tie_and_keeps_flagged():
    rows = [dict(candidate_id=i, contact_status="contact_preserved", distance_scale=scale, flags=flags)
            for i, scale, flags in [(1, .85, []), (2, 1., ["periodic_image_close_contact"]), (3, 1., [])]]
    assert geometry_plan(rows, 3, "structure_search")["indices"] == [2, 0, 1]
    assert len(geometry_plan(rows, 3, "training_data")["indices"]) == 3


def test_diatomic_actual_tilt_uses_last_geometry_and_outward_direction(tmp_path):
    source = Path(__file__).resolve().parents[1]/"examples/POSCAR_Cu111"
    result = load_program().generate(source, "name:CO", tmp_path, seed=61453, offline=True, make_plot=False,
        site_types=["bridge"], options={"anchors":"1", "max_denticity":1, "binding_kinds":["single"],
        "off_symmetry":0, "max_candidates":60, "conformers":1, "surface_side":"bottom"})
    import numpy as np
    rows = [json.loads(line) for line in (Path(result["output"])/"candidate_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(r.get("repair") for r in rows)
    for r in rows:
        c, o = np.array(r["coords"])
        angle = np.degrees(np.arccos(np.clip((c-o)[2]/np.linalg.norm(o-c), -1, 1)))
        assert r["axis_tilt_degrees"] == pytest.approx(angle, abs=2e-6)
        assert r["axis_atoms"] == [1, 2]


def test_hypothesis_filter_checks_one_based_anchors_and_real_nearest_partner():
    from adsorption_support.result_catalog import matches_hypothesis
    row = dict(candidate_id="11", site_type="off_symmetry", anchor_indices="[1]", anchor_element="N",
               flags='["rigid_repair"]', nearest_pair='{"molecule_element":"O","surface_element":"Ag"}')
    assert matches_hypothesis(row, "#11 偏心 N1 修复 近O-Ag")
    assert not matches_hypothesis(row, "#1")
    assert not matches_hypothesis(row, "N2")
    assert not matches_hypothesis(row, "近N-Ag")
    row.update(site_type="hollow", site_index="4", flags=["periodic_image_close_contact"])
    assert matches_hypothesis(row, "空穴4 N1 自像")
    assert not matches_hypothesis(row, "空穴14")


def test_manual_fill_counts_hidden_locks_and_rejects_cross_goal_or_endpoint():
    from adsorption_support.selection_groups import supplement_initial
    rows = [dict(candidate_id=str(i), file=f"{i}.vasp", surface_atoms='[{"element":"Cu"}]',
                 anchor_element="C", geometry_valid="True", research_goal="structure_search")
            for i in range(1, 5)]
    assert supplement_initial(rows[1:], rows[:1], 3, missing=["3.vasp"]) == [rows[1], rows[3]]
    assert not supplement_initial([rows[1]], rows[1:2], 3)
    with pytest.raises(ValueError, match="训练单点"):
        supplement_initial(rows[1:], [dict(rows[0], research_goal="training_data")], 3)
    with pytest.raises(ValueError, match="终点"):
        supplement_initial(rows[1:], [dict(rows[0], structure_state="pre_relaxed")], 3)
