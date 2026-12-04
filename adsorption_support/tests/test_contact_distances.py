"""Distance priors stay explicit, reproducible and separate from equilibrium geometry."""

from copy import deepcopy
import json
import math

from ase.data import atomic_numbers, covalent_radii, vdw_radii
import numpy as np
import pytest

from adsorption_support import contact_distances


REQUIRED_FIELDS = {
    "target_distance", "interval", "version", "policy", "basis", "base_distance",
    "scale", "molecular_roles", "surface_role", "fallback_reason",
}


def prior(symbol="N", element="Ag", scale=1., *, atom=None, site=None, **kwargs):
    return contact_distances.distance_prior(
        symbol, {"element": element, **(atom or {})}, site or {}, scale, **kwargs)


def radius_sum(table, first, second):
    return float(table[atomic_numbers[first]]) + float(table[atomic_numbers[second]])


def assert_valid_plan(plan):
    assert REQUIRED_FIELDS <= set(plan)
    assert isinstance(plan["version"], str) and plan["version"]
    assert math.isfinite(plan["target_distance"]) and plan["target_distance"] > 0
    assert math.isfinite(plan["base_distance"]) and plan["base_distance"] > 0
    lower, upper = plan["interval"]
    assert 0 < lower <= plan["target_distance"] <= upper
    assert math.isfinite(lower) and math.isfinite(upper)
    assert json.loads(json.dumps(plan, allow_nan=False)) == plan


@pytest.mark.parametrize("symbol,element", [("N", "Ag"), ("N", "Cu"), ("O", "Ag"), ("C", "Pt")])
@pytest.mark.parametrize("scale", [.85, 1., 1.15])
def test_automatic_ordinary_contacts_use_each_elements_covalent_radius(symbol, element, scale):
    plan = prior(symbol, element, scale)
    assert_valid_plan(plan)
    assert plan["policy"] == "auto" and plan["basis"] == "covalent_sum"
    assert plan["base_distance"] == radius_sum(covalent_radii, symbol, element)
    assert plan["target_distance"] == plan["base_distance"] * scale
    assert plan["scale"] == scale
    assert not plan["fallback_reason"]


def test_different_substrate_and_adsorbate_elements_change_the_base_distance():
    values = [prior(symbol, element)["base_distance"]
              for symbol, element in [("N", "Ag"), ("N", "Cu"), ("O", "Ag")]]
    assert len(set(values)) == 3


@pytest.mark.parametrize("kwargs", [
    {"weak": True},
    {"interaction": "weak_face"},
    {"interaction": "weak_atomic_contact"},
    {"interaction": "free"},
])
def test_automatic_weak_channels_use_vdw_sum_instead_of_a_covalent_multiplier(kwargs):
    plan = prior(scale=1.15, **kwargs)
    assert_valid_plan(plan)
    expected = radius_sum(vdw_radii, "N", "Ag")
    assert plan["basis"] == "vdw_sum" and plan["base_distance"] == expected
    assert plan["target_distance"] == expected * 1.15
    assert plan["target_distance"] > prior(scale=1.15)["target_distance"]
    assert not plan["fallback_reason"]


@pytest.mark.parametrize("missing_symbol", ["N", "Ag"])
def test_missing_one_vdw_radius_falls_back_for_the_whole_pair(monkeypatch, missing_symbol):
    radii = np.array(contact_distances.vdw_radii, copy=True)
    radii[atomic_numbers[missing_symbol]] = np.nan
    monkeypatch.setattr(contact_distances, "vdw_radii", radii)
    plan = prior(scale=.85, weak=True)
    expected = radius_sum(covalent_radii, "N", "Ag") * .85 * 1.45
    assert_valid_plan(plan)
    assert plan["target_distance"] == expected
    assert plan["fallback_reason"]
    assert plan["basis"] != "vdw_sum"
    assert "nan" not in json.dumps(plan, allow_nan=False).lower()


@pytest.mark.parametrize("interaction,symbol,element", [
    ("hydrogen_bond", "H", "O"),
    ("hydrogen_bond", "H", "N"),
    ("surface_hydrogen_bond", "N", "H"),
    ("surface_hydrogen_bond", "O", "H"),
])
@pytest.mark.parametrize("scale", [.85, 1., 1.15])
def test_both_hydrogen_bond_directions_use_h_to_acceptor_distance(interaction, symbol, element, scale):
    plan = prior(symbol, element, scale, interaction=interaction)
    assert_valid_plan(plan)
    assert plan["base_distance"] == 1.9
    assert plan["target_distance"] == 1.9 * scale
    assert plan["basis"] not in {"vdw_sum", "covalent_sum"}


@pytest.mark.parametrize("kwargs", [{}, {"weak": True}, {"interaction": "weak_face"},
                                     {"interaction": "hydrogen_bond"}])
def test_automatic_explicit_target_overrides_radius_and_interaction_defaults(kwargs):
    plan = prior(scale=1.15, atom={"target_distance": 2.4},
                 site={"target_distance": 9.}, **kwargs)
    assert_valid_plan(plan)
    assert plan["base_distance"] == 2.4
    assert plan["target_distance"] == 2.4 * 1.15
    assert plan["basis"] not in {"vdw_sum", "covalent_sum"}


def test_site_target_is_used_when_no_atom_override_exists():
    plan = prior(scale=.85, site={"target_distance": 2.7}, weak=True)
    assert plan["base_distance"] == 2.7
    assert plan["target_distance"] == 2.7 * .85


@pytest.mark.parametrize("symbol,element", [("N", "Ag"), ("O", "Mg"), ("C", "Cu")])
@pytest.mark.parametrize("scale", [.85, 1., 1.15])
@pytest.mark.parametrize("weak", [False, True])
def test_legacy_policy_keeps_the_exact_original_arithmetic(symbol, element, scale, weak):
    plan = prior(symbol, element, scale, weak=weak, policy="legacy")
    expected = radius_sum(covalent_radii, symbol, element) * scale * (1.45 if weak else 1.)
    assert_valid_plan(plan)
    assert plan["policy"] == "legacy"
    assert plan["target_distance"] == expected


def test_legacy_explicit_weak_distance_keeps_the_original_extra_multiplier():
    plan = prior(scale=1.15, atom={"target_distance": 2.4}, weak=True, policy="legacy")
    assert plan["target_distance"] == 2.4 * 1.15 * 1.45


@pytest.mark.parametrize("role", ["oxide_oxygen", "carbon_network"])
def test_trusted_neutral_donor_on_nonmetal_environment_keeps_weak_distance_hypothesis(role):
    molecular = {"roles": ["nitrogen_donor_candidate"], "formal_charge": 0,
                 "radical_electrons": 0, "trusted": True}
    plan = prior(element="O" if role == "oxide_oxygen" else "C",
                 molecular=molecular, surface={"role": role})
    assert_valid_plan(plan)
    assert plan["basis"] == "vdw_sum"
    assert plan["molecular_roles"] == molecular["roles"]
    assert plan["surface_role"] == role


@pytest.mark.parametrize("role", ["metal_center", "oxygen_coordinated_metal"])
@pytest.mark.parametrize("formal_charge,radicals", [(0, 0), (-1, 0), (0, 1)])
def test_metal_contacts_do_not_receive_an_unverified_charge_or_radical_shortening(role, formal_charge, radicals):
    molecular = {"roles": ["nitrogen_donor_candidate"], "formal_charge": formal_charge,
                 "radical_electrons": radicals, "trusted": True}
    plan = prior(molecular=molecular, surface={"role": role})
    assert plan["basis"] == "covalent_sum"
    assert plan["target_distance"] == radius_sum(covalent_radii, "N", "Ag")


def test_unknown_molecular_graph_does_not_apply_trusted_donor_environment_rule():
    molecular = {"roles": ["nitrogen_donor_candidate"], "formal_charge": 0,
                 "radical_electrons": 0, "trusted": False}
    plan = prior(element="O", molecular=molecular, surface={"role": "oxide_oxygen"})
    assert plan["basis"] == "covalent_sum"


def test_plan_is_deterministic_json_safe_and_does_not_mutate_inputs():
    atom = {"element": "Ag", "image": [1, 0, 0]}
    site = {"site_type": "bridge", "surface_atoms": [deepcopy(atom)]}
    molecular = {"roles": ["nitrogen_donor_candidate"], "formal_charge": 0,
                 "radical_electrons": 0, "trusted": True}
    surface = {"role": "metal_center", "geometric_neighbor_counts": {"Ag": 9}}
    before = deepcopy((atom, site, molecular, surface))
    first = contact_distances.distance_prior("N", atom, site, 1.15,
                                             molecular=molecular, surface=surface)
    second = contact_distances.distance_prior("N", atom, site, 1.15,
                                              molecular=molecular, surface=surface)
    assert_valid_plan(first)
    assert first == second
    assert (atom, site, molecular, surface) == before


@pytest.mark.parametrize("policy", ["", "unknown", None])
def test_invalid_policy_is_rejected(policy):
    with pytest.raises(ValueError):
        prior(policy=policy)


@pytest.mark.parametrize("scale", [0., -1., float("nan"), float("inf"), -float("inf")])
def test_invalid_scale_is_rejected(scale):
    with pytest.raises(ValueError):
        prior(scale=scale)


@pytest.mark.parametrize("target", [0., -1., float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("where", ["atom", "site"])
def test_invalid_explicit_target_is_rejected(target, where):
    with pytest.raises(ValueError):
        prior(**{where: {"target_distance": target}})


@pytest.mark.parametrize("radius", [0., -1., float("nan"), float("inf"), -float("inf")])
def test_invalid_required_covalent_radius_is_rejected(monkeypatch, radius):
    radii = np.array(contact_distances.covalent_radii, copy=True)
    radii[atomic_numbers["N"]] = radius
    monkeypatch.setattr(contact_distances, "covalent_radii", radii)
    with pytest.raises(ValueError):
        prior()


@pytest.mark.parametrize("radius", [-1., float("inf"), -float("inf")])
def test_invalid_present_vdw_radius_is_rejected(monkeypatch, radius):
    radii = np.array(contact_distances.vdw_radii, copy=True)
    radii[atomic_numbers["N"]] = radius
    monkeypatch.setattr(contact_distances, "vdw_radii", radii)
    with pytest.raises(ValueError):
        prior(weak=True)
