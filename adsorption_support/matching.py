"""Offline, positive exploration priors for a molecular mode AND a surface.

Factors are versioned budget heuristics, never adsorption energies. Electronic
states are not inferred from the elemental identity of a slab atom.
"""

from __future__ import annotations


JOINT_RULES_VERSION = "chon-surface-match-1.0"


def add_weak_contact_modes(modes, analysis):
    """Retain molecular physisorption alongside stronger coordination priors.

    A pi face or a closed-shell heteroatom does not determine adsorption
    strength. Separate distance hypotheses prevent the strong prior from
    being the only structured orientation channel.
    """
    result = list(modes)
    atoms = analysis.get("atoms", [])
    if not atoms:
        return result
    for mode in modes:
        if mode.get("interaction_type"):
            continue
        interaction = None
        if mode["kind"] in {"pi", "ring"}:
            interaction = "weak_face"
        elif mode["kind"] == "single":
            atom = atoms[mode["anchors"][0]]
            if atom["element"] in {"N", "O"} and atom["radical_electrons"] == 0 and atom["formal_charge"] == 0:
                interaction = "weak_atomic_contact"
        if interaction:
            result.append({**mode, "interaction_type": interaction, "priority": 1., "chemistry_weight": 1.})
    return result


def add_surface_donor_modes(modes, analysis):
    """Use the retained allowed single-atom anchors as possible H acceptors."""
    result = list(modes)
    for mode in modes:
        if mode["kind"] != "single" or mode.get("interaction_type"):
            continue
        index = mode["anchors"][0]
        atoms = analysis.get("atoms", [])
        if index >= len(atoms):
            continue
        atom = atoms[index]
        if atom["element"] in {"N", "O"} and atom["hydrogen_bond_acceptor"] is not False:
            result.append({**mode, "interaction_type": "surface_hydrogen_bond",
                           "priority": 3., "chemistry_weight": 3.})
    return result


def _factor(mode, molecular, surface):
    interaction = mode.get("interaction_type")
    role = surface.get("role", "unknown")
    if interaction == "surface_hydrogen_bond":
        return (3., "surface_polar_H_to_molecular_acceptor") if role == "polar_donor_h" else (.25, "no_identified_surface_donor")
    if interaction == "hydrogen_bond":
        acceptor = surface.get("hydrogen_bond_acceptor")
        return (3., "molecular_polar_H_to_surface_acceptor_candidate") if acceptor == "candidate" else (.25, "surface_acceptor_state_uncertain")
    if mode["kind"] == "free" or interaction in {"weak_face", "weak_atomic_contact"}:
        return (2., "weak_face_on_carbon") if role == "carbon_network" else (1., "weak_contact_exploration")
    if mode["kind"] in {"ring", "pi"}:
        return (2., "pi_on_metal_or_carbon") if surface.get("is_metal") or role == "carbon_network" else (.5, "pi_on_other_surface_exploration")
    if surface.get("is_metal"):
        factor = 3. if "carbon_monoxide_c" in molecular.get("roles", []) else 2.
        if "carbon_monoxide_o_exploration" in molecular.get("roles", []):
            factor = .5
        if molecular.get("element") in {"O", "N"} and role == "oxygen_coordinated_metal":
            factor = 2.5
        return factor, "donor_or_reactive_center_to_metal_candidate"
    if role == "oxide_oxygen" and molecular.get("element") in {"N", "O"}:
        return .35, "heteroatom_to_lattice_oxygen_exploration"
    if role == "carbon_network":
        return .5, "atomic_anchor_on_carbon_exploration"
    return .5, "unresolved_pair_exploration"


def match_site(mode, site, analysis=None, surface_analysis=None):
    """Budget prior from reference site endpoints; actual contacts audited later."""
    atoms = (analysis or {}).get("atoms", [])
    base = (surface_analysis or {}).get("atoms", [])
    endpoints = site.get("surface_atoms", [])
    if not atoms or not base or not endpoints:
        return {"version": JOINT_RULES_VERSION, "factor": 1., "tier": "unknown",
                "rules": ["partners_unknown_keep_exploration"], "adsorption_energy_predicted": False}
    factors, rules = [], []
    anchors = mode["anchors"] or (None,)
    for endpoint in endpoints:
        surface = base[endpoint["index"]]
        for index in anchors:
            molecular = atoms[index] if index is not None else {}
            factor, rule = _factor(mode, molecular, surface)
            factors.append(factor)
            rules.append(rule)
    factor = sum(factors) / len(factors)
    # A mild same-element morphology prior reaches the stratum budget, not
    # merely the ordering of two sites inside an otherwise equal group.
    if site.get("chemistry_priority", 1) > 1:
        factor *= 1.25
        rules.append("lower_geometric_coordination_exploration_priority")
    return {"version": JOINT_RULES_VERSION, "factor": factor,
            "tier": "preferred" if factor > 1 else "exploration",
            "rules": sorted(set(rules)), "basis": "reference_site_endpoints",
            "adsorption_energy_predicted": False}


def match_contacts(mode, contacts, analysis=None, surface_analysis=None):
    """Report pair rules for every actual endpoint, including distant bidentate centers."""
    atoms = (analysis or {}).get("atoms", [])
    base = (surface_analysis or {}).get("atoms", [])
    results = []
    for edge in contacts:
        mi, si = edge["molecule_index"], edge["surface_index"]
        if mi >= len(atoms) or si >= len(base):
            continue
        factor, rule = _factor(mode, atoms[mi], base[si])
        results.append({"molecule_index": mi + 1, "surface_index": si + 1,
                        "image": edge.get("image", [0, 0, 0]), "factor": factor,
                        "rule": rule, "surface_role": base[si]["role"]})
    return {"version": JOINT_RULES_VERSION, "contacts": results, "adsorption_energy_predicted": False}
