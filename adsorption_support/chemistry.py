"""Offline CHON hypotheses for intact molecules, not adsorption energies.

Rules describe ordinary atom-centred coordination. Excluding that hypothesis
does not exclude weak adsorption, a cooperative pi face, or a reaction product.
Uncertain coordinate-derived graphs never enable hard chemical pruning.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from pymatgen.core import Element


CHEMISTRY_RULES_VERSION = "chon-intact-1.1"


def _carbonyl_carbon(atom):
    return atom.GetSymbol() == "C" and any(
        bond.GetOtherAtom(atom).GetSymbol() == "O" and bond.GetBondTypeAsDouble() == 2
        for bond in atom.GetBonds())


def _atom_role(atom):
    symbol, charge = atom.GetSymbol(), atom.GetFormalCharge()
    radicals, degree = atom.GetNumRadicalElectrons(), atom.GetDegree()
    neighbors = list(atom.GetNeighbors())
    multiple = any(bond.GetBondTypeAsDouble() > 1 for bond in atom.GetBonds())
    roles, eligible, priority, reason = [], True, 2, None
    if degree == 0:
        roles, priority = ["isolated_atom"], 5
    elif radicals:
        roles, priority = ["radical_center"], 5
    elif symbol == "H":
        roles, eligible, priority, reason = ["bound_hydrogen"], False, 1, "bound_h_not_atomic_h"
        if any(neighbor.GetSymbol() in {"N", "O"} for neighbor in neighbors):
            roles.append("hydrogen_bond_donor_h")
    elif symbol == "C":
        if charge == 0 and degree == 4 and not multiple:
            roles, eligible, priority, reason = ["saturated_sp3_carbon"], False, 0, "saturated_sp3_carbon"
        elif atom.GetIsAromatic():
            roles, priority = ["aromatic_pi_carbon"], 1
        elif charge < 0:
            roles, priority = ["anionic_carbon"], 5
        elif multiple:
            roles, priority = ["unsaturated_carbon"], 3
        else:
            roles = ["carbon_state_requires_exploration"]
    elif symbol == "N":
        if charge > 0 and sum(neighbor.GetSymbol() == "O" for neighbor in neighbors) >= 2:
            roles, eligible, priority, reason = ["oxidized_nitrogen"], False, 0, "oxidized_n_not_sigma_donor"
        elif charge > 0 and sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds()) >= 4:
            roles, eligible, priority, reason = ["valence_four_cationic_nitrogen"], False, 0, "n_no_ordinary_lone_pair"
        elif atom.GetIsAromatic() and (atom.GetTotalNumHs(includeNeighbors=True)
                                      or (charge == 0 and degree == 3)):
            role = "protonated_aromatic_nitrogen" if charge > 0 else "pyrrole_like_nitrogen"
            roles, eligible, priority, reason = [role], False, 1, "aromatic_n_not_ordinary_sigma_donor"
        elif charge < 0:
            roles, priority = ["anionic_nitrogen"], 5
        elif any(_carbonyl_carbon(neighbor) for neighbor in neighbors):
            roles, priority = ["amide_like_nitrogen"], 1
        elif charge > 0:
            roles, priority = ["cationic_nitrogen_state_requires_exploration"], 1
        else:
            roles, priority = ["nitrogen_donor_candidate"], 4
    elif symbol == "O":
        roles, priority = ["oxygen_donor_candidate"], 4 if multiple else 3
        if charge < 0:
            roles, priority = ["anionic_oxygen"], 5
        if charge > 0:
            roles, priority = ["cationic_oxygen_state_requires_exploration"], 1
        if any(neighbor.GetSymbol() == "H" for neighbor in neighbors):
            roles.append("protic_oxygen")
        if any(neighbor.GetSymbol() == "O" for neighbor in neighbors):
            roles.append("peroxide_or_oxygen_pair")
    # CO is ambidentate, but C-end donation is the ordinary metal-carbonyl
    # hypothesis. Its charge-separated Lewis structure is not an activity map.
    if symbol in {"C", "O"} and degree == 1:
        bond = next(iter(atom.GetBonds()))
        other = bond.GetOtherAtom(atom)
        if {symbol, other.GetSymbol()} == {"C", "O"} and bond.GetBondTypeAsDouble() == 3:
            roles = ["carbon_monoxide_c" if symbol == "C" else "carbon_monoxide_o_exploration"]
            eligible, priority, reason = True, 5 if symbol == "C" else 1, None
    acceptor = None
    if symbol in {"N", "O"} and not radicals:
        acceptor = (charge <= 0 and eligible and "amide_like_nitrogen" not in roles)
        if (symbol == "O" and charge == 0 and "protic_oxygen" in roles
                and any(_carbonyl_carbon(neighbor) for neighbor in neighbors)):
            acceptor = False
    return {"index": atom.GetIdx() + 1, "element": symbol, "formal_charge": charge,
            "radical_electrons": radicals, "aromatic": atom.GetIsAromatic(),
            "roles": roles, "sigma_eligible": eligible, "priority": priority, "reason": reason,
            "hydrogen_bond_acceptor": acceptor}


def _terminal_oxygen_resonance(graph, atoms):
    """Equalize sampling weights for localized carboxylate/nitro O drawings.

    This is not a geometry equivalence operation. Keep actual atom indices,
    formal charges, bond orders and all surface contact assignments unchanged.
    Protic/bridging oxygen and radical states are outside this narrow rule.
    """
    for center in graph.GetAtoms():
        if center.GetSymbol() not in {"C", "N"} or center.GetNumRadicalElectrons():
            continue
        oxygens = [atom for atom in center.GetNeighbors() if atom.GetSymbol() == "O"
                   and atom.GetDegree() == 1 and not atom.GetNumRadicalElectrons()]
        if len(oxygens) < 2:
            continue
        orders = [graph.GetBondBetweenAtoms(center.GetIdx(), atom.GetIdx()).GetBondTypeAsDouble()
                  for atom in oxygens]
        if (not any(order == 2 and atom.GetFormalCharge() == 0 for atom, order in zip(oxygens, orders, strict=True))
                or not any(order == 1 and atom.GetFormalCharge() == -1 for atom, order in zip(oxygens, orders, strict=True))
                or any((order, atom.GetFormalCharge()) not in {(1., -1), (2., 0)}
                       for atom, order in zip(oxygens, orders, strict=True))):
            continue
        group = [atom.GetIdx() + 1 for atom in oxygens]
        priority = max(atoms[index - 1]["priority"] for index in group)
        for index in group:
            atoms[index - 1]["priority"] = priority
            atoms[index - 1]["resonance_priority_group"] = group


def _ring_pi_face(graph, indices):
    chosen = set(indices)
    # An external carbonyl or one isolated alkene cannot make all ring atoms
    # a cooperative pi face. Individual pi bonds remain separate hypotheses.
    return all(any(bond.GetOtherAtomIdx(index) in chosen and bond.GetBondTypeAsDouble() > 1
                   for bond in graph.GetAtomWithIdx(index).GetBonds()) for index in indices)


def apply_chemistry_policy(molecule, graph, modes, policy="chon", *, exploration_fraction=0.):
    """Return retained hypotheses plus a complete, 1-based explanation table."""
    if policy not in {"chon", "geometry"}:
        raise ValueError("chemistry_policy must be chon or geometry")
    analysis = {"version": CHEMISTRY_RULES_VERSION, "policy": policy,
                "scope": "intact_molecule_ordinary_coordination",
                "atoms": [], "excluded_modes": [], "excluded_mode_count": 0,
                "hard_filter_active": False, "adsorption_energy_predicted": False,
                "priority_meaning": "heuristic_sampling_weight_not_energy_or_probability"}
    symbols = [site.specie.symbol for site in molecule]
    source = molecule.properties.get("graph_source") or (
        "explicit_graph" if molecule.properties.get("source_molblock") else
        "provided_by_smiles" if molecule.properties.get("canonical_smiles") else "unknown")
    analysis["graph_source"] = source
    if policy == "geometry" or set(symbols) - {"C", "H", "O", "N"} or graph is None:
        analysis["status"] = ("disabled" if policy == "geometry" else
                              "unsupported_elements" if set(symbols) - {"C", "H", "O", "N"} else "graph_unknown")
        return modes, analysis
    if [atom.GetSymbol() for atom in graph.GetAtoms()] != symbols:
        raise ValueError("chemical graph atom order must match molecular coordinates")
    trusted = (source not in {"inferred_from_coordinates", "unknown", "inference_failed"}
               and molecule.properties.get("graph_confidence") not in {"inferred", "low"}
               and not molecule.properties.get("electronic_state", {}).get("graph_charge_differs_from_requested_state"))
    atoms = [_atom_role(atom) for atom in graph.GetAtoms()]
    _terminal_oxygen_resonance(graph, atoms)
    if not trusted:
        for atom in atoms:
            atom["hydrogen_bond_acceptor"] = None
    analysis.update(atoms=atoms, hard_filter_active=trusted,
                    status="explicit_graph" if trusted else "uncertain_graph_or_state_no_hard_pruning")
    retained = []
    for mode in modes:
        anchors = mode["anchors"]
        hydrogen_bond = mode.get("interaction_type") == "hydrogen_bond"
        ordinary = mode["kind"] in {"single", "pair", "triple"} and not hydrogen_bond
        blocked = [atoms[index] for index in anchors if not atoms[index]["sigma_eligible"]] if ordinary else []
        if trusted and blocked:
            analysis["excluded_modes"].append({"kind": mode["kind"], "anchors": [index + 1 for index in anchors],
                                                "reasons": sorted({atom["reason"] for atom in blocked}),
                                                "disposition": "weak_exploration" if exploration_fraction else "excluded"})
            if exploration_fraction:
                retained.append({**mode, "interaction_type": "weak_atomic_contact", "chemical_exploration": True,
                    "priority": .25, "chemistry_weight": .25, "chemistry_rules_version": CHEMISTRY_RULES_VERSION,
                    "chemical_roles": [atoms[index]["roles"] for index in anchors],
                    "soft_rule_reasons": sorted({atom["reason"] for atom in blocked})})
            continue
        priority = (sum(atoms[index]["priority"] for index in anchors) / len(anchors)) if anchors else 1.
        if mode["kind"] in {"pi", "ring"}:
            priority = 4. if mode["kind"] == "pi" or _ring_pi_face(graph, anchors) else 1.
            if priority == 1.:
                mode = {**mode, "interaction_type": "weak_face"}
        if hydrogen_bond:
            priority = 3.
        retained.append({**mode, "priority": max(1., priority), "chemistry_weight": max(1., priority),
                         "chemistry_rules_version": CHEMISTRY_RULES_VERSION,
                         "chemical_roles": [atoms[index]["roles"] for index in anchors]})
    analysis["excluded_mode_count"] = sum(row["disposition"] == "excluded" for row in analysis["excluded_modes"])
    analysis["weak_rule_exploration_count"] = sum(row["disposition"] == "weak_exploration" for row in analysis["excluded_modes"])
    return sorted(retained, key=lambda mode: (-mode["priority"], mode["kind"], mode["anchors"])), analysis


def chemical_anchor_rejection(pose, analysis, surface_analysis=None):
    """Do not reinterpret an incidental short neighbour as a chemical bond."""
    if not analysis or not analysis.get("hard_filter_active"):
        return None
    mode = pose["mode"]
    if mode.get("chemical_exploration"):
        return None
    if mode["kind"] not in {"single", "pair", "triple"} or mode.get("interaction_type") in {
            "hydrogen_bond", "surface_hydrogen_bond"}:
        return None
    if any(not analysis["atoms"][index]["sigma_eligible"] for index in mode["anchors"]):
        return "invalid_chemical_anchor"
    bound_hydrogens = set((surface_analysis or {}).get("bound_hydrogen_indices", []))
    if any(edge["surface_index"] + 1 in bound_hydrogens
           and edge.get("contact_class", "chemical") == "chemical" for edge in pose.get("contacts", [])):
        return "surface_bound_h_not_sigma_center"
    return None


def annotate_surface_sites(slab, sites):
    """Describe geometric chemical environments without inventing oxidation states.

    A lower neighbour count is only an exploration priority within the same
    element and adsorption side. It neither deletes a terrace nor predicts Eads.
    """
    radii = np.array([covalent_radii[atomic_numbers[site.specie.symbol]] for site in slab])
    centers, others, images, distances = slab.get_neighbor_list(float(2.5 * radii.max()))
    shells = [Counter() for _ in slab]
    neighbours = [[] for _ in slab]
    for i, j, image, distance in zip(centers, others, images, distances, strict=True):
        if 1e-5 < distance <= 1.25 * (radii[i] + radii[j]):
            shells[int(i)][slab[int(j)].specie.symbol] += 1
            neighbours[int(i)].append((int(j), np.asarray(image, dtype=int).tolist(), float(distance)))
    atom_records = []
    for index, atom in enumerate(slab):
        symbol = atom.specie.symbol
        metal = Element(symbol).is_metal
        has_metal = any(Element(other).is_metal for other in shells[index])
        role = ("oxygen_coordinated_metal" if metal and "O" in shells[index] else "metal_center" if metal
                else "oxide_oxygen" if symbol == "O" and has_metal
                else "carbon_network" if symbol == "C" else "molecular_like_or_unknown")
        record = {"index": index + 1, "element": symbol, "is_metal": metal, "role": role,
                  "geometric_neighbor_counts": dict(sorted(shells[index].items())),
                  "hydrogen_bond_acceptor": "candidate" if symbol in {"O", "N"} else "unlikely",
                  "state_confidence": "geometric_only", "oxidation_state": None}
        if symbol == "N" and sum(shells[index].values()) >= 4:
            record["hydrogen_bond_acceptor"] = "uncertain_saturated_n"
        if symbol == "H":
            parents = [(distance, j, image) for j, image, distance in neighbours[index]
                       if slab[j].specie.symbol in {"O", "N"}]
            if parents:
                _, parent, image = min(parents)
                record.update(role="polar_donor_h", donor_index=parent,
                              donor_image=image, donor_coordinate=(slab[parent].coords + np.asarray(image) @ slab.lattice.matrix).tolist())
        atom_records.append(record)
    maxima = {}
    for site in sites:
        for atom in site.get("surface_atoms", []):
            key = (site.get("side", "top"), atom["element"])
            maxima[key] = max(maxima.get(key, 0), sum(shells[atom["index"]].values()))
    summary = Counter()
    for site in sites:
        records = []
        lower_coordination = False
        for atom in site.get("surface_atoms", []):
            symbol, index = atom["element"], atom["index"]
            count = sum(shells[index].values())
            lower = count < maxima[(site.get("side", "top"), symbol)]
            lower_coordination |= lower
            records.append({**atom_records[index], "image": atom["image"],
                            "lower_coordination_than_exposed_same_element": lower})
        metal = [record for record in records if record["is_metal"]]
        kind = ("oxygen_coordinated_metal" if any("O" in record["geometric_neighbor_counts"] for record in metal)
                else "metal" if metal else "carbon_based" if any(record["element"] == "C" for record in records)
                else "nonmetal_or_polar")
        site["chemical_environment"] = {"class": kind, "centers": records,
                                        "oxidation_states": "unknown", "adsorption_strength": "unknown"}
        site["chemistry_priority"] = 2 if lower_coordination else 1
        summary[kind] += 1
    return {"version": CHEMISTRY_RULES_VERSION, "site_environment_counts": dict(summary),
            "atoms": atom_records,
            "bound_hydrogen_indices": [index + 1 for index, site in enumerate(slab)
                                       if site.specie.symbol == "H" and shells[index]],
            "method": "periodic radius-based neighbour descriptors; no electronic activity prediction",
            "neighbor_radius_scale": 1.25, "energy_based_site_exclusions": 0}
