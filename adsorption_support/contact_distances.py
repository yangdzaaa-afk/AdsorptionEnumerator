"""Versioned initial contact priors, not predicted equilibrium bond lengths."""

import math

from ase.data import atomic_numbers, covalent_radii, vdw_radii


VERSION = "contact-distance-2.1"
LEGACY_VERSION = "contact-distance-1.0"
POLICIES = {"auto": "自动识别接触机制", "legacy": "旧版共价半径策略"}
BASIS_LABELS = {"covalent_sum": "共价半径和", "vdw_sum": "范德华半径和",
                "hydrogen_bond_H_acceptor": "氢···受体距离先验", "explicit_target": "显式指定距离",
                "legacy_weak_fallback": "范德华数据缺失，回退旧弱接触先验",
                "legacy_weak_covalent_sum": "旧弱接触共价半径先验"}


def resolve_distance_policy(values=None, *, historical=False):
    """Share missing-field semantics across inputs, replay and old records.

    Ordinary partial new inputs use auto unless they explicitly carry legacy
    distance scales. History loaders mark their context instead of borrowing
    whichever policy happens to be active in a different task.
    """
    values = dict(values or {})
    values.update(values.pop("options", {}) or {})
    if "distance_policy" in values:
        policy = values["distance_policy"]
        if isinstance(policy, str):
            policy = {label: key for key, label in POLICIES.items()}.get(policy.strip(), policy.strip())
        if not isinstance(policy, str) or policy not in POLICIES:
            raise ValueError("distance_policy 必须为 auto 或 legacy。")
        return policy
    return "legacy" if historical or "distance_scales" in values else "auto"


def prior_text(prior):
    return BASIS_LABELS.get(prior.get("basis"), "距离来源未记录") + f"（{prior.get('version', '未知版本')}）"


def _positive(value, label):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} 必须为有限正数。")
    return value


def _radius(symbol, table):
    number = atomic_numbers.get(str(symbol), 0)
    if not number or number >= len(table):
        raise ValueError(f"没有元素 {symbol} 的有效半径。")
    return _positive(table[number], f"{symbol} 半径")


def distance_prior(symbol, atom, site, scale, *, weak=False, interaction="chemical",
                   policy="auto", molecular=None, surface=None):
    """Return an atom-pair target plus all inputs needed to explain it.

    User scale retains its multiplicative meaning. A surface's neighbour count
    never shortens a bond; bridge/hollow heights are solved by the caller.
    """
    if policy not in POLICIES:
        raise ValueError("distance_policy 必须为 auto 或 legacy。")
    scale = _positive(scale, "距离倍率")
    molecular, surface = molecular or {}, surface or {}
    roles = list(molecular.get("roles", []))
    override = atom.get("target_distance", site.get("target_distance"))
    if policy == "legacy" and interaction == "surface_hydrogen_bond":
        override = None  # The historical reverse-H-bond path had no override.
    hydrogen_bond = interaction in {"hydrogen_bond", "surface_hydrogen_bond"}
    weak = weak or interaction in {"weak_face", "weak_atomic_contact", "free"}
    environment_nonbonded = (
        policy == "auto" and interaction == "chemical" and not weak
        and molecular.get("trusted") is True and symbol in {"N", "O"}
        and molecular.get("formal_charge") == 0 and molecular.get("radical_electrons") == 0
        and bool(set(roles) & {"nitrogen_donor_candidate", "oxygen_donor_candidate"})
        and surface.get("role") in {"oxide_oxygen", "carbon_network"}
    )
    weak = weak or environment_nonbonded
    fallback, radii, legacy_weak_base = None, None, None
    if override is not None:
        base, basis = _positive(override, "显式目标距离"), "explicit_target"
        # Keep historical weak-override behaviour only in the old policy.
        if policy == "legacy" and weak and not hydrogen_bond:
            legacy_weak_base = base
            base *= 1.45
    elif hydrogen_bond:
        base, basis = 1.9, "hydrogen_bond_H_acceptor"
    else:
        covalent = [_radius(symbol, covalent_radii), _radius(atom["element"], covalent_radii)]
        base, basis, radii = sum(covalent), "covalent_sum", covalent
        if weak:
            if policy == "auto":
                numbers = [atomic_numbers[str(symbol)], atomic_numbers[str(atom["element"])]]
                missing = any(n >= len(vdw_radii) or math.isnan(float(vdw_radii[n])) for n in numbers)
                if missing:
                    legacy_weak_base = sum(covalent)
                    base, basis, radii = sum(covalent) * 1.45, "legacy_weak_fallback", covalent
                    fallback = "missing_vdw_radius_use_1.45_covalent_sum"
                else:
                    radii = [_radius(symbol, vdw_radii), _radius(atom["element"], vdw_radii)]
                    base, basis = sum(radii), "vdw_sum"
            else:
                legacy_weak_base = base
                base, basis = base * 1.45, "legacy_weak_covalent_sum"
    target = _positive(base * scale if legacy_weak_base is None else legacy_weak_base * scale * 1.45,
                       "接触目标距离")
    interval = ([1.6 * scale, 2.2 * scale] if hydrogen_bond and (override is None or policy == "legacy")
                else [.8 * target, 1.2 * target])
    return {"version": VERSION if policy == "auto" else LEGACY_VERSION,
            "policy": policy, "basis": basis, "base_distance": float(base),
            "target_distance": target, "interval": interval, "scale": scale,
            "elements": [str(symbol), str(atom["element"])], "radii_angstrom": radii,
            "interaction": interaction, "molecular_roles": roles,
            "contact_class": "hydrogen_bond" if hydrogen_bond else "weak" if weak else "chemical",
            "surface_role": surface.get("role", "unknown"), "site_type": site.get("site_type", "unknown"),
            "environment_nonbonded": environment_nonbonded, "fallback_reason": fallback,
            "meaning": "initial_atom_pair_prior_not_equilibrium_distance"}


def policy_metadata(policy):
    if policy not in POLICIES:
        raise ValueError("distance_policy 必须为 auto 或 legacy。")
    return {"policy": policy, "label": POLICIES[policy],
            "version": VERSION if policy == "auto" else LEGACY_VERSION,
            "covalent_source": "ase.data.covalent_radii",
            "weak_source": "ase.data.vdw_radii; missing pair falls back to 1.45*covalent_sum"
                           if policy == "auto" else "1.45*covalent_sum",
            "hydrogen_bond_meaning": "H_to_acceptor_not_donor_heavy_atom_to_acceptor",
            "site_geometry": "solve_real_endpoint_distances_no_coordination_length_factor",
            "equilibrium_distance_predicted": False}
