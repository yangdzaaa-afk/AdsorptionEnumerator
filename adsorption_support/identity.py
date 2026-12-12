"""Keep declared species identity separate from a geometry carrier's defaults."""

from __future__ import annotations

from copy import deepcopy

from pymatgen.core import Molecule
from rdkit import Chem


OXYGEN_REFERENCE = "https://www.nist.gov/pml/diatomic-spectral-database/diatomic-spectral-database-3s-ground-state-molecules"
DIATOMIC_SMILES = {"co": "[C-]#[O+]", "no": "[N]=O"}
AMBIGUOUS_INPUTS = {
    "co": "请明确 CO 的含义。一氧化碳用 name:CO，甲醇用 smiles:CO。",
    "no": "请明确 NO 的含义。一氧化氮用 name:NO，羟胺用 smiles:NO。",
}
SPIN_MULTIPLICITY_PROPERTY = "AdsorptionSpinMultiplicity"


class MoleculeFileChanged(ValueError):
    """A confirmed molecular file was replaced before generation."""


def sdf_declarations(graph):
    """Read our SDF fields in the original atom order, before adding H."""
    anchors = []
    if graph.HasProp("AdsorptionAnchors"):
        try:
            anchors = [int(token) for token in graph.GetProp("AdsorptionAnchors").split()]
        except ValueError as error:
            raise ValueError("SDF 锚点应为从 1 开始的原子编号。") from error
        if len(set(anchors)) != len(anchors) or any(not 1 <= n <= graph.GetNumAtoms() for n in anchors):
            raise ValueError("SDF 锚点编号超出输入原子范围或重复。")
    spin = None
    if graph.HasProp(SPIN_MULTIPLICITY_PROPERTY):
        raw = graph.GetProp(SPIN_MULTIPLICITY_PROPERTY).strip()
        if raw:
            if not raw.isdecimal() or int(raw) < 1:
                raise ValueError("SDF 自旋多重度需要正整数。")
            spin = int(raw)
    return anchors, spin

# Only unambiguous, built-in formulas with atom counts. Never translate a
# subscript into a SMILES ring closure or guess a charge from a suffix.
FORMULA_SMILES = {
    "oh": "[OH]", "oh-": "[OH-]",
    "co2": "O=C=O", "h2o": "O", "nh3": "N", "ch4": "C",
    "o2": "O=O", "n2": "N#N", "h2": "[H][H]", "ch3": "[CH3]",
}
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def normalize_known_formula(value: str) -> str:
    if value in ("OH⁻", "OH−", "OH-"):
        return "OH-"
    if value in ("OH·", "·OH"):
        return "OH"
    plain = value.translate(_SUBSCRIPTS)
    return plain if plain.casefold() in FORMULA_SMILES else value


def parse_smiles(value: str):
    """Require a single SMILES record, not a valid prefix followed by a name."""
    # RDKit can stop at non-ASCII bytes and line breaks even with parseName off.
    if not value or not value.isascii() or any(c in value for c in "\r\n\x00"):
        return None
    # With CXSMILES enabled RDKit also ignores text after the closing pipe.
    if "|" in value and (value.count("|") != 2 or not value.rstrip().endswith("|")):
        return None
    params = Chem.SmilesParserParams()
    params.parseName = False
    return Chem.MolFromSmiles(value, params)


def with_identity(molecule, source, *, charge=None, multiplicity=None):
    source = dict(source)
    previous = source.get("identity", molecule.properties.get("electronic_state", {}))
    graph = None
    smiles = source.get("smiles")
    block = molecule.properties.get("source_molblock")
    if block:
        graph = Chem.MolFromMolBlock(block, removeHs=False)
    elif smiles:
        graph = parse_smiles(smiles)
    graph_charge = Chem.GetFormalCharge(graph) if graph is not None else None
    canonical = Chem.MolToSmiles(graph, isomericSmiles=True) if graph is not None else None
    identity = deepcopy(previous) if previous else {
        "schema_version": "molecular-identity-1.0",
        "molecular_charge": graph_charge,
        "charge_source": "explicit_molecular_graph" if graph_charge is not None else "unknown",
        "spin_multiplicity": None,
        "multiplicity_source": "unknown",
        "hydrogen_count": sum(site.specie.symbol == "H" for site in molecule),
        "hydrogen_count_source": "RDKit implicit-H completion" if smiles else "input_coordinates",
        "geometry_source": source.get("source", "unknown"),
        "graph_formal_charge": graph_charge,
        "canonical_smiles": canonical,
        "combined_system_magnetic_state": None,
    }
    if not previous and graph_charge == 0 and len(molecule) == 2:
        # Map numbers belong to the editor's atom correspondence, not the spin state.
        for atom in graph.GetAtoms():
            atom.SetAtomMapNum(0)
        unnumbered = Chem.MolToSmiles(graph, isomericSmiles=True)
    else:
        unnumbered = None
    if unnumbered in {"O=O", "[O][O]"}:
        identity.update(spin_multiplicity=3, multiplicity_source="neutral_O2_ground_state_reference",
                        multiplicity_reference=OXYGEN_REFERENCE,
                        state_defaults_version="species-states-1.0")
    if molecule.properties.get("hydrogens_added"):
        identity.update(hydrogen_count_source="RDKit implicit-H completion",
                        hydrogens_added=molecule.properties["hydrogens_added"])
    if molecule.properties.get("sdf_anchors"):
        identity["sdf_anchors"] = molecule.properties["sdf_anchors"]
    declared = molecule.properties.get("sdf_spin_multiplicity")
    if declared is not None:
        if multiplicity is not None and int(multiplicity) != declared:
            raise ValueError(f"指定多重度与 SDF 声明 {declared} 冲突，请核对吸附物文件或清空覆盖值。")
        identity.update(spin_multiplicity=declared, multiplicity_source=SPIN_MULTIPLICITY_PROPERTY)
    if charge is not None:
        identity.update(molecular_charge=int(charge), charge_source="user")
        if charge and identity["multiplicity_source"] == "neutral_O2_ground_state_reference":
            identity.update(spin_multiplicity=None, multiplicity_source="unknown")
    if multiplicity is not None and declared is None:
        identity.update(spin_multiplicity=int(multiplicity), multiplicity_source="user")
    if identity["multiplicity_source"] != "neutral_O2_ground_state_reference":
        identity.pop("multiplicity_reference", None)
    physical_charge, physical_spin = identity["molecular_charge"], identity["spin_multiplicity"]
    carrier_charge = molecule.charge if physical_charge is None else physical_charge
    # Pymatgen requires numerical carrier state fields; None in identity
    # remains unknown and is never replaced by the library's even/odd default.
    properties = deepcopy(molecule.properties)
    identity["graph_charge_differs_from_requested_state"] = (
        graph_charge is not None and physical_charge is not None and graph_charge != physical_charge)
    properties["electronic_state"] = identity
    try:
        result = Molecule(molecule.species, molecule.cart_coords, charge=carrier_charge,
                          spin_multiplicity=physical_spin, site_properties=molecule.site_properties,
                          properties=properties)
    except ValueError as error:
        raise ValueError(f"分子电荷与多重度不相容：{error}") from error
    identity["geometry_carrier_charge"] = result.charge
    identity["geometry_carrier_multiplicity"] = result.spin_multiplicity
    source["identity"] = identity
    return result, source


def identity_text(molecule, source, molecular_formula):
    data = source["identity"]
    def display(value):
        return "未知" if value is None else str(value)
    anchors = f"；SDF 锚点={data['sdf_anchors']}" if data.get("sdf_anchors") else ""
    warning = "。用户指定的电荷与分子图形式电荷不同，请核对电子态。" if data.get("graph_charge_differs_from_requested_state") else ""
    return (f"分子身份：分子式={molecular_formula}；SMILES={data.get('canonical_smiles') or '未知'}；"
            f"电荷={display(data['molecular_charge'])}；多重度={display(data['spin_multiplicity'])}；"
            f"H数={data['hydrogen_count']}；来源={data.get('geometry_source', 'unknown')}{anchors}{warning}")
