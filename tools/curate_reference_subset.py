"""Curate a frozen, attributed CatBench subset from local dataset JSON files.

No network, optimization, or AdsorptionEnumerator pose-generation code is used.
SMILES declarations below are fixed before evaluating the generator. Template
bonds are matched to the deposited gas geometry to retain original atom ids.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

from ase.io import read
from ase.data import covalent_radii
from ase.geometry import find_mic
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds


FILES = {"FG_dataset_adsorption.json": "f6fe723f152036c6d83478f324c3a02ccc11bdca047817488fe3432e10a518c3",
         "ComerGeneralized2024_adsorption.json": "06036d2e27c082c40bc63d5f8d633c1f206eb1e94b36380751f8afe09364583f"}
MOLECULES = {"group2_{}_2612": ("CCO", "alcohol"), "group3N_{}_15N1": ("CN", "amine"),
             "group2_{}_1211": ("C=O", "carbonyl"), "group4_{}_2421": ("CC(=O)O", "acid"),
             "aromatics_{}_55N1": ("c1ccncc1", "heteroaromatic"),
             "aromatics_{}_6601": ("c1ccccc1", "aromatic"),
             "group2_{}_2401": ("C=C", "alkene"), "group2_{}_3801": ("CCC", "alkane")}


def atoms(row):
    return read(io.StringIO(row["atoms_json"]), format="json")


def _graph_for(smiles, gas):
    template = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if Counter(atom.GetSymbol() for atom in template.GetAtoms()) != Counter(gas.get_chemical_symbols()):
        raise ValueError("declared SMILES composition differs from deposited molecule")
    if len(gas) == 1:
        graph = Chem.Mol(template)
        conformer = Chem.Conformer(1)
        conformer.SetAtomPosition(0, gas.positions[0])
        graph.AddConformer(conformer)
        return graph
    # Unwrap finite molecules with periodic minimum-image bond vectors, using
    # no placement functions from the generator under test.
    positions = gas.positions.copy()
    delta = positions[None, :, :] - positions[:, None, :]
    vectors, distances = find_mic(delta.reshape(-1, 3), gas.cell, pbc=(True, True, False))
    vectors, distances = vectors.reshape(delta.shape), distances.reshape(len(gas), len(gas))
    radii = covalent_radii[gas.numbers]
    adjacency = (distances > 1e-6) & (distances < 1.25 * (radii[:, None] + radii[None, :]))
    seen, queue = {0}, [0]
    while queue:
        index = queue.pop()
        for other in np.flatnonzero(adjacency[index]):
            if int(other) not in seen:
                positions[other] = positions[index] + vectors[index, other]
                seen.add(int(other))
                queue.append(int(other))
    if len(seen) != len(gas):
        raise ValueError("deposited reference is disconnected under frozen connectivity criterion")
    gas.positions = positions
    if len(gas) == 2 and [atom.GetSymbol() for atom in template.GetAtoms()] == gas.get_chemical_symbols():
        graph = Chem.Mol(template)
        conformer = Chem.Conformer(2)
        for index, position in enumerate(positions):
            conformer.SetAtomPosition(index, position)
        graph.AddConformer(conformer)
        return graph
    xyz = f"{len(gas)}\nsource geometry\n" + "\n".join(
        f"{symbol} {position[0]:.10f} {position[1]:.10f} {position[2]:.10f}"
        for symbol, position in zip(gas.get_chemical_symbols(), gas.positions, strict=True))
    graph = Chem.MolFromXYZBlock(xyz)
    rdDetermineBonds.DetermineConnectivity(graph)
    graph = AllChem.AssignBondOrdersFromTemplate(template, graph)
    if Chem.MolToSmiles(Chem.RemoveHs(graph)) != Chem.MolToSmiles(Chem.RemoveHs(template)):
        raise ValueError("deposited graph differs from frozen SMILES declaration")
    return graph


def curate(source, destination):
    datasets = {}
    for name, expected in FILES.items():
        raw = (source / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"source digest mismatch: {name}")
        datasets[name] = json.loads(raw)
    selections = []
    for pattern, (smiles, family) in MOLECULES.items():
        for metal in ("cu", "pt"):
            selections.append(("FG_dataset_adsorption.json", pattern.format(metal), smiles, family,
                               "development" if metal == "cu" else "holdout"))
    for material in ("Co8O16", "Ni8O16", "O16Ti8", "O16Zn8"):
        for product, smiles, subtraction in (("O", "[O]", "H2(g)"), ("OH", "[OH]", "0.5H2(g)")):
            key = f"{material}_H2O(g) - {subtraction} + * -> {product}*"
            selections.append(("ComerGeneralized2024_adsorption.json", key, smiles, "oxide_fragment",
                               "development" if material in {"Co8O16", "Ni8O16"} else "holdout"))
    cases = []
    for filename, key, smiles, family, split in selections:
        row = datasets[filename][key]
        raw = row["raw"]
        clean = atoms(raw["star"])
        deposited = atoms(next(value for name, value in raw.items()
                               if name.endswith("star") and name != "star" and value["stoi"] > 0))
        indices = row["adsorbate_indices"]
        molecule = deposited[indices]
        substrate = deposited[[index for index in range(len(deposited)) if index not in indices]]
        if len(substrate) != len(clean):
            raise ValueError(f"substrate mapping size differs: {key}")
        gas_rows = [value for name, value in raw.items() if name.endswith("gas")]
        gas = atoms(gas_rows[0]) if filename.startswith("FG") else molecule
        try:
            _graph_for(smiles, gas)
        except ValueError as error:
            raise ValueError(f"gas graph validation failed for {key}: {error}") from error
        # Some deposits reorder C/H atoms between isolated and adsorbed rows.
        # Independently match the same frozen template in each geometry.
        graph = _graph_for(smiles, molecule)
        cases.append({"id": key, "source_file": filename, "source_entry": key,
                      "source_atoms_sha256": hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest(),
                      "split": split, "family": family, "declared_smiles": smiles,
                      "reference_kind": "deposited_DFT_geometry_not_reoptimized_here",
                      "surface_geometry": "substrate_from_adsorbed_reference",
                      "lattice": deposited.cell.array.tolist(),
                      "substrate_symbols": substrate.get_chemical_symbols(), "substrate_coords": substrate.positions.tolist(),
                      "molecular_symbols": molecule.get_chemical_symbols(), "reference_coords": molecule.positions.tolist(),
                      "gas_graph_molblock": Chem.MolToMolBlock(graph),
                      "graph_basis": "frozen_SMILES_template_independently_matched_to_gas_and_adsorbed_connectivity",
                      "deposited_adsorption_energy_eV": row["ref_ads_eng"]})
    result = {"schema": "adsorption-independent-reference-1", "source_doi": "10.5281/zenodo.17157086",
              "source_url": "https://zenodo.org/records/17157086", "license": "CC-BY-4.0",
              "attribution": "Jinuk Moon, Kiheon Sung, Jeong Woo Han; CatBench Benchmark Dataset Collection (2025)",
              "source_sha256": FILES, "selection": "24 frozen entries; 12 Cu/Co/Ni development, 12 Pt/Ti/Zn holdout; no energy selection",
              "cases": cases}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local directory holding the two frozen source datasets")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print("Curated entries:", curate(args.source, args.destination))
