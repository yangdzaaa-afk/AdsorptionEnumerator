"""Deterministic RDKit conformer sampling for an isolated adsorbate.

Energies are molecular force-field energies in kcal/mol, not adsorption
energies. Local reference coordinates are preserved by default. Optional
resampling requires a supplied or inferable molecular graph. Force-field
energies annotate sampling and do not prune conformers by default.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math

import numpy as np
from pymatgen.core import Molecule
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds, rdMolAlign
from .geometry import SamplingOptions


_MAX_RMSD_MATCHES = 10000
FORCE_FIELD_POLICY = "molecular-force-field-qualification-2"


def force_field_qualification(graph, molecule=None):
    """Separate electronic eligibility from parameter availability and convergence."""
    state = molecule.properties.get("electronic_state", {}) if molecule is not None else {}
    charges = [a.GetFormalCharge() for a in graph.GetAtoms()] if graph is not None else []
    radicals = sum(a.GetNumRadicalElectrons() for a in graph.GetAtoms()) if graph is not None else None
    charge = float(molecule.charge) if molecule is not None else sum(charges)
    spin = molecule.spin_multiplicity if molecule is not None else None
    reasons = []
    if graph is None:
        reasons.append("molecular_graph_unknown")
    if any(charges) or charge != 0 or state.get("molecular_charge") not in (None, 0):
        reasons.append("charged_species_unqualified")
    if radicals or spin not in (None, 1) or state.get("spin_multiplicity") not in (None, 1):
        reasons.append("open_shell_species_unqualified")
    if state.get("graph_charge_differs_from_requested_state"):
        reasons.append("graph_and_electronic_state_disagree")
    return {"version": FORCE_FIELD_POLICY, "electronic_eligible": not reasons,
            "molecular_charge": charge, "spin_multiplicity": spin,
            "graph_formal_charge": sum(charges), "charged_atom_count": sum(bool(c) for c in charges),
            "radical_electrons": radicals, "reasons": reasons,
            "scope": "conservative_neutral_closed_shell_gate;not_interface_force_field_validation"}


def _copy_with_properties(molecule: Molecule, **updates) -> Molecule:
    properties = deepcopy(molecule.properties)
    properties.update(updates)
    return Molecule(molecule.species, molecule.cart_coords, charge=molecule.charge,
                    spin_multiplicity=molecule.spin_multiplicity,
                    site_properties=molecule.site_properties, properties=properties)


def _one_geometry(molecule: Molecule, metadata: dict, reason: str):
    if metadata.get("reference_geometry_requested") and metadata.get("source") in {
        "local_coordinates", "local_molblock"
    }:
        metadata["reference_geometry_preserved"] = True
    metadata.update(
        status="single_conformer",
        reason=reason,
        generated_count=metadata.get("generated_count", 0),
        kept_count=1,
        force_field=None,
        optimization_summary={"not_performed": 1},
        energies_kcal_mol=[None],
        conformers=[
            {
                "conformer_id": 0,
                "energy_kcal_mol": None,
                "force_field": None,
                "optimization_status": "not_performed",
                "energy_comparable": False,
                "kept": True,
            }
        ],
    )
    return [
        _copy_with_properties(
            molecule,
            conformer_id=0,
            energy_kcal_mol=None,
            force_field=None,
            optimization_status="not_performed",
        )
    ], metadata


def _from_coordinates(molecule: Molecule):
    """Infer a graph without adding atoms or inventing a fallback graph."""
    charge = float(molecule.charge)
    if not charge.is_integer():
        raise ValueError("RDKit bond-order inference requires an integer molecular charge")
    editable = Chem.RWMol()
    for site in molecule:
        atom = Chem.Atom(site.specie.symbol)
        atom.SetNoImplicit(True)
        editable.AddAtom(atom)
    graph = editable.GetMol()
    coordinates = Chem.Conformer(len(molecule))
    for index, xyz in enumerate(molecule.cart_coords):
        coordinates.SetAtomPosition(index, tuple(float(v) for v in xyz))
    coordinates.Set3D(True)
    graph.AddConformer(coordinates)
    rdDetermineBonds.DetermineConnectivity(graph, charge=int(charge))
    if len(Chem.GetMolFrags(graph)) != 1:
        raise ValueError("multiple disconnected fragments; select a single intermediate")
    rdDetermineBonds.DetermineBondOrders(
        graph, charge=int(charge), embedChiral=True, maxIterations=10000
    )
    Chem.SanitizeMol(graph)
    Chem.AssignStereochemistryFrom3D(graph)
    return graph


def _from_molblock(molecule: Molecule, molblock: str):
    """Use an explicit local graph without reordering atoms or adding H."""
    if not isinstance(molblock, str):
        raise ValueError("source_molblock must contain a MOL block string")
    graph = Chem.MolFromMolBlock(molblock, removeHs=False, sanitize=True, strictParsing=True)
    if graph is None:
        raise ValueError("source_molblock cannot be parsed; explicit local graph is invalid")
    if len(Chem.GetMolFrags(graph)) != 1:
        raise ValueError("multiple disconnected fragments; select a single intermediate")
    if graph.GetNumAtoms() != len(molecule):
        raise ValueError("local graph atom count does not match input molecule")
    if [atom.GetSymbol() for atom in graph.GetAtoms()] != [
        site.specie.symbol for site in molecule
    ]:
        raise ValueError("local graph atom order does not match input molecule")
    if not _graph_charge_matches(molecule, Chem.GetFormalCharge(graph)):
        raise ValueError("local graph formal charge does not match input molecule charge")
    return graph


def _graph_charge_matches(molecule, graph_charge):
    state = molecule.properties.get("electronic_state", {})
    return (graph_charge == molecule.charge or (
        state.get("charge_source") == "user"
        and state.get("graph_formal_charge") == graph_charge))


def _force_field(graph):
    """Choose one comparable force field for every conformer."""
    if AllChem.MMFFHasAllMoleculeParams(graph):
        properties = AllChem.MMFFGetMoleculeProperties(graph, mmffVariant="MMFF94")
        if properties is not None:
            return "MMFF94", properties
    if AllChem.UFFHasAllMoleculeParams(graph):
        return "UFF", None
    return None, None


def _recognized_reference(molecule: Molecule, graph):
    """Use only the explicitly recognized ASE G2 CO2 entry, in graph order.

    This is a provenance-tagged input geometry, not a universal assertion
    about force-field validity or an interface's equilibrium structure.
    """
    if Chem.MolToSmiles(graph, isomericSmiles=True) != "O=C=O":
        return None
    from ase.build import molecule as ase_molecule

    reference = ase_molecule("CO2")
    symbols = reference.get_chemical_symbols()
    remaining = list(range(len(symbols)))
    mapping = []
    for atom in graph.GetAtoms():
        # The only repeated element is the two symmetry-equivalent terminal
        # oxygens in this one recognized graph. No general graph mapping is
        # inferred from element counts here.
        index = next(index for index in remaining if symbols[index] == atom.GetSymbol())
        remaining.remove(index)
        mapping.append(index)
    coords = reference.get_positions()[mapping]
    properties = deepcopy(molecule.properties)
    properties["reference_geometry"] = {"source": "ASE G2", "entry": "CO2",
                                        "canonical_smiles": "O=C=O"}
    result = Molecule([atom.GetSymbol() for atom in graph.GetAtoms()], coords,
                      charge=molecule.charge, spin_multiplicity=molecule.spin_multiplicity,
                      properties=properties)
    graph.RemoveAllConformers()
    conformer = Chem.Conformer(len(result))
    conformer.Set3D(True)
    for index, xyz in enumerate(coords):
        conformer.SetAtomPosition(index, tuple(float(value) for value in xyz))
    graph.AddConformer(conformer)
    return result


def _optimize(graph, conformer_id, force_field, properties):
    result = {
        "conformer_id": int(conformer_id),
        "energy_kcal_mol": None,
        "force_field": force_field,
        "optimization_status": "unsupported" if force_field is None else "failed",
        "kept": False,
    }
    if force_field is None:
        return result
    try:
        if force_field == "MMFF94":
            field = AllChem.MMFFGetMoleculeForceField(
                graph, properties, confId=int(conformer_id)
            )
        else:
            field = AllChem.UFFGetMoleculeForceField(graph, confId=int(conformer_id))
        if field is None:
            result["error"] = "RDKit could not construct the force field"
            return result
        code = int(field.Minimize(maxIts=1000))
        energy = float(field.CalcEnergy())
        result["optimization_status"] = "converged" if code == 0 else "not_converged"
        result["optimizer_return_code"] = code
        if math.isfinite(energy):
            result["energy_kcal_mol"] = energy
        else:
            result["optimization_status"] = "failed"
            result["error"] = "force-field energy is not finite"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _reference_ensemble(reference, metadata, count, *, seed, optimize, rmsd_threshold, energy_window, rmsd_atoms, prune_energy):
    """Retain exact input atoms first, then sample its graph in the same order."""
    if count == 1:
        return [reference], metadata
    samples, sampled = build_conformers(reference, None, count=count-1, seed=seed, optimize=optimize,
        rmsd_threshold=rmsd_threshold, energy_window=energy_window, rmsd_atoms=rmsd_atoms,
        prune_energy=prune_energy, reference_policy="resample")
    target = _from_molblock(reference, reference.properties["source_molblock"])
    target.RemoveAllConformers()
    coordinates = Chem.Conformer(len(reference))
    for i, point in enumerate(reference.cart_coords):
        coordinates.SetAtomPosition(i, point)
    target.AddConformer(coordinates)
    comparison = Chem.RemoveHs(target) if rmsd_atoms == "heavy" and any(a.GetAtomicNum() > 1 for a in target.GetAtoms()) else target
    output, audit = [reference], []
    for sample in samples:
        probe = Chem.Mol(target)
        for i, point in enumerate(sample.cart_coords):
            probe.GetConformer().SetAtomPosition(i, point)
        if rmsd_atoms == "heavy" and len(comparison.GetAtoms()) != len(probe.GetAtoms()):
            probe = Chem.RemoveHs(probe)
        distance = rdMolAlign.GetBestRMS(probe, comparison, maxMatches=_MAX_RMSD_MATCHES, numThreads=1)
        if distance < rmsd_threshold:
            audit.append({"sampled_id": sample.properties["conformer_id"], "reason": "reference_equivalent", "rmsd_A": float(distance)})
            continue
        # The graph and atom order of every extra are inherited from input.
        sample.properties.update(conformer_id=len(output), conformer_source="reference_graph_ensemble")
        sample.properties.pop("reference_geometry", None)
        output.append(sample)
    metadata.update(method="reference_plus_ETKDGv3", status="sampled", kept_count=len(output),
        reason="exact reference retained; finite graph-mapped ETKDG ensemble sampled and compared with reference",
        force_field=sampled.get("force_field"),
        optimization_summary=dict(Counter(m.properties.get("optimization_status", "unknown") for m in output)),
        generated_count=sampled["generated_count"], reference_geometry_preserved=True,
        energies_kcal_mol=[m.properties.get("energy_kcal_mol") for m in output],
        ensemble_sampling=sampled, reference_equivalence_rejections=audit,
        conformers=[{"conformer_id": m.properties["conformer_id"], "optimization_status": m.properties.get("optimization_status"),
                     "energy_kcal_mol": m.properties.get("energy_kcal_mol"), "kept": True} for m in output],
        coverage_scope="finite_ETKDG_samples;reference_first;not_exhaustive_internal_space")
    return output, metadata


def conformer_allocation(graph, cap):
    """A bounded sampling heuristic, not a claim of conformational coverage."""
    from .flexible import molecular_freedoms
    freedoms = molecular_freedoms(graph)
    rotors, flexible_rings = freedoms["conventional_rotatable_bonds"], len(freedoms["flexible_rings"])
    target = 1 if not rotors and not flexible_rings else min(64, max(12, rotors * 8 + flexible_rings * 12))
    return {"version": "flexibility-budget-1", "cap": cap, "allocated": min(cap, target),
            "rotatable_bonds": rotors, "flexible_rings": flexible_rings,
            "molecular_freedoms": freedoms,
            "coverage_claim": "unmeasured", "reason": "bounded graph-flexibility heuristic;surface_freedoms_independent"}


def build_conformers(
    molecule: Molecule,
    smiles: str | None,
    count: int = SamplingOptions.conformers,
    seed: int = 61453,
    optimize: bool = True,
    rmsd_threshold: float = SamplingOptions.conformer_rmsd,
    energy_window: float | None = SamplingOptions.energy_window,
    rmsd_atoms: str = "all",
    prune_energy: bool = SamplingOptions.energy_prune,
    reference_policy: str = SamplingOptions.conformer_policy,
) -> tuple[list[Molecule], dict]:
    """Generate, optionally optimize, and deduplicate molecular conformers.

    ``smiles`` establishes the graph and explicitly specified stereochemistry.
    Explicit hydrogens are included. For local geometries (``smiles=None``),
    a ``source_molblock`` property provides an explicit graph in input atom
    order; only when absent is a graph inferred from coordinates. No hydrogen
    is added to local inputs. Local reference coordinates are preserved unless
    ``reference_policy='resample'``; graph provenance and bonds are still recorded.
    RMSD uses all atoms by default, or heavy atoms
    with ``rmsd_atoms='heavy'`` (all atoms for an H-only species), with symmetry
    and rigid alignment. Symmetry search is bounded and is not claimed to be
    exhaustive. With explicit ``prune_energy=True``, the energy window is
    applied only to converged minima;
    if none converge, no energy-window claim is made and all usable geometries
    remain candidates. Per-conformer optimizer outcomes are retained in the
    metadata, including rejected geometries.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    if not isinstance(reference_policy, str) or reference_policy not in {"auto_ensemble", "reference_only", "reference_ensemble", "resample"}:
        raise ValueError("unknown conformer reference policy")
    preserve_reference = reference_policy != "resample"
    if not isinstance(seed, int) or not 0 <= seed <= 2147483647:
        raise ValueError("seed must be an integer from 0 to 2147483647")
    if not math.isfinite(rmsd_threshold) or rmsd_threshold < 0:
        raise ValueError("rmsd_threshold must be finite and nonnegative")
    if energy_window is not None and (
        not math.isfinite(energy_window) or energy_window < 0
    ):
        raise ValueError("energy_window must be None or finite and nonnegative")
    if rmsd_atoms not in ("all", "heavy"):
        raise ValueError("rmsd_atoms must be 'all' or 'heavy'")
    if len(molecule) == 0 or not np.isfinite(molecule.cart_coords).all():
        raise ValueError("molecule must contain atoms with finite coordinates")

    metadata = {
        "input_atom_count": len(molecule),
        "reference_policy": reference_policy,
        "reference_policy_version": "reference-ensemble-2",
        "requested_count": count,
        "input_count": 1,
        "generated_count": 0,
        "kept_count": 0,
        "seed": seed,
        "method": "ETKDGv3",
        "rmsd_threshold_angstrom": float(rmsd_threshold),
        "rmsd_atoms": "all_atoms" if rmsd_atoms == "all" else "heavy_atoms",
        "rmsd_symmetry_aware": True,
        "rmsd_max_matches": _MAX_RMSD_MATCHES,
        "rmsd_mapping_exhaustive": False,
        "rmsd_mapping_note": (
            f"Symmetry mapping search is bounded to {_MAX_RMSD_MATCHES} matches; "
            "exhaustive symmetry matching is not guaranteed."
        ),
        "energy_window_kcal_mol": energy_window,
        "energy_window_applied": False,
        "energy_pruning_requested": bool(prune_energy),
        "reference_geometry_requested": bool(preserve_reference),
        "reference_geometry_preserved": False,
        "optimization_requested": bool(optimize),
        "source": "smiles" if smiles else "local_coordinates",
        "reference_source": deepcopy(molecule.properties.get("reference_geometry")),
    }
    reference_marker = molecule.properties.get("reference_geometry")
    if molecule.properties.get("source_molblock") is not None and (not smiles or reference_marker):
        graph = _from_molblock(molecule, molecule.properties["source_molblock"])
        metadata.update(graph_status="provided_by_local_file", source="local_molblock")
    elif smiles:
        graph = Chem.MolFromSmiles(smiles)
        if graph is None:
            raise ValueError("invalid SMILES; cannot sample molecular conformers")
        if len(Chem.GetMolFrags(graph)) != 1:
            raise ValueError("multiple disconnected fragments; select a single intermediate")
        graph = Chem.AddHs(graph)
        if Counter(a.GetSymbol() for a in graph.GetAtoms()) != Counter(
            site.specie.symbol for site in molecule
        ):
            raise ValueError("SMILES including hydrogens does not match input molecule composition")
        if not _graph_charge_matches(molecule, Chem.GetFormalCharge(graph)):
            raise ValueError("SMILES formal charge does not match input molecule charge")
        metadata["graph_status"] = "provided_by_smiles"
    else:
        if len(molecule) == 1:
            metadata.update(graph_status="not_required", method="input_geometry")
            return _one_geometry(molecule, metadata, "single atom has no internal conformers")
        try:
            graph = _from_coordinates(molecule)
            metadata["graph_status"] = "inferred_from_coordinates"
        except ValueError as error:
            metadata.update(graph_status="inference_failed", graph_confidence="low",
                            method="input_geometry")
            return _one_geometry(molecule, metadata, f"bond inference failed: {error}")
        except Exception as error:
            metadata.update(graph_status="inference_failed", method="input_geometry")
            return _one_geometry(
                molecule, metadata, f"bond inference failed: {type(error).__name__}: {error}"
            )

    from .flexible import molecular_freedoms
    freedoms = molecular_freedoms(graph)
    qualification = force_field_qualification(graph, molecule)
    metadata.update(force_field_qualification=qualification, molecular_freedoms=freedoms,
                    energy_ranking_policy="qualified_converged_first-2")
    if not qualification["electronic_eligible"] and optimize:
        optimize = False
        metadata["optimization_skip_reason"] = "charged_or_open_shell_force_field_unqualified"
    if reference_policy == "auto_ensemble":
        allocation = conformer_allocation(graph, count)
        count = allocation["allocated"]
        metadata["budget_allocation"] = allocation
        reference_policy = "reference_ensemble"
    recognized_reference = None
    if preserve_reference and smiles and not reference_marker:
        recognized_reference = _recognized_reference(molecule, graph)
        if recognized_reference is not None:
            molecule = recognized_reference
            reference_marker = molecule.properties["reference_geometry"]
            metadata["reference_source"] = deepcopy(reference_marker)
    metadata["canonical_smiles"] = Chem.MolToSmiles(graph, isomericSmiles=True)
    bonds = [
        {"i": bond.GetBeginAtomIdx(), "j": bond.GetEndAtomIdx(),
         "order": bond.GetBondTypeAsDouble()}
        for bond in graph.GetBonds()
    ]
    if preserve_reference and (not smiles or reference_marker or reference_policy in {"reference_only", "reference_ensemble"}):
        if [atom.GetSymbol() for atom in graph.GetAtoms()] != [site.specie.symbol for site in molecule]:
            raise ValueError("reference coordinates and molecular graph require an explicit consistent atom mapping")
        # A graph built from SMILES may have no conformer. Serialize the actual
        # retained geometry, rather than RDKit's implicit 2D depiction.
        graph.RemoveAllConformers()
        reference_coordinates = Chem.Conformer(len(molecule))
        for index, point in enumerate(molecule.cart_coords):
            reference_coordinates.SetAtomPosition(index, point)
        graph.AddConformer(reference_coordinates)
        reference = _copy_with_properties(
            molecule, molecular_bonds=bonds,
            molecular_freedoms=freedoms, force_field_qualification=qualification,
            energy_comparable=False,
            canonical_smiles=metadata["canonical_smiles"],
            graph_source=metadata["graph_status"],
            graph_confidence="inferred" if metadata["graph_status"] == "inferred_from_coordinates" else "provided",
            source_molblock=Chem.MolToMolBlock(graph),
        )
        metadata.update(method="ASE_G2" if recognized_reference is not None else "reference_geometry",
                        reference_geometry_preserved=True)
        output, metadata = _one_geometry(
            reference, metadata, "local reference coordinates preserved without optimization or reembedding"
        )
        metadata["optimization_summary"] = {"reference_preserved": 1}
        metadata["conformers"][0]["optimization_status"] = "reference_preserved"
        output[0].properties["optimization_status"] = "reference_preserved"
        if reference_policy == "reference_ensemble":
            return _reference_ensemble(output[0], metadata, count, seed=seed, optimize=optimize,
                rmsd_threshold=rmsd_threshold, energy_window=energy_window, rmsd_atoms=rmsd_atoms, prune_energy=prune_energy)
        return output, metadata
    if graph.GetNumAtoms() == 1:
        metadata["method"] = "input_geometry"
        return _one_geometry(
            _copy_with_properties(molecule, source_molblock=Chem.MolToMolBlock(graph),
                                  molecular_bonds=bonds, graph_source=metadata["graph_status"]),
            metadata, "single atom has no internal conformers"
        )
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed
    parameters.numThreads = 1
    parameters.enforceChirality = True
    parameters.pruneRmsThresh = -1.0
    parameters.clearConfs = True
    ids = list(AllChem.EmbedMultipleConfs(graph, numConfs=count, params=parameters))
    metadata["embedding_retry"] = False
    if not ids:
        parameters.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(graph, numConfs=count, params=parameters))
        metadata["embedding_retry"] = True
    if not ids:
        metadata["method"] = "input_geometry"
        return _one_geometry(molecule, metadata, "ETKDGv3 embedding failed; retained input geometry")

    metadata["generated_count"] = len(ids)
    force_field, field_properties = _force_field(graph) if optimize else (None, None)
    records = []
    for conformer_id in ids:
        if optimize:
            records.append(_optimize(graph, conformer_id, force_field, field_properties))
        else:
            records.append(
                {
                    "conformer_id": int(conformer_id),
                    "energy_kcal_mol": None,
                    "force_field": None,
                    "optimization_status": "not_requested",
                    "kept": False,
                }
            )

    for record in records:
        record["energy_comparable"] = bool(qualification["electronic_eligible"] and
            record["optimization_status"] == "converged" and record["energy_kcal_mol"] is not None
            and math.isfinite(record["energy_kcal_mol"]))
    metadata["force_field_qualification"]["parameters_available"] = force_field is not None if optimize else None
    converged = [r for r in records if r["energy_comparable"]]
    if converged and energy_window is not None:
        lowest = min(r["energy_kcal_mol"] for r in converged)
        metadata["minimum_energy_kcal_mol"] = lowest
        for record in records:
            if record["optimization_status"] == "converged":
                record["relative_energy_kcal_mol"] = record["energy_kcal_mol"] - lowest
                record["outside_energy_window"] = record["energy_kcal_mol"] > lowest + energy_window
    if prune_energy and converged and energy_window is not None:
        candidates = []
        for record in records:
            if record["energy_comparable"] and record["energy_kcal_mol"] > lowest + energy_window:
                record["rejection_reason"] = "outside_energy_window"
            else:
                candidates.append(record)
        metadata.update(energy_window_applied=True, minimum_energy_kcal_mol=lowest)
    else:
        candidates = records[:]
    candidates.sort(
        key=lambda r: (
            not r["energy_comparable"],
            r["energy_kcal_mol"] if r["energy_comparable"] else 0.0,
            r["conformer_id"],
        )
    )

    # The optional heavy-atom comparison removes H only from a copy. The
    # sampled graph, atom order, and all written hydrogens remain unchanged.
    if rmsd_atoms == "heavy" and any(atom.GetAtomicNum() > 1 for atom in graph.GetAtoms()):
        comparison = Chem.RemoveHs(Chem.Mol(graph))
    else:
        comparison = Chem.Mol(graph)
        metadata["rmsd_atoms"] = "all_atoms"
    kept = []
    for record in candidates:
        for previous in kept:
            rmsd = rdMolAlign.GetBestRMS(
                Chem.Mol(comparison),
                comparison,
                prbId=record["conformer_id"],
                refId=previous["conformer_id"],
                maxMatches=_MAX_RMSD_MATCHES,
                numThreads=1,
            )
            if rmsd < rmsd_threshold:
                record.update(
                    rejection_reason="duplicate_rmsd",
                    duplicate_of=previous["conformer_id"],
                    rmsd_angstrom=float(rmsd),
                )
                break
        else:
            record["kept"] = True
            kept.append(record)

    species = [atom.GetSymbol() for atom in graph.GetAtoms()]
    output = []
    for record in kept:
        conformer = graph.GetConformer(record["conformer_id"])
        properties = deepcopy(molecule.properties)
        properties.update(
            conformer_id=record["conformer_id"],
            energy_kcal_mol=record["energy_kcal_mol"],
            force_field=record["force_field"],
            optimization_status=record["optimization_status"],
            energy_comparable=record["energy_comparable"],
            force_field_qualification=qualification, molecular_freedoms=freedoms,
            canonical_smiles=metadata["canonical_smiles"],
            molecular_bonds=bonds,
            graph_source=metadata["graph_status"],
            graph_confidence="inferred" if metadata["graph_status"] == "inferred_from_coordinates" else "provided",
            source_molblock=Chem.MolToMolBlock(graph, confId=record["conformer_id"]),
        )
        output.append(
            Molecule(
                species,
                conformer.GetPositions(),
                charge=molecule.charge,
                spin_multiplicity=molecule.spin_multiplicity,
                properties=properties,
            )
        )
    metadata.update(
        status="sampled",
        kept_count=len(output),
        energies_kcal_mol=[r["energy_kcal_mol"] for r in kept],
        conformers=records,
        force_field=force_field,
        optimization_summary=dict(Counter(r["optimization_status"] for r in records)),
    )
    return output, metadata
