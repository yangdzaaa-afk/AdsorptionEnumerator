"""Read existing VASP outputs without execution, POTCAR access or qualification by filename."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from monty.json import jsanitize
import numpy as np
from pymatgen.io.vasp.inputs import Poscar
from pymatgen.io.vasp.outputs import Oszicar, Outcar, Vasprun

from .provenance import file_identity


REVIEW_FIELDS = ("identity_preserved", "constraints_reviewed", "method_comparable", "adsorption_state_reviewed")


def _one_file(directory, name):
    paths = [p for p in (directory / name, directory / (name + ".gz")) if p.is_file()]
    if len(paths) > 1:
        raise ValueError(f"{name} 与压缩副本同时存在，请明确保留待回读版本。")
    return paths[0] if paths else None


def _structure_dict(structure):
    if not np.isfinite(structure.cart_coords).all() or not np.isfinite(structure.lattice.matrix).all():
        raise ValueError("结构含非有限坐标或晶格。")
    return structure.as_dict()


def geometry_identity(structure):
    """Ordered Cartesian geometry key at 1e-8 Å precision; no image/atom remapping."""
    _structure_dict(structure)
    payload = {"symbols": [str(site.specie) for site in structure],
               "cell": np.round(structure.lattice.matrix, 8).tolist(),
               "coords": np.round(structure.cart_coords, 8).tolist()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_vasp_result(directory, *, candidate_id, expected_input_sha256=None, synthetic=False):
    """Return facts and unknowns. Only fixed-cell, force-stopped relaxation is eligible in v1.

    XML is parsed strictly. CONTCAR/OSZICAR alone remain geometry/energy
    evidence. OUTCAR supplies measured cost, not convergence certification.
    A supplied input hash links the actual VASP POSCAR to its source ledger.
    """
    directory = Path(directory).expanduser().resolve()
    row = {"schema_version": "vasp-readback-1", "directory": str(directory), "candidate_id": candidate_id,
           "synthetic": bool(synthetic), "status": "unverified", "errors": [], "files": {},
           "electronic_converged": None, "ionic_converged_reported": None, "numerically_relaxed": False,
           "lineage_verified": False, "final_structure": None, "energy_eV": None,
           "cost": {"cpu_seconds": None, "wall_seconds": None}, "method_sha256": None}
    try:
        paths = {name: _one_file(directory, name) for name in ("POSCAR", "CONTCAR", "vasprun.xml", "OUTCAR", "OSZICAR")}
        row["files"] = {name: file_identity(path) for name, path in paths.items() if path}
        input_poscar = Poscar.from_file(paths["POSCAR"], check_for_potcar=False) if paths["POSCAR"] else None
        if paths["POSCAR"]:
            row["lineage_verified"] = bool(expected_input_sha256 and
                row["files"]["POSCAR"]["sha256"] == expected_input_sha256 and candidate_id is not None)
        if paths["CONTCAR"]:
            row["final_structure"] = _structure_dict(Poscar.from_file(paths["CONTCAR"], check_for_potcar=False).structure)
            row["status"] = "geometry_only"
        if paths["OSZICAR"]:
            try:
                row["OSZICAR_energy_eV_unqualified"] = float(Oszicar(paths["OSZICAR"]).final_energy)
            except (OSError, ValueError, IndexError, KeyError) as error:
                row["errors"].append(f"OSZICAR: {error}")
        if paths["OUTCAR"]:
            try:
                outcar = Outcar(paths["OUTCAR"])
                row["cost"] = {"cpu_seconds": outcar.run_stats.get("Total CPU time used (sec)"),
                               "wall_seconds": outcar.run_stats.get("Elapsed time (sec)")}
                for key, value in row["cost"].items():
                    if value is not None and (not np.isfinite(value) or value < 0):
                        row["cost"][key] = None
                row["OUTCAR_soft_stopped"] = bool(outcar.is_stopped)
            except (OSError, ValueError, IndexError, KeyError) as error:
                row["errors"].append(f"OUTCAR: {error}")
        if paths["vasprun.xml"]:
            run = Vasprun(paths["vasprun.xml"], parse_dos=False, parse_eigen=False,
                          parse_potcar_file=False, exception_on_bad_xml=True)
            row["final_structure"] = _structure_dict(run.final_structure)
            row["final_geometry_sha256"] = geometry_identity(run.final_structure)
            energy = float(run.final_energy)
            if not np.isfinite(energy):
                raise ValueError("最终能量缺失或不是有限值。")
            row["energy_eV"] = energy
            row["energy_kind"] = "pymatgen.Vasprun.final_energy"
            row["electronic_converged"] = bool(run.converged_electronic)
            row["ionic_converged_reported"] = bool(run.converged_ionic)
            method = jsanitize({"incar": dict(run.incar), "effective_parameters": dict(run.parameters),
                                "kpoints": run.kpoints.as_dict(),
                                "potcar_labels": run.potcar_symbols, "vasp_version": run.vasp_version}, strict=True)
            row["method"] = method
            row["method_sha256"] = hashlib.sha256(json.dumps(method, sort_keys=True,
                separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
            p = run.parameters
            row["stopping"] = {key: p.get(key) for key in ("NSW", "IBRION", "ISIF", "EDIFF", "EDIFFG", "NELM")}
            row["ionic_steps"] = len(run.ionic_steps)
            initial_matches = (input_poscar is not None and
                input_poscar.structure.species == run.initial_structure.species and
                np.allclose(input_poscar.structure.lattice.matrix, run.initial_structure.lattice.matrix, atol=1e-6, rtol=0) and
                np.max(input_poscar.structure.lattice.get_all_distances(input_poscar.structure.frac_coords,
                    run.initial_structure.frac_coords).diagonal()) < 1e-5)
            row["input_matches_xml"] = bool(initial_matches)
            row["final_structure_source"] = "vasprun.xml"
            contcar_matches = True
            if paths["CONTCAR"]:
                final_poscar = Poscar.from_file(paths["CONTCAR"], check_for_potcar=False).structure
                contcar_matches = (final_poscar.species == run.final_structure.species and
                    np.allclose(final_poscar.lattice.matrix, run.final_structure.lattice.matrix, atol=1e-6, rtol=0) and
                    np.max(final_poscar.lattice.get_all_distances(final_poscar.frac_coords,
                        run.final_structure.frac_coords).diagonal()) < 1e-4)
            row["CONTCAR_matches_xml"] = bool(contcar_matches) if paths["CONTCAR"] else None
            forces = np.asarray(run.ionic_steps[-1].get("forces", []), dtype=float)
            if forces.shape == (len(run.final_structure), 3) and np.isfinite(forces).all():
                row["forces_eV_A"] = forces.tolist()
            active = np.asarray(input_poscar.selective_dynamics if input_poscar is not None and
                                input_poscar.selective_dynamics is not None else np.ones((len(run.final_structure), 3)), dtype=bool)
            force_valid = forces.shape == active.shape and np.isfinite(forces).all() and bool(active.any())
            fmax = None
            if force_valid:
                projected = np.zeros_like(forces)
                # VASP Selective Dynamics flags refer to direct lattice
                # directions, even for Cartesian input. Partial constraints
                # on a skew cell therefore require a subspace projection.
                for index, mask in enumerate(active):
                    if mask.any():
                        basis, _ = np.linalg.qr(run.initial_structure.lattice.matrix[mask].T)
                        projected[index] = basis @ (basis.T @ forces[index])
                fmax = float(np.linalg.norm(projected, axis=1).max())
            row["force_constraint_basis"] = "movable_direct_lattice_vector_subspace"
            row["max_active_force_eV_A"] = fmax
            fixed_cell = np.allclose(run.initial_structure.lattice.matrix, run.final_structure.lattice.matrix, atol=1e-6, rtol=0)
            relaxation = int(p.get("NSW", 0)) > 0 and int(p.get("IBRION", -1)) in {1, 2, 3}
            criterion = float(p.get("EDIFFG", 0))
            row["qualification_scope"] = "fixed_cell_force_criterion_only;positive_EDIFFG_MD_and_cell_relaxation_unqualified"
            row["numerically_relaxed"] = bool(initial_matches and contcar_matches and relaxation and fixed_cell and
                int(p.get("ISIF", 2)) in {0, 1, 2} and criterion < 0 and fmax is not None and fmax < abs(criterion)
                and row["electronic_converged"] and row["ionic_converged_reported"] and
                not row.get("OUTCAR_soft_stopped", False) and not run.incar.get("ML_LMLFF", False)
                and bool(run.ionic_steps[-1].get("electronic_steps")))
            row["status"] = "numerically_relaxed" if row["numerically_relaxed"] else "parsed_unqualified"
        row["sources_unchanged"] = all(file_identity(paths[name])["sha256"] == identity["sha256"]
                                       for name, identity in row["files"].items())
        if not row["sources_unchanged"]:
            row["numerically_relaxed"] = False
            row["errors"].append("回读期间源文件发生变化。")
    except (OSError, ValueError, IndexError, KeyError, AttributeError, TypeError, SyntaxError) as error:
        row["status"] = "read_failed"
        row["numerically_relaxed"] = False
        row["errors"].append(f"{type(error).__name__}: {error}")
    return jsanitize(row, strict=True, allow_bson=False)


def qualify_dft_result(result, review):
    """Scientific review is explicit evidence supplied by the dataset curator."""
    reasons = []
    if result.get("synthetic") or review.get("source_kind") != "existing_dft_calculation":
        reasons.append("真实已有 DFT 来源未核实，合成夹具不能用于召回验证。")
    if not result.get("numerically_relaxed"):
        reasons.append("未核实固定晶胞力准则下的电子及离子收敛。")
    if not result.get("lineage_verified") or not result.get("sources_unchanged"):
        reasons.append("候选输入身份或回读文件稳定性未核实。")
    if not result.get("method_sha256") or review.get("method_sha256") != result.get("method_sha256"):
        reasons.append("实际方法指纹与审核记录不一致或缺失。")
    for key in REVIEW_FIELDS:
        if review.get(key) is not True:
            reasons.append(f"缺少科学审核：{key}")
    for key in ("reviewed_by", "evidence"):
        if not isinstance(review.get(key), str) or not review[key].strip():
            reasons.append(f"缺少审核来源：{key}")
    return {"eligible": not reasons, "reasons": reasons, "review": review,
            "scope": "reviewed_relaxed_endpoint_for_declared_dataset;not_global_minimum_proof"}
