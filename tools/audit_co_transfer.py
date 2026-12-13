"""Read-only, frozen CO stress test on Krosschell, Hensen & Filot (CC BY 4.0).

python -m tools.audit_co_transfer geometry-optimizations.zip NEW_REPORT.json
Source: https://doi.org/10.5281/zenodo.10885762. No archive extraction or DFT.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ase.io import read
import numpy as np
from pymatgen.core import Structure

from adsorption_support.pose_correction import REFERENCE, features, image_vectors, norm, predict_pose, rms
from tools.fit_pose_response import matched_actions, observed_motion


COBALT_MD5 = "9f98927e93cd4f75f279615e805d7fd2"


def plan(first, training_features):
    """Only the starting geometry is visible. No final coordinates or error labels."""
    symbols = first.get_chemical_symbols()
    if set(symbols) != {"Co", "C", "O"}:
        return {"excluded": "outside_pure_cobalt"}
    if symbols.count("C") != 1 or symbols.count("O") != 1:
        return {"excluded": "not_single_CO"}
    if symbols[-2:] != ["C", "O"]:
        return {"excluded": "unexpected_atom_mapping"}
    cell = first.cell.array
    slab = Structure(cell, symbols[:-2], first.positions[:-2], coords_are_cartesian=True)
    try:
        review = predict_pose(slab, first.positions[-2:])
    except ValueError as exc:
        return {"excluded": "outside_pose_domain", "reason": str(exc)}
    x = features("Co", first.positions, cell).scalar
    if np.any(np.all(np.isclose(training_features, x, atol=1e-10, rtol=0), axis=1)):
        return {"excluded": "training_descriptor_match"}
    return dict(matched=matched_actions(review), **review)


def score(frames, prediction):
    """Compare a fixed policy to last-frame coordinates, not to a known basin."""
    first, last = frames[0], frames[-1]
    cell = first.cell.array
    for frame in frames:
        if (frame.get_chemical_symbols() != first.get_chemical_symbols()
                or not np.allclose(frame.cell.array, cell, atol=1e-6, rtol=0)
                or not np.isfinite(frame.positions).all()
                or not .95 < norm(image_vectors(frame.positions[-1] - frame.positions[-2], cell)) < 1.45):
            return {"unscored": "identity_cell_or_bond_changed"}
    motion = observed_motion(first.positions, last.positions, cell)
    proposals = {key: np.asarray(v["delta"]) for key, v in prediction["variants"].items() if v["allowed"]}
    proposals["original"] = np.zeros((2, 3))
    errors = {k: float(rms(delta - motion)) for k, delta in proposals.items()}
    return {"frames": len(frames), "available_rmsd_A": errors,
            "policy_rmsd_A": {key: errors[action] for key, action in prediction["matched"].items()}}


def _frames(raw, directory, index):
    with io.StringIO(raw.decode()) as stream:
        stream.name = str(Path(directory) / "OUTCAR")
        return read(stream, index=index, format="vasp-out", parallel=False)


def audit(path):
    with Path(path).open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != COBALT_MD5:
            raise ValueError("Expected Zenodo 10885762 geometry-optimizations.zip (MD5 mismatch)")
        source.seek(0)
        training = np.asarray(json.loads(REFERENCE.read_text(encoding="utf-8"))["features"])
        rows = []
        with ZipFile(source) as archive, TemporaryDirectory() as directory:
            names = sorted(n for n in archive.namelist() if n.endswith("/IS/OUTCAR.final"))
            for name in names:
                raw = archive.read(name)
                first = _frames(raw, directory, 0)
                rows.append(dict(path=name, sha256=hashlib.sha256(raw).hexdigest(), **plan(first, training)))
            # Freeze all predictions before scoring even the first endpoint.
            for row in rows:
                if "excluded" in row:
                    continue
                raw = archive.read(row["path"])
                count = raw.count(b"TOTAL-FORCE")
                if (count < 2 or raw.count(b"aborting loop because EDIFF is reached") != count
                        or b"General timing" not in raw or b"reached required accuracy" not in raw):
                    row["unscored"] = "incomplete_trajectory"
                    continue
                frames = _frames(raw, directory, ":")
                if len(frames) != count:
                    row["unscored"] = "frame_count_mismatch"
                    continue
                # Method markers are for stratification; not proof of equivalence.
                text = raw.decode()
                row["method"] = {key: re.search(rf"(?m)^\s*{key}\s*=\s*(\S+)", text)[1]
                                 for key in ("ENCUT", "ISPIN", "GGA", "LEXCH", "EDIFFG")}
                row.update(score(frames, row))
    scored = [r for r in rows if "policy_rmsd_A" in r]
    return {"source": "10.5281/zenodo.10885762", "archive_md5": COBALT_MD5,
            "excluded": Counter(r["excluded"] for r in rows if "excluded" in r),
            "unscored": Counter(r["unscored"] for r in rows if "unscored" in r),
            "scored": len(scored), "actions": Counter(r["suggestion"] for r in scored), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("new_report", type=Path)
    args = parser.parse_args()
    result = audit(args.archive)
    with args.new_report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
