"""Existing-run representative grouping preserves inputs and direct provenance."""

import csv
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.curation import curate_run


def _table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _make_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    lattice = Lattice(np.diag([6, 7, 20]))
    names = []
    # Carbon positions 0.0, .15, .30 are deliberately a similarity chain:
    # first two group, third must stay because .30 is not within .20 of .0.
    for index, x in enumerate([0.0, .15, .30], 1):
        structure = Structure(
            lattice, ["Cu", "Cu", "C"], [[0, 0, 5], [0, 0, 7], [x, 0, 9]],
            coords_are_cartesian=True,
            site_properties={"selective_dynamics": [[False] * 3, [True] * 3, [True] * 3]},
        )
        filename = f"candidate_{index}.vasp"
        names.append(filename)
        Poscar(structure).write_file(source / filename)
    (source / "metadata.json").write_text(json.dumps({
        "formula": "C",
        "stats": {"attempted": 10, "accepted": 3, "duplicate": 7, "status": "completed"},
        "substrate_poscar_indices": [1, 2],
        "adsorbate_poscar_indices": [3],
        "adsorbate_bonds": [],
        "output_files": [str(source / name) for name in names],
    }), encoding="utf-8")
    with (source / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "status", "anchor_poscar_index"])
        writer.writeheader()
        writer.writerows({"file": name, "status": "accepted", "anchor_poscar_index": 3} for name in names)
    return source


def test_direct_similarity_representatives_do_not_form_transitive_chain(tmp_path):
    source = _make_source(tmp_path)
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source.iterdir()}
    result = curate_run(source, tolerance=.2)
    assert result["stats"]["attempted"] == 3
    assert result["stats"]["accepted"] == 2
    assert result["stats"]["similarity"] == 1
    assert result["stats"]["status"] == "completed"
    manifest, members, rejected = _table(result["csv"]), _table(result["membership"]), _table(result["rejections_csv"])
    assert [row["file"] for row in manifest] == ["candidate_1.vasp", "candidate_3.vasp"]
    assert [int(row["group_size"]) for row in manifest] == [2, 1]
    assert [row["representative_file"] for row in members] == [
        "candidate_1.vasp", "candidate_1.vasp", "candidate_3.vasp",
    ]
    assert rejected[0]["reason"] == "similarity"
    assert float(rejected[0]["adsorbate_max_displacement"]) == pytest.approx(.15)
    for filename, digest in hashes.items():
        assert hashlib.sha256((source / filename).read_bytes()).hexdigest() == digest
    for representative in result["files"]:
        assert Path(representative).read_bytes() == (source / Path(representative).name).read_bytes()
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert metadata["source_stats"]["attempted"] == 10
    assert metadata["curation"]["exact_duplicate_claim"] is False
    assert metadata["curation"]["transitive_clustering"] is False
    assert metadata["adsorbate_poscar_indices"] == [3]
    assert metadata["adsorbate_bonds"] == []


def test_cancelled_curation_saves_only_processed_memberships(tmp_path):
    source = _make_source(tmp_path)
    stop = threading.Event()

    def progress(done, total, stats):
        if done == 0:
            stop.set()

    result = curate_run(source, tolerance=.2, cancel_event=stop, progress=progress)
    assert result["stats"]["status"] == "cancelled"
    assert result["stats"]["attempted"] == 0
    assert result["stats"]["accepted"] == 0
    assert result["files"] == []
    assert _table(result["membership"]) == []
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert metadata["curation"]["processed_count"] == 0


def test_curation_rejects_changed_substrate(tmp_path):
    source = _make_source(tmp_path)
    path = source / "candidate_2.vasp"
    structure = Structure.from_file(path)
    structure.translate_sites([0], [.1, 0, 0], frac_coords=False, to_unit_cell=False)
    Poscar(structure).write_file(path)
    with pytest.raises(ValueError, match="基底位置已改变"):
        curate_run(source, tolerance=.2)


def test_curation_rejects_manifest_traversal_before_new_output(tmp_path):
    source = _make_source(tmp_path)
    with (source / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file"])
        writer.writeheader()
        writer.writerow({"file": "../outside.vasp"})
    with pytest.raises(ValueError, match="结果目录"):
        curate_run(source)
    assert not list(tmp_path.glob("source_representatives_*"))


def test_curation_rejects_existing_output_and_does_not_overwrite(tmp_path):
    source = _make_source(tmp_path)
    destination = tmp_path / "existing"
    destination.mkdir()
    sentinel = destination / "user.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    with pytest.raises(ValueError, match="已存在"):
        curate_run(source, output=destination)
    assert sentinel.read_text(encoding="utf-8") == "preserve"
