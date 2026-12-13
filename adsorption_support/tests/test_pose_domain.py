"""Exercise the optional CO boundary without disabling ordinary enumeration or export."""

import hashlib
import importlib.util
import json
from pathlib import Path

from ase.build import fcc111
from ase.io import read, write
import numpy as np
import pytest

from adsorption_support.pose_versions import POSE_LABELS, create_pose_comparison
from adsorption_support.result_selection import export_selected, load_run


REVERSE_CO = "smiles:[O+]#[C-]"


def generate_top(program, folder, slab, site, molecule=REVERSE_CO, anchor=2):
    write(folder / "POSCAR", slab, format="vasp", direct=True)
    return program.generate(
        folder / "POSCAR", molecule, folder, offline=True, make_plot=False, site_types=["ontop"],
        options={"conformers": 1, "off_symmetry": 0, "free_orientations": 0, "max_denticity": 1,
                 "binding_kinds": ["single"], "distance_scales": [1.], "azimuths": [0], "tilts": [15.],
                 "rolls": [0], "budget_per_stratum": 2, "surface_region_indices": [site],
                 "anchors": str(anchor), "required_anchor_indices": [anchor]},
        backend={"site_backends": ["native"], "postprocess": False})


@pytest.fixture(scope="module")
def program():
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("pose_domain", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Target, lateral neighbor, middle layer, bottom layer, entire bottom layer.
SUBSTITUTIONS = [(23,), (24,), (14,), (5,), tuple(range(1, 10))]


@pytest.mark.parametrize("metal,indices,molecule,reason", [
    (metal, sites, REVERSE_CO, "纯金属") for metal in ("Ag", "Ni", "Au") for sites in SUBSTITUTIONS
] + [(None, (), "smiles:N#N", "明确三键"), (None, (), "smiles:O=C=O", "编号映射"),
     (None, (), REVERSE_CO, None)])
def test_pose_boundary_keeps_normal_export(program, tmp_path, metal, indices, molecule, reason):
    slab = fcc111("Cu", (3, 3, 3), a=3.61, vacuum=8)
    for index in indices:
        slab[index - 1].symbol = metal
    result = generate_top(program, tmp_path, slab, 23, molecule, 2 if molecule == REVERSE_CO else 1)
    source = Path(result["output"])

    def fingerprints():
        return {f.name: hashlib.sha256(f.read_bytes()).digest() for f in source.iterdir() if f.is_file()}

    before = fingerprints()
    _, rows, metadata = load_run(source)
    normal = next(row for row in rows if json.loads(row["approach_direction"])[2] > .99)
    geometry = read(source / normal["file"], format="vasp")
    assert sorted(geometry[i - 1].symbol for i in metadata["substrate_poscar_indices"]) == sorted(slab.symbols)
    if molecule == REVERSE_CO:
        assert [geometry[i - 1].symbol for i in metadata["adsorbate_poscar_indices"]] == ["O", "C"]
    for i, row in enumerate(rows):
        destination = tmp_path / f"review-{i}"
        if reason:
            with pytest.raises(ValueError, match=reason):
                create_pose_comparison(source, row, destination)
            assert not destination.exists()
        else:
            _, variants, _ = create_pose_comparison(source, row, destination)
            assert [v["pose_variant"] for v in variants] == list(POSE_LABELS)
    exported = export_selected(source, [normal], tmp_path, layout="directories")
    _, (item,), _ = load_run(exported["output"])
    delivered = read(Path(exported["output"]) / item["file"], format="vasp")
    assert delivered.get_chemical_symbols() == geometry.get_chemical_symbols()
    np.testing.assert_allclose(delivered.get_all_distances(mic=True), geometry.get_all_distances(mic=True),
                               rtol=0, atol=1e-8)
    assert before == fingerprints()
