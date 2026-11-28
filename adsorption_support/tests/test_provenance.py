import hashlib
import importlib.util
import json
from pathlib import Path

from adsorption_support.provenance import (
    file_identity,
    generation_provenance,
    package_versions,
    replay_argv,
    source_hashes,
)


def test_file_identity_is_content_stable_for_unicode_and_spaces(tmp_path):
    first = tmp_path / "中文目录" / "表面 结构.POSCAR"
    first.parent.mkdir()
    first.write_bytes("Cu\nΔ\n".encode("utf-8"))
    identity = file_identity(first)
    assert identity["path"] == str(first.resolve())
    assert identity["size_bytes"] == first.stat().st_size
    assert identity["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()

    moved = tmp_path / "moved" / "same name"
    moved.parent.mkdir()
    moved.write_bytes(first.read_bytes())
    assert file_identity(moved)["sha256"] == identity["sha256"]
    moved.write_bytes(b"changed")
    assert file_identity(moved)["sha256"] != identity["sha256"]


def test_source_hashes_are_relative_and_missing_package_is_none(tmp_path, monkeypatch):
    (tmp_path / "adsorption-C.py").write_text("print('ok')\n", encoding="utf-8")
    package = tmp_path / "adsorption_support"
    package.mkdir()
    (package / "pipeline.py").write_text("# source\n", encoding="utf-8")
    (package / "ignored.txt").write_text("ignored\n", encoding="utf-8")
    hashes = source_hashes(tmp_path)
    assert set(hashes) == {"adsorption-C.py", "adsorption_support/pipeline.py"}

    from adsorption_support import provenance
    original = provenance.version
    monkeypatch.setattr(provenance, "version", lambda name: (
        "1.2" if name == "numpy" else (_ for _ in ()).throw(provenance.PackageNotFoundError(name))))
    try:
        values = package_versions(("numpy", "missing-package"))
    finally:
        monkeypatch.setattr(provenance, "version", original)
    assert values == {"numpy": "1.2", "missing-package": None}


def test_replay_argv_matches_public_parser_without_executing(tmp_path):
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("provenance_parser_test", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    config = {
        "poscar": str(tmp_path / "中文目录" / "POSCAR with spaces"),
        "adsorbate": 'smiles:C[O-]; echo "literal"',
        "output": str(tmp_path / "结果目录"),
        "site_types": ["ontop", "bridge"],
        "repeat": [2, 3, 1],
        "offline": True,
        "seed": 61453,
        "optimize": False,
        "make_plot": False,
        "options": {
            "conformers": 3,
            "anchors": "1,3",
            "required_anchor_indices": (1, 3),
            "binding_kinds": ("cross_center",),
            "surface_region_indices": (35, 36),
            "surface_region_rule": "all",
            "surface_side": "bottom",
            "molecular_charge": -1,
            "molecular_multiplicity": 2,
            "reference_geometry": False,
            "energy_prune": True,
            "azimuths": (0.0, 90.0),
            "heights": (1.8,),
        },
    }
    argv = replay_argv(config, script=script, python="python 3")
    assert argv[:3] == ["python 3", str(script), "--cli"]
    args = program.parser().parse_args(argv[3:])
    assert args.poscar == config["poscar"]
    assert args.adsorbate_option == config["adsorbate"]
    assert args.output_dir == config["output"]
    assert args.site_types == config["site_types"]
    assert args.repeat == config["repeat"]
    assert args.required_anchor_indices == [1, 3]
    assert args.binding_kinds == ["cross_center"]
    assert args.surface_region_indices == [35, 36]
    assert args.no_opt and args.no_plot and args.resample_reference
    assert args.energy_prune and args.molecular_charge == -1


def test_generation_provenance_contains_local_input_and_json_safe_config(tmp_path):
    poscar = tmp_path / "surface POSCAR"
    poscar.write_text("surface\n", encoding="utf-8")
    molecule = tmp_path / "molecule file.xyz"
    molecule.write_text("1\nH\n", encoding="utf-8")
    (tmp_path / "adsorption-C.py").write_text("# entry point\n", encoding="utf-8")
    package = tmp_path / "adsorption_support"
    package.mkdir()
    (package / "pipeline.py").write_text("# pipeline\n", encoding="utf-8")
    config = {"poscar": str(poscar), "adsorbate": str(molecule), "output": str(tmp_path / "out"),
              "options": {"repeat": (1, 1, 1), "heights": (2.0,)}}
    result = generation_provenance(
        poscar,
        {"resolved_as": "local_file", "source": str(molecule)},
        effective_config=config,
        root=tmp_path,
    )
    assert result["input_files"]["molecule_file"]["sha256"] == file_identity(molecule)["sha256"]
    assert set(result["software"]["source_sha256"]) == {
        "adsorption-C.py", "adsorption_support/pipeline.py"}
    assert all(not Path(key).is_absolute() for key in result["software"]["source_sha256"])
    assert result["effective_config"] == config
    json.dumps(result, default=lambda value: list(value) if isinstance(value, tuple) else str(value))
