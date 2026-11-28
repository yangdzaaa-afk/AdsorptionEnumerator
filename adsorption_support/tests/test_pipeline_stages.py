"""Stage notifications describe the streaming pipeline without changing files."""

import importlib.util
from pathlib import Path

from ase.build import fcc111
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar


def test_stage_order_and_sample_counts_do_not_change_generated_poscars(tmp_path):
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("staged_pipeline_under_test", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    path = tmp_path / "POSCAR"
    Poscar(AseAtomsAdaptor.get_structure(fcc111("Cu", size=(1, 1, 3), vacuum=8.))).write_file(path)
    options = {"conformers": 1, "binding_kinds": ["single"], "off_symmetry": 0,
               "azimuths": [0], "tilts": [0], "rolls": [0],
               "budget_per_stratum": 2, "max_candidates": 100}
    callbacks = []

    def progress(done, total, stats):
        callbacks.append((done, total, dict(stats)))

    def generate(output, callback=None):
        return program.generate(path, "O", tmp_path / output, offline=True, make_plot=False,
                                options=options, progress=callback, log=lambda _: None)

    reference = generate("reference")
    result = generate("stages", progress)
    transitions = list(dict.fromkeys(item[2]["stage"] for item in callbacks))
    assert transitions == ["读取结构", "识别位点", "枚举候选", "筛选查重", "写出结构", "整理报告"]
    assert [(done, total) for done, total, _ in callbacks[:3]] == [(0, None)] * 3
    assert next((done, total) for done, total, stats in callbacks
                if stats["stage"] == "整理报告") == (0, None)
    assert callbacks[-1][2]["sampled"] == result["stats"]["sampled"]
    assert any(done > 0 and total is not None for done, total, _ in callbacks)
    assert len(callbacks) <= 6 + result["stats"]["sampled"] // 10 + 2
    assert result["stats"] == reference["stats"]
    assert [Path(file).read_bytes() for file in result["files"]] == [
        Path(file).read_bytes() for file in reference["files"]]
    assert "stage" not in result["stats"]
