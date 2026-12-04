"""Optional real-checkpoint mechanics: local, offline and finite-difference forces."""

import os
from pathlib import Path

from ase import Atoms
import numpy as np
import pytest

from adsorption_support.models import LocalModelCalculator


def model_config():
    checkpoint = os.environ.get("ADSORPTION_TEST_MACE_MODEL")
    python = os.environ.get("ADSORPTION_TEST_MACE_PYTHON")
    if not checkpoint or not python:
        pytest.skip("real local MACE probe requires explicit checkpoint and interpreter")
    config = {"kind": "mace", "path": checkpoint, "python": python,
              "head": os.environ.get("ADSORPTION_TEST_MACE_HEAD", "oc20_usemppbe"), "device": "cpu",
              "profile": "mace-mh1-oc20-pbe"}
    if os.environ.get("ADSORPTION_TEST_MACE_D3") == "1":
        config["dispersion"] = {"functional": "pbe"}
    return config


def test_real_local_mace_forces_match_energy_derivatives_and_process_is_closed():
    atoms = Atoms("CuCO", positions=[[0, 0, 0], [0, 0, 2], [0, 0, 3.15]], cell=[8, 8, 20], pbc=True)
    atoms.set_tags([1, 2, 2])
    atoms.info["adsorption_identity"] = {"canonical_smiles": "[C-]#[O+]", "molecular_charge": 0,
                                         "spin_multiplicity": None}
    with LocalModelCalculator(model_config()) as calculator:
        atoms.calc = calculator
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert np.isfinite(energy) and forces.shape == (3, 3)
        step = 1e-4
        original = atoms.positions[1, 2]
        atoms.positions[1, 2] = original + step
        plus = atoms.get_potential_energy()
        atoms.positions[1, 2] = original - step
        minus = atoms.get_potential_energy()
        assert forces[1, 2] == pytest.approx(-(plus - minus) / (2 * step), abs=1e-3)
        info = calculator.model_info
        assert info["offline"] and len(info["checkpoint_sha256"]) == 64
        assert info["head_or_task"] == model_config()["head"]
        assert info["checkpoint"] == str(Path(model_config()["path"]).resolve())
    assert calculator.process.poll() is not None


def test_invalid_checkpoint_fails_before_process_launch():
    with pytest.raises(ValueError, match="权重不存在"):
        LocalModelCalculator({"kind": "mace", "path": "/missing/model"})


def test_real_invalid_head_is_rejected_instead_of_silent_fallback():
    config = model_config()
    config.pop("profile")
    with pytest.raises(ValueError, match="head"):
        LocalModelCalculator({**config, "head": "deliberately_nonexistent_head"})
