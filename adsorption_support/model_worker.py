"""Persistent, offline ASE calculator process with a JSON-lines protocol."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
from pathlib import Path
import socket
import sys


def _deny_network(*args, **kwargs):
    raise OSError("model worker is offline; only local weights are supported")


def clear_calculator_cache(calculator):
    """Timing probes must execute every component at identical coordinates."""
    if hasattr(calculator, "reset"):
        calculator.reset()
    else:
        calculator.atoms = None
        calculator.results = {}
    for child in getattr(getattr(calculator, "mixer", None), "calcs", []):
        clear_calculator_cache(child)


def load_model(config):
    import torch

    path = Path(config["path"]).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("model path must be a local checkpoint file")
    torch.set_num_threads(int(config.get("threads", 1)))
    torch.set_num_interop_threads(1)
    kind = config["kind"]
    device = config.get("device", "cpu")
    if kind == "mace":
        from mace.calculators import MACECalculator

        arguments = {"model_paths": [str(path)], "device": device,
                     "default_dtype": config.get("dtype", "float64")}
        if config.get("head"):
            arguments["head"] = config["head"]
        calculator = MACECalculator(**arguments)
        head = calculator.head
        if config.get("head") is not None and head != config["head"]:
            raise ValueError(f"requested MACE head {config['head']} was not loaded; got {head}")
        numbers = list(calculator.z_table.zs)
        package = "mace-torch"
    elif kind == "uma":
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit

        task = config.get("task")
        if task not in {"oc20", "oc22", "omat"}:
            raise ValueError("UMA surface adapter requires explicit task oc20 / oc22 / omat")
        predictor = load_predict_unit(path=str(path), device=device, inference_settings="default")
        calculator = FAIRChemCalculator(predictor, task_name=task)
        head, numbers, package = task, None, "fairchem-core"
    else:
        raise ValueError("model kind must be mace or uma")
    dispersion_info = "checkpoint_as_supplied; no additional correction"
    if config.get("dispersion"):
        if kind != "mace" or str(head).lower() in {"omol", "spice_wb97m", "matpes_r2scan"}:
            raise ValueError("PBE D3(BJ) requires a compatible PBE model head")
        dispersion = config["dispersion"]
        default_path = Path(__file__).resolve().parents[1] / ".backends" / "dispersion"
        if dispersion.get("path") or default_path.is_dir():
            sys.path.insert(0, str(dispersion.get("path", default_path)))
        from ase.calculators.mixing import SumCalculator
        from dftd3.ase import DFTD3

        parameters = {"method": "pbe", "damping": "d3bj",
                      "params_tweaks": {"method": "pbe", "atm": bool(dispersion.get("three_body", False))}}
        calculator = SumCalculator([calculator, DFTD3(**parameters)])
        dispersion_info = {"method": "DFTD3", "package_version": importlib.metadata.version("dftd3"),
                           **parameters, "additional_correction_explicitly_requested": True}
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    identity = {"name": config.get("name", path.name), "kind": kind,
                "checkpoint": str(path), "checkpoint_sha256": digest,
                "package": package, "package_version": importlib.metadata.version(package),
                "head_or_task": head, "device": device, "dtype": config.get("dtype", "float64"),
                "atomic_numbers": numbers, "energy_units": "eV", "force_units": "eV/angstrom",
                "energy_quantity": config.get("energy_quantity", "model_energy_with_model_specific_reference"),
                "dispersion": dispersion_info,
                "charge_spin_conditioned": False, "offline": True,
                "scope": config.get("scope", "unqualified interface prescreening"),
                "qualified": False, "validation_evidence": []}
    return calculator, identity


def main():
    # No model convenience downloader is invoked. Enforce that invariant at
    # the OS-network entry points as well as the explicit local-path contract.
    socket.create_connection = _deny_network
    socket.socket.connect = _deny_network
    socket.socket.connect_ex = _deny_network
    from ase import Atoms
    import numpy as np

    calculator = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["action"] == "load":
                    calculator, identity = load_model(request["model"])
                    response = {"model": identity}
                elif request["action"] == "set_threads" and calculator is not None:
                    import torch
                    threads = int(request["threads"])
                    if not 1 <= threads <= 256:
                        raise ValueError("CPU threads out of range")
                    torch.set_num_threads(threads)
                    response = {"threads": torch.get_num_threads()}
                elif request["action"] == "evaluate" and calculator is not None:
                    atoms = Atoms(request["symbols"], positions=request["positions"],
                                  cell=request["cell"], pbc=request["pbc"])
                    atoms.set_tags(request.get("tags", [0] * len(atoms)))
                    atoms.calc = calculator
                    if request.get("recompute"):
                        clear_calculator_cache(calculator)
                    energy = float(atoms.get_potential_energy())
                    forces = np.asarray(atoms.get_forces(), dtype=float)
                    if not np.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
                        raise ValueError("model returned nonfinite energy or invalid forces")
                    response = {"energy": energy, "forces": forces.tolist()}
                else:
                    raise ValueError("model must be loaded before evaluation")
            result = {"ok": True, **response}
        except Exception as error:
            result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        print(json.dumps(result, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
