"""Persistent, offline ASE calculator process with a JSON-lines protocol."""

from __future__ import annotations

import contextlib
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
    from .model_artifacts import checkpoint_digest, checkpoint_present
    if not config.get("enabled", True):
        raise ValueError("model is disabled: " + config.get("disabled_reason", "not verified"))
    path = Path(config["path"]).expanduser().resolve(strict=True)
    if config["kind"] != "public_catalog" and not checkpoint_present(config):
        raise ValueError("model path must be a complete local checkpoint")
    kind = config["kind"]
    if kind == "public_catalog":
        from .catalog_models import build_catalog
        calculator, shared_identity = build_catalog(config)
        digest = shared_identity["checkpoint_sha256"]
    else:
        digest = checkpoint_digest(path)
    if config.get("expected_sha256") and digest != config["expected_sha256"]:
        raise ValueError("checkpoint checksum differs from registry")
    if kind in {"mace", "uma", "chgnet", "shared_umlp"}:
        import torch
        torch.set_num_threads(int(config.get("threads", 1)))
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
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
    elif kind == "chgnet":
        from chgnet.model.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator

        # Never call CHGNet.load() or let the ASE adapter select defaults.
        version = config.get("checkpoint_version")
        compatibility = {"version": version, "mlp_out_bias": version == "0.2.0"} if version else {}
        model = CHGNet.from_file(str(path), **compatibility)
        calculator = CHGNetCalculator(model=model, use_device=device)
        dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
        head, numbers, package = None, list(range(1, 95)), "chgnet"
    elif kind == "nep":
        from calorine.calculators import CPUNEP
        from ase.data import atomic_numbers

        with path.open(encoding="utf-8") as stream:
            header = stream.readline().split()
        if (not header or header[0] not in {"nep3", "nep4", "nep3_zbl", "nep4_zbl"}
                or len(header) != int(header[1]) + 2):
            raise ValueError("only NEP energy potentials are supported; dipole/polarizability models are excluded")
        calculator = CPUNEP(str(path))
        head, numbers, package = None, [atomic_numbers[s] for s in header[2:]], "calorine"
    elif kind == "deepmd":
        from deepmd.calculator import DP
        from ase.data import atomic_numbers

        calculator = DP(model=str(path), head=config.get("head"))
        head, numbers, package = config.get("head"), [atomic_numbers[s] for s in calculator.type_dict], "deepmd-kit"
    elif kind == "shared_umlp":
        from .shared_models import build_shared
        calculator, shared_identity = build_shared(config)
        head, numbers, package = config["adapter"], shared_identity["atomic_numbers"], shared_identity["package"]
    elif kind == "public_catalog":
        head, numbers, package = config["weight_ref"], shared_identity["atomic_numbers"], shared_identity["package"]
    else:
        raise ValueError("unsupported local model kind")
    dispersion_info = "checkpoint_as_supplied; no additional correction"
    if config.get("dispersion"):
        if kind != "mace" or head not in {"omat_pbe", "mp_pbe_refit_add", "oc20_usemppbe"}:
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
    identity = {"name": config.get("name", path.name), "kind": kind,
                "checkpoint": str(path), "checkpoint_sha256": digest,
                "package": package, "package_version": shared_identity["package_version"] if kind in {"shared_umlp", "public_catalog"} else importlib.metadata.version(package),
                "head_or_task": head, "device": device,
                "dtype": dtype if kind == "chgnet" else "float64" if kind == "nep" else
                    "model-defined" if kind in {"deepmd", "shared_umlp", "public_catalog"} else config.get("dtype", "float64"),
                "atomic_numbers": numbers, "energy_units": "eV", "force_units": "eV/angstrom",
                "energy_quantity": config.get("energy_quantity", "model_energy_with_model_specific_reference"),
                "dispersion": dispersion_info,
                "charge_spin_conditioned": False, "offline": True,
                "scope": config.get("scope", "unqualified interface prescreening"),
                "profile": config.get("profile"), "applicability": config.get("applicability"),
                "checkpoint_version": config.get("checkpoint_version"),
                "supports_thread_tuning": kind in {"mace", "uma", "chgnet"},
                "qualified": False, "validation_evidence": []}
    if kind in {"shared_umlp", "public_catalog"}:
        identity.update(shared_identity)
    from .model_identity import model_identity
    identity["identity"] = model_identity(config, digest,
        catalog=shared_identity if kind == "public_catalog" else None,
        adapter_sha256=identity.get("adapter_sha256"))
    return calculator, identity


def main():
    from .text_protocol import configure_utf8_stdio
    configure_utf8_stdio()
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
