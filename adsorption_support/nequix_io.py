"""Read Nequix 0.4 checkpoints without overwriting shared model directories."""

import io
import json
from pathlib import Path


def load_torch_checkpoint(path):
    import torch
    from nequix.torch_impl.model import NequixTorch

    with Path(path).open("rb") as stream:
        config = json.loads(stream.readline().decode("utf-8"))
        # Nequix prefixes a torch ZIP with JSON. PyTorch's file reader seeks
        # against the whole file; give it only the serialized payload.
        state = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=True)
    keys = ("hidden_irreps", "lmax", "cutoff", "n_layers", "radial_basis_size", "radial_mlp_size",
            "radial_mlp_layers", "radial_polynomial_p", "mlp_init_scale", "index_weights",
            "layer_norm", "shift", "scale", "avg_n_neighbors")
    model = NequixTorch(**{key: config[key] for key in keys}, n_species=len(config["atomic_numbers"]),
        atom_energies=[config["atom_energies"][str(n)] for n in config["atomic_numbers"]], kernel=False)
    state = {key: value for key, value in state.items() if ".tp." not in key}
    mismatch = model.load_state_dict(state, strict=False)
    if mismatch.unexpected_keys or any(".tp." not in key for key in mismatch.missing_keys):
        raise ValueError("Nequix checkpoint has missing or unexpected learned parameters")
    return model, config


def from_local(model_name=None, model_path=None, backend="torch", use_kernel=False):
    """Match the installed calculator's loader signature, with no save/download."""
    if model_path is None or backend != "torch" or use_kernel:
        raise ValueError("Nequix offline CPU loader requires an explicit local path and torch backend")
    path = Path(model_path).resolve(strict=True)
    if path.suffix == ".nqx":
        from nequix.model import load_model
        from nequix.torch_impl.utils import convert_model_jax_to_torch
        model, config = load_model(path, False)
        return convert_model_jax_to_torch(model, config, False)
    return load_torch_checkpoint(path)
