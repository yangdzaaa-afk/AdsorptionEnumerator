"""Regression contracts for readonly model IO and indexed CPU convolution."""

import io
import json
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from adsorption_support.equflash_cpu import indexed_convolution
from adsorption_support.nequix_io import from_local, load_torch_checkpoint


def test_nequix_json_prefix_is_removed_and_missing_learned_parameters_are_rejected(tmp_path, monkeypatch):
    config = dict(hidden_irreps="4x0e", lmax=0, cutoff=4., n_layers=1, radial_basis_size=4,
        radial_mlp_size=4, radial_mlp_layers=1, radial_polynomial_p=6, mlp_init_scale=1.,
        index_weights=False, layer_norm=False, shift=0., scale=1., avg_n_neighbors=4.,
        atomic_numbers=[14], atom_energies={"14": -1.})
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("weights", "synthetic parameter fixture")
    checkpoint = tmp_path / "nequix.pt"
    original = (json.dumps(config)+"\n").encode()+payload.getvalue()
    checkpoint.write_bytes(original)
    calls = []
    def torch_load(buffer, **kwargs):
        assert isinstance(buffer, io.BytesIO) and buffer.getvalue().startswith(b"PK")
        assert zipfile.ZipFile(buffer).read("weights") == b"synthetic parameter fixture"
        calls.append(kwargs)
        return {"learned.weight": 2., "layer.tp.generated": 1.}
    missing = ["layer.tp.generated"]
    class Model:
        def __init__(self, **kwargs):
            assert kwargs["n_species"] == 1 and kwargs["atom_energies"] == [-1.]
            assert kwargs["kernel"] is False
        def load_state_dict(self, state, strict):
            assert state == {"learned.weight": 2.} and strict is False
            return SimpleNamespace(missing_keys=missing, unexpected_keys=[])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=torch_load))
    monkeypatch.setitem(sys.modules, "nequix.torch_impl.model", SimpleNamespace(NequixTorch=Model))
    _, loaded = load_torch_checkpoint(checkpoint)
    assert loaded == config and checkpoint.read_bytes() == original
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    missing.append("learned.weight")
    with pytest.raises(ValueError, match="learned parameters"):
        load_torch_checkpoint(checkpoint)


def test_nequix_nqx_conversion_stays_in_memory_without_saving_next_to_source(tmp_path, monkeypatch):
    source = tmp_path / "source.nqx"
    source.write_bytes(b"read-only source fixture")
    config = {"atomic_numbers": [14]}
    calls = []
    def load(path, kernel):
        calls.append((path, kernel))
        return "jax-model", config
    def convert(model, identity, kernel):
        assert model == "jax-model" and identity is config and not kernel
        return "torch-model", identity
    monkeypatch.setitem(sys.modules, "nequix.model", SimpleNamespace(load_model=load))
    monkeypatch.setitem(sys.modules, "nequix.torch_impl.utils", SimpleNamespace(convert_model_jax_to_torch=convert))
    assert from_local(model_path=source) == ("torch-model", config)
    assert calls == [(source, False)] and sorted(p.name for p in tmp_path.iterdir()) == ["source.nqx"]
    with pytest.raises(ValueError, match="explicit local path"):
        from_local(model_path=None)


def test_equflash_cpu_gather_and_scatter_matches_independent_edge_accumulation():
    nodes = np.array([[1., 2.], [3., 4.], [5., 6.]])
    edges = np.array([[1, 0, 1], [0, 2, 2]], dtype=np.int32)
    attributes = np.array([[2.], [3.], [4.]])
    weights = np.array([[.5], [2.], [.25]])
    class Polynomial:
        # This implements the native indexed contract with a simple product;
        # it intentionally has no CUDA buffers or fused-kernel metadata.
        def forward(self, inputs, input_indices, output_shapes, output_indices):
            assert input_indices[1].dtype == output_indices[0].dtype == np.int64
            edge_weights, features, edge_attrs = inputs
            messages = edge_weights * features[input_indices[1]] * edge_attrs
            output = np.zeros_like(output_shapes[0])
            np.add.at(output, output_indices[0], messages)
            return [output]
    expected = np.zeros_like(nodes)
    for index, (receiver, sender) in enumerate(edges.T):
        expected[receiver] += weights[index] * nodes[sender] * attributes[index]
    polynomial = indexed_convolution(Polynomial())
    class EdgeIndices:
        def __getitem__(self, index):
            return SimpleNamespace(long=lambda: edges[index].astype(np.int64))
    np.testing.assert_array_equal(polynomial.forward(nodes, attributes, weights, EdgeIndices()), expected)


def test_disabled_checkpoint_never_starts_a_worker_or_reads_the_model(tmp_path):
    from adsorption_support.backend_config import BackendOptions
    from adsorption_support.model_worker import load_model
    from adsorption_support.models import LocalModelCalculator
    config = {"kind": "mace", "path": str(tmp_path / "absent.model"), "enabled": False,
        "disabled_reason": "Runtime compatibility probe failed"}
    with pytest.raises(ValueError, match="模型已停用"):
        LocalModelCalculator(config)
    with pytest.raises(ValueError, match="model is disabled"):
        load_model(config)
    with pytest.raises(ValueError, match="disabled_reason"):
        BackendOptions.from_dict({"models": [{**config, "disabled_reason": ""}]})
