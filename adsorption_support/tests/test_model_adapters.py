"""Explicit-weight regression: an adapter must not load its default model."""

import sys
from types import SimpleNamespace

import pytest

from adsorption_support.model_worker import load_model


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    # Public CHGNet Python 3.10 has no hashlib.file_digest.
    monkeypatch.delattr("hashlib.file_digest", raising=False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None,
        get_num_interop_threads=lambda: 1))
    monkeypatch.setattr("adsorption_support.model_worker.importlib.metadata.version", lambda name: "test")
    path = tmp_path / "explicit.weights"
    path.write_bytes(b"nonphysical model fixture")
    return path


def test_chgnet_uses_the_given_checkpoint_and_reports_actual_parameter_dtype(runtime, monkeypatch):
    calls = []
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(dtype="torch.float32")]))
    def from_file(path):
        calls.append(path)
        return model
    monkeypatch.setitem(sys.modules, "chgnet.model.model", SimpleNamespace(CHGNet=SimpleNamespace(from_file=from_file)))
    monkeypatch.setitem(sys.modules, "chgnet.model.dynamics", SimpleNamespace(CHGNetCalculator=lambda **kwargs: kwargs))
    calculator, info = load_model({"kind": "chgnet", "path": str(runtime)})
    assert calls == [str(runtime)] and calculator["model"] is model
    assert calculator["use_device"] == "cpu" and info["dtype"] == "float32"


def test_legacy_chgnet_explicit_compatibility_does_not_switch_checkpoint(runtime, monkeypatch):
    calls = []
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(dtype="torch.float32")]))
    def from_file(path, **kwargs):
        calls.append((path, kwargs))
        return model
    monkeypatch.setitem(sys.modules, "chgnet.model.model", SimpleNamespace(CHGNet=SimpleNamespace(from_file=from_file)))
    monkeypatch.setitem(sys.modules, "chgnet.model.dynamics", SimpleNamespace(CHGNetCalculator=lambda **kwargs: kwargs))
    load_model({"kind": "chgnet", "path": str(runtime), "checkpoint_version": "0.2.0"})
    assert calls == [(str(runtime), {"version": "0.2.0", "mlp_out_bias": True})]


def test_deepmd_uses_given_checkpoint_head_and_type_map(runtime, monkeypatch):
    calls = []
    def dp(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(type_dict={"H": 0, "O": 1})
    monkeypatch.setitem(sys.modules, "deepmd.calculator", SimpleNamespace(DP=dp))
    _, info = load_model({"kind": "deepmd", "path": str(runtime), "head": "water"})
    assert calls == [{"model": str(runtime), "head": "water"}]
    assert info["atomic_numbers"] == [1, 8] and info["head_or_task"] == "water"


@pytest.mark.parametrize("header", ["nep4_dipole 1 H", "nep4_polarizability 1 H", "nep4 2 H"])
def test_nep_rejects_property_models_and_malformed_element_lists(runtime, monkeypatch, header):
    runtime.write_text(header+"\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "calorine.calculators", SimpleNamespace(CPUNEP=lambda path: pytest.fail("not an energy model")))
    with pytest.raises(ValueError, match="NEP energy"):
        load_model({"kind": "nep", "path": str(runtime)})


def test_nep_energy_file_is_loaded_explicitly_without_torch_tuning(runtime, monkeypatch):
    runtime.write_text("nep4_zbl 2 H Ag\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "calorine.calculators", SimpleNamespace(CPUNEP=lambda path: path))
    calculator, info = load_model({"kind": "nep", "path": str(runtime)})
    assert calculator == str(runtime) and info["atomic_numbers"] == [1, 47]
    assert not info["supports_thread_tuning"]
