"""Shared adapter provenance, explicit paths and directory-checkpoint identity."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from adsorption_support.backend_config import BackendOptions, load_backend_config
from adsorption_support.model_artifacts import adapter_digest, checkpoint_digest, checkpoint_present
from adsorption_support.shared_models import build_shared


@pytest.fixture
def shared(tmp_path):
    root = tmp_path / "shared-code"
    (root / "umlp/backends").mkdir(parents=True)
    (root / "umlp/registry.py").write_text("# explicitly configured test adapter\n", encoding="utf-8")
    (root / "umlp/backends/base.py").write_text("# test backend\n", encoding="utf-8")
    weight = tmp_path / "explicit.pt"
    weight.write_bytes(b"not a scientific checkpoint")
    return {"kind": "shared_umlp", "adapter": "tece", "adapter_root": str(root),
        "path": str(weight), "device": "cpu"}


@pytest.mark.parametrize("alias", ["tece", "nequix", "prophet", "m3gnet", "dpa4", "equflash"])
def test_shared_builder_uses_only_given_weight_cpu_and_safe_backend_flags(shared, monkeypatch, alias):
    config = {**shared, "adapter": alias}
    if alias == "m3gnet":
        directory = Path(config["path"]).parent / "matgl-dir"
        directory.mkdir()
        for name in ("model.json", "model.pt", "state.pt"):
            (directory / name).write_bytes(name.encode())
        config["path"] = str(directory)
    calls = []
    def build(**kwargs):
        calls.append(kwargs)
        return "test-calculator", SimpleNamespace(backend="tace" if alias == "tece" else alias)
    registry = SimpleNamespace(__file__=str(Path(config["adapter_root"]) / "umlp/registry.py"), build_calculator=build)
    monkeypatch.setitem(sys.modules, "umlp.registry", registry)
    def original(*args, **kwargs):
        pytest.fail("must use the configured offline CPU compatibility path")
    if alias == "nequix":
        monkeypatch.setitem(sys.modules, "nequix.calculator", SimpleNamespace(from_pretrained=original))
    elif alias == "equflash":
        monkeypatch.setitem(sys.modules, "GGNN.model.EquFlashV2.nn.convolution", SimpleNamespace(with_cueq_conv_fusion=original))
    calculator, identity = build_shared(config)
    assert calculator == "test-calculator" and len(calls) == 1
    assert calls[0]["model_path"] == str(Path(config["path"]).resolve())
    assert calls[0]["device"] == "cpu" and calls[0]["model"] == alias
    if alias == "nequix":
        assert calls[0]["backend"] == "torch" and not calls[0]["use_compile"] and not calls[0]["use_kernel"]
        assert sys.modules["nequix.calculator"].from_pretrained is original
    if alias == "prophet":
        assert not calls[0]["use_kernel"]
    if alias == "equflash":
        assert sys.modules["GGNN.model.EquFlashV2.nn.convolution"].with_cueq_conv_fusion is original
    assert identity["adapter_sha256"] == adapter_digest(config["adapter_root"])
    assert not identity["supports_thread_tuning"] if alias == "dpa4" else identity["supports_thread_tuning"]


def test_shared_adapter_hash_detects_modified_registry_and_vendor_code(shared, monkeypatch):
    config = {**shared, "expected_adapter_sha256": adapter_digest(shared["adapter_root"])}
    (Path(shared["adapter_root"]) / "umlp/registry.py").write_text("# changed upstream code\n", encoding="utf-8")
    with pytest.raises(ValueError, match="源码已改变"):
        build_shared(config)
    before = adapter_digest(shared["adapter_root"])
    vendor = Path(shared["adapter_root"]) / "vendor-prophet/prophet"
    vendor.mkdir(parents=True)
    (vendor / "calculator.py").write_text("# explicit vendor implementation\n", encoding="utf-8")
    assert adapter_digest(shared["adapter_root"]) != before


def test_shared_builder_rejects_an_already_imported_registry_from_another_root(shared, monkeypatch):
    monkeypatch.setitem(sys.modules, "umlp.registry", SimpleNamespace(__file__="/different/umlp/registry.py"))
    with pytest.raises(ValueError, match="配置目录以外"):
        build_shared(shared)


def test_directory_fingerprint_binds_all_three_files_and_survives_move(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
        for name in ("model.json", "model.pt", "state.pt"):
            (folder / name).write_bytes(name.encode())
    config = {"kind": "shared_umlp", "adapter": "m3gnet", "path": str(first)}
    assert checkpoint_present(config)
    before = checkpoint_digest(first)
    assert before == checkpoint_digest(second)
    (first / "cache").mkdir()
    (first / "cache/ignored.pyc").write_bytes(b"runtime cache is not a weight")
    assert checkpoint_digest(first) == before
    (first / "state.pt").write_bytes(b"different parameters")
    assert checkpoint_digest(first) != before
    (first / "model.json").unlink()
    assert not checkpoint_present(config)
    with pytest.raises(ValueError, match="缺少"):
        checkpoint_digest(first)
    assert not checkpoint_present({"kind": "mace", "path": str(second)})


def test_shared_configuration_paths_profiles_and_checksums(shared, tmp_path):
    config = deepcopy(shared)
    config.update(profile="umlp-tece-oam", expected_adapter_sha256=adapter_digest(shared["adapter_root"]))
    options = BackendOptions.from_dict({"models": [config]})
    assert options.models[0]["adapter"] == "tece"
    with pytest.raises(ValueError, match="adapter"):
        BackendOptions.from_dict({"models": [{**config, "adapter": "prophet"}]})
    with pytest.raises(ValueError, match="CPU"):
        BackendOptions.from_dict({"models": [{**config, "device": "cuda"}]})
    with pytest.raises(ValueError, match="SHA256"):
        BackendOptions.from_dict({"models": [{**config, "expected_adapter_sha256": "wrong"}]})
    file = tmp_path / "backend.json"
    config.update(adapter_root="shared-code", path="explicit.pt")
    file.write_text(json.dumps({"models": [config]}), encoding="utf-8")
    restored = load_backend_config(file)
    assert restored.models[0]["adapter_root"] == str(tmp_path / "shared-code")
