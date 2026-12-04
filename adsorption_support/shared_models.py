"""Reuse an explicitly configured, fingerprinted uMLPs ASE adapter offline.

This imports calculator builders only. No CLI, scheduler or optimizer runs.
"""

import importlib
import importlib.metadata
import os
from pathlib import Path
import sys

from .model_artifacts import adapter_digest, checkpoint_present


ADAPTERS = {"tece": "tace", "prophet": "prophet-mlip", "nequix": "nequix",
            "m3gnet": "matgl", "dpa4": "deepmd-kit", "equflash": "equflash"}


def build_shared(config):
    alias = config["adapter"]
    if alias not in ADAPTERS or config.get("device", "cpu") != "cpu":
        raise ValueError("共享 uMLPs 适配器需要明确支持的别名和 CPU。")
    if not checkpoint_present(config):
        raise ValueError("共享模型的显式本地权重不完整。")
    root = Path(config["adapter_root"]).expanduser().resolve(strict=True)
    fingerprint = adapter_digest(root)
    if config.get("expected_adapter_sha256") and fingerprint != config["expected_adapter_sha256"]:
        raise ValueError("共享适配器源码已改变，需重新核对运行环境。")
    # Some source packages auto-select CUDA even with CPU-only kernels.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(root))
    registry = importlib.import_module("umlp.registry")
    if not Path(registry.__file__).resolve().is_relative_to(root / "umlp"):
        raise ValueError("导入了配置目录以外的 umlp 注册表。")
    kwargs = {}
    if alias == "nequix":
        kwargs.update(backend="torch", use_kernel=False, use_compile=False)
    elif alias == "prophet":
        kwargs["use_kernel"] = False
    def build():
        return registry.build_calculator(model=alias, model_path=str(Path(config["path"]).resolve()),
            device="cpu", dtype=config.get("dtype", "float64"), **kwargs)
    if alias == "nequix":
        from .nequix_io import from_local
        module = importlib.import_module("nequix.calculator")
        original = module.from_pretrained
        module.from_pretrained = from_local
        try:
            calculator, spec = build()
        finally:
            module.from_pretrained = original
    elif alias == "equflash":
        from .equflash_cpu import indexed_convolution
        module = importlib.import_module("GGNN.model.EquFlashV2.nn.convolution")
        original = module.with_cueq_conv_fusion
        module.with_cueq_conv_fusion = indexed_convolution
        try:
            calculator, spec = build()
        finally:
            module.with_cueq_conv_fusion = original
    else:
        calculator, spec = build()
    if spec.backend not in {alias, "tace" if alias == "tece" else alias}:
        raise ValueError("共享注册表返回了非请求的模型后端。")
    package = ADAPTERS[alias]
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        version = "unpackaged; explicit shared source"
    return calculator, {"adapter": alias, "adapter_root": str(root), "adapter_sha256": fingerprint,
        "compatibility": "nequix_in_memory_io" if alias == "nequix" else
            "equflash_native_cpu_indexing" if alias == "equflash" else None,
        "package": package, "package_version": version, "dtype": "model-defined",
        "supports_thread_tuning": alias != "dpa4", "atomic_numbers": None}
