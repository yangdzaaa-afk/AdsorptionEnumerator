"""Import a public catalog as explicit, frozen model configurations."""

from copy import deepcopy
from pathlib import Path

from .backend_config import BackendOptions
from .catalog_models import load_catalog, resolve_catalog_model


def catalog_configurations(root, container_runtimes=None):
    """Read metadata only; installing or loading models is never an import step."""
    root = str(Path(root).expanduser().resolve(strict=True))
    models = []
    for entry in load_catalog(root)["models"]:
        resolved = resolve_catalog_model(root, entry["weight_ref"], verify_weights=False)
        if not resolved["file_present"]:
            raise ValueError("公共目录权重不完整：" + entry["weight_ref"])
        model = {"kind": "public_catalog", "name": "公共目录 · " + entry["weight_ref"],
            "catalog_root": root, "weight_ref": entry["weight_ref"],
            "path": resolved["path"], "python": resolved["python"],
            "expected_catalog_sha256": resolved["catalog_sha256"],
            "expected_adapter_sha256": resolved["adapter_sha256"],
            "expected_runtime_sha256": resolved["runtime_wrapper_sha256"],
            "expected_sha256": resolved["weights_sha256"], "device": "cpu",
            "dtype": entry.get("dtype", "float32"), "threads": 1, "timeout": 300,
            "profile": "public-catalog-unqualified",
            "scope": "公共目录已登记；吸附界面适用域需单独核实"}
        if container_runtimes is not None:
            if resolved["runtime"] not in container_runtimes:
                raise ValueError("缺少容器运行环境配置：" + resolved["runtime"])
            model["container_runtime"] = deepcopy(container_runtimes[resolved["runtime"]])
        if entry.get("status") != "passed":
            model.update(enabled=False, disabled_reason="公共目录尚无通过的安装运行验收记录。")
        models.append(model)
    return BackendOptions.from_dict({"models": models}).models


def merge_catalog(backend, root, container_runtimes=None):
    """Preserve existing models and policies; reject silent identity replacement."""
    result = BackendOptions.from_dict(deepcopy(backend)).as_dict()
    additions = catalog_configurations(root, container_runtimes)
    existing = {(str(Path(m["catalog_root"]).expanduser().resolve()), m["weight_ref"]): m
                for m in result["models"] if m["kind"] == "public_catalog"}
    for model in additions:
        old = existing.get((model["catalog_root"], model["weight_ref"]))
        if old:
            fields = ("path", "python", "expected_sha256", "expected_catalog_sha256",
                      "expected_adapter_sha256", "expected_runtime_sha256")
            if (any(old.get(key) != model[key] for key in fields)
                    or container_runtimes is not None and old.get("container_runtime") != model.get("container_runtime")):
                raise ValueError("已登记模型身份已改变，需单独复验后重新登记：" + model["weight_ref"])
            continue
        result["models"] = (*result["models"], model)
    return BackendOptions.from_dict(result).as_dict()
