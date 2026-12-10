"""Read and reuse an explicit local public-model catalog without ML imports.

The catalog lives at PLATFORM/extensions/shared-models/catalog.json. Merely
inspecting it never imports a calculator, starts its runtime or reads weights.
Only ``build_catalog`` invokes the pinned public factory in its worker process.
Catalog validation status is historical metadata, never an adsorption domain.
"""

from copy import deepcopy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import sys

from .model_artifacts import file_digest, tree_digest


SCHEMA_VERSION = "shared-model-catalog-1"
WEIGHTS_DIGEST_ALGORITHM = "catalog-manifest-tree-sha256-1"
PACKAGES = {"sevennet": "sevenn", "mattersim": "mattersim", "mace": "mace-torch",
            "matgl": "matgl", "aimnet2": "aimnet", "orb": "orb-models", "upet": "upet"}


class CatalogWeightError(ValueError):
    """Metadata is readable; weight presence and verification remain separate."""

    def __init__(self, message, state, *, file_present=True):
        super().__init__(message)
        self.validation_state = state
        self.file_present = False if state == "weights_missing" else file_present
        self.metadata_verifiable = True


def _weight_present(path, *, directory=False):
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        raise CatalogWeightError("无法确认权重路径的文件状态。", "weights_unverifiable", file_present=None) from error
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise CatalogWeightError("权重路径的文件/目录类型与清单不符。", "weights_integrity_failed")
    return True


class _ImportPath(str):
    """An owned temporary path, distinct from an equal caller-owned string."""


def _text(value, label):
    if (not isinstance(value, str) or not value or value != value.strip()
            or any(ord(character) < 32 for character in value)):
        raise ValueError(f"{label} 必须为明确的非空字符串。")
    return value


def _sha(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} 必须为小写 SHA256 散列。")
    return value


def _relative(value):
    value = _text(value, "清单相对路径")
    path = PurePosixPath(value)
    if ("\\" in value or path.is_absolute() or PureWindowsPath(value).drive
            or not path.parts or ".." in path.parts or path.as_posix() != value):
        raise ValueError("清单路径必须为根目录范围内且无歧义的相对路径。")
    return value


def _inside(root, relative):
    relative = _relative(relative)
    try:
        result = (root / relative).resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError("清单路径不能解析为根目录范围内的文件。") from error
    if not result.is_relative_to(root):
        raise ValueError("清单路径或符号链接越界，超出允许的根目录范围。")
    return result


def _layout(root):
    try:
        root = Path(root).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("公共模型目录根路径不存在或无法解析。") from error
    if not root.is_dir() or len(root.parents) < 2:
        raise ValueError("公共模型目录需要 PLATFORM/extensions/shared-models 布局。")
    return root, root.parents[1]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"模型清单 JSON 包含重复字段：{key}")
        result[key] = value
    return result


def _finite_json(value):
    raise ValueError(f"模型清单不接受非有限数：{value}")


def load_catalog(root):
    """Validate metadata and bounded paths, without requiring installed weights.

    Runtime wrappers and selected-file integrity are checked by resolution.
    All unknown metadata is preserved, including status and validation notes.
    """
    root, platform = _layout(root)
    catalog = _inside(root, "catalog.json")
    try:
        data = json.loads(catalog.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_finite_json)
    except OSError as error:
        raise ValueError("公共模型 catalog.json 不存在或不可读。") from error
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"公共模型清单 schema_version 必须为 {SCHEMA_VERSION}。")
    if not isinstance(data.get("models"), list) or not isinstance(data.get("files"), list):
        raise ValueError("公共模型清单需要 models 与 files 列表。")
    references, files = set(), set()
    for entry in data["models"]:
        if not isinstance(entry, dict):
            raise ValueError("公共模型条目必须为字典。")
        for key in ("weight_ref", "model_id", "variant", "runtime", "status"):
            _text(entry.get(key), key)
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", entry["runtime"]) is None:
            raise ValueError("公共模型 runtime 必须为明确的本地运行库名称。")
        if entry["weight_ref"] in references:
            raise ValueError("公共模型清单 weight_ref 重复。")
        references.add(entry["weight_ref"])
        _sha(entry.get("weights_sha256"), "声明的权重散列")
        _inside(platform, entry.get("relative_path"))
    for entry in data["files"]:
        if not isinstance(entry, dict):
            raise ValueError("公共模型文件清单条目必须为字典。")
        path = _relative(entry.get("path"))
        if path in files:
            raise ValueError("公共模型文件清单路径重复。")
        files.add(path)
        _inside(platform, path)
        _sha(entry.get("sha256"), "文件清单散列")
        size = entry.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("文件清单 bytes 必须为非负整数。")
    return data


def _adapter_identity(root):
    code = _inside(root, "code")
    adapter = _inside(root, "code/public_models.py")
    if not code.is_dir() or not adapter.is_file():
        raise ValueError("公共模型适配器 code/public_models.py 缺失。")
    paths = []
    for path in code.rglob("*"):
        _inside(root, path.relative_to(root).as_posix())
        # pathlib does not walk linked directories; silently omitting their
        # imported sources would give an incomplete adapter fingerprint.
        if path.is_symlink() and path.is_dir():
            raise ValueError("公共适配器源码目录不支持未展开的符号链接目录。")
        if path.is_file() and path.suffix == ".py":
            paths.append(path)
    return adapter, tree_digest(root, paths)


def _selected_manifest(data, entry):
    relative = entry["relative_path"]
    by_path = {row["path"]: row for row in data["files"]}
    nested = [path for path in by_path if path.startswith(relative + "/")]
    is_directory = relative not in by_path
    if nested and not is_directory:
        raise ValueError("模型文件清单同时将权重路径声明为文件和目录。")
    selected = nested if is_directory else [relative]
    if not selected:
        raise ValueError("所选模型的权重文件未完整登记在 files 清单中。")
    if entry["model_id"] in {"aimnet2", "aimnet"} and not is_directory:
        companion = (PurePosixPath(relative).parent / "config.json").as_posix()
        if companion not in by_path:
            raise ValueError("AIMNet2 权重需要同级 config.json 的完整文件清单。")
        selected.append(companion)
    return [{key: by_path[path][key] for key in ("path", "sha256", "bytes")}
            for path in sorted(set(selected))], is_directory


def _manifest_identity(manifest):
    """Use model_artifacts.tree_digest framing with already declared hashes.

    Verification compares every declared SHA and byte count to its real file,
    so successful metadata-only and verified resolutions have one identity.
    This deliberately does not guess the platform's directory aggregation.
    """
    result = hashlib.sha256()
    for row in manifest:
        name = row["path"].encode("utf-8")
        result.update(len(name).to_bytes(8, "big"))
        result.update(name)
        result.update(bytes.fromhex(row["sha256"]))
    return result.hexdigest()


def _check_pin(expected, actual, label):
    if expected is not None and _sha(expected, label) != actual:
        raise ValueError(f"{label} 与注册记录不一致。")


def _check_path(configured, actual, label):
    if configured is not None and Path(configured).expanduser().resolve() != actual:
        raise ValueError(f"配置的{label}与公共模型清单解析路径不一致。")


class CatalogSnapshot:
    """One operation's read-only metadata; workers still verify afresh.

    Source and directory stat signatures guard this snapshot against changes.
    Each requested weight verification always reads the selected files.
    """

    def __init__(self, root):
        self.root, self.platform = _layout(root)
        catalog_path = _inside(self.root, "catalog.json")
        code = _inside(self.root, "code")
        paths = [catalog_path, code, *code.rglob("*")]
        self._signatures = {path: self._signature(path) for path in paths}
        self._data = load_catalog(self.root)
        self.catalog_hash = file_digest(catalog_path)
        self.adapter, self.adapter_hash = _adapter_identity(self.root)
        self._entries = {entry["weight_ref"]: entry for entry in self._data["models"]}
        self._wrappers = {}
        self._weight_verifications = 0
        self._guard()

    @staticmethod
    def _signature(path):
        stat = path.stat()
        link = path.lstat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                link.st_ino, link.st_mtime_ns, link.st_ctime_ns)

    def _guard(self):
        try:
            changed = any(self._signature(path) != signature for path, signature in self._signatures.items())
        except OSError as error:
            raise ValueError("公共目录快照中的文件已改变或缺失。") from error
        if changed:
            raise ValueError("公共目录快照中的文件已改变，需重新核验。")

    @property
    def entries(self):
        return deepcopy(self._data["models"])

    def summary(self):
        return {"catalog_root": str(self.root), "metadata_parses": 1, "adapter_fingerprints": 1,
                "runtime_fingerprints": len(self._wrappers), "weight_verifications": self._weight_verifications,
                "cache_scope": "this_operation_only", "worker_reverification_required": True}

    def resolve(self, weight_ref, *, verify_weights=True, path=None, python=None,
                expected_sha256=None, expected_catalog_sha256=None,
                expected_adapter_sha256=None, expected_runtime_sha256=None):
        self._guard()
        if not isinstance(verify_weights, bool):
            raise ValueError("verify_weights 必须为布尔值。")
        weight_ref = _text(weight_ref, "weight_ref")
        entry = self._entries.get(weight_ref)
        if entry is None:
            raise ValueError(f"公共模型清单中不存在 weight_ref：{weight_ref}")
        root, platform = self.root, self.platform
        wrapper = _inside(root, f"bin/{entry['runtime']}-python")
        if not wrapper.is_file() or not os.access(wrapper, os.X_OK):
            raise ValueError("公共模型 runtime/bin 解释器包装不存在或不可执行。")
        if wrapper not in self._wrappers:
            self._signatures[wrapper] = self._signature(wrapper)
            self._wrappers[wrapper] = file_digest(wrapper)
            self._guard()
        weights = _inside(platform, entry["relative_path"])
        _check_path(path, weights, "权重路径")
        _check_path(python, wrapper, "解释器路径")
        manifest, directory = _selected_manifest(self._data, entry)
        weights_hash = _manifest_identity(manifest)
        _check_pin(expected_catalog_sha256, self.catalog_hash, "模型清单散列")
        _check_pin(expected_adapter_sha256, self.adapter_hash, "公共适配器散列")
        _check_pin(expected_runtime_sha256, self._wrappers[wrapper], "运行库包装散列")
        _check_pin(expected_sha256, weights_hash, "权重清单内容散列")
        missing = [row["path"] for row in manifest if not _weight_present(_inside(platform, row["path"]))]
        present = _weight_present(weights, directory=directory) and not missing
        if verify_weights:
            if not present:
                raise CatalogWeightError("公共模型本地权重缺失或文件清单不完整。", "weights_missing")
            for row in manifest:
                actual = _inside(platform, row["path"])
                try:
                    before = self._signature(actual)
                    if actual.stat().st_size != row["bytes"]:
                        raise CatalogWeightError(f"公共模型文件大小与清单不一致：{row['path']}", "weights_integrity_failed")
                    if file_digest(actual) != row["sha256"] or self._signature(actual) != before:
                        raise CatalogWeightError(f"公共模型文件散列与清单不一致：{row['path']}", "weights_integrity_failed")
                except FileNotFoundError as error:
                    raise CatalogWeightError(f"核验时权重文件消失：{row['path']}", "weights_missing") from error
                except OSError as error:
                    raise CatalogWeightError(f"权重文件存在但无法读取核验：{row['path']}", "weights_unverifiable") from error
            self._weight_verifications += 1
        self._guard()
        return {"entry": deepcopy(entry), "catalog_root": str(root), "platform_root": str(platform),
                "catalog_path": str(root / "catalog.json"), "path": str(weights), "python": str(wrapper),
                "runtime": entry["runtime"], "catalog_sha256": self.catalog_hash,
                "adapter_path": str(self.adapter), "adapter_sha256": self.adapter_hash,
                "runtime_wrapper_sha256": self._wrappers[wrapper], "weights_sha256": weights_hash,
                "declared_weights_sha256": entry["weights_sha256"],
                "weights_digest_algorithm": WEIGHTS_DIGEST_ALGORITHM, "manifest": manifest,
                "file_present": bool(present), "missing_files": missing,
                "validation_state": "weights_missing" if not present else "verified" if verify_weights else "present_unverified",
                "metadata_verifiable": True,
                "weights_verified": verify_weights, "package_verified": False,
                "load_verified_this_run": False, "applicability_verified": False,
                "catalog_status": entry["status"], "qualified": False}


def resolve_catalog_model(root, weight_ref, *, verify_weights=True, path=None, python=None,
                          expected_sha256=None, expected_catalog_sha256=None,
                          expected_adapter_sha256=None, expected_runtime_sha256=None):
    """Resolve a single catalog identity; only explicit verification reads weights.

    ``expected_sha256`` pins the selected manifest's path/content identity,
    not ``entry.weights_sha256``. Missing weights are reported in metadata-only
    mode. Adapter and executable wrapper availability remain mandatory.
    """
    return CatalogSnapshot(root).resolve(weight_ref, verify_weights=verify_weights, path=path, python=python,
        expected_sha256=expected_sha256, expected_catalog_sha256=expected_catalog_sha256,
        expected_adapter_sha256=expected_adapter_sha256, expected_runtime_sha256=expected_runtime_sha256)


def build_catalog(config):
    """Build through the one pinned public factory; never install or download.

    Called inside the explicitly selected runtime by the application's worker.
    A built calculator is still not an independently qualified interface model.
    """
    if (not config.get("enabled", True) or config.get("device", "cpu") != "cpu"
            or config.get("charge", 0) != 0 or config.get("multiplicity", 1) != 1):
        raise ValueError("公共模型需要启用的本地 CPU、净电荷 0 和多重度 1 配置。")
    pins = {key: config.get(key) for key in ("path", "python", "expected_sha256", "expected_catalog_sha256",
                                            "expected_adapter_sha256", "expected_runtime_sha256")}
    resolved = resolve_catalog_model(config["catalog_root"], config["weight_ref"], **pins)
    entry = resolved["entry"]
    adapter = Path(resolved["adapter_path"])
    module_name = "_adsorption_public_catalog_" + hashlib.sha256(
        (str(adapter) + "\0" + resolved["adapter_sha256"]).encode("utf-8")).hexdigest()
    spec = importlib.util.spec_from_file_location(module_name, adapter)
    if spec is None or spec.loader is None:
        raise ValueError("公共模型适配器无法作为本地 Python 模块加载。")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    code = _ImportPath(adapter.parent)
    sys.path.insert(0, code)
    try:
        # Execute the fingerprinted source, never an unbound stale .pyc, and
        # avoid writing bytecode into an administrator's shared installation.
        exec(compile(adapter.read_bytes(), str(adapter), "exec"), module.__dict__)
        factory = getattr(module, "calculator", None)
        if not callable(factory):
            raise ValueError("公共模型适配器缺少 calculator 接口。")
        calculator = factory(entry["weight_ref"], device="cpu", charge=0, multiplicity=1,
                             modal=entry.get("model_modal"))
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        for index, value in enumerate(sys.path):
            if value is code:
                del sys.path[index]
                break
    package = PACKAGES.get(entry["model_id"], entry["model_id"])
    try:
        package_version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        package_version = None
    identity = {**resolved, "name": config.get("name", entry["weight_ref"]), "kind": "public_catalog",
                "checkpoint": resolved["path"], "checkpoint_sha256": resolved["weights_sha256"],
                "weight_ref": entry["weight_ref"], "model_id": entry["model_id"], "variant": entry["variant"],
                "package": package, "package_version": package_version,
                "package_verified": package_version is not None, "load_verified_this_run": True,
                "head_or_task": entry.get("model_modal") or entry["variant"],
                "device": "cpu", "dtype": entry.get("dtype", "model-defined"), "atomic_numbers": None,
                "energy_units": "eV", "force_units": "eV/angstrom", "charge_spin_conditioned": False,
                "supports_thread_tuning": False, "validation_evidence": []}
    return calculator, identity


def validate_container_runtime(value):
    """Validate an explicit alternative for a caller already in its container."""
    if (not isinstance(value, dict) or set(value) != {"container", "python", "environment"}
            or not isinstance(value["environment"], dict)
            or set(value["environment"]) - {"LD_LIBRARY_PATH", "LD_PRELOAD", "DGLBACKEND"}):
        raise ValueError("container_runtime 需要 container/python/environment，环境仅支持 LD_LIBRARY_PATH/LD_PRELOAD/DGLBACKEND。")
    for key in ("container", "python"):
        if not Path(_text(value[key], key)).is_absolute():
            raise ValueError("容器运行配置需要绝对路径。")
    for key, text in value["environment"].items():
        _text(text, key)
    return deepcopy(value)


def catalog_worker_runtime(config, resolved, environment):
    """Select the public wrapper or a declared interpreter in this exact image.

    A nested Singularity launch is unavailable in some minimal images. The
    alternative is explicit deployment configuration copied from the public
    wrapper's environment, not shell parsing or a guessed interpreter.
    """
    declared = config.get("container_runtime")
    current = environment.get("SINGULARITY_CONTAINER") or environment.get("APPTAINER_CONTAINER")
    if declared is None or current is None:
        return config["python"], {"mode": "public_wrapper", "python": config["python"]}
    declared = validate_container_runtime(declared)
    if Path(current).resolve() != Path(declared["container"]).resolve():
        raise ValueError("当前容器与公共模型登记的容器运行配置不匹配。")
    expected = Path(resolved["catalog_root"]) / "envs" / resolved["runtime"] / "bin/python"
    interpreter = Path(declared["python"])
    # Preserve the venv interpreter path rather than resolving its symlink.
    if interpreter.absolute() != expected.absolute() or not interpreter.is_file():
        raise ValueError("容器内解释器必须是所选公共模型的已登记运行环境。")
    environment.update(declared["environment"])
    environment["UMLP_RUNTIME"] = resolved["runtime"]
    return str(interpreter), {"mode": "declared_existing_container", **declared,
                              "public_wrapper_sha256": resolved["runtime_wrapper_sha256"]}
