"""Offline checkpoint and adapter fingerprints, also usable on Python 3.10."""

import hashlib
from pathlib import Path


MATGL_FILES = ("model.json", "model.pt", "state.pt")


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def checkpoint_present(config):
    path = Path(config["path"]).expanduser()
    if config.get("kind") == "public_catalog":
        from .catalog_models import resolve_catalog_model
        try:
            resolved = resolve_catalog_model(config["catalog_root"], config["weight_ref"], verify_weights=False)
            return resolved["file_present"] and path.resolve() == Path(resolved["path"])
        except (OSError, ValueError, KeyError):
            return False
    if config.get("kind") == "shared_umlp" and config.get("adapter") == "m3gnet":
        return path.is_dir() and all((path / name).is_file() for name in MATGL_FILES)
    return path.is_file()


def tree_digest(root, paths):
    """Bind relative filenames and file contents, independent of root location."""
    result = hashlib.sha256()
    for path in sorted(paths):
        name = path.relative_to(root).as_posix().encode("utf-8")
        result.update(len(name).to_bytes(8, "big"))
        result.update(name)
        result.update(bytes.fromhex(file_digest(path)))
    return result.hexdigest()


def checkpoint_digest(path):
    path = Path(path).expanduser()
    if path.is_dir():
        paths = [path / name for name in MATGL_FILES]
        if not all(p.is_file() for p in paths):
            raise ValueError("MatGL 本地目录缺少 model.json / model.pt / state.pt。")
        return tree_digest(path, paths)
    return file_digest(path)


def adapter_digest(root):
    root = Path(root).expanduser().resolve(strict=True)
    package = root / "umlp"
    if not (package / "registry.py").is_file() or not (package / "backends/base.py").is_file():
        raise ValueError("共享适配器目录缺少 umlp 注册表或后端。")
    paths = list(package.rglob("*.py"))
    vendor = root / "vendor-prophet"
    if vendor.is_dir():
        paths.extend(vendor.rglob("*.py"))
    return tree_digest(root, paths)
