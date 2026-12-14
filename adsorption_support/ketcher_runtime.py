"""Pinned drawing assets shipped with the application; no runtime downloads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

VERSION = "3.21.0"
ARCHIVE_SHA256 = "215f5ac6cd280342df3ba3a4f8347e9b72c40ec5cc1e1e9fc2751de5b3e5c73c"
BUNDLED_RUNTIME = Path(__file__).with_name("assets") / "ketcher" / "runtime"


def host_cache_path():
    """Only the compiled native adapter belongs in the writable user cache."""
    from .task_store import default_store_path
    return default_store_path().parent / "editors" / "native"


def verified(path):
    try:
        receipt = json.loads((path / "ae-package.json").read_text(encoding="utf-8"))
        if receipt["archive_sha256"] != ARCHIVE_SHA256 or not receipt["files"]:
            return False
        for name, digest in receipt["files"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                return False
            file = path / name
            if file.is_symlink() or not file.is_file():
                return False
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                return False
        return all(name in receipt["files"] for name in ("index.html", "LICENSE", "NOTICE"))
    except (OSError, ValueError, KeyError, TypeError):
        return False



def ensure_runtime(path=None):
    """Read the bundled release directly, including on a first offline launch."""
    target = Path(path) if path is not None else BUNDLED_RUNTIME
    if not verified(target):
        raise ValueError("随程序提供的绘图资源缺失或校验不符，请重新安装完整程序。草稿仍保留。")
    return target
