"""Paths belonging to a movable, self-contained release; never installs packages."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def manifest():
    path = ROOT / "bundle.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "adsorption-bundle-1":
        raise ValueError("程序发行包清单无效，请重新复制完整程序。")
    return data


def native_editor():
    data = manifest()
    if data is None:
        return None
    path = (ROOT / data["native_editor"]).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError("程序包中的绘图宿主缺失，请重新复制完整程序。")
    if hashlib.sha256(path.read_bytes()).hexdigest() != data.get("native_editor_sha256"):
        raise ValueError("程序包中的绘图宿主校验不符，请重新复制完整程序。")
    return path
