"""Enable the official zh-CN resources in the pinned English Ketcher build.

The standalone asset is English-only. This adapter adds the same resource
table and supported-language entry as the upstream multilingual build. No
labels are translated by inspecting or rewriting DOM content.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path


LANGUAGES = {"zh-CN": "简体中文", "en": "English"}
BUNDLE = "static/js/main.63a73984.js"
BUNDLE_SHA256 = "76b331c35dd3f013d8701b2e8e540c0fcb42c45aeef96f40bd1d5d0e80423728"
MARKER = "r.Ay.isInitialized||(r.Ay.use(Jn)"
RESOURCE_DIR = Path(__file__).with_name("assets") / "ketcher" / "locales" / "zh-CN"
SOURCE_BLOBS = {
    "common": "19eade47de0a585b61316458246d64c083d6821f",
    "toolbar": "0efda991abdad37ae246949fb07e3e8a25808b4f",
    "toolbars": "f7bf30095751f55fa430024b4a61c5c1e72b399d",
    "dialogs": "ce95a98cdff0b8fa3069c44098e2b2d8df3e3ec8",
    "components": "b4e41ef2b6bc6413dda8b2fee9aadb88b86ecee1",
    "settings": "363ebfd1819cbcfeec73e350fdc9f98f89c9de05",
}


def preferences_path(directory):
    return Path(directory).parent / "ketcher-preferences.json"


def stored_language(directory):
    try:
        code = json.loads(preferences_path(directory).read_text(encoding="utf-8")).get("language")
        return code if code in LANGUAGES else "zh-CN"
    except (OSError, ValueError, TypeError):
        return "zh-CN"


def save_language(directory, code):
    if code not in LANGUAGES:
        raise ValueError("绘图语言须为简体中文或 English。")
    from .task_store import atomic_json
    atomic_json(preferences_path(directory), {"schema_version": "ketcher-preferences-1", "language": code})


@lru_cache(maxsize=1)
def official_resources():
    resources = {}
    for name, digest in SOURCE_BLOBS.items():
        raw = (RESOURCE_DIR / (name + ".json")).read_bytes()
        blob = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
        if hashlib.sha1(blob).hexdigest() != digest:
            raise ValueError("Ketcher 官方中文资源校验不符。")
        resources[name] = json.loads(raw)
    return resources


@lru_cache(maxsize=1)
def bilingual_bundle(content):
    if hashlib.sha256(content).hexdigest() != BUNDLE_SHA256:
        raise ValueError("Ketcher 国际化适配器与绘图组件版本不符。")
    source = content.decode("utf-8")
    if source.count(MARKER) != 1:
        raise ValueError("Ketcher 国际化入口不匹配。")
    resources = json.dumps(official_resources(), ensure_ascii=False, separators=(",", ":"))
    adapter = (
        'Eh["zh-CN"]=' + resources + ';Mh.push({code:"zh-CN",label:"简体中文"});'
        'window.aeKetcherLanguage={change:(lng)=>r.Ay.changeLanguage(lng),current:()=>r.Ay.language};'
        'r.Ay.on("languageChanged",lng=>window.parent.postMessage({eventType:"ae-language",language:lng},location.origin));'
    )
    return source.replace(MARKER, adapter + MARKER).encode("utf-8")
