"""Release dependency closure and native host must be local and relocatable."""
from types import SimpleNamespace
import json
import hashlib

import pytest

from tools.bundle_environment import dependency_closure


def dist(name, version="1.0", requires=()):
    return SimpleNamespace(metadata={"Name": name}, version=version, requires=requires)


def test_bundle_closure_keeps_extras_markers_and_exact_compatible_versions():
    root = dist("root", requires=["child>=2", "feature; extra == 'draw'", "other; sys_platform == 'not-a-platform'"])
    child, feature = dist("child", "2.0"), dist("feature")
    plain = dependency_closure(["root"], [root, child, feature])
    assert set(plain) == {"root", "child"}
    with_extra = dependency_closure(["root", "root[draw]"], [root, child, feature])
    assert set(with_extra) == {"root", "child", "feature"}
    with pytest.raises(ValueError, match="Incompatible"):
        dependency_closure(["root"], [root, dist("child", "1.0")])


def test_catkit_adapter_does_not_pull_obsolete_database_workflow_dependencies():
    needs = ["ase", "numpy", "networkx", "spglib", "scipy", "matplotlib"]
    selected = dependency_closure(["CatKit"], [dist("CatKit", "0.5.4", ["fireworks", "cathub"]),
                                               *(dist(name) for name in needs)])
    assert set(selected) == {"catkit", *needs}


def test_bundled_editor_does_not_require_clang_or_a_writable_package(tmp_path, monkeypatch):
    from adsorption_support import bundle_runtime, ketcher_host
    host = tmp_path / "native/editor.dylib"
    host.parent.mkdir()
    host.write_bytes(b"local test host")
    (tmp_path / "bundle.json").write_text(json.dumps({"schema_version": "adsorption-bundle-1",
        "native_editor": "native/editor.dylib", "native_editor_sha256": hashlib.sha256(host.read_bytes()).hexdigest()}),
        encoding="utf-8")
    monkeypatch.setattr(bundle_runtime, "ROOT", tmp_path)
    monkeypatch.setattr(ketcher_host.shutil, "which", lambda *_: pytest.fail("Release invoked a compiler"))
    assert ketcher_host.prepare_webview(tmp_path / "never-created") == host
    assert not (tmp_path / "never-created").exists()
    host.write_bytes(b"changed host")
    with pytest.raises(ValueError, match="校验不符"):
        ketcher_host.prepare_webview(tmp_path / "never-created")


def test_preflight_recognizes_default_isolated_catkit_install(tmp_path, monkeypatch):
    from adsorption_support import workflow
    module = tmp_path / "adsorption_support/workflow.py"
    target = tmp_path / ".backends/catkit/catkit/__init__.py"
    target.parent.mkdir(parents=True)
    target.touch()
    monkeypatch.setattr(workflow, "__file__", str(module))
    monkeypatch.setattr(workflow.importlib.util, "find_spec", lambda *_: None)
    workflow.validate_runtime({"backend": {"site_backends": ["catkit"], "postprocess": False}})


def test_runtime_roots_cannot_be_an_existing_user_environment(tmp_path):
    from tools.bundle_environment import copy_runtime
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "user-file"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        copy_runtime(existing, [])
    assert marker.read_text(encoding="utf-8") == "keep"
