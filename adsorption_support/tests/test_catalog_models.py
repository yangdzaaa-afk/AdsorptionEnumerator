"""Public catalogs stay explicit, fingerprinted and independent of ML imports."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from adsorption_support.catalog_models import CatalogWeightError, build_catalog, load_catalog, resolve_catalog_model
from adsorption_support.model_artifacts import file_digest, tree_digest


def test_missing_metadata_only_and_full_weight_failure_have_the_same_explicit_state(installed):
    installed["path"].unlink()
    result = resolve(installed, verify_weights=False)
    assert result["validation_state"] == "weights_missing"
    assert result["file_present"] is False and result["metadata_verifiable"] is True
    with pytest.raises(CatalogWeightError) as caught:
        resolve(installed)
    assert caught.value.validation_state == "weights_missing"
    assert caught.value.file_present is False and caught.value.metadata_verifiable is True


def test_unreadable_weights_are_not_corrupt_metadata_or_confirmed_missing(installed, monkeypatch):
    from adsorption_support import catalog_models
    original = catalog_models.file_digest

    def read(path):
        if Path(path) == installed["path"]:
            raise PermissionError("synthetic unreadable weight")
        return original(path)

    monkeypatch.setattr(catalog_models, "file_digest", read)
    with pytest.raises(CatalogWeightError) as caught:
        resolve(installed)
    assert caught.value.validation_state == "weights_unverifiable"
    assert caught.value.file_present is True and caught.value.metadata_verifiable is True


def test_unstatable_weight_does_not_assert_absence(installed, monkeypatch):
    original = Path.stat

    def status(path, *args, **kwargs):
        if path == installed["path"]:
            raise PermissionError("synthetic stat failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", status)
    with pytest.raises(CatalogWeightError) as caught:
        resolve(installed)
    assert caught.value.validation_state == "weights_unverifiable"
    assert caught.value.file_present is None and caught.value.metadata_verifiable is True


@pytest.fixture
def installed(tmp_path):
    platform = tmp_path / "platform"
    root = platform / "extensions/shared-models"
    (root / "bin").mkdir(parents=True)
    (root / "code").mkdir()
    adapter = root / "code/public_models.py"
    adapter.write_text(
        "def calculator(name, device='cpu', charge=0, multiplicity=1, modal=None):\n"
        "    return dict(name=name, device=device, charge=charge, multiplicity=multiplicity, modal=modal)\n",
        encoding="utf-8",
    )
    wrapper = root / "bin/materials-python"
    wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    wrapper.chmod(0o755)
    path = platform / "models/sevennet/test/model.pth"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"nonphysical checkpoint fixture")
    row = {"weight_ref": "7net-test", "model_id": "sevennet", "variant": "generic",
           "runtime": "materials", "relative_path": path.relative_to(platform).as_posix(),
           "weights_sha256": file_digest(path), "status": "passed", "dtype": "float32",
           "model_modal": "mpa", "runtime_device": "cpu"}
    catalog = {"schema_version": "shared-model-catalog-1", "installation_date": "2026-12-04",
               "models": [row], "files": [{"path": row["relative_path"],
                                             "sha256": file_digest(path), "bytes": path.stat().st_size}]}

    def save():
        (root / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")

    save()
    return {"root": root, "platform": platform, "path": path, "adapter": adapter,
            "wrapper": wrapper, "catalog": catalog, "entry": row, "save": save}


def resolve(installed, **kwargs):
    return resolve_catalog_model(installed["root"], "7net-test", **kwargs)


@pytest.mark.parametrize("status", ["passed", "failed"])
def test_resolution_separates_declared_status_files_load_and_applicability(installed, status):
    installed["entry"]["status"] = status
    installed["save"]()
    result = resolve(installed)
    assert load_catalog(installed["root"]) == installed["catalog"]
    assert result["path"] == str(installed["path"])
    assert result["python"] == str(installed["wrapper"])
    assert result["platform_root"] == str(installed["platform"])
    assert result["weights_sha256"] == tree_digest(installed["platform"], [installed["path"]])
    assert result["declared_weights_sha256"] == file_digest(installed["path"])
    assert result["weights_sha256"] != result["declared_weights_sha256"]
    assert result["catalog_status"] == status and result["weights_verified"]
    assert result["file_present"] and result["missing_files"] == []
    assert result["package_verified"] is result["load_verified_this_run"] is False
    assert result["applicability_verified"] is result["qualified"] is False
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_metadata_only_resolution_never_reads_weights_and_reports_missing_files(installed, monkeypatch):
    import adsorption_support.catalog_models as catalog_models
    original = catalog_models.file_digest

    def guarded(path):
        assert Path(path) != installed["path"], "metadata inspection must not hash weights"
        return original(path)

    monkeypatch.setattr(catalog_models, "file_digest", guarded)
    result = resolve(installed, verify_weights=False)
    assert result["file_present"] and not result["weights_verified"]
    installed["path"].unlink()
    missing = resolve(installed, verify_weights=False)
    assert missing["weights_sha256"] == result["weights_sha256"]
    assert not missing["file_present"] and missing["missing_files"] == [installed["entry"]["relative_path"]]
    with pytest.raises(ValueError, match="缺失|不存在|完整"):
        resolve(installed)


@pytest.mark.parametrize("change", ["schema", "duplicate_ref", "duplicate_file", "bad_sha", "bad_size"])
def test_malformed_or_ambiguous_catalog_is_rejected(installed, change):
    catalog = installed["catalog"]
    if change == "schema":
        catalog["schema_version"] = "other"
    elif change == "duplicate_ref":
        catalog["models"].append(deepcopy(catalog["models"][0]))
    elif change == "duplicate_file":
        catalog["files"].append(deepcopy(catalog["files"][0]))
    elif change == "bad_sha":
        catalog["files"][0]["sha256"] = "not-a-digest"
    else:
        catalog["files"][0]["bytes"] = True
    installed["save"]()
    with pytest.raises(ValueError):
        load_catalog(installed["root"])


@pytest.mark.parametrize("path", ["../outside.pt", "/tmp/absolute.pt", "models/../outside.pt",
                                  "models\\outside.pt", "models//ambiguous.pt"])
def test_manifest_paths_cannot_escape_or_alias_platform_paths(installed, path):
    installed["catalog"]["files"][0]["path"] = path
    installed["save"]()
    with pytest.raises(ValueError):
        load_catalog(installed["root"])


def test_duplicate_json_keys_are_not_silently_overwritten(installed):
    (installed["root"] / "catalog.json").write_text(
        '{"schema_version":"wrong","schema_version":"shared-model-catalog-1","models":[],"files":[]}',
        encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_catalog(installed["root"])


@pytest.mark.parametrize("target", ["weight", "adapter", "wrapper", "catalog"])
def test_symlinks_must_resolve_inside_their_allowed_root(installed, tmp_path, target):
    paths = {"weight": installed["path"], "adapter": installed["adapter"],
             "wrapper": installed["wrapper"], "catalog": installed["root"] / "catalog.json"}
    selected = paths[target]
    outside = tmp_path / ("outside-" + selected.name)
    outside.write_bytes(selected.read_bytes())
    outside.chmod(0o755)
    selected.unlink()
    selected.symlink_to(outside)
    with pytest.raises(ValueError, match="范围|根目录|越界"):
        resolve(installed, verify_weights=False)


@pytest.mark.parametrize("field,result_key", [
    ("expected_sha256", "weights_sha256"), ("expected_catalog_sha256", "catalog_sha256"),
    ("expected_adapter_sha256", "adapter_sha256"), ("expected_runtime_sha256", "runtime_wrapper_sha256"),
])
def test_explicit_pins_must_match_even_for_metadata_only_inspection(installed, field, result_key):
    result = resolve(installed)
    assert resolve(installed, **{field: result[result_key]}, verify_weights=False)[result_key] == result[result_key]
    with pytest.raises(ValueError, match="散列"):
        resolve(installed, **{field: "0" * 64}, verify_weights=False)


@pytest.mark.parametrize("field", ["path", "python"])
def test_explicit_paths_must_match_catalog_resolution(installed, field):
    result = resolve(installed)
    assert resolve(installed, **{field: result[field]})[field] == result[field]
    with pytest.raises(ValueError, match="不一致|不匹配"):
        resolve(installed, **{field: str(installed["root"] / "different")})


@pytest.mark.parametrize("change", ["bytes", "sha"])
def test_weight_manifest_is_verified_before_loading(installed, change):
    if change == "bytes":
        installed["catalog"]["files"][0]["bytes"] += 1
        installed["save"]()
    else:
        content = installed["path"].read_bytes()
        installed["path"].write_bytes(bytes([content[0] ^ 1]) + content[1:])
    with pytest.raises(ValueError, match="大小|长度|散列"):
        resolve(installed)


def test_directory_identity_covers_all_declared_files_without_guessing_platform_digest(installed):
    directory = installed["platform"] / "models/matgl/local"
    directory.mkdir(parents=True)
    paths = []
    for name in ("model.json", "model.pt", "state.pt", "config.json"):
        path = directory / name
        path.write_bytes(name.encode())
        paths.append(path)
    installed["entry"].update(relative_path=directory.relative_to(installed["platform"]).as_posix(),
                              model_id="matgl", weights_sha256="1" * 64)
    installed["catalog"]["files"] = [
        {"path": path.relative_to(installed["platform"]).as_posix(),
         "sha256": file_digest(path), "bytes": path.stat().st_size} for path in reversed(paths)]
    installed["save"]()
    verified = resolve(installed)
    assert verified["weights_sha256"] == tree_digest(installed["platform"], paths)
    assert verified["declared_weights_sha256"] == "1" * 64
    assert resolve(installed, verify_weights=False)["weights_sha256"] == verified["weights_sha256"]
    paths[-1].unlink()
    assert not resolve(installed, verify_weights=False)["file_present"]


def test_aimnet2_requires_its_sibling_configuration_in_the_manifest(installed):
    installed["entry"]["model_id"] = "aimnet2"
    installed["save"]()
    with pytest.raises(ValueError, match="config.json|清单"):
        resolve(installed)
    path = installed["path"].with_name("config.json")
    path.write_text("{}", encoding="utf-8")
    installed["catalog"]["files"].append({"path": path.relative_to(installed["platform"]).as_posix(),
                                           "sha256": file_digest(path), "bytes": path.stat().st_size})
    installed["save"]()
    assert len(resolve(installed)["manifest"]) == 2


def test_adapter_identity_covers_helper_sources_but_not_bytecode(installed):
    before = resolve(installed, verify_weights=False)
    helper = installed["root"] / "code/helper.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    changed = resolve(installed, verify_weights=False)
    assert changed["adapter_sha256"] != before["adapter_sha256"]
    cache = installed["root"] / "code/__pycache__"
    cache.mkdir()
    (cache / "helper.pyc").write_bytes(b"ignored")
    assert resolve(installed, verify_weights=False)["adapter_sha256"] == changed["adapter_sha256"]


def test_builder_calls_the_public_factory_and_keeps_load_separate_from_domain(installed, monkeypatch):
    monkeypatch.setattr("adsorption_support.catalog_models.importlib.metadata.version", lambda package: "test-version")
    calculator, identity = build_catalog({"catalog_root": str(installed["root"]), "weight_ref": "7net-test"})
    assert calculator == {"name": "7net-test", "device": "cpu", "charge": 0, "multiplicity": 1, "modal": "mpa"}
    assert identity["checkpoint_sha256"] == resolve(installed)["weights_sha256"]
    assert identity["package"] == "sevenn" and identity["package_version"] == "test-version"
    assert identity["load_verified_this_run"] and identity["weights_verified"]
    assert identity["atomic_numbers"] is None and not identity["supports_thread_tuning"]
    assert not identity["qualified"] and not identity["applicability_verified"]


def test_builder_does_not_write_bytecode_into_the_shared_source_tree(installed):
    build_catalog({"catalog_root": str(installed["root"]), "weight_ref": "7net-test"})
    assert not list((installed["root"] / "code").rglob("*.pyc"))


@pytest.mark.parametrize("target", ["adapter", "wrapper"])
def test_required_code_and_runtime_wrapper_must_be_installed(installed, target):
    installed[target].unlink()
    with pytest.raises(ValueError, match="缺失|不存在"):
        resolve(installed, verify_weights=False)


@pytest.mark.parametrize("runtime", ["../outside", "/absolute", "materials/python", "materials python"])
def test_runtime_names_cannot_select_a_command_or_escape_bin(installed, runtime):
    installed["entry"]["runtime"] = runtime
    installed["save"]()
    with pytest.raises(ValueError, match="runtime"):
        load_catalog(installed["root"])


def test_unknown_reference_or_unlisted_weights_cannot_be_resolved(installed):
    with pytest.raises(ValueError, match="不存在"):
        resolve_catalog_model(installed["root"], "missing", verify_weights=False)
    installed["catalog"]["files"] = []
    installed["save"]()
    with pytest.raises(ValueError, match="清单"):
        resolve(installed, verify_weights=False)


@pytest.mark.parametrize("override", [{"enabled": False}, {"device": "cuda"}, {"charge": 1}, {"multiplicity": 3}])
def test_builder_rejects_disabled_or_unsupported_calculation_requests(installed, override):
    with pytest.raises(ValueError):
        build_catalog({"catalog_root": str(installed["root"]), "weight_ref": "7net-test", **override})


def test_catalog_inspection_imports_no_scientific_runtime():
    root = Path(__file__).resolve().parents[2]
    source = (f"import sys; sys.path.insert(0, {str(root)!r}); "
              "import adsorption_support.catalog_models; "
              "assert not {'numpy', 'torch', 'ase', 'rdkit', 'mace', 'matgl'} & sys.modules.keys()")
    completed = subprocess.run([sys.executable, "-I", "-B", "-c", source],
                               capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
