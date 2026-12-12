"""Portable local task history and reproducible setting reuse (stdlib only)."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

TASK_STORE_VERSION = "adsorption-tasks-2"
SETTINGS_VERSION = "adsorption-settings-3"
TASK_SETTINGS_VERSION = "adsorption-task-settings-2"


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def atomic_json(path, value):
    """Replace a JSON file without leaving a truncated previous record."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_value(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def default_store_path():
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "AdsorptionEnumerator" / "tasks.json"


def _settings(settings):
    values = deepcopy(dict(settings or {}))
    values.update(values.pop("options", {}) or {})
    return values


def default_task_name(settings):
    """Human-readable name independent of output directory uniqueness."""
    values = _settings(settings)
    surface = Path(str(values.get("poscar") or "surface")).expanduser()
    base = surface.parent.name if surface.stem.upper() in {"POSCAR", "CONTCAR"} else surface.stem
    molecule = str(values.get("adsorbate") or "molecule").strip()
    try:
        if Path(molecule).is_file():
            molecule = Path(molecule).stem
    except (OSError, ValueError):
        pass  # A long SMILES/InChI is a molecular identifier, not a path.
    molecule = re.sub(r"^(name|smiles|cas|inchi):", "", molecule, flags=re.IGNORECASE)
    side = {"top": "上表面", "bottom": "下表面", "both": "双面"}.get(values.get("surface_side", "top"), "表面")
    return " · ".join((base or "surface", molecule[:60] or "molecule", side))


def file_label(value):
    """Create a bounded filename valid on macOS and Windows."""
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value)).strip(" .")
    text = re.sub(r"\s+", "_", text)[:96].rstrip(" .") or "task"
    if text.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        text = "task_" + text
    return text


class TaskStore:
    """Explicit writes only; constructing/reading the store creates no files."""

    def __init__(self, path=None):
        self.path = Path(path or default_store_path()).expanduser().resolve()

    def load(self):
        defaults = {"schema_version": TASK_STORE_VERSION, "defaults": {}, "recent_tasks": [], "presets": {}}
        if not self.path.is_file():
            return defaults
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if (not isinstance(value, dict) or value.get("schema_version") != TASK_STORE_VERSION
                    or not isinstance(value.get("defaults", {}), dict)
                    or not isinstance(value.get("recent_tasks", []), list)
                    or not isinstance(value.get("presets", {}), dict)):
                raise ValueError("任务记录格式不受支持；仅支持当前版本，不执行迁移。")
            return {**defaults, **value}
        except (OSError, ValueError, TypeError) as error:
            return {**defaults, "store_error": str(error)}

    def _save(self, value):
        value.pop("store_error", None)
        atomic_json(self.path, value)
        return deepcopy(value)

    def save_defaults(self, settings, *, desktop=None):
        value = self.load()
        value["defaults"] = _json_value(settings)
        if desktop is not None:
            value["desktop"] = _json_value(desktop)
        return self._save(value)

    def remember_run(self, output, name=None, settings=None):
        value = self.load()
        output = str(Path(output).expanduser().resolve())
        record = {"output": output, "name": name or default_task_name(settings),
                  "settings": _json_value(settings or {}),
                  "last_opened_utc": datetime.now(timezone.utc).isoformat()}
        value["recent_tasks"] = [record] + [item for item in value["recent_tasks"]
                                                   if isinstance(item, dict) and item.get("output") != output][:19]
        return self._save(value)

    def save_preset(self, name, settings):
        name = str(name).strip()
        if not name:
            raise ValueError("请给参数预设命名。")
        value = self.load()
        value["presets"][name] = _json_value(settings)
        return self._save(value)

    def load_preset(self, name):
        value = self.load()
        if name not in value["presets"]:
            raise KeyError(f"找不到参数预设：{name}")
        return deepcopy(value["presets"][name])


def reuse_settings(settings, *, change, value=None):
    """Retain independent settings and invalidate identity-dependent atom ids."""
    result = deepcopy(dict(settings))
    options = result.get("options", result)
    if change == "molecule":
        result["adsorbate"] = value or ""
        for key, default in (("anchors", "heavy"), ("required_anchor_indices", []),
                             ("molecular_charge", None), ("molecular_multiplicity", None)):
            options[key] = default
            if options is not result and key in result:
                result[key] = default
        for key in ("identity", "molecular_identity", "molecule_preview", "selected_component"):
            result.pop(key, None)
    elif change == "surface":
        result["poscar"] = value or ""
        for key, default in (("surface_region_indices", []), ("surface_region_rule", "any"), ("site_catalog", None),
                             ("selected_site_ids", ()), ("site_combinations", ()), ("site_selection_mode", "pool"),
                             ("site_image_policy", "catalog")):
            options[key] = default
            if options is not result and key in result:
                result[key] = default
        for key in ("surface_preflight", "surface_preview", "selected_surface_atoms"):
            result.pop(key, None)
    else:
        raise ValueError("change 必须为 molecule 或 surface。")
    result.pop("task_name", None)
    return result


def compare_settings(before, after):
    old, new = _settings(before), _settings(after)
    return [{"field": key, "before": _json_value(old.get(key)), "after": _json_value(new.get(key))}
            for key in sorted(set(old) | set(new)) if _json_value(old.get(key)) != _json_value(new.get(key))]


def _list(value):
    if isinstance(value, str):
        return [item for item in re.split(r"[,，;；\s]+", value) if item]
    return list(value)


def cli_argv(settings, *, script=None, python=None):
    """Return argument tokens; never execute the generated command."""
    from .workflow_controls import validate_snapshot_keys
    validate_snapshot_keys(settings)
    values = _settings(settings)
    from .contact_distances import resolve_distance_policy
    from .geometry import resolve_search_strategy, normalize_experiment_choices
    for field, labels in (
        ("pipeline", {"周期接触与分层采样 v3": "periodic_contact_v3"}),
        ("surface_side", {"上表面": "top", "下表面": "bottom", "双面": "both"}),
        ("geometry_mode", {"自动检查真空表面": "slab", "手动指定表面模式（记录判断依据）": "manual"}),
        ("chemistry_policy", {"CHON 完整分子化学分析": "chon", "保留全部几何假设": "geometry"}),
        ("conformer_policy", {"按柔性分配（保留参考）": "auto_ensemble", "仅参考结构": "reference_only", "参考结构＋构象集合": "reference_ensemble", "重新生成构象集合": "resample"}),
        ("surface_region_rule", {"至少一个中心在选区内": "any", "全部中心都在选区内": "all"}),
    ):
        if field in values:
            values[field] = labels.get(values[field], values[field])
    values["distance_policy"] = resolve_distance_policy(values)
    values["search_strategy"] = resolve_search_strategy(values)
    values.update(normalize_experiment_choices(values))
    script = script or Path(__file__).resolve().parent.parent / "adsorption-C.py"
    argv = [str(python or sys.executable), str(script), "--cli"]
    mappings = {"poscar": "--poscar", "adsorbate": "--adsorbate", "output": "--output-dir"}
    scalar = ("seed", "conformers", "anchors", "conformer_rmsd", "energy_window", "dedup_tol",
              "similarity_tol", "collision_scale", "max_candidates", "pipeline", "search_strategy", "novelty_policy",
              "novelty_archive", "local_search_policy", "local_max_depth", "free_orientations",
              "off_symmetry", "max_denticity", "budget_per_stratum", "surface_side", "geometry_mode", "distance_policy",
              "molecular_charge", "molecular_multiplicity", "surface_region_rule", "chemistry_policy", "torsion_max_evaluations", "workflow_preset", "fit_evaluation_budget", "conformer_policy", "terminal_hydrogen_rotations", "chemical_exploration_fraction", "constrained_internal_samples", "site_catalog", "site_sampling_policy", "direction_budget_policy")
    mappings.update((key, "--" + key.replace("_", "-")) for key in scalar)
    for key, flag in mappings.items():
        value = values.get(key)
        if value is not None and str(value).strip() != "":
            argv.extend((flag, str(value)))
    for key in ("site_types", "repeat", "azimuths", "tilts", "rolls", "distance_scales",
                "surface_region_indices", "required_anchor_indices", "binding_kinds"):
        value = values.get(key)
        if value:
            argv.append("--" + key.replace("_", "-"))
            argv.extend(str(item) for item in _list(value))
    selected_ids = values.get("selected_site_ids")
    if values.get("site_selection_mode"):
        argv.extend(("--site-selection-mode", values["site_selection_mode"]))
    if values.get("site_image_policy"):
        argv.extend(("--site-image-policy", values["site_image_policy"]))
    combinations = values.get("site_combinations")
    if combinations:
        argv.extend(("--site-combinations", combinations if isinstance(combinations, str) else json.dumps(combinations)))
    if selected_ids:
        if isinstance(selected_ids, str):
            selected_ids = re.split(r"[,，\s]+", selected_ids.strip())
        argv.extend(("--site-ids", *selected_ids))
    if values.get("perturbation_scales") is not None:
        scales = values["perturbation_scales"]
        if isinstance(scales, str):
            scales = json.loads(scales)
        argv.extend(("--perturbation-scales", json.dumps(scales)))
    for key, flag, default in (("offline", "--offline", False),
                               ("energy_prune", "--energy-prune", False),
                               ("joint_torsions", "--joint-torsions", False),
                               ("local_refinement", "--local-refinement", False),
                               ("training_perturbations", "--training-perturbations", False),
                               ("experimental_multidentate", "--experimental-multidentate", False)):
        if values.get(key, default):
            argv.append(flag)
    if values.get("offline") is False:
        argv.append("--online")
    for key, flag in (("optimize", "--no-opt"), ("make_plot", "--no-plot")):
        if values.get(key, True) is False:
            argv.append(flag)
    backend = settings.get("backend")
    if "backend_enabled" in values:
        from .workflow_controls import from_values
        backend = from_values(values)
    if backend is not None:
        argv.extend(("--backend-json", json.dumps(backend, ensure_ascii=False)))
    return argv


def cli_command(settings, *, script=None, python=None, platform=None):
    argv = cli_argv(settings, script=script, python=python)
    windows = (os.name == "nt") if platform is None else platform == "windows"
    return subprocess.list2cmdline(argv) if windows else shlex.join(argv)
