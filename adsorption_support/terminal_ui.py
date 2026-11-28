"""Offline SSH-friendly wizard using existing scientific and task interfaces.

No curses, GUI imports, shell evaluation, model downloads or network calls.
Input/output callbacks also allow full scripted terminal acceptance tests.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import re
import signal
import tempfile
import threading
import time

from .binding import _graph, enumerate_binding_modes
from .chemistry import apply_chemistry_policy
from .conformers import build_conformers
from .geometry import SamplingOptions, select_anchors
from .identity import identity_text, with_identity
from .molecule_io import inspect_molecular_cif
from .surface_input import inspect_surface, preflight_text, read_surface_structure
from .task_store import TaskStore, atomic_json, cli_command, default_task_name, reuse_settings
from .tasks import run_queue
from .terminal_results import ResultBrowser


class Back(Exception):
    pass


class Cancel(Exception):
    pass


def indices(text, maximum):
    """One-based atom ids/ranges; never interpret input as executable code."""
    if not text or text == "-":
        return []
    result = set()
    for item in re.split(r"[,，\s]+", text.strip()):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item)
        if not match:
            raise ValueError("请输入原子编号或范围，例如 1,3,5-8；- 表示清空。")
        first, last = int(match[1]), int(match[2] or match[1])
        if not 1 <= first <= last <= maximum:
            raise ValueError(f"编号范围需要满足 1 ≤ 起点 ≤ 终点 ≤ {maximum}。")
        result.update(range(first, last + 1))
    return sorted(result)


class TerminalApp:
    def __init__(self, generate, resolver, formula, initial, *, store_path=None, read=input, write=print):
        self.generate, self.resolver, self.formula = generate, resolver, formula
        self.read, self.write = read, write
        self.store = TaskStore(store_path)
        self.draft_path = self.store.path.with_name("terminal-draft.json")
        self.library_path = self.store.path.with_name("species.json")
        self.config = deepcopy(initial)
        self.config.update(offline=True, make_plot=False)
        self.config["options"]["pipeline"] = "periodic_contact_v3"
        self.library = {}
        if self.library_path.is_file():
            self.library = self._library_data(self.library_path)
        self._temporary = tempfile.TemporaryDirectory(prefix="adsorption-terminal-")
        self.cache = Path(self._temporary.name) / "molecule_cache.json"
        self.slab = self.molecule = None
        self.source = None

    def ask(self, label, default=""):
        value = self.read(f"{label}" + (f" [{default}]" if default != "" else "") + ": ").strip()
        if value == "/back":
            raise Back
        if value == "/cancel":
            raise Cancel
        return value if value else str(default)

    def choice(self, label, choices, default):
        while True:
            value = self.ask(label + " (" + "/".join(choices) + ")", default)
            if value in choices:
                return value
            self.write("请选择括号中的一项。")

    def number(self, label, default, minimum=1):
        while True:
            try:
                value = int(self.ask(label, default))
                if value < minimum:
                    raise ValueError
                return value
            except ValueError:
                self.write(f"需要不小于 {minimum} 的整数。")

    def optional_number(self, label, default):
        value = self.ask(label + "；- 表示未知", "-" if default is None else default)
        return None if value == "-" else int(value)

    def _library_data(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                                             for k, v in data.items()):
            raise ValueError('本地库应为 JSON 对象，例如 {"methanol":"CO","67-56-1":"CO"}。')
        return {key.strip().casefold(): value.strip() for key, value in data.items()}

    def resolve(self, value, cache_path, offline=True, seed=61453, optimize=False):
        if not offline:
            raise ValueError("终端模式只允许离线解析。")
        lookup = re.sub(r"^(name|cas)\s*:\s*", "", value, flags=re.I).strip().casefold()
        match = self.library.get(lookup) if not re.match(r"^(smiles|inchi):", value, re.I) else None
        molecule, source = self.resolver("smiles:" + match if match else value, cache_path,
                                         offline=True, seed=seed, optimize=optimize)
        if match:
            source.update(input=value, resolved_as="local_species_library", source=str(self.library_path))
        return molecule, source

    def save_draft(self):
        atomic_json(self.draft_path, {"schema_version": "adsorption-terminal-draft-1", "settings": self.config})

    def adopt(self, settings):
        """Restore only public generator fields, never old graphical/runtime objects."""
        for key in self.config:
            if key in settings:
                self.config[key] = deepcopy(settings[key])
        self.config.update(offline=True, make_plot=False)
        options = SamplingOptions.from_dict(self.config.get("options"))
        options.pipeline = "periodic_contact_v3"
        self.config["options"] = asdict(options)
        self.slab = self.molecule = None

    def atom_table(self, structure, molecule=False):
        self.write("编号（原始输入） 元素       x/Å       y/Å       z/Å")
        for start in range(0, len(structure), 30):
            for i in range(start, min(start + 30, len(structure))):
                atom = structure[i]
                self.write(f"{i + 1:5d} {atom.specie.symbol:>4} " + " ".join(f"{x:10.4f}" for x in atom.coords))
            if start + 30 < len(structure) and self.choice("继续显示原子", ("y", "n"), "n") == "n":
                break
        if molecule:
            _, analysis = apply_chemistry_policy(structure, _graph(structure), enumerate_binding_modes(structure))
            for atom in analysis["atoms"]:
                self.write(f"分子 {atom['index']} {atom['element']}：{','.join(atom['roles'])}；"
                           f"普通配位 {'可探索' if atom['sigma_eligible'] else '不适用'}")

    def surface_step(self):
        raw = self.ask("1/5 基底 POSCAR 路径", self.config["poscar"]).strip("\"'")
        path = str(Path(raw).expanduser().resolve())
        slab = read_surface_structure(path)
        if path != self.config["poscar"]:
            self.config = reuse_settings(self.config, change="surface", value=path)
        options = self.config["options"]
        try:
            diagnostic = inspect_surface(slab)
        except ValueError as error:
            self.write(str(error))
            self.write(preflight_text(inspect_surface(slab, mode="manual")))
            if self.choice("是否显式使用特殊几何 manual 模式", ("y", "n"), "n") != "y":
                raise ValueError("请先提供有真空的表面，或返回选择其他文件。")
            diagnostic = inspect_surface(slab, mode="manual")
        self.write(preflight_text(diagnostic))
        fixed = sum(not any(v) for v in slab.site_properties.get("selective_dynamics", []))
        self.write(f"基底 {slab.composition.reduced_formula}；{len(slab)} 原子；完全固定 {fixed} 个。")
        options["geometry_mode"] = diagnostic["mode"]
        options["surface_side"] = self.choice("吸附侧", ("top", "bottom", "both"), options["surface_side"])
        repeat = self.ask("面内扩胞 nx ny", " ".join(map(str, self.config["repeat"][:2])))
        counts = [int(value) for value in repeat.split()]
        if len(counts) != 2 or min(counts) < 1:
            raise ValueError("面内扩胞需要两个正整数，例如 2 2。")
        self.config.update(poscar=path, repeat=[*counts, 1])
        self.slab = slab
        self.write(f"扩胞后 {len(slab) * counts[0] * counts[1]} 原子；选区编号仍对应原始输入。")

    def molecule_step(self):
        raw = self.ask("2/5 分子（名称/CAS/SMILES/本地文件）", self.config.get("adsorbate", ""))
        if raw == "CO":
            answer = self.choice("CO 含义：1 一氧化碳；2 SMILES 甲醇", ("1", "2"), "1")
            raw = "name:CO" if answer == "1" else "smiles:CO"
        path = Path(raw.strip("\"'")).expanduser()
        try:
            is_cif = path.is_file() and path.suffix.casefold() == ".cif"
        except OSError:
            is_cif = False
        if is_cif:
            components = inspect_molecular_cif(path)
            if len(components) > 1:
                for item in components:
                    self.write(f"组分 {item['component']}：{item['formula']}，{item['atom_count']} 原子，"
                               + ("有限分子" if item["finite"] else "周期网络"))
                chosen = self.number("选择有限分子组分编号", 1)
                raw = f"{path.resolve()}::component={chosen}"
            else:
                raw = str(path.resolve())
        else:
            try:
                if path.is_file():
                    raw = str(path.resolve())
            except OSError:
                pass  # A long molecular identifier is not a local pathname.
        if raw != self.config.get("adsorbate"):
            self.config = reuse_settings(self.config, change="molecule", value=raw)
        molecule, source = self.resolve(raw, self.cache, seed=self.config["seed"])
        options = self.config["options"]
        self.write(identity_text(molecule, source, self.formula(molecule)))
        self.write(f"电荷来源 {source['identity']['charge_source']}；"
                   f"多重度来源 {source['identity']['multiplicity_source']}。")
        options["molecular_charge"] = self.optional_number("分子电荷覆盖", options["molecular_charge"])
        options["molecular_multiplicity"] = self.optional_number("分子多重度覆盖", options["molecular_multiplicity"])
        molecule, source = with_identity(molecule, source, charge=options["molecular_charge"],
                                         multiplicity=options["molecular_multiplicity"])
        prepared, _ = build_conformers(molecule, source.get("smiles"), count=1, seed=self.config["seed"],
                                        optimize=False, preserve_reference=True)
        molecule = prepared[0]
        self.atom_table(molecule, molecule=True)
        self.write(identity_text(molecule, source, self.formula(molecule)))
        if self.choice("确认使用这个分子", ("y", "n"), "y") != "y":
            raise ValueError("请重新输入分子。")
        self.config["adsorbate"] = raw
        self.molecule, self.source = molecule, source

    def region_step(self):
        options = self.config["options"]
        if self.choice("3/5 是否查看基底原子编号/坐标", ("y", "n"), "n") == "y":
            self.atom_table(self.slab)
        options["surface_region_indices"] = indices(self.ask("表面区域编号；- 为全表面",
            ",".join(map(str, options["surface_region_indices"])) or "-"), len(self.slab))
        options["surface_region_rule"] = self.choice("多中心：any 至少一个在选区；all 全部在选区",
                                                       ("any", "all"), options["surface_region_rule"])
        anchors = self.ask("允许结合：heavy/all/原子编号列表", options["anchors"])
        if anchors not in {"heavy", "all"}:
            anchors = ",".join(map(str, indices(anchors, len(self.molecule))))
        select_anchors(self.molecule, anchors)
        options["anchors"] = anchors
        required = indices(self.ask("必须同时结合的编号（1–2 个）；- 为不指定",
            ",".join(map(str, options["required_anchor_indices"])) or "-"), len(self.molecule))
        if len(required) > 2:
            raise ValueError("当前公开生成入口支持最多两个必须同时结合的原子。")
        options["required_anchor_indices"] = required

    def sampling_step(self):
        options = self.config["options"]
        self.write("4/5 结合方式：single 单齿；chelate_same_center 同中心双齿；cross_center 跨中心双齿；"
                   "pi π接触；ring 环面；free 自由取向。")
        options["binding_kinds"] = self.ask("结合方式（空格分隔）", " ".join(options["binding_kinds"])).split()
        options["max_denticity"] = int(self.choice("最大独立锚点数", ("1", "2"), str(options["max_denticity"])))
        options["chemistry_policy"] = self.choice("化学策略", ("chon", "geometry"), options["chemistry_policy"])
        options["conformers"] = self.number("内部构象数", options["conformers"])
        options["max_candidates"] = self.number("最多原始起点数（不是最终文件数）", options["max_candidates"])
        options["budget_per_stratum"] = self.number("每个分层起点上限", options["budget_per_stratum"])
        if self.choice("编辑距离/角度/偏心等高级参数", ("y", "n"), "n") == "y":
            kinds = self.ask("位点类型 ontop/bridge/hollow（空格分隔）", " ".join(self.config["site_types"])).split()
            if not kinds or set(kinds) - {"ontop", "bridge", "hollow"}:
                raise ValueError("位点类型需要从 ontop bridge hollow 中选择。")
            self.config["site_types"] = kinds
            for key, label in (("distance_scales", "接触距离倍率"), ("azimuths", "方位角/°"),
                               ("tilts", "倾角/°"), ("rolls", "自转角/°")):
                options[key] = self.ask(label, " ".join(map(str, options[key]))).split()
            for key, label in (("off_symmetry", "偏心点数"), ("free_orientations", "自由取向数")):
                options[key] = self.number(label, options[key], minimum=0)
            self.config["seed"] = self.number("随机种子", self.config["seed"], minimum=0)
            options["reference_geometry"] = self.choice("保留输入参考几何", ("y", "n"),
                "y" if options["reference_geometry"] else "n") == "y"
            self.config["optimize"] = self.choice("优化孤立分子构象（不是表面弛豫）", ("y", "n"),
                "y" if self.config["optimize"] else "n") == "y"
        self.config["options"] = asdict(SamplingOptions.from_dict(options))

    def summary_step(self):
        self.write("5/5 开始前核对")
        self.config["output"] = str(Path(self.ask("输出根目录", self.config["output"])).expanduser().resolve())
        options = self.config["options"]
        self.write(identity_text(self.molecule, self.source, self.formula(self.molecule)))
        self.write(f"基底 {self.config['poscar']}，扩胞 {self.config['repeat']}；吸附侧 {options['surface_side']}；"
                   f"区域 {options['surface_region_indices'] or '全表面'}，规则 {options['surface_region_rule']}。")
        self.write(f"结合方式 {options['binding_kinds']}；允许 {options['anchors']}；"
                   f"必须同时结合 {options['required_anchor_indices'] or '不指定'}。")
        self.write(f"内部构象最多 {options['conformers']}；距离倍率 {options['distance_scales']}；"
                   f"每层最多 {options['budget_per_stratum']}；总起点最多 {options['max_candidates']}。")
        self.write("准确位点/分层数将在枚举后报告；预算不足会明确报错。每轮结果另建目录。")
        self.write("等价 CLI：" + cli_command(self.config, platform="posix"))
        return self.choice("y 开始生成；e 返回修改；s 保存草稿返回", ("y", "e", "s"), "y")

    def wizard(self):
        self.write("\n分步设置；回车保留当前值，/back 返回上一步，/cancel 保存草稿返回主页。")
        steps = [self.surface_step, self.molecule_step, self.region_step, self.sampling_step, self.summary_step]
        position = 0
        while position < len(steps):
            previous = deepcopy(self.config)
            try:
                action = steps[position]()
                self.save_draft()
                if position == 4:
                    if action == "s":
                        return None
                    if action == "e":
                        position = 0
                        continue
                position += 1
            except Back:
                self.config = previous
                position = max(0, position - 1)
            except Cancel:
                self.save_draft()
                return None
            except (ValueError, OSError) as error:
                self.config = previous
                self.write(f"当前步骤未完成：{error}")
        return deepcopy(self.config)

    def execute(self, config, *, inputs=None):
        cancel = threading.Event()
        previous = {}
        def stop(signum, frame):
            cancel.set()
            self.write("收到停止请求，正在保存已有结果…")
        def progress(done, total, counts):
            stage = counts.get("stage", "生成候选")
            now = time.monotonic()
            if stage != previous.get("stage") or done == total or now - previous.get("time", 0) > 2:
                count_text = f"{done}/{total}" if total is not None else str(done)
                self.write(f"[{stage}] 原始起点 {count_text}；已保留 {counts.get('accepted', 0)}")
                previous.update(stage=stage, time=now)
        def generate_callback(**kwargs):
            return self.generate(**kwargs, log=self.write, progress=progress,
                                 resolver_callback=self.resolve)
        self.write("生成中；Ctrl+C / SIGTERM = 停止并保留已有结果。")
        handlers = {}
        if threading.current_thread() is threading.main_thread():
            for name in (signal.SIGINT, signal.SIGTERM):
                handlers[name] = signal.signal(name, stop)
        try:
            if inputs is not None:
                result = run_queue(inputs, config, generate_callback, cancel_event=cancel,
                                   on_update=lambda item: self.write(f"队列状态：{item.get('name', '')} {item['status']}"))
                for item in result["items"]:
                    self.write(f"{item['index']}. {item['name']}：{item['status']} {item.get('error') or ''}")
                    if item.get("output"):
                        self.store.remember_run(item["output"], item["name"], item["settings"])
                self.write(f"队列记录：{result['queue_record']}")
                return None
            result = generate_callback(**config, cancel_event=cancel)
        finally:
            for name, handler in handlers.items():
                signal.signal(name, handler)
        if result.get("output"):
            self.store.remember_run(result["output"], default_task_name(config), config)
        self.write(f"完成状态：{result['stats'].get('status')}；输出 {result.get('output')}")
        if result["stats"].get("status") == "no_valid_candidates":
            self.write("原因计数：" + json.dumps(result["stats"], ensure_ascii=False))
            self.write("零结果。请检查 metadata.json/rejections.csv 的原因计数；可返回修改扩胞、选区或预算。")
        return result

    def browse(self, path):
        browser = ResultBrowser(path, read=self.read, write=self.write)
        self.store.remember_run(path, settings=browser.metadata.get("effective_config", self.config))
        browser.run()

    def recent(self):
        tasks = self.store.load()["recent_tasks"]
        if not tasks:
            self.write("尚无最近任务。可通过“打开结果”选择已有目录。")
            return
        for index, task in enumerate(tasks, 1):
            self.write(f"{index}. {task['name']}  {task['output']}")
        index = self.number("任务编号", 1)
        if index > len(tasks):
            raise ValueError("任务编号不存在。")
        task = tasks[index - 1]
        action = self.choice("1 打开筛选；2 沿用基底换分子；3 沿用分子换基底", ("1", "2", "3"), "1")
        if action == "1":
            self.browse(task["output"])
        else:
            self.adopt(task.get("settings") or self.config)
            change = "molecule" if action == "2" else "surface"
            self.config = reuse_settings(self.config, change=change)
            self.new_task()

    def new_task(self, batch=False):
        config = self.wizard()
        if config is None:
            return
        if batch:
            inputs = []
            self.write("逐行输入中间体；每项会离线解析并回显，空行结束。分子专属锚点/电子态覆盖将逐项重置。")
            while True:
                value = self.ask("中间体（输入 - 结束）")
                if not value or value == "-":
                    break
                if value == "CO":
                    value = "name:CO" if self.choice("1 一氧化碳；2 SMILES 甲醇", ("1", "2"), "1") == "1" else "smiles:CO"
                try:
                    molecule, source = self.resolve(value, self.cache, seed=config["seed"])
                    self.write(identity_text(molecule, source, self.formula(molecule)))
                    if self.choice("加入队列", ("y", "n"), "y") == "y":
                        inputs.append(value)
                except (ValueError, OSError) as error:
                    self.write(f"未加入：{error}；可修正后重新输入。")
            if not inputs:
                return
            self.write(f"配对清单：同一基底 {config['poscar']} × {len(inputs)} 个分子：{inputs}")
            if self.choice("开始批处理", ("y", "n"), "y") == "y":
                config = reuse_settings(config, change="molecule")
                self.execute(config, inputs=inputs)
        else:
            result = self.execute(config)
            if result and (Path(result["output"]) / "manifest.csv").is_file():
                self.browse(result["output"])

    def settings_menu(self):
        action = self.choice("1 保存当前预设；2 载入预设；3 导入本地名称/CAS–SMILES库", ("1", "2", "3"), "1")
        if action == "1":
            self.store.save_preset(self.ask("预设名称"), self.config)
        elif action == "2":
            names = list(self.store.load()["presets"])
            for i, name in enumerate(names, 1):
                self.write(f"{i}. {name}")
            index = self.number("预设编号", 1)
            if index > len(names):
                raise ValueError("预设编号不存在。")
            self.adopt(self.store.load_preset(names[index - 1]))
            self.save_draft()
        else:
            source_path = Path(self.ask("JSON库路径")).expanduser()
            library = self._library_data(source_path)
            for value in library.values():
                self.resolver("smiles:" + value, self.cache, offline=True, optimize=False)
            merged = {**self.library, **library}
            atomic_json(self.library_path, merged)
            self.library = merged
            self.write(f"已载入 {len(library)} 个条目到 {self.library_path}；总计 {len(merged)}。")

    def example(self):
        self.config.update(poscar=str(Path(__file__).with_name("examples") / "POSCAR_Cu111"),
                           adsorbate="name:CO2", repeat=[1, 1, 1], site_types=["ontop"],
                           offline=True, optimize=False, make_plot=False)
        self.config["options"] = asdict(SamplingOptions(
            conformers=1, max_denticity=1, binding_kinds=("single",), distance_scales=(1.,),
            off_symmetry=0, free_orientations=0, budget_per_stratum=1))
        self.write("已载入 Cu(111)+CO₂ 小型离线示例；预算仅用于熟悉操作，不表示取向搜索充分。")
        self.new_task()

    def run(self):
        self.write("AdsorptionEnumerator · 离线终端版\n无图形显示即可运行；不连接网络。")
        try:
            while True:
                self.write("\n1 新建任务   2 批量中间体   3 打开已有结果\n"
                           "4 最近任务/复用设置   5 继续设置草稿   6 预设/本地物种库\n"
                           "7 小型离线示例   0 退出")
                try:
                    action = self.choice("选择", tuple("01234567"), "1")
                    if action == "0":
                        return 0
                    if action in {"1", "2"}:
                        self.new_task(batch=action == "2")
                    elif action == "3":
                        self.browse(self.ask("结果目录（包含 metadata.json 和 manifest.csv）").strip("\"'"))
                    elif action == "4":
                        self.recent()
                    elif action == "5":
                        draft = json.loads(self.draft_path.read_text(encoding="utf-8"))
                        self.adopt(draft["settings"])
                        self.new_task()
                    elif action == "6":
                        self.settings_menu()
                    else:
                        self.example()
                except (Back, Cancel):
                    self.write("已返回主页。")
                except (ValueError, OSError, KeyError, TypeError) as error:
                    self.write(f"操作未完成：{error}；设置和已有结果保留，可修改后重试。")
        except (EOFError, KeyboardInterrupt):
            self.save_draft()
            self.write("\n设置草稿已保存，退出终端。")
            return 130
        finally:
            self._temporary.cleanup()


def run_terminal(generate, resolver, formula, *, initial, store_path=None, read=input, write=print):
    try:
        return TerminalApp(generate, resolver, formula, initial, store_path=store_path, read=read, write=write).run()
    except (OSError, ValueError) as error:
        write(f"终端未能完成保存/读取：{error}。可用 --task-store 指定可写的任务记录路径。")
        return 2
