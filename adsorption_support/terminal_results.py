"""Line-oriented, portable result browsing without graphics dependencies."""

from __future__ import annotations

import json
from pathlib import Path
import shlex

from .result_selection import export_selected, load_browser_state, load_run, save_browser_state
from .result_catalog import VIEWS, view_rows


def decoded(value, default=None):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return default
    return value if value is not None else default


def distance_text(value):
    try:
        return f"{float(value):.3f}"
    except (ValueError, TypeError):
        return "未记录"


class ResultBrowser:
    """Commands use immutable candidate ids; filtering never clears selections."""

    def __init__(self, output, read=input, write=print, *, refine_callback=None):
        self.result, self.rows, self.metadata = load_run(output)
        self.output = self.result["output"]
        self.read, self.write = read, write
        self.refine_callback = refine_callback
        self.state = load_browser_state(output)
        self.checked = set(self.state.get("checked_files", []))
        self.notes = dict(self.state.get("notes", {}))
        self.current = self.state.get("current_file")
        self.filters = dict(self.state.get("terminal_filters", {}))
        self.view = self.state.get("result_view", self.result.get("default_view", "all"))
        self.view = next((key for key, label in VIEWS.items() if label == self.view), self.view)
        if self.view not in VIEWS:
            self.view = self.result.get("default_view", "all")
        self.refinement = self.state.get("refinement_filter")
        if self.refinement == "所有轮次":
            self.refinement = None
        self.page = 0
        self.page_size = 10
        for index, row in enumerate(self.rows, 1):
            row.setdefault("candidate_id", str(index))
        self.by_id = {row.get("display_id", str(row["candidate_id"])): row for row in self.rows}
        self.by_id.update({row["structure_id"]: row for row in self.rows if row.get("structure_id")})
        if self.current:
            visible = self.visible()
            self.page = next((i // self.page_size for i, row in enumerate(visible)
                              if row["file"] == self.current), 0)

    def visible(self):
        def matches(row):
            for key, value in self.filters.items():
                if key == "element":
                    atoms = decoded(row.get("surface_atoms"), [])
                    if not set(value.split(",")) <= {atom.get("element") for atom in atoms}:
                        return False
                elif key == "flag":
                    flags = decoded(row.get("flags"), [])
                    if value == "yes" and not flags or value == "no" and flags:
                        return False
                    if value not in {"yes", "no"} and value not in flags:
                        return False
                else:
                    field = {"mode": "binding_mode", "side": "surface_side"}[key]
                    if value not in str(row.get(field, "")):
                        return False
            return True
        return [row for row in view_rows(self.rows, self.view, self.refinement,
                                        self.result.get("active_refinement")) if matches(row)]

    def save(self):
        self.state.update(notes=self.notes, terminal_filters=self.filters,
                          result_view=self.view, refinement_filter=self.refinement)
        extra = {key: value for key, value in self.state.items()
                 if key not in {"schema_version", "checked_files", "current_file", "state_error"}}
        save_browser_state(self.output, sorted(self.checked), self.current, **extra)

    def show(self):
        rows = self.visible()
        self.page = min(self.page, max(0, (len(rows) - 1) // self.page_size))
        page = rows[self.page * self.page_size:(self.page + 1) * self.page_size]
        if self.current is None and page:
            self.current = page[0]["file"]
        visible_checked = sum(row["file"] in self.checked for row in rows)
        self.write(f"\n结果 {len(rows)}/{len(self.rows)}，第 {self.page + 1} 页；"
                   f"共勾选 {len(self.checked)} 个，当前筛选可见 {visible_checked} 个")
        self.write("当前 勾选  编号 | 结合方式 | 面 | 最近距离(Å) | 标记")
        for row in page:
            self.write(f"{'>' if row['file'] == self.current else ' '}  "
                       f"{'[x]' if row['file'] in self.checked else '[ ]'} {row.get('display_id', row['candidate_id'])} "
                       f"({row.get('structure_state', 'original')}) | "
                       f"{row.get('binding_mode', '未记录')} | {row.get('surface_side', '未记录')} | "
                       f"{distance_text(row.get('min_surface_distance'))} | {row.get('flags') or '无/未记录'}")
        if not rows:
            self.write(f"无匹配结果；当前条件 {self.filters}，输入 clear 清除。")

    def detail(self, row):
        self.current = row["file"]
        self.write(f"\n#{row['candidate_id']}  {Path(self.output) / row['file']}")
        self.write(f"结构身份：{row.get('structure_id', '未记录')}；状态 {row.get('structure_state', 'original')}；"
                   f"后处理轮次 {row.get('refinement_id') or '无'}；推荐原因 {row.get('selection_reason') or '未记录'}")
        if row.get("model_status"):
            self.write(f"模型状态：{row['model_status']}；数值收敛 {row.get('numerical_converged')}；"
                       f"同轮同模型复合体系相对能 {row.get('relative_model_energy_eV', '未记录')} eV（非吸附能）")
        self.write(f"结合方式：{row.get('binding_mode', '未记录')}；吸附侧：{row.get('surface_side', '未记录')}")
        self.write(f"锚点分子内编号：{row.get('anchor_indices') or '未记录'}；"
                   f"输出 POSCAR 编号：{row.get('anchor_poscar_indices') or '未记录'}")
        distances = decoded(row.get("contact_distances"), [])
        for index, edge in enumerate(decoded(row.get("expected_contacts"), [])):
            actual = distances[index] if index < len(distances) else "未记录"
            self.write(f"预期接触 {index + 1}：分子 POSCAR#{edge.get('molecule_poscar_index', '未记录')}"
                       f" → 基底 POSCAR#{edge.get('surface_poscar_index', '未记录')}，镜像 {edge.get('image')}；"
                       f"目标 {distance_text(edge.get('target_distance'))} Å；实际 {distance_text(actual)} Å")
        nearest = decoded(row.get("nearest_pair"), {})
        if nearest:
            self.write(f"全局最近对：{nearest.get('molecule_element')}#{nearest.get('molecule_poscar_index')} ··· "
                       f"{nearest.get('surface_element')}#{nearest.get('surface_poscar_index')}，"
                       f"{distance_text(nearest.get('distance'))} Å；镜像 {nearest.get('image')}。")
        else:
            self.write("全局最近对：未记录。")
        for key, label in (("flags", "几何标记"), ("orientation", "取向记录"), ("repair", "修复来源")):
            self.write(f"{label}：{row.get(key) or '未记录'}")
        self.write("几何距离和采样权重不代表吸附能。")
        self.write(f"我的备注: {self.notes.get(row['file'], '')}")

    def command(self, line):
        parts = shlex.split(line)
        if not parts:
            return True
        cmd, *args = parts
        if cmd == "refine":
            if len(args) > 1:
                raise ValueError('refine ["本地后端配置.json"]')
            from .backend_config import load_backend_config
            from .workflow import validate_runtime
            backend = load_backend_config(args[0]).as_dict() if args else self.metadata.get("effective_config", {}).get("backend")
            if not backend or not backend.get("postprocess", True):
                raise ValueError("请提供启用了 SOAP 后处理的本地后端配置：refine 配置.json")
            validate_runtime({"backend": backend})
            self.save()
            if self.refine_callback is None:
                from .refinement import refine_result
                record = refine_result(self.output, backend, log=self.write)
            else:
                record = self.refine_callback(self.output, backend)
            self.result, self.rows, self.metadata = load_run(self.output)
            self.by_id = {row.get("display_id", str(row["candidate_id"])): row for row in self.rows}
            self.by_id.update({row["structure_id"]: row for row in self.rows})
            self.write(f"新一轮后处理状态：{record.get('status')}；{record.get('error') or ''}；原有结果和选择保留。")
            self.save()
            return True
        if cmd in {"view", "round"}:
            if cmd == "view":
                if len(args) != 1 or args[0] not in VIEWS:
                    raise ValueError("view " + "|".join(VIEWS))
                self.view = args[0]
            else:
                valid = {r["id"] for r in self.result.get("refinement_runs", [])}
                if len(args) != 1 or args[0] not in valid | {"all"}:
                    raise ValueError("round all 或轮次：" + ", ".join(sorted(valid)))
                self.refinement = None if args[0] == "all" else args[0]
            self.page = 0
            self.save()
            return True
        if cmd in {"q", "back", "quit"}:
            self.save()
            return False
        if cmd in {"n", "p"}:
            self.page = max(0, self.page + (1 if cmd == "n" else -1))
        elif cmd in {"show", "pick", "note"}:
            if not args:
                raise ValueError(f"用法：{cmd} 候选编号" + (" 备注文字" if cmd == "note" else ""))
            identifiers = args if cmd == "pick" else args[:1]
            choices = dict(self.by_id)
            for value in identifiers:
                matches = [row for row in self.visible() if str(row["candidate_id"]) == value]
                if len(matches) == 1:
                    choices[value] = matches[0]
                elif len(matches) > 1:
                    choices.pop(value, None)
            if any(value not in choices for value in identifiers):
                raise ValueError("编号不存在或对应多个结构版本，请使用列表中的完整编号（含 @轮次）。")
            for identifier in identifiers:
                row = choices[identifier]
                if cmd == "pick":
                    self.checked.symmetric_difference_update({row["file"]})
                elif cmd == "note":
                    self.notes[row["file"]] = " ".join(args[1:])
                else:
                    self.detail(row)
        elif cmd in {"all", "none"}:
            files = {row["file"] for row in self.visible()}
            self.checked = self.checked | files if cmd == "all" else self.checked - files
        elif cmd == "filter":
            proposed = {}
            for term in args:
                key, separator, value = term.partition("=")
                if not separator or key not in {"mode", "side", "element", "flag"} or not value:
                    raise ValueError("筛选格式：filter mode=pair side=top element=Ni,Ag flag=yes")
                proposed[key] = value
            self.filters, self.page = proposed, 0
        elif cmd == "clear":
            self.filters, self.page = {}, 0
        elif cmd == "export":
            if not args or len(args) > 2:
                raise ValueError('用法：export "目标目录" [flat|directories]')
            rows = [{**row, "user_note": self.notes.get(row["file"], "")}
                    for row in self.rows if row["file"] in self.checked]
            result = export_selected(self.output, rows, args[0], layout=args[1] if len(args) == 2 else "directories")
            self.write(f"已导出 {result['count']} 个：{result['output']}")
        elif cmd != "help":
            raise ValueError("未知命令，输入 help 查看操作。")
        if cmd == "help":
            self.write('n/p 翻页；show 编号 查看；pick 编号... 切换勾选；note 编号 备注；\n'
                       'filter mode=pair side=top element=Ni,Ag flag=yes 组合筛选；clear 清筛选；\n'
                       'all/none 勾选/清除当前筛选；export "目录" flat|directories；q 保存返回。')
            self.write("view recommended|original|endpoints|review|all 切换结构视图；round all|轮次名；"
                       '不同状态请使用列表中的完整编号；refine ["本地配置.json"] 新一轮后处理。')
        self.save()
        return True

    def run(self):
        self.write(f"\n打开结果：{self.output}；状态 {self.result['stats'].get('status', '未记录')}")
        if self.result["missing_files"]:
            self.write(f"缺失文件 {len(self.result['missing_files'])} 个；原有记录和勾选仍保留。")
        if self.state.get("state_error"):
            self.write(self.state["state_error"])
        for warning in self.result.get("catalog_warnings", []):
            self.write("后处理记录提示：" + warning)
        for item in self.result.get("refinement_runs", []):
            self.write(f"后处理 {item['id']}：{item.get('status')} {item.get('error') or ''}")
        self.command("help")
        try:
            while True:
                self.show()
                try:
                    if not self.command(self.read("结果命令 > ")):
                        break
                except (ValueError, OSError) as error:
                    self.write(f"操作未完成：{error}")
        finally:
            self.save()
