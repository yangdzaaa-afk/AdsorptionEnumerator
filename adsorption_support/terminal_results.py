"""Line-oriented, portable result browsing without graphics dependencies."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex

from .result_selection import (browser_notes, checked_rows, export_selected, export_preview, load_browser_state, load_run,
                               save_browser_state, selection_counts, selection_source)
from .result_catalog import VIEWS, in_category, screening_summary, view_rows
from .result_labels import flags_text, label, record_text, endpoint_evidence_lines, geometry_evidence_lines, pose_advice

_WINDOWS = os.name == "nt"
_MANUAL_EXPORT = '用 pick 编号 勾选，输入 export "目标目录" 导出勾选。'


def decoded(value, default=None):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return default
    return value if value is not None else default


def pose_label(row):
    if row.get("structure_state", "original") == "original" and row.get("pose_variant"):
        from .pose_versions import POSE_LABELS
        return POSE_LABELS.get(row["pose_variant"], "未知版本")
    return ""


def _structure_label(row):
    state = label(row.get("structure_state", "original"))
    pose = pose_label(row)
    return f"{pose} · {state}" if pose else state


def distance_text(value):
    try:
        return f"{float(value):.3f}"
    except (ValueError, TypeError):
        return "未记录"


class ResultBrowser:
    """Commands use immutable candidate ids; filtering never clears selections."""

    def __init__(self, output, read=input, write=print, *, refine_callback=None, reselect_callback=None, resume_callback=None):
        self.result, self.rows, self.metadata = load_run(output)
        self.output = self.result["output"]
        self.read, self.write = read, write
        self.refine_callback = refine_callback
        self.reselect_callback = reselect_callback
        self.resume_callback = resume_callback
        self.state = load_browser_state(output)
        self.checked = set(self.state.get("checked_files", []))
        self.checked_sources = dict(self.state.get("checked_sources", {}))
        self.notes = browser_notes(self.rows, self.state, self.metadata)
        self.current = self.state.get("current_file")
        self.filters = dict(self.state.get("terminal_filters", {}))
        self.view = self.state.get("result_view", self.result.get("default_view", "all"))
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
        if self.current is None:
            visible = self.visible()
            self.current = visible[0]["file"] if visible else None
        if self.current:
            visible = self.visible()
            self.page = next((i // self.page_size for i, row in enumerate(visible)
                              if row["file"] == self.current), 0)

    def visible(self):
        def matches(row):
            for key, value in self.filters.items():
                if key == "hypothesis":
                    from .result_catalog import matches_hypothesis
                    if not matches_hypothesis(row, value):
                        return False
                elif key == "category":
                    if not in_category(row, value):
                        return False
                elif key == "group":
                    if row.get("similarity_group_id") != value:
                        return False
                elif key == "element":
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
                                        self.result.get("active_refinement"),
                                        rounds=self.result.get("refinement_runs", [])) if matches(row)]

    def _selection_counts(self, rows):
        return selection_counts(len(self.checked), sum(row["file"] in self.checked for row in rows))

    def pose_identity(self, row):
        """The source candidate and the comparison-local selection use different numbers."""
        report = self.metadata.get("pose_comparison")
        if report and (title := pose_label(row)):
            return f"原构型 #{report['source']['candidate_id']} → 对照 #{row['candidate_id']} · {title}"
        return ""

    def _pose_hint(self):
        """The saved geometry suggestion is neither a checkbox nor a backend shortlist."""
        report = self.metadata.get("pose_comparison")
        if not report:
            return ""
        from .pose_versions import POSE_LABELS
        choice = report["suggestion"]
        subset = self.metadata.get("exported_selection")
        prefix = "原对照" if subset else "CO 位姿"
        message = f"{prefix}几何提示：{POSE_LABELS[choice]}。"
        if choice == "original":
            message += pose_advice(report) + "。"
        if subset:
            present = {row.get("pose_variant") for row in self.rows}
            missing = [title for key, title in POSE_LABELS.items() if key in ("original", choice) and key not in present]
            if missing:
                message += f"本子集未含{'、'.join(missing)}。"
        return message + "几何提示不代表能量排序或后处理推荐，不会自动勾选。"

    def set_checked(self, row, checked):
        """The Qt picker and the terminal share exactly the same check semantics."""
        file = row["file"]
        if not checked:
            self.checked.discard(file)
            self.checked_sources.pop(file, None)
        elif file not in self.checked:
            self.checked_sources[file] = selection_source(row, self.result,
                                                           self.refinement or self.result.get("active_refinement"))
            self.checked.add(file)

    def export_rows(self):
        return checked_rows(self.rows, self.result, self.checked, self.checked_sources, self.notes)

    def save(self):
        self.state.update(notes=self.notes, terminal_filters=self.filters,
                          result_view=self.view, refinement_filter=self.refinement,
                          checked_sources=self.checked_sources)
        extra = {key: value for key, value in self.state.items()
                 if key not in {"schema_version", "checked_files", "current_file", "state_error"}}
        save_browser_state(self.output, sorted(self.checked), self.current, **extra)

    def show(self):
        rows = self.visible()
        self.page = min(self.page, max(0, (len(rows) - 1) // self.page_size))
        page = rows[self.page * self.page_size:(self.page + 1) * self.page_size]
        if self.current is None and page:
            self.current = page[0]["file"]
        view_label = VIEWS.get(self.view, self.view)
        self.write(f"\n当前查看：{view_label}，共 {len(rows)} 个，第 {self.page + 1} 页；"
                   f"{self._selection_counts(rows)}")
        if hint := self._pose_hint():
            self.write(hint)
            if self.view == "recommended" and not rows and not self.filters:
                self.write("本轮没有后处理推荐。输入 view all 查看所有版本。")
                return
        if self.view == "recommended":
            self.write("这是推荐的小集合；全部几何候选保留在候选库中，不需要逐个浏览。")
        self.write("当前 勾选  编号 | 构型组/姿态 | 同组成员 | 相对单点能(eV) | 用途 | 标记")
        for row in page:
            self.write(f"{'>' if row['file'] == self.current else ' '}  "
                       f"{'[x]' if row['file'] in self.checked else '[ ]'} {row.get('display_id', row['candidate_id'])} "
                       f"({_structure_label(row)}) | "
                       f"{row.get('similarity_group_label') or label(row.get('binding_mode'))} | {row.get('group_member_count', '—')} | "
                       f"{distance_text(row.get('relative_model_energy_eV'))} | {label(row.get('selection_tier'), '—')} | {flags_text(row.get('flags'))}")
        if not rows:
            self.write(f"无匹配结果；当前条件 {self.filters}，输入 clear 清除。")

    def detail(self, row):
        self.current = row["file"]
        if identity := self.pose_identity(row):
            self.write(identity)
            self.write(self._pose_hint())
        self.write(f"\n#{row['candidate_id']}  {Path(self.output) / row['file']}")
        reason = "" if identity and not row.get("selection_reason") else f"；推荐原因 {label(row.get('selection_reason'))}"
        self.write(f"结构身份：{row.get('structure_id', '未记录')}；状态 {_structure_label(row)}；"
                   f"后处理轮次 {row.get('refinement_id') or '无'}{reason}")
        for line in endpoint_evidence_lines(row):
            self.write(line)
        if row.get("ranking_evidence"):
            self.write("比较依据：" + label(row["ranking_evidence"]))
        agreement = decoded(row.get("model_agreement"), {})
        if agreement and len(agreement.get("normalized_ranks", [])) > 1:
            self.write("各模型相对名次（0 最前、1 最后）：" + "、".join(f"{value:.3f}" for value in agreement["normalized_ranks"])
                       + f"；名次跨度 {agreement['rank_span']:.3f}，不是校准不确定度。")
        if row.get("similarity_group_id"):
            scope = "本轮合格终点中" if row.get("structure_state") == "pre_relaxed" else "本轮描述符池内"
            self.write(f"构型组：{row.get('similarity_group_label')}；{scope} {row.get('group_member_count')} 个成员；组内最低能量代表 #{row.get('group_representative_id')}。")
            self.write(f"与组代表的差异：SOAP {distance_text(row.get('group_soap_distance'))}；高度 {distance_text(row.get('group_height_difference_angstrom'))} Å；倾角 {distance_text(row.get('group_angle_difference_degrees'))}°。")
            if row.get("selection_tier"):
                self.write(f"选样用途：{label(row['selection_tier'])}；最近推荐代表 #{row.get('nearest_selected_candidate_id') or '无'}；SOAP 距离 {distance_text(row.get('nearest_selected_soap_distance'))}。")
            if row.get("selection_explanation"):
                self.write("保留依据：" + row["selection_explanation"])
            self.write(f"输入 group {row['similarity_group_id']} 可展开同组成员，比较组内能量与姿态变体。")
            if self.metadata.get("exported_selection"):
                self.write("本导出目录只含所选结构，完整组成员保留在源任务；这里展开仅显示已导出的成员。")
        if row.get("model_status"):
            if row.get("model_mode") == "single_point":
                self.write(f"模型状态：{label(row['model_status'])}；同轮单点相对能 {row.get('relative_model_energy_eV', '未记录')} eV（非吸附能）")
                self.write(f"最大原子力：{row.get('max_force_eV_per_angstrom', '未记录')} eV/Å；坐标未改变，未进行优化。")
            else:
                self.write(f"模型状态：{label(row['model_status'])}；数值收敛 {label(row.get('numerical_converged'))}；"
                           f"同轮同模型复合体系相对能 {row.get('relative_model_energy_eV', '未记录')} eV（非吸附能）")
        self.write(f"结合方式：{label(row.get('binding_mode'))}；吸附侧：{label(row.get('surface_side'))}")
        self.write(f"锚点分子内编号：{row.get('anchor_indices') or '未记录'}；"
                   f"输出 POSCAR 编号：{row.get('anchor_poscar_indices') or '未记录'}")
        distances = decoded(row.get("contact_distances"), [])
        for index, edge in enumerate(decoded(row.get("expected_contacts"), [])):
            actual = distances[index] if index < len(distances) else "未记录"
            caption = "实际几何近邻" if row.get("structure_state") == "pre_relaxed" else "预期接触"
            target = "" if row.get("structure_state") == "pre_relaxed" else f"目标 {distance_text(edge.get('target_distance'))} Å；"
            self.write(f"{caption} {index + 1}：分子 POSCAR#{edge.get('molecule_poscar_index', '未记录')}"
                       f" → 基底 POSCAR#{edge.get('surface_poscar_index', '未记录')}，镜像 {edge.get('image')}；"
                       f"{target}实际 {distance_text(actual)} Å")
            if row.get("structure_state") != "pre_relaxed" and edge.get("distance_prior"):
                from .contact_distances import prior_text
                self.write("  初始距离依据：" + prior_text(edge["distance_prior"]))
        nearest = decoded(row.get("nearest_pair"), {})
        if nearest:
            self.write(f"全局最近对：{nearest.get('molecule_element')}#{nearest.get('molecule_poscar_index')} ··· "
                       f"{nearest.get('surface_element')}#{nearest.get('surface_poscar_index')}，"
                       f"{distance_text(nearest.get('distance'))} Å；镜像 {nearest.get('image')}。")
        else:
            self.write("全局最近对：未记录。")
        self.write(f"几何标记：{flags_text(row.get('flags'))}")
        for evidence in geometry_evidence_lines(row):
            self.write(evidence)
        angles = [(caption, row.get(key)) for key, caption in
                  (("azimuth", "方位角"), ("tilt", "倾角"), ("roll", "自转角"))]
        if any(value is not None and value != "" for _, value in angles):
            self.write("提案取向角：" + "；".join(f"{caption} {distance_text(value)}°" for caption, value in angles))
        else:
            self.write("取向记录：" + ("已保存三维旋转记录" if row.get("orientation") else "未记录"))
        self.write("修复来源：" + record_text(row.get("repair")))
        self.write("几何距离和采样权重不代表吸附能。")
        self.write(f"我的备注: {self.notes.get(row['file'], '')}")

    def command(self, line):
        lexer = shlex.shlex(line, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        cmd = next(lexer, None)
        if cmd is None:
            return True
        cmd = {"0": "q", "1": "v", "2": "list", "3": "export-recommended", "4": "summary",
               "返回": "q", "列表": "list", "三维": "v"}.get(cmd, cmd)
        if _WINDOWS and cmd in {"export", "export-recommended"}:
            # These are paths, not shell escapes. Keep UNC prefixes and trailing separators.
            lexer.escape = ""
        args = list(lexer)
        if cmd in {"list", "l"}:
            self.show()
            return True
        if cmd == "log":
            logs = sorted(Path(self.output).glob("session-*.log"), key=lambda path: path.stat().st_mtime)
            if not logs:
                self.write("任务没有会话日志；可用 summary 查看已有记录。")
            else:
                self.write(f"完整日志：{logs[-1]}")
                for line in logs[-1].read_text(encoding="utf-8").splitlines()[-80:]:
                    self.write(line)
            return True
        if cmd in {"v", "gui"}:
            if args:
                raise ValueError("输入 v 打开当前任务的三维勾选窗口。")
            from .native_launcher import launch_picker
            self.save()
            launch_picker(self.output, write=self.write)
            self.__init__(self.output, read=self.read, write=self.write, refine_callback=self.refine_callback)
            self.write(f"已返回 · {self._selection_counts(self.visible())}")
            return True
        if cmd == "summary":
            if hint := self._pose_hint():
                self.write(hint)
            for line in screening_summary(self.result, self.rows):
                self.write(line)
            for item in self.result.get("refinement_runs", []):
                self.write(f"后处理 {item['id']}：{label(item.get('status'))} {item.get('error') or ''}")
            for warning in self.result.get("catalog_warnings", []):
                self.write("后处理记录提示：" + warning)
            self.write("输入 log 查看最近会话日志（含完整重放命令）。")
            return True
        if cmd == "export-recommended":
            if len(args) > 1:
                raise ValueError('export-recommended ["导出根目录"]')
            rows = [{**row, "user_note": self.notes.get(row["file"], "")} for row in
                    view_rows(self.rows, "recommended", self.refinement, self.result.get("active_refinement"))]
            if not rows and self.metadata.get("pose_comparison"):
                action = '输入 export "目标目录" 导出勾选。' if self.checked else _MANUAL_EXPORT
                raise ValueError("本轮没有后处理推荐，3 不导出手动勾选。" + action)
            result = export_selected(self.output, rows, args[0] if args else Path(self.output) / "exports", layout="directories")
            self.write(f"已导出本轮推荐的 {result['count']} 个结构：{result['output']}；复制整个小目录到本机 GUI 即可浏览。")
            return True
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
            self.write(f"新一轮后处理状态：{label(record.get('status'))}；{record.get('error') or ''}；原有结果和选择保留。")
            self.save()
            return True
        if cmd == "resume":
            if len(args) > 1:
                raise ValueError("resume [轮次名]；不指定时续接最近未完成的分阶段轮次。")
            from .staged_screening import resume_result
            self.save()
            source = args[0] if args else None
            record = (self.resume_callback(self.output, source) if self.resume_callback else
                      resume_result(self.output, source_round=source, log=self.write))
            self.result, self.rows, self.metadata = load_run(self.output)
            self.by_id = {row.get("display_id", str(row["candidate_id"])): row for row in self.rows}
            self.by_id.update({row["structure_id"]: row for row in self.rows})
            self.view, self.refinement, self.filters = "recommended", None, {}
            self.write(f"分阶段续接：{label(record['status'])}；{record.get('error') or ''}")
            self.save()
            return True
        if cmd == "reselect":
            if args:
                raise ValueError("reselect 不接受参数；复用当前选定的单点轮次。")
            from .single_point import reselect_result
            self.save()
            record = (self.reselect_callback(self.output, self.refinement) if self.reselect_callback else
                      reselect_result(self.output, source_round=self.refinement, log=self.write))
            self.result, self.rows, self.metadata = load_run(self.output)
            self.by_id = {row.get("display_id", str(row["candidate_id"])):row for row in self.rows}
            self.by_id.update({row["structure_id"]:row for row in self.rows})
            self.view, self.refinement, self.filters = "recommended", None, {}
            self.write(f"重新分组与选样：{label(record['status'])}；新增模型调用 0 次；{record.get('error') or ''}")
            self.save()
            return True
        if cmd == "group":
            if len(args) != 1:
                raise ValueError("group 构型组编号，例如 group G45")
            available = view_rows(self.rows, "all", self.refinement or self.result.get("active_refinement"), self.result.get("active_refinement"))
            group = args[0]
            if not any(row.get("similarity_group_id") == group for row in available):
                raise ValueError("本轮没有此构型组；输入 view groups 查看组代表。")
            view = "endpoints" if any(row.get("similarity_group_id") == group and row.get("structure_state") == "pre_relaxed" for row in available) else "original"
            self.view, self.filters, self.page = view, {"group":group}, 0
            self.show()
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
            self.show()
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
                    self.set_checked(row, row["file"] not in self.checked)
                elif cmd == "note":
                    self.notes[row["file"]] = " ".join(args[1:])
                else:
                    self.detail(row)
        elif cmd in {"all", "none"}:
            for row in self.visible():
                self.set_checked(row, cmd == "all")
        elif cmd == "fill":
            from .selection_groups import supplement_initial
            if len(args) != 1 or not args[0].isdigit():
                raise ValueError("用法为 fill 3，保留所有勾选并从当前筛选补选几何初态。")
            visible = self.visible()
            added = supplement_initial(visible, self.export_rows(), int(args[0]),
                                       missing=self.result.get("missing_files", ()))
            for row in added:
                self.set_checked(row, True)
            self.write(f"按几何覆盖补选 {len(added)} 份，合计 {len(self.checked)}/{args[0]}。"
                       + " ".join(f"#{row['candidate_id']}" for row in added))
            self.write(self._selection_counts(visible))
        elif cmd == "filter":
            proposed = {}
            for term in args:
                key, separator, value = term.partition("=")
                if not separator or key not in {"mode", "side", "element", "flag", "group", "category", "hypothesis"} or not value:
                    raise ValueError("筛选格式：filter mode=pair side=top element=Ni,Ag flag=yes")
                proposed[key] = value
            self.filters, self.page = proposed, 0
        elif cmd == "clear":
            self.filters, self.page = {}, 0
        elif cmd == "export":
            if not args or len(args) > 2:
                raise ValueError('用法：export "目标目录" [flat|directories]')
            rows = self.export_rows()
            result = export_selected(self.output, rows, args[0], layout=args[1] if len(args) == 2 else "directories")
            self.write(f"已导出 {result['count']} 个：{result['output']}")
        elif cmd == "preview":
            result = export_preview(self.output, self.export_rows())
            self.write(self._selection_counts(self.visible()))
            if any(row.get("pose_variant") for row in result["candidates"]):
                self.write(self._pose_hint())
            if not result["count"] and self.metadata.get("pose_comparison"):
                self.write("尚未勾选。" + _MANUAL_EXPORT)
            self.write(f"导出预览：{result['count']} 个结构，非平衡扰动 {result['non_equilibrium_count']} 个，"
                       f"源文件 {result['source_bytes']/1024:.1f} KiB，未登记散列 {result['unregistered_digest_count']} 个。")
            if result["conflict"]:
                self.write(result["conflict"])
            for row in result["candidates"][:20]:
                self.write(f"#{row['candidate_id']} {row['source_file']} {_structure_label(row)} "
                           f"{row['selection_refinement_id'] or '生成任务'} · {row['vasp_task']} · {row['user_note']}")
        elif cmd != "help":
            raise ValueError("未知命令，输入 help 查看操作。")
        if cmd == "help":
            if self.metadata.get("pose_comparison"):
                self.write("1 / v 三维挑选；2 / l 列表；3 / export-recommended 仅导出后处理推荐；4 / summary 详情；0 / q 返回；log 完整日志。")
                self.write(_MANUAL_EXPORT)
            else:
                self.write("1 / v 三维挑选；2 / l 列表；3 导出推荐；4 / summary 详情；0 / q 返回；log 完整日志。")
                self.write('常用：n/p 翻推荐页；show 编号 看详情；export-recommended 一次导出本轮推荐；summary 查看 ML 与选样状态。')
            self.write('v 打开三维勾选窗口（与 VESTA 一样使用当前图形会话）；关闭后回到终端。')
            self.write('n/p 翻页；show 编号 查看；pick 编号... 切换勾选；note 编号 备注；\n'
                       'filter mode=pair side=top element=Ni,Ag flag=yes；category=non_equilibrium 筛非平衡；clear 清筛选；\n'
                       'filter hypothesis="偏心 N1 修复" 按结合假设查找，支持 #编号、近C-Cu、实测角 45°\n'
                       'fill 3 保留勾选，从当前筛选的几何初态按覆盖补至 3 份，不足留空。\n'
                       'all/none 勾选/清除当前筛选；preview 查看导出清单；export "目录" flat|directories；q 保存返回。')
            self.write("view recommended|groups|original|endpoints|reactive|nonphysical|review|all 切换结构视图；group G编号 展开同组；resume [轮次] 继续分阶段筛选；reselect 复用分数重新选样；round all|轮次名；"
                       '不同状态请使用列表中的完整编号；refine ["本地配置.json"] 新一轮后处理。')
        self.save()
        if cmd in {"n", "p", "filter", "clear"}:
            self.show()
        elif cmd in {"pick", "all", "none"}:
            self.write(self._selection_counts(self.visible()))
        elif cmd == "note":
            self.write("备注已保存。")
        return True

    def run(self):
        hint = self._pose_hint()
        recommended = view_rows(self.rows, "recommended", self.refinement if hint else None,
                                self.result.get("active_refinement"))
        kind = "后处理推荐" if hint else "推荐"
        self.write(f"\n结果：{kind} {len(recommended)} 个；候选库 {self.result['stats'].get('accepted', len(self.rows))} 个；"
                   f"{self._selection_counts(self.visible())}")
        if hint:
            self.write(hint)
            self.write(_MANUAL_EXPORT)
        summary = screening_summary(self.result, self.rows)
        if len(summary) > 1:
            self.write(summary[1])
        elif not recommended and not hint:
            self.write("尚无推荐选样记录，可在详情中核对流程。")
        if self.result["missing_files"]:
            self.write(f"缺失文件 {len(self.result['missing_files'])} 个；原有记录和勾选仍保留。")
        if self.state.get("state_error"):
            self.write(self.state["state_error"])
        for warning in self.result.get("catalog_warnings", []):
            self.write("后处理记录提示：" + warning)
        shortcut = "3 仅导出后处理推荐" if hint else "3 导出推荐"
        self.write(f"1 三维挑选　2 查看列表　{shortcut}　4 详情　0 返回（help 更多操作）")
        try:
            while True:
                try:
                    if not self.command(self.read("结果命令 > ")):
                        break
                except FileNotFoundError:
                    self.write("结果文件已移动或缺失。输入 0 返回，重新选择完整的结果目录。")
                except (ValueError, OSError) as error:
                    self.write(f"操作未完成：{error}")
        finally:
            self.save()
