# Linux 完整可视化入口与有界内部柔性（2026-12-05）

本文保留当次实现与实测记录；当前接口与默认值以[当前计算规范](CURRENT_STANDARD.zh-CN.md)为准，历史兼容路径已删除。
入口实现为 `3621474`，修正筛选后的固定原子约束并冻结最终算法为 `6f5d087`。本轮将 Linux 日常入口接到现有完整桌面，继续使用同一生成引擎、结果目录和导出逻辑；新增固定接触锚点的有限内部构象提案。没有新模型接口或集群作业管理。

## 一条命令进入，后续在窗口完成

在 Linux 本地桌面或已有 X11 转发的 SSH/MobaXterm 会话中运行：

```bash
adsorb
# 或先选定表面，路径可含空格：
adsorb '/work/Ag surface/POSCAR'
```

默认不再逐行询问参数。窗口内可以选择／拖入表面、输入或导入分子、确认身份、设置选区与锚点、科研目标和预算，查看进度、取消、切换三维结构、筛选勾选、备注、重新后处理、运行队列并导出。已有任务从“打开已有结果”或最近任务进入。无参数入口保留已有桌面偏好；显式参数能预填到实际桌面，不再被忽略。

结果页“批量勾选 / 更多操作”→“搜索覆盖与未访问区域…”提供中文审计窗口，显示分支／位点访问、未访问原因、化学份额及几何拒绝计数。旧任务缺审计时显示未记录，不补造零覆盖。

内嵌三维默认全部层、实线晶胞、关闭原子编号，仍可切换。超过既有基底预览原子上限时继续使用有限预览，源 POSCAR 保持完整。Tk 主进程与 VTK 渲染工作进程分离；内嵌与独立窗口复用 `ADSORPTION_VIEWER_PYTHON`／`.backends/native-env` 的解释器和专用 Mesa、字体、XKB、locale 设置。只有任务自己的子进程使用这些环境，保留 Xauthority，不修改全局环境。

桌面解释器需要 tkinter，以及 `requirements.txt`。完整三维需要 `requirements-optional.txt`，SOAP／科学后端需要 `requirements-backend.txt`。没有 X11 连接时入口返回 2，并说明连接方式，不悄悄进入文字问答。X11 连接存在但 Tk 无法打开时也返回可读错误。无显示环境仍可使用下面的 CLI 或显式 `adsorb tui`。

已安装默认 `start_linux.sh` 的命令更新源码后会使用新路由。站点自定义容器启动器若硬编码了 `--tui`，需按 [Linux 说明](LINUX_TERMINAL.zh-CN.md)迁移末行；本轮不自动改写集群配置或部署集群安装。

## 留给自动化脚本的独立入口

`adsorb --cli ...`（或 `adsorb cli ...`）始终无图形、无交互。必须提供分子，缺参数直接返回 2，不等待 `input()`。`adsorb tui`／`--tui` 明确进入旧文字向导，保留无显示人工使用方式。

```bash
adsorb --cli --json --poscar /work/Ag/POSCAR \
  --adsorbate 'smiles:n1ccccc1' --offline --no-plot \
  --conformers 4 --max-candidates 128 --budget-per-stratum 64 \
  --output-dir /work/batch/pyridine \
  > result.json 2> progress.log
```

`--json` 的 stdout 为一份 `adsorption-cli-result-1` 文档，含 `exit_code` 和 `result`，结果保留 output、metadata、文件路径及统计；生成输入错误记录 `error`。进度与诊断在 stderr。参数语法错误由 argparse 返回 2 并写 stderr，不能假设每种进程失败都生成 JSON。普通不带 `--json` 的日志输出仍保留。显式 CLI、JSON 与文字向导均使用 UTF-8 标准流，严格 ASCII／Windows 环境也保留可读中文错误。

退出码：0 完成；2 参数或输入错误；3 无有效候选；4 后处理未完整完成；5 内部拟合预算用尽且部分结果保留；130 取消。脚本同时检查退出码及结果状态。

例如 `molecules.txt` 每行一个明确的 `smiles:...` 或 `name:...`，可直接串行批量生成：

```bash
mkdir -p batch
task_index=0
while IFS= read -r molecule || [ -n "$molecule" ]; do
  [ -n "$molecule" ] || continue
  task_index=$((task_index + 1))
  if adsorb --cli --json --poscar /work/Ag/POSCAR \
      --adsorbate "$molecule" --offline --no-plot \
      --conformers 4 --max-candidates 128 --budget-per-stratum 64 \
      --output-dir "batch/task_${task_index}" \
      > "batch/task_${task_index}.json" 2> "batch/task_${task_index}.log"; then
    task_status=0
  else
    task_status=$?
  fi
  printf '%s %s\n' "$task_index" "$task_status"
done < molecules.txt
```

该示例串行执行，不自行在登录节点后台并发多个任务。已有进程资源预算、模型分流及生成预算继续适用。桌面的“复制 CLI”可将实际可视化设置转换为同一套参数，供同学编写批量脚本。

## 固定锚点的有限内部搜索

新增 `--constrained-internal-samples N`，范围 0–8，默认 0。每父候选按相同图生成有限 ETKDG 内部候选，固定全部实际接触锚点，再仅对其他原子执行有界 MMFF94／UFF 拟合。支持有限环构象和柔性骨架提案；保留指定立体化学，接触锚点坐标逐位保持。

仅中性闭壳层、显式氢、图与坐标一致、分子力场参数完整且不超过 256 原子的分子符合本入口。自由基、带电或参数未知不强行套用，跳过原因进入 `generation_work.constrained_internal_skipped`，原始候选继续保留。分子内能量及相对父构型变化只作诊断，既不是吸附能，也不是相对全局最低构象的应变能；高能候选不因此删除。分子力场数值收敛与 ML 终点收敛分别记录。

版本为 `anchor-constrained-internal-1`。嵌入和分子力场评价共用拟合预算，提案共用原始预算，父队列最多 32 个。单次拟合的能量／梯度调用受 `torsion_max_evaluations` 硬限制，评价内部检查取消。父编号、坐标散列、固定原子、逐原子位移与能量参考均可追查；重放拒绝改变受保护锚点的篡改记录。候选仍经过原碰撞、周期、身份及严格去重检查。

固定锚点或固定重原子的内部提案禁用后续整体平移／旋转修复，版本 `fixed-internal-atoms-preserved-1`；否则修复会悄悄打破已经建立的固定约束。碰撞提案按实际坐标记录并拒绝，原始候选保留。回归及最终候选检查覆盖筛选之后的坐标，不能只用拟合函数返回值证明约束保持。

桌面已开放“锚点固定内部构象数”“单次内部拟合评价上限”“联合拟合多齿接触与非环扭转”“启用实验三齿映射”。旧任务缺参数恢复关闭，不继承上一个任务。实验三齿仍是既有受限映射，不扩称任意 N 齿统一接触图。

## 验证范围

本机完成独立乙二醇／环己醇双、三锚点回归：锚点完全不动，环与骨架可变，键几何保持合理，逐原子变换可重放；检查自由基／带电跳过、评价次数硬上限、共享预算耗尽保留结果及取消。真实 CLI 子进程检查一份 JSON、stderr 进度、非零错误状态和缺分子不等待输入；实际 shell 启动器另做无显示生成检查。

最终算法 `6f5d087` 复用上轮冻结的六体系清单、开发／留出划分及种子 17，以相同 32 原始起点比较 `internal` 与新增 `constrained`，共 12 次独立进程。后者只增加每父候选最多 2 次固定锚点内部提案；两者均采用修正后的固定原子筛选策略。12 次全部完成并各用满 32 起点，6 对的输入、共同配置、源码身份、实际抽样数及策略完整性均一致。

严格去重后的几何保留变体数（`internal → constrained`）：

- Cu(100)–CO：`6 → 6`。
- CuAg(111)–羟胺：`32 → 32`。
- 石墨烯–吡啶：`23 → 25`。
- MgO(100)–乙二醇：`25 → 26`。
- 羟基化 MgO–环己醇：`26 → 26`。
- 缺陷 Cu(111)–甘氨酸：`20 → 19`。

总计 `132 → 134`。新增策略实际生成 24 个固定锚点内部提案；并对两策略中 78 个已保留内部提案逐项核对父候选锚点坐标完全一致、没有整体修复。各体系存在增减，不将严格不同数量当作能量盆地数。

生成 CPU 总计 `52.593 → 55.584` 秒，生成墙钟 `52.900 → 56.064` 秒；独立工作进程 RSS 高水位 216.5–253.4 MiB。串行进程、线程环境上限 2、低优先级，无模型。成本与计数仅来自一个种子的小规模几何检查，不证明新策略科学效果优于原策略，默认仍关闭。

复跑可使用 `python tools/compare_search.py --suite internal6 --budgets 32 --seeds 17 --strategies internal constrained --isolated --output /path/to/new-result`。冻结清单 SHA-256 为 `ec94d3415ae77703ec4bb9db9b4694076d1ef11a30f328c7572e03db094d4f8e`；最终 `comparison.json` SHA-256 为 `fa5d988efb432ddf94e5ae17a62da1b104cce5bca7eedb9497915f2abfddddb5`。原始输入与结构保留在本机验收目录，不提交源码仓库。

GUI 验证包含真实离线生成、三维预览、勾选导出、重开、中文覆盖窗口和新参数往返；旧任务恢复另有回归。渲染测试与 Tk 分进程执行。新增 Linux Desktop CI 安装真实 Tk／Qt／VTK，在 Xvfb 下分别执行 GUI 和渲染组；不能用纯逻辑测试通过代替该任务结果。

本机完整 Core：1,345 通过、3 跳过（49.01 秒）；GUI：197 通过（19.04 秒）；渲染：29 通过（11.34 秒）。固定原子修复与相关核心定向测试 62 项通过。随后为 JSON 管道补充强制 UTF-8 与严格 ASCII 环境回归，入口专项另行复测；不依赖调用终端默认编码。

本轮没有真实 ML／DFT 科研计算。固定锚点内部候选仍是有限搜索，尚未证明低能盆地召回改善；任意多齿完整联合柔性及 DFT 召回仍待独立验收。
