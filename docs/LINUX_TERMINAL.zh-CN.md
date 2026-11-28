# Linux 离线终端版 3.7

同一源码提供桌面 GUI、参数 CLI 和终端向导。终端向导使用数字菜单和逐行输入，适用于 SSH、tmux、screen 及无 DISPLAY 节点；不会导入 Tk、Qt、VTK，也不会联网查询物种。目录入口采用可修改的 `balanced-offline-3.7.0` 联合流程；兼容几何算法与参数 CLI 保持原有行为。具体默认值、流程开关和结果身份见 [推荐流程说明](WORKFLOW.zh-CN.md)。

`--tui` 的标准输入、输出和错误流统一采用 UTF-8，避免 Windows 代码页或日志重定向导致中文菜单乱码。

## 启动与安装

需要 Python 3.12 及核心依赖：

```bash
python -m pip install -r requirements-core.txt
python -m pip install -r requirements-backend.txt
python -m pip install --no-deps --target .backends/catkit CatKit==0.5.4
python tools/install_cli.py --python /absolute/path/to/python
adsorb
# 不安装命令时：
./start_linux.sh
```

启动器依次使用 `ADSORPTION_PYTHON` 指定的解释器、项目 `.venv`、已激活的虚拟环境、PATH 中的 python3。保留调用目录，列出其中的 POSCAR/CONTCAR，输出默认在所选源文件目录旁另建 `adsorption_001`。可输入其他路径并修改输出位置。也可以直接：

```bash
python /path/to/AdsorptionEnumerator/adsorption-C.py --tui
python adsorption-C.py --tui --poscar '/path/表面 POSCAR' --output-dir '/work/吸附结果'
```

命令参数可预填终端设置；`--cli` 仍用于脚本与调度器批量运行。无参数调用 `adsorption-C.py` 保留桌面 GUI 行为。`--tui --online` 会明确报错。启动器不自动安装或升级依赖。

集群无网络时，在联网的、与集群 Python/CPU/glibc 兼容的 Linux 环境准备 wheelhouse：

```bash
python -m pip download --only-binary=:all: -r requirements-core.txt -d wheelhouse
```

将源码和 wheelhouse 一起传入集群，再在用户自己的虚拟环境安装：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheelhouse -r requirements-core.txt
```

macOS/Windows 的 wheel 不能直接用于 Linux。跨平台下载时须显式指定 Linux 平台标签、CPython 版本和 ABI。特别是旧系统的 glibc 2.17，不能直接加载要求 glibc 2.28 的当前 RDKit wheel。可使用站点提供的 Singularity/Apptainer 和较新运行时，在只读容器内创建并使用用户虚拟环境；安装仍使用本地 wheelhouse。容器镜像、解释器和绑定路径应由实际站点确定，不改共享 Python 或系统 libc。

## 新建任务

主页输入 `1` 从当前目录开始，明确选择表面；中间体一行一个，单个/批量共用一个清单。解析后核对摘要，`1` 改表面/区域，`2` 改采样，`3` 改流程与预算，`4` 改输出，`y` 执行。启动和摘要都会提醒参数不是固定值，所有步骤均可按需要调整。

详细五步向导在主页 `4` → `1`；详细批量在 `4` → `2`。每一步都支持 `/back` 返回、`/cancel` 保存草稿返回主页；回车保留提示中的当前值。第一次使用可从 `4` → `5` 载入 Cu(111)+CO₂ 小型离线示例，预算仅用于熟悉操作。

1. **基底**：输入 POSCAR 路径，显示元素、原子数、固定约束和真空判断，选择 top/bottom/both 与面内扩胞。疑似体相不会自动接受；特殊模型需明确选择 manual。编号始终对应原始基底。
2. **分子**：支持 SMILES、内置名称/CAS、本地库、分子文件。裸 `CO` 会选择一氧化碳或 SMILES 甲醇。多组分 CIF 显示列表选有限分子，周期网络由读取器拒绝。显示分子式、电荷、多重度、H 数、来源和原子编号；电荷/多重度可覆盖或保持未知。
3. **区域与锚点**：输入 `1,3,5-8` 这样的编号或范围；`-` 表示全表面/不指定。区域 any 表示至少一个中心在选区，all 表示全部中心在选区。允许锚点与必须同时结合的锚点分开设置，最多两个独立必需锚点。
4. **采样**：选择单齿、同中心双齿、跨中心双齿、π、环面、自由取向；设置构象数、总起点预算、每层上限。高级设置可修改位点类型、距离倍率、角度、偏心、自由取向、种子和参考几何策略。
5. **核对**：显示输入、吸附侧、区域、结合方式、预算、输出位置和等价 CLI。准确位点与分层数在枚举后输出；总预算不足每层一个起点时明确报错。选 e 可返回编辑，s 保存草稿，y 才开始生成。

生成时显示阶段、原始起点与保留数。Ctrl+C 或 SIGTERM 请求停止；程序在可取消边界结束并写出已有结果及核心元数据。准备阶段尚无候选时也记录取消状态。强制 SIGKILL、系统崩溃或磁盘写入失败不属于可恢复检查点；当前只恢复设置与已完成结果，不提供从中间起点继续计算。

## 结果浏览与导出

输入候选的实际编号，不依赖当前表格行号。当前浏览项与勾选集合分开，筛选不会清空已勾选项。

```text
n / p                              下一页 / 上一页
show 6                             显示候选 6 的全部锚点与接触
pick 6 59                          切换候选 6、59 的勾选
note 6 跨两个金属，优先送算           备注（空备注清除）
filter mode=pair side=top element=Ni,Ag flag=yes
clear                              清除筛选
all                                勾选当前筛选的全部结果
none                               清除当前筛选内的勾选
export "/path/我的选样" flat        集中导出 .vasp
export "/path/我的选样" directories 每个构型一个目录、结构名 POSCAR
q                                  保存浏览状态并返回主页
view recommended                   当前轮推荐结构
view original                      全部几何初态
view endpoints                     模型终点
view review                        待检查结构
view all                           全部结构版本
round refinement_...               指定后处理轮次；round all 恢复
refine "/path/backend.json"         以本地配置建立新一轮后处理
```

筛选中的各条件取交集，`element=Ni,Ag` 要求同时接触 Ni 和 Ag；flag 支持 yes/no 或具体标记名。详情分别显示预期接触目标/实际距离、全局最近原子对、POSCAR 编号及周期镜像；旧任务缺字段显示未记录。几何分数与采样权重不作为吸附能。

勾选、备注、当前结构身份和终端筛选保存在结果目录的 `browse_state.json`；只读目录则保存到个人配置目录。桌面 GUI 与终端共用勾选、备注和结构视图，各自保留其他筛选字段。整个结果目录移动后可通过主页 `2` 重开。同候选不同终点按列表中的完整 `编号@轮次` 选择；省略轮次而产生歧义时会提示。导出先校验全部源文件，再复制到唯一新目录，附带身份、散列及备注；不修改原 POSCAR。

## 重复任务与本地物种库

主页 `4` 打开最近任务，或沿用基底换分子、沿用分子换基底。更换分子清除旧锚点、电荷和多重度覆盖；更换基底清除旧表面选区。主页 `5` 载入上次保存的设置草稿；这是重新设置/运行，不是计算续跑。主页 `6` 可保存或载入预设。

主页 `2` 先设置共用基底和采样参数，再逐行加入多个中间体，逐项离线解析、显示身份并确认，最后展示配对清单。批处理逐项重置分子专属锚点/电子态覆盖；一个任务失败后其他任务继续，输出 `queue.json`。每项输出独立，可从最近任务打开。首版批队列不提供每个分子的独立锚点编辑；有这种需求时分别使用单任务向导。

主页 `6` 可导入 UTF-8 JSON 物种库，格式为名称/CAS 对应 SMILES，例如：

```json
{"methanol":"CO","甲醇":"CO","67-56-1":"CO"}
```

导入先逐项验证，全部通过才合并保存。本地库中的名称/CAS 优先匹配；显式 `smiles:`/`inchi:` 不经过名称库。未知 CAS 无法离线推导结构，会提示改用 SMILES/文件。任务记录默认位于 `$XDG_CONFIG_HOME/AdsorptionEnumerator/tasks.json` 或 `~/.config/AdsorptionEnumerator/tasks.json`；同目录保存 `terminal-draft.json` 和 `species.json`。可用 `--task-store /work/config/tasks.json` 改到可写目录。

## 验证范围

终端回归禁止 socket 联网，实跑从向导到 POSCAR 导出的流程，验证重开、移动目录、勾选/备注、CO 歧义、本地库、批处理失败隔离。独立子进程验证不导入图形组件和真实 SIGTERM 后保留候选。核心、GUI 和渲染继续按独立进程分组验证；集群部署记录见 `VALIDATION.md`。这些工程验收不扩大现有科学规则的适用范围。

仅安装核心依赖的集群验收使用 `python tools/verify.py headless`。它运行生成核心、报告/身份/任务逻辑与终端测试，明确排除三个会导入 Tk 的桌面适配测试；包含桌面组件的开发环境仍可运行原有 `core`/`gui`/`render`/`all`。不以自动跳过导入错误来掩盖终端依赖问题。
