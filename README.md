# AdsorptionEnumerator

完整离线发行物为 macOS Apple Silicon 的 `AdsorptionEnumerator.app`，随包带上 Python/Tk、全部位点／SOAP／三维／辅助库、预编译绘图宿主，以及现有两个 MACE 模型和独立环境。复制整包即可使用，无首次安装或下载。构建、版本清单及搬移验收见[完整离线发行包](docs/SELF_CONTAINED_RELEASE.zh-CN.md)。下方依赖安装命令用于源码开发环境。

macOS 的「吸附物 → 二维绘图」只保留与工作台一体的内嵌编辑器，支持模板库、并环、立体键、整理和旋转。吸附物输入、绘图信息和自旋集中在右侧，中央留给画布。默认中文，可即时切换 English 并记住选择。绘图资源随程序提供，首次打开即可离线使用。二维改动自动核对并同步三维，点「三维与锚点」直接查看当前绘图；更换输入也会更新二维，有独立草稿时保留供用户选择。三维锚点按已核对的原子映射传回二维。适用平台、草稿与身份保护见[内嵌绘图说明](docs/KETCHER_WORKBENCH.zh-CN.md)。

单个中性 CO 在纯金属上以 C 端接触时，可在「结果与导出」打开「CO 位姿对照…」。在独立目录中同视角比较原始构型和通过检查的平移、转动、联合版本，手动勾选后导出。默认生成流程保持不变。详见[适用范围、复验与云端交接](docs/CO_POSE_HANDOFF.zh-CN.md)。

只有三个计算名额时，先核对物种和允许、必需锚点。生成后在「搜索覆盖」检查未访问的假设，再从「全部几何初态」勾选要保留的结构，按几何覆盖补到三份。导出前确认勾选来源、用途与周期近邻。详见[三份初态的选择与复验](docs/RESEARCH_REVIEW_FIXES.zh-CN.md)。

同一搜索任务的各分层现在共享物理位点访问记录。Ag–NO 的受控摆放在 128 个起点内访问了全部 96 个位点，仍未命中参考几何。独立洁净基底的生产对照、七类位点来源、真实 DFT 轨迹上的模型误差和未验证指标见[有限预算下的吸附搜索与验证](docs/SCIENTIFIC_CORE_20261212.zh-CN.md)。

桌面启动后进入四工作区，依次可操作基底与位点、吸附物、生成与筛选以及结果与导出。工具栏提供任务队列、撤销重做、面板切换和外观设置。交互变化、实测记录和 Qt 原型见[科研桌面工作台](docs/DESKTOP_WORKBENCH.zh-CN.md)。

本轮多齿实验约简逐边核验距离契约、周期端点和方向，并核验实际柔性拟合终点。可选 `--direction-budget-policy regions_v1` 让方向区域共享预算；完整方向与证据继续保留。审核工具加入 Native 对照、多类吸附物及正式导出周期门。实现与成本见[多齿契约与方向预算复审](docs/EDGE_DIRECTION_REVIEW.zh-CN.md)。

当前科学规范为 `unified-science-4.2`。Windows、macOS、Linux、CLI 与 TUI 共用正式周期接触引擎和同一组默认值。仅接受当前配置与数据格式。已删除旧高度网格引擎、旧距离规则及历史任务迁移。角度网格、自由取向、跨周期多齿、柔性与自适应采样继续使用正式引擎。完整变更与验收见[当前计算规范](docs/CURRENT_STANDARD.zh-CN.md)。

选区搜索先分配预算再启动位姿生成；coverage 报告按实际位点和方向记录访问，并将已证明等价约简另行统计。现有本地 DFT 回读尚无可用于召回基准的合格数据集，证据缺口见[预算与 DFT 证据核查](docs/BUDGET_COVERAGE_DFT_READINESS.zh-CN.md)。

接触分项计数、种子约简与方向状态的分离，以及四个现有 DFT 独立几何参考的实际审核见[接触审计与参考验证](docs/CONTACT_AUDIT_REFERENCE_REVIEW.zh-CN.md)；独立参考不冒充程序搜索命中。

方向几何结果与执行状态分别记录；Ag–NO 未覆盖已定位到完整位点池的有限访问，独立参考扩展到八项，见[执行状态与实际反例](docs/EXECUTION_AGNO_REFERENCE_REVIEW.zh-CN.md)。

接触修复与构象质量已升级：几何有效和目标接触保持分别记录；仅消除碰撞的变体保留为探索候选，成功修复须保持全部目标接触。所有构象策略共用电子状态保护，未收敛能量不再抢占已收敛代表。固定基底缓存和批量周期邻居查询通过判定一致性对照；局部耗时、参考审计及真实 DFT 证据边界见[科学质量与筛选成本优化](docs/QUALITY_REVIEW_20261210.zh-CN.md)。

主窗口“基底位点”工作区导入基底后后台分析，联合 native 与真实 pymatgen ASF 提案，保存可跨分子复用的完整位点库。三维支持位点点选、分类／投影框选、等价组高亮及代表显示。限定池和指定多齿组合直接检查实际接触拓扑及共同周期镜像。CLI 用 `adsorb sites POSCAR --output DIR` 建库，生成时以 `--site-catalog` 复用。默认保留完整位点池，代表优先为可选实验策略。操作与前期对照见[位点工作区与等价分析](docs/SITE_WORKSPACE_20261210.zh-CN.md)。

在“吸附物”工作区切到“二维绘图”，可离线编辑原子、键、电荷、显式氢、自由基、立体方向及吸附锚点，核对身份后生成三维并导入。也可直接输入 `CO₂`、`CO2` 或 `O=C=O`。带电中间体请绘制并核对电荷，或使用明确的 SMILES，如 `[OH-]`。所有入口默认 `auto_ensemble`，构象上限 64，按柔性分配并保留参考结构。模型与 SOAP 由明确配置启用，“使用当前推荐设置”不会自动开启模型。结构显示复用自有 vasp-workbench 的 VTK 球棍、晶胞与材质代码，默认全部层、实线晶胞、隐藏编号。

12 月 10 日评审改进：多模型搜索在原推荐预算内联合保留各模型低能优选、排序分歧及几何探索；新增反应性／非物理终点独立视图。实现、真实资料回放和 DFT 对照尚缺的证据见[最终推荐与终点评审处置](docs/RECOMMENDATION_REVIEW_20261210.zh-CN.md)。

真实 Ti–HNO₃/NHOH 的 MLIP → DFT 解离案例已用于改进终点连接证据、可选逐步身份保护与额外模型受力展示。实现、入口和真实轨迹回放的验收边界见[真实案例审核](docs/REAL_CASE_REVIEW_20261206.zh-CN.md)。

独立的吸附构型生产、筛选、推荐、浏览与导出程序。导入表面 POSCAR，输入分子名称、SMILES、CAS 或本地分子文件，枚举周期位点、结合方式、取向和内部构象，筛除严重碰撞并严格去重，最后浏览、勾选和导出 POSCAR。VASP 输入准备、提交、DFT 回收、训练数据集管理及自主势函数训练交由后续流程。

程序服务于**自主势函数训练的数据准备**与**较优吸附构型搜索**。`research_goal="training_data"` 保持原始候选坐标，通过几何与可用模型能量／受力区域覆盖选样，允许相近的非平衡构型，推荐 VASP 单点能量和力标注；`structure_search` 沿用低能代表与有限预优化，推荐 VASP 几何优化。两种用途共用生成引擎和现有势函数接口，原始候选均保留。`model_mode` 仍表示计算方式，训练用途不执行模型预优化。已有任务缺失目标时按 `structure_search` 恢复。模型基础设施阶段性冻结，后续聚焦构型质量、选样成本和真实 VASP 验证。详见[项目定位与实现边界](docs/PROJECT_SCOPE.zh-CN.md)和[两种用途的操作方法](docs/WORKFLOW.zh-CN.md#两种科研用途)。

几何生成在本地运行，不依赖大语言模型、API token、Chem Compute 或集群服务。CLI 与新任务默认离线。Linux 终端向导始终离线，支持导入本地名称/CAS—SMILES 库。参数 CLI 可在有网络环境显式启用 `--online` 查询 PubChem。

当前基线为 `unified-science-4.2`。可选纯几何、几何预选后 ML 和全库 ML。未明确配置时只生成几何候选。模型与 SOAP 由用户配置启用。单点、描述符、预优化起点、优化步数分别限制。不同模型总能量不混合，模型分歧不视为校准不确定度。当前任务续算核对来源指纹。详见[推荐流程与参数](docs/WORKFLOW.zh-CN.md)。

训练用途可选 `--training-perturbations`：在同一原始起点预算内，按实际接触距离、键长与局部杠杆尺度生产受约束的距离、位置、取向和内部几何扰动，记录父候选与可重放变换。`--training-output all|representative|custom` 分别为全部有效结构、代表性选样或指定数量；全部输出跳过模型和 SOAP。`--fit-evaluation-budget` 单独限制内部拟合残差调用。桌面／终端支持非平衡类别筛选与导出预览，桌面还可将父构型设为比较参考，结构源身份在导出前再次核验。操作与参数见[生产与评价预算](docs/WORKFLOW.zh-CN.md#生产与评价预算393)。

## 启动

模型计算前执行 `model-applicability-1.2` 分流：核对明确的训练用途、表面／分子元素、吸附物分子图、电子态、参考方法、权重和共享适配器散列。体相、纯分子、未知用途、缺失权重及明确停用的模型跳过；无匹配模型时继续几何多样性选样。支持 MACE／UMA、CHGNet、CPU NEP、DeepMD，以及已安装 uMLPs 平台的 TACE／TECE、Nequix、Prophet、M3GNet、DPA、EquFlash ASE 接口。跨接口重复识别使用实际权重和加载条件，运行／登记身份单独保存；公共目录在单次分流中共享快照，工作进程仍重新核验权重。加载成功与适合界面分别记录；共享目录只读，兼容处理只在隔离工作进程中进行。详见[模型适用域与分流](docs/MODEL_ROUTING.zh-CN.md)与[共享通用势接入](docs/SHARED_MODELS.zh-CN.md)。

推荐 Python 3.12；桌面模式需带 Tcl/Tk。进入本目录安装依赖：

| 安装范围 | 依赖与能力 |
|---|---|
| Core | `requirements-core.txt`：无界面几何生成、碰撞检查、严格查重、POSCAR 导出；不要求 DScribe。 |
| Scientific | Core ＋ `requirements-backend.txt`：真实 DScribe SOAP 多样性选样；CatKit 按下述独立命令安装。 |
| ML | Scientific ＋ 对应模型环境和本地权重；模型按输入适用域分流，不随 Core 下载。 |
| Desktop | `requirements.txt`：Core ＋ Tk 拖放；完整三维另装 `requirements-optional.txt`。 |
| Full | Desktop ＋ Scientific ＋ 所需的隔离模型环境及三维可选依赖。 |

仅装 Core 时，参数 CLI 不传 `--backend-json`／`--backend-config` 即可运行几何生成，或显式使用 `--backend-json '{"site_backends":["native"],"postprocess":false}'`；终端／桌面向导可在流程设置关闭 SOAP／模型后处理。显式请求 SOAP 而未安装 DScribe 会提示依赖缺失，不以其他向量替代 SOAP。没有适用 ML 模型与没有 SOAP 依赖是两种不同状态。

集群新公共模型目录可用 `python tools/import_model_catalog.py --catalog-root /path/to/platform/extensions/shared-models --backend-config /path/to/current.json --output /path/to/new.json` 登记到现有流程。该工具生成新的显式配置，保留原模型和预算；MACE、SevenNet、MatterSim、MatGL、Orb、UPET、AIMNet2 复用公共平台已有加载器。新增条目默认待核实吸附适用域，安装通过不会自动让体相或纯分子模型参与界面筛选。详见[公共模型目录接入](docs/SHARED_MODELS.zh-CN.md)及[本轮搜索评审处置](docs/SEARCH_REVIEW_20261205.zh-CN.md)。

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-backend.txt
python -m pip install --no-deps --target .backends/catkit CatKit==0.5.4
python adsorption-C.py
```

- macOS：双击本目录的 `start_macos.command`。
- Windows：双击本目录的 `start_windows.bat`。
- 完整三维、Excel 和可选 Qt 查看器：`python -m pip install -r requirements-optional.txt`。
- `tkinterdnd2` 已列入基本依赖；Tk 本身由 Python 发行版提供。

Linux 日常入口现在默认打开完整可视化工作台：在已连接 X11 的终端输入 `adsorb`，或输入 `adsorb POSCAR` 预填表面。表面／分子输入、参数与预算、进度、三维浏览、勾选、备注、重新筛选、任务队列和导出均在窗口操作。桌面使用带 Tk 的 Python；SSH 使用现有 MobaXterm／X11 会话。内嵌预览和独立三维共用隔离 Qt/VTK 运行环境，默认全部层、实线晶胞、隐藏编号。旧文字向导改用 `adsorb tui`；`adsorb --cli ...` 保留无显示、无交互的批量入口，新增 `--json` 将结果与进度分别写 stdout／stderr。完整入口、自动化示例及验收见[Linux 工作台](docs/LINUX_WORKBENCH_20261205.zh-CN.md)。

Linux 安装与启动（桌面另需 `requirements.txt` 和可选三维依赖）：

```bash
python -m pip install -r requirements-core.txt
python -m pip install -r requirements-backend.txt
python -m pip install --no-deps --target .backends/catkit CatKit==0.5.4
python tools/install_cli.py --python /absolute/path/to/python
adsorb
# 不安装 PATH 命令时：
./start_linux.sh
# 或：python adsorption-C.py --tui
```

无显示时运行 `adsorb tui` 或 `./start_linux.sh tui`。文字向导的主页提供当前目录生成、打开结果、最近任务与更多设置；终端模式无需 Tk、Qt、VTK 或显示服务。离线安装、集群运行及命令详见 [Linux 说明](docs/LINUX_TERMINAL.zh-CN.md)。

需要三维挑选时，在结果页输入 `v`，或在任务目录运行 `adsorb view`。可选的 Qt/VTK 原生窗口支持切换构型、视角保持、勾选、备注和导出，关闭后返回终端；与终端共用同一份浏览状态。课题组集群使用独立 OSMesa 运行库在集群内渲染，再通过已有 MobaXterm X11 会话显示窗口，安装说明见上述 Linux 文档。

启动器优先使用项目 `.venv` 或当前激活环境，再尝试本机可用 Python。缺少可选组件时，界面明确说明对应功能；生成、结果表和导出可独立使用。

## 日常操作

初始距离统一采用 `contact-distance-3.0`：普通接触使用共价半径，弱接触使用范德华半径（缺值时明确回退），双向氢键使用 H···受体距离。所有入口及重放命令采用同一规则。详见[初始接触距离](docs/CONTACT_DISTANCES.zh-CN.md)。

1. 在「基底与位点」拖入 POSCAR/CONTCAR 或点按「选择文件…」。程序自动检查晶胞、真空和约束并显示位点。文件名可无扩展名，支持中文和空格路径。
2. 选择上表面、下表面或双面。可直接点选位点，或使用完整位点池。底部按钮显示当前范围，点按后进入「吸附物」。需要按基底原子限制范围时，开启「点选表面原子限定区域」。
3. 输入或绘制分子并核对身份及锚点。`name:CO` 是一氧化碳，`smiles:CO` 是甲醇。`name:NO` 是一氧化氮，`smiles:NO` 是羟胺。单独输入 `CO` 或 `NO` 时，各入口都要求明确物种。点按「生成设置」继续。
4. 在「生成与筛选」核对科研用途、预算和输出目录，点按「生成吸附候选」。停止任务可保留已经写出的结果。
5. 在「结果与导出」用 ↑/↓ 连续浏览、空格勾选，点按「导出勾选的 POSCAR…」。重开结果可恢复浏览和勾选状态。

示例已随程序附带。在界面点击“载入示例”，再生成；命令行可运行：

```bash
python adsorption-C.py --cli name:CO2 \
  --poscar adsorption_support/examples/POSCAR_Cu111 \
  --offline --no-plot --conformers 1 --distance-scales 1.0 \
  --budget-per-stratum 2 --off-symmetry 0 --free-orientations 1 \
  --max-denticity 1 --output-dir adsorption_results
```

每次运行建立独立结果子目录，保存 POSCAR、台账、输入散列、实际参数、随机种子及软件版本。项目忽略这些生成数据；个人结构和结果不随源码上传。

三维查看与选样导出默认将完整吸附物放在晶胞横向中央：整体平移表面与分子，再将表面原子按面内周期折回主晶胞，保留原子顺序、约束、分子连接及吸附关系。导出的 POSCAR 与查看坐标一致，记录表示版本 `adsorbate-centered-ab-1`、接触镜像变换及源/导出文件散列。记录变换另以 `periodic-record-images-2` 标识，同步接触、最近原子对、自由取向的净空限制对及表面氢键供体镜像；回到源坐标时使用各自的逆变换。只接受当前变换格式；未知版本不猜测恢复。内部采样库和 ML 参考坐标保留原样；横向尺寸大于晶胞的分子会提示检查面内扩胞。

## 实验性渐进搜索

默认 `search_strategy="stratified"`。新增 `adaptive` 选项共用原有摆放、碰撞检查、严格去重和模型后处理；先覆盖不同接触分层，再交替按几何新颖产出和欠采样程度追加预算。预算小于分层数量时明确记录部分覆盖。

GUI 在高级接触设置选择“渐进自适应采样（实验）”；终端高级采样提示输入 `s`；参数 CLI 添加 `--search-strategy adaptive`。普通单齿和自由姿态先给出几何参考方向，再使用可重放的 Sobol 取向；双齿、三齿、π／环面等约束通道保留原几何逻辑。交错反馈策略独立记录 `periodic-adaptive-search-1.1`，当前不替换推荐基线。

固定 32 个起点的合成表面／SMILES 小试已验证这条流程可以工作，并检查了平躺、竖直等姿态覆盖；严格不重复数量、几何通过率与低能盆地召回分别解释。使用说明、逐例结果及复跑入口见[渐进搜索](docs/ADAPTIVE_SEARCH.zh-CN.md)。

可选结构反馈与父候选局部采样已接入 CLI、Python 和桌面“实验搜索设置”：在 `--search-strategy adaptive` 后添加 `--novelty-policy structural`；`--novelty-archive stratified` 启用最多 512 个代表的分层替换档案，`--local-refinement --local-search-policy multiscale --local-max-depth 3` 启用经过几何审核的子候选递归加密。全局和局部共用原始预算，稳定默认不变。`tools/compare_search.py --suite representative12 --isolated` 支持冻结的逐体系多构象／多齿配置与独立进程资源对照；`tools/read_dft_results.py` 可冻结原始候选台账、真实选样顺序与 DFT 输入散列，再回读已有 VASP 结果。真实 DFT 盆地召回和 ML 能量／力误差仍未测量。实现与 504 次固定预算消融见[复杂体系搜索验收](docs/SEARCH_BENCHMARK_20261205.zh-CN.md)，上轮实现记录见[首次科学搜索验收](docs/SCIENTIFIC_SEARCH_ACCEPTANCE.zh-CN.md)。

通用内部搜索新增三个可选参数：`--conformer-policy reference_ensemble` 保留原始参考坐标并补充同图、同原子顺序的有限构象；`--terminal-hydrogen-rotations 3` 在表面放置后采样末端显式氢朝向；`--chemical-exploration-fraction 0.1` 为软化学规则排除的模式保留有上限的弱接触探索。后两类提案共用原始起点预算，化学探索要求 `adaptive`。默认依次为 `auto_ensemble`／0／0。每次生成写出 `coverage.json`，记录计划执行、未访问分支、几何拒绝及化学决策。两条预优化路径统一区分几何有效、ML 收敛与 ML 审核，保存原始力、约束后的力及内部几何变化；达到步数上限的结构保留待检查。用法与六体系独立输入对照见[通用搜索验收](docs/GENERAL_SEARCH_ACCEPTANCE_20261205.zh-CN.md)。

继续内部柔性搜索时，可选 `--constrained-internal-samples 2`：固定实际接触锚点，有限嵌入环／柔性骨架，再用合格 MMFF94／UFF 做受约束分子内拟合。仅对中性、闭壳层、显式氢且参数完整的图启用，其他情况记录跳过原因；相对父构型的分子内能量变化仅作诊断，不删除高能候选。提案共用原始起点预算；嵌入尝试和能量／梯度评价共用 `--fit-evaluation-budget`，可取消、可重放。桌面已开放联合扭转和实验三齿控件，并可直接查看中文搜索覆盖报告。该能力是有限的固定锚点提案，尚不等于任意多齿或完整联合柔性。

## 科学能力与验证边界

[局部深度消融、真实模型复核与 DFT 先导方案](docs/SEARCH_DEPTH_20261212.zh-CN.md)给出了逐体系配对结果与失败反例。默认沿用 4.1 位点顺序。`--site-sampling-policy depth_v1` 仅用于研究，在有限预算内可能牺牲接触拓扑覆盖。全局预优化终点按实际界面分组，额外模型可复核初始描述符池外候选。

默认方法为周期几何候选加结合方式分层采样，支持单齿、刚体双齿、π/环面接触和自由取向，保留跨晶胞端点及分子内部参考几何。默认只合并严格等价结构；近似关系用于归组。默认 GUI/CLI 输出几何起点；显式联合后端可进行带约束的模型预弛豫，输出仍不宣称 DFT 盆地或吸附能。

当前针对有真空方向的周期 slab。完整柔性多齿联合扭转、任意孔道可达体积搜索和独立 DFT 盆地召回基准仍待完成。桌面流程已在 macOS 和 Windows 托管桌面回放。Windows 真机拖放、高 DPI 和首次使用者试用仍待验收。[桌面验收记录](docs/DESKTOP_WORKBENCH.zh-CN.md#交互验收)

3.4 默认启用离线 CHON 化学分析，并把吸附物局部角色与具体表面端点联合匹配。显式分子图下排除饱和 C 等不适用的完整分子普通配位假设；保留 π/环面、弱接触、不确定配对和反向表面供氢键探索。强配位、弱接触和供氢键使用不同的几何通道；联合权重只改变有限预算的采样分配，不预测吸附能。`--chemistry-policy geometry` 可与未启用 CHON 规则的几何流程对照。

固定的独立 CatBench 参考子集上，开发集与留出集均未被过滤器拒绝；1024 起点的几何覆盖为开发集 9/12、留出集 geometry 8/12 与 CHON 9/12。该指标只核对 deposited DFT 坐标的几何放置覆盖，不是弛豫后低能盆地召回率。逐项报告、来源许可和复跑命令见 [验证记录](docs/VALIDATION.md)。

## 开发与测试

```bash
python -m pip install -r requirements-dev.txt
python tools/verify.py headless
python tools/verify.py core
python tools/verify.py gui
python tools/verify.py render
```

`headless` 用于只装核心依赖的集群；`core` 还包含少量 Tk 桌面适配逻辑检查。GUI 需要可用桌面或 Xvfb；render 需要 VTK/PySide6。`python tools/verify.py all` 以独立进程顺序运行 core、gui、render，避免混用 Tk 生命周期与 VTK 原生渲染。检查程序在临时目录保存测试缓存，完成后清理。

CI 分别检查精简 headless、无科学后端的 Linux／Windows／macOS core，以及安装真实 DScribe 的 Linux／Windows 完整 core。SOAP 集成测试只在科学后端缺失时声明跳过；科学任务先强制导入 DScribe，再运行相同核心测试。原生 GUI 与渲染验收仍单独记录。综合评审的故障处置与独立 DFT 基准规程见[评审回应](docs/REVIEW_RESPONSE.zh-CN.md)。

## 项目结构

```text
adsorption-C.py              GUI/CLI 共用入口
adsorption_support/         生成、物种解析、筛选、去重、报告和查看器
  examples/                 随附离线表面与分子
  tests/                    几何、软件行为和桌面回归
docs/                       使用说明、验证记录、交互验收
tools/verify.py             按组运行独立检查
requirements*.txt           基本、可选和开发依赖
start_macos.command          macOS 启动入口
start_windows.bat            Windows 启动入口
```

- [完整使用与科学参数说明](docs/USER_GUIDE.zh-CN.md)
- [项目定位、两种科研用途与开发优先级](docs/PROJECT_SCOPE.zh-CN.md)
- [当前验证记录](docs/VALIDATION.md)
- [40 项交互验收状态](docs/INTERACTION_ACCEPTANCE.zh-CN.md)
- [CHON 离线化学规则、调研依据与测试范围](docs/CHON_CHEMISTRY.zh-CN.md)
- [多源位点、模型预弛豫与 SOAP 联合方案调研](docs/INTEGRATED_DESIGN_RESEARCH.zh-CN.md)
- [联合科学后端安装、API 与验证范围](docs/BACKEND.zh-CN.md)

本仓库只维护当前版本。当前计算规范为 `unified-science-4.2`，输出 schema `adsorption-enumerator-3.2`、化学规则与来源标识显式记录，不实现旧版本迁移。后续修改通过 Git 历史追踪。

可选三维探针、ACAT/AutoAdsorbate 来源及 `--geometry-mode particle` 独立颗粒模式已经接入同一构型引擎。桌面“表面模式”选择“独立颗粒（三维非周期）”；位点面板可选择额外来源。使用、依赖安装和实际验收范围见[统一规范增量报告](docs/SCIENCE4_INCREMENTAL_REVIEW.zh-CN.md)。

各位点/接近方向的来源证据、共同接触、有限可达性和逐位点实测见[联合位点质量报告](docs/SITE_QUALITY_REVIEW.zh-CN.md)。GUI 详情会区分这些证据等级；完整位点池和自动化 CLI 共用同一引擎。
