# Linux 可视化工作台、文字向导与自动化 CLI

同一源码提供桌面 GUI、参数 CLI 和终端向导。`adsorb`／`adsorb POSCAR` 默认进入完整桌面工作台；文字菜单使用 `adsorb tui`，适用于 SSH、tmux、screen 及无 DISPLAY 节点。无显示批量任务使用 `adsorb --cli --adsorbate ...`，不会打开输入提示或导入 Tk、Qt、VTK。新 `--json` 输出适合脚本解析。完整入口迁移与批量示例见 [Linux 工作台](LINUX_WORKBENCH_20261205.zh-CN.md)；默认值和结果身份见 [推荐流程说明](WORKFLOW.zh-CN.md)。

`--tui` 的标准输入、输出和错误流统一采用 UTF-8，避免 Windows 代码页或日志重定向导致中文菜单乱码。

## 启动与安装

需要 Python 3.12 及核心依赖：

```bash
python -m pip install -r requirements-core.txt
python -m pip install -r requirements-backend.txt
python -m pip install --no-deps --target .backends/catkit CatKit==0.5.4
python tools/install_cli.py --python /absolute/path/to/python
adsorb
# 直接选择指定表面并开始输入中间体：
adsorb POSCAR
# 不安装命令时：
./start_linux.sh
# 无图形显示时使用文字向导：
adsorb tui
```

启动器依次使用 `ADSORPTION_PYTHON` 指定的解释器、项目 `.venv`、已激活的虚拟环境、PATH 中的 python3。保留调用目录，列出其中的 POSCAR/CONTCAR，输出默认在所选源文件目录旁另建 `adsorption_001`。可输入其他路径并修改输出位置。也可以直接：

```bash
python /path/to/AdsorptionEnumerator/adsorption-C.py --tui
python adsorption-C.py --tui --poscar '/path/表面 POSCAR' --output-dir '/work/吸附结果'
```

`adsorb POSCAR` 预填桌面的表面路径；`adsorb tui POSCAR` 预填文字向导。`--cli` 用于脚本与调度器批量运行，必须明确提供分子，不再用 `input()` 补问。无参数调用 `adsorption-C.py` 保留桌面 GUI 行为。`--tui --online` 会明确报错。启动器不自动安装或升级依赖。

以下文字菜单说明适用于 `adsorb tui`。文字入口只显示一份表面和分子身份摘要、简短预选方案、动态进度及最终结果。`adsorb tui POSCAR` 将位置参数作为表面，直接进入任务，不会把它作为中间体。运行前按 `d` 查看详细流程和预算；完整重放命令、预检与计算日志保存到任务目录的 `session-*.log`。参数 CLI 的位置参数仍表示中间体，语义不变。

结果页默认只显示推荐数量、实际 ML 使用情况及操作入口：`1`（或 `v`）三维挑选，`2`（或 `l`）查看列表，`3` 导出推荐，`4` 查看详情，`0` 返回。完整帮助仅在输入 `help` 时展开，`log` 查看最近日志。错误、勾选和备注操作不重印整张表；只有明确查看列表、翻页或筛选时才显示候选表。主页、结果路径提示和结果页均可用 `0` 返回或退出。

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

### MobaXterm 三维结果挑选

课题组已配置 MobaXterm 的 SSH X11 转发时，运行 `adsorb` 使用完整桌面操作；已有结果可从桌面“打开已有结果”选择。使用旧文字流程时运行 `adsorb tui`，再在结果列表输入 `v`，打开 Linux Qt/VTK 球棍窗口；也可以运行 `adsorb view /结果目录`。集群启动器将当前 SSH 会话的 `DISPLAY` 和 X11 cookie 传入容器。勾选、备注和视角保存在 `browse_state.json`。该窗口独立于 VESTA，不需要把结构交给 VESTA 管理。

站点若通过 `run_cluster.sh` 安装命令，需要同时部署这个脚本；仅更新 Python 源码无法改变旧脚本强制 `--tui` 的行为。当前脚本调用 `python /项目目录/adsorption_support/launcher.py --linux-entry "$@"`，默认打开桌面，保留 `--cli` 和 `tui`。容器、X11 绑定、资源预算和模型环境沿用站点原配置。

此站点的共享 Python 已有 Tk，但原 Tk 为 noxft 构建，中文控件可触发 X11 `BadValue` 或挂起。项目使用独立的 `.backends/desktop-runtime`，不修改共享 Python／Conda。维护时可用 `tools/prepare_cluster_desktop.py` 从已核验、已解包的同版本 Xft Tk 包建立暂存运行库；工具复制匹配的 `_tkinter`、Tcl/Tk 和 Xft，记录来源、修改前后散列及全部文件散列，不自行下载或激活。完成中文字体、完整窗口构建与正常关闭测试后，写入含验收证据的 `validated.json` 才会由启动器启用。未经验证的目录不会加载；CLI／文字向导不启用这套桌面库。

完整桌面使用 `.backends/native-env` 中的科学核心、Qt/VTK、Tk 拖放、XLSX 导出与 PubChemPy。该环境通过真实 TkDND 加载、中文控件、XLSX 写出及 Qt/VTK 渲染验收，并写入 `.backends/native-env/desktop-validated.json` 后，`run_cluster.sh` 才为 GUI 选用它；CLI／文字向导继续使用 `.venv`。TkDND 的 Linux 原生库还需要 `libXcursor.so.1`，私有桌面准备工具一并收集。GUI 启动显示一条状态信息，Ctrl+C 取消时仅清理本次工作台的进程组并返回 130，不打印 Python 堆栈。

Qt/VTK 是可选组件，安装在专用查看环境中；终端由核心环境运行，只有输入 `v` 或执行 `adsorb view` 时才启动三维查看进程。

窗口左侧显示构型列表、结构视图、轮次、搜索和备注，右侧常驻三维。↑/↓ 切换构型，空格勾选；同一吸附侧保留视角。双击结构展开，Esc 返回列表；在备注框输入时空格作为正常文字输入。导出包含所有已勾选的结构，即使它们被当前搜索条件隐藏。

窗口默认显示基底全部层和清楚的实线晶胞边框，隐藏原子序号。顶部“原子序号”“晶胞边框”可直接切换，显示设置中仍有对应开关；设置面板可滚动，低窗口高度不会压扁视角按钮。显示偏好版本 2 首次打开旧任务时采用这些默认值，此后恢复用户自行调整的选项。视图适配完整晶胞；超过既有 2000 基底原子预览上限时仍按邻近区域显示，完整 POSCAR 不变。预期／几何接触继续用虚线，与晶胞边框和分子键区分。

列表、提示和详情中的结构状态、结合方式、常用几何标记、推荐原因及模型状态显示中文，SOAP、ML、POSCAR 等术语和实际文件名保留。中文关键词也能搜索标记和结合方式。机器可读台账、稳定编号和导出结构不受显示翻译影响。

`zwyang` 的查看环境为 `.backends/native-env`，图形运行库独立存放在 `.backends/native-runtime`。VTK 使用 OSMesa 在集群内生成图像，Qt 通过现有 X11 会话显示这些像素；不要求远程 GLX 提供 OpenGL 3.2。字体与 XKB 数据也位于专用目录。启动器不把宿主 `/usr/lib64` 加入容器的库搜索路径。

`run_cluster.sh` 默认采用 **20 GB（20,000,000,000 字节）的任务内存预算、最多 10 核的自适应 CPU 调度**，并降低进程优先级。核数不会超过进程可用 CPU 和整机的一半，还会根据节点负载保留余量。几何和描述符仍逐结构处理；模型根据实测速度选择线程数。同一用户、同一节点的多个生成或重新预选任务共用计算锁，后来的任务等待；已经生成的结果仍可浏览。批量中间体和模型起点逐个计算，不同时加载多份模型。

首次较大的模型任务比较 1、2、4、8 和当前上限档位。每档先预热，再对完全相同的坐标真实计算三次；测速会清除 ASE 及组合计算器的结果缓存，并核对不同线程数的能量和力一致性。程序选取距最快档位不超过 10%、核数最少的一档。测速不增加优化起点或改变几何，实际推理次数单独记录于模型测速详情，并计入总能量/力调用数。预计少于 32 次推理的小任务跳过测速；同一节点、模型权重、head、精度、包版本、色散设置、原子组成和近似晶胞度量匹配时可复用七天内的测速缓存。运行中最多每十秒根据节点负载下调或恢复线程数；初次因负载只能测低档位时，空闲资源显著增加且还剩至少 32 次推理，间隔至少一分钟可补测。内存预算独立于 CPU 核数，不以“每核内存×核数”估算。

候选台账写出后，进入模型阶段前释放生成阶段的记录与查重索引。SOAP 描述符逐个计算、写入临时文件，再按需读取，每份读取缓存最多 256 MiB；结束、取消或报错后关闭缓存。候选范围、SOAP 参数和多样性选样规则不因限流而改变。启动下一候选、描述符计算或模型请求前，检查主程序及其子进程的合计常驻内存，并预留工作余量；余量不足时显示“等待内存”，暂缓后续工作，余量恢复后继续。资源状态使用 GB 显示，CPU 百分比以单核为 100%。

这是协作式任务调度预算，不是操作系统的内存硬限制：不会因达到预算而杀进程，单次模型调用内部的瞬时分配仍可能超过预算。若单个模型或结构本身已占满预算，排队不能把它自动拆小，任务会等待余量或用户调整预算。运行摘要记录预算、CPU 上限、实际线程数、实测峰值和等待次数；模型记录保存测速详情。高级覆盖变量为 `ADSORPTION_MEMORY_BUDGET_GB` 和 `ADSORPTION_CPU_MAX`；日常直接输入 `adsorb` 即采用 20 GB、最多 10 核的自动策略，无需逐任务配置。

此站点已验收 PySide6 Essentials 6.8.3、VTK 9.4.2 和 OSMesa。当前优先使用 `.backends/native-runtime/acceleration/lib` 中的 Mesa 23.1.4＋LLVM 17.0.6（llvmpipe，OpenGL 4.5），该目录通过像素、点选、交互及导出测试后记录 `acceleration/validated.json`，启动器才启用它；原有 Gallium OSMesa 21.2.5（softpipe，OpenGL 3.3）保留为回退环境。CentOS 7 自带的经典 OSMesa 18.3.4 只提供 OpenGL 2.1，不能代替这套 Gallium 库。容器启动器还会只读挂载 `/etc/machine-id`，供 Qt 使用的 D-Bus 库读取。

集群查看器默认使用远程预览配置：关闭昂贵的环境遮蔽和多重采样，静止图像最长 720×540，拖动时最长 400×300，按窗口比例缩放；保留原子、分子键、标签和周期接触信息。最多缓存 8 个已浏览构型的场景数据，返回已看构型时不重复读取 POSCAR，并跳过首个构型的重复加载。本机普通查看器继续使用原有精细显示配置。必要时可在查看器环境显式指定 `ADSORPTION_VIEWER_PROFILE=desktop` 使用精细显示。

75 原子的独立测试场景中，旧 softpipe 精细显示稳定帧中位耗时约 5.82 秒、拖动约 0.92 秒；llvmpipe 配合远程预览后分别约 0.030 秒和 0.010 秒，首帧编译约 0.4 秒。这是集群本地渲染及像素读取耗时，不包含 MobaXterm/X11 网络传输。更新后重新启动 `adsorb` 再打开窗口，已有勾选与备注继续恢复。

SSH 常见的 `DISPLAY=localhost:28.0` 需要单独处理：此精简镜像缺少 NSS 主机名解析组件，即使宿主 X11 正常，容器仍不能解析 `localhost`。专用查看器会探测 IPv4/IPv6 回环监听地址，仅在子进程使用数字地址，显示编号和 Xauthority 保持原值；其他主机或 Unix socket 显示不改写。此路径已用带 MIT-MAGIC-COOKIE-1 认证的 TCP X11 服务验证。出现“could not connect to display”后跟 xcb-cursor 提示时，先区分显示连接与动态库加载，不能单凭该提示认定缺少 cursor 库。

启动器从专用运行目录加载已验证的 `C.utf8` locale，供 Qt 的原生代码使用；`PYTHONUTF8=1` 本身不能替代它。更新后需退出整个 `adsorb` 再启动，使运行环境和已导入的启动模块一起刷新；已有结果可重新打开。

维护此站点时，先在专用环境安装 `requirements-native.txt`，将额外的 `libxcb-cursor.so.0`、`libOSMesa.so.8` 及其包文件放在 `.backends/native-runtime/vendor/lib` 与同级记录目录，再用宿主 Python 3.8+ 运行：

```bash
/public/apps/anaconda3/bin/python tools/prepare_cluster_native.py --strip-qt-abi-note
```

该工具递归收集所需图形库，保留容器自己的 libc、动态加载器和 C++ 运行库。Qt 6.8.3 的 QtCore 带有 Linux 4.11 最低内核标记，在此站点的 3.10 内核上会被加载器拒绝并报“找不到库”。上述显式选项仅在专用目录生成去除该标记的副本，不改 wheel 原件；此适配已经过站点实测，其他站点需要分别验收。来源、原文件及副本的 SHA-256 记录于 `.backends/native-runtime/manifest.json`。自定义 `ADSORPTION_VIEWER_PYTHON` 使用其自身的图形库，不混入这套站点运行库。

完整工作台的内嵌三维会识别 SSH X11 连接：显示帧保持比例并限制在 720×540，拖动渲染限制在 400×300，远程帧率上限为 8 帧／秒。连续帧复用同一个 Tk 图像，内容未变的说明标签不反复刷新；点选和拖动按实际显示图像与逻辑视口换算，降低分辨率不会改变原子编号或使平移距离跳变。本地桌面的原有清晰度与帧率保留；已有 `ADSORPTION_VIEWER_PROFILE=local|remote` 可显式指定图形配置。

界面后台每秒观察一次表面文件变化，Tk 的 100 毫秒事件轮询不再同步访问共享盘；启动生成前仍重新核对当前文件身份和预检状态。密集日志按批写入，折叠的日志不触发布局滚动，单轮事件处理采用时间预算，让输入和按钮事件有机会执行。这些调整只影响界面调度与预览，吸附构型坐标和科学筛选参数保持原值。

提示文字按内容变化更新，标签只在有效宽度改变时重新换行；隐藏页面的换行布局等到显示后再按实际宽度调整。切页时，底部操作按钮只有实际切换时才重新布局。修改分子输入仍会清除旧锚点和电子态覆盖；已经处于默认值的字段不重复写入，避免一次按键触发多轮相同的解析、选择同步和文字重绘。

参照同一用户的 VASP Workbench，远程桌面另有可选的无损 X11 图像传输。Workbench 的实现针对 Qt/XCB，此处为 Tk/Xlib 的 `XPutImage` 编写对应实现：把同色区域转换为不重叠的实色矩形，保留裁剪、位掩码和绘制运算；密集图像、未支持格式及预计不能减少流量的图像使用原始路径。不改变图像像素、原子坐标、颜色或晶胞比例。构建产物仅存于私有 `.backends/desktop-runtime`，不提交二进制。

维护时运行 `python tools/prepare_cluster_x11.py --cc /path/to/gcc`，使用当前 X11 连接在不可见临时 pixmap 上比较 32 组 24／32 位像素，再保存源文件／二进制散列。`run_cluster.sh` 每次启动验证记录，只有合格产物才加载；自动模式只在 X Server 报告 `Moba/X` 时转换图像。`ADSORPTION_X11_RASTER=0 adsorb` 可关闭，值 `1` 可在其他 X Server 上显式试用。编码器仅在当前 Tk GUI 进程工作；CLI／文字向导不加载，独立三维与内嵌渲染子进程移除该预加载库。验证不打开窗口，也不接触已有用户窗口。

Tk 8.6 的 `AllocateColors` 还会为照片逐个请求 256 个灰阶色，首帧可能被 256 次同步网络往返阻塞。传输组件在标准 8 位 RGB TrueColor 的默认色表上，用一次查询核对全部灰阶格点；完全相符时缓存这些精确值，并跟踪虚拟分配／释放计数。其他颜色、色表、visual 和不匹配的查询仍调用原接口。构建验收另外比较全部 256 个灰阶与 16 个非灰阶请求的原始／加速返回值，并实际释放颜色。参考实现：[Tk 8.6.13 的照片色表分配](https://github.com/tcltk/tk/blob/core-8-6-13/generic/tkImgPhInstance.c)。

Tk 8.6 的字体测量还会频繁建立、删除 X11 错误处理区间。组件用公开 API 的请求序号识别完全没有发出请求的区间；仅在删除这类空区间的内部清理中，将等待服务器改成异步刷新。原 Tk 删除逻辑与错误序号过滤照常执行，发出过请求的区间及调用方显式 `XSync` 均走原路径；每线程最多跟踪 256 个活动区间，超过时回退。构建在不可见 Tk 根窗口上额外验证 15 项：空区间、非空区间中的真实错误、外层错误与空内层嵌套、显式同步和嵌套空区间，分别覆盖启用、关闭和非 GUI 进程身份。新验收记录为 `adsorption-xlib-raster-3`，旧记录需重新构建验收后启用。

## 新建任务

主页输入 `1` 从当前目录开始，明确选择表面；中间体一行一个，单个/批量共用一个清单。解析后核对摘要，`1` 改表面/区域，`2` 改采样，`3` 改流程与预算，`4` 改输出，`y` 执行。启动和摘要都会提醒参数不是固定值，所有步骤均可按需要调整。

详细五步向导在主页 `4` → `1`；详细批量在 `4` → `2`。每一步都支持 `/back` 返回、`/cancel` 保存草稿返回主页；回车保留提示中的当前值。第一次使用可从 `4` → `5` 载入 Cu(111)+CO₂ 小型离线示例，预算仅用于熟悉操作。

1. **基底**：输入 POSCAR 路径，显示元素、原子数、固定约束和真空判断，选择 top/bottom/both 与面内扩胞。疑似体相不会自动接受；特殊模型需明确选择 manual。编号始终对应原始基底。
2. **分子**：支持 SMILES、内置名称/CAS、本地库、分子文件。裸 `CO` 会选择一氧化碳或 SMILES 甲醇。多组分 CIF 显示列表选有限分子，周期网络由读取器拒绝。显示分子式、电荷、多重度、H 数、来源和原子编号；电荷/多重度可覆盖或保持未知。
3. **区域与锚点**：输入 `1,3,5-8` 这样的编号或范围；`-` 表示全表面/不指定。区域 any 表示至少一个中心在选区，all 表示全部中心在选区。允许锚点与必须同时结合的锚点分开设置，最多两个独立必需锚点。
4. **采样**：选择单齿、同中心双齿、跨中心双齿、π、环面、自由取向；设置构象数、总起点预算、每层上限。高级设置可修改位点类型、距离倍率、角度、偏心、自由取向、种子和参考几何策略。
5. **核对**：显示输入、吸附侧、区域、结合方式、预算、输出位置和等价 CLI。准确位点与分层数在枚举后输出；总预算不足每层一个起点时明确报错。选 e 可返回编辑，s 保存草稿，y 才开始生成。

生成时显示阶段、原始起点与保留数。Ctrl+C 或 SIGTERM 请求停止；程序在可取消边界结束并写出已有结果及核心元数据。准备阶段尚无候选时也记录取消状态。强制 SIGKILL、系统崩溃或磁盘写入失败不属于可恢复检查点；当前只恢复设置与已完成结果，不提供从中间起点继续计算。

在交互式终端中，生成进度覆盖同一行；阶段日志、错误和完成消息输出前先结束进度行。进度按终端宽度处理中文字符，避免自动折行堆积。重定向到文件或管道时输出普通文本行，不写入光标控制符。

## 结果浏览与导出

输入候选的实际编号，不依赖当前表格行号。当前浏览项与勾选集合分开，筛选不会清空已勾选项。

候选库有上千个时，默认仍只查看本轮推荐的小集合（默认最多 20 个）。进入结果页即显示 ML 实际使用状态和推荐 POSCAR 目录；仅 SOAP 选样时明确显示“ML 未启用”。安装了模型软件也需要本地模型配置绑定权重，才能启用 ML。生成前摘要会单独列出这项状态；在“流程开关/推荐预算”中可修改。

`zwyang` 站点现已通过 `.backends/default-backend.json` 为新任务绑定本地 MACE-MH-1（`omat_pbe`）＋PBE D3(BJ)，模型环境与权重位于同目录下的 `mace-env`、`models`。默认推荐上限 20、预弛豫总起点上限 40、单起点最多 50 步，并保留 1 轮预算内补采；实际配置可在开始前修改。当前站点默认只有这一主模型，没有启用第二模型复核。

“ML 未启用：没有本地模型配置”说明该任务配置里的模型列表为空。更新站点默认值不会改写已运行任务、草稿或旧会话中的设置。新任务可退出整个程序后重开；旧设置可在生成前摘要的 `3 流程开关/推荐预算` 中加载 `/public/home/zwyang/AdsorptionEnumerator/.backends/default-backend.json`。已有结果需要另做模型后处理时，可显式输入 `refine "/public/home/zwyang/AdsorptionEnumerator/.backends/default-backend.json"`，无需重生成几何候选；这会实际运行模型并新建后处理轮次。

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
export-recommended                 一次导出当前轮全部推荐，默认放在本任务 exports 下
reselect                           复用既有单点分数，重新分组与选样，不加载模型
view groups                        查看本轮相似组代表
group G45                          展开指定组的成员、能量与姿态变体
export-recommended "/path/推荐"     指定推荐集合的导出根目录
summary                            查看推荐数、实际模型使用情况和推荐路径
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

勾选、备注、当前结构身份和终端筛选保存在结果目录的 `browse_state.json`；只读目录则保存到个人配置目录。桌面 GUI 与终端共用勾选、备注和结构视图，各自保留其他筛选字段。整个结果目录移动后可通过主页 `2` 重开。同候选不同终点按列表中的完整 `编号@轮次` 选择；省略轮次而产生歧义时会提示。导出先校验全部源文件，再将完整吸附物横向居中的周期等价结构写入唯一新目录，保留原子顺序、约束及接触镜像，附带源/输出散列和备注；不修改原 POSCAR。三维窗口采用同一居中表示，旧任务也可直接重开、导出。

`export-recommended` 不依赖人工勾选或当前筛选条件，始终导出选定轮次的推荐集合。导出的小目录带有独立 metadata，可直接复制到本机桌面程序的“打开已有结果”中查看。模型终点、原始几何和接触记录保持各自身份；无需把上千个候选全部传回本机。

## 重复任务与本地物种库

主页 `3` 打开最近任务，或沿用基底换分子、沿用分子换基底。更换分子清除旧锚点、电荷和多重度覆盖；更换基底清除旧表面选区。主页 `4` → `3` 载入上次保存的设置草稿；这是重新设置/运行，不是计算续跑。主页 `4` → `4` 可保存或载入预设。

主页 `1` 可逐行加入一个或多个中间体，逐项离线解析、显示身份并确认，最后展示清单。详细批量在 `4` → `2` 中设置共用基底与采样参数。批处理逐项重置分子专属锚点/电子态覆盖；一个任务失败后其他任务继续，输出 `queue.json`。每项输出独立，可从最近任务打开。首版批队列不提供每个分子的独立锚点编辑；有这种需求时分别使用单任务向导。

主页 `4` → `4` 可导入 UTF-8 JSON 物种库，格式为名称/CAS 对应 SMILES，例如：

```json
{"methanol":"CO","甲醇":"CO","67-56-1":"CO"}
```

导入先逐项验证，全部通过才合并保存。本地库中的名称/CAS 优先匹配；显式 `smiles:`/`inchi:` 不经过名称库。未知 CAS 无法离线推导结构，会提示改用 SMILES/文件。任务记录默认位于 `$XDG_CONFIG_HOME/AdsorptionEnumerator/tasks.json` 或 `~/.config/AdsorptionEnumerator/tasks.json`；同目录保存 `terminal-draft.json` 和 `species.json`。可用 `--task-store /work/config/tasks.json` 改到可写目录。

## 验证范围

终端回归禁止 socket 联网，实跑从向导到 POSCAR 导出的流程，验证重开、移动目录、勾选/备注、CO 歧义、本地库、批处理失败隔离。独立子进程验证不导入图形组件和真实 SIGTERM 后保留候选。核心、GUI 和渲染继续按独立进程分组验证；集群部署记录见 `VALIDATION.md`。这些工程验收不扩大现有科学规则的适用范围。

仅安装核心依赖的集群验收使用 `python tools/verify.py headless`。它运行生成核心、报告/身份/任务逻辑与终端测试，明确排除三个会导入 Tk 的桌面适配测试；包含桌面组件的开发环境仍可运行原有 `core`/`gui`/`render`/`all`。不以自动跳过导入错误来掩盖终端依赖问题。

## 3.8 分阶段筛选与续接

模型模式可选 `screen_relax`（全库单点初筛＋代表预优化＋终点审核）、`single_point`（仅单点，不移动原子）、`relax`（旧预优化流程）。已有配置保持原模式；加载 `backend.example.json` 并配置本地权重，或在流程设置中选择新模式。

结果页输入 `resume`，核对输入与模型后续接最近未完成的分阶段轮次；也可 `resume refinement_轮次名`。已完成评分阶段和完整预优化项可复用；单个被中断的优化重新做该起点，未完成的全库评分阶段重新执行。`view review` 查看未收敛或身份／几何检查未通过的终点，`view groups` 查看合格终点组代表。原来的 `reselect` 继续只用于完整 `single_point` 轮次。
