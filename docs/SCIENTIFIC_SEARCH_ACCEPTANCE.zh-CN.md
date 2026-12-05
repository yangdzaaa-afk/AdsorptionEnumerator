# ba51efd 复审：实现与验收

本文保留 `33af782` 第一阶段实现时的验收记录。后续已在同一开发分支实现分层档案替换、多尺度递归局部采样、原生 GUI 设置及扩展来源链；当前结果与限制见[复杂体系固定预算验收](SEARCH_BENCHMARK_20261205.zh-CN.md)。下文的“尚未”与“不推送”描述对应第一阶段交付时点。

本轮以 `ba51efd1af78fb1aca95450b979c0851507b4a37` 为基线，在 `codex/scientific-search-review` 实施。不新增模型目录、不部署、不推送，也不提交集群作业。公共目录快照和跨接口模型身份复用既有实现。

## macOS CI：runner 分配失败

[run 47395135732 / macOS job 145258542543](https://github.com/yangdzaaa-afk/AdsorptionEnumerator/actions/runs/47395135732/job/145258542543) 的状态为 `completed/cancelled`。记录中 `runner_id=0`、runner 名称为空、`steps=[]`，没有测试步骤执行。其他五个任务通过。

公开页面的注释明确记录：

> The job was not acquired by Runner of type hosted even after multiple attempts
>
> Internal server error. Correlation ID: faa39225-f04c-481e-ab67-e1a8a36315f9
>
> Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times.

因此，该 run 的聚合结果虽是 failure，macOS 子任务不能记为代码断言失败。本轮未触发远端重跑；本机 core 测试另行验收。

## 权重状态

`catalog_models.py` 和 `model_routing.py` 增加相互独立的 `validation_state`、`file_present`、`metadata_verifiable`：

- `weights_missing`：确认必需文件缺失，`file_present=false`。
- `weights_integrity_failed`：文件存在，但文件类型、字节数、散列或读前后状态不符。
- `metadata_unverifiable`：目录、源码、运行入口或固定元数据不可核验；`file_present=null`，不能写成“权重缺失”。
- `weights_unverifiable`：元数据可核验，但文件状态或内容无法读取；已确认存在时为 true，无法 stat 时为 null。
- `present_unverified`：仅核对存在，未读取完整权重；`verified`：本次内容核验通过。

这些是文件核验状态。它们不提升模型的吸附适用域，也不授予科学资格。

## 可选结构反馈与局部采样

稳定默认仍是 `search_strategy=stratified`；原 `adaptive` 的二元保留产出反馈仍为默认。新的实验参数为：

```bash
python adsorption-C.py --cli smiles:n1ccccc1 --poscar /path/to/POSCAR \
  --offline --no-opt --no-plot \
  --search-strategy adaptive --novelty-policy structural --local-refinement \
  --max-candidates 128 --budget-per-stratum 64 --output-dir /path/to/results
```

CLI、Python 配置、台账和重放命令均记录新参数。尚未新增 GUI 控件。实验科学版本独立记录为 `periodic-adaptive-structural-search-1.0`。

`StructuralNovelty` 共用严格的固定 slab 对称操作、分子图自同构和整体周期镜像；不会将缺陷基底按 0.35 Å 放宽为近似对称。三档反馈是：

1. 相同接触关系下，所有吸附物原子位移均不超过 0.35 Å：0 分。
2. 相同接触拓扑下的新界面几何：0.5 分。
3. 新接触拓扑：1 分。

接触匹配包括锚点、元素、接触类别、周期端点和氢键供体身份。新颖性库最多 512 个代表；达到上限后，新区域标为未知、反馈为零，候选仍保留。每个原始起点取其保留变体的最大反馈，修复变体不能累加奖励。分值和阈值是显式实验启发式，没有能量、SOAP 或不确定度校准含义。

局部提案只用于普通单锚点和自由通道：绕局部三轴各作 ±12° 刚体旋转；单锚点固定锚点和接触距离，自由通道另有三轴 ±0.15 Å 位移。氢键方向、多齿端点及内部扭转未接入该局部版本。提案均重新通过原有碰撞、化学、修复和严格查重。

只在产出反馈阶段交替尝试局部和全局起点；覆盖、欠采样探索保持全局。每个局部提案消耗一个原始起点和对应分层配额。记录父候选编号、父坐标 SHA256、旋转矩阵、中心、位移和变换阶段；`binding.replay_local_coords()` 从台账父坐标重放原始局部提案。若之后发生碰撞修复，另用该行的 repair／orientation 记录，不把原始提案变换冒充最终变换。

## 有界位点生成器准备

`pose_streams()` 保留分层描述符，但访问位点时才创建 `_site_poses` 及其配置副本。初次访问顺序、共享随机数顺序和后续轮转不变；结束或取消时释放生成器。每个流记录 constructed、active、peak_active。取消发生在生成器内部时，不消耗未确认的预算，也不把取消误标为流枯竭。

复跑：

```bash
python tools/compare_search.py --output /tmp/preparation-audit \
  --budget 20 --preparation-sites 25 100 400
```

2026-12-05 本机独立进程实测，每次只设一个分层，20 个原始起点：

| 位点 | 采样前生成器 | 实际创建 | 峰值活跃 | Python 跟踪内存峰值 | 进程 RSS 峰值 |
|---:|---:|---:|---:|---:|---:|
| 25 | 0 | 20 | 20 | 325,194 B | 161,087,488 B |
| 100 | 0 | 20 | 20 | 451,113 B | 161,267,712 B |
| 400 | 0 | 20 | 20 | 972,126 B | 161,349,632 B |

RSS 包括 Python 和科学库的导入开销。此处未运行筛选、多齿拟合或 DFT。位点、环境分组和分层描述符仍提前建立；未产出姿态的内部拟合工作也不按原始起点计费。因此这验证了位点生成器层的按需创建，不能宣称整个组合空间或内部 CPU 工作已有硬上限。

## 成对搜索对照

```bash
python tools/compare_search.py --output /tmp/search-comparison \
  --budgets 32 128 --seeds 17 41 \
  --strategies stratified adaptive structural local
```

共 3 个独立理想 slab／SMILES 演示体系、2 个种子、2 档预算、4 种策略，即 48 次运行、3,840 个实际原始起点。所有运行完成且用满对应预算。保留候选数的双种子平均如下：

| 体系 | 预算 | 稳定 | 原 adaptive | structural | structural＋局部 |
|---|---:|---:|---:|---:|---:|
| Cu(111)–水 | 32 | 17 | 32 | 32 | 32 |
| Cu(111)–CO₂ | 32 | 9 | 11 | 11 | 8 |
| Ag(111)–吡啶 | 32 | 19 | 31.5 | 31.5 | 32 |
| Cu(111)–水 | 128 | 39 | 128 | 128 | 128 |
| Cu(111)–CO₂ | 128 | 23 | 104 | 104 | 100.5 |
| Ag(111)–吡啶 | 128 | 46 | 116 | 116 | 122 |

这不是低能构型召回。structural 在这些小体系中没有改变最终保留集合；局部采样有增有减，32 预算下水／吡啶还会减少倾斜姿态覆盖。它不适合据此升级为默认策略。每行保留实际起点、失败、姿态类别、CPU／墙钟和资源口径；普通搜索的 RSS 是同进程生命周期高水位，不能当作每个 case 的独立峰值。

工具支持 `--case-manifest` 冻结外部 `case_id/poscar/smiles/split` 输入，路径相对清单解析，`split` 必须为 development 或 holdout。内置三例明确标为 demonstration，不伪装成未见留出集。成对报告核对同一 case、种子、预算和输入身份；不同输入、失败、未用满预算、缺少策略各自显式记录。

稳定回归另在临时目录解包 `ba51efd`：3 体系×2 种子×32 起点的 6 次稳定运行，共 192 原始起点、470 行台账逐字段相同，90 份保留 POSCAR 字节相同。

## 已有 DFT 回读框架

```bash
python tools/read_dft_results.py /path/to/dataset.json \
  --output /path/to/new-audit.json --K 5 10 20 --energy-window 0.25
```

`vasp_readback.read_vasp_result()` 严格解析现有 `vasprun.xml`，可读取 CONTCAR、OSZICAR 和 OUTCAR 成本。不会启动 VASP、访问 POTCAR、联网或修改结果。CONTCAR 单独存在只给几何；OSZICAR 的能量不能认证收敛；静态、MD、MLFF、正 EDIFFG、变胞、全固定原子等暂不授予 v1 弛豫资格。

v1 对固定晶胞的力准则弛豫核对：最终电子步、离子状态、实际 EDIFFG、可动晶格方向张成空间内的最大原子力、输入 POSCAR 与 XML 初态、CONTCAR 与 XML 终态（若两者均存在）、源文件读前后散列。倾斜晶胞的部分 Selective Dynamics 约束按晶格方向投影，不能直接把 Cartesian 力分量清零。输入散列把 VASP POSCAR 关联到源候选。方法指纹保存实际 INCAR／参数、k 点、VASP 版本和 PAW 标签；标签不能证明 PAW 文件完全相同，方法可比性仍需人工科学审核。

约束方向依据：[VASP 官方 POSCAR 说明](https://www.vasp.at/wiki/index.php/POSCAR)，2026-12-05 核对，其明确说明 T/F 标记始终指向 direct coordinates，与输入位置采用 Cartesian 或 Direct 无关。

数据集 schema 为 `adsorption-dft-benchmark-1`，`cases` 中每例包含：

- `id`、`split`（development／holdout）、`input_kind="independent_slab_smiles"`、`basin_definition_evidence`。
- `clean_slab`、`clean_slab_sha256`、`adsorbate_smiles`、`adsorbate_molblock`。起点不能用 deposited 吸附物几何冒充普通 SMILES 输入。
- `substrate_indices`、`adsorbate_indices`：完整、互不重叠、从零开始的角色映射，保留分子图的原子顺序。
- `reference_basins`：每项有唯一 `id`、`directory`、`candidate_id`、`expected_input_sha256`、`synthetic`、`review`。
- `selections`：每项有 `strategy`、`seed`、`raw_pose_budget`、`input_sha256`、按实际选样顺序排列的 `attempts`。attempt 格式同 reference，但无需 basin id。

`independent_input_identity(clean_slab, smiles)` 与几何对照工具共用输入身份；包含洁净 slab 内容散列和规范 SMILES。`read_vasp_result()` 返回实际 `method_sha256`，审核者核查后写入 review。review 必须声明 `source_kind="existing_dft_calculation"`，并提供 reviewed_by、evidence、method_sha256，以及 identity_preserved、constraints_reviewed、method_comparable、adsorption_state_reviewed 四项明确审核。登记声明和解析成功不代替这一步。

`ReferenceMatcher` 复用洁净 slab 的对称操作，以同一操作比较吸附物和弛豫后的基底。DFT 通道包含全部 H，保持分子图映射及整体周期镜像，避免只看重原子而合并质子位置不同的终点。默认终点分组阈值为分子 RMSD 0.2 Å、最大位移 0.35 Å、基底最大位移 0.15 Å；它们是可审计的操作性盆地定义，不是动力学盆地证明。

只有完整通过资格审核、方法可比且参考盆地彼此不重叠的 case 才能计算其声明参考集内的低能召回。K 按尝试排序计费，失败／未合格尝试不会从预算删除；少于 K 个回读尝试时该 K 保持未测量。参考资格不完整时保留原分母与原因，不缩小参考集“修饰”召回率。成本区分已知秒数和未知条目，不把未知成本当作免费。

本轮真实 qualified DFT 数据集尚未建立，因此没有 DFT 盆地召回结果。XML 回归夹具明确标为 synthetic，不能进入科学召回统计。现有 CatBench 24 例仍是 deposited 几何放置覆盖审计，留出集及文件散列未修改。

## 本机软件验收

2026-12-05 使用项目 `.venv` 执行 `python tools/verify.py core`：全仓 Ruff 通过；72 个 core 测试模块合计 **1,228 通过、3 跳过、0 失败**。原生 Tk／VTK 未混入该进程。本轮新增的 XML 测试调用真实 pymatgen 解析器，仍属于合成软件夹具验收，不能充当真实 DFT 科学验证。

## 尚未验收

- 真实已有 DFT 数据的资格审核、基准方法对照和低能盆地召回。
- 缺陷、氧化物、柔性多齿及更大预算下的新策略表现。
- 完整组合空间惰性展开、内部拟合工作配额及更细检查点。
- 多齿／内部扭转的局部加密、模型适用域扩展和多模型独立候选池。
- 新代码的远端跨平台 CI 和原生 GUI／VTK 验收。
