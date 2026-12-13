# Dots 云端开发交接 · CO 位姿对照 · 2026-12-13

从 `codex/desktop-workbench` 当前提交继续。先读 `AGENTS.md`、`README.md` 与 `docs/PROJECT_SCOPE.zh-CN.md`。保留默认生成规范 `unified-science-4.2`。实验版本 `co-local-pose-1.1` 只在结果页主动打开。无需接入 DBCata、外部模型、集群或新 DFT。

## 当前可用

- 工作台「结果与导出」选定一条几何初态，点「CO 位姿对照…」选择上级目录。新目录保留原始 POSCAR，独立列出合格的仅平移、仅转动和联合版本。左右视角同步，空格勾选，导出前看版本。提示不会自动勾选。用「返回原结果」恢复原任务，或打开独立对照目录继续挑选。
- 范围为参考数据覆盖的 18 种纯金属平板、单个中性 CO、明确三键、C 端朝向表面，无指定非单重态，CO 本身无固定自由度。未知多重度仍是未知。合金、其他分子、O 端吸附与模型终点均未验证。原始和修正版都需要后续标注。
- `adsorption_support/pose_correction.py` 用 C 周围 4.5 Å 内的原子和周期镜像、金属族与周期、接触金属自身的配位数、平面方向分布等构造等变核回归。分别预测中点位移和半键向量改变，恢复原键长。三个动作独立检查 0.25 Å 和 15° 上限、C 最近距离加 0.15 Å 内的伙伴与镜像、碰撞及重复。仅转动绕 CO 中点，C 也会移动。
- 只允许相同 C 近邻数且核距离不超过 3 的最近 12 例投票。未满 12 例保留原位。至少 8 例改善且平均几何收益达到 0.01 Å 才可提示该动作。联合与单项预期增益相差不超过 0.001 Å 时优先单项。原任务目标接触丢失时禁止建议该版。
- `pose_versions.py` 管理独立结果及来源，`gui.py` 负责交互，`result_catalog.py`、`result_selection.py` 和 `cell_representation.py` 负责重开及导出。核对 `metadata.json` 的 `pose_comparison`、`pose_file_versions` 和导出的 `selection.json`。源坐标系的位移顺序固定为 C、O，导出的居中变换另记。

## 在新环境复现

仓库根目录使用 Python 3.12 独立环境。首轮无需下载科研数据。Linux 真实窗口需要 Tk 和图形显示环境，参照仓库 CI 的 linux-desktop 作业。Tk 与 VTK 测试分进程。

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q adsorption_support/tests/test_pose_correction.py adsorption_support/tests/test_pose_versions.py
python tools/verify.py core
python tools/verify.py gui
python tools/verify.py render
```

用全新目录复现跨胞桥位，生成结束后在工作台打开命令输出的具体任务目录。

```bash
python adsorption-C.py --cli --poscar adsorption_support/examples/POSCAR_Cu111 --adsorbate name:CO --output-dir "$(mktemp -d)" \
  --offline --no-plot --site-types bridge --anchors 1 --required-anchor-indices 1 --binding-kinds single --seed 20261213 \
  --max-candidates 24 --conformers 1 --off-symmetry 0 --free-orientations 0 --max-denticity 1 \
  --distance-scales 1.0 --azimuths 0 90 --tilts 0 15 30 --rolls 0 --backend-json '{"site_backends":["native"],"postprocess":false}'
python adsorption-C.py --gui
```

本机实例为 `co_bridge003_0000004.vasp`，以相同参数的实际输出为准。C 近邻为 POSCAR 第 9 和 11 个 Cu，其中 #9 跨胞。原始夹角 15°，仅转动后相对外法向 14.771172°，轴转动量 0.230352°，最近 C–Cu 2.078740 Å。提示原位，测试时人为仅勾选转动版。独立 ASE 回读保留第 1–4 个 Cu 的固定约束、CO 键长 1.126726 Å 和两个伙伴，逆变换后最大坐标差小于 10⁻¹² Å。

## 证据与反例

数据及来源见 [参考数据说明](../adsorption_support/reference_data/README.md)。只有需要重建响应表或外层留出结果时才需要本地归档。指定全新的输出目录，禁止覆盖已有结果。

```bash
python -m tools.fit_pose_response /path/to/singlets_PBE.tar.gz /path/to/new-evaluation
```

299 条 OUTCAR 去除 87 条完全重复、4 条前轮标记的 A3–Ag、10 条不足两帧、27 条缺停止标志和 3 条布局异常，余 168 条。先在外层整组留出，再用训练折内的分组留出计算投票收益。工作台系数另用全部 168 条拟合，不能用它重现单条折外建议。对照文件名中 base 为上轮核，local 为增强核，joint_only 是原联合决策，broad 是初次分开决策，suggestion 是同配位复核后的决策。

- 按金属留出，原位双原子 RMSD 逐条平均 0.119332 Å，最终为 0.113749 Å。153 例原位、14 例平移、1 例联合，13 例变好、2 例变差。18 种金属等权改善 0.006480 Å。按 A3/A4/A5 路径组留出仅改善 0.001349 Å，同时排除同金属和同路径组仅改善 0.000486 Å。路径组不等于独立晶面。
- 初版分开决策仍允许其他配位投票，路径组留出的 #93 Ru 没有同配位票。发现后改为同配位投票。它属于事后修正，尚无独立盲测。金属留出 #142 Pd 的仅转动使误差从 0.00220 增到 0.04498 Å，复核后提示原位。#24 Mo 和 #125 Ir 仍变差。
- 13 个联合硬拒绝中 9 个能保留至少一个单项供比较，7 个仅有不到 0.022° 的微小转动。9 个均未被最终建议。#149 Re 仅平移会换伙伴，#161 Tc 两项均超限。几何更接近末帧不能证明稳定吸附。独立 DFT 盆地召回、能量收益、训练泛化均未测量。

## 下一轮任务，按顺序执行

1. **先在云电脑复现选择与导出。** 用上述 Cu 桥位做真实窗口回放，复查窄窗、切换旧轮次、勾选与备注、单版和成对导出、二次重开。补自动测试覆盖反向原子顺序、跨胞桥位、换文件、迟到回调和不允许覆盖。验收要求 GUI 标签、检查框、源指纹、导出指纹与物理坐标逐一对应。
2. **验证什么时候值得只转动或只平移。** 冻结当前参数，增加同一支持规则下的联合与拆分消融。用独立、同方法且含倾斜和台阶位的已有轨迹验证。重点追查 #24、#125、#142、#149、#161。分开报告可比较、显著不同、被提示、实际改善与变差的数量。不要按已知末帧调参或自动替代原位。
3. **验证局部环境能否扩到新体系。** 优先补齐二配位和四配位的有效证据，这两组在本轮金属留出中均未提示修正。再分别评估同一分子的不同金属伙伴和其他可定向分子。先做域外拒绝、伙伴及周期像守恒和独立留出，证据足够后逐类开放。缺样本时列出所需的最少首末帧、原子映射、电子态与约束。保留手动入口、原始结构和两种科研用途。
