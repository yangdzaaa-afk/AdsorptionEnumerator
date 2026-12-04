# 联合科学后端 3.6

这是独立的离线科学计算后端。桌面与集群终端的交互改版另行设计，本版通过 Python API 和参数 CLI 使用。

默认几何流程仍可重放 `periodic-contact-3.4.0`。显式选择联合后端，或启用联合扭转/实验三锚点时，记录科学版本 `periodic-contact-joint-3.6.0`；位点、描述符和模型记录另有各自版本。几何初态与模型终点保存为不同文件。

## 已接通的流程

1. 本项目周期 Delaunay、SciPy Voronoi 和 CatKit 0.5.4 联合提出位点。位点保存真实原子编号、统一周期镜像、方向、堆垛环境和来源。Voronoi 逐步扩大复制范围，中心区域拓扑及坐标稳定后才接受；CatKit 在独立进程中执行五处内存兼容转换，不修改原包或共享 NumPy。
2. 联合位点按坐标与完整端点拓扑合并。真实四/六元空穴内部的人工对角线与三角空穴不会因加入其他来源而重新进入候选。不同来源的一致性记录为来源信息，不预测活性。
3. 沿用 CHON 吸附物—表面联合匹配、接触距离层、取向和构象分层。另可显式开启刚体—内部扭转接触拟合，以及三锚点同中心、2+1、三个不同中心实验通道。
4. 先做原有碰撞、接触核验和严格查重。SOAP 1.1 固定使用全部吸附物原子作中心，实际基底邻居参与局部描述，不由预期接触标签决定中心；按元素和角色匹配，面内周期，厚 slab 的大量相同原子不会占据整体平均。SOAP 选样不删除原始成员。下面预弛豫步骤描述旧 `relax` 路径；推荐的全库单点、实际姿态分组和复用分数流程见 [3.7 推荐流程](WORKFLOW.zh-CN.md)。
5. 模型进程从明确的本地文件加载一次，复用于多候选。MACE 支持指定实际 head；指定不存在的 head 时拒绝静默回退。可显式加入 PBE D3(BJ)，并保存色散库版本及 ATM 设置。额外色散默认关闭。
6. FIRE/BFGS 预弛豫保留 Selective dynamics、原子身份和固定晶胞，单起点最多 50 步。区分数值收敛、达到步数上限、失败与取消；记录轨迹、实际几何接触、最近原子对、氢转移/解离等事件。
7. 在同一总预弛豫预算中，允许按终点结构组与模型能量选择父结构，进行有种子的刚体/内部扭转扰动补采。保存父子关系、初态、扰动、轮次与模型终点；单纯重复找到相同组不会增加独立组数。
8. 对终点组代表可调用第二个本地模型。各模型分别计算相对能量和带并列处理的排名，再记录共识排名与排名分歧；不平均不同模型的原始总能。分歧样本有探索名额。
9. 输出推荐集合与独立 POSCAR 目录，同时保留绕过模型的原始几何起点。每项注明选样原因、接触、最近对、实际能量来源、数值收敛状态及文件散列。

## 安装

核心环境：

```bash
python -m pip install -r requirements-core.txt -r requirements-backend.txt
python -m pip install --no-deps --target .backends/catkit CatKit==0.5.4
```

CatKit 仅使用位点适配器的已测试调用链，复用核心环境的 ASE、SciPy、NetworkX、spglib 和 matplotlib；不安装其旧工作流依赖。第三方原包与许可证保留在安装目录，源码仓库不复制 CatKit 源文件。

MACE 使用独立 Python 3.12 环境：

```bash
/path/to/mace-env/bin/python -m pip install -r requirements-model-mace.txt
/path/to/mace-env/bin/python -m pip install -r requirements-model-dispersion.txt
```

已存在的专用模型环境可直接复用。`requirements-model-mace.txt` 锁定已验证的 MACE 与 PyTorch 组合，避免旧 checkpoint 加载器遇到新版 `torch.load` 默认行为变化。程序保留虚拟环境的 Python 路径，不将它解析到环境外的基础解释器。

离线机器用相应 Linux/Python/CPU 的本地 wheelhouse 加 `--no-index --find-links /path/to/wheels` 安装。旧 glibc 机器可使用前期验证的容器运行时。模型文件在联网准备阶段取得并记录来源/散列，运行阶段只接受本地路径；工作进程禁用网络连接。

MACE-MH-1 官方权重来源：
<https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model>。

本次实际验收文件 SHA-256 为 `a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47`，使用实际 head `omat_pbe`。模型文件、模型运行环境和个人机器路径不提交 Git。

UMA 已提供本地 checkpoint 适配入口，要求明确的 `oc20`、`oc22` 或 `omat` task；本次没有取得 UMA 权重，尚未做真实 checkpoint 验收。使用前需在独立 FairChem 环境完成该验收，程序会明确报告加载/接口失败。

## 配置与生成

仓库根目录的 `backend.example.json` 开启三来源位点与 SOAP，`models` 为空时仅做几何推荐。配置文件内相对路径按配置文件所在目录解析。

```bash
python adsorption-C.py --cli name:CO2 \
  --poscar /work/slab/CONTCAR --offline --no-plot \
  --backend-config backend.example.json \
  --output-dir /work/adsorption
```

加入本地模型时，把配置中的 `models` 改为对应的本机路径，例如：

```json
{
  "site_backends": ["native", "voronoi", "catkit"],
  "selection_budget": 20,
  "relaxation_budget": 40,
  "descriptor_budget": 2000,
  "adaptive_rounds": 1,
  "bypass_fraction": 0.1,
  "models": [
    {
      "kind": "mace",
      "path": "/path/to/mace-mh-1.model",
      "python": "/path/to/mace-env/bin/python",
      "head": "oc20_usemppbe",
      "profile": "mace-mh1-oc20-pbe",
      "expected_sha256": "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47",
      "device": "cpu",
      "threads": 1,
      "dispersion": {"functional": "pbe", "damping": "d3bj", "three_body": false}
    }
  ],
  "relaxation": {"optimizer": "FIRE", "max_steps": 50, "fmax": 0.1, "maxstep": 0.1}
}
```

该示例声明 PBE D3(BJ)，使用明确的表面 head，并受内置保守分子／表面清单限制。生产模型、head 和色散应与目标参考设置一并验证。已有 MACE-MP/MPA 权重也可通过 `kind=mace` 加载，但体相模型不会自动用于吸附界面。多模型用 `models` 列表追加，先逐项核对适用域，再按配置顺序选择首个匹配模型作主模型，其余同参考方法模型作独立复核；相同权重/head/色散不重复计算。没有匹配模型时保留几何选样。详见[模型分流](MODEL_ROUTING.zh-CN.md)。

三个预算分别表示推荐结构数、总预弛豫起点数（包含补采）和最多计算 SOAP 的原始候选数。台账采用两遍流式读取，按接触环境×构象分层作有种子的蓄水池选样，完整坐标记录的内存上限为 `descriptor_budget`。没有分到名额的分层数量会写入记录。原始候选文件保持可用。

Python API：

```python
import importlib.util
from pathlib import Path

script = Path('/path/to/AdsorptionEnumerator/adsorption-C.py')
spec = importlib.util.spec_from_file_location('adsorption', script)
program = importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)

result = program.generate(
    Path('/work/slab/CONTCAR'), 'smiles:OCCO', Path('/work/adsorption'),
    offline=True, make_plot=False,
    options={'joint_torsions': True},
    backend={'site_backends': ['native', 'voronoi', 'catkit'], 'selection_budget': 10},
)
print(result['backend']['manifest'])
```

该 API 继续供单任务与批队列共用。集群菜单、PATH 短命令及 slab 同级目录的交互改版不在本轮后端实现范围内。

## 柔性与三锚点

`--joint-torsions` 显式启用接触约束与可转单键的局部联合拟合。可转键限于显式分子图中的非环、非共轭、内部重原子单键，避免自由扭转酰胺或环骨架。分子内键长、键角由内部坐标操作保持；几何接触残差与实际扭转变化分别记录。可信输入构象与 ETKDG 构象仍是独立起点。

三锚点示例：

```bash
python adsorption-C.py --cli /path/to/molecule.xyz --poscar /path/to/POSCAR \
  --offline --no-plot --experimental-multidentate --max-denticity 3 \
  --binding-kinds triple --required-anchor-indices 1 3 5
```

该通道枚举周期邻域中的有序中心映射，分别分配同中心、2+1 和三个中心的采样预算。它是有限的实验搜索，尚无独立 DFT 多齿盆地召回验证；不能据此宣称连续取向与柔性多齿的完整穷举。环构象变化、受保护键自定义与完整反应网络不在这一局部扭转实现内。

## 结果与重开

原结果目录继续保存几何 POSCAR、CSV、metadata 和候选台账。联合后端每次新增独立目录：

```text
co2_.../
├── metadata.json
├── candidate_ledger.jsonl
├── co2_...vasp
└── refinement_.../
    ├── backend.json
    ├── pre_relaxed/<candidate-id>/trajectory.json
    ├── adaptive_initial/<candidate-id>/POSCAR
    ├── structures/<candidate-id>/POSCAR
    └── selected/0001/POSCAR
```

`backend.json` 含模型身份、描述符、选样、父子关系、事件、终点组、推荐原因和分阶段耗时。内部路径采用相对路径；复制或移动整个结果目录后，可再次后处理：

```python
from adsorption_support.backend_config import load_backend_config
from adsorption_support.refinement import refine_result

report = refine_result('/work/copied_result', load_backend_config('/work/backend.json'))
```

重新后处理创建新目录，保留旧结果。取消保留已落盘的轨迹和结构。后台失败会在 metadata 与 backend 台账中标记；参数 CLI 对联合后端失败/不完整返回 4，取消返回 130。当前可重开、重做后处理，不声称支持从任意模型步数检查点续算。

## 验证与当前边界

使用 `tools/verify.py headless` 验证核心和后端软件行为。GitHub Actions 新增 Ubuntu/Windows 的 DScribe 与 CatKit 安装/回归任务。真实模型检查需显式给出本地 checkpoint 和解释器，测试能量—力有限差分、错误 head 与进程回收；不在普通 CI 下载权重。

`tools/validate_backend.py` 在临时目录运行 6 表面×6 分子的 36 项矩阵，回读 POSCAR、固定约束、原始文件散列与后端记录。可显式加入 MACE 和 D3，临时结构在核对后移除，保留简要 JSON 审计。

安装成功、软件测试通过与模型力一致性，分别证明对应工程行为。当前尚未完成独立 DFT 低能盆地召回率、误删率和模型选择标定。带电/指定自旋的吸附物会保留几何推荐，并明确报告当前模型通道跳过该电子态；分子态与复合体系磁态未被当作同一字段。

完整方法依据和后续基准见 [联合方案调研](INTEGRATED_DESIGN_RESEARCH.zh-CN.md)。
