# 模型适用域与输入分流（3.9）

`model-applicability-1.2` 在全库单点、代表预优化和旧预弛豫流程之前逐模型检查用途。程序仍是独立离线应用，不调用 Chem Compute，也不自动下载模型。管理员公共目录只读，各模型保留自己的兼容 Python 环境。

## 执行规则

1. 从原始 POSCAR 原子映射读取表面与吸附物元素，并核对分子图、原子组成、净电荷和多重度。没有分子图、未知净电荷、自由基、指定非单重态或复合体系磁态时，当前模型通道跳过。多重度未指定且有闭壳层分子图时，可以作未指定磁态的探索性计算；记录仍保留“未知”，不把它改成已知单重态。
2. 只有明确声明 `system=adsorption` 的适用域可以进入界面计算。支持全部元素、成功导入 Python 包、权重能加载，都不能代替这一检查。
3. 核对表面元素清单、吸附物元素与完整 SMILES 清单、原子数上限、权重文件和解释器。提供 `expected_sha256` 时必须相符。
4. 按配置顺序取首个匹配模型作主筛选；其余匹配且参考方法相同的模型可复核。不同参考方法不混入同一轮能量筛选。相同实际权重与相容加载条件按科学模型指纹合并；登记名称、公共 weight_ref 和运行包装器不使同一个模型变成额外复核票数。
5. 无匹配模型时完成几何／SOAP 选样，保持全部原始结构。模型加载或推理失败仍记录实际错误，不把运行失败伪装成适用域排除。
6. ASE 适配器在每次计算之前再次检查实际元素、角色和电子态，避免其他调用路径绕开入口检查。续接记录包含分流代码与模型运行库版本的散列；代码或模型变化拒绝复用。
7. 已定位但运行兼容性未通过的权重可以保留登记，明确设 `enabled=false` 与 `disabled_reason`。分流和计算器入口均拒绝调用。共享 MatGL 目录的三份模型文件联合散列，共享 uMLPs 注册表／后端／vendor 源码另行绑定散列。超过八个模型时，默认日志按跳过原因合并；完整逐模型决定仍保留在 `backend.json`。

结果 `backend.json` 中的 `model_routing` 记录注册数、适用数、输入身份，以及每个模型的 `primary/reviewer/excluded` 决定、中文原因、文件存在状态、本轮加载状态和权重散列。终端 `summary` 与桌面结果摘要读取同一记录。软件测试注入的非物理计算器另记 `test_injection`，不作为真实模型验证。

## 权重、模型与运行身份

`model-identities-1` 在分流及工作进程回执中分别保存以下身份：

| 字段 | 含义与边界 |
|---|---|
| `artifact_id` | 实际文件内容。普通单文件统一使用文件 SHA-256；目录与伴随配置使用相对于模型本身的文件名和内容联合散列，消除公共平台前缀与本地接口聚合算法的差别。 |
| `scientific_model_id` | 绑定权重身份、模型族、明确 head/task/modal／成员条件及附加色散设置。只识别有证据的同一预测器，不推断不同序列化权重的训练等价性。 |
| `runtime_id` | 已登记的加载器、解释器、设备、精度、适配器与容器环境配置；实际包版本继续单独保存在加载回执与阶段身份中。 |
| `ensemble_id` | 只有明确的 AIMNet2 成员配置关系时记录，缺少关系时为空；不从名字或数量推断统计独立性。 |
| `registration_id` | 用户登记记录；可调整的线程数／超时不改变该记录关联，工作进程能准确回连到分流条目。 |

已覆盖同一 MACE 单默认头权重经本地／公共接口、同一 MatGL 三文件权重经共享／公共接口、同一公共权重的不同登记别名。不同明确 head 保留；未知多头选择、不同便利加载器、不同序列化文件不强行合并。重复项记录 `duplicate_of_registration_id`。`model_independence_established=False` 明确保留：没有重复文件并不证明训练数据或误差彼此独立。

加载关联优先使用登记身份，历史回执仍支持旧权重／head 关联。复用旧单点分数的轮次将加载证据标记为复用，不再写成当轮重新加载。

## 单次操作的目录快照

一次导入或分流中，同一公共目录解析一次、共享源码计算一次散列，每个运行包装器计算一次散列。`catalog_snapshots` 记录实际次数。缓存只属于本次操作；后续任务重新读取，目录、源码或包装器在操作期间改变时拒绝沿用快照。

这层缓存不缓存权重验收成功结果。请求完整验证时仍逐文件读取并核对 SHA-256、大小和读取前后的状态；实际工作进程再次从当前文件核验。分阶段筛选的续算身份同时绑定公共目录、源码、包装器、权重与本应用实现；包版本探针沿用明确的当前容器解释器，避免重新调用宿主容器包装器。

## 科学资格的当前边界

权重／运行环境登记、加载成功、力与能量有限差分一致、指定吸附界面的 DFT 能量／力／几何对照，以及固定 DFT 预算下的低能盆地召回，是逐项、逐模型、逐用途的证据。七个系列代表的工程验收不赋予全部 43 个条目同等资格。新增公共条目继续保持 `public-catalog-unqualified`，本轮没有新增 L3／L4 资格或放宽输入适用域。

预优化、相对能量排序、反应中间体、解离／重构以及电荷／自旋需要各自的参考任务与误差标准；当前身份指纹和布尔加载记录不能替代这些验证。完整的逐用途资格数据库、DFT 结果回读与盆地召回仍待开发与执行。

## 内置配置档

| profile | 用途与处理 |
|---|---|
| `mace-mh1-oc20-pbe` | MH-1 的 `oc20_usemppbe` 表面 head。保守运行清单为 CO、CO₂、H₂O、NH₃、N₂、CH₄、H₂；表面元素限 Ag/Au/Cu/Pd/Pt/Al/Zn/Cd；最多 2000 原子。此清单是程序的保守工程边界，不是 OC20 训练集全集，也不表示这些界面已经通过独立 DFT 精度验证。 |
| `mace-mh1-omat-pbe` | `omat_pbe` 材料用途；跳过吸附界面。 |
| `mace-mh1-omol` | `omol` 纯分子用途；跳过周期表面。 |
| `chgnet-mptrj` | MPtrj 材料势，适用于随包 0.2.0／0.3.0；跳过吸附界面。 |
| `chgnet-r2scan` | r2SCAN 材料势；跳过吸附界面。 |
| `nep89-unqualified` | 已发现 NEP89 权重，界面用途与参考方法未核实；不自动参与吸附排序。 |
| `deepmd-water` | CP2K 随附的水示例势；不用于金属吸附界面。 |
| `deepmd-dpa31-omat` | DPA-3.1-3M 的明确 `Omat24` head；登记为材料用途。 |
| `umlp-*` | 已核实的共享 TECE/TACE、Nequix-MP-PFT、Prophet-OAME、M3GNet-MatPES、DPA-MPtrj/OAM、EquFlash-OAM 材料权重；绑定精确 adapter，默认不扩大到有机分子／金属吸附界面。 |

因此 **Ag＋吡啶目前不会因 Ag/C/H/N 元素齐全而自动启用这些模型**。吡啶超出内置表面配置的保守分子清单；程序给出几何多样性候选，而不是宣称存在可靠模型能量排序。

内置档绑定 kind 和精确 head，不能用同一条配置的自定义声明扩大其用途。配置档描述计算用途，不决定权重真实性；部署清单还应绑定实际 SHA256。MACE-MH-1 同一权重包含多个 head，并不需要复制成多个模型文件。

## 自定义经过核对的界面模型

未知权重默认排除。确有自己的微调界面模型时，省略 `profile`，提供完整 `applicability`，并记录实际证据来源。例如以下**配置格式示例**不是已经验收的模型：

```json
{
  "kind": "mace",
  "path": "/path/to/local-interface.model",
  "python": "/path/to/model-env/bin/python",
  "head": "explicit_interface_head",
  "device": "cpu",
  "threads": 1,
  "applicability": {
    "system": "adsorption",
    "reference": "PBE",
    "evidence": "/path/to/independent-interface-validation",
    "substrate_elements": ["Ag"],
    "adsorbate_elements": ["C", "H", "N"],
    "adsorbate_smiles": ["c1ccncc1"],
    "max_atoms": 500
  }
}
```

`evidence` 是配置者的来源声明，程序不把它自动认证为精度合格。带电或指定磁态的输入仍由当前运行时拒绝。已有 UMA 接口保留，但需要精确 task 和自定义适用域；不从 `oc20/omat` 这个名字推断任意权重的训练方法。

## 适配器与安装状态

| kind | 显式加载接口 | 备注 |
|---|---|---|
| `mace` | `MACECalculator(model_paths=[path], head=...)` | 指定 head 不存在就失败；可显式加入兼容的 PBE D3(BJ)。 |
| `uma` | 本地 `load_predict_unit` 与明确 task | 不下载权重。 |
| `chgnet` | `CHGNet.from_file(path)` → `CHGNetCalculator(model=...)` | 不调用默认模型加载器；使用实际参数 dtype。旧 0.2.0 需显式 `checkpoint_version="0.2.0"`，按官方加载器传入 `mlp_out_bias=True`；0.3.0／r2scan 也可显式声明版本。 |
| `nep` | `calorine.calculators.CPUNEP(path)` | CPU 内存接口；只接收 NEP3/4 能量势，拒绝 dipole/polarizability 等性质模型。 |
| `deepmd` | `deepmd.calculator.DP(model=path, head=...)` | 显式文件；具体 checkpoint 后端和运行库还需逐项实测。 |
| `shared_umlp` | 明确的本地 uMLPs 注册表和 `build_calculator(model=..., model_path=...)` | 只调用 ASE 构造器，不执行其优化 CLI 或提交脚本。支持六个已核实别名，详见[共享接入](SHARED_MODELS.zh-CN.md)。 |

可加载的接口不等于每套集群都有相应包。无权重的包、训练示例、测试夹具和同一势的多个拷贝不计成多个可用吸附模型。NequIP／Allegro 的 CP2K 水／硅示例没有自动转换或作为金属吸附模型接入。

参考：

- [MACE-MH-1 官方模型卡](https://huggingface.co/mace-foundations/mace-mh-1)：head、训练用途与参考方法。
- [CHGNet 官方仓库](https://github.com/CederGroupHub/chgnet)：MPtrj 与 r2SCAN 材料模型；部署时同时核对实际安装的源码和随包 README。
- [Calorine 官方 ASE 接口](https://calorine.materialsmodeling.org/reference/calculators.html)：CPUNEP 的显式文件加载和 CPU 能力。
