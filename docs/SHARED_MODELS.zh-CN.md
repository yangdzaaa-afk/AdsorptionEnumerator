# 共享通用势平台接入

本文保留当次实现与实测记录；当前接口与默认值以[当前计算规范](CURRENT_STANDARD.zh-CN.md)为准，历史兼容路径已删除。
## 新公共模型目录

新增 `kind="public_catalog"` 复用 `PLATFORM/extensions/shared-models/catalog.json` 及其 `code/public_models.py:calculator()`，不另写七套加载器。集群公共入口 `/public/software/bin/umlp-models` 的现有目录覆盖 MACE、SevenNet、MatterSim、MatGL、Orb、UPET、AIMNet2，共 43 个精确模型条目，包含版本和集成成员；条目数不等于 43 个独立模型族或模型投票数。

在配置所在的机器运行：

```bash
python tools/import_model_catalog.py \
  --catalog-root /public/software/bin/uMLPs-20261114/extensions/shared-models \
  --backend-config /path/to/existing-backend.json \
  --output /path/to/new-backend.json
```

`--backend-config` 可省略；已有配置时保留原模型顺序、single_point／screen_relax 模式和所有预算。输出文件已存在即拒绝覆盖。导入只读目录元数据和源码，生成显式模型列表，不加载模型、不安装包、不自动下载。已保存任务保留自己的配置；新目录不会静默替换旧任务。重复导入相同条目不重复登记；已有身份改变时拒绝静默替换。

每项登记固定 `catalog_root`、精确 `weight_ref`、权重路径、专用运行入口，以及四个身份：目录文件、全部适配器 Python 源码、运行包装器、所选权重清单。`expected_sha256` 对此 kind 使用 `catalog-manifest-tree-sha256-1`：按平台相对文件名排序，绑定文件名长度、文件名和内容 SHA-256；AIMNet2 同时绑定同级 `config.json`，MatGL 绑定登记的完整目录。平台自身的 `weights_sha256` 另存为声明值，不混同算法。加载时逐文件核对字节数和 SHA-256。

公共运行入口会替换容器内 `PYTHONPATH`。本应用通过明确源码路径引导自己的持久工作进程，随后调用散列绑定的公共计算器接口；只在该隔离进程中导入模型。传入 `UMLP_THREADS`，默认单线程；未逐模型验收的动态线程调整不自动开启。设备固定 CPU，保留现有合计内存协作限流和模型顺序执行。

若吸附程序已经运行在极简 Singularity 容器中，不能再次调用需要宿主机工具的公共容器包装器。部署可通过 `--container-runtime-json` 明确提供每个 runtime 的 `{container, python, environment}` 映射：镜像为已核对的绝对路径，解释器必须为该目录的 `envs/<runtime>/bin/python`，环境仅接受从公共包装器核对的 `LD_LIBRARY_PATH`／`LD_PRELOAD`／`DGLBACKEND`。只在当前容器身份匹配时使用该解释器，不解析或猜测任意 shell 命令；工作进程回执保存实际执行方式和环境声明。容器外仍调用公共包装器，镜像不匹配直接报错。

导入项使用 `public-catalog-unqualified`，明确表示“已登记，但尚未核实吸附界面适用域”。公共安装的 `passed` 状态、文件存在、包版本、此次加载成功及输入适用性分别记录。原有已核实模型继续按原分流；新增体相或分子模型不会仅凭元素齐全进入周期吸附筛选。明确的自定义 `applicability` 仍沿用现有证据、元素、分子图和电子态检查。AIMNet2／OrbMol 的分子用途不能直接用于整个金属吸附界面。

## 原有 uMLPs 接口

集群的通用势安装可能独立于 Conda 主环境和应用 `models/` 目录。海南大学集群本次核实到管理员维护的 `/public/software/bin/uMLPs` 软链接及其指向的版本目录，另有 `kb-atst-shared/models/DPA-3.1-3M.pt`。平台清单、实际文件、Python 包与历史结果分别检查；不会把清单里的外部 Windows 库存自动算作集群已安装权重。

本应用通过可选 `kind="shared_umlp"` 复用已安装的薄 ASE 适配层。它只调用明确的 `build_calculator(model=alias, model_path=local_path)`，保留自己的候选管理、分流、预算、优化、终点审核和导出流程。不会运行共享平台的优化 CLI、自动下载或 Slurm 提交脚本。没有共享安装的机器仍可使用几何生成及其他本地模型。

## 明确的接口与模型格式

| adapter | 已核实的权重类型 | CPU 调用设置 |
|---|---|---|
| `tece` | TECE-OAM-RRA-1.0、TACE-OAM-L | 公共 TACE ASE 接口，明确本地文件与 CPU。 |
| `nequix` | Nequix-MP-1-PFT 的 `.nqx` 与 Torch 封装 | Torch 后端、关闭 CUDA kernel 和编译；NQX 在内存中转换，避免写回公共目录。 |
| `prophet` | Prophet-OAME-MBD | 关闭 GPU kernel，复用原安装的纯 e3nn 路径。 |
| `m3gnet` | M3GNet-PES-MatPES-PBE 的本地三文件目录 | 读取完整 `model.json/model.pt/state.pt`；不使用远程模型名称。 |
| `dpa4` | DPA-4.0-Pro-MPtrj、DPA-4.1 权重 | 复用匹配的 DeePMD/PyTorch 环境；加载失败需单独记录。 |
| `equflash` | EquFlashV2-OAM | 明确 CPU，使用 cuEquivariance 原生索引计算接口，避免读取仅 GPU 实现具有的融合元数据；禁止自动 C++ 编译。 |

DPA-3.1-3M 使用已有 `kind="deepmd"` 接口，明确 `head="Omat24"`。它不通过别名猜测多头任务。

Nequix 的两份现存文件包含同一 PFT 模型身份。验收保留两种格式的结果；默认登记一项用于计算，避免把不同封装当作两个独立模型投票。其他 uMLPs 历史版本目录中的拷贝也不自动增加独立模型数量。

## 权重、环境与源码绑定

例如，下列是配置格式示例，路径需来自实际安装：

```json
{
  "kind": "shared_umlp",
  "name": "TECE-OAM-RRA-1.0",
  "adapter": "tece",
  "adapter_root": "/path/to/shared/uMLPs/code",
  "path": "/path/to/shared/uMLPs/models/TECE-OAM-RRA-1.0.pt",
  "python": "/path/to/app-owned-runtime-wrapper",
  "profile": "umlp-tece-oam",
  "device": "cpu",
  "dtype": "float32",
  "threads": 1,
  "timeout": 240
}
```

部署配置还绑定 `expected_sha256` 与 `expected_adapter_sha256`。单文件模型保持普通文件 SHA256；MatGL 的联合散列依次绑定三个相对文件名与各自内容 SHA256。共享适配器的散列覆盖 `umlp/**/*.py` 和存在的 `vendor-prophet/**/*.py`。绝对根路径不参与目录内容散列，文件内容变化会改变身份。

每个隔离模型工作进程只使用自己的兼容环境；公共安装按只读方式挂入容器。用户目录中的入口包装负责补齐已有 overlay、用户名与私有缓存路径，不升级公共包。CPU 入口清空 CUDA 可见设备，Nequix／Prophet 关闭 GPU kernel，共享模型关闭 `torch.compile` 的自动 C++ 编译。登录节点继续使用重计算并发一、20 GB 协作预算及既有自动选核上限；有预算不足时在下一个计算单元前等待，不以超预算为由杀掉已有计算。

## 兼容性与适用域分别判断

目前已有运行库对 DPA-4.1 两份权重报 SeZM `env_exp` 格式不匹配。它们保留实际路径、散列与失败原因，默认停用；没有把整数猜改成某组指数后强行加载。若日后提供匹配的上游运行库，需重新验收后再启用。

材料预训练、已能算 Si/Cu 或曾优化 CuO slab，不自动证明有机吸附界面适用。新登记模型的材料用途档继续受输入分流限制；没有适用证据时保留几何推荐。运行通过、能量—力一致性与独立 DFT 精度验证是不同记录。

小规模工程验收在登录节点顺序执行，单核、低优先级、20 GB 协作预算。使用明确本地权重，对扰动 Si 晶体检查有限能量、力形状与非零力分量的能量有限差分。该验收不训练、微调或改变权重，也不提交 VASP／GPU 作业。
