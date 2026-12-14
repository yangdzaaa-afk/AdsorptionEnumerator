# 完整离线发行包

2026-12-14 起，macOS Apple Silicon 发行物为 `AdsorptionEnumerator.app`。程序包内包含 CPython 3.12.14、Tcl/Tk 9、科学计算库、全部十一项桌面／位点／SOAP／导出组件，以及预编译 WebKit 宿主。普通使用无需安装 Python、pip、模型环境或 Apple Command Line Tools，也没有首次运行下载。

整包可移到其他目录，双击应用启动。不要只复制内部 Python 或某个脚本。需要命令行时可运行 `AdsorptionEnumerator.app/Contents/MacOS/AdsorptionEnumerator --help`。`--verify-bundle` 逐文件检查发行物散列。

当前构建目标是 **macOS arm64**，已在本机搬到含中文和空格的路径验收；尚无 Windows、Linux 或 Intel Mac 的同等二进制发行物。源码启动器仍供开发使用，不代表干净电脑已安装运行库。

## 随包能力

- 主环境包含六个核心科学库、VTK、PySide6 Essentials、tkinterdnd2、XlsxWriter、PubChemPy、DScribe、CatKit 0.5.4、ACAT 2.0.3、AutoAdsorbate 0.2.5、ASAP3 3.13.11 和 DFTD3 1.7.0；按当前安装元数据收集传递依赖，共 59 个发行包。CatKit 只调用已有位点适配器，不引入其历史数据库／任务流依赖。
- 模型环境独立包含 MACE 0.3.16、PyTorch 2.5.1、DFTD3 及相容依赖，共 47 个发行包，不与主环境混装。
- 现有配置涉及的 **MACE-MH-1** 和 **MACE-MPA-0 medium** 权重随包提供。来源和 SHA-256 写入 `models/SOURCES.json`；通过「已配置模型 · bundled-models」显式选用，不改变科学默认值，不自动开启模型。
- MH-1 配置保留 `omat_pbe` 和 PBE D3(BJ)。MPA-0 配置使用模型本身，不额外加 D3：现有模型执行器只允许明确支持的 PBE head 添加该修正，不能保留原来无有效 head 却写有 D3 的配置。模型可加载不等于适用于当前吸附体系，现有分流继续生效。
- 绘图资源使用现有随包固定版本，WebKit 原生宿主在构建机编译并签名，用户启动不调用编译器。位点预检与生成器现在都能识别开发目录里的 `.backends/catkit`，修复本机已安装却报未安装的问题。
- PubChemPy 库随包；查询尚未内置的名称或 CAS 仍需访问 PubChem 服务。离线名称、SMILES、本地结构、绘图和生成不依赖该服务。

## 构建与追溯

`tools/bundle_environment.py` 由各自的源 Python 执行，使用其实际安装版本及依赖标记收集文件、动态库、数据与完整发行包元数据。不会升级共享环境，不复制用户 site、开发路径 `.pth` 或源虚拟环境的绝对链接。二进制 PyTorch `.pth` 数据文件照常保留。遇到发行包文件冲突、缺失依赖或不匹配版本时失败。

源码、模型卡、许可证与对应源码归档一同交付。Python 库许可证保留在各自 `.dist-info` 中；CatKit、ACAT、ASAP3、DFTD3 的固定版本源码归档及下载散列在 `ThirdPartySources/`。模型卡声明 MH-1 为 ASL，MPA-0 为 MIT，二者没有被统一改标许可证。原始输入、个人任务记录、缓存和凭据不进入程序包或 Git。

先在构建机准备固定来源资料：

```bash
python tools/prepare_bundle_sources.py /path/to/build-inputs
```

该步骤仅在构建时联网，从 PyPI 取得精确版本源码归档并校验 PyPI SHA-256；从官方来源补齐缺失的 MPA-0 权重，核对原登记散列。程序运行时不调用此工具。

另备 `models.json`，每项写明 `name`、`source`、`sha256`、`origin`、`license` 与现有模型接口 `config`。`source` 只在构建输入中使用，交付清单移除构建机绝对路径。

```bash
python tools/build_macos_bundle.py \
  --output /path/to/new-release \
  --model-python /path/to/mace-environment/bin/python \
  --models /path/to/build-inputs/models.json \
  --sources /path/to/build-inputs/sources
```

构建目标必须是新目录。构建器不改源环境；主环境和模型环境分别复制到包内。若经审计的另一环境拥有相同精确版本的完整发行包，可用 `--model-distribution-source torch=/path/to/audited/site-packages` 指定来源。本次原 MACE 环境的 Torch RECORD 未列出且实际缺失 `libtorch_cpu.dylib`，因此从现有主环境收集完整的同版本 Torch 2.5.1，未修改两个源环境。

`runtime/main/packages.json`、`runtime/mace/packages.json` 保存完整版本和文件散列；`bundle.json` 保存源码提交、是否含未提交源改动、平台和整个应用载荷的逐文件散列。大型运行库和权重只进入发行物，不提交 Git。

## 验收

`tools/verify_bundle.py` 必须由对应的包内 Python 运行，三种模式使用独立进程。它拒绝外网连接，以及 pip、curl、clang 等安装、下载、编译调用。

```bash
APP=/path/to/AdsorptionEnumerator.app/Contents/Resources/app
"$APP/runtime/main/bin/python3.12" -I -B tools/verify_bundle.py core --root "$APP" --evidence /path/to/evidence
"$APP/runtime/mace/bin/python3.12" -I -B tools/verify_bundle.py models --root "$APP" --evidence /path/to/evidence
"$APP/runtime/main/bin/python3.12" -I -B tools/verify_bundle.py gui --root "$APP" --evidence /path/to/evidence
```

本次搬移后的包内验收完成：所有组件导入路径位于发行物内；native、pymatgen、spatial、voronoi、CatKit、ACAT、AutoAdsorbate 均对随包 Cu(111) 示例产生位点；真实 DScribe SOAP 和中文 XLSX 导出通过；两个本地模型完成加载，未对科研结构执行模型预测。真实 Tk + 内嵌 WebKit + 独立 VTK 进程完成萘的二维编辑、自动三维转换、切页和截图，未调用外部编译器或下载器。

通过搬移后的正式应用入口，以中性 CO₂、Cu(111)、32 个起点、一个内部构象和 native/pymatgen/CatKit 位点池运行几何生成，写出 29 份初态，严格重复 1 份。该检查验证发行物能完成生成及写出，不作为搜索覆盖、能量精度或 DFT 盆地证据。
