# AdsorptionEnumerator

这是独立的 Python 桌面程序。生成不依赖 Chem Compute、LLM 或远端计算服务。

- 先读 `README.md` 和相关模块，保留用户输入、结果和未提交修改。
- 保持现有模块边界；科学默认值改变必须显式升级参数版本并做几何回归。
- 原始表面、分子、候选结果、个人任务记录和凭据不提交到 Git。
- 手动修改用 `apply_patch`，搜索用 `rg`。
- Tk 只在主线程操作；后台工作只传数据。GUI 生命周期使用 `MainThreadGC`。
- 不把 Tk 与 VTK 原生测试混在一个 Python 进程，使用 `python tools/verify.py <core|gui|render|all>`。
- macOS 开发者使用既有 Python 环境时，先读取其环境清单，避免升级共享依赖。
- 默认聚焦测试和相关 Ruff；交付说明行为变化、实测结果及尚未完成的验收。
- 本项目只维护当前源码，旧版和生成输出不复制进版本目录；版本演进由 Git 管理。
