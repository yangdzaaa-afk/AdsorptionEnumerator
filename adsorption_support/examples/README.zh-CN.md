# 离线流程示例

`POSCAR_Cu111` 是 ASE `fcc111('Cu', size=(2, 2, 3), a=3.61, vacuum=7.5)` 的三层表面：12 个 Cu，面内为 2×2，周期真空总厚度 15 Å。底层 4 个原子的三个方向固定，其余原子可动。表面为几何构造，未做 DFT 弛豫。

`CO2.xyz` 保留线性参考坐标，两个 C–O 距离均为 1.178 Å。`H2O.xyz` 是小型水分子参考坐标。XYZ 只提供元素和坐标；键级、电荷与多重度没有显式编码。若需要物种电子状态，请在分子身份栏明确填写，或使用带明确来源的分子图输入。

启动程序后点击“载入示例”，核对已填入的基底、吸附物和输出位置，再开始生成。示例设置可继续修改，也可以换成同目录的分子文件。所有输入都随程序分发，运行不访问网络、不需要 token。

在解压目录运行下面的最小单齿示例：

```sh
python adsorption-C.py --cli --offline \
  --poscar adsorption_support/examples/POSCAR_Cu111 \
  --adsorbate adsorption_support/examples/CO2.xyz \
  --no-opt --no-plot --conformers 1 --max-denticity 1 \
  --binding-kinds single --site-types ontop --distance-scales 1.0 \
  --free-orientations 0 --off-symmetry 0 --budget-per-stratum 1 \
  --output-dir adsorption_results
```

这个小预算用于确认“读取—生成—查看—导出”流程和输出坐标。它不代表充分的取向覆盖，也没有用于计算吸附能或独立低能盆地召回率。
