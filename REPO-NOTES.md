# 仓库说明（Repo Notes）

本项目为 P4：纯 NumPy 复现 OpenCLIP ViT-B-32 图文双塔编码、余弦相似度、对称 CLIP 损失与检索演示。

## 大文件说明

按课程要求与大文件惯例，以下二进制文件**未提交到本仓库**（体积过大，本地/教师包已提供）：

- `openclip.npz`（约 585 MB，完整微调权重与 BPE merges）
- `data.csv`（约 23 MB，20000 条原始记录）

要在本仓库代码上运行 `test.py --check`，请把上述两个文件从课程发放包复制回项目根目录。
其余文件（代码、`demo_data/` 十案例、`report/` 报告）均已入库。

## 运行环境（重要）

- Python 3.9+，NumPy 1.26.4（已在 2.2.6 下复核通过）
- **Pillow 必须为 9.3.0**：教师参考由该版本的 bicubic 生成；用 Pillow 11 自行预处理会与参考差约 5.9e-3 而报错，这是输入差异而非代码错误。

```bash
python -B test.py --check
```

预期：图文 embedding 与 FP32 参考吻合，对称 loss 有限且非负，10/10 精选案例通过。

## 实验报告

`report/main.tex`（基于 Experiment-Report-Template-SZU，XeLaTeX 编译，正文 ≤5 页）与
`report/main.pdf` 已入库。本地 Windows 用 SimSun 字体，Overleaf 编译会自动回退到
Noto Serif CJK SC。`report/VERIFICATION-NOTES.md` 记录数值验证与调试细节。
