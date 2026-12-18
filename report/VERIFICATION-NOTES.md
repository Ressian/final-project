# P4 验证记录与报告素材

> 本文件是报告写作素材，不属于发放包原始文件；`test.py --check` 不读取它。
> 数据由本机实测生成，可直接引用到 `report/main.tex`。

## 1. 运行环境与可复现性（对应评分点 C2，P1 此项曾扣 2 分）

| 项 | 值 |
| --- | --- |
| Python | 3.9.23 |
| NumPy | 1.26.4（另在 2.2.6 下复核通过） |
| Pillow | **9.3.0（必须用此版本）** |
| BLAS | OPENBLAS_NUM_THREADS=4 |

**两个已修复的隐患（写进"纠错过程"）：**

1. **float64 污染（NumPy 2.x / NEP 50）**：`MultiHeadAttention.__call__` 里
   `scores = (q @ k.T) / np.sqrt(self.head_dim)`，其中 `self.head_dim` 是 Python int。
   在 NumPy 2.x 下 `np.sqrt(int)` 返回 float64 标量，会把 int→float64 提升传播到整条链，
   使图像塔、文本塔、相似度全部变成 float64（block0 起类型即失配）。
   修复：`np.sqrt(np.float32(self.head_dim))`。
   验证：NumPy 2.2.6 下 image/text/similarity 全部 float32，最大误差 4.0e-7 / 2.7e-7。
2. **文本因果开关**：`TextEncoder.__call__` 中 12 层必须传 `causal=True`。
   误写 `causal=False` 时文本向量与参考差 0.197；改回后差 3.1e-7。
   原因：EOT 在句尾，只有因果注意力才能让信息汇聚到 EOT 行。

**Pillow 版本说明（务必写清，否则评卷人按 requirements.txt 装 Pillow>=10 会直接失败）：**

- 参考 embedding 由 Pillow 9.3.0 的 bicubic 生成；用 11.x 自行预处理 10 张图时，
  图像向量与参考 max_abs≈5.9e-3，超出 `rtol=5e-4/atol=5e-5`，但这是输入差异而非编码器错误。
- 用参考中已预处理的图像直接驱动编码器，可绕过 Pillow 单独验证编码正确性（见下表）。
- `requirements.txt` 声明的 `Pillow>=10` 与离线参考的版本不一致，属发放包原始设定，未改动。

## 2. 图像塔六阶段数值验证（对应评分点 R3，P1 此项 16/25）

用 `project1-numpy-student/assets/reference_outputs.npz` 的参考预处理输入驱动 P4 图像塔：

| 阶段 | 最大绝对误差 | 结果 |
| --- | --- | --- |
| patches `[B,49,3072]` | 0 | PASS |
| input_tokens `[B,50,768]` | 6.485e-05 | PASS |
| block0 `[B,50,768]` | 7.987e-06 | PASS |
| last_tokens `[B,50,768]` | 1.081e-04 | PASS |
| output `[B,512]` | 6.258e-07 | PASS |

三个中间张量全程 float32；单位向量模长偏差约 1e-7。根因模式：线性权重按 `[out,in]`
存储须右乘 `.T`（`visual.proj` / `text_projection` 是 `[in,out]`，例外不转置）。

## 3. 完整检查结果（对应评分点 C1 / C4）

`python -B test.py --check`（Pillow 9.3.0）退出码 0，输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 ~ T2I-05  PASS   (5 个文搜图案例)
I2T-01 ~ I2T-05  PASS   (5 个图搜文案例)
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

检索演示：`--text` 返回最佳图片路径，`--image` 返回最佳 caption/headline，`--interactive` 可用。

## 4. 报告各章节建议（对照评分表 R1-R4，合计约 70 分）

| 评分点 | P1 得分 | 需覆盖的内容 |
| --- | --- | --- |
| R1 目标解读 | 14/15 | P4 目标（图文检索）、输入 `[B,3,224,224]`/`[B,77]`、输出 `[B,512]` 单位向量；BND 中 N 是 token 数，进相似度前的 N/M 是候选数；内部 token 与最终图像向量的区别。 |
| R2 问题解决 | 13/15 | 9 组 TODO 逐组讲清形状变化（patchify、多头拆分、MLP 768→3072→768、EOT 池化、投影）；每个参数的含义；用代码/索引举例。 |
| R3 调试与结果分析 | 16/25 | 直接套用第 1、2 节：环境版本、两个真 bug 的中断现象与定位、六阶段误差表、解释 Pillow 差异属输入而非代码。此项最易拿分，务必放表格。 |
| R4 测试与误差分析 | 13/15 | 故障现象（exit 127 / float64 / Pillow 失配）、定位过程、为何是环境问题而非代码问题、修正理由、复测证据（第 3 节输出）、个人贡献说明。 |

模板沿用 P1：`report/main.tex`，深大 Overleaf 模板，XeLaTeX，正文 ≤5 页，末尾附批阅页。
P1 报告可取 `D:/python课设/project1-numpy-student/report/main.tex` 作结构参照。
