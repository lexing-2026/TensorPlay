# 总测试 · 用你的框架跑给定的卷积网络

模型、超参、训练循环、数据接口都由课程提供；你要做的是**实现这套代码用到的框架模块**，让它跑起来，并且跑得快。

## 分工

| 谁 | 提供什么 |
|---|---|
| 课程 | `model.py`（网络、损失、优化器、训练循环）、`mnist.py`（数据）、`run_final.py`（计时与打分） |
| 你 | 一个可导入的 `tp` 包：`Tensor`、算子反向、`nn` 层、`optim.Adam` |

不改 `model.py`。改它等于改考卷。

## 模型（已固定）

```python
nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 7 * 7, 10),
)
```

输入是 `(B, 28, 28, 1)` 的单通道图像；两层卷积把空间尺寸从 28 降到 14 再到 7，最后接一个线性分类头。训练：交叉熵 + Adam（lr=1e-3），batch 128，3 个 epoch，固定随机种子。测试集不参与训练。

正确实现时，这个模型的测试准确率在 97%–98% 之间；明显低于 96% 说明框架有 bug（卷积布局、padding、池化反向、reshape 顺序），而不是模型不行。

## 你要实现的接口

| 接口 | 语义 |
|---|---|
| `tp.Tensor(data)` | 持有 `data`（float32）、`grad`、`op`；`backward()` 从自身出发反传 |
| `tp.no_grad()` | 上下文管理器；内部不建图，用于推理 |
| `tp.reshape(t, shape)` | 返回改形状后的张量；反向 reshape 回原形状 |
| `tp.nn.Module` | 持有子模块/参数；`parameters()` 递归返回需要梯度的张量 |
| `tp.nn.Linear(in, out)` | `y = xW^{\top} + b`，`x:(...,in)`，`W:(out,in)`，`b:(out,)` |
| `tp.nn.ReLU()` | 逐元素 `max(0,x)` |
| `tp.nn.Conv2d(in, out, k, padding)` | `x:(B,H,W,in)`，`W:(out,k,k,in)`，`b:(out,)`，stride 固定为 1，输出 `(B,H+2p-k+1,W+2p-k+1,out)` |
| `tp.nn.MaxPool2d(k)` | `(B,H,W,C) -> (B,H/k,W/k,C)`，stride 等于窗口；反向只把梯度送到窗口最大值 |
| `tp.nn.Flatten()` | `(B,...) -> (B,-1)`，行优先 |
| `tp.nn.Sequential(*layers)` | 依次调用 |
| `tp.nn.CrossEntropyLoss()` | `(logits, labels) -> 标量 Tensor`，logits 为 $(B,10)$，labels 为 `int64 (B,)` |
| `tp.optim.Adam(params, lr)` | `zero_grad()` 清梯度，`step()` 更新参数 |

细节要求：

- 所有数值用 `float32`；标签是 `int64`，不参与求导。
- 卷积与池化都按 **NHWC** 布局（`(B,H,W,C)`）；`Flatten` 必须与 `Linear(16*7*7,10)` 的 784 维顺序一致。
- 卷积反向要同时算出 `dx`、`dW`、`db`；`padding` 区域在 `dx` 里必须被裁掉。
- 池化窗口不重叠且整除；反向用前向记录的最大值位置做路由，不要平均分配。
- `backward()` 的梯度在引擎层累加，算子只返回局部 VJP。
- `parameters()` 必须去重（同一参数被多处引用时只返回一次）。
- `no_grad()` 里不能挂图，否则推理会占满内存。

卷积、池化、`reshape` 都是 Lab 3 的内容；总测试不引入新数学，只是把它们接在一个固定模型上。

## 数据

`mnist.py` 已写好：

- 训练 50000 / 验证 10000（从官方训练集按固定 seed 切分）、测试 10000；
- 首次运行自动下载四个 `.gz`；`iterate_batches` 输出的 batch **已经过全局均值方差标准化**，模型里只做 reshape，不再重复标准化；
- `iterate_batches` 按固定 seed 打乱，保证每次训练顺序一致。

## 提交

提交一个目录，里面是可导入的 `tp` 包：

```
my_framework/
└── tp/
    ├── __init__.py     # Tensor, 算子, no_grad, reshape
    ├── nn.py           # Module, Linear, ReLU, Conv2d, MaxPool2d, Flatten, Sequential, CrossEntropyLoss
    └── optim.py        # Adam
```

runner 会把 `my_framework/` 加进 `sys.path`，然后导入 `tp` 和 `model`。

## 指标

runner 在测试集上算一组指标，不只报一个数：

| 指标 | 含义 |
|---|---|
| top-1 准确率 | 整体正确率 |
| macro-F1 | 10 类 F1 的算术平均，不因某类样本多而偏向它 |
| balanced accuracy | 10 类召回的算术平均 |
| 最差类召回 | 最难那一类的召回；暴露"总体高、某个数字几乎认不出" |
| 每类召回 | 10 个数字各一行，用于定位错误集中在哪里 |
| NLL | 负对数似然，衡量概率质量，随机猜测为 $\ln 10\approx2.30$ |
| ECE | 15 桶期望校准误差，衡量"置信度是否可信" |

混淆矩阵写入 `--json` 输出。MNIST 类别平衡，top-1 与 balanced accuracy 很接近；但最差类召回会把"9 认成 4"这类尾部错误单独拎出来，这正是单看准确率会漏掉的。

## 计分

\[
A=0.5\,\text{top1}+0.3\,\text{macroF1}+0.2\,\text{worstRecall}
\]
\[
\text{score}=100\left(0.7A+0.3\min\left(1,\frac{70}{T}\right)\right)
\]

- top-1 低于 96% 不计分（门槛）；其余指标用于综合分与诊断。
- $T$：`model.train_model()` 的墙钟时间，重复 3 次取中位数；推理不计时。
- 70 s 以内速度项满分；更慢按 $70/T$ 折算。

| 综合 A | 训练时间 | 总分 |
|---|---|---|
| 0.975 | 40 s | 98.3 |
| 0.970 | 70 s | 97.9 |
| 0.965 | 90 s | 90.9 |
| 0.955 | 120 s | 84.4 |
| top-1 0.95 | 30 s | 0（未过门槛） |

七成综合准确率、三成速度：多个指标保证"不是只把多数类拟合对"，速度保证框架不是"每个算子一次 Python 分配、逐样本循环"。

参考量级（本机实测，参考框架）：top-1 0.9766、macro-F1 0.9764、最差类召回 0.9374、NLL 0.0723、ECE 0.0028；逐算子实现训练约 35–85 s（随机器负载波动）。把卷积写成 `im2col + GEMM`、减少临时数组、避免逐样本循环，可以压到 20 s 以内。分数从 80 到 98 的差距，主要在这里。

## 加分题：ConvFormer（+5）

主线只要求 CNN。加分题是一个**卷积 + 自注意力的混合网络**，课程给出完整的 `model_bonus.py` 与 block 组装；你只需要实现 block 里用到的具体模块。

设计参照 CoAtNet（Dai et al., 2021）的纵向布局：浅层用卷积建立局部归纳偏置，深层用自注意力做全局交互；block 采用 pre-norm 的“归一化 → 注意力 → 残差 → 归一化 → 卷积/前馈 → 残差”，卷积分支保留局部性，避免纯注意力在小数据上的注意力塌缩。另参考 ConvFormer（arXiv:2309.05674）用卷积前馈做特征细化。论文：[CoAtNet](https://arxiv.org/pdf/2106.04803v1)、[ConvFormer](https://arxiv.org/pdf/2309.05674)。

结构：

```text
Conv3x3(1→16) + ReLU + MaxPool2      # 28 -> 14
Conv3x3(16→16) + ReLU + MaxPool2     # 14 -> 7
reshape 7x7x16 -> 49 个 16 维 token
ConvFormer block:
    + 可学习位置编码
    LayerNorm -> MultiHeadAttention(2 heads) -> 残差
    LayerNorm -> Conv3x3(16→16) -> GELU
              -> Linear(16→32) -> GELU -> Linear(32→16) -> 残差
flatten 49*16 -> Linear(784,10)
```

训练：Adam（lr=3e-3），batch 128，3 个 epoch。

需要额外实现：

| 接口 | 语义 |
|---|---|
| `tp.add(a, b)` | 支持广播的逐元素加法；反向按广播规则归约，用于残差 |
| `nn.Parameter(data)` | 可训练参数包装，`parameters()` 能收集到 |
| `nn.LayerNorm(d)` | 对最后一维归一化，含可学习的 `gamma/beta`；反向同时算 `dx/dgamma/dbeta` |
| `nn.MultiHeadAttention(d_model, n_heads)` | Q/K/V/O 四个投影、按头切分、$QK^\top/\sqrt{d_k}$、softmax、多头拼接；输入 `(B,T,C)` |
| `nn.GELU()` | 精确或 tanh 近似的 GELU，反向要和前向一致 |

注意 `nn.Linear` 要支持三维输入 `(B,T,C)`（对最后一维做 `xW^\top+b`）；或者只在 `MultiHeadAttention` 内部实现三维投影。`LayerNorm`、注意力里的转置与 softmax 都封装在各自模块内部，不需要再暴露公共 API。

评分：加分题单独跑一次训练与测试，不改变主线分数。

- top-1 ≥ 98.0% 且训练 ≤ 300 s：+5
- top-1 ≥ 97.7% 且训练 ≤ 300 s：+3（仍须高于主线的参考 CNN）
- 其余 0 分；总分上限 105。

参考实现实测：top-1 `0.9807`、macro-F1 `0.9813`、最差类召回 `0.9632`、NLL `0.0605`，训练约 70–260 s（随机器负载波动）；主线 CNN 为 `0.9766`。加分题的意义是证明卷积的局部性与注意力的全局性可以在同一张图引擎上叠加，而不是换一个更大的模型刷分。

```bash
python run_final.py --framework my_framework --data-dir data --bonus
```

不加 `--bonus` 时只跑主线，不检查加分接口。

## 公平性

- 计时只覆盖训练，不含下载、解析、测试推理。
- 同一台机器比较；报告记录 CPU、NumPy 版本、线程数。建议 `OMP_NUM_THREADS=1` 后测。
- 超过 600 s 视为超时，不计分。
- 禁用 `torch`、`tensorflow`、`jax`、`keras`、`sklearn`、`cupy`；runner 会检查导入。
- 不允许把测试集标签或预测结果缓存进提交。

## 怎么跑

```bash
cd alpha/course/final
python run_final.py --framework my_framework --data-dir data

# 加分题
python run_final.py --framework my_framework --data-dir data --bonus

# 冒烟：小数据、1 次，不计分
python run_final.py --framework my_framework --quick --repeats 1
```

输出每次的耗时与准确率、中位数、速度得分、总分，以及机器信息。接口缺失会在计时前直接报错，不会让你等 30 s 才看到失败。

## 文件

| 文件 | 作用 |
|---|---|
| `model.py` | 固定 CNN 与训练循环（课程提供） |
| `model_bonus.py` | 加分题的 ConvFormer 模型与 block 组装（课程提供） |
| `mnist.py` | 数据下载、解析、固定划分、批迭代 |
| `run_final.py` | 接口检查、计时、准确率、打分、禁用库检查 |
| `data/` | 四个 `.gz` 文件（自动下载，已忽略） |
