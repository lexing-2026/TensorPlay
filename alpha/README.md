# TP 301 · 从零构造深度学习框架

> 12 讲、4 个实验、1 个总测试。课程结束时，学生应能独立实现一个可训练小型模型的框架，包括自动微分、层、优化器、卷积与模块系统。

![前馈网络](course/assets/figures/neural-network.png)

*课程实现的对象是一个由张量、算子与参数组成的前馈网络。图：QuantuMechaniX8，CC0，via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Neural_Network.svg)。*

## 课程目标

完成课程后，应能：

- 推导反向传播的向量形式，并在代码中说明 VJP、拓扑序与梯度累加分别落在哪一步。
- 为任意 DAG 设计并实现反向引擎，用中心差分验证梯度。
- 训练一个小模型：先让单个 batch 的损失降到接近零，再跑完整数据集。
- 实现直接卷积与 im2col 卷积、LayerNorm、SGD/Adam，并分析各自的时间与空间代价。
- 将单文件实现拆成模块树，做到参数去重、模型序列化与行为测试。
- 阅读生产框架源码时，能指出某项设计对应的约束与代价。

## 关于 TensorPlay

<img src="../docs/images/tensorplay-lockup.png" alt="TensorPlay" width="380">

TensorPlay 是一个全栈深度学习框架：公开的 Python API、显式构图的反向引擎、C++ 内核、JIT 编译器，以及语言模型、脉冲网络与量子模拟等域栈，共用同一套张量运行时与 dispatcher。

同一套 API 覆盖十一家后端——CPU、CUDA、ROCm、Vulkan、MPS、MetaX、Iluvatar CoreX，以及以插件接入的 Cambricon MLU、Ascend NPU、MUSA 与 Enflame GCU。

TP 301 不训练 API 熟练度；它要求学生把 Tensor 存储、VJP、拓扑序、卷积与模块系统重新实现一遍，结课时能判断一个设计付出的代价，并把自己的算子接进生产栈。

课程默认 CPU + NumPy，不依赖加速卡。先把语义看清，再看后端替换；这是从“会用框架”走向“能改框架、能接后端”的顺序。

| 阶段 | 入口 | 产出 |
|---|---|---|
| 学 | TP 301 | 一个能训练 CNN 的框架，以及设计说明与测试 |
| 用 | [教程](https://www.tensorplay.cn/zh/guide/tutorials)、[文档](https://www.tensorplay.cn/) | 能读懂 `tensorplay/`、`p10/`、`tpx/` 的对应实现 |
| 贡献 | 算子、后端插件、文档、测试 | 第一个可合并的 PR |
| 构建 | MegaLM、megaTrain、megaRL、megatensors | 训练、推理、后训练与序列化系统 |

仓库在 [GitHub](https://github.com/lexing-2026/TensorPlay)，文档与教程在 [tensorplay.cn](https://www.tensorplay.cn/)，社区在 [Discord](https://discord.gg/u6T5e2kGJm)。

生态分层、贡献路径与品牌语言见 [TensorPlay 生态与课程品牌](course/ecosystem.md)。

## 前置要求

需要：Python 类与继承、矩阵乘法与转置、偏导与链式法则、DAG 与拓扑序。

入学自测：

1. 写出 $y=(x_1+x_2)w$ 对 $x_1,x_2,w$ 的三个偏导。
2. 形状 $(4,1,3)$ 与 $(2,3)$ 能否广播？结果形状是什么？
3. 矩阵乘法 $O(n^3)$ 的复杂度从何而来？

前两题答不出，应先补线性代数与微积分。

## 第一次动手（约 40 分钟）

```bash
cd alpha
xdg-open course/slides/pdf/L01.pdf
```

阅读 L01 讲义，写两个类：`Tensor`（保存 `data`、`grad`、`op`）与 `Operator`（`forward` 记录输出，`backward` 返回局部梯度）。本步骤不要求完成反向传播，只要求能说明一次前向在内存中留下了什么。

课程全貌见[课程总览](course/outline.md)；完整幻灯片见[合订本](course/slides/TP301-slides.pdf)。

## 怎么学

这门课的目标不是把 12 讲看完，而是让你自己搭出一个能训练的小框架。你会不断遇到“这一版还缺什么”，然后只补那一处。卡住很正常，卡住的地方往往就是这一讲真正要讲的东西。

建议每讲这样过：

1. **先花 10–15 分钟翻幻灯片。** 知道这一讲要解决什么问题，不要求记住公式。看不懂的地方先留着。
2. **再读讲义，拿纸手算。** 遇到公式，先算一个标量或 $2\times2$ 的小例子；算不下去，说明前置没补上，回到上一讲，不要硬跳。
3. **打开编辑器，把例子跑一遍。** 先让它报错，再看讲义怎么改。报错信息比结论更能告诉你哪里没懂。
4. **一次只改一个地方。** 改三处再运行，错了你也不知道是哪一处；改一处，对了知道为什么对，错了也知道为什么错。代码不要抄完就算，合上讲义自己写一遍，再对照。
5. **做检查题，再进下一讲。** 答不出不是失败，是告诉你该回看哪一节。先自己想 5 分钟，再看笔记或问人。

课程自定进度，没有截止日期。但只看不写很难真正学会；至少把 L04–L06 的反向引擎和 L09 的优化器亲手跑一遍。

## 课程结构

课程分三部分。自动微分引擎是第一部分的核心，也是后续所有实验的基础。

| 部分 | 讲次 | 内容 |
|---|---|---|
| I. 梯度计算 | L01–L06 | 张量、形状、向量化、计算图、反向引擎、算子与数值稳定 |
| II. 模型训练 | L07–L09 | 层与初始化、损失与训练循环、优化器 |
| III. 系统构建 | L10–L12 | 卷积、模块与序列化、工程化 |

### 12 讲

| 讲 | 主题 | 核心问题 | 产出 |
|---|---|---|---|
| [L01](course/notes/L01.md) | 框架解剖 | 框架由哪些层组成？ | `Tensor`/`Operator` 骨架 |
| [L02](course/notes/L02.md) | 张量与形状 | 形状错误为何难以定位？ | 形状检查与广播 |
| [L03](course/notes/L03.md) | 向量化 | 何时应把循环交给 NumPy？ | 向量化逐元素算子 |
| [L04](course/notes/L04.md) | 计算图与 VJP | 反向传播计算什么？ | 前向记账与局部 VJP |
| [L05](course/notes/L05.md) | 反向引擎设计 | 范围、顺序、种子与生命周期如何确定？ | 自己设计的 `backward` |
| [L06](course/notes/L06.md) | 算子与数值稳定 | softmax 为何要先减最大值？ | 激活、softmax、交叉熵与 gradcheck |
| [L07](course/notes/L07.md) | 层与初始化 | 初始化如何影响训练？ | `Linear`、LayerNorm |
| [L08](course/notes/L08.md) | 损失与训练 | 一次更新包含哪些步骤？ | 训练循环、单 batch 过拟合 |
| [L09](course/notes/L09.md) | 优化器 | 动量与自适应步长解决什么问题？ | SGD、Momentum、Adam |
| [L10](course/notes/L10.md) | 卷积与 im2col | 卷积反向为何仍是卷积？ | 直接卷积与 im2col |
| [L11](course/notes/L11.md) | 模块与序列化 | 参数如何被自动发现并保存？ | 模块树、JSON、钩子 |
| [L12](course/notes/L12.md) | 工程化 | 教学实现与生产实现差在哪里？ | 拆包、测试、profiling |

每讲配一份 PDF 幻灯片（[索引](course/slides/README.md)）。建议顺序：幻灯片 15 分钟，讲义 60–90 分钟，随后动手。

## 实验与总测试

| 实验 | 建议时机 | 内容 |
|---|---|---|
| [Lab 1 自动微分引擎](course/labs/lab01-autograd.md) | L04–L06 | 自己设计反向算法；8 个算子；梯度校验；多输出 |
| [Lab 2 向量化与训练](course/labs/lab02-vectorize.md) | L08–L09 | 可训练的线性模型与加速比测量 |
| [Lab 3 卷积](course/labs/lab03-conv.md) | L10 | im2col 前向/反向与复杂度分析 |
| [Lab 4 模块系统](course/labs/lab04-module.md) | L11–L12 | 可序列化、可测试的包 |
| [总测试](course/final/README.md) | 全部 | 实现给定 CNN 所需模块；多指标评分与训练时间 |

实验从空文件开始，不提供填空模板。每个实验末尾有自评表。

只读讲义不做实验，难以掌握实现细节。至少完成 Lab 1 与 Lab 2。

## 调试顺序

1. 对照本讲“常见错误”，检查实现。
2. 做数值梯度校验：先核对形状，再核对公式，最后检查精度。
3. 将问题缩到最小例子：单算子、`B=1`、固定随机种子。
4. 仍无法定位时，附最小复现代码提交 Issue。

## 学习检查

- 不查资料，说明 VJP 与拓扑序，并指出代码中的对应位置。
- 独立实现一个新算子的前向与反向，并通过 gradcheck。
- 根据形状报错定位到具体算子。
- 在单个 batch 上把损失训练到接近零。
- 解释卷积反向为何需要 col2im 累加。
- 说明 `retain_graph`、`no_grad`、`train/eval` 各自解决的问题。

## 环境

Python ≥ 3.10 与 NumPy。无需 GPU，也无需安装深度学习框架。

```bash
python -c "import numpy; print(numpy.__version__)"
```

图片与图表来源见 [course/assets/README.md](course/assets/README.md)；外部图片均标注作者与许可证。

## 参考实现

课程代码是教学实现。仓库中的 [`tensorplay/`](../tensorplay) 与 [`p10/`](../p10) 是生产实现：

- 自动微分：`tensorplay/autograd/`
- 层与损失：`tensorplay/nn/`
- 优化器：`tensorplay/optim/`
- C++ 内核：`p10/src/`

对照阅读时，重点关注生产实现为批处理、显存、并行、数值稳定与版本兼容增加了哪些约束。

## 常见问题

**需要多少数学？** 偏导、链式法则与矩阵乘法即可；其余内容在讲义中推导。

反馈与勘误：提交 Issue，或发送邮件至 `feedback@tensorplay.org`。
