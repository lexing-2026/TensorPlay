# TP 301 · 从零构造深度学习框架

> **Building a Deep Learning Framework from Scratch**
>
> 一门自定节奏的公开课：12 讲、4 个实验、1 个结课项目。不调用任何深度学习库，把自动微分、层、优化器、卷积与模块系统亲手写出来。

## 这是什么

- **一条"造框架"的完整路径**：从张量的形状约定开始，到计算图、VJP、算子反向、训练循环、优化器、卷积，最后拆成可测试、可序列化的包。
- **一套可讲可读的材料**：每讲都有 PDF 幻灯片（`course/slides/pdf/`，LaTeX 源在 `course/slides/beamer/`）与讲义（`course/notes/`），讲义给出推导、接口约定与检查题。
- **不做调包演示**：全程只用 Python 与 NumPy。目标不是"会用框架"，而是"能解释框架里每一行为什么存在"。

**不适合谁**：想快速学会调库做模型的人（去看[产品教程](https://www.tensorplay.cn/guide/tutorials)）；想学 GPU 内核的人（去 [`p10/`](../p10)）。这门课不涉及并行、显存管理与编译器后端。

## 学习路径

```
L01 框架解剖        L02 张量与形状      L03 向量化
L04 计算图与 VJP    L05 反向图算法      L06 算子与数值稳定
L07 层与初始化      L08 损失与训练      L09 优化器
L10 卷积与 im2col   L11 模块化与序列化  L12 工程化与走向生产
```

配套实验与讲次的对应：

| 实验 | 覆盖讲次 | 产出 |
|---|---|---|
| [Lab 1](course/labs/lab01-autograd.md) | L04–L06 | 可反向的算子集 + 梯度校验 + 子图反向 |
| [Lab 2](course/labs/lab02-vectorize.md) | L02–L03、L08–L09 | 向量化引擎 + 批处理 + 加速比测量 |
| [Lab 3](course/labs/lab03-conv.md) | L10 | im2col 卷积前向/反向 + 复杂度分析 |
| [Lab 4](course/labs/lab04-module.md) | L11–L12 | 模块树、JSON 序列化、钩子、测试 |
| [结课项目](course/capstone.md) | 全部 | 三轨任选：引擎 / 卷积性能 / 可复现实验 |

三种节奏，按你的时间选：

- **系统学**：每周 2 讲 + 1 个实验，6–8 周完成；适合想一次走通的人。
- **每周一讲**：12 周，每讲配讲义与检查题，实验按讲次穿插。
- **只读讲义**：先读 `notes/` 建立整体图景，再挑感兴趣的实验动手；不建议完全不动手。

## 怎么开始

不需要安装任何框架，只要 Python ≥ 3.10 与 NumPy。

```bash
cd alpha

# 看课程总览
cat course/outline.md

# 幻灯片：直接打开 PDF（合订本 130 页）
xdg-open course/slides/TP301-slides.pdf

# 改幻灯片：LaTeX 源在 beamer/，需要 TeX Live
cd course/slides/beamer && latexmk -xelatex L04.tex
```

课程不提供"填空式"起始代码：每个实验都从一份空文件开始，按讲义里的接口约定实现。这样你写出来的每个类都属于自己，而不是在别人的骨架上改参数。

## 讲义与幻灯片的组织

| 目录 | 内容 | 用法 |
|---|---|---|
| `course/slides/pdf/LNN.pdf` | 每讲 10–12 页幻灯片，16:9 | 直接放映，或打印自学 |
| `course/notes/LNN.md` | 讲义：问题 → 推导 → 接口约定 → 常见误区 → 检查题 | 课前预习、课后复盘 |
| `course/labs/` | 实验说明、验收标准、自评表 | 动手 |
| `course/capstone.md` | 结课项目：三条轨道、里程碑、报告规范 | 收尾 |

幻灯片只放"讲什么"，推导与细节在讲义里；两者不重复堆内容。检查题不给答案，做完实验后回头验证。

## 与生产代码的关系

课程里的实现是教学版；仓库根目录的 [`tensorplay/`](../tensorplay) 与 [`p10/`](../p10) 是生产实现。每讲末尾的"生产对照"给出对应位置：

- 自动微分：`tensorplay/autograd/`（算子协议、计算图、`no_grad`）
- 层与损失：`tensorplay/nn/`
- 优化器：`tensorplay/optim/`
- C++ 内核：`p10/src/`

对照时只问一个问题：**生产版多解决了什么约束**——批处理、显存、并行、数值稳定、版本兼容。想清楚这一点，结课项目就有了方向。

## 目录

```
alpha/
├── README.md           # 本文件：课程主页
├── course/
│   ├── outline.md      # 12 讲总览与学习路线
│   ├── notes/          # 讲义 L01–L12
│   ├── slides/         # 幻灯片 L01–L12（PDF + LaTeX 源）
│   ├── labs/           # 实验 1–4
│   └── capstone.md     # 结课项目
└── 深度学习入门2自制框架.pdf   # 外部参考书（非课程材料）
```

## 许可与反馈

MIT。勘误、讲义建议、实验问题请提 Issue，或邮件 `feedback@tensorplay.org`。
