# Lab 2 · 向量化、训练循环与优化器

> 覆盖 L02–L03、L08–L09　预计 8–10 小时　前置：Lab 1

## 目标

把 Lab 1 的引擎接到批量数据上：实现线性层、损失、SGD/Adam，训一个小任务到 100% 准确率；再用可复现的测量回答"批处理到底快在哪"。

## 接口约定

```python
class Linear(Operator):
    # W: (out, in), b: (out,)，输入 (B, in)
    def forward(self, x): ...
    def backward(self, grad): ...      # 返回 [gx, gw, gb]

class MSE(Operator):
    def forward(self, y, t): ...       # 输出形状 (1,)

class SGD:  def __init__(self, params, lr): ...; def step(self): ...
class Adam: ...                        # 含偏差修正
```

## 任务

### 1. 批量前向与反向

- `Y = XW^{\top}+b`，`X:(B,in)`；
- 手写反向：$\bar X=\bar YW$、$\bar W=\bar Y^{\top}X$、$\bar b=\sum_i\bar Y_i$；
- 与"逐样本循环"在固定输入上数值一致（float64 `<1e-6`，float32 `<1e-3`）；
- 形状错误信息带两个形状与建议。

### 2. 训练循环

实现四行循环：`forward → loss → zero_grad → backward → step`。要求：

- 在双团二维数据上（两类各 20 点，固定种子）训练到 100% 准确率；
- 用 3 个种子验证稳定；
- 写一个"单 batch 过拟合"测试：固定 8 个样本，损失降到 `<1e-4`；
- 验证"先 step 后 zero"会得到错误轨迹（固定种子对比两次训练）。

### 3. 优化器

- SGD、Momentum（EMA 或累加形式，注明选哪种）；
- Adam：一阶/二阶矩 + 偏差修正，`t` 每步递增；
- 三者同一初始化、同一数据、同一种子，记录达到 100% 所需的 epoch。

### 4. 批处理基准

固定 epoch 数或固定收敛判据，测四组：

| 组 | 实现 | 更新语义 |
|---|---|---|
| A | 纯 Python 逐样本 | SGD |
| B | NumPy 逐样本 | SGD（与 A 同算法） |
| C | NumPy batch=8 | mini-batch |
| D | NumPy batch=40 | 全批 |

先 warmup 3 次，重复 5 次取中位数；报告墙钟、epoch-to-100%、加速比口径。解释 B 可能比 A 慢的原因。

## 验收

- 前向/反向与逐样本实现数值一致；
- 3 个种子均到 100%；
- 单 batch 损失 `<1e-4`；
- 基准表可由 `bench/run.py` 重新生成；
- 报告含 A–D 数据与"向量化不等于一定快"的解释。

## 自评表

| 项 | 能做到 | 还不能 |
|---|---|---|
| 推导线性层三个梯度 | | |
| 解释 `zero_grad` 的位置 | | |
| 解释 batch=1 时 NumPy 为何可能更慢 | | |
| 设计单 batch 过拟合判据 | | |
| 说明不同 batch 的更新语义差异 | | |

## 常见错误

- `np.array(list)` 默认 float64；
- 反向里对 batch 维忘了求和；
- 比较 A/B 时初始化或数据顺序不同；
- 用"loss 更低"证明全批更快（算法不同）；
- 只在 `B=1` 上测试。

## 延伸

- 梯度累积：`batch=8` 累积 5 次再 `step`，与 `batch=40` 对比；
- 学习率扫描：记录发散阈值，解释与条件数的关系。
