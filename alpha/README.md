# TensorPlay alpha

**用近 7,000 行 Python，把深度学习框架的每个零件亲手装一遍。**

alpha 是 TensorPlay 的教学原型：不调用任何现成的自动微分、算子库或训练框架，从 `Vector(list)` 的逐元素加法开始，一路写到卷积、归一化、优化器、调试钩子和计算图导出。这里没有 GPU kernel，也不追求吞吐——只追求一件事：`loss.backward()` 里发生的每一步，你都能自己复现，也能讲清为什么。

## 这套代码适合谁

- 想弄清自动微分到底怎么实现，而不只是会写 `.backward()` 的人；
- 正在跟仓库的建造线（[`docs/ebook/OUTLINE.md`](../docs/ebook/OUTLINE.md)），需要一份能逐行对照的 Python 底稿的人；
- 准备进入 [`p10/`](../p10)（C++ 核心与对象模型）之前，希望先用 Python 把框架骨架搭一遍的人。

反过来，如果你要的是能训练、能换后端、能上加速卡的框架，请直接用仓库根目录的 [`tensorplay`](../tensorplay)。alpha 的定位是"看懂"，不是"好用"。

## 五分钟跑通

```bash
cd alpha
pip install numpy                                  # v0.3 的唯一硬依赖

PYTHONPATH=v0.3 python example/moon_classify.py    # 该示例另需 scikit-learn
```

`example/moon_classify.py` 用两个全连接层拟合双月数据，每 100 轮打印一次分类准确率。想先看自动微分本身，跑这段就够了：

```python
from TensorPlay import Tensor

x = Tensor([[1.0, 2.0], [3.0, 4.0]])
y = (x * x).sum(dims=True)
y.backward()
print(x.grad.data)
# [[2. 4.]
#  [6. 8.]]     ← d(x²)/dx = 2x
```

再往上一步，是一个不依赖 scikit-learn 的完整训练循环：

```python
import numpy as np
from TensorPlay import Tensor, Dense, Module, Adam, mse

class MLP(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Dense(2, 16)
        self.fc2 = Dense(16, 2)

    def forward(self, x):
        return self.fc2(self.fc1(x).relu())

np.random.seed(0)
x = Tensor(np.random.randn(64, 2))
y = Tensor(x.data ** 2)            # 目标：学习 y = x²

model = MLP()
opt = Adam(model.params(), lr=1e-2)

for epoch in range(200):
    loss = mse(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 50 == 0 or epoch == 199:
        print(epoch, float(loss.data.mean()))
```

本机实测输出：第 0 轮 `6.62`，第 50 轮 `0.31`，第 100 轮 `0.11`，第 200 轮 `0.043`。

## 三段式演进：三份代码，一条主线

```
v0.1  纯 Python                v0.2  NumPy                 v0.3  拆包
Vector(list)  ──►  ndarray(float32)  ──►  core / operator / layer / …
2,099 行                       2,051 行                    2,786 行，11 个模块
零第三方依赖                    仅 numpy                    仅 numpy
```

三个版本不是"旧代码留档"，而是同一条命题的三次重写：**先让它在纯 Python 里跑通，再让向量化接管计算，最后把结构拆成能维护的工程**。

| | v0.1 | v0.2 | v0.3 |
|---|---|---|---|
| 后端 | 纯 Python，`Vector` 继承 `list` | NumPy，统一 float32 | NumPy，统一 float32 |
| 形态 | 单文件，2,099 行 | 单文件，2,051 行 | 11 个模块，2,786 行 |
| 算子 | 15 个 Operator：四则、exp/log、sum/mean、relu/sigmoid/tanh、Connect/Cut、Dense | 20 个：补上 Neg、MatMul、Reshape、Transpose、Slice、Concatenate、Repeat，Connect/Cut 被 Concatenate/Slice 取代 | 41 个：再加卷积、池化、im2col、BatchNorm/LayerNorm、softmax/gelu/dropout、MSE/CrossEntropy |
| 层与模型 | Dense、Conv2D、Attention、LSTM、RNN、Transformer 都在单文件里 | Dense、Conv2D、LayerNorm，Attention/LSTM/RNN 留作参考实现 | Dense、Conv2D、BatchNorm、LayerNorm、MaxPooling、AveragePooling，另含 Attention/LSTM/RNN |
| 读它的收获 | 自动微分的最小闭环：一次前向如何记账，一次反向如何回传 | 同一套逻辑换成向量化写法后，哪些代码消失了、哪些复杂度出现了 | 工程化：算子注册、模块树、参数遍历、JSON 存取、训练脚手架 |
| 建议用法 | 通读，动手改算子 | 对照 v0.1 看 diff | 日常使用与二次开发 |

> v0.1 / v0.2 是历史快照，只用于对照阅读；实际运行请用 v0.3（详见文末"已知限制"）。

## 一次 `backward()` 到底发生了什么

这是整套代码最值得逐行读的部分，全部逻辑集中在 `v0.3/TensorPlay/core.py` 的 `Tensor` 与 `Operator` 两个类里。反向传播要算的，本质是链式法则的向量形式：

\[
\frac{\partial L}{\partial \mathbf{x}}
=\sum_{\mathbf{y}\in \mathrm{succ}(\mathbf{x})}
\left(\frac{\partial L}{\partial \mathbf{y}}\right)^{\!\top}
\frac{\partial \mathbf{y}}{\partial \mathbf{x}}
\]

代码把它拆成四步：

1. **前向记账。** 每个算子被调用时，保存输入与输出，输出的 `Tensor.op` 指回算子本身；`Operator.rank` 记录它在图中的深度（`core.py:191`）。
2. **收集子图。** `Tensor.backward()` 先把输出梯度置 1，再从输出算子出发做广度优先搜索，收集所有可达算子（`core.py:138`）。用显式队列而不是递归，图再深也不会爆栈。
3. **拓扑排序。** 按 `(rank, 前向注册顺序)` 降序排列（`core.py:167`），保证处理某个算子时，它下游的梯度已经算完——这是整个反向传播唯一真正"必须对"的地方。
4. **逐算子回传。** 每个算子调用 `propagate_grad()` 计算输入梯度，累加到 `Tensor.grad`；同一个张量被多条路径使用时，梯度自然相加。`clean=True` 在反向结束后丢弃计算图，`retain_grad=False` 则及时释放中间梯度。

前向与反向的对称性也在这里：`Add` 的反向是恒等，`Mul` 的反向是"乘另一边"，`Sum` 的反向是 `broadcast`，`Reshape` 的反向是逆向变形——把 `operator.py` 里的 `_forward` / `_backward` 成对读一遍，比看任何推导都直观。

## v0.3 模块地图

| 文件 | 行数 | 职责 | 阅读建议 |
|---|---:|---|---|
| `core.py` | 418 | `Tensor` / `Operator` / `Layer` / `Optimizer` 基类，`no_grad` 上下文 | **先读**，`Tensor.backward()` 是核心 |
| `operator.py` | 1,053 | 全部算子定义与 `Tensor` 方法绑定 | 按 `Add → Mul → Sum → DenseOp → Conv2DOp → Im2col` 顺序读 |
| `layer.py` | 323 | `Dense`、`Conv2D`、`BatchNorm`、`LayerNorm`、池化，附 Attention/LSTM/RNN | 看层如何把算子拼成模块 |
| `module.py` | 223 | `Module` / `Sequential`，参数遍历、JSON 保存与加载 | 看"模块树"和"参数集合"如何自动维护 |
| `optimizer.py` | 156 | SGD、Momentum、Adam、AdamW、Nadam、Lookahead、RMSprop | 每个优化器只有一个 `_step()` |
| `scheduler.py` | 184 | Step/MultiStep/Exponential/Cosine 调度、ReduceLROnPlateau、EarlyStopping | 训练循环的"外部记忆" |
| `data.py` | 86 | `DataLoader`，moons / iris 数据加载 | 批处理、打乱、转换钩子 |
| `func.py` | 80 | mse / sse / nll / cross_entropy，测试用目标函数 | 损失函数如何复用算子 |
| `initializer.py` | 25 | He、Xavier、uniform 初始化 | 半页纸，建议全读 |
| `utils.py` | 186 | accuracy、im2col/col2im、DOT 计算图导出 | 卷积加速与可视化的实现 |
| `__init__.py` | 52 | 对外接口与 `load_operator()` | 看这个包对外承诺了什么 |

依赖关系是单向的：`core ← utils ← operator ← layer ← module`，`optimizer`、`scheduler` 只依赖 `core`，`data` 依赖 `core` 与 `operator`。所以按这个顺序读，不会遇到"这段代码在用还没讲的东西"。

## 三个可以立刻动手的练习

读代码只能到"看懂"，改代码才能到"会造"：

1. **用有限差分校验 `Dense` 的权重梯度。** 手写中心差分 \((f(w+\epsilon)-f(w-\epsilon))/2\epsilon\)，与 `DenseOp` 反向算出的 `w.grad` 对齐到 \(10^{-5}\) 量级。这是检验你"真的理解了 VJP"最快的方式。
2. **加一个新算子。** 例如 softplus：前向 \(\log(1+e^{x})\)，反向 \(\sigma(x)\)。在 `operator.py` 里照着 `Relu` 写一个 `Softplus(Operator)`，定义模块级包装函数，再到 `load_operator()` 里挂成 `Tensor.softplus`。验收标准就是练习 1 的差分校验。
3. **补一个优化器。** 在 `optimizer.py` 里实现 AdaGrad 或 RAdam，只改 `_step()`，然后在上面那段 200 轮训练里换成它，比较收敛曲线。

三个练习分别落在层、算子、优化器这三层。做完之后，`p10/` 里的 C++ 版本读起来会轻很多。

## 与同类教学项目的坐标

alpha 不是凭空长出来的，它站在一条很成熟的"从零造框架"教学传统里。区别只在课程位置：

| 项目 | 教学重心 | 规模量级 | 与 alpha 的关系 |
|---|---|---|---|
| micrograd | 标量级自动微分 + 极小神经网络库，把反向传播讲透 | 百行级 | alpha 把它推进到张量级，并补齐完整的训练脚手架 |
| tinygrad | 小而完整的真实框架，重点在调度与多后端 | 千行级核心 | alpha 不碰后端，只要求每一行都能讲清 |
| 《深度学习入门 2：自制框架》 | step 渐进，从数值微分一路推到 CNN / RNN | 书 + 配套代码 | alpha 用"三版本重写"组织同样的知识，适合先看整体再看细节 |
| d2l.ai | 教材级广度，代码建立在成熟框架之上 | 书 | alpha 不用任何框架，全部手写 |
| CS231n 作业 | 填空式作业，聚焦计算机视觉 | 课程 | alpha 是框架实现课，不是模型应用课 |

（规模为公开资料的量级估计；各项目定位不同，不作优劣比较。）

如果只看一个对照项，建议是 micrograd：它把"反向传播的最小闭环"压缩到极致，而 alpha 的价值在于——同样的闭环，放在一个带卷积、带优化器、带模块树的真实骨架上，会遇到哪些工程问题。

## 已知限制

一份诚实的边界说明，比一堆功能列表更有用：

- **精度与设备**：固定 float32，无混合精度、无 GPU，也没有任何 kernel 级优化。性能不是 alpha 的目标。
- **张量布局**：约定通道在最后的 `(B, H, W, C)`（见 `core.py:46`），与常见的通道优先布局（`B, C, H, W`）相反，读卷积与池化代码时注意。
- **0 维结果**：全轴归约（如 `x.sum()`）会得到 0 维数组，而当前 `to_data` 只接受数组或 Python 数字，因此请用 `dims=True` 保留一个维度——上面示例里的 `.sum(dims=True)` 正是这个原因。
- **历史快照**：v0.1 / v0.2 中部分"张量与标量"的组合尚未打通，只保证张量对张量的基本运算可用；它们用于阅读对照，日常请用 v0.3。
- **示例数据**：`example/KRK_calssify.py` 里的数据路径是作者本机路径，运行前请改成你的路径。
- **未收尾的接口**：`Module.summary()` 与 `higher_grad=True` 的多阶梯度仍在打磨，暂不建议作为稳定 API 依赖。

## 接下来去哪

读完 alpha，建造线会分叉：

- 想继续往"真框架"走：进入 [`p10/`](../p10)，用 C++ 重写同一套对象模型，并接上真实的测试套件；
- 想看清生产实现：直接读 [`tensorplay/`](../tensorplay) 的 `autograd/`、`optim/`、`compiler/`，把 alpha 里的每个类找到它的工业版本；
- 想跟着书本走：章节与 step 划分见 [`docs/ebook/OUTLINE.md`](../docs/ebook/OUTLINE.md)，alpha 是第 8 章"引入段收官"的底稿。

## 许可与反馈

MIT。问题、勘误与练习答案欢迎提 Issue，或邮件 `feedback@tensorplay.org`。
