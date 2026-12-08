# Lab 3 · 卷积与 im2col

> 覆盖 L10　预计 10–12 小时　前置：Lab 1–2、矩阵乘

## 目标

实现 `(B,H,W,C)` 布局的二维卷积：先写七重循环的正确版本，再用 im2col + 矩阵乘替换它，证明两者数值等价，并给出时间与内存的取舍。

## 接口约定

```python
def conv_out_size(size, k, stride=1, pad=0):
    return (size + 2 * pad - k) // stride + 1

class Conv2D(Operator):
    # x:(B,H,W,Ci), w:(Co,Kh,Kw,Ci), b:(Co,)
    def forward(self, x, w, b): ...    # 返回 (B,Oh,Ow,Co)
    def backward(self, grad): ...      # 返回 [gx, gw, gb]
```

## 任务

### 1. 输出尺寸与边界

- 实现 `conv_out_size`，覆盖 `s=1/2`、`p=0/1/2`、奇偶核；
- 写测试：输入小于核、padding 后刚好整除、stride 不整除；
- 用 3 个手算案例验证。

### 2. 直接实现

七重循环版本（B、Oh、Ow、Co、Ci、Kh、Kw）：

- 只允许 `numpy` 索引，不调用任何卷积库；
- 输出与手算一致；
- 记录单次前向耗时，作为基准。

### 3. im2col

- `im2col(x, k, s, p) -> (B*Oh*Ow, Ci*Kh*Kw)`；
- 用 `x @ w.reshape(Co, -1).T + b` 完成前向；
- 与直接实现逐元素一致（`<1e-6`）；
- 测试 `stride=2` 与 `padding=1` 的索引正确性。

### 4. 反向

- $\bar W_{col}=\bar Y_{col}^{\top}X_{col}$；
- $\bar X_{col}=\bar Y_{col}W_{col}$，再用 `col2im` **累加**回原图；
- $\bar b=\sum_{b,o_h,o_w}\bar Y$；
- 对 `x` 与 `w` 分别做中心差分校验（随机 3 组形状，相对误差 `<1e-5`）；
- 写一个"赋值代替累加"的错误版本，用测试证明它梯度偏小——这是本实验最重要的一条反例。

### 5. 性能与内存

测三组：直接实现、im2col、im2col + 预分配缓冲；固定 `B=8, 32×32×3, 16 核 3×3`。

报告：

- 墙钟中位数（warmup 3、repeat 5）；
- `X_col` 的内存占用与放大倍数；
- 解释 im2col 为什么常数因子更小，但没有改变渐进复杂度。

## 验收

- 形状/边界测试全绿；
- 直接实现与 im2col 前向、反向数值一致；
- 梯度校验通过（x 与 w）；
- `col2im` 反例测试能稳定失败；
- 基准表与内存分析可由脚本复现。

## 自评表

| 项 | 能做到 | 还不能 |
|---|---|---|
| 手算任意参数下的输出尺寸 | | |
| 画出 im2col 的行列对应 | | |
| 推导 $\bar W$ 与 $\bar X$ | | |
| 解释 col2im 为什么必须累加 | | |
| 说明 im2col 的内存代价 | | |

## 常见错误

- 把互相关写成数学卷积，反向核翻转不一致；
- `col2im` 用切片赋值，重叠区互相覆盖；
- 反向忘记裁掉 padding；
- stride 在 im2col 与 col2im 中不一致；
- 通道顺序按 `(B,C,H,W)` 写，与约定不符。

## 延伸

- 实现 `MaxPool` 的前向与"梯度只回传最大值位置"的反向；
- 用 1×1 卷积做通道变换，验证它等价于逐像素线性层。
