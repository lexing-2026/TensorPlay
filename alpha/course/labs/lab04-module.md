# Lab 4 · 模块系统与工程化

> 覆盖 L11–L12　预计 8–10 小时　前置：Lab 2

## 目标

把散落的层与优化器收进一棵模块树：参数自动注册、按名字遍历、JSON 序列化逐位还原、钩子可插拔。最后按依赖方向拆包，并让测试成为可信度的来源。

## 接口约定

```python
class Module:
    _modules: dict[str, "Module"]
    _params: dict[str, Tensor]

    def __setattr__(self, name, value): ...     # 自动注册
    def named_params(self, prefix="") -> Iterator[tuple[str, Tensor]]: ...
    def params(self) -> list[Tensor]: ...       # 按 id 去重
    def save(self, path): ...
    def load(self, path): ...
    def train(self, mode=True) / eval(self): ...
    def register_forward_hook(self, fn) -> int: ...
    def remove(self, handle: int): ...
```

## 任务

### 1. 模块树

- 用 `__setattr__` 自动注册 `Module` 与层；
- `named_params` 递归，输出 `encoder.fc1.w` 这样的路径；
- `params()` 按 `id()` 去重，构造共享权重的测试：两个模块引用同一张量，`len(params())` 只增加 1；
- 测试"用普通 list 装层"会丢失参数，并把这条写成回归测试。

### 2. 序列化

- 存 `{version, tensors: {name: {shape, dtype, data}}}`；
- 加载时校验名字、形状、dtype；缺键与多键都要给出明确错误；
- 写入 100 个随机 float32 值，读回后 `np.array_equal` 必须为真（不是 `allclose`）；
- 加一个"旧版本缺字段"的兼容测试，说明你的迁移策略。

### 3. 钩子

实现前向 pre/post、反向三种钩子：

- 注册返回句柄，注销后不再触发；
- 用钩子统计每层激活的均值/方差与梯度范数，输出一张表；
- 用钩子做一次梯度裁剪，验证裁剪后梯度范数不超过阈值；
- 说明钩子里长期持有张量为什么会阻止图释放。

### 4. 模式与随机性

- `train()/eval()` 递归传播；
- 实现 `Dropout`：训练时按概率置零并缩放 $1/(1-p)$，推理时恒等；
- 测试：同一输入在两种模式下输出不同，`eval` 下两次调用完全一致。

### 5. 拆包与测试

- 按 `core / ops / nn / optim` 拆目录，依赖只能向下；
- 从一个空目录复制包后 `import` 成功；
- 测试 ≥ 15 个，分四层（单元、性质、集成、回归），含至少 3 个失败路径；
- 集成测试：加载保存的模型后，单 batch 损失与保存前一致（`<1e-6`）。

### 6. 设计备忘（1 页）

回答三个问题：为什么这样分层？共享参数为什么必须去重？钩子与 `retain_graph` 的交互是什么？

## 验收

- 参数去重测试通过；
- JSON 往返逐位一致；
- 钩子计数与注销行为正确；
- `eval` 下随机层不生效、结果可复现；
- 拆包后可从空目录导入，测试全绿；
- 设计备忘能解释取舍而不是复述代码。

## 自评表

| 项 | 能做到 | 还不能 |
|---|---|---|
| 解释 `__setattr__` 注册的边界 | | |
| 设计去重键并证明正确 | | |
| 说明 float32 JSON 往返为何精确 | | |
| 用钩子定位梯度异常 | | |
| 解释依赖成环的后果 | | |

## 常见错误

- 只注册直接子模块，漏掉嵌套；
- 去重比较值而不是 `id`；
- 保存时丢 dtype/形状；
- 钩子里修改张量，破坏前向保存值；
- `eval()` 只改顶层；
- 包内相对导入写成绝对路径。

## 延伸

- 给 `Module` 加 `state_dict()` / `load_state_dict()`，支持部分加载与形状校验；
- 写一个"参数版本号"机制，拒绝加载结构不匹配的权重。
