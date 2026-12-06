# TensorPlay 生态

<p>
  <a href="./ecosystem.md"><strong>EN</strong></a> ·
  <a href="./ecosystem.zh.md"><strong>中文</strong></a>
</p>

TensorPlay 不只是一个库，而是一个开源生态的核心。每个项目负责栈中的一层，并且每一层都复用同一套张量运行时、dispatcher 和 kernel，而不是各自再实现一个引擎。

本文介绍这套栈的分层，以及填充每一层的开源项目。只列可自行部署的组件；软件源、Hub 托管服务和官网等服务端不在讨论范围内。

## 分层总览

| 层 | 组件 | 负责什么 |
| --- | --- | --- |
| **张量与内核核心** | TensorPlay（`p10`、`tensorplay`） | 张量存储与布局、dispatcher、CPU/CUDA/ROCm kernel、设备抽象 |
| **自动微分** | `tpx` | 显式构图与反向执行，与核心解耦 |
| **图编译器** | `stax`、`tp.compile` | 静态图捕获、算子融合、自定义算子的原生 lowering |
| **导出与打包** | `tensorplay.export`、`tensorplay.onnx`、`tensorplay.package` | 计算图导出、ONNX 交换、自包含的 Python 模型归档 |
| **编译后端** | `tensorplay-tensorrt` | 通过 `tp.compile(..., backend="tensorrt")` 下沉到 TensorRT |
| **模型优化** | `tensorplay.ao` | 训练后量化与量化感知训练、原生量化模块、剪枝 |
| **自定义算子** | `tensorplay.library` | 注册算子并附带 fake/meta 与 autograd 公式；可自带 Triton kernel |
| **分布式** | `tensorplay.distributed`、`tprun` | FSDP、张量与流水线并行、device mesh、弹性启动、RPC、分布式 checkpoint |
| **模型与数据 API** | `tensorplay.nn`、`tensorplay.optim`、`tensorplay.utils.data` | 模块、容器、损失、优化器与调度器、`Dataset` / `DataLoader`；LLM 构件、各类注意力、KV cache、自回归生成 |
| **领域栈** | `tensorplay.audio`、`tensorplay.metrics`、`tensorplay.lumen`、`tensorplay.snn`、`tensorplay.quantum` | 音频 I/O 与变换、有状态与函数式指标、可解释性、脉冲神经网络、量子线路模拟 |
| **训练内核** | `megaTrain` | 优化器、FSDP / compile / AMP、梯度累积与裁剪、token 预算打包、checkpoint 与 RNG 恢复、通用 CE/KL 目标 |
| **推理与服务** | `MegaLM` | 连续批处理、分页与前缀 KV cache、量化 KV、多 LoRA、CUDA Graph、OpenAI/Anthropic 兼容接口、多模态输入、结构化输出 |
| **RL 后训练** | `megaRL` | 异步控制面、token 级策略版本、陈旧度预算、增量权重同步、GRPO / PPO / DAPO / DPO 与蒸馏、agentic 与扩散语言模型 RL |
| **Hub 与序列化** | `megatensors`、`.mega` | Hub 仓库客户端、分片流式加载、签名产物、`.mega` checkpoint |
| **可观测性** | `tensorplay-observability`、`tensorplay.profiler` | Prometheus 指标、OTLP 链路、JSON/人类可读日志、训练 tracker；CPU/GPU 轨迹、显存 profiling、Chrome trace 导出 |
| **设备后端** | `tensorplay-npu` / `mlu` / `musa` / `gcu` | 基于 `PrivateUse1` 槽位的树外加速插件；MetaX 与天数智芯 CoreX 另有树内后端 |

## 一套栈，三种负载

训练、推理和后训练是三个独立仓库，但不是三套栈：它们最终都落在同一批 TensorPlay 算子和同一个 autograd 引擎上。

```mermaid
flowchart TB
    hub["megatensors · .mega checkpoint"]
    mt["megaTrain — 训练内核"]
    ml["MegaLM — 推理与服务"]
    mr["megaRL — RL 后训练"]
    obs["tensorplay-observability"]
    core["TensorPlay — p10 · tpx · stax · nn"]
    dev["CUDA · ROCm · MPS · Vulkan · MetaX · CoreX · MLU · NPU · MUSA · GCU"]

    hub --> mt
    mt -->|权重| ml
    ml <-->|rollout / 权重更新| mr
    mt -->|更新步| mr
    ml --> core
    mt --> core
    mr --> core
    ml --> obs
    mr --> obs
    core --> dev
```

由此形成三个特点：

- **共享语义。** megaTrain 训练出的模型交给 MegaLM 推理时，走的是同一批 kernel 和同一套张量布局规则；数值差异来自模型或训练配方，而不是来自第二个引擎。
- **组合而非重复。** megaRL 把 MegaLM 声明为 rollout 后端、把 megaTrain 声明为更新步；它新增的是调度、版本与权重传输，而不是第三个训练循环。
- **硬件是一层，不是一份 fork。** 所有项目通过同一个 dispatcher 面向十一家后端；加速卡以安装包的形式接入，而不是把框架整体 fork 一份。

## 从哪里开始

| 你想做什么 | 从这里开始 |
| --- | --- |
| 用模块、损失和优化器搭建模型 | `tensorplay.nn`、`tensorplay.optim` |
| 按批次加载数据 | `tensorplay.utils.data` |
| 沿显式计算图求梯度 | `tpx`，或在任意张量上调用 `.backward()` |
| 编译计算图并融合算子 | `tp.compile` / Stax |
| 导出 ONNX 或自包含模型归档 | `tensorplay.export`、`tensorplay.onnx`、`tensorplay.package` |
| 多进程 / 多卡训练 | `tensorplay.distributed` + `tprun` |
| 量化或剪枝模型 | `tensorplay.ao` |
| 注册自定义算子或 Triton kernel | `tensorplay.library` |
| 分析一步训练或单个 kernel | `tensorplay.profiler` |
| 加载或发布 checkpoint | `tensorplay.hub.load` / `megatensors` |
| 评估预测结果 | `tensorplay.metrics` |
| 处理音频 | `tensorplay.audio` |
| 解释模型预测 | `tensorplay.lumen` |
| 跑训练或微调循环 | megaTrain |
| 通过 API 提供 LLM 服务 | MegaLM |
| 跑 RL 后训练 | megaRL |
| 接入一块新加速卡 | 一个 `PrivateUse1` 设备插件 |

## 范围与已知缺口

这张表描述的是职责，不是完成度。有些角色目前是有意缺位或仍在路线图上：

- **没有独立的视觉/文本包。** 图像与文本预处理走 `tensorplay.nn`、`tensorplay.utils.data` 与 `tensorplay.metrics`，而不是单独成包。
- **没有端侧运行时。** 部署路径是图导出、ONNX 与 TensorRT 后端。
- **分布式训练广度。** FSDP、张量并行、流水线并行、device mesh、弹性启动与 RPC 原语都已具备，但完整的多维并行训练仍在 megaTrain 中建设。

## 仓库一览

- **[TensorPlay](https://github.com/lexing-2026/TensorPlay)** —— 核心运行时、autograd、编译器、`nn`、优化器、数据加载与领域栈。
- **[MegaLM](https://github.com/ohtensorplay/megalm)** —— LLM 推理与服务引擎。
- **[megaTrain](https://github.com/ohtensorplay/megatrain)** —— 通用训练内核。
- **[megaRL](https://github.com/ohtensorplay/megarl)** —— RL 后训练基础设施。
- **[megatensors](https://github.com/ohtensorplay/megatensors)** —— Hub SDK 与 `.mega` 序列化。
- **[tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)** —— 指标、链路、日志与训练 tracker。
- **[tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt)** —— TensorRT 编译后端。
- **[tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu)** · **[tensorplay-npu](https://github.com/ohtensorplay/tensorplay-npu)** · **[tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa)** · **[tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu)** —— 树外设备后端。

所有项目均以 Apache License 2.0 发布。
