# The TensorPlay Ecosystem

<p>
  <a href="./ecosystem.md"><strong>EN</strong></a> ·
  <a href="./ecosystem.zh.md"><strong>中文</strong></a>
</p>

TensorPlay is the core of an open-source ecosystem rather than a single library. Each project owns one layer of the stack, and every layer reuses the same tensor runtime, dispatcher and kernels instead of shipping its own engine.

This page describes the layers of that stack and the open-source project that fills each one. Only self-hostable components are listed; hosted services such as the package index, the hub service and the website are out of scope.

## Layers at a glance

| Layer | Components | Responsibility |
| --- | --- | --- |
| **Tensor & kernel core** | TensorPlay (`p10`, `tensorplay`) | tensor storage and layout, dispatcher, CPU/CUDA/ROCm kernels, device abstraction |
| **Autograd** | `tpx` | explicit computation-graph construction and backward execution, decoupled from the core |
| **Graph compiler** | `stax`, `tp.compile` | static graph capture, operator fusion, native lowering of custom ops |
| **Export & packaging** | `tensorplay.export`, `tensorplay.onnx`, `tensorplay.package` | graph export, ONNX interchange, self-contained Python model archives |
| **Compiler backends** | `tensorplay-tensorrt` | TensorRT lowering through `tp.compile(..., backend="tensorrt")` |
| **Model optimization** | `tensorplay.ao` | post-training and quantization-aware quantization, native quantized modules, pruning |
| **Custom operators** | `tensorplay.library` | op registration with fake/meta and autograd formulas; bring-your-own Triton kernels |
| **Distributed** | `tensorplay.distributed`, `tprun` | FSDP, tensor and pipeline parallel, device mesh, elastic launch, RPC, distributed checkpoint |
| **Model & data API** | `tensorplay.nn`, `tensorplay.optim`, `tensorplay.utils.data` | modules, containers, losses, optimizers and schedulers, `Dataset` / `DataLoader`; LLM blocks, attention variants, KV caches, autoregressive generation |
| **Domain stacks** | `tensorplay.audio`, `tensorplay.metrics`, `tensorplay.lumen`, `tensorplay.snn`, `tensorplay.quantum` | audio I/O and transforms, stateful and functional metrics, interpretability, spiking neural networks, quantum circuit simulation |
| **Training core** | `megaTrain` | optimizers, FSDP / compile / AMP, gradient accumulation and clipping, token-budget packing, checkpoint and RNG restore, generic CE/KL objectives |
| **Inference & serving** | `MegaLM` | continuous batching, paged and prefix KV cache, quantized KV, multi-LoRA, CUDA Graph, OpenAI/Anthropic-compatible APIs, multimodal input, structured output |
| **RL post-training** | `megaRL` | asynchronous control plane, token-level policy versioning, staleness budget, delta weight sync, GRPO / PPO / DAPO / DPO and distillation, agentic and diffusion-LM RL |
| **Hub & serialization** | `megatensors`, `.mega` | hub repository client, streaming shard loading, signed artifacts, `.mega` checkpoints |
| **Observability** | `tensorplay-observability`, `tensorplay.profiler` | Prometheus metrics, OTLP traces, JSON/human logs, training trackers; CPU/GPU traces, memory profiling, Chrome trace export |
| **Device backends** | `tensorplay-npu` / `mlu` / `musa` / `gcu` | out-of-tree accelerator plugins built on the `PrivateUse1` slot; MetaX and Iluvatar CoreX additionally ship in-tree |

## One stack, three workloads

The training, inference and post-training layers are separate projects, but not separate stacks: they all land on the same TensorPlay operators and the same autograd engine.

```mermaid
flowchart TB
    hub["megatensors · .mega checkpoints"]
    mt["megaTrain — training core"]
    ml["MegaLM — inference & serving"]
    mr["megaRL — RL post-training"]
    obs["tensorplay-observability"]
    core["TensorPlay — p10 · tpx · stax · nn"]
    dev["CUDA · ROCm · MPS · Vulkan · MetaX · CoreX · MLU · NPU · MUSA · GCU"]

    hub --> mt
    mt -->|weights| ml
    ml <-->|rollouts / weight updates| mr
    mt -->|update step| mr
    ml --> core
    mt --> core
    mr --> core
    ml --> obs
    mr --> obs
    core --> dev
```

Three consequences shape the ecosystem:

- **Shared semantics.** A model trained by megaTrain and served by MegaLM runs through the same kernels and the same tensor layout rules, so numeric differences come from the model or the recipe, not from a second engine.
- **Composition instead of duplication.** megaRL declares MegaLM as its rollout backend and megaTrain as its update step; it adds scheduling, versioning and weight transport rather than a third training loop.
- **Hardware is a layer, not a fork.** All projects target the same eleven backend families through one dispatcher; accelerator plugins are installed as packages, not vendored forks.

## Find your entry point

| If you want to… | Start with |
| --- | --- |
| Build a model from modules, losses and optimizers | `tensorplay.nn`, `tensorplay.optim` |
| Load data in batches | `tensorplay.utils.data` |
| Take gradients through an explicit graph | `tpx`, or `.backward()` on any tensor |
| Compile a graph and fuse operators | `tp.compile` / Stax |
| Export a graph to ONNX or a self-contained archive | `tensorplay.export`, `tensorplay.onnx`, `tensorplay.package` |
| Run multi-process or multi-GPU training | `tensorplay.distributed` + `tprun` |
| Quantize or prune a model | `tensorplay.ao` |
| Register a custom operator or Triton kernel | `tensorplay.library` |
| Profile a step or a kernel | `tensorplay.profiler` |
| Load or publish checkpoints | `tensorplay.hub.load` / `megatensors` |
| Evaluate predictions | `tensorplay.metrics` |
| Process audio | `tensorplay.audio` |
| Explain a model's prediction | `tensorplay.lumen` |
| Run a training or fine-tuning loop | megaTrain |
| Serve an LLM behind an API | MegaLM |
| Run RL post-training | megaRL |
| Add a new accelerator | a `PrivateUse1` device plugin |

## Scope and known gaps

This map describes responsibilities, not completeness. A few roles are still missing on purpose or on the roadmap:

- **No separate vision or text package.** Image and text preprocessing goes through `tensorplay.nn`, `tensorplay.utils.data` and `tensorplay.metrics` rather than dedicated packages.
- **No edge/mobile runtime.** Deployment goes through graph export, ONNX and the TensorRT backend.
- **Distributed training breadth.** FSDP, tensor parallel, pipeline parallel, device mesh, elastic launch and RPC primitives exist, but full multi-dimensional parallel training is still being built in megaTrain.

## Repositories

- **[TensorPlay](https://github.com/lexing-2026/TensorPlay)** — core runtime, autograd, compiler, `nn`, optimizers, data loading and domain stacks.
- **[MegaLM](https://github.com/ohtensorplay/megalm)** — LLM inference and serving engine.
- **[megaTrain](https://github.com/ohtensorplay/megatrain)** — general training core.
- **[megaRL](https://github.com/ohtensorplay/megarl)** — RL post-training infrastructure.
- **[megatensors](https://github.com/ohtensorplay/megatensors)** — hub SDK and `.mega` serialization.
- **[tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)** — metrics, traces, logs and training trackers.
- **[tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt)** — TensorRT compiler backend.
- **[tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu)** · **[tensorplay-npu](https://github.com/ohtensorplay/tensorplay-npu)** · **[tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa)** · **[tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu)** — out-of-tree device backends.

All projects are released under the Apache License 2.0.
