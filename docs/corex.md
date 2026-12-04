<h1 align="center">天数智芯 Iluvatar (CoreX) backend</h1>

**天数智芯 Iluvatar GPU backend for [TensorPlay]** — the CUDA device backend
compiled for Iluvatar MR-V100 cards through the CoreX SDK.

```python
import tensorplay as tp

x = tp.randn(256, 256, device="cuda")   # a CoreX build speaks the CUDA spelling
y = (x @ x).relu()
s = tp.softmax(x, dim=-1)
print(float(y.sum()), float(s.sum()))
```

---

## What this is

TensorPlay's GPU backend is written once, against the CUDA surface.  CoreX
ships a CUDA-shaped runtime and a device compiler, so the same sources target
it.  In a `-DUSE_COREX` build:

- device kernels are the **CUDA backend sources** compiled by the SDK's
  `clang++` with `-x ivcore --cuda-gpu-arch=ivcore11`;
- runtime, BLAS, DNN, random, FFT, solver, sparse and collective calls go
  through the **CUDA-named headers and libraries** (`cuda_runtime.h`,
  `cublas*.h`, `cudnn.h`, `nccl.h`, ...) to the `ix*` implementations;
- the device is spelled `"cuda"` and reached through `tensorplay.cuda`;
- sources that need NVIDIA-only instructions are excluded (see below) and
  their operators take the generic paths;
- the profiler records kernels, copies and fills through `libcupti.so.10.2`.

Keeping the existing kernels is what makes the performance target
meaningful: the elementwise, reduction, GEMM and convolution paths keep their
CUDA tuning instead of being rewritten against a vendor library that covers a
fraction of the operators.

## The device and the toolchain

A representative part reports:

| property | value |
| --- | --- |
| name | `Iluvatar MR-V100` |
| compute capability | 7.1 |
| warp (wave) width | **64** |
| multiprocessors | 16 |
| SDK | CoreX 5.0.0 |
| device language | `ivcore11` (`clang++ 22`) |
| `CUDA_VERSION` in the headers | `10020` |
| `__CUDA_ARCH__` in the device pass | below `600` |

Two consequences drive the compatibility layer:

1. the warp is **64 lanes**, not 32, so every hard-coded 32 in a shuffle or
   broadcast mask has to follow the hardware width;
2. the device compiler reports the low-architecture range, and its assembler
   does not place the native 64-bit atomics or the streaming cache-hint
   intrinsics.  Those paths therefore take the same fallbacks the vendor's own
   CUDA-compatibility headers use.

### Warp width

`p10/include/Macros.h` defines `TP_WARP_SIZE` (the build sets it to 64) and
`TP_WARP_MASK` (a 64-bit all-ones mask).  The reduction engine, softmax, the
determinant kernel, the radix scan and the argument reducers read those
instead of a literal 32.  A 64-lane `__shfl_*_sync` needs the 64-bit mask and
the matching width argument; a 32-bit mask would silently drop the upper half.

### Streaming cache hints

The elementwise stream marks its stores evict-first through `__ldcs`/`__stcs`.
The Iluvatar assembler rejects the inline-asm address constraint those
intrinsics lower to for the vector words the kernels move.  The
`tp_ldcs`/`tp_stcs` wrappers in `p10/src/backend/cuda/StreamingAccess.cuh`
therefore take a plain access on this backend: every value is kept, only the
cache hint is dropped.  The hint is advisory, so results are unchanged.

### 64-bit atomics

The ISA provides 32-bit atomics only; the native 64-bit compare-and-swap,
exchange, add and min/max either fail to place or crash the instruction
selector.  `p10/include/Atomic.cuh` carries the fallbacks:

- `tp_atomic_cas64` protects a 64-bit read-modify-write with a device mutex
  acquired through the 32-bit `atomicExch`.  `AtomicFPOp<double>` and the
  size-8 integer implementation route through it.
- `tp_atomic_add64` updates the low and high 32-bit halves with 32-bit adds
  and folds the low-half carry into the high half.  A sum of two such adds is
  order independent, so the carried total is exact.  Counters, slot cursors
  and the histogram publishers use it.
- `tp_atomic_max64`/`tp_atomic_min64` run a compare-and-swap loop over
  `tp_atomic_cas64`, preserving the unsigned bit ordering used for sparse
  coordinate maxima and first-match searches.
- shared-memory radix histograms count through a 32-bit view of the low half;
  the high half stays zero because the shared storage is zero-initialized.

Double-precision accumulation is correct but serialized by the device mutex;
integer counters and slot cursors use the lock-free two-word add.  This is the
cost the ISA imposes, and the reason double scatter paths are not the
fastest lane on this part.

### Everything else

- **CUB** ships with the SDK and is already specialized for `__ILUVATAR__`
  with vendor intrinsics, so the block scans and reductions compile and run.
- **Driver entry points**: the SDK exposes the first-generation
  `cudaGetDriverEntryPoint(name, &symbol, flags)`; `DriverApi.h` selects it
  under `USE_COREX` together with the MACA lane.
- **cuDNN**: the SDK ships a v7-compatible `cudnn.h` and `libcudnn.so.7`.
  The graph-plan frontend is never assumed (`TP_HAS_CUDNN_FRONTEND` stays
  off), so the descriptor path registers.
- **CUPTI**: the runtime is loaded dynamically from `libcupti.so.10.2`; that
  soname is probed first.
- **Excluded sources**: the quantized GEMM and grouped GEMM kernels carry
  inline tensor-core PTX (`mma.sync`, `lop3`, `cp.async`), and the flash and
  wide-tiled attention schedules draw on the same surface.  They are removed
  from a CoreX build and their operators take the generic fallbacks, the same
  envelope the MACA lane uses.  `GroupedGemmFallback` and `SdpaComposed` keep
  the reachable entry points.

## Requirements

- an Iluvatar MR-V100 (or BI-V150) card with the driver loaded (`ixsmi` works)
- CoreX SDK 5.0.0 at `/usr/local/corex` (or set `COREX_PATH`)
- CMake >= 3.18 and a C++20 host compiler

```bash
export COREX_PATH=/usr/local/corex      # SDK root (default; override if relocated)
# export TP_COREX_DEVICE_ARCH=ivcore11  # device ISA (default)
```

The runtime libraries live in `lib64`; a hand-run binary needs that directory
on the loader path:

```bash
export LD_LIBRARY_PATH=$COREX_PATH/lib64:$LD_LIBRARY_PATH
```

## Building

```bash
cmake -S . -B build-corex -G Ninja \
  -DUSE_COREX=ON -DUSE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
ninja -C build-corex -j 6 p10
ninja -C build-corex -j 6 _C
```

`USE_COREX` is mutually exclusive with `USE_CUDA`, `USE_ROCM` and `USE_METAX`.
A CoreX build keeps the CUDA code paths (`USE_CUDA` and `TP_CUDA_ENABLED` are
on for the sources), turns the CUDA language off, and routes every `.cu`
through `tp_corex_compile_object` (`cmake/LoadCOREX.cmake`).  The
host-compiled translation units of the backend build with the normal C++
compiler against the same SDK headers.

The runtime-compilation pair (`JitUtils.cpp`, `Jiterator.cpp`) is host-side
code whose headers reach the device vector types, so both go through the
CoreX driver in **host mode** (no device architecture, no device-language
macro) with a narrower include set.

Device translation units hold several GB while the compiler optimizes the
elementwise fan-out.  They share one Ninja pool sized from physical memory
(`TP_COREX_MB_PER_JOB`, default 6000); override the pool with
`TP_COREX_JOBS=<n>`.  Keep the job count low on a shared machine.

## Distributed

The collectives need no separate backend: the SDK ships its collective library
under the CUDA spelling, so a `ProcessGroupNCCL` created by this build talks to
the device fabric through the same `nccl.h` surface.  The header the SDK
provides forward-declares the CUDA entry points and maps them onto the vendor
implementation, which is why `NCCLContext.cpp` compiles unchanged; only the
library search path changes.

```bash
export LD_LIBRARY_PATH=$COREX_PATH/lib64:$LD_LIBRARY_PATH
```

Available backends in a CoreX build:

| backend | transport | notes |
| --- | --- | --- |
| `nccl` | device fabric (vendor collective library) | the only device backend; all-reduce, broadcast, all-gather, reduce-scatter, all-to-all |
| `gloo` | TCP / shared memory | CPU tensors and host-side rendezvous |
| `mpi` | MPI | when the build finds MPI |

The RPC layer (tensorpipe) stays off, the same envelope the MACA lane uses, so
`tp.distributed.rpc` is not part of a CoreX build.

A single-rank device group still exercises the whole path — unique-id
exchange, communicator creation, stream association and every collective
entry point — so it is the check a one-card host can run:

```python
import tensorplay as tp

tp.distributed.init_process_group(
    backend="nccl", init_method="file:///tmp/corex-store", world_size=1, rank=0
)
x = tp.ones(8, 8, device="cuda")
tp.distributed.all_reduce(x, op=tp.distributed.ReduceOp.SUM)
tp.distributed.destroy_process_group()
```

`benchmark/validate_corex_distributed.py` runs both groups: a multi-process
`gloo` group over a TCP store, and the single-rank `nccl` group above.  The
multi-process `gloo` case covers rendezvous, the store and the dispatch on
more than one participant, which a single card cannot do for `nccl`.

## Validating

The numerical acceptance script compares device results against a CPU
float64 reference:

```bash
python3 benchmark/validate_corex_backend.py
python3 benchmark/validate_corex_backend.py --device cuda
```

It covers forward consistency across fp32/fp16/bf16 and the integer path,
conv2d/conv3d, the fused attention kernel against composed math, backward
gradients against a finite-difference reference, and the quantized fallback.
The exit status is non-zero when any case exceeds its tolerance.

Collective acceptance is separate, because a forward/backward run says nothing
about whether a process group actually enqueues its reductions:

```bash
python3 benchmark/validate_corex_distributed.py
python3 benchmark/validate_corex_distributed.py --gloo-world-size 3 --skip-nccl
```