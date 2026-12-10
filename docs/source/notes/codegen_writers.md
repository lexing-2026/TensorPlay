(codegen-writers)=
# Choosing the device kernel writer

A compile splits a model into regions and hands each region to a *writer*: the
part of the compiler that turns the region into a kernel and an argument list
for it. The host side of the generated program — allocations, empty tensors,
the call sequence — is written the same way whatever the writer is. Only the
device source differs, which is why a second writer is a peer of the first
rather than a separate compile path.

## Naming a writer

The writer is a setting, not a branch inside every method that emits a kernel:

```python
import tensorplay as tp
from tensorplay.compiler.backends.stax import config

with config.patch({"cuda_backend": "tilelang"}):
    compiled = tp.compile(model, dynamic=False)
    got = compiled(x)          # the call has to be inside the patch
```

or for a whole process, `TP_CUDA_BACKEND=tilelang`. The default is `triton`.
A name that selects no writer is refused where the setting is read, so the
failure names the setting instead of leaving the default in place.

`stax` decides what to write the first time a compiled program is called, not
at `tp.compile`, so a patch that only wraps the compile is already over when
the writer is chosen. Put the call inside the patch, or use the environment
variable.

The two writers available out of the box:

| Name | Writes |
| --- | --- |
| `triton` | thread-level kernels, plus the template layer for products, reductions, scans and sorts |
| `tilelang` | tile-level kernels for elementwise groups, falling back to `triton` for everything else |

Both publish their name on the compiled program, so a profile or a cached
artifact says which one produced it.

## What the TileLang writer writes

A region it accepts becomes one kernel over its flat index space: the grid
covers the region's elements in blocks, each block is filled by a `T.Parallel`
loop, and the index that loop counts with is decomposed back into the region's
dimensions. Nothing about thread placement is written down — the language
chooses it per target, which is the reason to use it where the target is not a
graphics processor.

```python
@tilelang.jit(target="cuda")
def _kernel():
    @T.prim_func
    def main(in_ptr0: T.Tensor((64, 128), "float32"),
             out_ptr0: T.Tensor((64, 128), "float32")):
        with T.Kernel(8, threads=256) as bx:
            for i in T.Parallel(1024):
                xindex = bx * 1024 + i
                tmp0 = in_ptr0[(xindex // 128), (xindex % 128)]
                out_ptr0[(xindex // 128), (xindex % 128)] = T.exp(tmp0)
```

Settings, all read per compile:

- `TP_TILELANG_BLOCK` (1024) — elements one launch covers;
- `TP_TILELANG_THREADS` (256) — threads that launch is asked for;
- `TP_TILELANG_TARGET` — write for this target instead of the one the device
  maps to (`cuda`, `hip`, `npu`);
- `TP_TILELANG_STRICT` (off) — refuse a region rather than fall back, so a
  test says which groups this writer cannot write;
- `TP_TILELANG_DEBUG` — print each kernel as it is written.

### What it refuses, and why

A refusal is a decision taken before a kernel is written, and the region then
goes to the other writer. The list is short and every entry has a reason:

- **Non-dense layouts.** The language's argument binding requires each
  argument to be packed in the order its shape declares; a transposed or
  sliced view is not, and passing one is a runtime error inside the language.
  So a region whose operands are not dense is not this writer's.
- **Reductions, scans, sorts, bucketize, indirect indexing.** These are not
  elementwise bodies; the template layer writes them.
- **Shapes not known at compile time.** The block decomposition needs a
  concrete element count.
- **Operations with no form in this writer.** The set it has a form for is
  derived from the spellings it defines, including those obtained by
  decomposing an operation into others, so an operation added to the compiler
  later is refused until it is given a form rather than being written wrongly.

Under `TP_TILELANG_STRICT=1` the refusal is reported as a failed lowering
instead of a fallback, and the model still runs: the region goes to the graph
executor.

## Writing for a domestic accelerator

The language is the same on every target; what differs is the target and, on
some of them, how a launch is put on a stream.

- **Target.** `cuda`, `hip`/`rocm` and `npu`/`ascend` map to their own
  targets; anything else is refused rather than guessed, and
  `TP_TILELANG_TARGET` overrides the mapping for a device that a build needs
  to be told about.
- **Stream.** The language reads the current stream through the tensor
  runtime's own notion of one, which is not this compiler's, so every launch is
  preceded by a call that makes the compiler's stream current there. The call
  goes through that runtime's namespace for the device at hand and does
  nothing when the runtime offers none for it, in which case the launch keeps
  the stream the runtime starts on.
- **Registration.** A device outside this repository publishes its code
  generator on its module (see {ref}`new-backends`). To have its work written
  by this writer, publish the writer around its own scheduling:

  ```python
  from tensorplay.compiler.backends.stax.codegen.tilelang import TileLangScheduling

  scheduling = lambda inner: TileLangScheduling(inner)
  ```

  That module attribute is `Scheduling`. The device keeps its own wrapper and
  device operations; only the device source changes hands.

A device that no build of TileLang targets yet can still be brought up: the
writer refuses it by name (`target_for_device` returns nothing), the region
falls back, and the rest of the model compiles as before.

## Adding a writer

A writer is two classes and one registration:

1. a `Kernel` subclass holding the spelling of operations for that language
   (`overrides`) and emitting the device source;
2. a `Scheduling` subclass deciding which regions it writes, with a `refusal`
   that says why for the ones it does not, and a fallback to the other writer;
3. an entry in `CUDA_WRITERS` in `codegen/common.py` and in the dictionary
   that maps a name to a scheduling there.

The refusal step is what keeps a second writer from being a rewrite of the
first: a region it cannot write is not an error but a hand-off, and strict
mode turns the hand-off into a report for the regions worth teaching it.
