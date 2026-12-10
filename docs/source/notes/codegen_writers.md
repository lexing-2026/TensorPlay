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
| `tilelang` | tile-level kernels for elementwise and reducing groups, falling back to `triton` for everything else |

A matrix product is neither writer's kernel: it stays the prepared library call
the region asks for, on both. That is why there is no product switch here — the
two writers reach the same call.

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
- `TP_TILELANG_DEBUG` — print each kernel as it is written;
- `TP_TILELANG_FOLD_BLOCK`, `TP_TILELANG_FOLD_THREADS` (both left to the
  writer) — how many outputs a reducing launch folds and how many threads it
  asks for.

The same names are fields of `config.tilelang`, which is what a cached
artifact is keyed on. A block or a thread count read straight from the
environment is invisible to that key, and the second run would silently get the
first run's kernel.

### A group that reduces

A group whose body folds an axis is written as one tile of outputs by the
folded extent, not as a loop with a scalar accumulator:

```python
with T.Kernel(4096, threads=256) as bx:
    tile = T.alloc_fragment((1, 1024), "float32")
    folded = T.alloc_fragment((1,), "float32")
    for i, r in T.Parallel(1, 1024):
        xindex = bx * 1 + i
        rindex = r
        tile[i, r] = in_ptr0[xindex, rindex]
    T.reduce_sum(tile, folded, dim=1)
    for i, r in T.Parallel(1, 1024):
        if r == 0:
            xindex = bx * 1 + i
            in_out_ptr0[xindex, 0] = folded[i] / T.float32(1024.0)
```

Three things are worth knowing about that shape:

- **One output per launch.** A launch per output puts the most work in flight
  and leaves the fold a single row, so the reduction speaks across the threads
  it has and no others. Folding several outputs per launch was measured slower
  on every shape it was tried on.
- **The epilogue stays on the tile.** The statements the region writes after
  the fold are written into the same tile, guarded by `if r == 0`, so the
  folded value stays in a register instead of going out to memory and back.
- **The folded axis is padded to a vector.** An extent that is not a whole
  number of vectors is padded with the fold's own unit (`0` for a sum,
  `-inf`/`+inf` for a max/min), and the padding is dropped again by the same
  `if r == 0` guard.

### A group that writes the row back

A region whose answer is the row it folded — a normalised row, a softened one,
`x - x.mean(dim=1, keepdim=True)` — is written into the same tile as the fill
rather than out of its first column, because after the fold the answer belongs
to every point of the row and every point is what the tile holds:

```python
for i, r in T.Parallel(1, 1024):
    rowindex = bx * 1 + i
    rindex = r
    xindex = rindex + 1024 * (rowindex % 4096)
    tmp5 = (in_ptr0[...] - folded0[i])
    out_ptr0[...] = tmp5
```

Which axis was folded is not guessed from the shape: when a row of the tile
could be folded along either axis, the two bodies' own read addresses are
compared, and only an axis whose substitution makes them equal is used.

### A group that folds more than once

A row's mean and then its spread, or a max and the position that holds it, are
several folds of one tile. Each fold keeps its own register, a body that reads
one back reads the register rather than a buffer, and the tile is allocated
once. A fold that answers a position is two folds of the same tile: the values
one way and the positions the other, so that a tie settles on the first
position that holds the answer.

A body is a loop of its own, so a name written in one is gone in the next. A
value that a later body reaches for is written into the line that reaches for
it, which gives that line the value at the point it is itself written at; a
value that only holds at one point of the fold is refused instead.

### What it refuses, and why

A refusal is a decision taken before a kernel is written, and the region then
goes to the other writer. The list is short and every entry has a reason:

- **Non-dense layouts.** The language's argument binding requires each
  argument to be packed in the order its shape declares; a transposed or
  sliced view is not, and passing one is a runtime error inside the language.
  So a region whose operands are not dense is not this writer's.
- **Scans, sorts, bucketize, indirect indexing.** These are not elementwise
  bodies, and their order is part of their meaning; the template layer writes
  them.
- **A fold whose epilogue covers neither the outputs nor the whole tile**, or
  whose epilogue writes at a point of the folded axis. The first is a body that
  answers some of the points and not others; the second writes one element of
  the fold per output, which is what `x.mean(dim=1)` alone asks for.
- **A fold with more than one folded axis, or a scalar result.** Folding two
  axes at once is one flat run in this writer, so a body that folds them
  separately is refused.
- **`prod`.** The language folds a sum, a max and a min, and has no product
  fold; `T.comm_reducer` is not accepted by its `reduce` in this version.
- **Shapes not known at compile time.** The block decomposition needs a
  concrete element count.
- **Operations with no form in this writer.** The set it has a form for is
  derived from the spellings it defines, including those obtained by
  decomposing an operation into others, so an operation added to the compiler
  later is refused until it is given a form rather than being written wrongly.

Under `TP_TILELANG_STRICT=1` the refusal is reported as a failed lowering
instead of a fallback, and the model still runs: the region goes to the graph
executor.

### Where it stands against the other writer

Device time of the kernel alone, same box, same inputs, both writers given the
same region (RTX 3090, TileLang 0.1.15):

| Group | TileLang | Triton | Ratio |
| --- | --- | --- | --- |
| elementwise `a * b + a`, 4M float32 | 61.0 µs | 60.8 µs | 100% |
| elementwise `tanh(a + b) * 3 - sqrt(abs(a))`, 4M | 61.0 µs | 60.9 µs | 100% |
| row mean, 16384x4096 float32 | 303.2 µs | 301.8 µs | 99.5% |
| row mean, 8192x8192 float16 | 153.6 µs | 151.6 µs | 98.7% |
| row max, 4096x1024 float32 | 20.9 µs | 20.0 µs | 95.5% |
| `layer_norm`, 4096x1024 | 42.0 µs | 40.8 µs | 97.2% |
| `layer_norm`, 2048x4096 | 80.9 µs | 82.5 µs | 102.0% |
| `log_softmax`, 4096x1024 | 41.9 µs | 40.7 µs | 97.0% |
| `logsumexp`, 4096x1024 | 21.5 µs | 20.5 µs | 95.3% |
| `softmax`, 4096x1024 | 41.3 µs | 41.3 µs | 100.1% |
| RMS normalisation, 4096x1024 | 41.5 µs | 40.9 µs | 98.7% |
| `x.var(dim=-1)`, 4096x1024 | 21.4 µs | 20.2 µs | 94.5% |
| `x.argmax(dim=-1)`, 4096x1024 | 21.4 µs | 19.8 µs | 92.3% |

`softmax` reads level because both writers reach the same template: the
running-maximum softmax is a reduction this writer does not have a form for, so
that region is handed over and both sides run the same kernel.

The gap that is left is on groups small enough to sit in cache, where the
whole measurement is a launch and a few microseconds of kernel: a single
launch of this writer costs about one microsecond more than one of the other,
and at these sizes that is a visible share. Nothing in the kernels themselves
is behind.

## Writing for a domestic accelerator

The language is the same on every target; what differs is the target and, on
some of them, how a launch is put on a stream.

- **Target.** `cuda`, `hip`/`rocm` and `npu`/`ascend` map to their own
  targets; anything else is refused rather than guessed, and
  `TP_TILELANG_TARGET` overrides the mapping for a device that a build needs
  to be told about.
- **Stream.** The language reads the work stream it launches on through the
  tensor runtime's own notion of one. That is the same stream this compilation
  launches its other work on, so a launch costs nothing extra in the ordinary
  case; when the compilation has been put on a stream of its own, the stream is
  handed over first, once per change and not once per launch. A device whose
  runtime offers no way to name the stream is launched on the stream that
  runtime starts on.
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
