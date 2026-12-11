# RTX 4090 tuning: measured state

Reference machine: RTX 4090 24 GB (Ada, sm_89), driver 570.124.06, CUDA 12.8,
20 GB host memory. Every ratio below is against the same call in the reference
framework on the same machine, median of repeated launches.

Reproduce with:

```
python benchmark/bench_4090_llm.py --dtype bf16 --budget 0.03
python benchmark/bench_4090_sweep.py
python benchmark/bench_4090_fp8.py
python benchmark/bench_4090_nvfp4.py --rows 1,2,4,8,16
python benchmark/bench_4090_sample.py
```

## What the card actually delivers

Nameplate figures are not usable as denominators here: measured ceiling is about
45% of nominal compute, while memory runs at ~91% of nominal.

| | nominal | measured |
|---|---|---|
| bf16 tensor core | 330.3 TF/s | 147.1 TF/s (4096³, cuBLAS) |
| fp16 tensor core | — | 159.6 TF/s |
| tf32 tensor core | — | 80.5 TF/s |
| fp8 tensor core | ~660 TF/s | 312 TF/s (`_scaled_mm`, 4096³) |
| HBM | 1008 GB/s | 915 GB/s (copy) |
| L2 | — | 72 MB, ~2.7 TB/s effective |

sm_89 has no FP4 multiply-accumulate instruction (E2M1 with per-16 block scale
arrives with sm_100/sm_120), so a four-bit weight path on this card is
"four-bit storage + block scale + decode in the kernel". The gain is memory
bytes moved, not arithmetic.

## Changes

| commit | what |
|---|---|
| `8a5e8b16` | narrow bf16 product leaves the hand-written GEMV for the library above 256 columns; new four-bit weight-only GEMV |
| `a21c91be` | four-bit GEMV: one warp owns four output columns instead of one |
| `28a4ac28` | gated activations walk 16-byte spans instead of one element per thread |
| `4a724868` | eight-bit weight-only product for batches of one to eight rows |
| `86caa8aa` | both narrow weight passes carry sixteen activation rows |
| `ecd2572d` | plane-wide pool and reduced squared loss fold in one block at the caller's width |
| `1fedd477` | nearest upsampling reads an explicit scale factor as output over input, so a repeated-run call keeps the widened store |
| `9e649eb7` | `roi_align` addresses the element table and its taps with 32-bit indices |
| `ef130904` | the top-p mask keeps the nucleus instead of its complement; the odd-k selection scratch sits on an eight-byte boundary |
| `b59889c6` | the sampler's prefix sum is scanned across the block instead of by thread zero |
| `cef7ed1c` | an unmasked draw spreads one row over many blocks through per-chunk statistics |
| `3d4ae3da` | the top-k and top-p boundaries come from replayed byte histograms instead of rescanning the row |
| `e71ca15c` | a short scan runs in one block with a warp-shuffle tree instead of a cast-scan-cast chain |
| `30ab3f72` | the normalization backward reads the statistics the forward derived; its per-channel accumulate prefetches a group of elements |
| `e3ea10d2` | the global norm reads a sixteen-byte span per thread and fills the grid |
| `60d6e2ce` | an interleaved repeat writes whole destination rows with sixteen-byte moves instead of one element per step |
| `acc5a54c` | a copy whose runs are contiguous on both sides and separated by a uniform stride moves sixteen bytes per step |
| `e202b882` | a zero pad fills only the gaps between runs and copies the interior as one span per run |
| `8c6995f9` | a value that fits in sixteen bits keeps a sixteen-bit key through the sort's digit passes |
| `17885319` | a run is ordered once and its position read back out, instead of one block per slice selecting inside each |
| `2e615e79` | top-k's selected radix sort carries eight items per thread in smaller blocks |
| `210dee5f` | a scalar addend travels as a kernel argument instead of a one-element device operand |
| `719f5573` | the float tile transpose only takes a source of the same width and dtype |
| `293d31e1` | a caller that wants only the order of one run skips the position array, and `quantile` orders through it |
| `b29c7214` | asking every slot of a run from `topk` takes the ordering route instead of selecting then ordering the selection |
| `2ed2a15c` | `atan2` walks the packed body instead of a per-element iterator |
| `166464a9` | a remainder or `fmod` divisor is folded into the launch in either direction |
| `b7c79b81` | a channel upscale writes each destination row as whole packets of an interleaved run |
| `2e461c4c` | a repeated broadcast fills whole packets, and the block repeat is reachable from an expanded view |
| `021020c6` | a two-dimension pad fills whole packets, pricing the row map once per row |
| `6399966e` | a block orders a run of up to 8192 elements by writing values and positions straight from the registers |
| `2aa666ef` | a join takes inputs whose outer axes carry a stride, not only packed ones |
| `33a6948f` | a copy of whole runs puts the two outer axes on the grid, so a permuted pair of leading axes moves at the bus ceiling |
| `6923fd35` | a flip mirrors rows and runs instead of walking every axis per element |

## bf16, operator level

| case | tp | reference | ratio |
|---|---|---|---|
| matmul 1×4096×4096 | 0.012 ms | 0.035 ms | 2.83× |
| matmul 16×4096×4096 | 0.022 ms | 0.056 ms | 2.47× |
| matmul 512…4096 | 0.110…0.948 ms | same | 1.00× |
| sdpa prefill T=512…4096 | — | — | 1.00…1.01× |
| sdpa decode GQA Tk=1024/4096 | 0.027 ms | 0.032/0.040 ms | 1.22…1.44× |
| rms_norm 8192×4096 | 0.147 ms (913 GB/s) | 1.454 ms | 9.90× |
| swiglu fused 8192×4096 | 0.219 ms (918 GB/s) | 0.363 ms (555 GB/s) | 1.66× |
| silu_and_mul packed 8192×4096 | 0.219 ms | 0.373 ms | 1.70× |

The fused gated activation sits at the copy-bandwidth roof (918 GB/s measured,
915 GB/s for a plain copy), so it has no headroom left.

## Plane reductions

Both operators turn a whole plane into one number, and both used to spend their
time on something other than the reduction. The pool gave one thread the whole
window, so a 16×128×56×56 input ran at 80 µs against the reference's 11 µs; the
reduced squared loss promoted both operands to float first and then folded a
buffer nothing else read, which cost 351 µs against 102 µs on a 4096 square.
The card can do better than either. A block folds a stretch of the plane with
sixteen-byte loads, a long plane is cut into stretches that are folded
afterwards, and the squared difference is folded at the width it arrived in.

| case | tp | reference | ratio |
|---|---|---|---|
| pool to 1×1, 16×128×56×56 bf16 | 6.4 µs (2.0 TB/s, cached) | 10.8 µs | 1.70× |
| pool to 1×1, 1×3×1024×1024 bf16 | 11.3 µs | 38.6 µs | 3.41× |
| pool to 1×1, 2×1×4096×4096 bf16 | 20.0 µs (3.35 TB/s, cached) | 20.5 µs | 1.02× |
| pool to 1×1, 1×1×8192×8192 bf16 | 150 µs (894 GB/s) | 147 µs | 0.98× |
| pool to 1×1, 1×2048×7×7 bf16 | 8.2 µs | 11.9 µs | 1.44× |
| `mse_loss` mean, 4096×4096 bf16 | 20.0 µs (3.3 TB/s, cached) | 102 µs | 5.07× |
| `mse_loss` mean, 8192×11008 bf16 | 384 µs (940 GB/s) | 773 µs | 2.01× |
| `mse_loss` mean, 4096×4096 f32 | 144 µs | 265 µs | 1.84× |

A short plane stays one block per plane, which is why 1×2048×7×7 costs a single
launch; a plane past 32768 elements is cut into stretches so that one or two
large planes cannot leave the machine with nothing to run. The split adds a
launch and a partial buffer, so it only turns on where the plane is long enough
to pay for both.

## Normalization in training

A training pass derives the per-channel mean and reciprocal deviation in its
forward and then needs the same pair in its backward. The backward used to
reduce the operand again, so a 16×128×56×56 batch paid for that pass twice. The
forward now leaves the pair where the backward looks for it, keyed on the
operand, its version, the stream and epsilon; a lookup replaces any older entry
for the same operand, so it always answers with the most recent derivation, and
anything that does not match still reduces.

The entry has to be replaced rather than accumulated. A double-precision
gradient check perturbs an input's storage without touching the version, so an
older entry for the same operand keeps matching and the backward silently reuses
statistics that no longer describe the perturbed data; the finite-difference
Jacobian then loses every term that couples two samples of a channel. With one
entry per operand the check passes again.

The per-channel accumulate that builds sum(dY) and sum(dY×(X−mean)) also read
one element at a time, leaving a single load in flight per thread. Fetching a
group of eight before folding them, in the same order, took the bfloat16 pass
from 63 µs to 33 µs.

| case (16×128×56×56, training) | tp | reference | ratio |
|---|---|---|---|
| bf16 forward | 34.5 µs | 32.9 µs | 0.95× |
| bf16 backward | 56.2 µs | 60.8 µs | 1.08× |
| bf16 forward + backward | 122 µs | 160 µs | 1.30× |
| f32 forward | 25.7 µs | 23.5 µs | 0.91× |
| f32 backward | 46.4 µs | 92.2 µs | 1.99× |
| f32 forward + backward | 125 µs | 215 µs | 1.72× |

Forward arithmetic is bit-identical to the reference on both widths and the
backward agrees to round-off. The forward is the part still behind on this
shape, where it spends its time in the Welford pass: the plane is 3136 elements
wide, which is shorter than one prefetch group per thread at the block width the
pass uses, so nothing is fetched ahead of the recurrence yet.

## Global norm

A whole-tensor L2 norm is the step an optimizer of the Muon kind runs on every
matrix it normalizes, so the matrix it reads was just written by the step before
and sits in cache. The pass used to read four elements per thread as four narrow
loads and stop its grid at 256 blocks, which leaves the multiprocessors half
occupied. A thread now reads one sixteen-byte span when the base allows it, the
first thread folds whatever a whole number of spans cannot cover, and an
unaligned view keeps the element-at-a-time walk. The grid fills the machine.

| case | before | after | reference | ratio |
|---|---|---|---|---|
| bf16 4096², resident | 14.6 µs | 13.3 µs | 13.0 µs | 0.98× |
| bf16 8192×4096, resident | 23.1 µs | 21.1 µs | 19.8 µs | 0.94× |
| bf16 8192², 128 MB | 148 µs (906 GB/s) | 145 µs (923 GB/s) | 146 µs | 1.00× |
| f32 16384×8192, 512 MB | 566 µs (948 GB/s) | 565 µs (950 GB/s) | 566 µs | 1.00× |

Everything that does not fit in cache was already at the memory roof, and the
work only moved the resident case; the row of a full sweep that reports 0.81× is
the 8192×4096 matrix quoted against a reference that had its block in cache,
which is the same cold-output effect the tail of the sweep shows elsewhere.

## Interleaved repeat

Repeating every element of an axis builds its answer as an unsqueeze, an expand
of the new axis and a copy out of the expanded view. The view's zero stride sits
between the outer axes and the inner row, not in front of the whole shape, so the
existing "one block written over and over" route did not recognize it and the
generic walker took over with one scalar store per element. On a bfloat16
tensor that is a two-byte store per loop step, and it ran at 398 GB/s
where the card copies at 838 GB/s.

The copy now treats the same layout as a row written `repeats` times, one block
row of the destination at a time and sixteen bytes per move. The order matches
the interleaved repeat exactly: destination row `i` reads source row `i /
repeats`.

| case (3090, bf16) | before | after | reference | before / after |
|---|---|---|---|---|
| repeat ×2, 8192×4096 | 505 µs (398 GB/s) | 241 µs (834 GB/s) | 300 µs | 0.60× / 1.24× |
| repeat ×2, 4096×4096 | 253 µs (397 GB/s) | 122 µs (827 GB/s) | 152 µs | 0.60× / 1.25× |
| repeat ×3, 2048×8192 | 369 µs (364 GB/s) | 162 µs (829 GB/s) | 219 µs | 0.60× / 1.35× |
| repeat ×4, 8192×4096 | 972 µs (345 GB/s) | 406 µs (827 GB/s) | 585 µs | 0.60× / 1.44× |

The float32 rows were already at the copy roof (835 GB/s against the reference's
820) and do not move. A larger repetition makes the pass more store-bound, so
the reference's repeated reads of the same source row cost it relatively more and
the gain grows with `repeats` rather than with the shape.

## Padding

A zero pad used to write the whole output in one walk that recomputed the source
coordinate for every destination element. That costs about four times the traffic
it needs: everything outside the outermost padded dimension is untouched, so the
output is the source's inner block repeated at a fixed stride, and only the gaps
between the runs need zeros.

The fill is now the gaps alone, and the interior is copied as one run per piece.
The run form keeps sixteen-byte moves: a middle-axis pad on a bfloat16 plane used
to spend 2.15 ms against the reference's 0.96 ms and now takes 0.64 ms, which is
the copy roof for the bytes it moves. A pad that adds a second padded dimension
inside the run leaves a gap in the middle of the interior, so it still fills and
copies; that case is served by the packet walk of the next section, which takes
a two-dimension pad from 0.51× and 0.66× to 1.20× and 1.52× in bfloat16.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| bf16 64×2048×1024, pad middle axis | 2.15 ms (250 GB/s) | 0.64 ms (838 GB/s) | 0.96 ms | 0.45× / 1.51× |
| f32 64×2048×1024, pad middle axis | 2.27 ms (473 GB/s) | 1.28 ms (842 GB/s) | 1.87 ms | 0.82× / 1.46× |
| bf16 8192×4096, pad last axis | 165 µs (816 GB/s) | unchanged | 238 µs | 1.45× |
| bf16 2×8192×2048, pad first axis | 240 µs (840 GB/s) | unchanged | 313 µs | 1.31× |
| bf16 4096×4096, pad both axes | 199 µs | 175 µs | 125 µs | 0.63× / 0.72× |

The interior move is what made this worth doing twice: a slice out of a wider
buffer — the exact layout a pad leaves behind — is contiguous on both sides but
separated by a uniform stride, and the element iterator served it one element per
step. Runs of that shape now leave in sixteen-byte moves too, which also covers a
plain `copy_` between two views of a padded buffer: 1.07 ms before, 0.64 ms after,
against the reference's 0.67 ms.

Correctness holds for every rank from one to three, both endiannesses of the pad
list, non-zero fill values, negative pads that slice the input, and empty
sources; 516 shape and pad combinations compare equal to the reference.

## Whole packets under a row map

Three operators place a destination value by a row identity and a column
identity: a channel upscale writes a destination row as the interleave of `r`
source rows, a repeated broadcast writes each source element some number of
times, and an image pad writes a destination row from one reflected, clamped or
wrapped source row. All three used to walk the destination one element per step
and recompute both coordinates for it — two quotients per element on the upscale,
four on the general pad walk.

Each of them now fills one sixteen-byte packet per step. A warp carries one row,
so the row identity is priced once per row rather than once per element, the
column map is a clamp, a reflection or a wrap of a small index, and the store
leaves at full width. A packet that runs past the end of its row continues into
the next row, which keeps the walk free of any alignment requirement on the row
length; the repeated broadcast has no row dimension at all, so it walks the flat
packet sequence directly.

| case (3090, bf16) | before | after | reference | before / after |
|---|---|---|---|---|
| upscale ×2, 16×128×56×56 | 78 µs | 33 µs | 38 µs | 0.49× / 1.14× |
| upscale ×2, 64×128×56×56 | — | 128 µs | 146 µs | — / 1.14× |
| repeat ×2 along an inner axis, 8192×4096 | 477 µs | 247 µs | 303 µs | 0.63× / 1.23× |
| leading broadcast ×2 copy, 8192×4096 | 543 µs | 327 µs | 343 µs | 0.63× / 1.05× |
| reflect pad, 16×128×56×56 | ≈120 µs | 52 µs | 78 µs | 0.66× / 1.52× |
| replicate pad, 16×128×56×56 | ≈120 µs | 52 µs | 62 µs | 0.51× / 1.20× |

Float32 rows were already at the copy roof and stay there: the upscale is 1.00×,
the inner repeat 1.01×, the two-dimension pad 0.93× on reflection and 0.80× on
replication, where the reference assembles the whole row in registers before it
stores.

The leading broadcast is the same block written over and over, and the block
repeat kernel already existed — it was only unreachable, because the copy asked
the source's own shape whether it was a repeat and an expanded view always answers
that its element count matches the destination. Asking the strides instead
reaches it.

Correctness: 1701 broadcast, copy and repeat combinations, 462 pad combinations
(three modes, six widths, seven pad lists, ranks one to four, non-contiguous
sources) and 56 upscale combinations compare equal to the reference.

## Runs at an outer coordinate

A copy whose trailing axes are packed on both sides is a list of runs, one per
outer position, and the run start is uniform along each outer axis. The one-stride
case — a slice out of a wider buffer, a middle-axis pad — was already served by a
sixteen-byte run copy. Everything that *permutes* the outer axes went to the
elementwise walker instead, which addresses two bytes per step: a batch/sequence
swap, a join along a middle axis, and the flip of an axis that is not the
innermost.

The layout is now read as a run length plus at most two outer axes, and those two
axes ride on the grid, so a run start costs two multiplies and no division. The
first version instead resolved the run with a rank walk inside the kernel, and the
integer division made the launch latency-bound: 186 GB/s, four times slower than
the one-stride copy it replaced. Putting the axes in the grid restores 810 GB/s,
and a block then walks one run in sixteen-byte lanes.

A join takes the same route, and no longer needs packed inputs: the step to the
next run is read from the layout, so the two column halves a `split`-then-`cat`
pair produces stop paying for the per-element batched walker. A flip names which
axes are mirrored, so one axis that is not the innermost is a run mirror (only the
source run index changes), reversing every axis is the reversal of the row-major
sequence — one mirror row — and naming no axis is the contiguous input.

| case (3090, bf16, 8192×4096 unless noted) | before | after | reference | before / after |
|---|---|---|---|---|
| two column halves joined | 333 µs | 162 µs | 213 µs | 0.67× / 1.31× |
| outermost axis swap, 1024×8×4096 | 277 µs | 162 µs | 172 µs | 0.62× / 1.06× |
| flip axis 0 | 192 µs | 162 µs | 169 µs | 0.88× / 1.04× |
| flip both axes | 226 µs | 165 µs | 167 µs | 0.74× / 1.01× |
| flip no axis | 227 µs | 161 µs | 161 µs | 0.71× / 1.00× |

Correctness: 72 join combinations over four widths and
ranks one to four (packed, strided, interleaved and uneven inputs), 644 flip
combinations (every axis list over eight shapes and seven widths, including
lengths that miss the sixteen-byte lane) and 462 pad combinations compare equal to
the reference.

## Nearest upsampling

An explicit `scale_factor` arrives as a multiplier while the repeated-run path
compared it against a ratio of input over output, so every scaled call missed
the widened store and fell back to one element per thread. Comparing the factor
with output over input keeps a repeated run on the wide path: a bf16
16×128×56×56 plane to 112 takes 26 µs instead of 150 µs.

| case | tp | reference | ratio |
|---|---|---|---|
| bf16 56→112, ×2 | 26 µs | 39 µs | 1.54× |
| bf16 64→128, ×2 | 92 µs | 107 µs | 1.16× |
| bf16 56→224, ×4 | 254 µs | 297 µs | 1.17× |
| bf16 28→84, ×3 | 20 µs | 28 µs | 1.37× |
| bf16 56→84, ×1.5 | 86 µs | 29 µs | 0.34× |
| bf16 56→84, ×1.5 | 64 µs | 29 µs | 0.46× |
| f32 56→112 / 56→224 | 146 / 508 µs | 147 / 507 µs | 1.01× / 1.00× |

The fractional factor has no whole run to write, so it drops to one element per
thread; carrying the plane offset in 32 bits took that case from 86 µs to 64 µs
and the float32 one to parity, but the store count is still one per element.

## Aligned region sampling

`roi_align` walked the output element table with 64-bit arithmetic throughout:
the four coordinates were peeled off with 64-bit division, and each of the four
bilinear taps multiplied a 64-bit row index. An index multiply is one
instruction at 32 bits and several at 64, and the card runs the wide form at a
quarter rate, so a 1024-box pooling over 64 channels took 6.0 ms where the
reference took 2.3 ms. The element table and the tap offsets now use 32-bit
indices, the plane offset stays 64-bit, and a tensor whose dimensions or element
count do not fit that width keeps the wide form. The bin count is also rounded in
the operand's own width now rather than in double.

| case | before | after | reference | ratio after |
|---|---|---|---|---|
| 16×64×64×64, 192 boxes, 7×7, sampling 2 | 85 µs | 13 µs | 25 µs | 1.94× |
| 16×64×64×64, 1024 boxes, 7×7, sampling 2 | 398 µs | 55 µs | 64 µs | 1.17× |
| 8×256×64×64, 1024 boxes, 14×14, sampling 2 | 6040 µs | 847 µs | 1050 µs | 1.24× |
| 8×256×32×32, 512 boxes, 7×7, sampling 0 | 1165 µs | 91 µs | 106 µs | 1.16× |
| 4×32×16×16, 64 boxes, 7×7, sampling 0 | — | 7 µs | 27 µs | 4.01× |

Forward is bit-identical in single and double precision across sampling ratios
0 and 2 and both alignment modes; the backward pass agrees to round-off, since
it scatters through atomics.

## Eight-bit weight, narrow batch

Two weight layouts reach `_scaled_mm`, and they measure differently. Every ratio
below is against the library on the same shape: the library's own eight-bit entry point for a
like-for-like call, and a wide bf16 product for what a caller without
an eight-bit weight would pay.

Weight stored reduction-major (`mat2` row-major, four columns per load):

| k, n | rows | ours | eight-bit library | bf16 | ratio |
|---|---|---|---|---|---|
| 4096, 4096 | 1 / 2 / 4 | 10.6 / 10.7 / 15.9 µs | 17.4 / 17.3 / 17.5 µs | 25.2 / 19.7 / 19.7 µs | 1.64× / 1.61× / 1.10× |
| 11008, 4096 | 1 / 2 | 14.0 / 15.7 µs | 19.5 / 19.7 µs | 97.7 / 99.4 µs | 1.39× / 1.26× |

Weight stored output-major (`mat2` column-major, the `x @ w.t()` call that a
transposed linear layer makes):

| k, n | rows | ours | eight-bit library | bf16 | ratio |
|---|---|---|---|---|---|
| 4096, 4096 | 1 / 8 / 32 / 128 | 17.4 / 17.4 / 15.5 / 20.0 µs | 17.5 / 17.4 / 17.8 / 19.3 µs | 18.0 / 20.2 / 18.8 / 35.3 µs | 1.01× / 1.00× / 1.15× / 0.97× |
| 4096, 16384 | 1 / 32 / 128 | 17.9 / 28.1 / 62.2 µs | 17.7 / 26.1 / 54.7 µs | 143 / 160 / 171 µs | 0.99× / 0.93× / 0.88× |
| 11008, 4096 | 1 / 16 / 128 | 18.1 / 18.2 / 44.2 µs | 19.9 / 20.1 / 43.4 µs | 97.7 / 101 / 113 µs | 1.10× / 1.11× / 0.98× |

The sixteen-mebibyte weight is the whole story there: 16 MiB in 17.4 µs is
940 GB/s, which is the copy roof measured below, so at that size nobody has
room left and the two calls sit within noise of each other. Against a bf16
weight the eight-bit path is 1.0× at that size and 1.8× to 8× larger, because
halving the bytes is the only thing that pays once the tensor stops fitting in
cache.

Where the narrow channel does win is a reduction-major weight at a batch of four
rows or less: one product per lane per weight byte, no decode round trip, and
940 to 1500 GB/s out of cache. Beyond that the channel stops paying and the call
hands over to the library, which is why the row cap in `try_fp8_weight_gemv`
sits at sixteen rows and why a wider cap measured slower.

## Four-bit weight with block scales

| n, k | rows | narrow | wide bf16 | ratio |
|---|---|---|---|---|
| 4096, 4096 | 1 / 2 / 4 / 8 / 16 | 9.4 / 10.4 / 12.9 / 17.2 / 26.2 µs | 14.1 / 19.1 / 19.5 / 20.1 / 23.1 µs | 1.5× / 1.8× / 1.5× / 1.2× / 0.9× |
| 16384, 4096 | 1 / 2 / 4 / 8 / 16 | 21.9 / 25.8 / 33.8 / 58.0 / 92.6 µs | 145–149 µs | 6.6× / 5.7× / 4.4× / 2.6× / 1.6× |

Error against an exact decode of the same packed weight is 0.095 in the L2 norm
of the output, which is the four-bit quantization level, not a kernel defect.

## Whole decoder layer

One Llama-shaped block (hidden 4096, 32 heads over 8 key/value heads, head dim
128, intermediate 11008, key/value cache 4096 tokens) end to end, which is what
a serving loop pays per layer rather than per operator:

| rows | wide bf16 | ours, bf16 | ours, eight-bit weight | ours, four-bit weight |
|---|---|---|---|---|
| 1 | 0.545 ms | 0.461 ms (1.18×) | 0.305 ms (1.78×) | 0.196 ms (2.78×) |
| 8 | 1.041 ms | 0.494 ms (2.11×) | 0.401 ms (2.60×) | 0.277 ms (3.77×) |
| 16 | 0.609 ms | 0.499 ms (1.22×) | 0.493 ms (1.24×) | 0.386 ms (1.58×) |
| 512 | 1.685 ms | 1.550 ms (1.09×) | 1.397 ms (1.21×) | — |
| 2048 | 6.043 ms | 5.543 ms (1.09×) | 3.831 ms (1.58×) | — |

A batch of one walks 366 MiB of bf16 weight per layer, which is 400 µs at the
measured copy rate; four-bit takes that to 91 MiB, and that is the whole of the
2.8× at that batch. The eight-bit column carries a dynamic activation
quantisation in front of every product, so its 1.2× to 1.8× is after paying for
that pass. At 2048 rows the call turns compute bound and eight-bit wins 1.58×
on tensor throughput instead of on bytes.

The eight-row row of that table overstates the gap: the wide product picks a
1.04 ms kernel at eight rows while the same call takes 0.61 ms at sixteen, so
the 2.11× and 3.77× there are as much the library's shape choice as our work.
`benchmark/bench_4090_layer.py` reproduces the table.

## Eight-bit rows one to sixteen

The narrow path used to be instantiated at whole row counts only, one, two,
four, eight and sixteen, and a batch of three took the sixteen-row kernel: five
times the arithmetic for the same answer, 29.4 us instead of 12.3 us on a 4096
square.  A shared wider kernel cannot fix that on its own, because the row loop
inside it is unrolled and a runtime bound in the middle of the unrolled body
costs the unrolling: the same kernel with a row guard measured 74 us at sixteen
rows instead of 34 us.  Every count from one to sixteen now has its own kernel,
so the row bound is a template argument and the guards disappear.

Batch against the same-width library call on a 4096 square, minimum of five
medians over a hundred repetitions:

| rows | 1 | 3 | 4 | 5 | 6 | 7 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|
| this path (us) | 9.9 | 12.3 | 13.3 | 22.3 | 18.0 | 22.8 | 21.7 | 33.8 |
| library, column-major weight (us) | 17.2 | 17.3 | 18.3 | 18.2 | 18.2 | 18.1 | 18.1 | 18.2 |

Above four rows the product runs out of arithmetic rather than bytes and falls
behind that column, which is why the row count stops at sixteen.  The column is
also the friendliest case for the library: a row-major weight, which is what
this path is handed, is not what the matrix pipe accepts, and the call
underneath then transposes the operand first -- 37 us at 4096 square and 130 us
at 14336 before the product starts.  Against that, the row above still wins,
which is the reason the path keeps taking those batches.

## Numerics sweep

Both narrow weight paths were swept over a shape grid before being called
finished: batch 1, 2, 3, 5, 8, 9, 16, 17 and 31, reduction 256, 300, 1024 and
4096, output width 128, 130, 132, 256, 512, 1000 and 4096, weight operands
e4m3 by e4m3, e5m2 by e4m3 and e4m3 by e5m2, result in bf16 and in fp16. That is
1512 eight-bit combinations and 72 four-bit combinations (batch up to 16,
reduction 256, 4096 and 11008, width 128, 130, 1000 and 4096). The compare is
the exact decoded product in fp32, and the measure is relative L2 error against
it; every combination now sits at round-off level, 0.0015 or below.

The sweep found three defects, all of them invisible on the shapes the layer
benchmark uses:

* A lane whose four columns start past the output width returned from the kernel
  before the block cleared its shared sum. The threads that clear that sum are
  chosen by thread index, not by lane, so the columns belonging to a surviving
  lane could keep whatever the previous block left behind. On a 1000-wide output
  the two columns at 990 and 991 were off by up to 33 while every other column
  was at round-off. The lane now stays in the block and sits out only the walk.
* The same lane read four weight bytes at once, so a width that is not a multiple
  of four had the last lane read past the end of its row. A width of 130 faults
  with a misaligned address; the fast path now declines such a width and the
  library call underneath serves it.
* Four-bit packing accepted a reduction that is a multiple of sixteen, which is
  what the block scales need, while the kernel reads each row through a
  sixteen-byte aligned pointer and walks thirty-two codes per lane. A reduction
  of 1040 is accepted by the packer and faults in the kernel. The packer now
  asks for a multiple of thirty-two, which is what both sides need.

The eight-bit path rejects e5m2 by e5m2 on purpose: `_scaled_mm` accepts that
pair only when at most one operand is e5m2, so the sweep covers the two mixed
pairs instead. Speed is unchanged by these fixes: a 4096 square at batch 1 still
measures 10.0 µs against the library's 17.0 µs.

## What the cold cache changes

A sixteen-megabyte weight fits in the seventy-two megabyte L2, so a benchmark
that repeats one call measures the cache, not the card: the 4096 square reads at
9.9 us there, which is 1.7 TB/s and above the memory roof.  The layer benchmark
is unaffected -- it streams a hundred and eighty megabytes of weights per call --
but the per-operator table above is quoted from that warm regime and flatters
both sides.  Repeating the measurement with a three-hundred-megabyte write
between iterations, one call timed with events, minimum of fifteen:

| shape (rows x out x reduction) | weight | this path | rate | library | ratio |
|---|---|---|---|---|---|
| 1 x 4096 x 4096 | 16.8 MB | 39.9 us | 420 GB/s | 50.1 us | 1.25x |
| 1 x 1024 x 4096 | 4.2 MB | 24.6 us | 171 GB/s | 38.9 us | 1.58x |
| 1 x 11008 x 4096 | 45.1 MB | 82.9 us | 544 GB/s | 92.2 us | 1.11x |
| 1 x 4096 x 11008 | 45.1 MB | 81.9 us | 550 GB/s | 93.2 us | 1.14x |
| 1 x 22016 x 4096 | 90.2 MB | 148.5 us | 607 GB/s | 158.7 us | 1.07x |

Fitting those five points gives a fixed cost near fifteen microseconds and a
marginal rate of 688 GB/s, which is three quarters of the copy roof.  Both sides
are latency bound at the small end -- the library reads 16.8 MB at 335 GB/s
there -- so the ratio holds even though the small shapes look slow in absolute
terms.  The four-bit path and the whole layer are quoted from streaming
measurements and were never cache-resident.

### Tuning that did not work

* Sixteen reduction steps in flight per warp instead of eight: the 4096 square
  went 39.9 to 36.9 us cold, but the sixteen-row kernel spilled and went 33.8 to
  68.8 us.  Reverted.
* Twice the target block count: same trade, the sixteen-row kernel went 33.8 to
  46.2 us while the single row gained three microseconds.  Reverted.
* Fewer splits for a wide batch, on the theory that the batch already fills the
  machine: sixteen rows fell to 154 us, because a 4096-wide output is only
  thirty-two column blocks and thirty-two blocks cannot fill a hundred and
  twenty-eight multiprocessors however much work each of them carries.  Reverted.
* The same doubling restricted to batches of two or less: the warm single row
  went 9.9 to 11.6 us and the layer 0.305 to 0.311 ms.  Reverted.

What is left is structural rather than a constant: a block reads a hundred and
twenty-eight contiguous bytes per reduction step and then jumps a whole row
width, so a wider strip -- eight columns per lane, two hundred and fifty-six
bytes per step -- is the next attempt, at the cost of eight accumulators per row
and the register pressure that comes with it.

An eight-bit key and value cache for the decode step needs a new operator, and a
new operator means an entry in `config/native_functions.yaml`, which regenerates
every dispatch unit and rebuilds the whole tree -- about two and a half hours of
machine time.  That is a scheduled change, not an experiment to run alongside a
kernel tweak.

## Ordering a run

A radix sort moves one key per element per digit through shared memory and, for
a full sort, an eight-byte position beside it. Two things in that walk were
paying for width the data does not have: the key was widened to one common form
for every dtype, and a caller that only wants the ordered values still carried
the permutation through every pass. Both are gone below; the third change routes
the order statistics -- `median(dim)`, `kthvalue`, `nanmedian(dim)` -- between
this ordering and the per-slice selector according to the shape.

### The key only needs the value's width

The stored key was always thirty-two bits, so a bfloat16 sort moved twice the
bytes its values need on every digit pass. Values that fit in sixteen bits are
now stored as sixteen-bit keys -- the value itself, bit-mapped for ordering --
and the wider dtypes keep the thirty-two-bit form. The position still travels
when the caller asked for it.

| case (3090) | before | after | reference | after ratio |
|---|---|---|---|---|
| bf16 8192×4096 sort | 1.99 ms | 1.20 ms | 1.65 ms | 1.38× |
| bf16 8192×4096 descending | 1.99 ms | 1.22 ms | 1.66 ms | 1.36× |
| bf16 8192×4096 argsort | 1.99 ms | 1.20 ms | 1.65 ms | 1.38× |
| f32 8192×4096 sort | 2.66 ms | 1.96 ms | 2.63 ms | 1.34× |
| f32 8192×4096 argsort | 2.66 ms | 1.98 ms | 2.64 ms | 1.33× |

The same table before the change read 0.83× on the bfloat16 rows, i.e. the sort
was spending a third more time than the reference. Ordered values reproduce
element for element over the sweep; the only rows that differ are argsort
positions for equal values, where the two frameworks legitimately break the tie
in a different order.

### Reading a position out of the ordered run

The selector walks each slice once per radix digit from the single block that
owns it. On one long slice that leaves the rest of the device idle; on many
short slices it fills the device but still pays one block's worth of per-digit
work per slice. Ordering the values once and reading the middle out of the
result is the other route, and for a caller that does not need the permutation
it is much cheaper than a full sort: the keys stay alone in shared memory, no
index is written, and the position is recovered by a first-match scan over the
original tensor, which finds the same start of the run a stable sort would.

The ordering path now exists for short slices too (one block per slice, up to
4096 elements), and a measured cross-over decides between the two routes:

* one slice: the ordering wins as soon as the single selector block stops
  filling the device, from 32k elements up (64k when a wide element also has to
  carry its position through the passes);
* several slices: the ordering only beats the selector on a two-byte key with
  the run between 256 and 4096 elements, i.e. while one block per slice is still
  small enough to keep the schedule busy. Float32 multi-slice shapes stay on the
  selector, where the two routes measure the same.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| bf16 8192×4096 median dim=-1 | 1.53 ms | 0.99 ms | 1.44 ms | 0.95× / 1.45× |
| bf16 4096×4096 median dim=-1 | 0.73 ms | 0.50 ms | 0.73 ms | 1.00× / 1.45× |
| bf16 65536×256 median dim=-1 | 0.98 ms | 0.62 ms | 0.98 ms | 1.00× / 1.58× |
| bf16 2048×512 median dim=-1 | 67 µs | 36 µs | 67 µs | 1.00× / 1.84× |
| bf16 1×131072 median dim=-1 | 402 µs | 45 µs | 402 µs | 1.00× / 8.9× |
| f32 1×65536 kthvalue k=n/2 | ≈0.24 ms | 62 µs | 277 µs | ≈1.0× / 4.5× |
| bf16 8192×4096 kthvalue k=n/2 | 1.45 ms | 1.23 ms | 1.45 ms | 1.00× / 1.18× |
| bf16 32768×512 kthvalue k=n/2 | 1.01 ms | 0.50 ms | 1.01 ms | 1.00× / 2.02× |
| f32 16384×256 kthvalue k=n/2 | 0.23 ms | 0.23 ms | 0.23 ms | 1.01× / 1.00× |
| bf16 8192×4096 flat median | 1.53 ms | unchanged | 3.41 ms | 2.2× / 2.2× |

A slice longer than 4096 elements with several slices to serve has no ordering
route -- that path holds a block's worth of keys in static shared memory -- so
it stays on the selector. The flat `median` and `nanmedian` were already on a
single ordering pass and are untouched.

Correctness holds on a 386-case sweep: four float widths and five integer
widths, ranks one to three, `dim` first and last with an inner stride above one,
NaN-sprinkled and duplicate-heavy data, and every `k` from both ends of the
range; plus 350 sort, median, kthvalue and reduction tests.

### The ordered values without the permutation

`msort` is the ordered run along the first axis and nothing else, and `quantile`
reads two ranks out of one ordered run; neither has any use for the position
beside each key, yet both went through the full sort and its eight-byte array.
The values-only route -- the one the flat median already took -- is now reachable
as `msort` itself on the device, and `quantile` orders a single run through it.
Rows of a multi-run reduction still take the full sort, since the route sorts
one axis only.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| f32 1M `msort` | 0.191 ms | 0.098 ms | 0.204 ms | 0.94× / 2.08× |
| f32 8192×4096 `msort` (dim 0) | 10.58 ms | 4.79 ms | 10.46 ms | 1.01× / 2.18× |
| f32 1M `quantile q=0.5` | 0.259 ms | 0.153 ms | 0.244 ms | 0.93× / 1.60× |

`quantile` also stopped rewriting the whole row to plant a NaN: a row that holds
one is flagged by a reduction, and the flag is applied to the picked values. The
sweep's flat case reads 0.94× before and 1.70× after.

### A run wider than the staged tile

A run that is not the last axis is not contiguous: its elements sit one inner
stride apart. The block ordering nonetheless served it, reading and writing
straight through the stride, and that is why one block per run wins on a
column sort. What capped the run at 4096 elements was not the ordering itself
but the tile the transposed store stages in shared memory -- eight bytes per
element for the permutation alone -- which is pure overhead when the destination
is strided anyway.

The values and the permutation now leave straight from the registers. With the
staging gone, only the ordering table is allocated, and a thousand threads with
eight items each cover 8192 elements. A sixty-four-bit key doubles that table
and keeps the narrower width, where the segmented walk still serves the shape.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| bf16, sort dim 0, 8192×4096 | 6.50 ms | 3.50 ms | 5.26 ms | 0.83× / 1.50× |
| bf16, argsort dim 0, 8192×4096 | 6.44 ms | 3.49 ms | 5.26 ms | 0.83× / 1.51× |
| bf16, sort dim 0, 8192×2048 | 3.22 ms | 1.56 ms | 2.58 ms | 0.80× / 1.66× |
| bf16, sort dim 0, 8192×1024 | 1.61 ms | 0.81 ms | 1.29 ms | 0.81× / 1.59× |
| f32, sort dim 0, 8192×4096 | — | 4.47 ms | 10.49 ms | — / 2.35× |

Runs longer than 8192 elements still take the segmented radix walk, and that
remains the one slow shape of this family: a bfloat16 16384×1024 column sort
reads 0.58×. The regression check is a 1312-case sweep (eight widths, eleven
shapes, every axis, both orders, duplicate-heavy data) that compares the
ordered values, reads the input back through the returned positions, and checks
that each run's positions are a permutation of its slots; plus the 169 sort,
argsort, top-k and histogram tests.

### Top-k over the whole run

`topk(k = n)` asks for every slot, which is the ordering itself, yet it took the
general route: a radix selection over the run to find the boundary, then a second
ordering of what was selected. The ordering entry point already writes the
position beside each value in one block per run, so the covering `k` goes
straight there. Only a `k` equal to the run width is affected -- a smaller `k`
keeps the selection, which is cheaper than ordering slots the caller will not
read.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| bf16 8192×4096 `topk k=4096` | 6.85 ms | 1.24 ms | 1.90 ms | 0.28× / 1.53× |

The middle of the range is still behind: `k=1024` reads 0.65× and `k=2048` 0.51×,
where the selection hands back a quarter or half of the run and a second pass
orders that selection -- 2.29 ms at `k=2048` against 1.24 ms for ordering the
whole run. Serving those by ordering and writing only the first `k` slots would
close the gap; that needs a write limit in the ordering kernel, which is not done
here.

## A scalar in the launch

A scalar addend reached the kernel as a second operand: one element built on the
device, then a two-operand walk whose per-element index math is pointless for a
value that has no layout. The addend now travels in the arguments -- one
sixteen-byte pack in and one out per thread, at a full stream's width -- and the
generic walk remains the fallback for an unaligned pointer, a run shorter than a
packet, or a dtype the pack kernel does not cover. `add_` takes the same route,
and alpha is folded inside the pack.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| bf16 8192×4096 `add scalar` | 0.173 ms | 0.161 ms | 0.162 ms | 0.94× / 1.01× |
| f32 8192×4096 `add scalar` | 0.319 ms | 0.319 ms | 0.319 ms | 1.00× / 1.00× |

The same folded walk now carries the divisor of a remainder or a `fmod`, in
either direction: a one-element operand is no longer built, and the sign fix
runs in the compute width. The result buffer is still the input's extent, so a
divisor that promotes the pair to a wider type falls back to the tensor walk.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| bf16 8192×4096 `remainder` by 3.0 | 0.285 ms | 0.161 ms | 0.163 ms | 0.57× / 1.01× |
| bf16 8192×4096 `fmod` by 3.0 | 0.278 ms | 0.162 ms | 0.163 ms | 0.59× / 1.01× |

### The angle of a pair

`atan2` was the last two-operand math call still walking a `TensorIterator`:
correct, but at bfloat16 it ran a per-element offset walk where the packed body
would do. Nothing about the angle needs to know where the element lives, so the
pair goes through the same packed path as `hypot` and `lerp`, with the float
wide form for every narrower or integral pair and the double form only when both
sides are double.

| case (3090) | before | after | reference | before / after |
|---|---|---|---|---|
| bf16 8192×4096 `atan2`, one buffer twice | 0.259 ms | 0.162 ms | 0.162 ms | 0.63× / 1.00× |

## Open

* Eight-bit between sixteen and a hundred and twenty-eight rows. A tensor-core
  pass was written and measured: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`,
  a block per activation batch, sixty-four output columns staged column-major in
  shared memory, reduction split across blocks with the partial sums combined
  afterwards. It is numerically right (0.0017 relative, round-off level) and
  slower: 39 to 69 µs against the library's 17 to 19 µs on a 4096 square, i.e.
  0.27× to 0.46×. Two reasons, both structural. `ldmatrix` has no eight-bit form
  on sm_89, so every fragment element is a scalar shared store, sixteen per
  sixteen-byte global load; and the warp budget caps a block at sixty-four
  columns, so the activation batch is dragged through memory once per strip.
  Beating the library here needs a 128×128 tiled warp-specialised kernel with a
  swizzled shared layout and pipelined copies, and the library is already at
  940 GB/s on the shapes that matter, so the ceiling for such a rewrite is
  matching the library, not beating it.

* Four-bit above sixteen rows, and the prefill side in general. The path there
  is decode to eight-bit, then a tensor-core product; the decode has to land in
  shared memory rather than registers.
* Nearest upsampling at a fractional factor. It has no whole run of identical
  outputs to store, so it writes one element per thread: a bf16 16×128×56×56
  plane to 84 takes 86 µs against the reference's 29 µs. A thread that covered a
  sixteen-byte run of the output row, gathering the six or so source elements
  that run repeats, would cut the store count by eight. Worth doing only where
  such a factor actually shows up, which is rare.
* A zero pad with two padded axes leaves a gap in the middle of the interior
  run, so it falls back to filling the whole output and copying the interior
  over it: a bf16 4096 square takes 175 µs against the reference's 125 µs
  (0.72×, parity in float32). Zeroing the border instead of the whole output
  would need a second stride level, which is the only case in the sweep that
  still sits under the reference after the run path.
* The full sweep reports the bf16 nearest case at 0.74× and the same case
  measures 1.64× when its family is run alone. Measuring seventy-nine families
  back to back leaves the allocator holding a different output block for every
  iteration of the last cases, so those rows quote a cold output buffer while
  the reference's caching allocator hands back the block it just wrote. Read the
  worst-first tail of a full sweep with that in mind.
* `bench_4090_llm.py` still reports the decomposed `silu(a) * b * u` chain as
  `swiglu`; the fused operator has its own row. The chain is three kernels by
  construction, so that row measures the decomposition, not the operator.

## A decode step against an eight-bit key and value cache

A decode step reads the cached sequence once and does two products per byte, so
its intensity is four flops per byte when four query heads share one cache head,
against the hundred and sixty-four the card pays for. It is bound by cache bytes
by a factor of forty, and the bytes are the thing to shrink: with 32 heads over 8
cache heads, 4096 cached keys are 16.8 MB as half precision and 8.4 MB as E4M3,
and 32768 keys are 134 MB against 67 MB, which is the difference between fitting
a long context on a 24 GB card and not.

Composing that out of an eight-bit product, a softmax and a weighted sum costs
about ten launches per layer, and at this size the fixed cost of those launches
is larger than the bytes they save through the narrow cache. So the reading has
to happen in one pass, which means one fused operator.

`_fp8_kv_attention` takes a query row `[batch, heads, 1, 128]`, E4M3 key and
value caches `[batch, heads/4, keys, 128]` and one float scale per cache head. A
block owns one cache head and a slice of the sequence, and its four warps are the
four query heads sharing that cache head, so a byte loaded once serves four
queries. Inside a tile the two products want opposite ownership -- a score is a
dot product over the head width, a weighted sum is a sum over keys per output dim
-- so the score pass gives a lane two whole keys and the accumulation pass gives
it four dims, the tile scores meeting in shared memory where two warp reductions
take the maximum and the total instead of one reduction per key. Key rows are
staged with a four-byte pad, which is what keeps two keys off the same bank;
value rows are staged tight, since the accumulation reads one contiguous row per
step.

Single calls, cache flushed from L2 before each, smallest of fifteen rounds:

| cached keys | narrow | GB/s | half precision | GB/s | ratio |
|---|---|---|---|---|---|
| 1024 | 13.3 µs | 158 | 17.4 µs | 241 | 1.31× |
| 4096 | 25.6 µs | 328 | 38.9 µs | 432 | 1.52× |
| 8192 | 38.9 µs | 431 | 63.5 µs | 529 | 1.63× |
| 16384 | 63.5 µs | 529 | 111.6 µs | 601 | 1.76× |
| 32768 | 112.6 µs | 596 | 209.9 µs | 639 | 1.86× |

Fitting the two ends gives a fixed cost of about 10 µs and a marginal 654 GB/s,
against 900 for a pure copy and 675 for the half-precision path, which reads
twice the bytes. The fixed part is the price of one call through the binding, not
of the kernel; in a layer it is already being paid by every other operator, so a
layer sees the marginal part alone.

The first version of this kernel reduced every score across the warp -- one
reduction per key, five shuffles each, no reuse -- and reached 456 GB/s marginal.
Giving the score pass whole keys per lane and leaving two reductions per tile is
what moved it to 654.

What that is worth inside a layer, at the 4096-key cache the decoder benchmark
holds: attention there is a shade over 24 µs, of which the cache read is 12.8 µs
once narrow, so a layer drops 2.6% from 461 µs at half precision, 3.9% from
307 µs at eight-bit weights and 6.2% from 195 µs at four-bit weights. The order
stands as before -- weights first, cache second -- because a narrow cache only
pays once the weights are already narrow.

Accuracy against a dequantized cache stays within 0.004 in bf16 from 1 to 4096
keys, and a memcheck run over the same lengths reports no errors. The test pins
the four cases a single length hides: a length that is not a whole number of
tiles, one long enough to be split and folded, one split where folding is the
identity, and a length shorter than a tile.

* The one-scale-per-head layout is what the kernel reads, so the quantizer that
  produces the cache has to give up per-key scales. A per-block layout would
  cost a multiply per score group; it is the obvious next step if accuracy on
  outliers turns out to matter.
* Not yet in the layer benchmark: the cache write of a new token is itself a
  narrow cast, so the end-to-end gain above is an accounting of the read alone.

## The weight layout decides whether the matrix pipe is reachable

The matrix pipe on this card multiplies an eight-bit weight only in one operand
order: the activation reduction-first and the weight output-first. A weight
stored reduction-first is therefore transposed whole before every call, and that
copy moves twice the weight per call. Nothing about the operands, the scales or
the answer changes; only the stride does.

Three shapes, the weight bytes in each, output-major against reduction-major
against the reference. Every figure is a cold single call, so each carries the
same per-call overhead:

| shape | MB | rows | reduction-major | output-major | reference |
|---|---|---|---|---|---|
| 4096→22016 | 86 | 1 | 141.3 µs | 140.3 µs | 188.4 µs |
| | | 8 | 164.9 | 141.2 | 188.4 |
| | | 16 | 233.5 | 141.3 | 189.4 |
| | | 20 | 350.2 | 142.3 | 190.5 |
| | | 512 | 512.0 | 287.6 | 351.2 |
| | | 2048 | 1298.4 | 1075.0 | 1180.7 |
| 11008→4096 | 43 | 1 | 74.8 | 72.7 | 125.1 |
| | | 16 | 98.3 | 73.6 | 126.0 |
| | | 20 | 150.5 | 72.7 | 127.0 |
| | | 512 | 264.2 | 163.8 | 228.2 |
| | | 2048 | 657.4 | 541.7 | 725.1 |
| 4096→4096 | 16 | 1 | 32.8 | 31.7 | 78.9 |
| | | 16 | 55.3 | 31.7 | 80.9 |
| | | 20 | 67.6 | 31.7 | 80.9 |
| | | 512 | 117.8 | 81.0 | 120.8 |
| | | 2048 | 260.1 | 209.9 | 311.3 |

Two regimes in one column. Below seventeen rows the reduction-major weight takes
the narrow weight-only product, which is bound by weight bytes at one to eight
rows and by arithmetic after that: at sixteen rows it spends sixteen multiplies
per weight byte at scalar rate, and the pipe, which stays bound by bytes, walks
past it. Above sixteen rows the reduction-major weight leaves the narrow product
and pays the transpose instead, which is where the 2.5× appears.

The same layer as before, with a fourth weight arrangement:

| rows | reference | bf16 | fp8 reduction-major | fp8 output-major | nvfp4 |
|---|---|---|---|---|---|
| 1 | 0.549 ms | 0.460 (1.19×) | 0.308 (1.79×) | 0.348 (1.58×) | 0.196 (2.81×) |
| 8 | 0.572 | 0.496 (1.15×) | 0.399 (1.43×) | 0.353 (1.62×) | 0.277 (2.06×) |
| 16 | 0.609 | 0.500 (1.22×) | 0.507 (1.20×) | 0.352 (1.73×) | 0.386 (1.58×) |
| 512 | 1.686 | 1.552 (1.09×) | 1.393 (1.21×) | 1.006 (1.68×) | — |
| 2048 | 6.374 | 5.539 (1.15×) | 3.824 (1.67×) | 3.424 (1.86×) | — |

So the arrangement to ship is not one arrangement: an output-major weight wins
from four rows up, and takes the sixteen-row and prefill layers from 1.20x and
1.21x to 1.73x and 1.68x. At a single row the narrow weight-only product still
leads, but by less than the first accounting credited.

The four-bit product is a different story: there is no four-bit pipe to hand the
weight to, so its packed layout stays.

### The host bill per call

A call repeated inside a loop, no cache flush, twenty repeats, dispatch timed on
the host without synchronising: 11.8 us for an output-major eight-bit product of
4096 by 22016, 15.3 us for the reduction-major view of the same bytes, 14.2 us
for a bf16 product of the same shape. The algorithm lookup is now kept per
descriptor set -- twenty integers covering the operand strides, both scale modes,
the epilogue, the accumulate flag and the alignment class of both scale words --
so the pipe no longer walks its algorithm table on every call. A hit costs one
comparison chain and no device work; a miss queries once and fills a slot.

What is left is argument marshalling and the descriptor objects, which the bf16
product pays too, so the single-row deficit was never seven microseconds of pipe
bookkeeping: the layer at one row reads 0.348 ms before the lookup was kept and
0.331 to 0.345 ms across repeats after, inside the run-to-run spread. The narrow
weight-only product therefore keeps a real, if small, lead at one row, and the
reason is the binding layer rather than the multiply.

## The lookup and the draw: roof and floor

Two operators in the decoding loop move one row of bytes per call and nothing
else: the embedding lookup gathers a row of the table per index, and the sampler
reads one row of logits per draw. Neither can be made faster than the bytes it
touches, so both are measured against the copy roof (917 GB/s on this card) and
against the launch floor -- 3.7 us for a bare kernel, 6.4 us for the smallest
call the binding can issue.

### The lookup is finished

bf16 table, 128256 x 4096 (1 GiB), indices drawn fresh in every round so a round
reads rows the previous one never touched:

| rows | MB | tp | GB/s | reference | GB/s |
|---|---|---|---|---|---|
| 1 | 0 | 9.5 us | — | 12.3 us | — |
| 256 | 2 | 9.2 us | 228 | 16.2 us | 130 |
| 4096 | 34 | 29.2 us | 1150 | 30.4 us | 1103 |
| 16384 | 134 | 294.7 us | 455 | 297.3 us | 451 |

Three regimes, and the operator is at the edge of all three. A single row is
floor-bound: the gather itself is under a microsecond and the call costs what
the launch costs. Two megabytes fit in L2, so the 4096-row gather runs at 1.15
TB/s, past the copy roof because it only reads. The 134 MB set leaves L2 and
lands on 455 GB/s -- half the copy roof, which is what random 8 KB rows out of a
1 GiB table are worth on this card -- and the reference lands on the same number
to within 1%. There is no headroom left in the lookup at any size.

### The draw was not, and now mostly is

The sampler used to run one block per row. The renormalization walked the row
with thread zero carrying the running sum and every element divided in place; a
128k draw cost 1.06 ms, 89% of it in that serial pass. Both masks were worse:
the exact top-k rescanned the row once per selected entry and the top-p walk
once per value tier, so a 128k draw with top_k=50 cost 3.92 ms.

The row is now cut into 2048-element chunks. An unmasked draw takes two passes:
one records each chunk's maximum and exponential sum, the second rebuilds the
row normalizer from those records, normalizes, prefix-sums and lets the one
block whose interval contains the draw write the index. A masked draw finds the
boundary with four byte passes over the ordered float key -- rank counts for
top-k, exponential mass for top-p -- and every block replays the recorded
histograms, so the passes share no mutable state and the tighter of the two
budgets wins once their buckets differ.

| case | rows | vocab | tp | reference | ratio |
|---|---|---|---|---|---|
| plain | 1 | 128256 | 14.6 us | 107.7 us | 7.36x |
| plain | 64 | 128256 | 34.5 | 213.0 | 6.17x |
| plain | 256 | 128256 | 285.8 | 1525.0 | 5.34x |
| top_k=5 | 1 | 128256 | 44.0 | 198.0 | 4.51x |
| top_k=50 | 1 | 4096 | 41.8 | 134.5 | 3.21x |
| top_k=50 | 1 | 32000 | 42.5 | 192.8 | 4.54x |
| top_k=50 | 1 | 128256 | 43.9 | 194.0 | 4.42x |
| top_k=50 | 8 | 128256 | 53.9 | 189.6 | 3.52x |
| top_k=50 | 64 | 128256 | 280.6 | 190.0 | 0.68x |
| top_p=0.9 | 1 | 128256 | 44.6 | 233.1 | 5.23x |
| top_p=0.9 | 64 | 128256 | 287.3 | 1943.0 | 6.76x |
| k50+p0.9 | 1 | 128256 | 51.8 | 192.5 | 3.72x |
| k50+p0.9 | 64 | 128256 | 353.7 | 188.9 | 0.53x |

A single draw is 4 to 7 times the reference everywhere. The 1x128256 masked draw
spends 42.5 us of its 43.9 us in seven launches: the first byte pass 16.3 us,
the sum 5.7, the three narrower byte passes 5.1/4.5/4.4, the draw itself 3.2,
the statistics 2.1 and the uniform 1.3 -- three launches of floor would already
be 11 us, so the remaining room is the histogram, not the parallelism.

Wide batches are where it loses. At 64 rows the same seven passes cost 138.9 +
37.9 + 32.8 + 30.9 + 24.8 + 21.4 + 13.0 us, and the first byte pass alone is
138.9 us for a 33 MB read. Measured in isolation on the same shape, the read is
9.9 us, the read plus a shared-memory histogram is 142.1 us, and the same
histogram aimed at global memory instead is 442.4 us: one shared-memory atomic
per element costs fourteen reads on this card, because the top byte of a logit
lands in only a few bins and those bins serialise. A copy of the histogram per
warp, so atomics only ever collide inside a warp, takes that pass to 63.1 us --
2.25x cheaper and still six reads -- which would put the 64-row masked draw at
about 0.84x the reference rather than 0.68x. Fusing the four byte passes into one
would pay the atomic cost four times over, so the passes stay separate: the wide
masked draw only passes the reference once the pass count itself comes down.

## What the prefill layer is made of

Two thousand and forty-eight rows, eight-bit weights, output-major, cache of
four thousand and ninety-six, each stage timed on its own:

| stage | ms | TFLOP/s |
|---|---|---|
| q_proj | 0.258 | 266 |
| k_proj | 0.101 | 170 |
| v_proj | 0.100 | 171 |
| o_proj | 0.257 | 267 |
| gate_up (4096 by 22016) | 1.366 | 270 |
| down (11008 by 4096) | 0.680 | 272 |
| attention (bf16, no mask) | 0.941 | 146 |
| six products | 2.763 | 261 |

The layer reads 3.42 ms end to end, so the products are four fifths of it and
attention most of the rest; norms and the gated multiply are the loose change.

Two things follow. First, the algorithm space is exhausted: the pipe's first
suggestion was the fastest of the eight it offers at all three shapes, within
one percent, so asking for more results and picking by trial buys nothing. The
absolute rates those suggestions reach are 320 TFLOP/s on the 22016-wide shape
and 300 on the square one, measured cold; in the warm layer loop the same
products read 266 to 272. Second, 261 TFLOP/s is forty percent of the dense
eight-bit peak, and the same shapes in half precision land at forty-three
percent of the half-precision peak, so the shortfall is the card holding these
shapes at four tenths of peak rather than a defect of one side.

The narrow products are the exception: at an output width of 1024 the rate drops
to 170 TFLOP/s, which is two waves of tiles for the whole grid. That is worth
0.2 ms of the layer at this row count.

So the prefill budget is products first, attention second, and the width-1024
projections are the only product stage whose rate sits below the rest.

### Attention does not care which route it is given

The tiled four-warp schedule is gated on half precision and on a query block
that is a multiple of sixty-four, which suggested that opening the gate would
hand bf16 the fused path. It does not: every arrangement lands on the same rate.

| query x context | precision | grouping | ms | TFLOP/s |
|---|---|---|---|---|
| 2048 x 4096 | bf16 | 32 over 8 | 0.943 | 145.7 |
| 2048 x 4096 | bf16 | none | 0.951 | 144.5 |
| 2048 x 4096 | fp16 | 32 over 8 | 0.944 | 145.6 |
| 2048 x 4096 | fp16 | none | 0.952 | 144.3 |
| 2048 square | fp16 | none | 0.487 | 141.0 |
| 4096 square | bf16 | none | 1.848 | 148.7 |
| 4096 square | fp16 | none | 1.851 | 148.5 |

The last four rows are the gate-open cases, and they are no faster than the ones
the gate rejects, so precision and grouping are not what holds attention back.

The shape of the shared buffer is: 72.75 kB, which is three quarters of the
hundred kilobytes one block may claim, so a second block never fits and the
multiprocessor runs one block of four warps -- a hundred and twenty-eight
threads of a possible fifteen hundred and thirty-six. The tensor cores are then
issue-starved no matter how the tiles are cut. Splitting the key tile between two
warp groups inside one block keeps the same footprint and doubles the warps that
can reach the cores, which is the next move here; nothing about the element type
or the grouping has to change.

## Short scans

`cumsum`, `cumprod`, `cummax` and `logcumsumexp` share one entry point, and a
row short enough to finish inside a single launch had been going through the
tree route: cast to float, scan, cast back. Three launches to move 32 KB.

One block now scans rows up to sixteen thousand elements, with thread totals
folded by warp shuffle and the sixteen warp totals folded by the first warp --
two barriers per tile, and whole tiles keep their running prefixes in registers
so only the partial tile takes the predicated path. bf16 on the 4090:

| case | tp | reference | ratio |
|---|---|---|---|
| 1x4096 | 6.0 us | 11.2 us | 1.86x |
| 1x8192 | 6.2 | 11.1 | 1.80x |
| 1x16000 | 7.5 | 11.1 | 1.48x |
| 64x4096 | 9.4 | 17.7 | 1.89x |
| 1x32000 | 16.6 | 11.1 | 0.67x |
| 1x128256 | 23.6 | 15.5 | 0.66x |

Wider rows still lose, and for a stated reason: one multiprocessor drains a row
at a fixed instruction rate, so the three-launch wide route is cheaper past
sixteen thousand elements. The two things that would move that limit are a
single-launch scan with a decoupled lookback, and sixteen-byte loads in the
block pass. Until one of them lands, vocabulary-sized scans stay behind.

### The narrow walk is at the floor of its own pattern

The weight walk reads a short run out of each of the four thousand weight rows,
with the row stride in between, so it never reaches the sequential roof. A
standalone kernel that only sums those bytes, cold, reads 86 MB in 134.1 us --
672 GB/s -- and takes the same time whether a block covers 128 bytes of each row
or 4096:

| bytes per row | us | GB/s |
|---|---|---|
| 1024 (cols4) | 134.1 | 672 |
| 2048 (cols8) | 135.2 | 667 |
| 4096 (cols16) | 138.2 | 652 |

Adding the decode, the multiply and the shared-memory combine to that gather
costs four microseconds: 134.1 to 138.2. The arithmetic is free at this width;
the pattern is the bill. The real call reads 141.3 us for the same 86 MB, which
is 610 GB/s once three launches and a partial buffer are inside the number.

The eight-columns-per-lane variant therefore buys almost nothing: it fits the
register budget at four rows or fewer, moves the two-row walk from 164.9 to
150.5 us and leaves the one-row walk where it was, at 141 to 142 us. It was not
kept. What follows is that this stage can only get faster by moving fewer weight
bytes -- which is what the four-bit packing already does -- not by tiling the
read differently.

### Wide rows: packets first, then a lookback

The one-block walk above stops paying at sixteen thousand elements because a
single multiprocessor drains a row at a fixed instruction rate. Two changes
remove that ceiling without adding a launch.

The first is a packed walk: a thread moves a whole sixteen-byte packet per pass
instead of one element, so a pass costs one load and one store for sixteen
bytes rather than eight of each. Prefixes stay in registers, and each tile
folds its total into a block-wide carry, so the accumulation order is still the
element order.

The second covers the rows the packed walk cannot reach. A row past the packed
ceiling is cut into one tile per block; each block folds its tile, publishes
the tile total, and then walks backwards over the predecessors that have
published, stopping at the first inclusive prefix. The whole row costs one
launch and one pass over its own bytes, where the three-launch route spends two
widening copies on a half precision source. Each published word carries a
stamp, so a leftover from an earlier launch is never read as this one's.

The packed ceiling is per type. A type the three-launch route widens packs up
to sixteen thousand elements, a type it scans directly only up to eight
thousand, where its single launch is already at the floor; above that the flat
route is left to it. Measured on the 3090, bf16 rows, long loop per call:

| case | tp | reference | ratio |
|---|---|---|---|
| 1x4096 | 3.1 us | 5.8 us | 1.87x |
| 1x8192 | 3.1 | 5.8 | 1.86x |
| 1x16000 | 3.9 | 6.0 | 1.55x |
| 1x32000 | 4.8 | 5.9 | 1.22x |
| 1x65536 | 5.8 | 6.1 | 1.04x |
| 1x128256 | 6.7 | 6.6 | 0.98x |

and fp32, where the flat route is one launch already:

| case | tp | reference | ratio |
|---|---|---|---|
| 1x4096 | 3.0 us | 4.3 us | 1.42x |
| 1x8192 | 3.9 | 4.4 | 1.15x |
| 1x16000 | 4.3 | 4.3 | 1.00x |
| 1x32000 | 4.5 | 4.5 | 1.01x |
| 1x65536 | 4.9 | 5.0 | 1.00x |
| 1x128256 | 5.6 | 5.6 | 1.00x |

Before the lookback the same bf16 rows read 0.94x at 32000, 0.63x at 65536 and
0.69x at 128256: one block could not keep up, and the three launches with two
casts could not be avoided. The lookback moves those rows to 1.22x, 1.04x and
0.98x. What is left at vocabulary length is the launch itself, not the walk:
the row is 256 KB in and 256 KB out, a quarter of a microsecond of traffic
behind a five to six microsecond call, so both sides sit on the same floor.

The microbenchmark behind the ceiling is worth keeping in mind: a single block
scanning in place measures 25 to 31 GB/s of traffic, while a cold copy of the
same bytes runs at 900. One processor is the whole constraint, which is why the
answer to a wide row is more blocks and not wider loads.
