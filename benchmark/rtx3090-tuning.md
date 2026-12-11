# RTX 3090 tuning: measured state

Reference machine: RTX 3090 24 GB (Ampere, sm_86), driver 595.99.02, CUDA 13.0,
30 GB host memory. Every ratio below is against the same call in the reference
framework on the same machine, best of repeated launches.

## What the card delivers

| | nominal | measured |
|---|---|---|
| bf16 tensor core | 71 TF/s | 63.6 TF/s (4096³, library) |
| int8 tensor core | 142 TOPS | 65.7 TOPS (`_int_mm`, 4096³) |
| HBM | 936 GB/s | 840 GB/s (copy) |
| L2 | — | 6 MB |

The int8 rate is the one that stands out: the same library product that reaches
90% of the bf16 nameplate gets 46% of the int8 nameplate, so an eight-bit
product here is worth roughly the same wall time as a bf16 one. The gain of an
eight-bit weight is memory traffic, not arithmetic. There is no fp8 or four-bit
multiply-accumulate instruction on this part, so those weight formats are
storage plus a decode in the kernel.

## Changes

| commit | what |
|---|---|
| `d5bf32e8` | wide softmax row reads its row through the caching hint on the first pass; block width chosen by an occupancy probe |
| `4a6ed1e6` | eight-bit weight-only product gets a tensor-core path for batches of 32 rows and up |
| `96cb8b51` | fractional-scale nearest upsample covers a four-column packet per thread |

## Softmax, bf16

The row kernel folds every chunk of a long row into an online (max, sum) pair,
so the moments cost one read; the output pass then re-reads the row and writes
it. Both reads carried the streaming hint, which evicts the line the first pass
just filled, so the second pass always came back to memory. With the first read
on the cache-global hint a vocabulary row drops 7% on the part with 72 MB of L2
(1710 → 1588 us); on this part the 6 MB of L2 holds one block's row at most, so
the same row is 1889 us against 2396 us for the reference — 1.27×, and the ratio
comes from the single-pass moments rather than from residency.

| shape | softmax | log_softmax |
|---|---|---|
| 2048×4096 | 43.0 / 77.6 us = 1.80× | 43.0 / 71.7 us = 1.67× |
| 2048×32000 | 318.5 / 447.5 us = 1.41× | 317.4 / 423.9 us = 1.34× |
| 2048×128256 | 1889 / 2396 us = 1.27× | 1888 / 2377 us = 1.26× |
| 8192×32000 | 1254 / 1793 us = 1.43× | 1249 / 1690 us = 1.35× |
| 1×4096 | 6.2 / 7.2 us = 1.15× | 6.1 / 7.0 us = 1.14× |
| 1×128256 | 12.1 / 30.9 us = 2.56× | 10.7 / 20.9 us = 1.95× |
| 4×128256 | 12.9 / 31.0 us = 2.40× | 11.7 / 21.0 us = 1.81× |
| 8×128256 | 14.4 / 31.2 us = 2.16× | 13.1 / 21.2 us = 1.62× |

The block width used to be a function of the row count alone: a launch with
fewer than two rows per SM asked for 1024 threads. An accumulation in double
spends too many registers across the moments pass for either width the
heuristic could ask for, and every odd row past 16384 elements was refused
outright — a hard launch error, not a slow path. The width now walks down from
the request through the occupancy probe, cached per instantiation and device, so
the widest block that the compiled kernel can actually launch wins.

## Operator sweep, bf16

Ratios against the reference, 2048×4096 and 1×4096.

| operator | 2048×4096 | 1×4096 |
|---|---|---|
| rms_norm | 1.20× | 1.16× |
| layer_norm | 1.12× | 1.37× |
| softmax | 1.80× | 1.15× |
| log_softmax | 1.67× | 1.14× |
| silu | 1.02× | 1.01× |
| gelu | 1.05× | 1.00× |
| add | 1.02× | 1.17× |
| mul | 1.00× | 1.04× |
| exp | 1.02× | 1.16× |
| masked_fill | 1.50× | 1.30× |
| argmax | 1.19× | 1.15× |
| cumsum | 2.45× | — |
| topk(64) | 1.10× | — |

At the vocabulary width, 2048 rows: cross entropy 1894 / 2394 us = 1.26×,
softmax 1.27×, masked fill 1.50×, topk(64) 1.02×, argmax 625 / 615 us = 0.98×.
With a single row: softmax 2.56×, topk(64) 1.28×, argmax 1.04×, cross entropy
17.4 / 26.0 us = 1.49×.

A row over the vocabulary used to be one block draining one SM: 256 kB at a
single SM's share of memory bandwidth is about 23 us, and that was the whole
measurement. The row is now cut into up to 32 tiles over blocks. Two launches
carry it — the first folds each tile's online pair and leaves the tile's
unnormalized values in the output, the second folds the tiles' pairs into the row
pair and rescales each tile by its own factor. Every block derives the same row
pair from the same few hundred bytes of cached statistics, so no cross-block
handshake is needed, and the rescale pass reads the output back warm in L2 rather
than re-reading the input. The split only engages when a row is at least 128 kB
of input, below which one block already saturates its own share of the bus and
the extra launch costs more than it saves.

## Eight-bit weight-only product

`_weight_int8pack_mm` walks one output column per block: the weight streams once
and the columns stay independent. That is the right shape below a couple of
warps, and it is why the single-row path is 6× the reference. A wide batch
breaks it — each column re-reads the whole activation matrix and no tensor core
runs — so a 2048-row batch against a 4096×4096 weight used to move at
1.4 TFLOP/s.

From 32 rows on the weight goes out as a bf16 tile, one column chunk at a time,
and the product is handed to the library with each chunk's columns landing on
their own block of the row-strided output. The tile carries the precision a
tensor-core weight-only product works in anyway; the narrow path keeps its float
accumulation.

| shape | before | after | reference | after vs reference |
|---|---|---|---|---|
| 1×4096×4096 | 31.7 us | 31.7 us | 202.8 us | 6.4× |
| 32×4096×4096 | 2.41 ms | 165.9 us | 2.41 ms | 14.5× |
| 2048×4096×4096 | 50.9 ms | 1.20 ms | 122.9 ms | 101.9× |
| 2048×4096×11008 | 125.8 ms | 3.42 ms | 327.5 ms | 95.7× |

The wide path runs at 57.0 TFLOP/s on the 4096-wide weight, which is 86% of the
packed bf16 product of the same shape (63.9 TFLOP/s) with the tile formation
inside the same call. The 11008-wide weight loses a few points to the chunk
boundary and lands at 49–55 TFLOP/s.

## Nearest upsample, bf16

The integer-scale paths write whole runs and stay well ahead. The fractional
step used to leave one thread per output element: an index computation per
element, two-byte stores, single-element gathers. A step repeats one input value
over a run of outputs, so four adjacent outputs span at most four inputs — a
thread now covers that packet, sizes its gather span once, and stores the packet
with one 8-byte or 16-byte access. The (row, packet) index is flattened across
the grid, because at 84 output columns a row holds 21 packets and a per-row
block would leave four lanes in five idle.

| shape | before | after | reference |
|---|---|---|---|
| 64×64×56×56 → 84×84 (fractional) | 312 us = 0.58× | 108 us = 1.68× | 182 us |
| 8×256×64×64 → 128×128 (integer) | 105 us = 1.46× | unchanged | 154 us |
| 64×64×32×32 → 64×64 (integer) | 54 us = 1.47× | unchanged | 80 us |
| 4×512×28×28 → 56×56 (integer) | 24 us = 1.65× | unchanged | 39 us |

## Bin histogram

A count histogram over a narrow bin space spends its time on same-bin
collisions: a warp's lanes keep hitting one address and the on-chip adds
serialize. Each warp now owns a private replica of the bins, and inside a warp
the lanes holding the same bin are collapsed by a lane match, so one add per
distinct bin per step replaces up to a full warp of them. The replicas stay on
chip and only the folded per-bin totals reach global memory. A wide bin space is
left on the single-replica path — over a few thousand bins the match costs more
than the collisions it removes, and replicas there would only add clearing and
folding work. The pass also no longer launches one block per 256 elements: the
adds are atomic-bound, not bandwidth-bound, so two blocks per SM saturate them
while paying a fraction of the histogram clearing.

| case | before | after | reference |
|---|---|---|---|
| 2M elements, 8 bins | 114 us = 0.80× | 58 us = 2.24× | 131 us |
| 2M elements, 1000 bins | 68 us = 1.03× | 67 us = 1.02× | 68 us |
| 2M elements, 4000 bins | 85 us = 1.11× | 86 us = 1.03× | 88 us |
| 8M elements, 1000 bins | 183 us = 1.05× | 186 us = 1.01× | 188 us |
| 0.5M elements, 1000 bins | 39 us = 1.00× | 31 us = 1.27× | 39 us |

Exact bin agreement with the reference holds on every case above, including the
zero-length input, a single-valued input, a bin at the top of the range, and
both weight precisions.

## Open

- One-row cross entropy over the vocabulary is at 1.49×; the residual is the
  launch pair plus the vocabulary read, and only one passes above 128 kB of row.
- The eight-bit product still forms the bf16 tile on every call. A weight held
  across tokens pays that pass once per call today.
- `cumsum` rows above are the 2048×4096 case only: the working tree was carrying
  an in-flight rewrite of the scan kernels while these numbers were taken, and
  the single-row scan aborted the process.
- Four-bit weight-only already has a direct tensor-core product on this part
  (its packed layout is required by the op), so it does not share the gap the
  eight-bit path just closed.
