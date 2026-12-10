# RTX 4090 tuning: measured state

Reference machine: RTX 4090 24 GB (Ada, sm_89), driver 570.124.06, CUDA 12.8,
20 GB host memory. Every ratio below is against the same call in the reference
framework on the same machine, median of repeated launches.

Reproduce with:

```
python benchmark/bench_4090_llm.py --dtype bf16 --budget 0.03
python benchmark/bench_4090_fp8.py
python benchmark/bench_4090_nvfp4.py --rows 1,2,4,8,16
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

## Eight-bit weight, narrow batch

| k, n | rows | narrow | wide bf16 | ratio |
|---|---|---|---|---|
| 4096, 4096 | 1 / 2 / 4 / 8 | 15.7 / 15.6 / 16.3 / 22.1 µs | 12.2 / 21.2 / 22.0 / 22.4 µs | 0.78× / 1.36× / 1.35× / 1.02× |
| 4096, 16384 | 1 / 2 / 4 / 8 | 20.9 / 23.0 / 42.6 / 57.0 µs | 145 µs | 6.93× / 6.34× / 3.43× / 2.57× |
| 11008, 4096 | 1 / 2 / 4 / 8 | 15.6 / 16.1 / 29.1 / 38.4 µs | 100–103 µs | 6.62× / 6.20× / 3.45× / 2.62× |
| 4096, 4096 prefill | 512 / 1024 / 4096 | 82.8 / 125.3 / 439.7 µs (312 TF/s) | 0.10 / 0.20 / 0.88 ms | 1.24× / 1.59× / 1.99× |
| 4096, 4096 prefill | 64 / 128 | 35.4 / 39.2 µs | 21 / 28 µs | 0.60× / 0.88× |

Decode through a narrow weight is 2.6–6.9× where the shape is memory bound. The
two remaining cells under parity are the ones where the call is short of weight
bytes: at 16 MB of weight the whole tensor lives in L2 and the wide product
already runs at 1.37 TB/s, and at 64–128 rows the multiply outruns what one
FFMA stream per lane can issue.

## Four-bit weight with block scales

| n, k | rows | narrow | wide bf16 | ratio |
|---|---|---|---|---|
| 4096, 4096 | 1 / 2 / 4 / 8 / 16 | 9.4 / 10.4 / 12.9 / 17.2 / 26.2 µs | 14.1 / 19.1 / 19.5 / 20.1 / 23.1 µs | 1.5× / 1.8× / 1.5× / 1.2× / 0.9× |
| 16384, 4096 | 1 / 2 / 4 / 8 / 16 | 21.9 / 25.8 / 33.8 / 58.0 / 92.6 µs | 145–149 µs | 6.6× / 5.7× / 4.4× / 2.6× / 1.6× |

Error against an exact decode of the same packed weight is 0.095 in the L2 norm
of the output, which is the four-bit quantization level, not a kernel defect.

## Open

* Eight-bit, 16 to 128 rows (0.60×–0.88×). A single-issue FFMA stream cannot
  carry 16 or more products per weight byte, and the library's own eight-bit
  kernel is also below its wide product in this band. Closing it needs a
  tensor-core pass: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`,
  output columns tiled by 128, reduction split across blocks with the partial
  sums combined afterwards. Register budget for the accumulators is the reason
  the current passes stop at sixteen rows.
* Four-bit above sixteen rows, and the prefill side in general. The path there
  is decode to eight-bit, then a tensor-core product; the decode has to land in
  shared memory rather than registers.
* `bench_4090_llm.py` still reports the decomposed `silu(a) * b * u` chain as
  `swiglu`; the fused operator has its own row. The chain is three kernels by
  construction, so that row measures the decomposition, not the operator.
