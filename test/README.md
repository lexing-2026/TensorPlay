# Test suite layout

`test/` is organised the same way the library is: the operator semantics live
at the top level, and everything tied to one subsystem lives in a directory
named after that subsystem.  A file name says what the file covers, not which
component happens to implement it.

## Directories

| Directory | Files | Covers |
| --- | ---: | --- |
| `autograd/` | 35 | reverse-mode rules, gradcheck, higher-order derivatives, saved-tensor behaviour |
| `nn/` | 51 | modules, layers, functional forms, parameter and buffer contracts |
| `quantization/` | 27 | quantized dtypes, observers, packed parameters, quantized kernels |
| `stax/` | 64 | the tracing front end: lowering, graph passes, code generation |
| `cuda/` | 42 | device-side kernels and the CUDA runtime surface |
| `cpu/` | 7 | CPU kernel paths, allocator, layout and reference formulas |
| `mps/` | 3 | the Metal backend |
| `vulkan/` | 3 | the Vulkan backend, including its quantized and random paths |
| `fx/` | 17 | symbolic tracing and graph transforms |
| `distributed/` | 218 | collectives, process groups, stores, rendezvous, checkpoint I/O, planning, metadata and staging, comm hooks, model averaging, joins, distributed tensors, layouts and local shard groups, explicit sharded tensors, tensor-parallel styles, local function mapping, sequence load balancing, distributed optimizers, communication debugging, module tracking, the elastic launcher, events, metrics and error reporting, store synchronization, timing utilities, RPC options and serialization, stage backward helpers, graph outlining, elastic log destinations, worker control sockets, health checks, remote reference proxies, agent rank assignment, local watchdog and health checks, pipeline stage execution, server-side profiling, RPC runtime state, process-group lifecycle, placement propagation helpers, flight-recorder trace analysis, the debug server, trace database construction, placement-combination validation, context-parallel sharding rules, name-keyed optimizer state, sharded gradient scaling, optimizer-in-backward wrappers, activation-checkpoint wrappers, generated remote-module templates, checkpoint stream extensions, fsspec-backed checkpoints, module-statistics graphs, experimental checkpoint barriers and checkpointers, automatic wrapping policies and module selection helpers, execution-order tracking, activation-checkpoint selection, file-based elastic timers, sharded-parameter memory tracking, checkpoint process plumbing, DDP--ZeRO overlap hooks, the debug frontend, integer-tuple arithmetic, gradient quantisation hooks, flat parameters, chunk sharding, shard registries, sharding visualisation, quantised checkpoint reads, sharding policies, remote modules, replicate wrappers, plan construction, safetensors consolidation, shard utilities, device meshes, local rank simulation helpers, simulated collective emulation, symmetric-memory rendezvous, ZeRO optimiser partitioning and overlap bookkeeping, elastic store bootstrap and launch macros, checkpointer factory wiring, tensor shape/placement maths, explicit shard metadata and plans, placement-rule strategy expansion, pipeline metadata and rank mappings, placement-combination validation, loss-parallel reduction and operand helpers, memory-tracker accounting and rendering, FSDP configuration records, the in-process key-value store rendezvous stub, mesh slicing and rank-coordinate helpers, FSDP state-dict hook helpers, and grouped parameter state and grouping helpers, and parameter metadata and storage helpers, and composable fully sharded module wrappers and state delegation, and functional-collective eager completion and async wrapping, distributed tensor API helper normalisation, context-parallel ring attention helpers, and tensor-parallel graph transformation helpers |
| `quantum/` | 12 | quantum-circuit tensors and gates |
| `ao/` | 8 | architecture-optimisation entry points |
| `lumen/` | 8 | the Lumen backend |
| `metrics/` | 8 | stateful metrics, functional forms, curves and remote-sensing metrics |
| `loss/` | 8 | loss functions, reductions and their backward |
| `audio/` | 5 | encoders/decoders, waveforms, short-time transforms and datasets |
| `snn/` | 5 | spiking-network layers and training loops |
| `complex_tensor/` | 3 | complex-valued construction and views |
| `cpp_extensions/` | 6 | compiled-extension loading and ABI checks |
| `fft/` | 3 | transform lengths, batches and gradients |
| `vision/` | 3 | image codecs, batched IO and resize/upsample paths |
| `out_destination/` | 13 | `out=` and destination-writing overloads |
| `serialization/` | 2 | archive formats and cross-process loading |
| `random/` | 3 | generator state, reproducibility and in-place sampling |
| `foreach/` | 2 | batched foreach entry points |
| `optim/` | 3 | optimizer contracts, update rules, and state dictionaries |
| `distributions/` | 5 | distribution semantics and sampling |
| `numpy_compat/` | 8 | array-protocol and NumPy interop, linear algebra, Fourier transforms, indexing, shapes, statistics |
| `export/` | 1 | exported-program surface |
| `onnx/` | 2 | graph export and operator mapping |
| `package/` | 3 | packaged programs and their loaders |
| `profiler/` | 2 | trace collection and event statistics |
| `higher_order_ops/` | 1 | transforms over transforms |
| `transforms/` | 3 | vectorizing maps, eager function transforms, and axis-named rearrangement |
| `custom_operator/` | 2 | operator registration from Python |
| `data/`, `expect/`, `cpp/` | — | fixtures, expected-output data and C++ sources |

## Top-level operator suites

The top level keeps the operator suites that cut across subsystems, named after
the operator family they cover.  They are the suites a CI shard can copy into
a flat directory and run unchanged.

| Family | Representative files |
| --- | --- |
| tensor creation and placement | `test_tensor_creation_ops.py`, `test_from_file.py`, `test_meta_device.py`, `test_tensor_device.py`, `test_tensor_to_memory_format.py` |
| dtype and promotion | `test_type_promotion.py`, `test_dtype.py`, `test_reduced_width_formula_native.py`, `test_sym_scalar_native.py` |
| binary arithmetic | `test_binary_arithmetic.py`, `test_arith_alias_native.py`, `test_inplace_binary_native.py`, `test_pointwise.py` |
| reductions | `test_reductions.py`, `test_nan_reductions.py`, `test_statistical.py`, `test_cov_corrcoef_native.py` |
| indexing and views | `test_indexing.py`, `test_view_ops.py`, `test_view_rebase.py`, `test_masked.py`, `test_nested.py` |
| ordering and selection | `test_sort_semantics.py`, `test_sort_native.py`, `test_topk_semantics.py`, `test_topk_native.py`, `test_kthvalue_native.py`, `test_median_native.py`, `test_mode_native.py`, `test_searchsorted_bucketize.py` |
| unique and bucketization | `test_unique_native.py`, `test_unique_dim.py`, `test_searchsorted_bucketize.py` |
| scatter and segment | `test_scatter_reduce_semantics.py`, `test_scatter_reduce_native.py`, `test_segment_reduce.py` |
| linear algebra | `test_linalg_native.py`, `test_legacy_linalg.py`, `test_matmul.py`, `test_matmul_ops.py`, `test_mm_3.py`, `test_scaled_mm.py`, `test_blas_strides_and_dtypes.py`, `test_strided_add.py` |
| special functions | `test_special_native.py`, `test_special_bessel_airy.py`, `test_special_polynomials.py`, `test_special_sinc_expit.py`, `test_incomplete_gamma.py`, `test_erf_accuracy.py` |
| shape and layout | `test_shape_funcs.py`, `test_shape_prop_native.py`, `test_transpose_behavior.py`, `test_channels_last_contiguity.py`, `test_zero_stride_pointwise.py` |
| in-place and aliasing | `test_inplace_ops.py`, `test_mutable_return_alias_native.py`, `test_neg_view_deferred_native.py`, `test_lazy_clone_cow_native.py` |
| sparse and sets | `test_sparse.py`, `test_compressed_sparse_constructors.py`, `test_set_native.py` |
| convolution and pooling | `test_grid_sampler.py`, `test_max_unpool.py`, `test_fractional_max_pool.py` |
| activation and thresholding | `test_shrink.py`, `test_relu_inplace.py`, `test_sgn.py` |
| operator coverage sweeps | `test_op_coverage.py`, `test_ops.py`, `test_native_ops.py`, `test_native_composite_ops.py`, `test_native_source_ops.py`, `test_prev_kernel_less_ops.py`, `test_dead_end_bridge_kernels.py`, `test_kernel_contract_fixes.py` |
| Python and dispatch surface | `test_python_tensor.py`, `test_python_dispatch.py`, `test_python_package.py`, `test_public_surface.py`, `test_tensor_methods.py`, `test_schema_check_mode.py`, `test_functionalization.py` |
| infrastructure self-checks | `test_testing_infra.py`, `test_module_contracts.py`, `test_optimizer_contracts.py` |

Files ending in `_native.py` exercise a native kernel directly (values,
dtypes, corners and gradients).  Semantics suites without that suffix pin the
operator's contract and use an independent reference computed from NumPy or
plain Python.

## Running

```bash
pytest test/ -q                              # the whole tree
pytest test/cuda -q                          # one backend
pytest test/test_binary_arithmetic.py -q     # one operator suite
```

The standard CI shards do not install a reference framework.  A file listed in
a shard is copied alone into a flat directory and run with
`--import-mode=importlib --rootdir .`, so it must be self-contained: no
relative imports, no fixtures from a sibling directory, and no dependency on
its own path.  Files that compare against an external framework stay out of
those shards.

## Adding a suite

1. Put operator-level coverage at the top level and subsystem coverage in the
   matching directory; name the file after the behaviour, not the ticket.
2. Compute expectations locally (NumPy, a recurrence, or a hand-worked value).
   A test that calls an external framework as an oracle cannot run in CI.
3. Keep the file independent of the working directory and of repository
   fixtures; write any temporary data with `tempfile`.
4. Add the file to the relevant shard in `.github/workflows/_binary-build-test.yml`
   and keep the shard lists in `pull.yml`, `trunk.yml` and `nightly.yml` in sync.
