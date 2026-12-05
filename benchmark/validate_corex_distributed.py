#!/usr/bin/env python3
"""Collective acceptance for the 天数智芯 Iluvatar (CoreX) backend.

The numerical script answers "is the arithmetic right".  This one answers "do
the process groups work", which is a separate question: the collectives reach
the vendor's own library through a CUDA-named header, and a build that links
but never enqueues a collective would still pass a forward/backward run.

Two process groups are exercised:

* **gloo** over TCP with two or more CPU processes.  This covers rendezvous,
  the store, the collective dispatch and the CPU reduction path with more than
  one participant, which a single device cannot do for NCCL.
* **nccl** on the device.  The CoreX runtime exposes its collective library
  under the CUDA spelling (``libnccl.so``), so the same ``ProcessGroupNCCL``
  bindings serve it.  The validation host carries one Iluvatar part, so the
  communicator is created with a single rank: that still runs the unique-id
  exchange, communicator creation, stream association and every collective
  entry point, and it is what CI on a single-card machine can check.

    python3 benchmark/validate_corex_distributed.py
    python3 benchmark/validate_corex_distributed.py --gloo-world-size 3
    python3 benchmark/validate_corex_distributed.py --skip-nccl

The exit status is non-zero when any case fails.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile

import numpy as np

import tensorplay as tp

TOL = {
    tp.float32: 1e-06,
    tp.float16: 1e-03,
    tp.bfloat16: 8e-03,
}


def check(failures: list[int], name: str, err: float, tol: float,
          note: str = "") -> None:
    ok = err <= tol
    if not ok:
        failures.append(1)
    verdict = "ok" if ok else "FAIL"
    print(f"{name:<34} {err:>10.3e}  tol {tol:<9.1e} {verdict:<5} {note}",
          flush=True)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def tensor_of(values, dtype, device):
    return tp.tensor(np.asarray(values, dtype=np.float32), dtype=dtype,
                     device=device)


def max_abs_error(tensor, expected) -> float:
    value = tensor.cpu()
    if value.dtype == tp.bfloat16:
        value = value.float()
    return float(np.max(np.abs(value.numpy() - expected)))


# ---------------------------------------------------------------------------
# gloo: one worker process per rank
# ---------------------------------------------------------------------------
def run_gloo_worker(rank: int, world_size: int, init_method: str) -> int:
    dist = tp.distributed
    failures: list[int] = []
    dist.init_process_group(backend="gloo", init_method=init_method,
                            world_size=world_size, rank=rank)
    try:
        # Sum across ranks: every rank contributes its own value.
        x = tensor_of(np.full((4, 5), rank + 1), tp.float32, "cpu")
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        want = world_size * (world_size + 1) / 2
        check(failures, f"gloo[{rank}] all_reduce sum",
              max_abs_error(x, want), TOL[tp.float32])

        # A non-sum reduction takes the other reduction-op mapping.
        x = tensor_of(np.full((3,), rank + 1), tp.float32, "cpu")
        dist.all_reduce(x, op=dist.ReduceOp.MAX)
        check(failures, f"gloo[{rank}] all_reduce max",
              max_abs_error(x, world_size), TOL[tp.float32])

        # Broadcast from rank 0 reaches every rank unchanged.
        b = tensor_of(np.zeros(6), tp.float32, "cpu")
        if rank == 0:
            b = tensor_of(np.arange(6), tp.float32, "cpu")
        dist.broadcast(b, src=0)
        check(failures, f"gloo[{rank}] broadcast",
              max_abs_error(b, np.arange(6, dtype=np.float32)), TOL[tp.float32])

        # Every rank's own block lands at its index in the gathered list.
        outs = [tensor_of(np.zeros(2), tp.float32, "cpu")
                for _ in range(world_size)]
        dist.all_gather(outs, tensor_of(np.full((2,), rank), tp.float32, "cpu"))
        got = np.concatenate([out.numpy().reshape(-1) for out in outs])
        want = np.repeat(np.arange(world_size, dtype=np.float32), 2)
        check(failures, f"gloo[{rank}] all_gather",
              float(np.max(np.abs(got - want))), TOL[tp.float32])

        # The i-th chunk of the output is the sum of input_list[i] over ranks.
        inputs = [tensor_of(np.full((2,), rank + i), tp.float32, "cpu")
                  for i in range(world_size)]
        out = tensor_of(np.zeros(2), tp.float32, "cpu")
        dist.reduce_scatter(out, inputs, op=dist.ReduceOp.SUM)
        want = world_size * rank + world_size * (world_size - 1) / 2
        check(failures, f"gloo[{rank}] reduce_scatter",
              max_abs_error(out, want), TOL[tp.float32])

        dist.barrier()
    finally:
        dist.destroy_process_group()
    return 1 if failures else 0


def run_gloo(world_size: int) -> int:
    if world_size < 2:
        print("gloo: world size must be at least 2")
        return 1
    init_method = f"tcp://127.0.0.1:{free_port()}"
    print(f"gloo: {world_size} processes, {init_method}")
    procs = []
    for rank in range(world_size):
        procs.append(subprocess.Popen(
            [sys.executable, os.path.abspath(__file__),
             "--worker", "gloo", "--rank", str(rank),
             "--world-size", str(world_size), "--init-method", init_method],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    failed = 0
    for rank, proc in enumerate(procs):
        try:
            output, _ = proc.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate()
            output = (output or "") + "\ntimed out\n"
        for line in (output or "").splitlines():
            print(f"  r{rank} | {line}")
        if proc.returncode != 0:
            failed += 1
    return failed


# ---------------------------------------------------------------------------
# nccl: a single-rank communicator on the device
# ---------------------------------------------------------------------------
def run_nccl(device: str = "cuda") -> int:
    dist = tp.distributed
    if not dist.is_nccl_available():
        print("nccl: the build has no collective support")
        return 1
    if not tp.cuda.is_available():
        print("nccl: no device present")
        return 1
    failures: list[int] = []
    with tempfile.TemporaryDirectory() as tmp:
        init_method = "file://" + os.path.join(tmp, "store")
        dist.init_process_group(backend="nccl", init_method=init_method,
                                world_size=1, rank=0)
        try:
            print(f"nccl: backend={dist.get_backend()} "
                  f"world={dist.get_world_size()}")
            for dtype, tol in TOL.items():
                x = tensor_of(np.full((8, 8), 2.0), dtype, device)
                dist.all_reduce(x, op=dist.ReduceOp.SUM)
                check(failures, f"nccl all_reduce sum {dtype}",
                      max_abs_error(x, 2.0), tol)

            x = tensor_of(np.arange(16), tp.float32, device)
            dist.all_reduce(x, op=dist.ReduceOp.MAX)
            check(failures, "nccl all_reduce max",
                  max_abs_error(x, np.arange(16, dtype=np.float32)), TOL[tp.float32])

            b = tensor_of(np.linspace(0.0, 1.0, 8), tp.float32, device)
            dist.broadcast(b, src=0)
            want = np.linspace(0.0, 1.0, 8)
            check(failures, "nccl broadcast",
                  max_abs_error(b, want), TOL[tp.float32])

            out = tensor_of(np.zeros(4), tp.float32, device)
            dist.all_gather([out], tensor_of(np.ones(4), tp.float32, device))
            check(failures, "nccl all_gather",
                  max_abs_error(out, 1.0), TOL[tp.float32])

            send = tensor_of(np.ones(4), tp.float32, device)
            recv = tensor_of(np.zeros(4), tp.float32, device)
            dist.reduce_scatter(recv, [send], op=dist.ReduceOp.SUM)
            check(failures, "nccl reduce_scatter",
                  max_abs_error(recv, 1.0), TOL[tp.float32])

            a2a_in = tensor_of(np.arange(4), tp.float32, device)
            a2a_out = tensor_of(np.zeros(4), tp.float32, device)
            dist.all_to_all_single(a2a_out, a2a_in)
            check(failures, "nccl all_to_all_single",
                  max_abs_error(a2a_out, np.arange(4, dtype=np.float32)),
                  TOL[tp.float32])

            dist.barrier()
        finally:
            dist.destroy_process_group()
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gloo-world-size", type=int, default=2,
                        help="processes for the gloo group (default: 2)")
    parser.add_argument("--skip-gloo", action="store_true",
                        help="skip the CPU process-group cases")
    parser.add_argument("--skip-nccl", action="store_true",
                        help="skip the device collective cases")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worker", choices=["gloo"], help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--world-size", type=int, default=-1,
                        help=argparse.SUPPRESS)
    parser.add_argument("--init-method", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker == "gloo":
        return run_gloo_worker(args.rank, args.world_size, args.init_method)

    failed = 0
    if not args.skip_gloo:
        failed += run_gloo(args.gloo_world_size)
    if not args.skip_nccl:
        failed += run_nccl(args.device)
    if failed:
        print(f"\n{failed} case group(s) failed")
        return 1
    print("\nall collective cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
