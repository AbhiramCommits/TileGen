#!/usr/bin/env python3
"""Autotune SpMV on CUDA per matrix class and compare with cuSPARSE.

The autotuner selects a schedule per class.  The winner and the fixed naive
default are then re-timed with CUDA events (warmup + median of >=50 runs), with
host/device transfers excluded.  cuSPARSE is called directly (cusparse_spmv.cu) with
setup and analysis done beforehand, and timed the same way.

Writes:
    build/autotune_cuda_spmv.json   full autotune records
    results/cusparse_comparison.json compact comparison table data
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tilegen.autotune import BASELINE, _make_caller, prune_log, tune  # noqa: E402
from tilegen.codegen import Config, generate  # noqa: E402
from tilegen.dsl import standard_kernels  # noqa: E402
from tilegen.env import probe  # noqa: E402
from tilegen.matrices import build_corpus, corpus_classes  # noqa: E402
from tilegen.verify import (  # noqa: E402
    _inputs_for,
    _load_matrix,
    _reference,
    compile_generated,
)

MATRIX_DIR = "data/matrices"
RESULTS_DIR = "results"
FULL_DIR = "build"
KERNEL = "spmv"


def _benchmark_cuda(fn, warmup: int, iters: int) -> dict:
    """CUDA-event timing of ``fn``; no host/device copies inside the loop."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()

    times = [start.elapsed_time(end) for start, end in zip(starts, ends)]
    return {
        "ms_median": statistics.median(times),
        "ms_mean": statistics.mean(times),
        "ms_min": min(times),
        "ms_max": max(times),
        "runs": len(times),
    }


def _host_clock_ms(fn, iters: int) -> float:
    """Cross-check of the event timer: many launches, then a single wait."""
    import time

    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3 / iters


def _interleaved(calls: dict, warmup: int, iters: int, rounds: int) -> dict:
    """Time every call once per round, so clock drift hits all of them alike."""
    medians = {name: [] for name in calls}
    host = {name: [] for name in calls}
    for i in range(rounds):
        names = list(calls)
        for name in names[i % len(names):] + names[:i % len(names)]:
            medians[name].append(_benchmark_cuda(calls[name], warmup, iters)["ms_median"])
            host[name].append(_host_clock_ms(calls[name], iters))
    return {
        name: {
            "ms_median": statistics.median(values),
            "ms_min": min(values),
            "ms_max": max(values),
            "ms_rounds": values,
            "host_clock_ms": statistics.median(host[name]),
            "rounds": rounds,
            "runs": iters,
        }
        for name, values in medians.items()
    }


def _tilegen_bench(A, data, cfg: Config, workdir: str):
    kernel = standard_kernels()[KERNEL]
    gen = generate(kernel, cfg, "cuda", outdir=workdir, write=True)
    lib_path, log = compile_generated(gen, "cuda", workdir)
    if lib_path is None:
        raise RuntimeError("CUDA compilation skipped: %s" % log)
    caller, out, keep = _make_caller(lib_path, KERNEL, A, data, 8,
                                     backend="cuda")
    caller()  # correctness / warmup once, including the output copy
    return caller, out, keep, gen


class CuSparse:
    """cuSPARSE's CSR SpMV called directly, with setup and analysis done once.

    CuPy's ``matrix @ vector`` prepares descriptors and a buffer on every call, which
    these short kernels would be charged for.
    """

    _lib = None

    def __init__(self, A, x, merge: bool, workdir: str):
        import ctypes
        import subprocess

        import numpy as np

        cls = type(self)
        if cls._lib is None:
            os.makedirs(workdir, exist_ok=True)
            lib = os.path.join(workdir, "cusparse_spmv.so")
            source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cusparse_spmv.cu")
            subprocess.run(["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", source, "-lcusparse", "-o", lib],
                           check=True)
            cls._lib = ctypes.CDLL(os.path.abspath(lib))
            cls._lib.cusparse_open.restype = ctypes.c_void_p
        arrays = [np.ascontiguousarray(A.indptr, dtype=np.int64),
                  np.ascontiguousarray(A.indices, dtype=np.int64),
                  np.ascontiguousarray(A.data, dtype=np.float64),
                  np.ascontiguousarray(x, dtype=np.float64)]
        self.rows = A.shape[0]
        self.handle = ctypes.c_void_p(cls._lib.cusparse_open(
            ctypes.c_int64(A.shape[0]), ctypes.c_int64(A.shape[1]), ctypes.c_int64(A.nnz),
            *[a.ctypes.data_as(ctypes.c_void_p) for a in arrays], ctypes.c_int(int(merge))))
        if not self.handle:
            raise RuntimeError("cuSPARSE setup failed")
        self()

    def __call__(self):
        if self._lib.cusparse_run(self.handle) != 0:
            raise RuntimeError("cusparseSpMV failed")

    def result(self):
        import ctypes

        import numpy as np

        y = np.empty(self.rows)
        self._lib.cusparse_result(self.handle, y.ctypes.data_as(ctypes.c_void_p))
        return y

    def close(self):
        self._lib.cusparse_close(self.handle)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=40,
                    help="autotuner variants per matrix class")
    ap.add_argument("--iters", type=int, default=100,
                    help="timed CUDA-event repetitions (>=50 required)")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=7,
                    help="interleaved repeats of every timing")
    ap.add_argument("--mode", default="random", choices=["random", "coordinate"])
    ap.add_argument("--classes", default=",".join(corpus_classes()))
    ap.add_argument("--out", default=RESULTS_DIR)
    ap.add_argument("--full-out", default=FULL_DIR)
    ap.add_argument("--scale", type=int, default=1,
                    help="use matrices with this many times the rows")
    args = ap.parse_args(argv)
    matrix_dir = MATRIX_DIR if args.scale == 1 else "build/matrices_x%d" % args.scale
    suffix = "" if args.scale == 1 else "_x%d" % args.scale

    if args.iters < 50:
        raise SystemExit("--iters must be >= 50")

    env = probe()
    if env.get("backend") != "cuda":
        raise SystemExit("CUDA backend not selected by probe(): %r" % env)
    if env.get("sm_arch"):
        os.environ.setdefault("TILEGEN_CUDA_ARCH", str(env["sm_arch"]))

    classes = [c for c in args.classes.split(",") if c]
    missing = [c for c in classes
               if not os.path.exists(os.path.join(matrix_dir, "%s.npz" % c))]
    if missing:
        print("[warn] missing matrices %s; generating locally" % missing)
        build_corpus(matrix_dir, args.scale)

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.full_out, exist_ok=True)
    workdir = os.path.join(args.full_out, "generated")

    all_results = []
    comparison = []

    for class_name in classes:
        path = os.path.join(matrix_dir, "%s.npz" % class_name)
        A, loaded_class = _load_matrix(path)
        print("\n[%s] rows=%d nnz=%d  autotuning %s ..."
              % (class_name, A.shape[0], A.nnz, KERNEL))
        res = tune(KERNEL, path, budget=args.budget, mode=args.mode,
                   backend="cuda", K=8, workdir=workdir,
                   warmup=args.warmup, iters=25, seed=0)
        all_results.append(res)
        winner = res.get("winner")
        if winner is None:
            print("  no legal/verified variant")
            continue

        data = _inputs_for(KERNEL, A, 8, 0)
        ref = _reference(KERNEL, A, data)
        tuned_cfg = Config(**winner)
        default_cfg = Config(**BASELINE.to_dict())

        tuned_call, tuned_out, tuned_keep, tuned_gen = _tilegen_bench(
            A, data, tuned_cfg, workdir)
        default_call, default_out, default_keep, default_gen = _tilegen_bench(
            A, data, default_cfg, workdir)
        cus = {name: CuSparse(A, data[0], name == "cusparse_merge", workdir)
               for name in ("cusparse_default", "cusparse_merge")}
        cus_calls = dict(cus)

        benches = _interleaved({"tuned": tuned_call.launch, "default": default_call.launch,
                                **cus_calls},
                               args.warmup, args.iters, args.rounds)
        tuned_bench, default_bench = benches["tuned"], benches["default"]
        cus_benches = {name: benches[name] for name in cus_calls}
        # Compare with whichever of cuSPARSE's two CSR algorithms is faster here.
        cus_best = min(cus_benches, key=lambda name: cus_benches[name]["ms_median"])
        cus_bench = cus_benches[cus_best]

        # Correctness checks on the warmup results.
        import numpy as np
        tuned_err = float(np.max(np.abs(tuned_out - ref)))
        default_err = float(np.max(np.abs(default_out - ref)))
        cus_err = max(float(np.max(np.abs(call.result() - ref))) for call in cus.values())
        for call in cus.values():
            call.close()
        tuned_call.free()
        default_call.free()

        row = {
            "matrix_class": class_name,
            "rows": int(A.shape[0]),
            "nnz": int(A.nnz),
            "tuned_config": winner,
            "default_config": BASELINE.to_dict(),
            "tuned": tuned_bench,
            "default": default_bench,
            "cusparse": cus_bench,
            "cusparse_algorithm": cus_best,
            "cusparse_all": cus_benches,
            "speedup_tuned_vs_default": (default_bench["ms_median"]
                                         / tuned_bench["ms_median"]),
            "speedup_tuned_vs_cusparse": (cus_bench["ms_median"]
                                          / tuned_bench["ms_median"]),
            "speedup_default_vs_cusparse": (cus_bench["ms_median"]
                                            / default_bench["ms_median"]),
            "max_abs_err": {
                "tuned": tuned_err,
                "default": default_err,
                "cusparse": cus_err,
            },
            "autotune_winner_ms_median": res["winner_metrics"]["ms_median"],
            "autotune_baseline_ms_min": res["baseline_ms_min"],
            "generated": {
                "tuned": tuned_gen.filename,
                "default": default_gen.filename,
            },
        }
        comparison.append(row)
        print("  tuned   %s  %.6f ms  (%.2fx vs default)"
              % (tuned_gen.filename, tuned_bench["ms_median"],
                 row["speedup_tuned_vs_default"]))
        print("  default %s  %.6f ms"
              % (default_gen.filename, default_bench["ms_median"]))
        for name, bench in benches.items():
            print("  %-17s %.4f ms (%.4f-%.4f), host clock %.4f"
                  % (name, bench["ms_median"], bench["ms_min"], bench["ms_max"],
                     bench["host_clock_ms"]))
        print("  cusparse %.6f ms  -> TileGen/cuSPARSE %.2fx"
              % (cus_bench["ms_median"], row["speedup_tuned_vs_cusparse"]))

    full_payload = {
        "hardware": env,
        "baseline": BASELINE.to_dict(),
        "kernel": KERNEL,
        "search_space": {"budget": args.budget, "mode": args.mode},
        "pruned": prune_log(),
        "results": all_results,
    }
    with open(os.path.join(args.full_out, "autotune_cuda_spmv%s.json" % suffix), "w") as fh:
        json.dump(full_payload, fh, indent=2)

    payload = {
        "hardware": env,
        "kernel": KERNEL,
        "baseline": BASELINE.to_dict(),
        "warmup": args.warmup,
        "iterations": args.iters,
        "rounds": args.rounds,
        "matrix_scale": args.scale,
        "timer": "torch.cuda.Event (CUDA events; transfers excluded)",
        "autotune_budget": args.budget,
        "autotune_mode": args.mode,
        "classes": comparison,
    }
    out_path = os.path.join(args.out, "cusparse_comparison%s.json" % suffix)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    print("\nwrote %s and %s"
          % (out_path, os.path.join(args.full_out, "autotune_cuda_spmv%s.json" % suffix)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
