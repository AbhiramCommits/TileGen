# TileGen

TileGen is a small compiler for sparse linear algebra. You write a kernel in index notation; a pass
pipeline turns it into a loop and thread schedule, and the code generator emits CUDA or OpenMP C++.
It tunes the schedule per matrix, checks results against SciPy and compares SpMV with cuSPARSE.

GPU results: NVIDIA RTX PRO 4000 Blackwell, nvcc 12.8, float64 values, 64-bit indices.

## Example

```python
from tilegen.dsl import Index, CSR, sparse_tensor, dense_tensor, reduce_sum, assign, kernel

i, j = Index("i"), Index("j")
A = sparse_tensor("A", CSR, shape=("M", "N"))
x = dense_tensor("x", shape=("N",))
y = dense_tensor("y", shape=("M",))
spmv = kernel("spmv", [assign(y[i], reduce_sum(j, A[i, j] * x[j]))])
```

Emitted CUDA for the tuned `uniform_random` schedule (`T64/TPR8/U4/V1/B256`):

```cuda
__global__ void spmv_kernel(const int64_t* indptr, const int64_t* indices, const double* data,
                            const double* x, double* y, int64_t M, int64_t N, int64_t nnz) {
  int64_t TILE = 64;
  const int TPR = 8;
  int64_t lane = threadIdx.x % TPR;
  int64_t slots = blockDim.x / TPR;
  for (int64_t i0 = (int64_t)blockIdx.x * TILE; i0 < M; i0 += (int64_t)gridDim.x * TILE) {
    for (int64_t slot = threadIdx.x / TPR; slot < TILE; slot += slots) {
      int64_t i = i0 + slot;
      if (i >= M) continue;
      double acc = 0.0;
      for (int64_t p = indptr[i] + lane; p < indptr[i + 1]; p += TPR) {
        acc += (data[p] * x[indices[p]]);
      }
      #pragma unroll
      for (int off = TPR / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off, TPR);
      }
      if (lane == 0) {
        y[i] = acc;
      }
    }
  }
}
```

## Passes

| pass | what it adds to the schedule |
|---|---|
| `canonicalize` | constant folding and a fixed operand order |
| `loop_fusion` | merges a temporary into its only consumer |
| `tiling` | rows handled per GPU block (`T`) |
| `thread_mapping` | threads per row (`TPR`) and block size (`B`) |
| `unroll` | inner-loop unrolling (`U`), used when one thread handles a row |
| `vectorize` | SIMD width (`V`) for dense inner loops, CPU only |
| `dead_code_elim` | removes unused temporaries |

The code generator reads only this schedule, so skipping a pass changes the emitted code.

## Results

### SpMV against cuSPARSE

"Default" is one fixed schedule, `T32/TPR1/U1/V1/B128`. Above 1x in the last column, TileGen is faster.

| matrix | nonzeros | tuned schedule | tuned µs | default µs | cuSPARSE µs | default/tuned | cuSPARSE/tuned |
|---|---:|---|---:|---:|---:|---:|---:|
| banded | 1,399,988 | T128/TPR1/U2/V2/B512 | 18.6 | 18.7 | 46.4 | 1.00x | **2.49x** |
| uniform_random | 1,599,890 | T64/TPR8/U4/V1/B256 | 44.6 | 78.0 | 56.6 | 1.75x | **1.27x** |
| power_law | 804,454 | T64/TPR8/U2/V2/B128 | 63.0 | 186.0 | 32.0 | 2.95x | 0.51x |
| diagonal_heavy | 599,998 | T256/TPR1/U8/V2/B512 | 12.3 | 14.2 | 19.6 | 1.16x | **1.60x** |
| dense_rows | 460,083 | T32/TPR32/U1/V1/B256 | 27.8 | 169.7 | 19.5 | 6.10x | 0.70x |
| blocked | 1,600,000 | T32/TPR4/U2/V1/B512 | 19.6 | 36.5 | 48.9 | 1.86x | **2.50x** |

With 10 times the rows, TileGen is slower than cuSPARSE on every matrix:

| matrix | nonzeros | tuned schedule | tuned µs | default µs | cuSPARSE µs | default/tuned | cuSPARSE/tuned |
|---|---:|---|---:|---:|---:|---:|---:|
| banded | 13,999,988 | T256/TPR1/U8/V2/B512 | 433.9 | 436.5 | 419.1 | 1.01x | 0.97x |
| uniform_random | 15,999,870 | T64/TPR8/U8/V2/B256 | 588.9 | 962.7 | 551.0 | 1.63x | 0.94x |
| power_law | 8,160,203 | T64/TPR8/U8/V2/B256 | 414.9 | 842.4 | 263.9 | 2.03x | 0.64x |
| diagonal_heavy | 5,999,998 | T64/TPR1/U1/V1/B128 | 218.9 | 220.4 | 206.1 | 1.01x | 0.94x |
| dense_rows | 4,771,887 | T32/TPR32/U4/V1/B128 | 200.3 | 698.0 | 147.1 | 3.49x | 0.73x |
| blocked | 16,000,000 | T32/TPR4/U4/V4/B128 | 464.2 | 487.0 | 427.2 | 1.05x | 0.92x |

Each time is the median of 7 rounds of 100 launches, measured with CUDA events, with the four kernels
taking turns. Copies to and from the GPU are not included. cuSPARSE is called directly, its analysis
is done beforehand and not timed, and the faster of its two CSR algorithms is used. A host-clock check
stored in the same files gives the same winner in all 12 rows.
([1x data](results/cusparse_comparison.json), [10x data](results/cusparse_comparison_x10.json))

### What each pass contributes

Time without the pass divided by time with it, for SpMV on the 1x matrices, as median (min-max) of 7
repeats:

| pass | banded | uniform_random | power_law | diagonal_heavy | dense_rows | blocked |
|---|---|---|---|---|---|---|
| `tiling` | 27.33x (27.09-27.35) | 5.84x (5.62-5.86) | 1.84x (1.83-1.85) | 35.97x (15.71-36.10) | 1.66x (1.22-1.67) | 24.02x (20.64-24.10) |
| `thread_mapping` | 1.00x (1.00-1.01) | 1.65x (1.64-1.65) | 5.07x (5.05-5.09) | 0.99x (0.99-1.00) | 6.07x (5.30-6.08) | 2.25x (2.19-2.26) |
| `unroll` | 1.00x (1.00-1.39) | no change | no change | 0.99x (0.43-1.00) | no change | no change |

- Without `tiling`, each GPU block handles a single row, which is why its numbers are so large.
- The other four passes do not change the SpMV code at all, so they were not timed.
- `loop_fusion` matters only for `fused_spmv_axpy`; without it that kernel writes the wrong output.

Both kernels are in [results/pass_ablation.md](results/pass_ablation.md), and CPU tuning results for all
five kernels are in [results/REPORT.md](results/REPORT.md).

## What is checked

- All 90 combinations of kernel, matrix and schedule match SciPy on the GPU (largest relative error
  5e-10), and all 6 deliberately broken kernels are caught.
- Only SpMV is compared with cuSPARSE.
- All matrices are synthetic; none come from a real application.
- CI has no GPU, so it runs the CPU backend and skips the GPU tests.

## How to run

You need Python, CMake and a C++ compiler. The GPU scripts also need `nvcc` and PyTorch.

```bash
make setup matrices build test verify
make tune report            # CPU tuning

# with a CUDA GPU
python scripts/compare_cusparse.py --budget 40 --iters 100
python scripts/compare_cusparse.py --budget 40 --iters 100 --scale 10
python scripts/ablate_passes.py --backend cuda --iters 100 --warmup 50 --repeats 7
```

## Limitations

- The advantage over cuSPARSE exists only on small matrices with even rows, on the one GPU tested.
- Uneven rows (`power_law`, `dense_rows`) lose at both sizes. Every row in a kernel gets the same
  number of threads, so nothing moves work from long rows to short ones.
- Tuning tries 40 sampled schedules for each matrix, and that time is not counted in the results.
- Only CSR and dense inputs can be compiled. Other formats are validated but not lowered.

## What I learned

- My first cuSPARSE comparison went through CuPy, which repeats setup on every call. Calling cuSPARSE
  directly made it much faster, so the baseline needed as much care as my own kernel.
- Timing has to cover the same work on both sides. My launcher waited for the GPU after each call and
  cuSPARSE did not, which made TileGen look slower than it is.
- Matrix size changed the conclusion: four wins out of six became none at 10 times the size.
- Tuning helps most on uneven rows (6.10x on `dense_rows`) and hardly at all on `banded`.
- An ablation should compare the emitted code first. My early "contributions" were noise between
  identical kernels.
- The 10x run also exposed a leak: the tuner never freed GPU memory between candidates.

## License

MIT, see [LICENSE](LICENSE). To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).
