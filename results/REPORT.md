# TileGen autotuning report

All-kernel table source: **cpu** backend. CPU: Apple M3 (8 cores). GPU: none detected. nvcc: not present.

> The all-kernel table below is the CPU autotune run. The SpMV-on-CUDA autotune and cuSPARSE comparison were produced separately on a NVIDIA RTX PRO 4000 Blackwell (compute 12.0, nvcc 12.8.93) and are reported at the end of this file.

Baseline (naive) config: T32/TPR1/U1/V1/B128. Search space: {'tile_size': [32, 64, 128, 256], 'threads_per_row': [1, 2, 4, 8, 32], 'unroll': [1, 2, 4, 8], 'vector_width': [1, 2, 4], 'block_size': [128, 256, 512]}.

## Winning configuration per (kernel, matrix class)

| kernel | matrix_class | config | ms_median | speedup vs naive | GFLOP/s | GB/s |
|---|---|---|---|---|---|---|
| spmv | banded | T128/TPR1/U4/V4/B512 | 0.294792 | 1.15x | 10.54 | 138.5 |
| spmm | banded | T32/TPR32/U1/V1/B256 | 1.020583 | 1.08x | 26.28 | 148.3 |
| sddmm | banded | T32/TPR32/U1/V1/B256 | 0.859125 | 1.01x | 29.13 | 278.8 |
| fused_spmv_axpy | banded | T32/TPR32/U8/V1/B128 | 0.296042 | 1.07x | 10.87 | 149.0 |
| axpy | banded | T128/TPR2/U2/V2/B256 | 0.046041 | 1.00x | 9.99 | 119.9 |
| spmv | uniform_random | T32/TPR1/U1/V1/B128 | 0.466042 | 1.00x | 8.54 | 106.7 |
| spmm | uniform_random | T32/TPR32/U1/V1/B256 | 2.362875 | 1.10x | 12.38 | 65.4 |
| sddmm | uniform_random | T32/TPR32/U8/V1/B128 | 1.923875 | 0.94x | 16.57 | 157.9 |
| fused_spmv_axpy | uniform_random | T32/TPR1/U8/V1/B128 | 0.503500 | 1.04x | 7.02 | 89.5 |
| axpy | uniform_random | T128/TPR2/U4/V2/B256 | 0.032583 | 1.50x | 6.79 | 81.5 |
| spmv | power_law | T32/TPR32/U4/V1/B128 | 0.318084 | 0.97x | 5.43 | 70.6 |
| spmm | power_law | T64/TPR8/U1/V1/B128 | 1.676833 | 1.46x | 12.26 | 68.2 |
| sddmm | power_law | T64/TPR2/U8/V2/B512 | 1.005958 | 1.06x | 16.02 | 153.2 |
| fused_spmv_axpy | power_law | T32/TPR32/U8/V2/B512 | 0.332750 | 1.09x | 5.28 | 71.3 |
| axpy | power_law | T128/TPR1/U4/V4/B512 | 0.040416 | 1.55x | 5.83 | 69.9 |
| spmv | diagonal_heavy | T64/TPR32/U2/V1/B512 | 0.142209 | 1.23x | 10.68 | 156.6 |
| spmm | diagonal_heavy | T64/TPR8/U1/V1/B128 | 0.578500 | 1.06x | 18.16 | 118.0 |
| sddmm | diagonal_heavy | T32/TPR8/U8/V1/B512 | 0.506208 | 1.15x | 22.87 | 221.1 |
| fused_spmv_axpy | diagonal_heavy | T64/TPR8/U1/V1/B128 | 0.146334 | 1.29x | 9.32 | 149.1 |
| axpy | diagonal_heavy | T64/TPR4/U2/V2/B128 | 0.045875 | 0.99x | 9.62 | 115.4 |
| spmv | dense_rows | T32/TPR32/U4/V1/B128 | 0.253792 | 1.13x | 3.73 | 46.0 |
| spmm | dense_rows | T32/TPR1/U1/V1/B128 | 0.882917 | 1.00x | 9.24 | 48.0 |
| sddmm | dense_rows | T32/TPR4/U4/V4/B128 | 0.534250 | 1.06x | 15.56 | 148.1 |
| fused_spmv_axpy | dense_rows | T32/TPR32/U8/V1/B128 | 0.256125 | 1.04x | 3.66 | 45.9 |
| axpy | dense_rows | T32/TPR4/U2/V1/B512 | 0.025583 | 1.27x | 1.71 | 20.6 |
| spmv | blocked | T32/TPR32/U8/V2/B512 | 0.317416 | 1.04x | 11.06 | 138.3 |
| spmm | blocked | T32/TPR1/U1/V1/B128 | 1.490459 | 1.00x | 20.28 | 107.1 |
| sddmm | blocked | T32/TPR4/U8/V1/B512 | 1.102500 | 1.21x | 29.86 | 284.6 |
| fused_spmv_axpy | blocked | T32/TPR32/U8/V2/B512 | 0.333208 | 1.15x | 10.96 | 139.7 |
| axpy | blocked | T64/TPR4/U8/V1/B128 | 0.036459 | 1.23x | 6.39 | 76.7 |

## Fusion result

| matrix_class | spmv ms | axpy ms | fused ms | unfused ms | fusion speedup |
|---|---|---|---|---|---|
| banded | 0.294792 | 0.046041 | 0.296042 | 0.340833 | 1.15x |
| blocked | 0.317416 | 0.036459 | 0.333208 | 0.353875 | 1.06x |
| dense_rows | 0.253792 | 0.025583 | 0.256125 | 0.279375 | 1.09x |
| diagonal_heavy | 0.142209 | 0.045875 | 0.146334 | 0.188084 | 1.29x |
| power_law | 0.318084 | 0.040416 | 0.332750 | 0.358500 | 1.08x |
| uniform_random | 0.466042 | 0.032583 | 0.503500 | 0.498625 | 0.99x |

Mean fusion speedup over the corpus: **1.11x** (fused_spmv_axpy vs separate spmv + axpy).

## Pruning

180 illegal configurations were pruned (e.g. threads_per_row > block_size, vector_width > unroll, block_size not divisible by threads_per_row). The full list is in build/autotune.json; results/autotune.json is the compact summary.

## SpMV on CUDA vs cuSPARSE

Autotuned on a **NVIDIA RTX PRO 4000 Blackwell** (compute 12.0, nvcc 12.8.93). All timings use CUDA events: 50 warmup iterations and the median of 100 timed runs, with host/device transfers excluded. The fixed default is T32/TPR1/U1/V1/B128.

| matrix_class | tuned config | TileGen tuned ms | TileGen default ms | tuned/default | cuSPARSE ms | tuned/cuSPARSE | default/cuSPARSE |
|---|---|---|---|---|---|---|---|
| banded | T128/TPR1/U2/V2/B512 | 0.018624 | 0.018656 | 1.00x | 0.046368 | 2.49x | 2.49x |
| uniform_random | T64/TPR8/U4/V1/B256 | 0.044640 | 0.078016 | 1.75x | 0.056608 | 1.27x | 0.73x |
| power_law | T64/TPR8/U2/V2/B128 | 0.063040 | 0.186000 | 2.95x | 0.032032 | 0.51x | 0.17x |
| diagonal_heavy | T256/TPR1/U8/V2/B512 | 0.012256 | 0.014176 | 1.16x | 0.019616 | 1.60x | 1.38x |
| dense_rows | T32/TPR32/U1/V1/B256 | 0.027808 | 0.169664 | 6.10x | 0.019488 | 0.70x | 0.11x |
| blocked | T32/TPR4/U2/V1/B512 | 0.019584 | 0.036496 | 1.86x | 0.048864 | 2.50x | 1.34x |

## SpMV on CUDA vs cuSPARSE, matrices 10x larger

Autotuned on a **NVIDIA RTX PRO 4000 Blackwell** (compute 12.0, nvcc 12.8.93). All timings use CUDA events: 50 warmup iterations and the median of 100 timed runs, with host/device transfers excluded. The fixed default is T32/TPR1/U1/V1/B128.

| matrix_class | tuned config | TileGen tuned ms | TileGen default ms | tuned/default | cuSPARSE ms | tuned/cuSPARSE | default/cuSPARSE |
|---|---|---|---|---|---|---|---|
| banded | T256/TPR1/U8/V2/B512 | 0.433856 | 0.436480 | 1.01x | 0.419072 | 0.97x | 0.96x |
| uniform_random | T64/TPR8/U8/V2/B256 | 0.588928 | 0.962672 | 1.63x | 0.550960 | 0.94x | 0.57x |
| power_law | T64/TPR8/U8/V2/B256 | 0.414944 | 0.842432 | 2.03x | 0.263872 | 0.64x | 0.31x |
| diagonal_heavy | T64/TPR1/U1/V1/B128 | 0.218928 | 0.220448 | 1.01x | 0.206112 | 0.94x | 0.93x |
| dense_rows | T32/TPR32/U4/V1/B128 | 0.200256 | 0.698048 | 3.49x | 0.147136 | 0.73x | 0.21x |
| blocked | T32/TPR4/U4/V4/B128 | 0.464160 | 0.486976 | 1.05x | 0.427248 | 0.92x | 0.88x |

## Pass ablation

Contribution is `disabled_ms / full_ms`; values above 1 mean the pass was helping. Cases whose emitted code is byte-identical are marked `no change` and are not timed. The full per-pass data, including code-diff hashes, is in `results/pass_ablation.json`.


Generated code is emitted with the full pipeline and with exactly one pass skipped. The bodies are diffed with the diagnostic header comments stripped; if they are identical the cell says **no change** and that case is not timed. Changed cases run 7 interleaved full/ablated comparisons of 50 warmup + 100 timed iterations; the cell is `median (min–max)` contribution. Contribution = disabled_ms / full_ms. Schedules are the tuned SpMV schedules from `results/cusparse_comparison.json`.

## spmv

| pass | changed | banded | uniform_random | power_law | diagonal_heavy | dense_rows | blocked | mean (changed) |
|---|---|---|---|---|---|---|---|---|---|
| `canonicalize` | 0/6 | no change | no change | no change | no change | no change | no change | - |
| `loop_fusion` | 0/6 | no change | no change | no change | no change | no change | no change | - |
| `tiling` | 6/6 | 27.33x (27.09–27.35) | 5.84x (5.62–5.86) | 1.84x (1.83–1.85) | 35.97x (15.71–36.10) | 1.66x (1.22–1.67) | 24.02x (20.64–24.10) | 16.11x |
| `thread_mapping` | 6/6 | 1.00x (1.00–1.01) | 1.65x (1.64–1.65) | 5.07x (5.05–5.09) | 0.99x (0.99–1.00) | 6.07x (5.30–6.08) | 2.25x (2.19–2.26) | 2.84x |
| `unroll` | 2/6 | 1.00x (1.00–1.39) | no change | no change | 0.99x (0.43–1.00) | no change | no change | 1.00x |
| `vectorize` | 0/6 | no change | no change | no change | no change | no change | no change | - |
| `dead_code_elim` | 0/6 | no change | no change | no change | no change | no change | no change | - |

## fused_spmv_axpy

| pass | changed | banded | uniform_random | power_law | diagonal_heavy | dense_rows | blocked | mean (changed) |
|---|---|---|---|---|---|---|---|---|---|
| `canonicalize` | 0/6 | no change | no change | no change | no change | no change | no change | - |
| `loop_fusion` | 6/6 | **INVALID** | **INVALID** | **INVALID** | **INVALID** | **INVALID** | **INVALID** | - |
| `tiling` | 6/6 | 29.42x (18.10–29.45) | 6.18x (6.15–6.19) | 2.43x (2.43–2.47) | 31.33x (15.47–31.40) | 1.61x (1.16–1.62) | 26.80x (16.85–26.86) | 16.30x |
| `thread_mapping` | 6/6 | 1.00x (1.00–1.00) | 1.59x (1.59–1.60) | 4.82x (4.81–4.84) | 0.98x (0.49–1.52) | 5.65x (5.14–5.67) | 1.65x (1.65–1.65) | 2.62x |
| `unroll` | 2/6 | 1.00x (0.96–1.01) | no change | no change | 1.00x (0.63–1.49) | no change | no change | 1.00x |
| `vectorize` | 0/6 | no change | no change | no change | no change | no change | no change | - |
| `dead_code_elim` | 0/6 | no change | no change | no change | no change | no change | no change | - |

`changed` counts matrix classes whose emitted code differs when the pass is disabled. `no change` means the pass is a no-op for that schedule/kernel, not that its contribution is unknown.

## Emitted CUDA code effect (static)

The timing table above uses the **cuda** backend. These cells diff the CUDA source instead, so a pass that changes CUDA lowering is visible even when no GPU is available. `+a/−r` counts added/removed code lines outside the diagnostic header.

### spmv

| pass | banded | uniform_random | power_law | diagonal_heavy | dense_rows | blocked |
|---|---|---|---|---|---|---|
| `canonicalize` | no change | no change | no change | no change | no change | no change |
| `loop_fusion` | no change | no change | no change | no change | no change | no change |
| `tiling` | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) |
| `thread_mapping` | changed (+1/−1) | changed (+24/−14) | changed (+19/−15) | changed (+1/−1) | changed (+7/−15) | changed (+19/−15) |
| `unroll` | changed (+2/−14) | no change | no change | changed (+2/−32) | no change | no change |
| `vectorize` | no change | no change | no change | no change | no change | no change |
| `dead_code_elim` | no change | no change | no change | no change | no change | no change |

### fused_spmv_axpy

| pass | banded | uniform_random | power_law | diagonal_heavy | dense_rows | blocked |
|---|---|---|---|---|---|---|
| `canonicalize` | no change | no change | no change | no change | no change | no change |
| `loop_fusion` | changed (+4/−4) | changed (+4/−4) | changed (+4/−4) | changed (+4/−4) | changed (+4/−4) | changed (+4/−4) |
| `tiling` | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) | changed (+2/−2) |
| `thread_mapping` | changed (+1/−1) | changed (+24/−14) | changed (+19/−15) | changed (+1/−1) | changed (+7/−15) | changed (+19/−15) |
| `unroll` | changed (+2/−14) | no change | no change | changed (+2/−32) | no change | no change |
| `vectorize` | no change | no change | no change | no change | no change | no change |
| `dead_code_elim` | no change | no change | no change | no change | no change | no change |
