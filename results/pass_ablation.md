# TileGen pass ablation (CUDA)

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
