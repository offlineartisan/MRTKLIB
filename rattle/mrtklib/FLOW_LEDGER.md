# Rattle DSP Flow Ledger — `mrtklib`

- **Upstream repo:** `https://github.com/h-shiono/MRTKLIB` (BSD-2-Clause)
- **Upstream commit SHA:** `62f07aa00a3023f91c3a0268ce3be593752fab34`
- **Contract:** **Regime B** (`0 ULP` bit-exact IEEE-754 binary64 parity vs portable C `mrtk_mat.c`, `mrtk_lambda.c`, `mrtk_coords.c` compiled with `gcc -std=c11 -O2 -fno-fast-math -ffp-contract=off -lm`).

## Stage 1 — Oracle Freeze (`dsp_flow/mrtklib/oracle/`)
- Driver: `dsp_flow/mrtklib/oracle/gen_oracle.c`
- 25 deterministic SHA-256 fixtures (12 inputs, 13 goldens) verified `0` diff bytes across 2 runs and `sha256sum -c sha256sums.txt` OK.

## Stage 2 — GEDK Pure-Rust Port & Baseline (`dsp_flow/mrtklib/gedk_app/`)
- Standalone offline crate `mrtklib_gedk` pinning only `gedk` (`default-features = false`), zero crates.io dependencies.
- `cargo test --offline --release -- --nocapture`: `4 passed; 0 failed` (`0` warnings in `mrtklib_gedk`, `0 ULP`, `0` NaN/Inf across all 13 goldens).
- Untouched baseline snapshot saved at `dsp_flow/mrtklib/gedk_app/orig_snapshot/dsp.rs`.
- Pinned CPU-0 (`taskset -c 0`) baseline floor (`bench_mrtklib`):
  - `lambda_12`: median `6.53 us`
  - `lambda_24`: median `59.81 us`
  - `kf_32x16`: median `89.70 us`
  - `lsq_16x48`: median `13.41 us`
  - `coords_256`: median `40.69 us`
  - `end_to_end_sum`: median `210.15 us`

## Stages 3–6 — Proved Rattle Kernels, Optimization, FFI Wiring & Pure-Rust Backport
- **Proved Rattle Crates (`prototypes/mrtklib/`, `#![total]`, `proved = True`, `0` axioms / `0` forbidden tokens, `0` `dup_scan.py` hits):**
  - `//mrtklib/base:mrtklib_base` (`mrtklib_base_test`): proved scalar kernels for `matmul`, `ludcmp`/`matinv`, `lsq`, `filter_`, LAMBDA (`ld`, `reduction`, `search`), and WGS84 `ecef2pos`/`pos2ecef`/`xyz2enu`.
  - `//mrtklib/opt:mrtklib_opt` (`mrtklib_opt_test`): 16 AVX2 `f64x4` `%ymm` kernels (`matmul_nn_opt`: 250 `%ymm`, `matmul_nt_opt`: 324 `%ymm`, `matinv_opt`: 207 `%ymm`, `filter_inner_opt`: 141 `%ymm`, `ld_factor_opt`: 149 `%ymm`, `reduction_opt`: 180 `%ymm`, `search_opt`: 184 `%ymm`, `coords_batch_opt`: 469 `%ymm`, `0` `ud2` across all symbols).
  - `//mrtklib:mrtklib_bridge` + `libmrtklib_rattle.so` (`rattle_join(o3 = True, whole_program = True)`, `-fuse-ld=bfd`, explicit `(ptr, len)` C ABI).
- **Planted-Bug Rejections:** `base::ludcmp_base` (`imax -> imax + 1` violating `indx_bound`), `opt::mac_f64x4` (`a * b -> a * a`), and `opt::wgs84_iter_f64x4` (`rz - ve2s`) all rejected by `bazel test` (exit `1`) and cleanly restored.
- **Stage 5 & 6 Parity & Backport (`dsp_flow/mrtklib/gedk_app/`):**
  - `MRTKLIB_RATTLE=rust|base|opt|all` verified at exact **`0 ULP`** across all 13 goldens (`4/4` tests pass, `0` NaN/Inf, `0` warnings in `mrtklib_gedk`, **`0` `unsafe`** in `src/dsp.rs`).
- **15-Round Pinned CPU-0 3-Way Benchmark (`dsp_flow/mrtklib/bench/{run_3way.py,timings.csv,run.json}`, seed `20261221`):**
  - `lambda_12`: `4.59` → `2.33` (**`1.97×`**) → `3.04` µs (**`1.51×`**, `68.6%` capture)
  - `lambda_24`: `34.27` → `13.28` (**`2.58×`**) → `20.08` µs (**`1.71×`**, `67.6%` capture)
  - `kf_32x16`: `52.89` → `12.64` (**`4.18×`**) → `14.67` µs (**`3.61×`**, `95.0%` capture)
  - `lsq_16x48`: `9.88` → `3.10` (**`3.19×`**) → `3.11` µs (**`3.18×`**, `99.9%` capture)
  - `coords_256`: `34.91` → `13.61` (**`2.57×`**) → `19.32` µs (**`1.81×`**, `73.2%` capture)
  - **`end_to_end_sum`**: `136.49` → `44.98` (**`3.03×`**) → `60.14` µs (**`2.27×`**, `83.4%` capture; vs Stage 2 baseline `210.15 us`: `4.67×` / `3.49×`)
- **Verification Gate:** `./dsp_flow/mrtklib/check` → exit `0` (`ALL MRTKLIB CHECKS PASSED`).
