# Optimiser robustness benchmark

`fit_collapse` maximises the GP marginal likelihood with BFGS from a user start. That likelihood is
multimodal in the kernel hyper-parameters, and no single step policy reaches the best mode reliably:

- With unit initial curvature (`H0 = I`) and a step bound of 2 in raw coordinates (the original
  policy, *long*), the first steps of an **unbounded separate crossing fit** can leave the data
  range for the flat `Tc → ∞, c1 → 0` valley. Example: Hubbard β=L $R_\chi(U)$, window 1:
  loglik 22.9 vs `new_bfss-rs` 110.9.
- A purely *local* policy (an unbounded `Tc` in units of the data normalisation `rx`, a step bound
  ramping 0.1 → 2, `H0 = (sᵀy/yᵀy) I`) fixes those fits. In **high-dimensional joint collapses**,
  however, it settles in a poorer hyper-parameter mode (`joint_RD_all4`: 70 % vs 97 % of fits
  within 1e-3 of the best known optimum).

`fit_collapse` therefore runs both policies from the same start and returns the more likely end
point. There is no post-hoc filtering and nothing model-specific; the cost is about twice the
time of a single run.

## Paired comparison with `new_bfss-rs`

`paired_vs_rust.jl` (see its header) regenerates the exact bootstrap resamples and starts of
archived window-joint bootstrap runs (`scripts/joint-v3/1-run-bootstrap.jl`, 1000 replicates, master seed
12345, `backend = :julia`, unbounded, `max_iter = 180`). For each fit, window and replicate it
compares:

- **old**: the previous optimiser, which reproduces the archived Julia run exactly;
- **new**: this checkout;
- **Rust**: the archived `new_bfss-rs` optimum, re-evaluated on the same data.

"Worse" means a log-likelihood below Rust's by more than 1e-3. "Outliers" means `Uc` outside a
per-window IQR(k = 10) fence of the Rust distribution; it is a diagnostic only, and nothing is
filtered.

| model / fit | pairs | worse than Rust (old → new) | max gap (old → new) | `Uc` outliers (Rust / old / new) | new below old | ms per fit (old → new) |
|---|---:|---|---|---|---:|---|
| Hubbard β=L `Rchi_U` (separate) | 6000 | 91 → **0** | 85.0 → ≤ 0 | 0 / 73 / **0** | 0 | 135 → 250 |
| Hubbard β=L `chi_Rchi` (two-step Y(R)) | 6000 | 363 → **5** | 6.94 → 1.99 | — | 0 | 114 → 244 |
| Hubbard β=L `gab_Rchi` (two-step Y(R)) | 6000 | 13 → **0** | 0.69 → ≤ 0 | — | 0 | 115 → 241 |
| Hubbard equal-time `RD_U` (separate) | 12000 | 71 → **0** | 88.3 → ≤ 0 | 0 / 14 / **0** | 0 | 472 → 891 |
| Hubbard equal-time `dm2_RD` (two-step Y(R)) | 12000 | 98 → **2** | 7.59 → 1.94 | — | 0 | 240 → 520 |
| Hubbard equal-time `cmax_RD` (two-step Y(R)) | 12000 | 63 → **8** | 9.38 → 3.96 | — | 0 | 384 → 851 |
| Hubbard equal-time `gab_RD` (two-step Y(R)) | 12000 | 152 → **1** | 93.3 → 0.32 | — | 0 | 533 → 1134 |
| t-V `RD_U` (separate) | 6000 | 1440 → **1** | 69.5 → 0.13 | 0 / 1389 / **0** | 0 | 136 → 249 |
| t-V `dm2_RD` (two-step Y(R)) | 6000 | 82 → **1** | 21.1 → 1.10 | — | 0 | 110 → 226 |
| t-V `cmax_RD` (two-step Y(R)) | 6000 | 242 → **1** | 7.94 → 0.90 | — | 0 | 108 → 220 |
| t-V `gab_RD` (two-step Y(R)) | 6000 | 67 → **2** | 8.24 → 0.75 | — | 0 | 118 → 245 |
| t-V `gab_R` (two-step Y(R)) | 6000 | 58 → **4** | 3.73 → 1.46 | — | 0 | 120 → 248 |

Nominal (Monte Carlo mean) fits: the old optimiser failed t-V `RD_U` windows 2 and 6
(loglik 41.5 and 34.9); the new one reaches 87.18 and 82.55 (Rust: 87.07 and 82.55).

Wall times were measured with other jobs sharing the machine; compare the ratios, not the
absolute values.

## Regression on the study fits (`doc/direct-and-joint-vs-U-collapse`)

These use the study's convention: `Tc`/`c1`/`c3` boxes, nominal data plus bootstrap replicates
k = 1..20 on all windows (k = 1..5 or 1..3 for the cumulative-window corrections). Each line
compares the new optimiser with the old one on identical data and starts.

| fits | new worse than old | new better than old (> 1e-3) |
|---|---:|---|
| Stage-1 Form-0 `RD_U`, `m2_U`, `dm2_U`, `joint_R_m2`, `joint_RD_dm2`, `joint_RD_all4` | 0 | 0, 5, 17, 2, 5, 7 |
| Stage-3 `corr1` `joint_R_m2`, `corr1u` `m2_U`, `corr0` `joint_RD_dm2` (cumulative) | 0 | 6, 0, 3 |
| Stage-3 Dual-GP `joint_R_m2` (unbounded, cumulative) | 0 | 6 |
| t-V `joint_R_m2`, `joint_RD_dm2` | 0 | 2, 2; worse than native `new_bfss-rs`: 3 → 1, 2 → 0 (120 each) |

Cost: about 2× wall time per fit. The reported `converged` flag belongs to the selected run, so
it can be slightly lower when the more likely end point stopped at `max_iter`.

## Real-data regression tests

`test/data/hubbard_rchi_w1_{nominal,replicate51}.csv` hold the failing window (nominal and the
worst replicate, Δloglik = 85). `test/test_gp_collapse.jl` checks that `fit_collapse` reaches the
`new_bfss-rs` optimum on both, and that the long policy alone still shows the failure the local
policy avoids.
