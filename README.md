# BSAHelper

[![文档](https://img.shields.io/badge/docs-latest-blue.svg)](https://wangfh5.github.io/BSAHelper/)

A small Julia helper package for Bayesian Scaling Analysis (BSA) finite-size-scaling collapses.
It ships a pure-Julia, in-memory, thread-safe Gaussian-process collapse solver (`GPCollapse`, `BSAConfig(backend=:julia)`) — single-observable fits and multi-observable joint collapses (shared `Tc, c1[, c3]`), Form-0, Form-1 dual GP, and simplified `corr0`/`corr1`/`corr1u` corrections — and keeps the interface to the external BSA executable (`backend=:cli`, the default).

It also runs window-joint bootstraps of sliding-window collapses (`window_joint_bootstrap`): every replicate refits all windows on one resample, keeping the window-to-window covariance.
A fit item may be a joint collapse of several observables against one `x` (shared `Tc`, `c1`, one `c2` and GP each): `CollapseFitSpec(x = :U, y = [:R, :m2], yerr = [dR, dm2], start = [start_R, start_m2])`, with parameters `Tc, c1, c2_0, …, c2_1, …` (`run_param_names(run, fit)`); `reconstruct_collapse` then returns one reconstruction per observable and the joint χ²_red = Σ χ²_eff / (N_data − N_free).
`BootstrapStats` adds collapse-independent bootstrap statistics: correlated Gaussian resampling, delta-method error propagation and linear GLS with a frozen precision matrix.
This covariance-aware sliding-window workflow was developed for, and is described in, F.-H. Wang *et al.*, *Resolving Quantum Criticality in the Honeycomb Hubbard Model*, [arXiv:2602.03656](https://arxiv.org/abs/2602.03656); please cite it if you use these tools.

## Requirements

- `backend=:julia` needs nothing else. For `backend=:cli` (e.g. `use_mc=true` HMC errors) build/install BSA yourself: [wangfh5/BSA](https://github.com/wangfh5/BSA.git) (migrated from [KenjiHarada/BSA](https://github.com/KenjiHarada/BSA.git)), and point `BSAHelper` to the executable via `ENV["BSA_BIN"]` or `BSAConfig(binary=...)`. CLI parity tests run when the binary is found (`ENV["BSA_BIN"]`, PATH, or `../BSA/target/release/new_bfss-rs`).
- All dependencies are registered packages or stdlibs; the small statistics/formatting helpers formerly taken from [wangfh5/DataProcessforDQMC.jl](https://github.com/wangfh5/DataProcessforDQMC.jl.git) are copied into `src/stat_utils.jl`.

## Examples

- `examples/ising-square-binder-bootstrap/`: Minimal end-to-end example (read data → bootstrap → plot) using the Ising Binder-ratio sample data from repository [KenjiHarada/BSA.git](https://github.com/KenjiHarada/BSA.git).
