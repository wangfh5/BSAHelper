# BSAHelper

[![文档](https://img.shields.io/badge/docs-latest-blue.svg)](https://wangfh5.github.io/BSAHelper/)

A small Julia helper package for Bayesian Scaling Analysis (BSA) finite-size-scaling collapses.
It ships a pure-Julia, in-memory, thread-safe Gaussian-process collapse solver (`GPCollapse`, `BSAConfig(backend=:julia)`) — single-observable fits and multi-observable joint collapses (shared `Tc, c1[, c3]`), Form-0, Form-1 dual GP, and simplified `corr0`/`corr1`/`corr1u` corrections — and keeps the interface to the external BSA executable (`backend=:cli`, the default).
It also runs window-joint bootstraps of sliding-window collapses (`window_joint_bootstrap`): every replicate refits all windows on one resample, keeping the window-to-window covariance.

## Requirements

- `backend=:julia` needs nothing else. For `backend=:cli` (e.g. `use_mc=true` HMC errors) build/install BSA yourself: [wangfh5/BSA](https://github.com/wangfh5/BSA.git) (migrated from [KenjiHarada/BSA](https://github.com/KenjiHarada/BSA.git)), and point `BSAHelper` to the executable via `ENV["BSA_BIN"]` or `BSAConfig(binary=...)`. CLI parity tests run when the binary is found (`ENV["BSA_BIN"]`, PATH, or `../BSA/target/release/new_bfss-rs`).
- For now, this package depends on [wangfh5/DataProcessforDQMC.jl](https://github.com/wangfh5/DataProcessforDQMC.jl.git) for specific statistics/formatting utilities.
  - `DataProcessforDQMC.jl` is unregistered; you may need to add it to your project environment via `Pkg.add(url="https://github.com/wangfh5/DataProcessforDQMC.jl.git")` if needed.

## Examples

- `examples/ising-square-binder-bootstrap/`: Minimal end-to-end example (read data → bootstrap → plot) using the Ising Binder-ratio sample data from repository [KenjiHarada/BSA.git](https://github.com/KenjiHarada/BSA.git).
