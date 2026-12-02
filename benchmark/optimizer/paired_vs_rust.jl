#=
Paired optimiser benchmark on real window-joint bootstrap archives (DataAnalysisScriptsforDQMC).

For every fit, window and bootstrap replicate it regenerates the exact resample and start used by
`examples/honeycomb-Gutzwiller/scripts/joint-v3/1-run-bootstrap.jl` and compares
  OLD  : the optimiser of the BSAHelper revision installed in that project (must reproduce the
         archived Julia run; checked as `archive|Δp|max`),
  NEW  : `src/gp_collapse.jl` of this checkout,
  RUST : the archived `new_bfss-rs` optimum, re-evaluated on the same data.

Run from `examples/honeycomb-Gutzwiller` of a DataAnalysisScriptsforDQMC checkout whose
Manifest pins the OLD BSAHelper, with the usual JOINT_* environment of 1-run-bootstrap.jl:

  JOINT_SOURCE=susceptibility JOINT_FITS=Rchi_U,chi_Rchi,gab_Rchi BSA_BACKEND=julia \
  BENCH_JULIA=<julia archive.jld2> BENCH_RUST=<rust archive.jld2> BENCH_OUT=<results.jld2> \
  julia -t 10 --project=. <BSAHelper>/benchmark/optimizer/paired_vs_rust.jl 1000
=#
using Statistics, Printf
f = joinpath(pwd(), "scripts", "joint-v3", "1-run-bootstrap.jl")
include_string(Main, first(split(read(f, String), "# Fit of the Monte Carlo means")), f)
BLAS.set_num_threads(1)
const OLD = BSAHelper.GPCollapse
module NewOpt end
Base.include(NewOpt, joinpath(@__DIR__, "..", "..", "src", "gp_collapse.jl"))
const NEW = NewOpt.GPCollapse
const seeds = subseeds(MASTER_SEED, N_SAMPLES)
J = JLD2.load(ENV["BENCH_JULIA"]); R = JLD2.load(ENV["BENCH_RUST"])
fits = Symbol.(split(get(ENV, "BENCH_FITS", join(FITS, ",")), ","))
const LOCAL = ["Tc", "c1", "c2", "theta0", "theta1", "theta2"]
row(arch, fit, v) = (names = arch["$(fit)_param_names"]; [v[findfirst(==(n), names)] for n in LOCAL])
results = Dict{Symbol, Any}()
for fit in fits
    (; y, x) = FIT_SPECS[fit]
    st = BSAHelper.bsa_collapse_start(bsa_cfg, bsa_params[fit])
    nw = length(window_idx)
    out = Dict(k => fill(NaN, N_SAMPLES + 1, nw) for k in (:ll_old, :ll_new, :ll_rust, :uc_old, :uc_new, :uc_rust, :t_old, :t_new, :it_old, :it_new, :conv_old, :conv_new, :arch_dev))
    obs_all = [nominal_obs; [draw_observables(MersenneTwister(seeds[k])) for k in 1:N_SAMPLES]]
    Threads.@threads :dynamic for kk in 1:(N_SAMPLES + 1)    # kk = 1: nominal, kk = k + 1: replicate k
        obs = obs_all[kk]
        for w in 1:nw
            idx = window_idx[w]
            args = (L_all[idx], obs[x][idx], obs[y][idx], dA_fit[fit][idx])
            all(isfinite, args[2]) && all(isfinite, args[3]) && all(isfinite, args[4]) || continue
            dso = [OLD.CollapseDataset(args...)]; dsn = [NEW.CollapseDataset(args...)]
            t0 = time_ns(); a = OLD.fit_collapse(dso, st); t1 = time_ns()
            b = NEW.fit_collapse(dsn, NEW.CollapseStart(:none, st.values, st.mask)); t2 = time_ns()
            rp = kk == 1 ? row(R, fit, R["$(fit)_nominal"][w, :]) : row(R, fit, R["$(fit)_params"][kk - 1, w, :])
            jp = kk == 1 ? row(J, fit, J["$(fit)_nominal"][w, :]) : row(J, fit, J["$(fit)_params"][kk - 1, w, :])
            o = out
            o[:arch_dev][kk, w] = all(isfinite, jp) && a.ok ? maximum(abs.(a.params .- jp)) : NaN
            o[:ll_old][kk, w] = a.ok ? a.loglik : NaN; o[:ll_new][kk, w] = b.ok ? b.loglik : NaN
            o[:ll_rust][kk, w] = all(isfinite, rp) ? -first(OLD.collapse_nll(dso, :none, rp; need_grad = false)) : NaN
            o[:uc_old][kk, w] = a.params[1]; o[:uc_new][kk, w] = b.params[1]; o[:uc_rust][kk, w] = rp[1]
            o[:t_old][kk, w] = (t1 - t0) / 1e6; o[:t_new][kk, w] = (t2 - t1) / 1e6
            o[:it_old][kk, w] = a.iterations; o[:it_new][kk, w] = b.iterations
            o[:conv_old][kk, w] = a.converged; o[:conv_new][kk, w] = b.converged
        end
    end
    results[fit] = out
    # Summary over replicates; "worse" = loglik below the Rust optimum by > 1e-3.
    # The Uc outlier count uses a per-window IQR(k=10) fence of the Rust distribution and is a
    # diagnostic only: nothing is filtered.
    o = out; r = 2:(N_SAMPLES + 1)
    m = isfinite.(o[:ll_rust][r, :]) .& isfinite.(o[:ll_old][r, :]) .& isfinite.(o[:ll_new][r, :])
    gap_o = (o[:ll_rust][r, :] .- o[:ll_old][r, :])[m]; gap_n = (o[:ll_rust][r, :] .- o[:ll_new][r, :])[m]
    uc_r = o[:uc_rust][r, :]
    function nout(U)
        c = 0
        for w in axes(U, 2)
            ref = filter(isfinite, uc_r[:, w]); length(ref) < 8 && continue
            q1, q3 = quantile(ref, [0.25, 0.75]); lo, hi = q1 - 10(q3 - q1), q3 + 10(q3 - q1)
            c += count(u -> isfinite(u) && !(lo <= u <= hi), U[:, w])
        end
        c
    end
    dno = (o[:ll_new][r, :] .- o[:ll_old][r, :])[m]
    @printf("%-9s new below old (< -1e-9): %d  min Δ %.2e\n", fit, count(<(-1e-9), dno), minimum(dno; init = 0.0))
    @printf("%-9s pairs=%5d archive|Δp|max=%.1e | worse-than-Rust(>1e-3): old %4d new %4d | better(>1e-3): old %4d new %4d | max gap old %.2f new %.2f | Uc outliers rust %d old %d new %d | converged old %.3f new %.3f | ms/fit old %.1f new %.1f | iters median old %d new %d\n",
            fit, count(m), maximum(filter(isfinite, o[:arch_dev]); init = 0.0), count(>(1e-3), gap_o), count(>(1e-3), gap_n),
            count(<(-1e-3), gap_o), count(<(-1e-3), gap_n), maximum(gap_o; init = -Inf), maximum(gap_n; init = -Inf),
            nout(uc_r), nout(o[:uc_old][r, :]), nout(o[:uc_new][r, :]),
            mean(o[:conv_old][r, :][m]), mean(o[:conv_new][r, :][m]),
            mean(filter(isfinite, o[:t_old][r, :])), mean(filter(isfinite, o[:t_new][r, :])),
            median(filter(isfinite, o[:it_old][r, :])), median(filter(isfinite, o[:it_new][r, :])))
    flush(stdout)
end
JLD2.jldsave(ENV["BENCH_OUT"]; results)
