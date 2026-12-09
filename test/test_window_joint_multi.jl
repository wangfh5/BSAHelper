using BSAHelper
using JLD2
using Random
using Statistics
using Test

@testset "WindowJoint joint (multi-dataset) fits" begin
    # R(U, L) and m2(U, L) = L^-0.7 g((U - Uc) L) on sizes 8…32: a joint collapse shares Uc and 1/ν
    L, U, R, m2 = Float64[], Float64[], Float64[], Float64[]
    for Ls in (8, 12, 16, 24, 32), u in range(3.6, 3.9; length = 9)
        z = (u - 3.75) * Ls
        push!(L, Ls); push!(U, u); push!(R, 0.5 + 0.4 * tanh(z)); push!(m2, Ls^-0.7 * (1.2 + tanh(z)))
    end
    dR, dm2 = fill(0.004, length(L)), 0.01 .* m2
    cfg = BSAConfig(backend = :julia, scaling_form = 0, use_mc = false, bounds = (Tc = (2.6, 4.9), c1 = (0.0, Inf)))
    sR = BSAParameters(Tc_init = 3.7, c1_init = 0.9, c2_init = 0.0, c2_fixed = true, theta0_init = 0.2)
    sm = BSAParameters(Tc_init = 3.7, c1_init = 0.9, c2_init = -0.5, theta0_init = 0.2)
    shifted(win) = win.Lmin <= 8 ? [BSAHelper.BSACore.update_parameters(sR; Tc_init = 3.72), sm] : [sR, sm]
    specs = Dict(:joint => CollapseFitSpec(x = :U, y = [:R, :m2], yerr = [dR, :dm2], start = shifted,
                                           jitter = Dict(:Tc_init => 0.02, :c2_init => 0.05)),
                 :R_U => CollapseFitSpec(x = :U, y = :R, yerr = dR, start = sR))
    nominal = Dict(:U => U, :R => R, :m2 => m2, :dm2 => dm2)
    resample(rng) = Dict(:U => U, :R => R .+ dR .* randn(rng, length(L)), :m2 => m2 .+ dm2 .* randn(rng, length(L)),
                         :dm2 => dm2)
    windows = sliding_windows(L; width = 3)

    @testset "spec and names" begin
        @test run_param_names(cfg, 2) == ["Tc", "c1", "c2_0", "theta0_0", "theta1_0", "theta2_0",
                                          "c2_1", "theta0_1", "theta1_1", "theta2_1"]
        @test_throws ArgumentError CollapseFitSpec(x = :U, y = [:R], yerr = [dR], start = [sR])
        @test_throws ArgumentError CollapseFitSpec(x = :U, y = [:R, :m2], yerr = [dR], start = [sR, sm])
        @test_throws ArgumentError CollapseFitSpec(x = :U, y = [:R, :m2], yerr = [dR, dm2], start = sR)
        # one draw per field, applied only where the field is free (R's fixed c2 stays 0)
        j = jitter_start([sR, sm], Dict(:Tc_init => 0.1, :c2_init => 0.1), MersenneTwister(3))
        rng = MersenneTwister(3)
        dtc, dc2 = (2 * rand(rng) - 1) * 0.1, (2 * rand(rng) - 1) * 0.1   # sorted: :Tc_init < :c2_init
        @test j[1].c2_init == 0.0 && j[2].c2_init == sm.c2_init + dc2
        @test j[1].Tc_init == j[2].Tc_init == 3.7 + dtc
    end

    @testset "fit_windows == fit_bsa_collapse" begin
        m = fit_windows(cfg, L, nominal, specs[:joint], windows)
        @test size(m) == (3, 10) && all(isfinite, m)
        for (w, win) in enumerate(windows)
            r = win.rows
            ds = [CollapseDataset(L[r], U[r], R[r], dR[r]), CollapseDataset(L[r], U[r], m2[r], dm2[r])]
            fit = fit_bsa_collapse(cfg, ds, bsa_collapse_start(cfg, shifted(win)))
            @test m[w, :] == fit.params
        end
        @test all(abs.(m[:, 1] .- 3.75) .< 0.02) && all(m[:, 3] .== 0.0) && all(abs.(m[:, 7] .+ 0.7) .< 0.1)
        # jittered: same draws as jitter_start on the replicate's stream
        rng = replicate_rng(1, 1)
        mj = fit_windows(cfg, L, nominal, specs[:joint], windows; rng = replicate_rng(1, 1))
        for (w, win) in enumerate(windows)
            r = win.rows
            ds = [CollapseDataset(L[r], U[r], R[r], dR[r]), CollapseDataset(L[r], U[r], m2[r], dm2[r])]
            start = jitter_start(shifted(win), specs[:joint].jitter, rng)
            @test mj[w, :] == fit_bsa_collapse(cfg, ds, bsa_collapse_start(cfg, start)).params
        end
        bad = merge(nominal, Dict(:m2 => [i == 1 ? NaN : v for (i, v) in enumerate(m2)]))
        @test all(isnan, fit_windows(cfg, L, bad, specs[:joint], windows)[1, :])
    end

    run = window_joint_bootstrap(resample, specs, L, windows, cfg; n = 6, master_seed = 9, fingerprint = "j",
                                 nominal, progress = false)

    @testset "run, storage, statistics" begin
        @test run.param_names == run_param_names(cfg) && run_param_names(run, :joint) == run_param_names(cfg, 2)
        @test size(run.params[:joint]) == (6, 3, 10) && size(run.params[:R_U]) == (6, 3, 6)
        @test size(run.nominal[:joint]) == (3, 10)
        # the single-dataset fit is unaffected by the joint fit sharing its replicates
        alone = window_joint_bootstrap(resample, Dict(:R_U => specs[:R_U]), L, windows, cfg; n = 6, master_seed = 9,
                                       fingerprint = "j", progress = false)
        @test isequal(alone.params[:R_U], run.params[:R_U])
        @test window_samples(run, :joint, "c2_1") == run.params[:joint][:, :, 7]
        @test_throws ArgumentError window_samples(run, :joint, "c2")
        @test [e.mean for e in window_estimates(run, :joint, "c2_1")] ≈ vec(mean(run.params[:joint][:, :, 7]; dims = 1))
        @test isfinite(window_gls(run, :joint, "Tc").plugin.intercept)
        a = window_joint_bootstrap(resample, specs, L, windows, cfg; n = 6, master_seed = 9, fingerprint = "j",
                                   reps = 1:3, progress = false)
        b = window_joint_bootstrap(resample, specs, L, windows, cfg; n = 6, master_seed = 9, fingerprint = "j",
                                   reps = 4:6, progress = false)
        @test all(isequal(merge_runs(a, b).params[f], run.params[f]) for f in run.fits)
        mktempdir() do dir
            path = save_run(joinpath(dir, "run.jld2"), run)
            back = load_run(path)
            @test back.fit_param_names == run.fit_param_names && jldopen(f -> f["version"], path) == 2
            @test all(isequal(back.params[f], run.params[f]) for f in run.fits) && back.nominal == run.nominal
            resumed = window_joint_bootstrap(resample, specs, L, windows, cfg; n = 6, master_seed = 9, fingerprint = "j",
                                             resume = a, progress = false)
            @test isequal(resumed.params[:joint], run.params[:joint])
            single = save_run(joinpath(dir, "single.jld2"), alone)
            @test jldopen(f -> (f["version"], haskey(f, "fit_param_names")), single) == (1, false)
        end
    end

    @testset "reconstruct_collapse (joint χ²_red)" begin
        w = 2
        win = windows[w]
        points = [(x = U, y = R, sigma_y = dR), (x = U, y = m2, sigma_y = dm2)]
        rec = reconstruct_collapse(run, :joint, w, specs[:joint], cfg, L, points; eta_type = [:none, :eta_phi])
        P = run.params[:joint][:, w, :]
        pm = vec(mean(P; dims = 1))
        r = win.rows
        ds = [CollapseDataset(L[r], U[r], R[r], dR[r]), CollapseDataset(L[r], U[r], m2[r], dm2[r])]
        mask = bsa_collapse_start(cfg, shifted(win)).mask
        ref = collapse_chi2(evaluate_collapse(ds, CollapseStart(:none, pm, mask)))
        @test rec.n_free == count(mask) == 9 && rec.n_points == 2 * 27
        @test rec.chi2 ≈ ref.chi2 rtol = 1e-10
        @test rec.chi2red ≈ ref.chi2_red rtol = 1e-10
        @test rec.dataset_chi2 ≈ ref.dataset_chi2 rtol = 1e-10
        @test rec.chi2red ≈ sum(rec.dataset_chi2) / (54 - 9) && rec.chi2red ≈ rec.chi2red_y_only
        # by hand from the point predictions of each observable
        byhand = sum(eachindex(points)) do d
            pr = BSAHelper.get_point_predictions(rec.metadata[d], rec.sections[d])
            sum(((pr.Y .- pr.mu) ./ pr.E) .^ 2)
        end
        @test rec.chi2 ≈ byhand rtol = 1e-10
        @test length(rec.metadata) == length(rec.sections) == length(rec.phys_fmt) == 2
        @test all(m["chi2red_eff"] == rec.chi2red for m in rec.metadata)
        @test rec.metadata[2]["p2"][1] ≈ pm[7] && rec.metadata[1]["p0"][1] ≈ pm[1]
        @test haskey(rec.phys_fmt[2], "eta_phi") && !haskey(rec.phys_fmt[1], "eta_phi") && haskey(rec.phys_fmt[1], "nu")
        @test rec.result.param_means["c2_1"] ≈ pm[7]
        @test reconstruct_collapse(run, :joint, w, specs[:joint], cfg, L,
                                   rows -> [(x = U[rows], y = R[rows], sigma_y = dR[rows]),
                                            (x = U[rows], y = m2[rows], sigma_y = dm2[rows])]).chi2red == rec.chi2red
        @test_throws ArgumentError reconstruct_collapse(run, :joint, w, specs[:joint], cfg, L, points[1])
        mktempdir() do dir
            path = save_reconstruction(joinpath(dir, "joint.jld2"), rec; provenance = Dict("fit" => "joint"))
            back = load_reconstruction(path)
            @test back.chi2red == rec.chi2red && back.provenance["dataset_chi2"] == rec.dataset_chi2
            @test all(isequal(back.metadata[d], rec.metadata[d]) for d in 1:2) && back.sections == rec.sections
            @test all(isequal(back.phys_fmt[d], rec.phys_fmt[d]) for d in 1:2)
            @test back.result.param_means == rec.result.param_means
        end
    end
end
