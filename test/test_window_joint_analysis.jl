using BSAHelper
using DataFrames
using JLD2
using Random
using Statistics
using Test

@testset "WindowJoint analysis and reconstruction" begin
    # R(U, L) and m2(U, L) = L^-0.7 g(R) on sizes 8…32, with errors; R–m2 errors correlated
    L, U, R, m2 = Float64[], Float64[], Float64[], Float64[]
    for Ls in (8, 12, 16, 24, 32), u in range(3.6, 3.9; length = 9)
        z = (u - 3.75) * Ls
        push!(L, Ls); push!(U, u); push!(R, 0.5 + 0.4 * tanh(z)); push!(m2, Ls^-0.7 * (1.2 + tanh(z)))
    end
    dR, dm2 = fill(0.004, length(L)), 0.01 .* m2
    sxy = 0.6 .* dR .* dm2
    cfg = BSAConfig(backend = :julia, scaling_form = 0, use_mc = false)
    specs = Dict(
        :R_U => CollapseFitSpec(x = :U, y = :R, yerr = dR,
                                start = BSAParameters(Tc_init = 3.7, c1_init = 0.9, c2_init = 0.0, c2_fixed = true)),
        :m2_R => CollapseFitSpec(x = :R, y = :m2, yerr = dm2,
                                 start = BSAParameters(Tc_init = 0.0, Tc_fixed = true, c1_init = 0.0, c1_fixed = true,
                                                       c2_init = -0.5)))
    resample(rng) = (z = randn(rng, length(L)); w = randn(rng, length(L));
                     Dict(:U => U, :R => R .+ dR .* z, :m2 => m2 .+ dm2 .* (0.6 .* z .+ 0.8 .* w)))
    windows = sliding_windows(L; width = 3)
    run = window_joint_bootstrap(resample, specs, L, windows, cfg; n = 10, master_seed = 5, fingerprint = "t",
                                 progress = false)

    @testset "window statistics and GLS" begin
        S = window_samples(run, :R_U, "Tc")
        est = window_estimates(run, :R_U, "Tc")
        @test [e.Lmax for e in est] == [16, 24, 32] && all(e.n_finite == 10 for e in est)
        @test [e.mean for e in est] ≈ vec(mean(S; dims = 1)) && [e.std for e in est] ≈ vec(std(S; dims = 1))
        C1 = window_samples(run, :R_U, "c1")
        @test [e.mean for e in window_estimates(run, :R_U, "c1"; transform = c -> 1 / c)] ≈ vec(mean(1 ./ C1; dims = 1))
        wc = window_covariance(run, :R_U, "Tc")
        @test wc.covariance ≈ cov(S; dims = 1) && wc.replicates == 1:10
        g = window_gls(run, :R_U, "Tc")
        ref = gls_line_bootstrap([1 / 16, 1 / 24, 1 / 32], S)
        @test g.plugin.intercept ≈ ref.plugin.intercept && g.intercepts ≈ ref.intercepts
        @test abs(g.plugin.intercept - 3.75) < 0.01
        g2 = window_gls(run, :R_U, "Tc"; windows = 2:3, x = w -> 1 / w.Lmin)
        @test g2.windows == [2, 3] && g2.x == [1 / 12, 1 / 16]
        partial = merge_runs(window_joint_bootstrap(resample, specs, L, windows, cfg; n = 10, master_seed = 5,
                                                    fingerprint = "t", reps = 1:4, progress = false))
        @test window_covariance(partial, :R_U, "Tc").replicates == 1:4             # only done replicates
    end

    points = (x = R, y = m2, sigma_y = dm2, sigma_x = dR, sigma_xy = sxy)

    @testset "reconstruct_collapse" begin
        # coupling axis: no x errors, so the paper's χ² is the y-only one
        rc = reconstruct_collapse(run, :R_U, 2, specs[:R_U], cfg, L, (x = U, y = R, sigma_y = dR);
                                  critical_param_name = "Uc")
        @test rc.n_points == 27 && rc.n_free == 5 && rc.n_finite == 10
        @test rc.chi2red ≈ rc.chi2red_y_only && rc.metadata["chi2red_eff"] == rc.chi2red
        @test !haskey(rc.metadata, "chi2") && rc.metadata["chi2_y_only"] ≈ rc.chi2red_y_only * 22
        @test size(rc.sections[1], 2) == 7 && !haskey(rc.metadata, "sigma_xy")
        @test rc.result.param_means["Tc"] ≈ mean(window_samples(run, :R_U, "Tc")[:, 2])
        @test rc.metadata["p0"] == (rc.result.param_means["Tc"], rc.result.param_stds["Tc"])

        # x axis is an observable: σ²_eff = σ_Y² + F′²σ_X² − 2F′σ_XY in scaled coordinates
        rm = reconstruct_collapse(run, :m2_R, 2, specs[:m2_R], cfg, L, points; eta_type = :eta_phi)
        pred = BSAHelper.get_point_predictions(rm.metadata, rm.sections)
        c2 = rm.result.param_means["c2"]
        idx = [findfirst(i -> L[i] == pred.L[r] && R[i] == pred.T[r], eachindex(L)) for r in eachindex(pred.L)]
        s2 = pred.E .^ 2 .+ pred.dmu_dX1 .^ 2 .* dR[idx] .^ 2 .- 2 .* pred.dmu_dX1 .* sxy[idx] .* pred.L .^ (-c2)
        @test rm.chi2 ≈ sum((pred.Y .- pred.mu) .^ 2 ./ s2) rtol = 1e-10
        @test rm.chi2red ≈ rm.chi2 / (27 - 4) && rm.n_free == 4
        @test !(rm.chi2red ≈ rm.chi2red_y_only)
        @test rm.sections[1][:, end] ≈ dR[idx]                                   # xerr column (c1 = 0)
        @test rm.metadata["sigma_xy"] ≈ sxy[idx] .* pred.L .^ (-c2)
        # same result through a callback giving the window's rows
        rf = reconstruct_collapse(run, :m2_R, 2, specs[:m2_R], cfg, L,
                                  rows -> (x = R[rows], y = m2[rows], sigma_y = dm2[rows], sigma_x = dR[rows], sigma_xy = sxy[rows]))
        @test rf.chi2red == rm.chi2red
        @test_throws ArgumentError reconstruct_collapse(run, :m2_R, 2, specs[:m2_R], cfg, L,
                                                        (x = R, y = m2, sigma_y = dm2, sigma_x = dR))

        # ν is the mean of 1/c1 over replicates
        c1 = window_samples(run, :R_U, "c1")[:, 2]
        @test rc.phys_fmt["nu"] == BSAHelper.BSABootstrap.format_physical_params(
            Dict("nu" => (mean(1 ./ c1), std(1 ./ c1))), 10)["nu"]

        # IQR fence (default for form 1, none for form 0)
        bad = merge_runs(run)
        bad.params[:R_U][1, 2, 1] = 40.0                                          # one wild Tc
        tc = window_samples(run, :R_U, "Tc")[2:end, 2]
        fenced = reconstruct_collapse(bad, :R_U, 2, specs[:R_U], cfg, L, (x = U, y = R, sigma_y = dR); fence = 10.0)
        @test fenced.result.param_means["Tc"] ≈ mean(tc) && fenced.result.param_stds["Tc"] ≈ std(tc)

        mktempdir() do dir
            path = save_reconstruction(joinpath(dir, "v3_m2_R_L_12_24.jld2"), rm; provenance = Dict("fit" => "m2_R"))
            # stored as plain containers only: readable without reconstructing BSAHelper types
            stored = jldopen(path, "r") do f
                Dict(k => f[k] for k in keys(f))
            end
            @test stored["bootstrap_result"] isa Dict{String,Any} && stored["phys_fmt"] isa Dict{String,Dict{String,Any}}
            @test stored["fss_provenance"]["chi2red"] == rm.chi2red && stored["fss_provenance"]["fit"] == "m2_R"
            @test stored["plot_metadata"]["chi2red_eff"] == rm.chi2red && stored["plot_data_sections"] == rm.sections
            back = load_reconstruction(path)
            @test back.result.param_means == rm.result.param_means && back.result.n_success == rm.result.n_success
            @test back.result.bootstrap_samples == rm.result.bootstrap_samples
            @test isequal(back.phys_fmt, rm.phys_fmt) && back.chi2red == rm.chi2red
            @test isequal(back.metadata, rm.metadata) && back.sections == rm.sections
        end
    end

    @testset "single-observable bootstrap is deprecated" begin
        df = DataFrame(L = Int.(L), U = U, R = R, dR = dR)
        problem = BSAProblem(name = "R", L_values = [8, 12, 16], data = df, x_col = :U, y_col = :R, y_err_col = :dR)
        @test_logs (:warn, r"deprecated") match_mode = :any bootstrap_bsa_analysis(
            problem, BootstrapConfig(n_samples = 2, seed = 1), cfg,
            BSAParameters(Tc_init = 3.7, c1_init = 0.9, c2_init = 0.0, c2_fixed = true))
    end
end
