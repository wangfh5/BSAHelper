using BSAHelper
using BSAHelper: GPCollapse
using DataFrames
using Random
using Test

include("gp_fixtures.jl")

const JULIA_CFG0 = BSAConfig(backend = :julia, scaling_form = 0, use_mc = false)

function fd_gradient(ds, correction, p; h = 1e-6)
    map(eachindex(p)) do i
        step = h * max(1.0, abs(p[i]))
        up, dn = copy(p), copy(p)
        up[i] += step
        dn[i] -= step
        (collapse_nll(ds, correction, up; need_grad = false)[1] -
         collapse_nll(ds, correction, dn; need_grad = false)[1]) / (2step)
    end
end

@testset "GPCollapse" begin
    rng = MersenneTwister(2024)
    R = synthetic_dataset(rng; c2 = 0.0, b = 0.0)
    M = synthetic_dataset(rng; c2 = -0.7, b = 0.0)
    sizes6 = (6, 8, 12, 16, 24, 32)
    Rc = synthetic_dataset(rng; c2 = 0.0, b = 0.4, sizes = sizes6)
    Mc = synthetic_dataset(rng; c2 = -0.7, b = 0.4, sizes = sizes6)
    YR = synthetic_YR_dataset(rng)
    joint0 = collapse_start([(c2_init = 0.0, c2_fixed = true), (c2_init = -0.5,)]; Tc_init = 3.7, c1_init = 0.9)

    @testset "layout and start vectors" begin
        @test collapse_param_names(:none, 1) == ["Tc", "c1", "c2", "theta0", "theta1", "theta2"]
        @test collapse_param_names(:dual_gp, 2)[[3, 4, 10, 15]] == ["c3", "c2_0", "c2_1", "theta4_1"]
        @test scaling_form(:none) == 0 && all(scaling_form(c) == 1 for c in (:corr0, :corr1, :corr1u, :dual_gp))
        @test_throws ArgumentError scaling_form(:bogus)

        @test length(joint0.values) == 2 + 4 * 2
        @test n_free(joint0) == 2 + 3 + 4          # c2_0 fixed
        s0 = collapse_start([(c2_init = -0.5,)]; correction = :corr0)
        @test !s0.mask[end] && s0.mask[end - 1]      # θ4 unused by :corr0 → fixed; θ3 free
        s1 = collapse_start([(theta_fixed = true, theta4_fixed = false)]; correction = :corr1)
        @test s1.mask[4:end] == [true, false, false, false, false, true]
        # BSAParameters entries are accepted directly
        sp = collapse_start([BSAParameters(c2_init = -0.3, theta_fixed = true)])
        @test sp.values[3] == -0.3 && !any(sp.mask[4:6])
        @test_throws ArgumentError CollapseStart(:none, zeros(5), falses(5))
        @test_throws ArgumentError fit_collapse([R], joint0)
        @test_throws ArgumentError CollapseDataset([8.0, 16.0], [1.0, 2.0], [1.0, 1.0], [0.1, 0.1]) |>
                                   d -> fit_collapse([d], collapse_start([(;)]))   # degenerate y range
    end

    @testset "analytic gradients ($(c))" for c in GP_CORRECTIONS
        p = c === :none ? [3.7, 0.95, 0.01, 0.2, 1.1, 0.8, -0.6, 0.15, 0.9, 1.2] :
            [3.7, 0.95, 0.9, 0.01, 0.2, 1.1, 0.8, 0.3, 0.7, -0.6, 0.15, 0.9, 1.2, 0.25, 0.6]
        nll, g = collapse_nll([Rc, Mc], c, p)
        @test isfinite(nll)
        g_fd = fd_gradient([Rc, Mc], c, p)
        @test maximum(abs.(g .- g_fd) ./ max.(1.0, abs.(g_fd))) < 1e-5
    end

    @testset "kernel limits" begin
        p = [3.7, 0.95, 0.9, 0.01, 0.2, 1.1, 0.8, 0.3, 0.7]
        # Dual-GP with an infinitely long second length scale is the constant correction
        p_inf = copy(p); p_inf[end] = 1e7
        @test collapse_nll([Mc], :dual_gp, p_inf; need_grad = false)[1] ≈
              collapse_nll([Mc], :corr0, p; need_grad = false)[1] rtol = 1e-10
        # A vanishing correction amplitude reduces every Form-1 kernel to Form-0
        p_off = copy(p); p_off[8] = 0.0; p_off[9] = 0.0
        p0 = [p[1], p[2], p[4], p[5], p[6], p[7]]
        for c in (:corr0, :corr1, :corr1u)
            @test collapse_nll([Mc], c, p_off; need_grad = false)[1] ≈
                  collapse_nll([Mc], :none, p0; need_grad = false)[1] rtol = 1e-12
        end
        # Joint likelihood is the sum over datasets
        pj = [3.7, 0.9, 0.0, 0.2, 1.0, 1.0, -0.6, 0.2, 1.0, 1.0]
        @test collapse_nll([R, M], :none, pj; need_grad = false)[1] ≈
              collapse_nll([R], :none, pj[1:6]; need_grad = false)[1] +
              collapse_nll([M], :none, pj[[1, 2, 7, 8, 9, 10]]; need_grad = false)[1]
    end

    @testset "separate crossing collapse stays local (real Hubbard R_chi data)" begin
        # Regression: the first BFGS steps (no curvature yet) used to jump out of the data
        # range into the flat Tc → ∞, c1 → 0 valley (loglik 22.9 vs new_bfss-rs 110.9).
        for file in ("hubbard_rchi_w1_nominal.csv", "hubbard_rchi_w1_replicate51.csv")
            lines = readlines(joinpath(@__DIR__, "data", file))
            ref = match(r"loglik=([-\d.]+) Tc=([-\d.]+)", lines[2])
            ll_rust, tc_rust = parse.(Float64, ref.captures)
            rows = [parse.(Float64, split(l, ",")) for l in lines[4:end]]
            ds = CollapseDataset(getindex.(rows, 1), getindex.(rows, 2), getindex.(rows, 3), getindex.(rows, 4))
            fit = fit_collapse([ds], collapse_start([(c2_init = 0.0, c2_fixed = true)]; Tc_init = 3.69, c1_init = 0.9))
            @test fit.ok && fit.converged
            @test fit.loglik >= ll_rust - 1e-3
            @test abs(fit.params[1] - tc_rust) < 1e-3
        end
    end

    @testset "both step policies run; the more likely end point is returned" begin
        # On the real R_chi case the long-step policy alone escapes the data range, the local one
        # does not; fit_collapse must return the local end point and count both runs.
        lines = readlines(joinpath(@__DIR__, "data", "hubbard_rchi_w1_nominal.csv"))
        rows = [parse.(Float64, split(l, ",")) for l in lines[4:end]]
        ds = [CollapseDataset(getindex.(rows, 1), getindex.(rows, 2), getindex.(rows, 3), getindex.(rows, 4))]
        st = collapse_start([(c2_init = 0.0, c2_fixed = true)]; Tc_init = 3.69, c1_init = 0.9)
        caches = [GPCollapse.NormalizedDataset(d) for d in ds]
        p0, mask = GPCollapse.to_internal(:none, st.values, st.mask)
        run(policy) = GPCollapse.bfgs_run(caches, :none, p0, findall(mask), (;), policy, 180, 1e-4)
        loc, long = run(GPCollapse.LOCAL_POLICY), run(GPCollapse.LONG_POLICY)
        @test abs(loc.v[1] - 3.68) < 0.01
        @test abs(long.v[1] - 3.68) > 1.0           # documented failure mode of the long policy
        fit = fit_collapse(ds, st)
        @test fit.loglik == -loc.f && fit.params[1] == loc.v[1]
        @test fit.iterations == loc.iterations + long.iterations
    end

    @testset "joint Form-0 fit recovers the synthetic exponents" begin
        fit = fit_collapse([R, M], joint0)
        @test fit.ok && fit.converged
        pars = collapse_parameters(fit)
        @test pars["Tc"] ≈ 3.75 atol = 0.01
        @test pars["c1"] ≈ 1.0 atol = 0.05
        @test pars["c2_1"] ≈ -0.7 atol = 0.02
        @test pars["c2_0"] == 0.0                    # fixed parameter untouched
        @test all(pars["theta$(k)_$(d)"] >= 0 for k in 0:2, d in 0:1)
        # deterministic, and identical when fitted concurrently
        @test fit_collapse([R, M], joint0).params == fit.params
        fits = Vector{Any}(undef, 4)
        Threads.@threads for i in 1:4
            fits[i] = fit_collapse([R, M], joint0)
        end
        @test all(f.params == fit.params && f.loglik == fit.loglik for f in fits)
    end

    @testset "bounds" begin
        st = collapse_start([(c2_init = 0.0, c2_fixed = true)]; Tc_init = 3.7, c1_init = 0.9)
        fit = fit_collapse([R], st; bounds = (Tc = (3.6, 3.74), c1 = (0.5, 2.0)))
        @test 3.6 < fit.params[1] < 3.74            # true Tc = 3.75 lies outside → pinned near edge
        @test fit.params[1] > 3.73
        @test_throws ArgumentError fit_collapse([R], st; bounds = (c2 = (0.0, 1.0),))
        @test_throws ArgumentError fit_collapse([R], st; bounds = (Tc = (4.0, 3.0),))
        @test_throws ArgumentError fit_collapse([R], st; bounds = (Tc = (-Inf, Inf),))
    end

    @testset "one-sided bounds: exponential map and chain rule" begin
        G = GPCollapse
        for b in ((0.0, Inf), (-Inf, 2.0), (0.05, 12.0)), z in (-2.0, 0.3, 1.5)
            h = 1e-6
            @test G.bounded_chain(b, z, 1.0) ≈ (G.bounded_value(b, z + h) - G.bounded_value(b, z - h)) / 2h rtol = 1e-7
            @test G.bounded_coord(b, G.bounded_value(b, z)) ≈ z rtol = 1e-10
        end
        @test G.bounded_value((0.0, Inf), 0.7) == exp(0.7)
        @test G.bounded_value((-Inf, 2.0), 0.7) == 2.0 - exp(0.7)
        # d nll / dz through c3 = exp(z) matches finite differences of the composed function
        p = [3.7, 0.95, 0.9, 0.01, 0.2, 1.1, 0.8, 0.3, 0.7, -0.6, 0.15, 0.9, 1.2, 0.25, 0.6]
        b = (0.0, Inf)
        nll_z(z) = collapse_nll([Rc, Mc], :dual_gp, [p[1:2]; G.bounded_value(b, z); p[4:end]]; need_grad = false)[1]
        z = G.bounded_coord(b, p[3])
        _, g = collapse_nll([Rc, Mc], :dual_gp, p)
        h = 1e-6
        @test G.bounded_chain(b, z, g[3]) ≈ (nll_z(z + h) - nll_z(z - h)) / 2h rtol = 1e-5
        # one-sided c3 > 0 fit recovers the synthetic critical point
        st = collapse_start([(c2_init = -0.5, theta3_init = 0.2)]; correction = :dual_gp, Tc_init = 3.72, c1_init = 0.9, c3_init = 1.0)
        f = fit_collapse([Mc], st; bounds = (c3 = (0.0, Inf),))
        @test f.ok && f.params[3] > 0
        @test abs(f.params[1] - 3.75) < 0.02
        @test f.params[4] ≈ -0.7 atol = 0.05
    end

    @testset "two-step Y(R) collapse (Tc = 0, c1 = 0 fixed)" begin
        st = collapse_start([(c2_init = -0.4,)]; Tc_init = 0.0, Tc_fixed = true, c1_init = 0.0, c1_fixed = true)
        fit = fit_collapse([YR], st)
        @test fit.ok && fit.params[1:2] == [0.0, 0.0]
        @test fit.params[3] ≈ -0.6 atol = 0.01
        pred = point_predictions(fit)
        @test pred.X1 ≈ YR.x                         # X1 = R when Tc = c1 = 0
    end

    @testset "simplified corrections fit ($(c))" for c in (:corr0, :corr1, :corr1u, :dual_gp)
        st = collapse_start([(c2_init = 0.0, c2_fixed = true, theta0_init = 0.2, theta3_init = 0.2, theta4_init = c === :dual_gp ? 1.0 : 0.1),
                             (c2_init = -0.5, theta0_init = 0.2, theta3_init = 0.2, theta4_init = c === :dual_gp ? 1.0 : 0.1)];
                            correction = c, Tc_init = 3.72, c1_init = 0.9, c3_init = 1.0)
        fit = fit_collapse([Rc, Mc], st; bounds = (Tc = (3.0, 4.5), c1 = (0.1, 4.0), c3 = (0.05, 12.0)))
        lead = fit_collapse([Rc, Mc], joint0)
        @test fit.ok
        @test fit.loglik > lead.loglik             # the correction captures b L^{-ω}
        @test abs(fit.params[1] - 3.75) < 0.02
    end

    @testset "predictions and χ²" begin
        fit = fit_collapse([R, M], joint0)
        chi = collapse_chi2(fit)
        for d in 1:2
            pred = point_predictions(fit, d)
            @test chi.dataset_chi2[d] ≈ sum(((pred.Y .- pred.mu) ./ pred.E) .^ 2) rtol = 1e-8
            @test chi.dataset_chi2_red[d] ≈ chi.dataset_chi2[d] / length(fit.datasets[d])
        end
        @test chi.chi2_red ≈ chi.chi2 / (chi.n_points - n_free(fit))
        # Form-0 point predictions and the scaling curve are the same function μ(X1):
        # the analytic dμ/dX1 must match the slope of a dense curve
        curve = scaling_curve(fit, 2; npoints = 4000)
        @test issorted(curve.X)
        pred = point_predictions(fit, 2)
        for i in findall(x -> curve.X[2] < x < curve.X[end - 1], pred.X1)
            j = searchsortedfirst(curve.X, pred.X1[i])
            slope = (curve.mu[j] - curve.mu[j - 1]) / (curve.X[j] - curve.X[j - 1])
            @test pred.dmu_dX1[i] ≈ slope rtol = 1e-2 atol = 1e-3 * maximum(abs, pred.dmu_dX1)
        end
        # zero errors → χ² undefined
        Z = CollapseDataset(M.L, M.x, M.y)
        @test isnan(collapse_chi2(evaluate_collapse([Z], CollapseStart(:none, fit.params[[1, 2, 7, 8, 9, 10]], trues(6)))).chi2)
        # Form-1 split: full = leading + correction
        st = collapse_start([(c2_init = -0.5, theta3_init = 0.2)]; correction = :dual_gp, Tc_init = 3.72, c1_init = 0.9)
        f1 = fit_collapse([Mc], st; bounds = (Tc = (3.0, 4.5), c1 = (0.1, 4.0), c3 = (0.05, 12.0)))
        p1 = point_predictions(f1)
        @test p1.correction ≈ p1.mu_full .- p1.mu_zero
        @test all(p1.std_full_legacy .>= p1.std_full_latent)
    end

    @testset "BSA output view, writer and parser round trip" begin
        fit = fit_collapse([R, M], joint0)
        meta, sec = collapse_bsa_output(fit; dataset = 2, xscale = 1.5)
        @test meta["form"] == 0 && meta["n_points"] == length(M)
        @test meta["n_freeparams"] == 2 + 4                # shared Tc, c1 + local c2, θ0..θ2
        @test has_point_predictions(meta)
        @test effective_chi2(meta, sec) ≈ meta["chi2"] rtol = 1e-10
        @test extract_parameter_dict(meta)["c2"][1] == fit.params[7]
        path, io = mktemp()
        close(io)
        try
            write_bsa_output(path, meta, sec)
            m2, s2 = parse_bsa_output(path)
            @test length(s2) == length(sec) && all(s2[k] == sec[k] for k in eachindex(sec))
            @test m2["chi2"] == meta["chi2"] && m2["loglik"] == meta["loglik"]
            @test m2["n_points"] == meta["n_points"] && m2["n_freeparams"] == meta["n_freeparams"]
            @test get_point_predictions(m2, s2) == get_point_predictions(meta, sec)
        finally
            rm(path; force = true)
        end
    end

    @testset "BSAConfig backend = :julia" begin
        @test_throws ArgumentError run_bsa_fit(BSAConfig(backend = :julia), BSAParameters(), M.L, M.x, M.y, M.dy)
        @test_throws ArgumentError run_bsa_fit(BSAConfig(backend = :nope, use_mc = false), BSAParameters(), M.L, M.x, M.y, M.dy)
        @test_throws ArgumentError fit_bsa_collapse(BSAConfig(backend = :cli, scaling_form = 1, correction = :corr1),
                                                    [M], collapse_start([(;)]; correction = :corr1))
        params = BSAParameters(Tc_init = 3.7, c1_init = 0.9, c2_init = 0.0, c2_fixed = true)
        meta, sec = run_bsa_fit(JULIA_CFG0, params, R.L, R.x, R.y, R.dy)
        fit = fit_collapse([R], bsa_collapse_start(JULIA_CFG0, params))
        @test extract_parameter_dict(meta)["Tc"][1] == fit.params[1]

        # File API is honoured by the julia backend (same .op contract)
        dir = mktempdir()
        try
            inp = write_bsa_input(joinpath(dir, "in.dat"), R.L, R.x, R.y, R.dy)
            @test read_bsa_input(inp).y ≈ R.y
            @test run_bsa_analysis(JULIA_CFG0, params, inp, joinpath(dir, "o.op"), joinpath(dir, "o.log"); silent = true)
            m_file, s_file = parse_bsa_output(joinpath(dir, "o.op"))
            @test extract_parameter_dict(m_file)["Tc"][1] == fit.params[1]
            @test s_file[5] == sec[5]
        finally
            rm(dir; recursive = true, force = true)
        end
    end

    @testset "bootstrap with backend = :julia" begin
        df = DataFrame(L = Int.(R.L), U = R.x, R = R.y, dR = R.dy)
        pR = BSAProblem(name = "R", L_values = [8, 12, 16, 24], data = df, x_col = :U, y_col = :R, y_err_col = :dR)
        cfg = BootstrapConfig(n_samples = 8, seed = 7, y_sample_relative_error = 0.01,
                              jitter_params = Dict(:Tc_init => 0.02))
        centerR = (Tc_init = 3.7, c1_init = 0.9, c2_init = 0.0, c2_fixed = true)
        res = bootstrap_bsa_analysis(pR, cfg, JULIA_CFG0, centerR)
        @test res.n_success == 8
        @test res.param_means["Tc"] ≈ 3.75 atol = 0.02
        if Threads.nthreads() == 1
            @test bootstrap_bsa_analysis(pR, cfg, JULIA_CFG0, centerR).bootstrap_samples == res.bootstrap_samples
        end

        meta, sec, phys = prepare_bootstrap_plot_data(pR, res, JULIA_CFG0; base_params = centerR)
        @test meta["fit_n_freeparams"] == 5 && meta["n_freeparams"] == 0
        @test !haskey(meta, "chi2_eff") && haskey(meta, "chi2")
        @test haskey(phys, "Uc") && meta["p0"] == (res.param_means["Tc"], res.param_stds["Tc"])

        # With x errors and eta_phi (the inputs that used to trigger the chi2_eff /
        # sigma_xy injection), only the xerr column is added; no χ² is injected.
        pRx = BSAProblem(name = "Rx", L_values = [8, 12, 16, 24], data = insertcols(df, :dU => fill(1e-3, nrow(df))),
                         x_col = :U, y_col = :R, y_err_col = :dR, x_err_col = :dU)
        meta, sec, _ = prepare_bootstrap_plot_data(pRx, res, JULIA_CFG0; base_params = centerR, eta_type = :eta_phi)
        @test size(sec[1], 2) == 8 && all(>(0), sec[1][:, end])
        @test haskey(meta, "chi2") && !haskey(meta, "chi2_eff") && !haskey(meta, "sigma_xy")
    end
end

@testset "parity with new_bfss-rs" begin
    bin = find_bsa_binary()
    if bin === nothing
        @info "new_bfss-rs not found (set ENV[\"BSA_BIN\"]); skipping CLI parity tests"
        @test_skip false
    else
        rng = MersenneTwister(2024)
        R = synthetic_dataset(rng; c2 = 0.0, b = 0.0)
        M = synthetic_dataset(rng; c2 = -0.7, b = 0.0)
        sizes6 = (6, 8, 12, 16, 24, 32)
        Rc = synthetic_dataset(rng; c2 = 0.0, b = 0.4, sizes = sizes6)
        Mc = synthetic_dataset(rng; c2 = -0.7, b = 0.4, sizes = sizes6)
        YR = synthetic_YR_dataset(rng)
        cli(form) = BSAConfig(backend = :cli, binary = bin, scaling_form = form, use_mc = false)
        jul(form) = BSAConfig(backend = :julia, scaling_form = form, use_mc = false, max_iter = 500, g_tol = 1e-6)

        @testset "fixed-parameter evaluation (form $form, K = $K)" for form in (0, 1), K in (1, 2)
            corr = form == 0 ? :none : :dual_gp
            loc = form == 0 ? [[0.01, 0.2, 1.1, 0.8], [-0.7, 0.15, 0.9, 1.2]] :
                              [[0.01, 0.2, 1.1, 0.8, 0.3, 0.7], [-0.7, 0.15, 0.9, 1.2, 0.25, 0.6]]
            shared = form == 0 ? [3.7, 0.95] : [3.7, 0.95, 0.9]
            p = vcat(shared, loc[1:K]...)
            st = CollapseStart(corr, p, falses(length(p)))
            ds = [Rc, Mc][1:K]
            fc = fit_bsa_collapse(cli(form), ds, st)
            @test fc.ok && fc.params == p
            @test evaluate_collapse(ds, st).loglik ≈ fc.loglik rtol = 1e-12
        end

        @testset "output sections (form $form)" for form in (0, 1)
            corr = form == 0 ? :none : :dual_gp
            p = form == 0 ? [3.7, 0.95, -0.7, 0.15, 0.9, 1.2] : [3.7, 0.95, 0.9, -0.7, 0.15, 0.9, 1.2, 0.25, 0.6]
            dir = mktempdir()
            try
                inp = write_bsa_input(joinpath(dir, "in.dat"), [Mc])
                args = String[bin, "-f", string(form), "-w", "1.3", inp]
                for v in p
                    push!(args, "0", repr(v))
                end
                run(pipeline(Cmd(args); stdout = joinpath(dir, "o.op"), stderr = devnull))
                mr, sr = parse_bsa_output(joinpath(dir, "o.op"))
                mj, sj = collapse_bsa_output(evaluate_collapse([Mc], CollapseStart(corr, p, falses(length(p)))); xscale = 1.3)
                @test mj["chi2"] ≈ mr["chi2"] rtol = 1e-10
                @test length(sj) == length(sr) == 5
                for k in 1:5
                    @test size(sj[k]) == size(sr[k])
                    @test maximum(abs.(sj[k] .- sr[k]) ./ max.(1e-12, abs.(sr[k]))) < 1e-9
                end
                @test get_point_predictions(mj, sj) |> keys == get_point_predictions(mr, sr) |> keys
                @test effective_chi2(mj, sj) ≈ effective_chi2(mr, sr) rtol = 1e-10
            finally
                rm(dir; recursive = true, force = true)
            end
        end

        @testset "MAP fits: $(name)" for (name, form, ds, st, close) in [
            ("Form-0 crossing", 0, [R], collapse_start([(c2_init = 0.0, c2_fixed = true)]; Tc_init = 3.7, c1_init = 0.9), true),
            ("Form-0 joint", 0, [R, M], collapse_start([(c2_init = 0.0, c2_fixed = true), (c2_init = -0.5,)]; Tc_init = 3.7, c1_init = 0.9), true),
            ("two-step Y(R)", 0, [YR], collapse_start([(c2_init = -0.4,)]; Tc_init = 0.0, Tc_fixed = true, c1_init = 0.0, c1_fixed = true), true),
            ("Form-1 dual-GP joint", 1, [Rc, Mc],
             collapse_start([(c2_init = 0.0, c2_fixed = true, theta3_init = 0.3), (c2_init = -0.5, theta3_init = 0.3)];
                            correction = :dual_gp, Tc_init = 3.7, c1_init = 0.9), false),
        ]
            fj = fit_bsa_collapse(jul(form), ds, st)
            fc = fit_bsa_collapse(cli(form), ds, st)
            @test fj.ok && fc.ok
            @test fj.loglik >= fc.loglik - 1e-4            # never a worse optimum than the binary
            @test abs(fj.params[1] - fc.params[1]) < (close ? 1e-4 : 1e-3)
            @test abs(fj.params[2] - fc.params[2]) < (close ? 1e-3 : 1e-2)
        end
    end
end
