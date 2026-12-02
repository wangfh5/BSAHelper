using BSAHelper
using Random
using Test

# Point table of a crossing observable R(U, L) and an order parameter m2(U, L) on sizes 8…32.
function window_joint_table()
    L, U, R, m2 = Float64[], Float64[], Float64[], Float64[]
    for Ls in (8, 12, 16, 24, 32), u in range(3.5, 4.0; length = 9)
        z = (u - 3.75) * Ls
        push!(L, Ls); push!(U, u); push!(R, 0.5 + 0.4 * tanh(z)); push!(m2, Ls^-0.7 * (1.2 + tanh(z)))
    end
    return (; L, U, R, m2, dR = fill(0.004, length(L)), dm2 = 0.01 .* m2)
end

@testset "WindowJoint" begin
    t = window_joint_table()
    cfg = BSAConfig(backend = :julia, scaling_form = 0, use_mc = false)
    specs = Dict(
        :R_U => CollapseFitSpec(x = :U, y = :R, yerr = t.dR,
                                start = BSAParameters(Tc_init = 3.7, c1_init = 0.9, c2_init = 0.0, c2_fixed = true)),
        :m2_R => CollapseFitSpec(x = :R, y = :m2, yerr = t.dm2,
                                 start = BSAParameters(Tc_init = 0.0, Tc_fixed = true, c1_init = 0.0, c1_fixed = true,
                                                       c2_init = -0.5)))
    nominal = Dict(:U => t.U, :R => t.R, :m2 => t.m2)
    resample(rng) = Dict(:U => t.U, :R => t.R .+ t.dR .* randn(rng, length(t.R)),
                         :m2 => t.m2 .+ t.dm2 .* randn(rng, length(t.m2)))

    @testset "windows" begin
        w = sliding_windows(t.L; width = 3)
        @test [(x.Lmin, x.Lmax) for x in w] == [(8, 16), (12, 24), (16, 32)]
        @test w[2].rows == findall(l -> 12 <= l <= 24, t.L) && length(w[2].rows) == 27
        @test FitWindow(t.L, 12, 24) == w[2]
        @test_throws ArgumentError sliding_windows(t.L; width = 6)
    end

    @testset "replicate streams" begin
        @test randn(replicate_rng(7, 3), 4) == randn(replicate_rng(7, 3), 4)
        @test randn(replicate_rng(7, 3)) != randn(replicate_rng(7, 4))
        @test randn(replicate_rng(7, 3)) != randn(replicate_rng(7, 3; stream = 1))
        @test_throws ArgumentError replicate_rng(-1, 1)
    end

    windows = sliding_windows(t.L; width = 3)

    @testset "fit_windows" begin
        names = run_param_names(cfg)
        @test names == ["Tc", "c1", "c2", "theta0", "theta1", "theta2"]
        m = fit_windows(cfg, t.L, nominal, specs[:R_U], windows)
        @test size(m) == (3, 6)
        @test all(abs.(m[:, 1] .- 3.75) .< 0.01) && all(0.7 .< m[:, 2] .< 1.2)   # coarse grid biases c1 at large L
        m2 = fit_windows(cfg, t.L, nominal, specs[:m2_R], windows)
        @test all(abs.(m2[:, 3] .+ 0.7) .< 0.05)
        bad = merge(nominal, Dict(:R => [i == 1 ? NaN : r for (i, r) in enumerate(t.R)]))
        mb = fit_windows(cfg, t.L, bad, specs[:R_U], windows)
        @test all(isnan, mb[1, :]) && mb[2:3, :] == m[2:3, :]          # only the window holding the NaN
        jit = CollapseFitSpec(x = :U, y = :R, yerr = t.dR, start = specs[:R_U].start, jitter = Dict(:Tc_init => 0.05))
        @test jitter_start(jit.start, jit.jitter, replicate_rng(1, 1)).Tc_init != 3.7
        @test fit_windows(cfg, t.L, nominal, jit, windows; rng = replicate_rng(1, 1)) ==
              fit_windows(cfg, t.L, nominal, jit, windows; rng = replicate_rng(1, 1))
        @test_throws ArgumentError CollapseFitSpec(x = :U, y = :R, yerr = t.dR, start = jit.start, jitter = Dict(:Tc_fixed => 1.0))
    end

    @testset "replicate loop, slices, resume, storage" begin
        run = window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 4, master_seed = 11, fingerprint = "fp1",
                                     nominal = nominal, meta = Dict("source" => "test"), progress = false)
        @test run.fits == [:R_U, :m2_R] && all(run.done) && n_replicates(run) == 4
        @test size(run.params[:R_U]) == (4, 3, 6) && size(run.nominal[:m2_R]) == (3, 6)
        tc = window_samples(run, :R_U, "Tc")
        @test all(isfinite, tc) && all(abs.(tc .- 3.75) .< 0.02)
        @test length(unique(tc[:, 1])) == 4                               # replicates differ
        @test_throws ArgumentError window_samples(run, :R_U, "nu")

        # slices merged == full run; resume completes a partial run identically
        a = window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 4, master_seed = 11, fingerprint = "fp1", reps = 1:2,
                                   nominal = nominal, progress = false)
        b = window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 4, master_seed = 11, fingerprint = "fp1", reps = 3:4,
                                   progress = false)
        @test count(a.done) == 2 && all(isnan, a.params[:R_U][3:4, :, :])
        merged = merge_runs(a, b)
        @test all(merged.done) && all(isequal(merged.params[f], run.params[f]) for f in run.fits)
        @test merged.nominal == run.nominal
        saved = Ref(0)
        resumed = window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 4, master_seed = 11, fingerprint = "fp1", resume = a,
                                         checkpoint = r -> (saved[] += 1), progress = false)
        @test saved[] >= 1 && all(isequal(resumed.params[f], run.params[f]) for f in run.fits)
        @test_throws ArgumentError merge_runs(a, window_joint_bootstrap(resample, specs, t.L, windows, cfg;
                                              n = 4, master_seed = 12, fingerprint = "fp1", reps = 1:1, progress = false))

        # a different input fingerprint is refused by resume and merge, and the old one is kept
        other = window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 4, master_seed = 11,
                                       fingerprint = "fp2", reps = 3:4, progress = false)
        @test_throws ArgumentError merge_runs(a, other)
        @test_throws ArgumentError window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 4, master_seed = 11,
                                                          fingerprint = "fp2", resume = a, progress = false)
        @test a.fingerprint == "fp1"

        # resume into more replicates: done ones keep their k, the rest are added
        grown = window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 6, master_seed = 11,
                                       fingerprint = "fp1", resume = run, progress = false)
        six = window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 6, master_seed = 11,
                                     fingerprint = "fp1", nominal = nominal, progress = false)
        @test n_replicates(grown) == 6 && all(grown.done)
        @test all(isequal(grown.params[f], six.params[f]) for f in run.fits) && grown.nominal == run.nominal
        @test n_replicates(merge_runs(a, window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 6,
                                      master_seed = 11, fingerprint = "fp1", reps = 5:6, progress = false))) == 6
        @test_throws ArgumentError window_joint_bootstrap(resample, specs, t.L, windows, cfg; n = 3, master_seed = 11,
                                                          fingerprint = "fp1", resume = run, progress = false)

        mktempdir() do dir
            path = joinpath(dir, "run.jld2")
            save_run(path, a)
            save_run(path, run)                                              # replaces an existing checkpoint
            back = load_run(path)
            @test back.fits == run.fits && back.windows == run.windows && back.param_names == run.param_names
            @test back.master_seed == 11 && back.fingerprint == "fp1" && back.done == run.done
            @test back.meta["source"] == "test"
            @test all(isequal(back.params[f], run.params[f]) for f in run.fits) && back.nominal == run.nominal
            @test readdir(dir) == ["run.jld2"]                               # no temporary left behind
            blocked = mkpath(joinpath(dir, "blocked"))                       # rename onto a non-empty directory fails
            touch(joinpath(blocked, "x"))
            @test_throws Exception save_run(blocked, run)
            @test readdir(dir) == ["blocked", "run.jld2"]                    # temporary file cleaned up
        end
    end
end
