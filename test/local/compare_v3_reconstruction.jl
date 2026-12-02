#=
Local (not CI) check of `reconstruct_collapse` against the χ²_red tables written by
DataAnalysisScriptsforDQMC's `scripts/joint-v3/2-reconstruct-collapse.jl`.

The model physics below (observables as functions of the primitives) is copied from that
script; everything else — loading the V3 replicates into a `WindowJointRun`, the delta-method
point errors, the reconstruction and χ²_red — goes through the BSAHelper API, as the migrated
scripts will.

Usage, in an environment with this BSAHelper and the honeycomb-Gutzwiller dependencies:

  julia --project=<env> compare_v3_reconstruction.jl <code_root> <data_root> <model> [form1omega<ω>] [backend] [csv|jld]

`code_root` is examples/honeycomb-Gutzwiller of a checkout (for its `src/`), `data_root` the
directory holding `<model>/data` and `<model>/results`. The reference is the χ²_red table
(`csv`, default) or the per-window files `v3_<fit>_L_<Lmin>_<Lmax>.jld2` (`jld`), whose
`plot_metadata["chi2_eff"]` / (N_data − N_free) is the χ²_red they display.
=#
using BSAHelper, CSV, DataFrames, JLD2, Printf, Statistics

const CODE_ROOT, DATA_ROOT, MODEL = ARGS[1], ARGS[2], ARGS[3]
const VARIANT = length(ARGS) >= 4 ? ARGS[4] : ""
const BACKEND = Symbol(length(ARGS) >= 5 ? ARGS[5] : "cli")
const REFERENCE = length(ARGS) >= 6 ? ARGS[6] : "csv"
const OMEGA = isempty(VARIANT) ? nothing : parse(Float64, replace(VARIANT, "form1omega" => ""))
const FORM = OMEGA === nothing ? 0 : 1

include(joinpath(CODE_ROOT, "src", "common_functions.jl"))
include(joinpath(CODE_ROOT, "src", "fss_model_config.jl"))
include(joinpath(CODE_ROOT, "src", "background_suppressed.jl"))
include(joinpath(CODE_ROOT, "src", "joint_v3_results.jl"))
using .FSSModelConfig, .BackgroundSuppressed, .JointV3Results

dir = joinpath(DATA_ROOT, MODEL)
data = DataFrame(JLD2.load(joinpath(dir, "data", "all_observables.jld2"), "all_observables"))
preset = FSSModelConfig.get_fss_preset(data)
coupling = preset.coupling_col
payload = JLD2.load(joinpath(dir, "data", "background_suppressed_primitives.jld2"))
table = sort(FSSModelConfig.filter_collapse_table(filter(:L => >=(L_MIN), DataFrame(payload["primitives"])), preset),
             [:L, coupling])
names_all = Symbol.(payload["primitive_names"])
FERMION = fermion_spec(names_all)

# ---- model physics (from 2-reconstruct-collapse.jl, equal-time source) ----
iS0, iS1, iS2, iC = (findfirst(==(n), names_all) for n in (:S0, :S1, :S2, :Cmax))
norm_factor, cell_norm = payload["order_norm_factor"], get(payload, "cell_norm", 4)
OBS = Dict{Symbol, Function}(
    :R => (p, L) -> correlation_ratio(p[iS0], p[iS1]),
    :m2 => (p, L) -> p[iS0] / order_norm(L, norm_factor; cell_norm),
    :RD => (p, L) -> ratio_delta(p[iS0], p[iS1], p[iS2]),
    :dm2 => (p, L) -> (p[iS0] - p[iS1]) / order_norm(L, norm_factor; cell_norm),
    :Cmax => (p, L) -> p[iC],
    :gab => (p, L) -> FERMION.fun(p[FERMION.idx]))

# ---- point values and delta-method errors (BootstrapStats) ----
value(name) = [OBS[name](r.mean, r.L) for r in eachrow(table)]
covar(a, b) = [delta_covariance(p -> OBS[a](p, r.L), p -> OBS[b](p, r.L), r.mean, r.cov) for r in eachrow(table)]
L = Float64.(table.L)

# ---- V3 archive → WindowJointRun ----
v3 = load_joint_v3(joinpath(dir, "results"); n = 1000, width = 6, omega_init = OMEGA)
cfg = make_bsa_config(get(ENV, "BSA_BIN", "new_bfss-rs"), FORM; xscale = 1.8, backend = BACKEND)
names = run_param_names(cfg)
windows = [FitWindow(L, a, b) for (a, b) in zip(v3.wins_Lmin, v3.wins_Lmax)]
fits = sort!(collect(keys(v3.fits)))
params = Dict(fit => (e = v3.fits[fit]; e.params[:, :, [findfirst(==(n), e.param_names) for n in names]]) for fit in fits)
run = WindowJointRun(fits, windows, names, 12345, "archive", params, Dict{Symbol,Matrix{Float64}}(),
                     BitVector(v3.fits[first(fits)].done), Dict{String,Any}())

ref = if REFERENCE == "csv"
    CSV.read(joinpath(dir, "results", isempty(VARIANT) ? "v3_collapse_chi2red.csv" : "v3_collapse_chi2red_$(VARIANT).csv"),
             DataFrame)
else
    wdir = isempty(VARIANT) ? joinpath(dir, "results") : joinpath(dir, "results", "v3_$(VARIANT)")
    DataFrame(map(filter(f -> occursin(r"^v3_.*_L_\d+_\d+\.jld2$", f), readdir(wdir))) do file
        m = match(r"^v3_(.*)_L_(\d+)_(\d+)\.jld2$", file)
        f = JLD2.load(joinpath(wdir, file))
        md = f["plot_metadata"]
        dof = md["n_points"] - md["fit_n_freeparams"]
        (; fit = m[1], Lmin = parse(Int, m[2]), Lmax = parse(Int, m[3]), n_finite = f["fss_provenance"]["n_finite"],
           n_points = md["n_points"], n_free = md["fit_n_freeparams"], chi2red = md["chi2_eff"] / dof,
           chi2red_y_only = md["chi2"] / dof)
    end)
end
rows = []
for fit in fits
    (; x, y, init_field, eta_type) = FIT_SPECS[fit]
    spec = CollapseFitSpec(x = x, y = y, yerr = zeros(length(L)), start = BSAParameters(; getproperty(preset, init_field)...))
    points = x == :coupling ? (x = Float64.(table[:, coupling]), y = value(y), sigma_y = sqrt.(covar(y, y))) :
             (x = value(x), y = value(y), sigma_y = sqrt.(covar(y, y)), sigma_x = sqrt.(covar(x, x)), sigma_xy = covar(x, y))
    crit = x == :coupling ? preset.critical_param_name : "none"
    for w in eachindex(windows)
        r = reconstruct_collapse(run, fit, w, spec, cfg, L, points; critical_param_name = crit, eta_type = eta_type)
        r === nothing && continue
        i = findfirst(k -> ref.fit[k] == String(fit) && ref.Lmin[k] == r.Lmin && ref.Lmax[k] == r.Lmax, 1:nrow(ref))
        i === nothing && continue
        push!(rows, (; fit = String(fit), Lmin = Int(r.Lmin), Lmax = Int(r.Lmax), chi2red = r.chi2red, ref = ref.chi2red[i],
                     rel = abs(r.chi2red - ref.chi2red[i]) / abs(ref.chi2red[i]),
                     rel_y_only = abs(r.chi2red_y_only - ref.chi2red_y_only[i]) / abs(ref.chi2red_y_only[i]),
                     n_ok = r.n_points == ref.n_points[i] && r.n_free == ref.n_free[i] && r.n_finite == ref.n_finite[i]))
    end
end
df = DataFrame(rows)
@printf("%s %s backend=%s reference=%s: %d windows compared (reference rows %d)\n", MODEL,
        isempty(VARIANT) ? "form0" : VARIANT, BACKEND, REFERENCE, nrow(df), nrow(ref))
@printf("  max relative difference: chi2red %.2e, chi2red_y_only %.2e; n_points/n_free/n_finite all equal: %s\n",
        maximum(df.rel), maximum(df.rel_y_only), all(df.n_ok))
for g in groupby(df, :fit)
    @printf("  %-8s %2d windows  max rel %.2e\n", g.fit[1], nrow(g), maximum(g.rel))
end
