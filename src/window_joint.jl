"""
    WindowJoint

Window-joint bootstrap of sliding-window data collapses: every replicate draws one resample
of the whole point table and fits every window (and every fit) on it, so window estimates
can be combined replicate by replicate with their window-to-window covariance intact.

The parts are independent and individually testable:

- [`FitWindow`](@ref), [`sliding_windows`](@ref): which rows of the point table a fit uses;
- [`replicate_rng`](@ref): the random stream of replicate `k` (independent of threads and order);
- [`CollapseFitSpec`](@ref), [`fit_windows`](@ref): one fit on every window of one resample;
- [`WindowJointRun`](@ref), [`save_run`](@ref), [`load_run`](@ref), [`merge_runs`](@ref),
  [`window_samples`](@ref): the replicate × window × parameter results and their storage;
- [`window_joint_bootstrap`](@ref): the replicate loop (threads, resume, checkpoints);
- [`window_estimates`](@ref), [`window_covariance`](@ref), [`window_gls`](@ref): per-window
  statistics and GLS extrapolation over windows with their replicate covariance;
- [`reconstruct_collapse`](@ref), [`save_reconstruction`](@ref), [`load_reconstruction`](@ref): the collapse at the replicate
  means of one window with the paper's χ²_red, ready for plotting.

How a resample is drawn is model-specific and supplied by the caller as `resample(rng)`.
"""
module WindowJoint

using Random
using Statistics
using Base.Threads
using JLD2
using ProgressMeter

using ..GPCollapse: CollapseDataset, CollapseStart, collapse_param_names, evaluate_collapse
import ..BSACore
using ..BSACore: BSAConfig, BSAParameters
using ..BootstrapStats: gls_line_bootstrap
using ..StatUtils: iqr_fence_filter
import ..BSABootstrap
using ..BSABootstrap: BootstrapResult

export FitWindow, sliding_windows, replicate_rng
export CollapseFitSpec, jitter_start, fit_windows, run_param_names
export WindowJointRun, n_replicates, window_samples, save_run, load_run, merge_runs
export window_joint_bootstrap
export window_estimates, window_covariance, window_gls
export reconstruct_collapse, save_reconstruction, load_reconstruction

## -------------------------------------------------------------------------- ##
##                                   Windows                                  ##
## -------------------------------------------------------------------------- ##

"""
    FitWindow(Lmin, Lmax, rows)
    FitWindow(L, Lmin, Lmax)

Fit window covering the sizes `Lmin ≤ L ≤ Lmax`; `rows` index the point table (the second
form selects them from the size column `L`).
"""
struct FitWindow
    Lmin::Float64
    Lmax::Float64
    rows::Vector{Int}
end

FitWindow(L::AbstractVector{<:Real}, Lmin::Real, Lmax::Real) =
    FitWindow(Float64(Lmin), Float64(Lmax), findall(l -> Lmin <= l <= Lmax, L))

Base.:(==)(a::FitWindow, b::FitWindow) = a.Lmin == b.Lmin && a.Lmax == b.Lmax && a.rows == b.rows

"""
    sliding_windows(L; width) -> Vector{FitWindow}

Windows of `width` consecutive distinct sizes of the size column `L`, ordered by `Lmin`.
"""
function sliding_windows(L::AbstractVector{<:Real}; width::Integer)
    sizes = sort(unique(L))
    1 <= width <= length(sizes) ||
        throw(ArgumentError("width must be between 1 and the number of sizes ($(length(sizes)))"))
    return [FitWindow(L, sizes[i], sizes[i + width - 1]) for i in 1:(length(sizes) - width + 1)]
end

## -------------------------------------------------------------------------- ##
##                               Random streams                               ##
## -------------------------------------------------------------------------- ##

"""
    replicate_rng(master_seed, k; stream = 0) -> Xoshiro

Random stream of replicate `k`. It depends only on `(master_seed, k, stream)`, so results do
not depend on the thread count, on the order replicates run in, or on how a run is sliced.
`stream = 0` draws the resample, `stream = 1` the start jitter.
"""
function replicate_rng(master_seed::Integer, k::Integer; stream::Integer = 0)
    (master_seed >= 0 && k >= 1 && stream >= 0) ||
        throw(ArgumentError("need master_seed ≥ 0, k ≥ 1 and stream ≥ 0"))
    return Xoshiro(UInt64[master_seed, k, stream])
end

## -------------------------------------------------------------------------- ##
##                          One fit on every window                           ##
## -------------------------------------------------------------------------- ##

"""
    CollapseFitSpec(; x, y, yerr, start, jitter = Dict())

One collapse fit of a window-joint bootstrap: observable `y` against `x` (keys of the
resampled point table), errors `yerr` (a key of the resampled table, or a fixed vector over
the whole point table), start `start::BSAParameters`, and optional uniform start jitter
`jitter` (`*_init` field => radius).

**Joint collapse** of several observables against one `x` (shared `Tc`, `c1`[, `c3`], one
`c2` and one GP per observable): give `y` as a vector of keys, `yerr` as a vector with one
entry (key or fixed vector) per observable, and `start` as a vector of `BSAParameters`, one
per observable — entry `d` gives `c2` and θ of observable `d`; the shared parameters come
from the first entry (`bsa_collapse_start`).
The parameters are then named as in [`run_param_names`](@ref)`(cfg, length(y))`
(`Tc`, `c1`, `c2_0`, `theta0_0`, …, `c2_1`, …). In a joint fit, each jittered field gets one
draw, applied to every entry whose matching `_fixed` flag (`theta_fixed` for θ) is unset.

`start` may also be a function `window::FitWindow -> start` (e.g. a different `Tc_init` on
small windows); it is called for every fit and every reconstruction of that window.
"""
struct CollapseFitSpec
    x::Symbol
    y::Union{Symbol,Vector{Symbol}}
    yerr::Union{Symbol,Vector{Float64},Vector{Union{Symbol,Vector{Float64}}}}
    start::Union{BSAParameters,Vector{BSAParameters},Function}
    jitter::Dict{Symbol,Float64}
end

function CollapseFitSpec(; x::Symbol, y::Union{Symbol,AbstractVector{Symbol}}, yerr,
                         start::Union{BSAParameters,AbstractVector{BSAParameters},Function},
                         jitter::AbstractDict = Dict{Symbol,Float64}())
    fields = fieldnames(BSAParameters)
    for (f, r) in jitter
        f in fields && endswith(String(f), "_init") || throw(ArgumentError("cannot jitter $f"))
        r >= 0 || throw(ArgumentError("jitter radius of $f must be ≥ 0"))
    end
    if y isa Symbol
        start isa AbstractVector && throw(ArgumentError("a single observable takes one BSAParameters start"))
        e = yerr isa Symbol ? yerr : Float64.(collect(yerr))
        return CollapseFitSpec(x, y, e, start, Dict{Symbol,Float64}(jitter))
    end
    n = length(y)
    n >= 2 || throw(ArgumentError("a joint fit needs at least two observables; give y as a Symbol for one"))
    yerr isa AbstractVector && length(yerr) == n && all(e -> e isa Symbol || e isa AbstractVector{<:Real}, yerr) ||
        throw(ArgumentError("a joint fit takes one yerr (key or vector) per observable"))
    start isa Function || start isa AbstractVector && length(start) == n ||
        throw(ArgumentError("a joint fit takes one BSAParameters start per observable"))
    e = Union{Symbol,Vector{Float64}}[v isa Symbol ? v : Float64.(collect(v)) for v in yerr]
    s = start isa Function ? start : collect(BSAParameters, start)
    return CollapseFitSpec(x, collect(Symbol, y), e, s, Dict{Symbol,Float64}(jitter))
end

"""Number of observables of `spec` (1 unless it is a joint fit)."""
n_datasets(spec::CollapseFitSpec) = spec.y isa Symbol ? 1 : length(spec.y)

# Start of `spec` on `window` (BSAParameters, or one per observable for a joint fit).
function window_start(spec::CollapseFitSpec, window::FitWindow)
    spec.start isa Function || return spec.start
    s = spec.start(window)
    ok = spec.y isa Symbol ? s isa BSAParameters : s isa AbstractVector{BSAParameters} && length(s) == length(spec.y)
    ok || throw(ArgumentError("start($(window.Lmin)–$(window.Lmax)) does not match the observables $(spec.y)"))
    return s
end

"""
    jitter_start(start, jitter, rng) -> BSAParameters
    jitter_start(starts::AbstractVector{BSAParameters}, jitter, rng) -> Vector{BSAParameters}

`start` with each `*_init` field of `jitter` shifted uniformly within ±radius. For the
per-observable starts of a joint fit, each field gets one draw, applied to every start
in which that field is free.
"""
function jitter_start(start::BSAParameters, jitter::AbstractDict, rng::AbstractRNG)
    isempty(jitter) && return start
    shifts = Dict(f => getfield(start, f) + (2 * rand(rng) - 1) * r for (f, r) in sort!(collect(jitter); by = first))
    return BSACore.update_parameters(start; shifts...)
end

function jitter_start(starts::AbstractVector{BSAParameters}, jitter::AbstractDict, rng::AbstractRNG)
    isempty(jitter) && return starts
    shifts = [f => (2 * rand(rng) - 1) * r for (f, r) in sort!(collect(jitter); by = first)]
    fixed_flag(f) = startswith(String(f), "theta") ? :theta_fixed : Symbol(replace(String(f), "_init" => "_fixed"))
    return [BSACore.update_parameters(s; (f => getfield(s, f) + d for (f, d) in shifts if !getfield(s, fixed_flag(f)))...)
            for s in starts]
end

"""
    run_param_names(cfg, n_datasets = 1) -> Vector{String}
    run_param_names(run::WindowJointRun, fit) -> Vector{String}

Parameter names of a fit under `cfg`: for one observable `Tc`, `c1`, [`c3`,] `c2`,
`theta0`, …; for a joint fit of `n_datasets` observables the shared ones once and the
others with a 0-based observable suffix (`c2_0`, `theta0_0`, …, `c2_1`, …). With a run,
the names stored for `fit`.
"""
run_param_names(cfg::BSAConfig, n_datasets::Integer = 1) = collapse_param_names(BSACore.gp_correction(cfg), n_datasets)

"""
    fit_windows(cfg, L, obs, spec, windows; rng = nothing) -> Matrix{Float64}

Fit `spec` on every window of the point table (`L`, `obs[key]`), returning a window ×
parameter matrix ([`run_param_names`](@ref)); a row is `NaN` when the window has non-finite
data or the fit fails. With `rng`, the start is jittered per window ([`jitter_start`](@ref)).
A joint `spec` is fitted with `fit_bsa_collapse`
on one dataset per observable.
"""
function fit_windows(cfg::BSAConfig, L::AbstractVector{<:Real}, obs::AbstractDict{Symbol},
                     spec::CollapseFitSpec, windows::AbstractVector{FitWindow};
                     rng::Union{Nothing,AbstractRNG} = nothing)
    x = obs[spec.x]
    ys = spec.y isa Symbol ? [spec.y] : spec.y
    errs = spec.y isa Symbol ? [spec.yerr] : spec.yerr
    y = [obs[k] for k in ys]
    e = [k isa Symbol ? obs[k] : k for k in errs]
    out = fill(NaN, length(windows), length(run_param_names(cfg, length(ys))))
    for (w, win) in enumerate(windows)
        r = win.rows
        start = window_start(spec, win)
        params = rng === nothing ? start : jitter_start(start, spec.jitter, rng)
        all(isfinite, view(x, r)) && all(v -> all(isfinite, view(v, r)), y) && all(v -> all(isfinite, view(v, r)), e) ||
            continue
        data = [CollapseDataset(L[r], x[r], y[d][r], e[d][r]) for d in eachindex(ys)]
        fit = BSACore.fit_bsa_collapse(cfg, data, BSACore.bsa_collapse_start(cfg, params))
        fit.ok && (out[w, :] .= fit.params)
    end
    return out
end

## -------------------------------------------------------------------------- ##
##                            Results and storage                             ##
## -------------------------------------------------------------------------- ##

"""
    WindowJointRun

Results of a window-joint bootstrap. `params[fit]` is replicate × window × parameter
(`NaN` where a fit failed or a replicate is not `done`), `nominal[fit]` the window ×
parameter fit of the unresampled table (absent when not fitted). `fingerprint` is the
caller's identifier of the input data and fit settings; runs are only resumed or merged
when it matches. `meta` carries free-form provenance.

`param_names` are the parameters of a single-observable fit; joint fits have theirs in
`fit_param_names[fit]` (see [`run_param_names`](@ref)).
"""
struct WindowJointRun
    fits::Vector{Symbol}
    windows::Vector{FitWindow}
    param_names::Vector{String}
    master_seed::Int
    fingerprint::String
    params::Dict{Symbol,Array{Float64,3}}
    nominal::Dict{Symbol,Matrix{Float64}}
    done::BitVector
    meta::Dict{String,Any}
    fit_param_names::Dict{Symbol,Vector{String}}
end

WindowJointRun(fits, windows, param_names, master_seed, fingerprint, params, nominal, done, meta) =
    WindowJointRun(fits, windows, param_names, master_seed, fingerprint, params, nominal, done, meta,
                   Dict{Symbol,Vector{String}}())

function WindowJointRun(fits::AbstractVector{Symbol}, windows::AbstractVector{FitWindow},
                        param_names::AbstractVector{<:AbstractString}, master_seed::Integer, n::Integer;
                        fingerprint::AbstractString, meta::AbstractDict = Dict{String,Any}(),
                        fit_param_names::AbstractDict = Dict{Symbol,Vector{String}}())
    n >= 1 || throw(ArgumentError("n must be ≥ 1"))
    allunique(fits) || throw(ArgumentError("fit names must be unique"))
    fpn = Dict{Symbol,Vector{String}}(f => String.(v) for (f, v) in fit_param_names)
    params = Dict(f => fill(NaN, n, length(windows), length(get(fpn, f, param_names))) for f in fits)
    return WindowJointRun(collect(fits), collect(windows), String.(param_names), Int(master_seed),
                          String(fingerprint), params, Dict{Symbol,Matrix{Float64}}(), falses(n),
                          Dict{String,Any}(meta), fpn)
end

run_param_names(run::WindowJointRun, fit::Symbol) = get(run.fit_param_names, fit, run.param_names)

"""Number of replicates the run was set up for (done or not)."""
n_replicates(run::WindowJointRun) = length(run.done)

"""
    window_samples(run, fit, param) -> Matrix{Float64}

Replicate × window samples of parameter `param` (e.g. `"Tc"`, `"c2"`) of `fit`.
"""
function window_samples(run::WindowJointRun, fit::Symbol, param::AbstractString)
    names = run_param_names(run, fit)
    j = findfirst(==(param), names)
    j === nothing && throw(ArgumentError("unknown parameter $param of $fit; have $names"))
    return run.params[fit][:, :, j]
end

function Base.show(io::IO, run::WindowJointRun)
    print(io, "WindowJointRun(", join(run.fits, ", "), "; ", length(run.windows), " windows, ",
          count(run.done), "/", n_replicates(run), " replicates done, master_seed = ", run.master_seed, ")")
end

# Runs can be resumed or merged only if they describe the same analysis: same fits, windows,
# parameters, master seed and input fingerprint. The replicate count may differ.
function check_compatible(a::WindowJointRun, b::WindowJointRun)
    for (field, what) in ((:fits, "fits"), (:windows, "windows"), (:param_names, "parameters"),
                          (:fit_param_names, "joint-fit parameters"), (:master_seed, "master seed"),
                          (:fingerprint, "input fingerprint"))
        getfield(a, field) == getfield(b, field) ||
            throw(ArgumentError("runs differ in $what: $(repr(getfield(a, field))) vs $(repr(getfield(b, field)))"))
    end
    return nothing
end

# Copy of `run` with room for `n ≥ n_replicates(run)` replicates (existing ones keep their k).
function resized(run::WindowJointRun, n::Integer)
    n0 = n_replicates(run)
    n >= n0 || throw(ArgumentError("cannot shrink a run from $n0 to $n replicates"))
    params = Dict{Symbol,Array{Float64,3}}()
    for (fit, a) in run.params
        b = fill(NaN, n, size(a, 2), size(a, 3))
        b[1:n0, :, :] .= a
        params[fit] = b
    end
    return WindowJointRun(run.fits, run.windows, run.param_names, run.master_seed, run.fingerprint, params,
                          copy(run.nominal), [run.done; falses(n - n0)], copy(run.meta), copy(run.fit_param_names))
end

const RUN_FORMAT = "BSAHelper.WindowJointRun"
const RUN_VERSION = 1    # version 2: also `fit_param_names/<fit>` (written only by runs with joint fits)

"""
    save_run(path, run)

Write `run` to a JLD2 file as plain arrays (no Julia types), atomically (temporary file +
rename), so an interrupted write never corrupts an existing checkpoint. Runs with joint
fits are written as version 2 (adds their parameter names); others as version 1.
"""
function save_run(path::AbstractString, run::WindowJointRun)
    tmp = string(path, ".tmp-", getpid(), "-", objectid(run))
    try
        jldopen(tmp, "w") do f
            f["format"] = RUN_FORMAT
            f["version"] = isempty(run.fit_param_names) ? RUN_VERSION : 2
            f["fits"] = String.(run.fits)
            f["Lmin"] = [w.Lmin for w in run.windows]
            f["Lmax"] = [w.Lmax for w in run.windows]
            f["rows"] = [w.rows for w in run.windows]
            f["param_names"] = run.param_names
            f["master_seed"] = run.master_seed
            f["fingerprint"] = run.fingerprint
            f["done"] = collect(run.done)
            f["meta"] = run.meta
            for fit in run.fits
                f["params/$fit"] = run.params[fit]
                haskey(run.nominal, fit) && (f["nominal/$fit"] = run.nominal[fit])
                haskey(run.fit_param_names, fit) && (f["fit_param_names/$fit"] = run.fit_param_names[fit])
            end
        end
        # rename(2) replaces `path` atomically; `mv(...; force = true)` would delete it first.
        Base.Filesystem.rename(tmp, path)
    catch
        rm(tmp; force = true)
        rethrow()
    end
    return path
end

"""
    load_run(path) -> WindowJointRun

Read a run written by [`save_run`](@ref).
"""
function load_run(path::AbstractString)
    jldopen(path, "r") do f
        (haskey(f, "format") && f["format"] == RUN_FORMAT) || throw(ArgumentError("$path is not a WindowJointRun file"))
        f["version"] in (RUN_VERSION, 2) || throw(ArgumentError("unsupported WindowJointRun version $(f["version"])"))
        fits = Symbol.(f["fits"])
        windows = [FitWindow(a, b, r) for (a, b, r) in zip(f["Lmin"], f["Lmax"], f["rows"])]
        nominal = Dict{Symbol,Matrix{Float64}}(fit => f["nominal/$fit"] for fit in fits if haskey(f, "nominal/$fit"))
        params = Dict{Symbol,Array{Float64,3}}(fit => f["params/$fit"] for fit in fits)
        fpn = Dict{Symbol,Vector{String}}(fit => f["fit_param_names/$fit"] for fit in fits
                                          if haskey(f, "fit_param_names/$fit"))
        return WindowJointRun(fits, windows, f["param_names"], f["master_seed"], f["fingerprint"], params,
                              nominal, BitVector(f["done"]), f["meta"], fpn)
    end
end

"""
    merge_runs(runs...) -> WindowJointRun

Combine runs of the same analysis (fits, windows, parameters, master seed and input
`fingerprint` must match) that cover different replicates, e.g. slices run on different
machines. The result holds the largest replicate count among them. A replicate done in
several runs must agree exactly. `meta` and `nominal` come from the first run that has them.
"""
function merge_runs(first_run::WindowJointRun, others::WindowJointRun...)
    foreach(r -> check_compatible(first_run, r), others)
    out = resized(first_run, maximum(n_replicates, (first_run, others...)))
    for r in others, k in findall(r.done)
        for fit in out.fits
            new = view(r.params[fit], k, :, :)
            out.done[k] && !isequal(view(out.params[fit], k, :, :), new) &&
                throw(ArgumentError("replicate $k of $fit differs between runs"))
            out.params[fit][k, :, :] .= new
        end
        out.done[k] = true
    end
    for r in others, (fit, m) in r.nominal
        haskey(out.nominal, fit) || (out.nominal[fit] = copy(m))
    end
    return out
end

## -------------------------------------------------------------------------- ##
##                               Replicate loop                               ##
## -------------------------------------------------------------------------- ##

"""
    window_joint_bootstrap(resample, specs, L, windows, cfg; n, master_seed, fingerprint, reps = 1:n,
                           nominal = nothing, resume = nothing, meta = Dict(),
                           checkpoint = nothing, checkpoint_interval = 600, progress = true)
        -> WindowJointRun

Window-joint bootstrap. Replicate `k` draws `obs = resample(replicate_rng(master_seed, k))`
(a `Dict{Symbol,Vector{Float64}}` aligned with the size column `L`) and fits every
`specs[fit]::CollapseFitSpec` on every window with that same `obs` ([`fit_windows`](@ref)).
Start jitter, if any, uses `replicate_rng(master_seed, k; stream = 1)`.
Joint fits (several observables) are fitted on the same `obs`; their parameters are named
by [`run_param_names`](@ref)`(run, fit)`.

- `fingerprint` identifies the input data and fit settings (e.g. a hash of the primitive
  file and the fit configuration); it is stored with the run.
- `reps` selects the replicates to run (a slice of `1:n`); replicates already `done` in
  `resume` are skipped. `resume` must describe the same analysis (including `fingerprint`)
  and may hold fewer replicates than `n`: its results keep their k and the rest are added.
- `nominal`: the unresampled table, fitted once without jitter (skipped if `resume` has it).
- `checkpoint(run)` is called at most every `checkpoint_interval` seconds and at the end,
  e.g. `checkpoint = r -> save_run(path, r)`.

Replicates run on all threads; `resample` must therefore be thread-safe apart from the `rng`
it receives. Results depend only on `master_seed` and `k`.
"""
function window_joint_bootstrap(resample, specs::AbstractDict{Symbol,CollapseFitSpec},
                                L::AbstractVector{<:Real}, windows::AbstractVector{FitWindow}, cfg::BSAConfig;
                                n::Integer, master_seed::Integer, fingerprint::AbstractString, reps = 1:n,
                                nominal::Union{Nothing,AbstractDict{Symbol}} = nothing,
                                resume::Union{Nothing,WindowJointRun} = nothing,
                                meta::AbstractDict = Dict{String,Any}(),
                                checkpoint = nothing, checkpoint_interval::Real = 600,
                                progress::Bool = true)
    fits = sort!(collect(keys(specs)))
    names = run_param_names(cfg)
    fit_param_names = Dict(f => run_param_names(cfg, n_datasets(specs[f])) for f in fits if n_datasets(specs[f]) > 1)
    all(k -> 1 <= k <= n, reps) || throw(ArgumentError("reps must lie in 1:$n"))
    run = WindowJointRun(fits, windows, names, master_seed, n; fingerprint, meta, fit_param_names)
    if resume !== nothing
        n >= n_replicates(resume) || throw(ArgumentError("resume run has more than n = $n replicates"))
        run = merge_runs(resume, run)
        foreach(((k, v),) -> haskey(run.meta, k) || (run.meta[k] = v), meta)
    end
    if nominal !== nothing
        for fit in fits
            haskey(run.nominal, fit) || (run.nominal[fit] = fit_windows(cfg, L, nominal, specs[fit], windows))
        end
    end

    todo = [k for k in reps if !run.done[k]]
    bar = Progress(length(todo); desc = "window-joint bootstrap: ", enabled = progress)
    lk = ReentrantLock()
    last_saved = Ref(time())
    @threads for k in todo
        obs = resample(replicate_rng(master_seed, k))
        jitter_rng = replicate_rng(master_seed, k; stream = 1)
        results = [fit_windows(cfg, L, obs, specs[fit], windows; rng = jitter_rng) for fit in fits]
        lock(lk) do
            for (fit, m) in zip(fits, results)
                run.params[fit][k, :, :] .= m
            end
            run.done[k] = true
            if checkpoint !== nothing && time() - last_saved[] > checkpoint_interval
                checkpoint(run)
                last_saved[] = time()
            end
            next!(bar)
        end
    end
    finish!(bar)
    checkpoint === nothing || checkpoint(run)
    return run
end

## -------------------------------------------------------------------------- ##
##                         Window statistics and GLS                          ##
## -------------------------------------------------------------------------- ##

# Replicate × window samples of `transform(param)` for the selected windows (NaN where missing).
function selected_samples(run::WindowJointRun, fit::Symbol, param::AbstractString, windows, transform)
    S = transform.(window_samples(run, fit, param)[:, collect(windows)])
    S[.!run.done, :] .= NaN
    return S
end

"""
    window_estimates(run, fit, param; transform = identity) -> Vector{NamedTuple}

Per window: `Lmin`, `Lmax`, and the `mean`, `std` and number `n_finite` of the finite
replicates of `transform(param)` (e.g. `transform = c -> -1 - c` for η from `c2`, or
`c -> 1 / c` for ν from `c1`, applied replicate by replicate).
"""
function window_estimates(run::WindowJointRun, fit::Symbol, param::AbstractString; transform = identity)
    S = selected_samples(run, fit, param, eachindex(run.windows), transform)
    return map(eachindex(run.windows)) do w
        v = filter(isfinite, S[:, w])
        (; Lmin = run.windows[w].Lmin, Lmax = run.windows[w].Lmax,
           mean = isempty(v) ? NaN : mean(v), std = length(v) > 1 ? std(v) : NaN, n_finite = length(v))
    end
end

"""
    window_covariance(run, fit, param; windows = all, transform = identity)
        -> (; covariance, samples, replicates)

Sample covariance between `windows` of `transform(param)`, over the replicates that are
finite in all of them (`replicates`; `samples` is replicate × window). Because every
replicate refits all windows on one resample, this is the window-to-window covariance
of the estimates.
"""
function window_covariance(run::WindowJointRun, fit::Symbol, param::AbstractString;
                           windows = eachindex(run.windows), transform = identity)
    S = selected_samples(run, fit, param, windows, transform)
    rows = findall(k -> all(isfinite, view(S, k, :)), axes(S, 1))
    length(rows) > 1 || throw(ArgumentError("need at least two replicates finite in all selected windows"))
    samples = S[rows, :]
    return (; covariance = cov(samples; dims = 1), samples, replicates = rows)
end

"""
    window_gls(run, fit, param; windows = all, transform = identity, x = w -> 1 / w.Lmax)
        -> NamedTuple

Linear GLS extrapolation of `transform(param)` over `windows` against `x(window)` (default
`1/Lmax`), with the window covariance of [`window_covariance`](@ref) inverted once and
frozen for the plug-in fit and every replicate ([`gls_line_bootstrap`](@ref)). Returns its
result plus `windows`, `x` and the `replicates` used. Which windows to use is the caller's
choice (e.g. a paper's admission rule).
"""
function window_gls(run::WindowJointRun, fit::Symbol, param::AbstractString;
                    windows = eachindex(run.windows), transform = identity, x = w -> 1 / w.Lmax)
    wc = window_covariance(run, fit, param; windows, transform)
    xs = [Float64(x(run.windows[w])) for w in windows]
    return merge(gls_line_bootstrap(xs, wc.samples; covariance = wc.covariance),
                 (; windows = collect(windows), x = xs, replicates = wc.replicates))
end

## -------------------------------------------------------------------------- ##
##                          Collapse reconstruction                           ##
## -------------------------------------------------------------------------- ##

# scaled-data columns: form 0 [X, Y, E, L, x, y, dy], form 1 [X1, Y, E, X2, L, x, y, dy]
scaled_columns(form) = form == 0 ? (L = 4, x = 5, dy = 7) : (L = 5, x = 6, dy = 8)

"""
    reconstruct_collapse(run, fit, w, spec, cfg, L, points; fence = default,
                         critical_param_name = "Uc", eta_type = :none) -> NamedTuple or nothing

Collapse of window `w` of `fit` at the replicate means, with the paper's reduced χ²:

    χ²_red = Σᵢ (Yᵢ − F(Xᵢ))² / σ²_eff,i / (N_data − N_free),
    σ²_eff = σ_Y² + F′² σ_X² − 2 F′ σ_XY,

evaluated with the model's point predictions and derivatives, in scaled coordinates.

`points` gives, for the whole point table aligned with `L` (or as a function
`rows -> NamedTuple` for the window's rows), `x`, `y`, `sigma_y` and, for fits whose x axis
is itself an observable, `sigma_x` and the same-point covariance `sigma_xy` (e.g. from
[`delta_covariance`](@ref BSAHelper.BootstrapStats.delta_covariance) on the primitive covariance of each point). Omit `sigma_x` /
`sigma_xy` (or pass `nothing`) for a coupling axis, which has no x error.

- The model is evaluated with `sigma_y` as the point error (the plotted error bars),
  every parameter fixed at its mean over the finite replicates of the window.
- `fence`: IQR fence factor applied to each parameter before the mean and std; by default
  `10` for `cfg.scaling_form = 1` (long tails, several fit branches) and none for form 0.
- ν is labelled with the mean and std of `1/c1` over the same replicates, not `1/mean(c1)`.
- `N_free` is the number of free parameters of the start of `spec` on this window under `cfg`.

Returns `nothing` when fewer than two replicates are finite or the evaluation fails; else
`metadata`, `sections`, `phys_fmt` (ready for `plot_bsa_data_collapse`, whose title and
residual panel then use this χ²), `result::BootstrapResult`, `chi2`, `chi2red`,
`chi2red_y_only`, `n_points`, `n_free`, `n_finite`, `n_done`, `Lmin`, `Lmax`. In `metadata`,
`"chi2_eff"`/`"chi2red_eff"` hold this χ² and χ²_red, `"sigma_xy"` the scaled σ_XY, and the
model's own y-only χ² is kept only as `"chi2_y_only"`.

**Joint fit** (`spec` with several observables): `points` is a vector with one such
NamedTuple per observable (or a function `rows -> vector`), and `eta_type` may be a vector
(one per observable). The GP is frozen at the replicate means with
`evaluate_collapse` (for either backend);
`metadata`, `sections` and `phys_fmt` are then vectors with one entry per observable, each in
the single-observable layout (its parameters under their bare names), and `dataset_chi2`
holds each observable's effective χ². `chi2` is their sum, `n_points` the total number of
points, and `chi2red = chi2 / (n_points − n_free)` is the fit's χ²_red (also stored as
`"chi2red_eff"` in every entry of `metadata`, while `"chi2_eff"` is the observable's own χ²).
`result` holds the joint parameter names ([`run_param_names`](@ref)).
"""
function reconstruct_collapse(run::WindowJointRun, fit::Symbol, w::Integer, spec::CollapseFitSpec,
                              cfg::BSAConfig, L::AbstractVector{<:Real}, points::Union{NamedTuple,AbstractVector,Function};
                              fence::Union{Nothing,Real} = cfg.scaling_form == 1 ? 10.0 : nothing,
                              critical_param_name::AbstractString = "Uc",
                              eta_type::Union{Symbol,AbstractVector{Symbol}} = :none)
    win = run.windows[w]
    rows = win.rows
    n_ds = n_datasets(spec)
    in_window(p) = map(v -> v === nothing ? nothing : v[rows], p)
    pts = points isa Function ? points(rows) : points isa NamedTuple ? in_window(points) : in_window.(points)
    pts_list = pts isa NamedTuple ? [pts] : pts
    length(pts_list) == n_ds && (n_ds == 1) == (pts isa NamedTuple) ||
        throw(ArgumentError("$fit has $n_ds observable(s): give points as one NamedTuple per observable"))
    for p in pts_list
        (get(p, :sigma_x, nothing) === nothing) == (get(p, :sigma_xy, nothing) === nothing) ||
            throw(ArgumentError("give both sigma_x and sigma_xy (x axis is an observable) or neither (coupling axis)"))
    end
    etas = eta_type isa Symbol ? fill(eta_type, n_ds) : eta_type
    length(etas) == n_ds || throw(ArgumentError("give one eta_type per observable"))

    names = run_param_names(run, fit)
    P = run.params[fit][:, w, :]
    finite = [k for k in axes(P, 1) if run.done[k] && all(isfinite, view(P, k, :))]
    length(finite) >= 2 || return nothing
    P = P[finite, :]
    kept(v) = fence === nothing ? v : iqr_fence_filter(v; k = fence, min_n = 8).filtered
    result = BootstrapResult(Dict(n => mean(kept(P[:, j])) for (j, n) in enumerate(names)),
                             Dict(n => std(kept(P[:, j])) for (j, n) in enumerate(names)),
                             length(finite), count(run.done),
                             [Dict(n => P[k, j] for (j, n) in enumerate(names)) for k in axes(P, 1)])

    Lw = L[rows]
    start = window_start(spec, win)
    if n_ds == 1
        rec = BSABootstrap.evaluate_at_means(Lw, pts.x, pts.y, pts.sigma_y, result, cfg; base_params = start)
        rec === nothing && return nothing
        outputs = [rec]
        results = [result]
        n_free = rec[1]["fit_n_freeparams"]
    else
        joint = joint_at_means(cfg, Lw, pts_list, result, names, start)
        joint === nothing && return nothing
        (; outputs, results, n_free) = joint
    end

    c1 = result.param_means["c1"]
    dataset_chi2, chi2_y = Float64[], Float64[]
    for ((metadata, sections), p) in zip(outputs, pts_list)
        sigma_xy = add_x_errors!(metadata, sections, c1, Lw, p)
        push!(dataset_chi2, BSACore.effective_chi2(metadata, sections; sigma_xy))
        push!(chi2_y, pop!(metadata, "chi2", NaN))
        metadata["chi2_y_only"] = chi2_y[end]
        metadata["chi2_eff"] = dataset_chi2[end]
    end
    chi2, chi2_y_only = sum(dataset_chi2), sum(chi2_y)
    n_points = sum(m["n_points"] for (m, _) in outputs)
    dof = n_points - n_free
    foreach(((m, _),) -> m["chi2red_eff"] = chi2 / dof, outputs)

    phys_fmt = map(results, etas) do r, eta
        pf = BSABootstrap.extract_and_format_physical_params(r; critical_param_name, eta_type = eta)
        if haskey(pf, "nu")
            nu = 1 ./ kept(P[:, findfirst(==("c1"), names)])
            pf["nu"] = BSABootstrap.format_physical_params(Dict("nu" => (mean(nu), std(nu))), length(nu))["nu"]
        end
        pf
    end
    common = (; result, chi2, chi2red = chi2 / dof, chi2red_y_only = chi2_y_only / dof, n_points, n_free,
              n_finite = length(finite), n_done = count(run.done), Lmin = win.Lmin, Lmax = win.Lmax)
    n_ds == 1 && return merge((; metadata = outputs[1][1], sections = outputs[1][2], phys_fmt = phys_fmt[1]), common)
    return merge((; metadata = first.(outputs), sections = last.(outputs), phys_fmt, dataset_chi2), common)
end

# Joint fit frozen at the replicate means: per observable, the single-observable output layout
# (`collapse_bsa_output`) with its parameters set to their mean ± std, and a `BootstrapResult`
# under bare names; `n_free` of the window's start.
function joint_at_means(cfg::BSAConfig, Lw, pts_list, result::BootstrapResult, names, start)
    cs = BSACore.bsa_collapse_start(cfg, start)
    values = [result.param_means[n] for n in names]
    datasets = [CollapseDataset(Lw, p.x, p.y, p.sigma_y) for p in pts_list]
    fit = evaluate_collapse(datasets, CollapseStart(cs.correction, values, cs.mask))
    fit.ok || return nothing
    pidx = BSACore.get_param_to_pidx_mapping(cfg.scaling_form)
    outputs, results = Tuple{Dict{String,Any},Vector{Matrix{Float64}}}[], BootstrapResult[]
    for d in eachindex(datasets)
        out = try
            BSACore.collapse_bsa_output(fit; dataset = d, xscale = cfg.xscale)
        catch err
            err isa ArgumentError || rethrow()
            return nothing
        end
        metadata, sections = out
        metadata["fit_n_freeparams"] = count(cs.mask)
        # bare name ("c2") => joint name ("c2_0") of this observable's parameters
        joint_name = Dict(b => (b in names ? b : "$(b)_$(d - 1)") for b in keys(pidx))
        filter!(((b, n),) -> n in names, joint_name)
        for (b, n) in joint_name
            metadata[pidx[b]] = (result.param_means[n], result.param_stds[n])
        end
        push!(outputs, (metadata, sections))
        push!(results, BootstrapResult(Dict(b => result.param_means[n] for (b, n) in joint_name),
                                       Dict(b => result.param_stds[n] for (b, n) in joint_name),
                                       result.n_success, result.n_trials,
                                       [Dict(b => s[n] for (b, n) in joint_name) for s in result.bootstrap_samples]))
    end
    return (; outputs, results, n_free = count(cs.mask))
end

# For a fit whose x axis is an observable (`p.sigma_x` given), append the x errors in scaled
# coordinates (X → L^c1 x, Y → Y / L^c2 = E/dy) to the scaled data and return the scaled σ_XY
# (also stored as `metadata["sigma_xy"]`); `nothing` for a coupling axis.
function add_x_errors!(metadata, sections, c1, Lw, p)
    sigma_x = get(p, :sigma_x, nothing)
    sigma_x === nothing && return nothing
    col = scaled_columns(get(metadata, "form", 0))
    scaled = sections[1]
    xerr, sigma_xy = zeros(size(scaled, 1)), zeros(size(scaled, 1))
    for r in axes(scaled, 1)
        Lr = scaled[r, col.L]
        cand = findall(==(Lr), Lw)
        i = cand[argmin(abs.(p.x[cand] .- scaled[r, col.x]))]
        xerr[r] = sigma_x[i] * Lr^c1
        sigma_xy[r] = p.sigma_xy[i] * Lr^c1 * scaled[r, 3] / scaled[r, col.dy]
    end
    sections[1] = hcat(scaled, xerr)
    metadata["sigma_xy"] = sigma_xy
    return sigma_xy
end

"""
    save_reconstruction(path, rec; provenance = Dict())

Write a [`reconstruct_collapse`](@ref) result to JLD2 under the keys the plotting scripts
read — `bootstrap_result`, `plot_metadata`, `plot_data_sections`, `phys_fmt`,
`fss_provenance` (which also records `chi2red`, `chi2red_y_only` and the χ²_red
definition) — using plain containers only (no BSAHelper types), so the file can be read
without reconstructing Julia types. [`load_reconstruction`](@ref) restores them. For a joint
fit, `plot_metadata`, `plot_data_sections` and `phys_fmt` are vectors (one entry per
observable) and `fss_provenance` also records `dataset_chi2`.
"""
function save_reconstruction(path::AbstractString, rec; provenance::AbstractDict = Dict{String,Any}())
    prov = merge(Dict{String,Any}(provenance),
                 Dict{String,Any}("chi2red" => rec.chi2red, "chi2red_y_only" => rec.chi2red_y_only,
                                  "n_finite" => rec.n_finite, "n_done" => rec.n_done,
                                  "chi2red_definition" => "sigma_eff^2 = sigma_Y^2 + F'^2 sigma_X^2 - 2 F' sigma_XY, " *
                                                          "divided by N_data - N_free"))
    haskey(rec, :dataset_chi2) && (prov["dataset_chi2"] = rec.dataset_chi2)
    r = rec.result
    result = Dict{String,Any}("param_means" => Dict{String,Float64}(r.param_means),
                              "param_stds" => Dict{String,Float64}(r.param_stds),
                              "n_success" => r.n_success, "n_trials" => r.n_trials,
                              "bootstrap_samples" => [Dict{String,Float64}(d) for d in r.bootstrap_samples])
    plain_phys(pf) = Dict{String,Dict{String,Any}}(
        key => merge(Dict{String,Any}(String(f) => getfield(nt, f) for f in keys(nt)),
                     Dict{String,Any}("fields" => String.(collect(keys(nt)))))
        for (key, nt) in pf)
    joint = rec.metadata isa AbstractVector
    each(f, v) = joint ? map(f, v) : f(v)
    jldsave(path; format = "BSAHelper.Reconstruction", version = 1, bootstrap_result = result,
            plot_metadata = each(Dict{String,Any}, rec.metadata),
            plot_data_sections = each(Vector{Matrix{Float64}}, rec.sections),
            phys_fmt = each(plain_phys, rec.phys_fmt), fss_provenance = prov)
    return path
end

"""
    load_reconstruction(path) -> NamedTuple

Read a file written by [`save_reconstruction`](@ref): `result::BootstrapResult`, `metadata`,
`sections`, `phys_fmt` (as `plot_bsa_data_collapse` expects; vectors for a joint fit),
`provenance`, `chi2red`, `chi2red_y_only`.
"""
function load_reconstruction(path::AbstractString)
    f = JLD2.load(path)
    get(f, "format", "") == "BSAHelper.Reconstruction" || throw(ArgumentError("$path was not written by save_reconstruction"))
    r = f["bootstrap_result"]
    result = BootstrapResult(r["param_means"], r["param_stds"], r["n_success"], r["n_trials"], r["bootstrap_samples"])
    named(pf) = Dict{String,NamedTuple}(
        key => NamedTuple{Tuple(Symbol.(d["fields"]))}(Tuple(d[k] for k in d["fields"])) for (key, d) in pf)
    phys_fmt = f["phys_fmt"] isa AbstractVector ? map(named, f["phys_fmt"]) : named(f["phys_fmt"])
    prov = f["fss_provenance"]
    return (; result, metadata = f["plot_metadata"], sections = f["plot_data_sections"], phys_fmt, provenance = prov,
            chi2red = prov["chi2red"], chi2red_y_only = prov["chi2red_y_only"])
end

end # module
