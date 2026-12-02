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
- [`window_joint_bootstrap`](@ref): the replicate loop (threads, resume, checkpoints).

How a resample is drawn is model-specific and supplied by the caller as `resample(rng)`.
"""
module WindowJoint

using Random
using Base.Threads
using JLD2
using ProgressMeter

using ..GPCollapse: CollapseDataset, collapse_param_names
import ..BSACore
using ..BSACore: BSAConfig, BSAParameters

export FitWindow, sliding_windows, replicate_rng
export CollapseFitSpec, jitter_start, fit_windows, run_param_names
export WindowJointRun, n_replicates, window_samples, save_run, load_run, merge_runs
export window_joint_bootstrap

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
"""
struct CollapseFitSpec
    x::Symbol
    y::Symbol
    yerr::Union{Symbol,Vector{Float64}}
    start::BSAParameters
    jitter::Dict{Symbol,Float64}
end

function CollapseFitSpec(; x::Symbol, y::Symbol, yerr, start::BSAParameters,
                         jitter::AbstractDict = Dict{Symbol,Float64}())
    fields = fieldnames(BSAParameters)
    for (f, r) in jitter
        f in fields && endswith(String(f), "_init") || throw(ArgumentError("cannot jitter $f"))
        r >= 0 || throw(ArgumentError("jitter radius of $f must be ≥ 0"))
    end
    e = yerr isa Symbol ? yerr : Float64.(collect(yerr))
    return CollapseFitSpec(x, y, e, start, Dict{Symbol,Float64}(jitter))
end

"""
    jitter_start(start, jitter, rng) -> BSAParameters

`start` with each `*_init` field of `jitter` shifted uniformly within ±radius.
"""
function jitter_start(start::BSAParameters, jitter::AbstractDict, rng::AbstractRNG)
    isempty(jitter) && return start
    shifts = Dict(f => getfield(start, f) + (2 * rand(rng) - 1) * r for (f, r) in sort!(collect(jitter); by = first))
    return BSACore.update_parameters(start; shifts...)
end

"""
    run_param_names(cfg) -> Vector{String}

Parameter names of a single-observable fit under `cfg` (`Tc`, `c1`, [`c3`,] `c2`, `theta0`, …).
"""
run_param_names(cfg::BSAConfig) = collapse_param_names(BSACore.gp_correction(cfg), 1)

"""
    fit_windows(cfg, L, obs, spec, windows; rng = nothing) -> Matrix{Float64}

Fit `spec` on every window of the point table (`L`, `obs[key]`), returning a window ×
parameter matrix ([`run_param_names`](@ref)); a row is `NaN` when the window has non-finite
data or the fit fails. With `rng`, the start is jittered per window ([`jitter_start`](@ref)).
"""
function fit_windows(cfg::BSAConfig, L::AbstractVector{<:Real}, obs::AbstractDict{Symbol},
                     spec::CollapseFitSpec, windows::AbstractVector{FitWindow};
                     rng::Union{Nothing,AbstractRNG} = nothing)
    x, y = obs[spec.x], obs[spec.y]
    e = spec.yerr isa Symbol ? obs[spec.yerr] : spec.yerr
    out = fill(NaN, length(windows), length(run_param_names(cfg)))
    for (w, win) in enumerate(windows)
        r = win.rows
        params = rng === nothing ? spec.start : jitter_start(spec.start, spec.jitter, rng)
        all(isfinite, view(x, r)) && all(isfinite, view(y, r)) && all(isfinite, view(e, r)) || continue
        data = CollapseDataset(L[r], x[r], y[r], e[r])
        fit = BSACore.fit_bsa_collapse(cfg, [data], BSACore.bsa_collapse_start(cfg, params))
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
end

function WindowJointRun(fits::AbstractVector{Symbol}, windows::AbstractVector{FitWindow},
                        param_names::AbstractVector{<:AbstractString}, master_seed::Integer, n::Integer;
                        fingerprint::AbstractString, meta::AbstractDict = Dict{String,Any}())
    n >= 1 || throw(ArgumentError("n must be ≥ 1"))
    allunique(fits) || throw(ArgumentError("fit names must be unique"))
    params = Dict(f => fill(NaN, n, length(windows), length(param_names)) for f in fits)
    return WindowJointRun(collect(fits), collect(windows), String.(param_names), Int(master_seed),
                          String(fingerprint), params, Dict{Symbol,Matrix{Float64}}(), falses(n),
                          Dict{String,Any}(meta))
end

"""Number of replicates the run was set up for (done or not)."""
n_replicates(run::WindowJointRun) = length(run.done)

"""
    window_samples(run, fit, param) -> Matrix{Float64}

Replicate × window samples of parameter `param` (e.g. `"Tc"`, `"c2"`) of `fit`.
"""
function window_samples(run::WindowJointRun, fit::Symbol, param::AbstractString)
    j = findfirst(==(param), run.param_names)
    j === nothing && throw(ArgumentError("unknown parameter $param; have $(run.param_names)"))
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
                          (:master_seed, "master seed"), (:fingerprint, "input fingerprint"))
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
                          copy(run.nominal), [run.done; falses(n - n0)], copy(run.meta))
end

const RUN_FORMAT = "BSAHelper.WindowJointRun"
const RUN_VERSION = 1

"""
    save_run(path, run)

Write `run` to a JLD2 file as plain arrays (no Julia types), atomically (temporary file +
rename), so an interrupted write never corrupts an existing checkpoint.
"""
function save_run(path::AbstractString, run::WindowJointRun)
    tmp = string(path, ".tmp-", getpid(), "-", objectid(run))
    try
        jldopen(tmp, "w") do f
            f["format"] = RUN_FORMAT
            f["version"] = RUN_VERSION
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
        f["version"] == RUN_VERSION || throw(ArgumentError("unsupported WindowJointRun version $(f["version"])"))
        fits = Symbol.(f["fits"])
        windows = [FitWindow(a, b, r) for (a, b, r) in zip(f["Lmin"], f["Lmax"], f["rows"])]
        nominal = Dict{Symbol,Matrix{Float64}}(fit => f["nominal/$fit"] for fit in fits if haskey(f, "nominal/$fit"))
        params = Dict{Symbol,Array{Float64,3}}(fit => f["params/$fit"] for fit in fits)
        return WindowJointRun(fits, windows, f["param_names"], f["master_seed"], f["fingerprint"], params,
                              nominal, BitVector(f["done"]), f["meta"])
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
    all(k -> 1 <= k <= n, reps) || throw(ArgumentError("reps must lie in 1:$n"))
    run = WindowJointRun(fits, windows, names, master_seed, n; fingerprint, meta)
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

end # module
