# Included inside `BSACore`: backend dispatch between the external `new_bfss-rs`
# executable (`:cli`) and the in-memory `GPCollapse` solver (`:julia`), plus the
# conversion of a `CollapseFit` into the `(metadata, data_sections)` structure
# returned by `parse_bsa_output`, so plotting and χ² helpers work unchanged.

## -------------------------------------------------------------------------- ##
##                              BSA input files                               ##
## -------------------------------------------------------------------------- ##

"""
    write_bsa_input(path, L, x, y, dy)
    write_bsa_input(path, datasets::AbstractVector{CollapseDataset})

Write BSA input: `L X Observable Error` rows (blank line between sizes); several
datasets use the `ID L X Observable Error` multi-dataset format (`-n K`).
"""
write_bsa_input(path::AbstractString, L, x, y, dy) =
    write_bsa_input(path, [CollapseDataset(L, x, y, dy)])

function write_bsa_input(path::AbstractString, datasets::AbstractVector{CollapseDataset})
    multi = length(datasets) > 1
    open(path, "w") do io
        println(io, multi ? "# ID\tL\tX\tObservable\tError" : "# L\tX\tObservable\tError")
        for (id, d) in enumerate(datasets)
            prev_L = nothing
            for i in eachindex(d.L)
                prev_L !== nothing && d.L[i] != prev_L && println(io)
                prev_L = d.L[i]
                multi && @printf(io, "%3d\t", id - 1)
                @printf(io, "%6d\t% .17e\t% .17e\t% .17e\n", round(Int, d.L[i]), d.x[i], d.y[i], d.dy[i])
            end
            multi && println(io)
        end
    end
    return path
end

"""
    read_bsa_input(path) -> CollapseDataset

Read a single-dataset BSA input file (`L X Observable Error` rows; `#` comments and
malformed lines are skipped, as in `new_bfss-rs`).
"""
function read_bsa_input(path::AbstractString)
    L, x, y, dy = Float64[], Float64[], Float64[], Float64[]
    for line in eachline(path)
        (isempty(line) || startswith(line, "#")) && continue
        fields = split(line)
        length(fields) >= 4 || continue
        vals = tryparse.(Float64, fields[1:4])
        any(isnothing, vals) && continue
        push!(L, vals[1]); push!(x, vals[2]); push!(y, vals[3]); push!(dy, vals[4])
    end
    isempty(L) && throw(ArgumentError("No valid data points in $path"))
    return CollapseDataset(L, x, y, dy)
end

## -------------------------------------------------------------------------- ##
##                        Backend-agnostic collapse fits                      ##
## -------------------------------------------------------------------------- ##

"""
    bsa_collapse_start(cfg, params) -> CollapseStart
    bsa_collapse_start(cfg, params::AbstractVector) -> CollapseStart

Translate single-dataset `BSAParameters` (or a NamedTuple of its fields) into the
`GPCollapse` start vector for the kernel selected by `cfg`. With a vector (one entry per
dataset of a joint collapse), each entry gives its dataset's `c2` and θ; the shared
`Tc`, `c1`, `c3` (values and `_fixed` flags) are taken from the first entry.
"""
bsa_collapse_start(cfg::BSAConfig, params) = bsa_collapse_start(cfg, [params])

function bsa_collapse_start(cfg::BSAConfig, params::AbstractVector)
    ps = [ensure_parameters(q) for q in params]
    p = first(ps)
    return GPCollapse.collapse_start(ps; correction = gp_correction(cfg),
        Tc_init = p.Tc_init, c1_init = p.c1_init, c3_init = p.c3_init,
        Tc_fixed = p.Tc_fixed, c1_fixed = p.c1_fixed, c3_fixed = p.c3_fixed)
end

"""
    fit_bsa_collapse(cfg, datasets, start::CollapseStart) -> CollapseFit

Fit one dataset, or several as a joint collapse (shared `Tc, c1[, c3]`), with the backend selected
by `cfg.backend`:
- `:julia` → `GPCollapse.fit_collapse(datasets, start; cfg.bounds, cfg.max_iter, cfg.g_tol)`
- `:cli`   → `new_bfss-rs [-c] -f form -n K` on a temporary input file; the returned
  `CollapseFit` carries the binary's `Global p[i]` and log-likelihood (`converged` is
  reported as `true`, `iterations = 0`).

Either way the result feeds `collapse_chi2`, `point_predictions`, `scaling_curve` and
`collapse_bsa_output`, which evaluate the (identical) GP model in Julia.
"""
function fit_bsa_collapse(cfg::BSAConfig, datasets::AbstractVector, start::CollapseStart)
    correction = gp_correction(cfg)
    start.correction === correction || throw(ArgumentError(
        "start was built for :$(start.correction) but cfg selects :$correction"))
    ds = collect(CollapseDataset, datasets)
    if cfg.backend === :julia
        check_julia_backend(cfg)
        return GPCollapse.fit_collapse(ds, start; bounds = cfg.bounds, max_iter = cfg.max_iter, g_tol = cfg.g_tol)
    end
    return cli_collapse_fit(cfg, ds, start)
end

function cli_collapse_fit(cfg::BSAConfig, ds::Vector{CollapseDataset}, start::CollapseStart)
    failed = CollapseFit(ds, start.correction, copy(start.values), copy(start.mask), NaN, false, false, 0)
    workdir = mktempdir(; prefix = "bsa_cli_")
    try
        input = write_bsa_input(joinpath(workdir, "input.dat"), ds)
        cmd = String[resolve_bsa_binary(cfg.binary)]
        cfg.use_mc && push!(cmd, "-c")
        push!(cmd, "-f", string(cfg.scaling_form), "-w", string(cfg.xscale))
        length(ds) > 1 && push!(cmd, "-n", string(length(ds)))
        append!(cmd, cfg.cli_args)
        push!(cmd, input)
        for (m, v) in zip(start.mask, start.values)
            push!(cmd, m ? "1" : "0", @sprintf("%.17g", v))
        end
        op_path = joinpath(workdir, "output.op")
        ok = try
            open(op_path, "w") do op_io
                run(pipeline(Cmd(cmd); stdout = op_io, stderr = devnull))
            end
            true
        catch
            false
        end
        ok || return failed
        p = fill(NaN, length(start.values))
        loglik = NaN
        for line in eachline(op_path)
            if startswith(line, "# Log-likelihood =")
                loglik = parse(Float64, strip(split(line, '='; limit = 2)[2]))
            elseif (m = match(r"^# Global p\[(\d+)\]\s*=\s*(\S+)", line)) !== nothing
                idx = parse(Int, m.captures[1]) + 1
                idx <= length(p) && (p[idx] = parse(Float64, m.captures[2]))
            end
        end
        good = all(isfinite, p) && isfinite(loglik)
        return CollapseFit(ds, start.correction, p, copy(start.mask), loglik, good, good, 0)
    finally
        rm(workdir; recursive = true, force = true)
    end
end

## -------------------------------------------------------------------------- ##
##                 CollapseFit → parse_bsa_output-compatible view             ##
## -------------------------------------------------------------------------- ##

const _FORM0_PREDICTION_COLUMNS = ["row", "X1", "Y", "E", "mu", "std_latent", "dmu_dX1", "L", "T", "A", "dA"]
const _FORM1_PREDICTION_COLUMNS = ["row", "X1", "X2", "Y", "E", "mu_full", "std_full_latent", "std_full_legacy",
    "mu_zero", "std_zero_latent", "std_zero_legacy", "cov_full_zero_latent", "correction",
    "std_correction_latent", "dmu_full_dX1", "dmu_zero_dX1", "L", "T", "A", "dA"]

"""
    collapse_bsa_output(fit; dataset=1, xscale=1.0) -> (metadata, data_sections)

Present dataset `dataset` of a `CollapseFit` exactly like `parse_bsa_output` presents a
single-dataset `new_bfss-rs` output file:

- `data_sections[1]` scaled data (Form-0 `X Y E L T A dA`; Form-1 `X1 Y E X2 L T A dA`)
- `data_sections[2]` scaling function grid `X mu sigma`
- `data_sections[3]`, `[4]` the same in normalised internal coordinates
- `data_sections[5]` the named `point_predictions` section

`metadata` holds `form`, `n_points`, `n_freeparams` (free parameters that act on this
dataset), `chi2` (raw), `loglik` (whole fit), `p0…` (local parameters in the BSA
single-dataset order, with `NaN` errors), plus `backend`, `correction`, `converged`.
"""
function collapse_bsa_output(fit::CollapseFit; dataset::Integer = 1, xscale::Real = 1.0)
    d = dataset
    form = GPCollapse.scaling_form(fit.correction)
    lp = GPCollapse.local_params(fit, d)
    pred = GPCollapse.point_predictions(fit, d)
    curve = GPCollapse.scaling_curve(fit, d; xscale = xscale)
    st = GPCollapse.posterior_state(fit, d)
    t = st.t
    raw = (pred.L, pred.T, pred.A, pred.dA)
    if form == 0
        scaled = hcat(pred.X1, pred.Y, pred.E, raw...)
        internal = hcat(t.x1, t.y, t.e, raw...)
    else
        scaled = hcat(pred.X1, pred.Y, pred.E, pred.X2, raw...)
        internal = hcat(t.x1, t.y, t.e, t.x2, raw...)
    end
    columns = form == 0 ? _FORM0_PREDICTION_COLUMNS : _FORM1_PREDICTION_COLUMNS
    predictions = reduce(hcat, (getproperty(pred, Symbol(c)) for c in columns))
    sections = Matrix{Float64}[scaled, hcat(curve.X, curve.mu, curve.sigma),
                               internal, hcat(curve.x1, curve.mu_internal, curve.sigma_internal), predictions]

    n_sh = form == 0 ? 2 : 3
    n_lo = form == 0 ? 4 : 6
    local_mask = vcat(fit.mask[1:n_sh], fit.mask[(n_sh + n_lo * (d - 1) + 1):(n_sh + n_lo * d)])
    chi2 = GPCollapse.collapse_chi2(fit).dataset_chi2[d]
    metadata = Dict{String,Any}(
        "form" => form, "n_points" => length(fit.datasets[d]), "n_freeparams" => count(local_mask),
        "chi2" => chi2, "loglik" => fit.loglik,
        "backend" => "julia", "correction" => fit.correction, "converged" => fit.converged,
        "section_index" => Dict((0, "point_predictions") => 5),
        "section_columns" => Dict((0, "point_predictions") => copy(columns)),
    )
    for (i, v) in enumerate(lp)
        metadata["p$(i - 1)"] = (v, NaN)
    end
    return metadata, sections
end

"""
    write_bsa_output(io_or_path, metadata, data_sections)

Serialise `(metadata, data_sections)` (e.g. from `collapse_bsa_output`) in the
`new_bfss-rs` `.op` text layout, so that `parse_bsa_output` reads it back unchanged.
"""
write_bsa_output(path::AbstractString, metadata, sections) =
    open(io -> write_bsa_output(io, metadata, sections), path, "w")

function write_bsa_output(io::IO, metadata::Dict{String,Any}, sections::Vector{<:AbstractMatrix})
    form = get(metadata, "form", 0)
    println(io, "# Scaling form : $form")
    println(io, "# Implementation : BSAHelper.GPCollapse")
    println(io, "# Number of data points in dataset[0] = $(metadata["n_points"])")
    println(io, "# Number of free parameters = $(metadata["n_freeparams"])")
    haskey(metadata, "loglik") && println(io, "# Log-likelihood = ", repr(Float64(metadata["loglik"])))
    haskey(metadata, "chi2") && println(io, "# chi^2 = ", repr(Float64(metadata["chi2"])))
    i = 0
    while haskey(metadata, "p$i")
        println(io, "# p[$i] = ", repr(Float64(metadata["p$i"][1])))
        i += 1
    end
    named = Dict(v => k for (k, v) in get(metadata, "section_index", Dict()))
    columns = get(metadata, "section_columns", Dict())
    for (k, section) in enumerate(sections)
        if haskey(named, k)
            key = named[k]
            println(io, "# Dataset : $(key[1])")
            println(io, "# Section : $(key[2])")
            println(io, "# Columns : ", join(columns[key], ' '))
        end
        for row in eachrow(section)
            println(io, join((repr(Float64(v)) for v in row), ' '))
        end
        print(io, "\n\n")
    end
    return nothing
end

## -------------------------------------------------------------------------- ##
##                  Single-dataset fit returning BSA output view              ##
## -------------------------------------------------------------------------- ##

"""
    run_bsa_fit(cfg, params, L, x, y, dy; workdir=nothing) -> (metadata, data_sections) | nothing

Fit one dataset and return the parsed-output view (`parse_bsa_output` layout) or
`nothing` on failure. `:julia` works fully in memory; `:cli` runs the executable on
temporary files in `workdir` (a fresh temporary directory when `nothing`) and keeps
its native output, including HMC errors when `use_mc = true`.
"""
function run_bsa_fit(cfg::BSAConfig, params, L, x, y, dy; workdir::Union{Nothing,AbstractString} = nothing)
    gp_correction(cfg)   # validates backend / form / correction
    if cfg.backend === :julia
        check_julia_backend(cfg)
        fit = GPCollapse.fit_collapse([CollapseDataset(L, x, y, dy)], bsa_collapse_start(cfg, params);
                                      bounds = cfg.bounds, max_iter = cfg.max_iter, g_tol = cfg.g_tol)
        fit.ok || return nothing
        try
            return collapse_bsa_output(fit; xscale = cfg.xscale)
        catch err
            err isa ArgumentError || rethrow()
            return nothing
        end
    end
    dir = workdir === nothing ? mktempdir(; prefix = "bsa_fit_") : (mkpath(workdir); workdir)
    base, io = mktemp(dir)
    close(io)
    paths = (base * ".dat", base * ".op", base * ".log")
    try
        write_bsa_input(paths[1], L, x, y, dy)
        run_bsa_analysis(cfg, ensure_parameters(params), paths...; silent = true) && isfile(paths[2]) || return nothing
        return parse_bsa_output(paths[2])
    finally
        for f in (base, paths...)
            rm(f; force = true)
        end
        workdir === nothing && rm(dir; recursive = true, force = true)
    end
end

# File-API path of `run_bsa_analysis` for backend=:julia: same inputs and outputs as
# the executable (an `.op` file readable by `parse_bsa_output`, a short log).
function run_julia_analysis(cfg::BSAConfig, params::BSAParameters, input_file::String,
                            output_op::String, output_log::String; silent::Bool = false)
    try
        d = read_bsa_input(input_file)
        out = run_bsa_fit(cfg, params, d.L, d.x, d.y, d.dy)
        open(output_log, "w") do log_io
            println(log_io, "# BSAHelper.GPCollapse (backend=:julia) ", out === nothing ? "failed" : "succeeded")
        end
        out === nothing && return false
        write_bsa_output(output_op, out...)
        silent || println("✓ BSA analysis (backend=:julia) completed\n  Output: $output_op")
        return true
    catch e
        silent || @error "BSA analysis (backend=:julia) failed" exception=(e, catch_backtrace())
        return false
    end
end
