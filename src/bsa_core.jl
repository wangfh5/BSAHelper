module BSACore

using Interpolations
using Printf

using ..GPCollapse
using ..GPCollapse: CollapseDataset, CollapseStart, CollapseFit

export BSAConfig, BSAParameters, run_bsa_analysis, resolve_bsa_binary
export run_bsa_fit, fit_bsa_collapse, bsa_collapse_start, collapse_bsa_output
export write_bsa_input, read_bsa_input, write_bsa_output
export ensure_parameters, update_parameters, get_param_to_pidx_mapping
export parse_bsa_output, get_point_predictions, has_point_predictions, extract_parameter_dict, extract_physical_params, print_summary
export effective_chi2, effective_chi2red, chi2_interp, chi2red_interp

## -------------------------------------------------------------------------- ##
##                    Basic Structs defining a BSA calling                    ##
## -------------------------------------------------------------------------- ##

"""
    struct BSAConfig

Configuration of a BSA collapse fit.

# Backends
- `backend = :cli` (default, backward compatible): run the external executable
  `binary` (a path or a command in PATH; `ENV["BSA_BIN"]` is the default).
  `use_mc = true` adds `-c` (HMC parameter errors); `cli_args` are appended verbatim
  (e.g. `["-e", "1e-6"]` for the MAP epsilon).
- `backend = :julia`: the built-in, in-memory `GPCollapse` solver (MAP via BFGS on exact
  gradients; no files, no processes, thread-safe). It has no Monte-Carlo sampler, so it
  requires `use_mc = false` — use `:cli` when HMC errors are needed.
  `correction` picks the Form-1 kernel (`:dual_gp` = `new_bfss-rs -f 1`; `:corr0`,
  `:corr1`, `:corr1u` = simplified power-law corrections); `bounds` optionally limits the
  shared parameters, e.g. `(Tc = (2.5, 4.5), c1 = (0.1, 4.0))` or one-sided `(c3 = (0.0, Inf),)`
  (unbounded by default);
  `max_iter`/`g_tol` control the optimiser.

`xscale` sets the range of the emitted scaling-function grid (1.0 = largest-L range).
"""
Base.@kwdef struct BSAConfig
    binary::String = get(ENV, "BSA_BIN", "bsa")
    scaling_form::Int = 0
    use_mc::Bool = true
    xscale::Float64 = 1.0  # Range of scaling function output (1.0 = largest L range only)
    backend::Symbol = :cli
    correction::Symbol = :dual_gp
    bounds::NamedTuple = (;)
    max_iter::Int = 180
    g_tol::Float64 = 1e-4
    cli_args::Vector{String} = String[]
end

"""
    gp_correction(cfg) -> Symbol

`GPCollapse` kernel implied by `cfg` (`:none` for `scaling_form = 0`), after validating
the backend/option combination.
"""
function gp_correction(cfg::BSAConfig)
    cfg.backend in (:cli, :julia) || throw(ArgumentError("BSAConfig.backend must be :cli or :julia, got :$(cfg.backend)"))
    cfg.scaling_form in (0, 1) || throw(ArgumentError("Invalid scaling_form: $(cfg.scaling_form)"))
    cfg.scaling_form == 0 && return :none
    cfg.correction in (:dual_gp, :corr0, :corr1, :corr1u) ||
        throw(ArgumentError("BSAConfig.correction must be :dual_gp, :corr0, :corr1 or :corr1u for scaling_form=1"))
    cfg.backend === :cli && cfg.correction !== :dual_gp &&
        throw(ArgumentError("correction=:$(cfg.correction) is only available with backend=:julia (new_bfss-rs implements :dual_gp)"))
    return cfg.correction
end

function check_julia_backend(cfg::BSAConfig)
    cfg.use_mc && throw(ArgumentError(
        "backend=:julia computes MAP estimates only; set use_mc=false or use backend=:cli for HMC errors"))
    return gp_correction(cfg)
end

"""
    struct BSAParameters

Parameter initial guesses and fixed flags passed to the BSA binary.
"""
Base.@kwdef struct BSAParameters
    Tc_init::Float64 = 3.85
    Tc_fixed::Bool = false
    c1_init::Float64 = 0.9
    c1_fixed::Bool = false
    c2_init::Float64 = 0.1
    c2_fixed::Bool = false
    c3_init::Float64 = 0.5
    c3_fixed::Bool = false
    theta0_init::Float64 = 1.0
    theta1_init::Float64 = 1.0
    theta2_init::Float64 = 1.0
    theta3_init::Float64 = 1.0
    theta4_init::Float64 = 1.0
    theta_fixed::Bool = false
end

const _BSA_PARAM_FIELDS = fieldnames(BSAParameters)

"""
    resolve_bsa_binary(binary::String) -> String

Resolve the BSA executable path.

Accepts either a filesystem path or a command in PATH. Throws an error with a
clear message if the binary cannot be found.
"""
function resolve_bsa_binary(binary::String)
    isempty(binary) && error("BSA binary path is empty. Set BSAConfig(binary=...) or ENV[\"BSA_BIN\"].")
    if isfile(binary)
        return binary
    end
    resolved = Sys.which(binary)
    resolved === nothing && error("BSA binary not found: $(binary). Set BSAConfig(binary=...) or ENV[\"BSA_BIN\"], or ensure it is in PATH.")
    return resolved
end

# Count of parameters actually sent as free to the binary, derived from the
# same mask segment that `build_bsa_command` emits (handles the form-0/form-1
# parameter-count difference and the shared theta mask).
parameter_mask(cfg::BSAConfig, params::BSAParameters) =
    build_parameter_segment(cfg, params)[1:2:end] .== "1"

count_free_params(cfg::BSAConfig, params::BSAParameters) =
    cfg.backend === :julia ? GPCollapse.n_free(bsa_collapse_start(cfg, params)) : count(parameter_mask(cfg, params))

"""
    ensure_parameters(params)

Normalize parameter configuration to a `BSAParameters` instance.
"""
ensure_parameters(params::BSAParameters) = params
function ensure_parameters(params::NamedTuple)
    return BSAParameters(; params...)
end

"""
    update_parameters(params; kwargs...)

Return a copy of `params` with selected fields updated.
"""
function update_parameters(params::BSAParameters; kwargs...)
    data = Dict{Symbol,Any}()
    for field in _BSA_PARAM_FIELDS
        data[field] = getfield(params, field)
    end
    for (k, v) in kwargs
        data[k] = v
    end
    return BSAParameters(; data...)
end

"""
    get_param_to_pidx_mapping(scaling_form::Int)

Build reverse mapping from parameter names to BSA output indices.

This provides the inverse of the mapping used in `extract_parameter_dict()`,
allowing conversion from unambiguous parameter names back to p[i] keys.

# Parameter Mapping
- `scaling_form=0`: Tc→p0, c1→p1, c2→p2, theta0-2→p3-5
- `scaling_form=1`: Tc→p0, c1→p1, c3→p2, c2→p3, theta0-4→p4-8

# Returns
Dict{String,String} mapping parameter names to p[i] keys

# Example
```julia
mapping = get_param_to_pidx_mapping(0)
# {"Tc" => "p0", "c1" => "p1", "c2" => "p2", ...}
```

# Usage
Used primarily in `prepare_bootstrap_plot_data()` to inject Bootstrap statistics
into metadata using the correct p[i] keys that `extract_parameter_dict()` expects.
"""
function get_param_to_pidx_mapping(scaling_form::Int)
    param_to_pidx = Dict{String,String}()
    
    # Common mappings (same for both forms)
    param_to_pidx["Tc"] = "p0"
    param_to_pidx["c1"] = "p1"
    
    # Form-dependent mappings
    if scaling_form == 0
        param_to_pidx["c2"] = "p2"
        param_to_pidx["theta0"] = "p3"
        param_to_pidx["theta1"] = "p4"
        param_to_pidx["theta2"] = "p5"
    elseif scaling_form == 1
        param_to_pidx["c3"] = "p2"
        param_to_pidx["c2"] = "p3"
        param_to_pidx["theta0"] = "p4"
        param_to_pidx["theta1"] = "p5"
        param_to_pidx["theta2"] = "p6"
        param_to_pidx["theta3"] = "p7"
        param_to_pidx["theta4"] = "p8"
    else
        @error "Invalid scaling_form: $scaling_form (must be 0 or 1)"
    end
    
    return param_to_pidx
end

## -------------------------------------------------------------------------- ##
##                 Core functions for formatting a BSA command                ##
## -------------------------------------------------------------------------- ##

mask_flag(fixed::Bool) = fixed ? "0" : "1"

"""
    build_parameter_segment(cfg, params)

Construct the mask/value segment appended to the BSA command.
"""
function build_parameter_segment(cfg::BSAConfig, params::BSAParameters)
    theta_mask = mask_flag(params.theta_fixed)
    if cfg.scaling_form == 0
        return [
            mask_flag(params.Tc_fixed), string(params.Tc_init),
            mask_flag(params.c1_fixed), string(params.c1_init),
            mask_flag(params.c2_fixed), string(params.c2_init),
            theta_mask, string(params.theta0_init),
            theta_mask, string(params.theta1_init),
            theta_mask, string(params.theta2_init)
        ]
    elseif cfg.scaling_form == 1
        return [
            mask_flag(params.Tc_fixed), string(params.Tc_init),
            mask_flag(params.c1_fixed), string(params.c1_init),
            mask_flag(params.c3_fixed), string(params.c3_init),
            mask_flag(params.c2_fixed), string(params.c2_init),
            theta_mask, string(params.theta0_init),
            theta_mask, string(params.theta1_init),
            theta_mask, string(params.theta2_init),
            theta_mask, string(params.theta3_init),
            theta_mask, string(params.theta4_init)
        ]
    else
        error("Invalid scaling_form: $(cfg.scaling_form)")
    end
end

"""
    build_bsa_command(cfg, params, input_file)

Assemble the full command vector for invoking the BSA executable.
"""
function build_bsa_command(cfg::BSAConfig, params::BSAParameters, input_file::String)
    binary = resolve_bsa_binary(cfg.binary)
    cmd = String[binary]
    if cfg.use_mc
        push!(cmd, "-c")
    end
    if cfg.scaling_form == 1
        push!(cmd, "-f", "1")
    elseif cfg.scaling_form != 0
        error("Invalid scaling_form: $(cfg.scaling_form)")
    end
    push!(cmd, "-w", string(cfg.xscale))
    append!(cmd, cfg.cli_args)
    push!(cmd, input_file)
    append!(cmd, build_parameter_segment(cfg, params))
    return cmd
end

## -------------------------------------------------------------------------- ##
##                  Main functions for running a BSA analysis                 ##
## -------------------------------------------------------------------------- ##

"""
    run_bsa_analysis(cfg, params, input_file, output_op, output_log; silent=false)

Invoke the BSA executable with the provided configuration and parameter masks.
Returns true on success.
"""
function run_bsa_analysis(cfg::BSAConfig, params::BSAParameters,
                          input_file::String, output_op::String, output_log::String;
                          silent::Bool=false)
    if !isfile(input_file)
        @error "Input file not found: $input_file"
        return false
    end
    cfg.backend === :julia && return run_julia_analysis(cfg, params, input_file, output_op, output_log; silent=silent)
    cmd_parts = build_bsa_command(cfg, params, input_file)
    if !silent
        println("Running BSA analysis...")
        println("Command: ", join(cmd_parts, " "))
    end
    try
        open(output_op, "w") do op_io
            open(output_log, "w") do log_io
                run(pipeline(Cmd(cmd_parts), stdout=op_io, stderr=log_io))
            end
        end
        if !silent
            println("✓ BSA analysis completed")
            println("  Output: $output_op")
            println("  Log: $output_log")
        end
        return true
    catch e
        if !silent
            @error "BSA analysis failed" exception=(e, catch_backtrace())
        end
        return false
    end
end

"""
    run_bsa_analysis(input_file, output_op, output_log; kwargs...)

Convenience overload accepting keyword arguments for configuration and parameters.
"""
function run_bsa_analysis(input_file::String, output_op::String, output_log::String;
                          kwargs...)
    cfg_keys = Set(fieldnames(BSAConfig))
    param_keys = Set([:Tc_init, :Tc_fixed, :c1_init, :c1_fixed, :c2_init, :c2_fixed,
                      :c3_init, :c3_fixed, :theta0_init, :theta1_init, :theta2_init,
                      :theta3_init, :theta4_init, :theta_fixed])
    cfg_kwargs = Dict{Symbol,Any}()
    param_kwargs = Dict{Symbol,Any}()
    silent = get(Dict(kwargs), :silent, false)
    for (k, v) in kwargs
        if k == :silent
            continue
        elseif k in cfg_keys
            cfg_kwargs[k] = v
        elseif k in param_keys
            param_kwargs[k] = v
        else
            param_kwargs[k] = v
        end
    end
    cfg = BSAConfig(; cfg_kwargs...)
    params = BSAParameters(; param_kwargs...)
    return run_bsa_analysis(cfg, params, input_file, output_op, output_log; silent=silent)
end

## -------------------------------------------------------------------------- ##
##                 Functions for parsing a BSA analysis output               ##
## -------------------------------------------------------------------------- ##

"""
    parse_bsa_output(filename)

Parse a BSA .op file into metadata and numeric data sections.
"""
function parse_bsa_output(filename::String)
    lines = readlines(filename)
    metadata = Dict{String, Any}()
    data_sections = Vector{Matrix{Float64}}()
    section_index = Dict{Tuple{Int,String},Int}()
    section_columns = Dict{Tuple{Int,String},Vector{String}}()
    n_points_by_dataset = Dict{Int,Int}()
    current_section = Vector{Vector{Float64}}()
    current_dataset = nothing
    current_section_name = nothing
    current_columns = String[]
    blank_count = 0

    function finish_section!()
        isempty(current_section) && return
        push!(data_sections, hcat(current_section...)')
        if current_section_name !== nothing
            dataset_id = something(current_dataset, 0)
            key = (dataset_id, current_section_name)
            haskey(section_index, key) && throw(ArgumentError(
                "Duplicate BSA output section $(current_section_name) for dataset $dataset_id"))
            section_index[key] = length(data_sections)
            section_columns[key] = copy(current_columns)
        end
        empty!(current_section)
        current_dataset = nothing
        current_section_name = nothing
        empty!(current_columns)
        return
    end

    for line in lines
        if startswith(line, "# Number of data points")
            count_value = parse(Int, split(line, '=')[2])
            dataset_match = match(r"dataset\[(\d+)\]", line)
            if dataset_match === nothing
                metadata["n_points"] = count_value
            else
                dataset_id = parse(Int, dataset_match.captures[1])
                n_points_by_dataset[dataset_id] = count_value
                metadata["n_points"] = sum(values(n_points_by_dataset))
            end
        elseif startswith(line, "# Number of free parameters")
            metadata["n_freeparams"] = parse(Int, split(line, '=')[2])
        elseif startswith(line, "# Scaling form")
            metadata["form"] = parse(Int, split(split(line, ':')[2])[1])
        elseif startswith(line, "# chi^2 =")
            metadata["chi2"] = parse(Float64, split(line, '=')[2])
        elseif startswith(line, "# Log-likelihood =")
            metadata["loglik"] = parse(Float64, split(line, '=')[2])
        elseif startswith(line, "# p[")
            idx = parse(Int, match(r"\[(\d+)\]", line).captures[1])
            parts = split(split(line, '=')[2])
            value = parse(Float64, parts[1])
            stderr = length(parts) > 1 ? parse(Float64, parts[2]) : NaN
            metadata["p$(idx)"] = (value, stderr)
        elseif startswith(line, "# Dataset :")
            finish_section!()
            current_dataset = parse(Int, strip(split(line, ':'; limit=2)[2]))
        elseif startswith(line, "# Section :")
            finish_section!()
            current_section_name = strip(split(line, ':'; limit=2)[2])
        elseif startswith(line, "# Columns :")
            current_columns = split(strip(split(line, ':'; limit=2)[2]))
        end
        if startswith(line, "#")
            continue
        end
        stripped = strip(line)
        if isempty(stripped)
            blank_count += 1
            if blank_count >= 2 && !isempty(current_section)
                finish_section!()
                blank_count = 0
            end
        else
            blank_count = 0
            try
                values = parse.(Float64, split(stripped))
                push!(current_section, values)
            catch
                continue
            end
        end
    end
    finish_section!()
    metadata["section_index"] = section_index
    metadata["section_columns"] = section_columns
    return metadata, data_sections
end

"""
    get_point_predictions(metadata, data_sections)

Return the named `point_predictions` columns as a named tuple of vectors.
Throws when the output does not contain that section.
"""
function get_point_predictions(metadata::Dict{String,Any},
                               data_sections::Vector{<:AbstractMatrix})
    section_index = get(metadata, "section_index", nothing)
    section_columns = get(metadata, "section_columns", nothing)
    key = (0, "point_predictions")
    legacy_key = (0, "point_predictions_form1")
    if !(section_index isa AbstractDict) || !haskey(section_index, key)
        if section_index isa AbstractDict && haskey(section_index, legacy_key)
            key = legacy_key
        else
            throw(ArgumentError(
                "point_predictions section is unavailable; use new_bfss-rs >= 2.1 (emits it for both scaling forms)"))
        end
    end
    section_columns isa AbstractDict && haskey(section_columns, key) || throw(ArgumentError(
        "Column metadata is missing for $(key[2])"))

    section = data_sections[section_index[key]]
    columns = section_columns[key]
    size(section, 2) == length(columns) || throw(ArgumentError(
        "$(key[2]) column count mismatch: expected $(length(columns)), got $(size(section, 2))"))
    symbols = Tuple(Symbol.(columns))
    length(unique(symbols)) == length(symbols) || throw(ArgumentError(
        "$(key[2]) contains duplicate column names"))
    return NamedTuple{symbols}(Tuple(Vector{Float64}(column) for column in eachcol(section)))
end

"""
    has_point_predictions(metadata) -> Bool

Return true when the output carries a `point_predictions` section.
"""
function has_point_predictions(metadata::Dict{String,Any})
    section_index = get(metadata, "section_index", nothing)
    return section_index isa AbstractDict &&
        (haskey(section_index, (0, "point_predictions")) ||
         haskey(section_index, (0, "point_predictions_form1")))
end

# Model-value and derivative columns of a point-predictions table, abstracting
# over the per-form column names (`mu_full`/`dmu_full_dX1` for scaling_form=1,
# `mu`/`dmu_dX1` for scaling_form=0).
_predictions_mu(predictions::NamedTuple) = hasproperty(predictions, :mu_full) ?
    predictions.mu_full : predictions.mu
_predictions_dmu(predictions::NamedTuple) = hasproperty(predictions, :dmu_full_dX1) ?
    predictions.dmu_full_dX1 : predictions.dmu_dX1

# Normalize sigma_xy to a per-point vector (nothing stays nothing).
function _normalize_sigma_xy(sigma_xy, n_points)
    sigma_xy === nothing && return nothing
    vec = Float64.(sigma_xy)
    length(vec) == n_points || throw(ArgumentError(
        "sigma_xy length mismatch: expected $n_points, got $(length(vec))"))
    all(isfinite, vec) || throw(ArgumentError("sigma_xy contains non-finite values"))
    return vec
end

# xerr-aware effective variance σ²_eff = E² + μ′²σ_X² − 2μ′σ_xy, shared by the
# point-prediction and interpolation χ² paths and by the plotting extension's
# residual panel.
function _effective_variance(E, dmu, xerr, sigma_xy_vec)
    sigma2_eff = E .^ 2 .+ (dmu .^ 2) .* (xerr .^ 2)
    sigma_xy_vec !== nothing && (sigma2_eff .-= 2 .* dmu .* sigma_xy_vec)
    all(s2 -> isfinite(s2) && s2 > 0, sigma2_eff) || throw(ArgumentError(
        "Encountered non-finite or non-positive σ_eff^2"))
    return sigma2_eff
end

_chi2_effective_variance(Y, E, mu, dmu, xerr, sigma_xy_vec) =
    sum((Y .- mu) .^ 2 ./ _effective_variance(E, dmu, xerr, sigma_xy_vec))

"""
    effective_chi2(metadata, data_sections; sigma_xy=nothing) -> Float64

Recompute the effective-variance χ² of a collapse from the scaled data and the fitted model:

    χ² = Σᵢ (Yᵢ - F(Xᵢ))² / σ²_eff,ᵢ,   σ²_eff = σ_Y² + F′² σ_X² - 2 F′ σ_XY

which reduces to Σᵢ ((Yᵢ - F(Xᵢ)) / Eᵢ)² without an xerr column. Formerly `chi2_interp`
(deprecated alias).

When the output carries a `point_predictions` section, the native per-point
model values and analytic derivatives from that section are used. Otherwise
(form=0 output without that section) the scaling-function grid is linearly
interpolated and differentiated numerically, which is an approximation meant
to be consistent with the residuals plot logic (linear interpolation with
linear extrapolation).

# Inputs
- `data_sections[1]`: scaled data table (at least 3 columns: X, Y, E).
  If an extra column `xerr` is present (in the same convention as `BSAPlotting.plot_bsa_data_collapse`),
  this function will propagate X errors into an effective variance:
  `σ_eff^2 = σ_y^2 + (df/dx)^2 σ_x^2`.
- `data_sections[2]`: scaling function table (at least 2 columns: X_func, mu_func; sigma is ignored)

# Keywords
- `sigma_xy`: optional per-point covariance between X and Y (same coordinates as scaled_data),
  used only when `xerr` is present. When provided, the effective variance becomes:
  `σ_eff^2 = σ_y^2 + (df/dx)^2 σ_x^2 - 2 (df/dx) σ_xy`.
"""
function effective_chi2(metadata::Dict{String,Any},
                        data_sections::Vector{<:AbstractMatrix};
                        sigma_xy::Union{AbstractVector,Nothing}=nothing)
    length(data_sections) >= 2 || throw(ArgumentError("data_sections must contain at least 2 sections: scaled_data and scaling_func"))

    form = get(metadata, "form", 0)
    form == 0 || form == 1 || throw(ArgumentError("Unsupported scaling form: $form"))
    # Point predictions are mandatory for form=1; for form=0 they are used
    # whenever the binary emitted them, otherwise we fall back to the
    # scaling-function grid.
    if form == 1 || has_point_predictions(metadata)
        return _chi2_from_point_predictions(metadata, data_sections; sigma_xy=sigma_xy)
    end
    return _chi2_from_grid_interpolation(data_sections[1], data_sections[2]; sigma_xy=sigma_xy)
end

# Strategy 1: native per-point model values (mu) and analytic derivatives
# (dmu) from the point_predictions section — no interpolation involved.
function _chi2_from_point_predictions(metadata::Dict{String,Any},
                                      data_sections::Vector{<:AbstractMatrix};
                                      sigma_xy=nothing)
    scaled_data = data_sections[1]
    predictions = get_point_predictions(metadata, data_sections)
    n_points = length(predictions.Y)
    size(scaled_data, 1) == n_points || throw(ArgumentError(
        "point_predictions row count does not match scaled data"))

    Y = predictions.Y
    E = predictions.E
    mu = _predictions_mu(predictions)
    derivative = _predictions_dmu(predictions)
    all(isfinite, Y) && all(isfinite, mu) || throw(ArgumentError(
        "point_predictions contains non-finite observations or predictions"))
    all(e -> isfinite(e) && e > 0, E) || throw(ArgumentError(
        "point_predictions contains non-finite or non-positive E values"))

    # scaled_data layout: form=0 has 7 columns (8 with xerr),
    # form=1 has 8 columns (9 with xerr); xerr is always the last column
    form = get(metadata, "form", 0)
    base_cols = form == 1 ? 8 : 7
    n_cols = size(scaled_data, 2)
    if n_cols == base_cols
        sigma_xy === nothing || throw(ArgumentError(
            "sigma_xy is provided but xerr column is not present in scaled_data"))
        return sum(((Y .- mu) ./ E) .^ 2)
    end
    n_cols == base_cols + 1 || throw(ArgumentError(
        "scaled_data must have $base_cols columns for form=$form, or $(base_cols + 1) with xerr"))
    xerr = Float64.(scaled_data[:, end])
    all(x -> isfinite(x) && x >= 0, xerr) || throw(ArgumentError(
        "scaled_data contains non-finite or negative xerr values"))
    return _chi2_effective_variance(Y, E, mu, derivative, xerr,
                                    _normalize_sigma_xy(sigma_xy, n_points))
end

# Legacy fallback for form-0 output without a point_predictions section
# (pre-2.1 binaries): interpolate the scaling-function grid and differentiate
# numerically. Self-built tables with at least 3 columns (X, Y, E) are accepted.
# Delete this function and the router's else branch when old-format files are retired.
function _chi2_from_grid_interpolation(scaled_data::AbstractMatrix,
                                       scaling_func::AbstractMatrix;
                                       sigma_xy=nothing)
    size(scaled_data, 2) >= 3 || throw(ArgumentError("scaled_data must have at least 3 columns: X, Y, E"))
    size(scaling_func, 2) >= 2 || throw(ArgumentError("scaling_func must have at least 2 columns: X_func, mu_func"))

    # Select the scaled scatter data columns
    X = Float64.(scaled_data[:, 1])
    Y = Float64.(scaled_data[:, 2])
    E = Float64.(scaled_data[:, 3]) # Y error
    all(isfinite, X) || throw(ArgumentError("scaled_data contains non-finite X values"))
    all(isfinite, Y) || throw(ArgumentError("scaled_data contains non-finite Y values"))
    all(e -> isfinite(e) && e > 0, E) || throw(ArgumentError("scaled_data contains non-finite or non-positive E values (cannot compute χ²)"))

    # Select the scaling function columns
    X_func = Float64.(scaling_func[:, 1]) # grid points of the scaling function
    mu_func = Float64.(scaling_func[:, 2]) # regression function value
    all(isfinite, X_func) || throw(ArgumentError("scaling_func contains non-finite X_func values"))
    all(isfinite, mu_func) || throw(ArgumentError("scaling_func contains non-finite mu_func values"))

    # Sort the scaling function data for later interpolation
    sort_idx = sortperm(X_func)
    X_sorted = X_func[sort_idx]
    mu_sorted = mu_func[sort_idx]

    # Filter out duplicate X points -- for interpolation and numerical derivatives
    X_unique = Float64[]
    mu_unique = Float64[]
    for i in eachindex(X_sorted)
        if isempty(X_unique) || X_sorted[i] != X_unique[end]
            push!(X_unique, X_sorted[i])
            push!(mu_unique, mu_sorted[i])
        end
    end
    length(X_unique) >= 2 || throw(ArgumentError("scaling_func must have at least 2 distinct X points for interpolation"))

    # Interpolate the scaling function at the data points
    itp = LinearInterpolation(X_unique, mu_unique, extrapolation_bc=Line())
    mu_at_data = itp.(X) # regression function value at the data points

    # Select the xerr column (only the standard 8-column layout carries one)
    xerr = nothing
    if size(scaled_data, 2) == 8
        xerr = Float64.(scaled_data[:, end])
        all(x -> isfinite(x) && x >= 0, xerr) || throw(ArgumentError("scaled_data contains non-finite or negative xerr values"))
    end

    xerr === nothing && sigma_xy !== nothing && throw(ArgumentError("sigma_xy is provided but xerr column is not present in scaled_data"))

    # case 1: no xerr column
    xerr === nothing && return sum(((Y .- mu_at_data) ./ E) .^ 2)

    # slopes[i] is the slope of the interval [X_unique[i], X_unique[i+1]]
    slopes = (mu_unique[2:end] .- mu_unique[1:end-1]) ./ (X_unique[2:end] .- X_unique[1:end-1])

    function dfdx_at(x::Float64)
        x <= X_unique[1] && return slopes[1]
        x >= X_unique[end] && return slopes[end]

        j = searchsortedlast(X_unique, x)
        j >= length(X_unique) && return slopes[end]

        X_unique[j] == x && 1 < j < length(X_unique) && return 0.5 * (slopes[j-1] + slopes[j])
        return slopes[j]
    end

    dfdx = map(dfdx_at, X)
    # case 2: xerr column is present (sigma_xy folded in when provided)
    return _chi2_effective_variance(Y, E, mu_at_data, dfdx, xerr,
                                    _normalize_sigma_xy(sigma_xy, length(X)))
end

"""
    effective_chi2red(metadata, data_sections; sigma_xy=nothing) -> Float64

Compute the reduced χ² using `effective_chi2` (formerly `chi2red_interp`, deprecated alias):

    χ²_red = χ² / (n_points - n_freeparams)

If `metadata["n_points"]` is missing, falls back to `size(data_sections[1], 1)`.
The degrees of freedom prefer `metadata["fit_n_freeparams"]` (injected by
`prepare_bootstrap_plot_data` for parameter-fixed reconstruction runs, whose own
`n_freeparams` is 0); otherwise `metadata["n_freeparams"]`, defaulting to 0.
"""
function effective_chi2red(metadata::Dict{String,Any},
                           data_sections::Vector{<:AbstractMatrix};
                           sigma_xy::Union{AbstractVector,Nothing}=nothing)
    n_points = get(metadata, "n_points", size(data_sections[1], 1))
    n_freeparams = get(metadata, "fit_n_freeparams", get(metadata, "n_freeparams", 0))
    dof = n_points - n_freeparams
    dof > 0 || throw(ArgumentError("Invalid degrees of freedom: n_points=$n_points, n_freeparams=$n_freeparams"))
    return effective_chi2(metadata, data_sections; sigma_xy=sigma_xy) / dof
end

# Old names, kept as deprecated aliases.
Base.@deprecate chi2_interp effective_chi2 false
Base.@deprecate chi2red_interp effective_chi2red false

"""
    extract_parameter_dict(metadata)

Convert BSA output p[:] array to unambiguous physical parameter names.

This is the "stdout" bridge - maps BSA's output convention back to parameter names
that match the input convention (Tc, c1, c2, c3).

# Parameter Mapping
- `scaling_form=0`: p[0]=Tc, p[1]=c1, p[2]=c2, p[3-5]=theta
- `scaling_form=1`: p[0]=Tc, p[1]=c1, p[2]=c3, p[3]=c2, p[4-8]=theta

# Returns
Dict{String, Tuple{Float64, Float64}} with keys: "Tc", "c1", "c2", "c3" (if form=1), "theta0-4"
Each value is a tuple (value, stderr).

# Data Flow
```
BSA output (.op file)
  ↓ parse_bsa_output()
metadata {"p0", "p1", "p2", ..., "form": 0}  ← ambiguous: p[2] depends on form
  ↓ extract_parameter_dict(metadata)
parameter_dict {"Tc", "c1", "c2", "c3", ...}  ← unambiguous parameter names
```

# Note
The reverse mapping (param_name → p[i]) is provided by `get_param_to_pidx_mapping()`.
"""
function extract_parameter_dict(metadata::Dict{String,Any})
    params = Dict{String,Tuple{Float64,Float64}}()  # (value, stderr)
    
    # Extract scaling_form from metadata
    scaling_form = get(metadata, "form", 0)
    
    # Common parameters (always p[0] and p[1])
    if haskey(metadata, "p0")
        params["Tc"] = metadata["p0"]
    end
    
    if haskey(metadata, "p1")
        params["c1"] = metadata["p1"]
    end
    
    # c2 and c3 mapping depends on scaling_form
    if scaling_form == 0
        # Standard form: p[2] = c2, p[3-5] = theta
        if haskey(metadata, "p2")
            params["c2"] = metadata["p2"]
        end
        if haskey(metadata, "p3")
            params["theta0"] = metadata["p3"]
        end
        if haskey(metadata, "p4")
            params["theta1"] = metadata["p4"]
        end
        if haskey(metadata, "p5")
            params["theta2"] = metadata["p5"]
        end
        
    elseif scaling_form == 1
        # With correction: p[2] = c3 (ω), p[3] = c2, p[4-8] = theta
        if haskey(metadata, "p2")
            params["c3"] = metadata["p2"]
        end
        if haskey(metadata, "p3")
            params["c2"] = metadata["p3"]
        end
        if haskey(metadata, "p4")
            params["theta0"] = metadata["p4"]
        end
        if haskey(metadata, "p5")
            params["theta1"] = metadata["p5"]
        end
        if haskey(metadata, "p6")
            params["theta2"] = metadata["p6"]
        end
        if haskey(metadata, "p7")
            params["theta3"] = metadata["p7"]
        end
        if haskey(metadata, "p8")
            params["theta4"] = metadata["p8"]
        end
    else
        @error "Invalid scaling_form: $scaling_form (must be 0 or 1)"
    end
    
    return params
end

"""
    extract_physical_params(parameter_dict; critical_param_name="Uc", eta_type=:none)

Convert unambiguous BSA parameters to user-friendly physical quantities.

This is the final step in the output processing chain - converts technical parameter
names (Tc, c1, c2) to physics-meaningful quantities with user-chosen naming/interpretation.

# Input
`parameter_dict::Dict{String, Tuple{Float64,Float64}}` from `extract_parameter_dict()`
Keys: "Tc", "c1", "c2", "c3" (if scaling_form=1), "theta0-4", ...

# Arguments
- `critical_param_name`: User-chosen name for critical point: "Uc", "Tc", "Jc", etc.
- `eta_type`: How to interpret c2: :eta_phi (η_φ = -1-c2), :eta_psi (η_ψ = -c2), or :none

# Returns
Dict{String, Tuple{Float64,Float64}} with user-friendly physical quantity names

# Data Flow
```
parameter_dict {"Tc" => (val, err), "c1" => (val, err), "c2" => (val, err)}
  ↓ extract_physical_params(parameter_dict, critical_param_name, eta_type)
physical_params {"Uc"/"Tc"/"Jc" => (val, err), "nu" => (val, err), "eta_psi" => (val, err)}
```

# Physical Transformations
- Tc → user-specified name (Uc/Tc/Jc): identity mapping, just rename
- c1 (1/ν) → ν: compute ν = 1/c1 with error propagation
- c2 → η_ψ or η_φ: η_ψ = -c2, η_φ = -1-c2 (user choice)
- c3 (if present) → ω: identity, just rename

# Example
```julia
params = extract_parameter_dict(metadata, 0)
# {"Tc" => (3.83, 0.005), "c1" => (0.94, 0.04), "c2" => (0.0, 0.0)}

phys = extract_physical_params(params, critical_param_name="Uc", eta_type=:none)
# {"Uc" => (3.83, 0.005), "nu" => (1.06, 0.045), "c2" => (0.0, 0.0)}
```
"""
function extract_physical_params(parameter_dict::Dict{String,Tuple{Float64,Float64}}; 
                                critical_param_name::String="Uc",
                                eta_type::Symbol=:none)
    phys = Dict{String,Tuple{Float64,Float64}}()
    
    # Critical point: Tc → Uc/Tc/Jc (user-specified name)
    if haskey(parameter_dict, "Tc")
        phys[critical_param_name] = parameter_dict["Tc"]
    end
    
    # Critical exponent: c1 → ν = 1/c1
    if haskey(parameter_dict, "c1")
        c1_val, c1_err = parameter_dict["c1"]
        nu_val = 1.0 / c1_val
        nu_err = c1_err / (c1_val^2)  # Error propagation: d(1/x)/dx = -1/x²
        phys["nu"] = (nu_val, nu_err)
    end
    
    # Anomalous dimension: c2 → η (user chooses interpretation)
    if haskey(parameter_dict, "c2")
        c2_val, c2_err = parameter_dict["c2"]
        
        if eta_type == :eta_phi
            phys["eta_phi"] = (-1.0 - c2_val, c2_err)
        elseif eta_type == :eta_psi
            phys["eta_psi"] = (-c2_val, c2_err)
        elseif eta_type == :none
            # Only output raw c2 when no interpretation is requested
            phys["c2"] = (c2_val, c2_err)
        end
    end
    
    # Correction exponent: c3 → ω (only present if scaling_form=1)
    if haskey(parameter_dict, "c3")
        phys["omega"] = parameter_dict["c3"]
    end
    
    return phys
end

"""
    print_summary(metadata; critical_param_name="Uc", eta_type=:none)

Pretty-print BSA fitting results following the three-layer architecture.

# Three-layer Output
1. **Metadata layer**: chi2, n_points, goodness of fit
2. **Params layer**: Unambiguous parameters (Tc, c1, c2, c3, ...)
3. **Phys layer**: User-friendly physical quantities (Uc/Tc/Jc, ν, η)

# Arguments
- `metadata`: Raw BSA output from `parse_bsa_output()` (contains "form" field for scaling_form)
- `critical_param_name`: Display name for critical point (default: "Uc")
- `eta_type`: Interpretation of c2 (:none, :eta_psi, :eta_phi)

# Example
```julia
metadata, _ = parse_bsa_output("result.op")
print_summary(metadata, critical_param_name="Uc", eta_type=:none)
```
"""
function print_summary(metadata::Dict; 
                      critical_param_name::String="Uc",
                      eta_type::Symbol=:none)
    println("\n" * "="^60)
    println("BSA Fitting Results Summary")
    println("="^60)
    
    # Extract parameter_dict and physical_params
    parameter_dict = extract_parameter_dict(metadata)
    physical_params = extract_physical_params(parameter_dict; 
                                             critical_param_name=critical_param_name,
                                             eta_type=eta_type)
    
    # Layer 2: Unambiguous parameters (Tc, c1, c2, ...)
    println("\n[Parameters]")
    for key in sort(collect(keys(parameter_dict)))
        val, err = parameter_dict[key]
        if !isnan(err) && err > 0
            rel_err = abs(err / val) * 100
            @printf("  %s = %.6e ± %.6e  (rel. err: %.2f%%)\n", key, val, err, rel_err)
        else
            @printf("  %s = %.6e\n", key, val)
        end
    end
    
    # Layer 3: Physical quantities (Uc, ν, η)
    if !isempty(physical_params)
        println("\n[Physical Quantities]")
        # Define display order for common physical quantities
        display_order = [critical_param_name, "nu", "eta_phi", "eta_psi", "c2", "omega"]
        for key in display_order
            if haskey(physical_params, key)
                val, err = physical_params[key]
                if !isnan(err) && err > 0
                    @printf("  %s = %.6f ± %.6f\n", key, val, err)
                else
                    @printf("  %s = %.6f\n", key, val)
                end
            end
        end
        # Print any remaining physical quantities not in display_order
        for key in sort(collect(keys(physical_params)))
            if !(key in display_order)
                val, err = physical_params[key]
                if !isnan(err) && err > 0
                    @printf("  %s = %.6f ± %.6f\n", key, val, err)
                else
                    @printf("  %s = %.6f\n", key, val)
                end
            end
        end
    end
    
    # Layer 1: Goodness of fit (from metadata)
    # The model's own χ² uses the y errors only (no σ_X, σ_XY); for the paper's χ²_red of a
    # window-joint bootstrap use `reconstruct_collapse`.
    if haskey(metadata, "chi2") && haskey(metadata, "n_points")
        chi2 = metadata["chi2"]
        n_points = metadata["n_points"]
        chi2_red = chi2 / max(1, n_points - get(metadata, "n_freeparams", 0))
        println("\n[Goodness of Fit] (y errors only)")
        @printf("  χ² (y-only) = %.2f\n", chi2)
        @printf("  χ²_red (y-only) = %.3f\n", chi2_red)
        if chi2_red < 0.5
            println("  → Excellent fit (possibly overfit)")
        elseif chi2_red < 1.5
            println("  → Good fit")
        elseif chi2_red < 3
            println("  → Acceptable fit")
        else
            println("  → Poor fit")
        end
    end
    
    println("="^60 * "\n")
end

include("bsa_backend.jl")

end
