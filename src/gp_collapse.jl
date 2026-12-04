"""
    GPCollapse

Pure-Julia, in-memory, thread-safe Gaussian-process data collapse (the BSA model of
Harada) for one or several observables that share the critical parameters.

# Model
For dataset `d` with points `(L, x, y, dy)` the scaling ansatz is

    y(x, L) = L^{c2_d} F_d( (x - Tc) L^{c1} [, L^{-c3}] )

and `F_d` is a GP. Data are normalised exactly as in `new_bfss-rs` (largest-size
ranges `rx`, `ry`, offset `y0`, reference sizes `lmin`, `lmax`), so the
log-likelihood is identical to the Rust binary for the shared kernels.

Kernels (`correction`):
- `:none`    — Form-0 leading GP: `θ1² exp(-ΔX1²/2θ2²)` (identical to `new_bfss-rs -f 0`)
- `:dual_gp` — Form-1 second GP: `+ θ3² exp(-ΔX1²/2θ4²) X2 X2'` (identical to `new_bfss-rs -f 1`)
- `:corr0`   — constant correction `b0 X2`: `+ θ3² X2 X2'`
- `:corr1`   — linear correction `(b0 + b1 X1) X2`: `+ (θ3² + θ4² X1 X1') X2 X2'`
- `:corr1u`  — linear in the bare shift `(b0 + b1 u) X2`, `u = (x - Tc)/rx`: `+ (θ3² + θ4² u u') X2 X2'`

with `X2 = (lmin/L)^{c3}` and a diagonal noise `dy² + θ0²` (all in normalised units).

# Parameter layout (global vector, `new_bfss-rs` convention)
- Form-0 (`:none`):   `[Tc, c1, (c2, θ0, θ1, θ2) × K]`
- Form-1 (others):    `[Tc, c1, c3, (c2, θ0, θ1, θ2, θ3, θ4) × K]`

# Entry points
`collapse_start` → `fit_collapse` / `evaluate_collapse` → `CollapseFit`, then
`collapse_parameters`, `collapse_chi2`, `point_predictions`, `scaling_curve`.
"""
module GPCollapse

using LinearAlgebra
using Printf

export CollapseDataset, CollapseStart, CollapseFit, GP_CORRECTIONS,
       scaling_form, collapse_param_names, collapse_start,
       collapse_nll, fit_collapse, evaluate_collapse, n_free,
       collapse_parameters, collapse_chi2, point_predictions, scaling_curve

const GP_CORRECTIONS = (:none, :corr0, :corr1, :corr1u, :dual_gp)

## -------------------------------------------------------------------------- ##
##                            Data and parameter layout                       ##
## -------------------------------------------------------------------------- ##

"""
    CollapseDataset(L, x, y, dy = zeros)

One observable: sizes `L`, control parameter `x` (e.g. `U`, `T`, or `R` for a
two-step `Y(R)` collapse with `Tc = 0, c1 = 0` fixed), observable `y`, and its
error `dy` (`|dy|` is used; zeros mean "exact" data, the GP nugget `θ0` then
carries all noise).
"""
struct CollapseDataset
    L::Vector{Float64}
    x::Vector{Float64}
    y::Vector{Float64}
    dy::Vector{Float64}
    function CollapseDataset(L::AbstractVector, x::AbstractVector, y::AbstractVector,
                             dy::AbstractVector = zeros(length(L)))
        n = length(L)
        n > 0 || throw(ArgumentError("CollapseDataset needs at least one point"))
        (length(x) == n && length(y) == n && length(dy) == n) ||
            throw(DimensionMismatch("L, x, y, dy must have equal lengths"))
        all(>(0), L) || throw(ArgumentError("sizes L must be positive"))
        return new(Float64.(L), Float64.(x), Float64.(y), abs.(Float64.(dy)))
    end
end

Base.length(d::CollapseDataset) = length(d.L)

"""
    scaling_form(correction) -> 0 | 1

`new_bfss-rs` scaling form that hosts `correction` (`:none` → 0, otherwise 1).
"""
function scaling_form(correction::Symbol)
    correction in GP_CORRECTIONS ||
        throw(ArgumentError("correction must be one of $(GP_CORRECTIONS), got :$correction"))
    return correction === :none ? 0 : 1
end

n_shared(correction::Symbol) = scaling_form(correction) == 0 ? 2 : 3
n_local(correction::Symbol) = scaling_form(correction) == 0 ? 4 : 6
n_params(correction::Symbol, n_ds::Integer) = n_shared(correction) + n_local(correction) * n_ds

"""
    collapse_param_names(correction, n_ds) -> Vector{String}

Names of the global parameter vector. Local names get a 0-based dataset suffix
(`c2_0`, `theta0_1`, ...) when `n_ds > 1`; a single dataset uses the bare BSA
names (`c2`, `theta0`, ...), matching `extract_parameter_dict`.
"""
function collapse_param_names(correction::Symbol, n_ds::Integer)
    form = scaling_form(correction)
    names = form == 0 ? ["Tc", "c1"] : ["Tc", "c1", "c3"]
    locals = form == 0 ? ("c2", "theta0", "theta1", "theta2") :
                         ("c2", "theta0", "theta1", "theta2", "theta3", "theta4")
    for d in 0:(n_ds - 1), name in locals
        push!(names, n_ds > 1 ? "$(name)_$(d)" : name)
    end
    return names
end

"""
    CollapseStart(correction, values, mask)

Starting point of a fit in the global layout (see module docs): `values` are the
initial (or fixed) values and `mask[i] == true` marks parameter `i` as free.
Build it with [`collapse_start`](@ref) unless you already hold a raw vector.
"""
struct CollapseStart
    correction::Symbol
    values::Vector{Float64}
    mask::Vector{Bool}
    function CollapseStart(correction::Symbol, values::AbstractVector{<:Real}, mask::AbstractVector)
        scaling_form(correction)
        length(values) == length(mask) || throw(DimensionMismatch("values and mask lengths differ"))
        n_sh, n_lo = n_shared(correction), n_local(correction)
        (length(values) - n_sh) % n_lo == 0 && length(values) > n_sh ||
            throw(ArgumentError("parameter vector of length $(length(values)) does not fit the :$correction layout"))
        return new(correction, Float64.(values), Bool.(mask))
    end
end

n_datasets(s::CollapseStart) = (length(s.values) - n_shared(s.correction)) ÷ n_local(s.correction)

"""
    collapse_start(observables; correction=:none, Tc_init=0.0, c1_init=1.0, c3_init=1.0,
                   Tc_fixed=false, c1_fixed=false, c3_fixed=false) -> CollapseStart

Build the global start vector. `observables` holds one entry per dataset; each is a
NamedTuple (or any property container) with optional fields `c2_init` (0.0),
`c2_fixed` (false), `theta0_init` … `theta4_init` (1.0), `theta_fixed` (false, all
thetas), `theta3_fixed`, `theta4_fixed` (default `theta_fixed`). A `BSAParameters`
works as an entry too.

Unused hyper-parameters are always held fixed: θ3/θ4 (and `c3`) for `:none`, θ4 for
`:corr0`, so the number of free parameters equals the effective model dimension.
"""
function collapse_start(observables::AbstractVector; correction::Symbol = :none,
                        Tc_init::Real = 0.0, c1_init::Real = 1.0, c3_init::Real = 1.0,
                        Tc_fixed::Bool = false, c1_fixed::Bool = false, c3_fixed::Bool = false)
    form = scaling_form(correction)
    isempty(observables) && throw(ArgumentError("observables must be non-empty"))
    values = Float64[Tc_init, c1_init]
    mask = Bool[!Tc_fixed, !c1_fixed]
    if form == 1
        push!(values, c3_init)
        push!(mask, !c3_fixed)
    end
    opt(o, key, default) = hasproperty(o, key) ? getproperty(o, key) : default
    for o in observables
        th_fixed = opt(o, :theta_fixed, false)
        push!(values, opt(o, :c2_init, 0.0))
        push!(mask, !opt(o, :c2_fixed, false))
        for k in 0:2
            push!(values, opt(o, Symbol("theta$(k)_init"), 1.0))
            push!(mask, !th_fixed)
        end
        if form == 1
            th3_fixed = opt(o, :theta3_fixed, th_fixed)
            th4_fixed = opt(o, :theta4_fixed, th_fixed) || correction === :corr0
            push!(values, opt(o, :theta3_init, 1.0), opt(o, :theta4_init, 1.0))
            push!(mask, !th3_fixed, !th4_fixed)
        end
    end
    return CollapseStart(correction, values, mask)
end

# Internal (Form-1-shaped) layout used by the likelihood engine:
# [Tc, c1, c3, (c2, θ0, θ1, θ2, θ3, θ4) × K]. Form-0 maps onto it with c3 = 1 and
# θ3 = θ4 = 0, all fixed.
function to_internal(correction::Symbol, values::Vector{Float64}, mask::AbstractVector{Bool})
    scaling_form(correction) == 1 && return (copy(values), copy(mask))
    n_ds = (length(values) - 2) ÷ 4
    v = zeros(3 + 6 * n_ds)
    m = falses(3 + 6 * n_ds)
    v[1:2] .= values[1:2]
    m[1:2] .= mask[1:2]
    v[3] = 1.0
    for d in 1:n_ds
        o0, o1 = 2 + 4 * (d - 1), 3 + 6 * (d - 1)
        v[(o1 + 1):(o1 + 4)] .= values[(o0 + 1):(o0 + 4)]
        m[(o1 + 1):(o1 + 4)] .= mask[(o0 + 1):(o0 + 4)]
    end
    return (v, collect(m))
end

function from_internal(correction::Symbol, v::Vector{Float64})
    scaling_form(correction) == 1 && return copy(v)
    n_ds = (length(v) - 3) ÷ 6
    p = Vector{Float64}(undef, 2 + 4 * n_ds)
    p[1:2] .= v[1:2]
    for d in 1:n_ds
        o0, o1 = 2 + 4 * (d - 1), 3 + 6 * (d - 1)
        p[(o0 + 1):(o0 + 4)] .= v[(o1 + 1):(o1 + 4)]
    end
    return p
end

local_view(v::AbstractVector, d::Integer) =
    Float64[v[1], v[2], v[3], v[(3 + 6 * (d - 1) + 1):(3 + 6 * d)]...]

## -------------------------------------------------------------------------- ##
##                        Normalised dataset (new_bfss-rs)                    ##
## -------------------------------------------------------------------------- ##

struct NormalizedDataset
    L::Vector{Float64}
    U::Vector{Float64}
    A::Vector{Float64}
    dA::Vector{Float64}
    lmin::Float64
    lmax::Float64
    rx::Float64
    ry::Float64
    y0::Float64
    tmin::Float64
    tmax::Float64
    log_L_over_lmax::Vector{Float64}
    log_lmax_over_L::Vector{Float64}
    log_lmin_over_L::Vector{Float64}
end

function NormalizedDataset(d::CollapseDataset)
    L, U, A, dA = d.L, d.x, d.y, d.dy
    lmin, lmax = extrema(L)
    at_max = findall(==(lmax), L)
    tmin, tmax = extrema(U[at_max])
    amin, amax = extrema(A[at_max])
    rx = (tmax - tmin) / 2.0
    ry = (amax - amin) / 2.0
    y0 = (amax + amin) / 2.0
    (rx > 0.0 && ry > 0.0) ||
        throw(ArgumentError("Largest-size data must span nonzero control and observable ranges"))
    return NormalizedDataset(L, U, A, dA, lmin, lmax, rx, ry, y0, tmin, tmax,
                             log.(L ./ lmax), log.(lmax ./ L), log.(lmin ./ L))
end

# Normalised coordinates of all training points at local parameters `lp`.
function transformed(c::NormalizedDataset, lp::AbstractVector, correction::Symbol)
    Tc, c1, c3, c2 = lp[1], lp[2], lp[3], lp[4]
    pow_c1 = exp.(c1 .* c.log_L_over_lmax)
    u_shift = (c.U .- Tc) ./ c.rx
    x1 = u_shift .* pow_c1
    x2 = exp.(c3 .* c.log_lmin_over_L)
    scale = exp.(c2 .* c.log_lmax_over_L)
    scaled_A = c.A .* scale ./ c.ry
    y = scaled_A .- (c.y0 / c.ry)
    e = c.dA .* scale ./ c.ry
    z = correction === :corr1 ? x1 : correction === :corr1u ? u_shift : zeros(length(c.L))
    return (; pow_c1, u_shift, x1, x2, z, scale, scaled_A, y, e)
end

## -------------------------------------------------------------------------- ##
##                      Kernel, likelihood and analytic gradient              ##
## -------------------------------------------------------------------------- ##

struct KernelHyper
    th0_sq::Float64
    th1_sq::Float64
    inv_2th2_sq::Float64
    th3_sq::Float64
    th4_sq::Float64       # linear-correction slope (:corr1/:corr1u), else 0
    inv_2th4_sq::Float64  # second-GP length scale (:dual_gp), else 0
end

function KernelHyper(lp::AbstractVector, correction::Symbol)
    th0, th1, th2, th3, th4 = lp[5], lp[6], lp[7], lp[8], lp[9]
    th3_sq = correction === :none ? 0.0 : th3 * th3
    th4_sq = correction in (:corr1, :corr1u) ? th4 * th4 : 0.0
    inv_2th4_sq = correction === :dual_gp ? 0.5 / (th4 * th4) : 0.0
    return KernelHyper(th0 * th0, th1 * th1, 0.5 / (th2 * th2), th3_sq, th4_sq, inv_2th4_sq)
end

# Signal covariance between two points a, b given (x1, x2, z) coordinates.
# (`dual_gp` factor e4 is exactly 1.0 for the other kernels, keeping their arithmetic intact.)
@inline function signal_kernel(h::KernelHyper, dual::Bool, x1a, x2a, za, x1b, x2b, zb)
    dx = x1a - x1b
    dx2 = dx * dx
    e4 = dual ? exp(-dx2 * h.inv_2th4_sq) : 1.0
    return h.th1_sq * exp(-dx2 * h.inv_2th2_sq) + (h.th3_sq + h.th4_sq * za * zb) * e4 * x2a * x2b
end

# d/dx1a of `signal_kernel` (dza_dx1a: derivative of the correction coordinate z_a w.r.t. x1_a).
@inline function signal_kernel_dx1(h::KernelHyper, dual::Bool, x1a, x2a, za, dza_dx1a, x1b, x2b, zb)
    dx = x1a - x1b
    dx2 = dx * dx
    lead = -2.0 * dx * h.inv_2th2_sq * h.th1_sq * exp(-dx2 * h.inv_2th2_sq)
    if dual
        corr = -2.0 * dx * h.inv_2th4_sq * h.th3_sq * exp(-dx2 * h.inv_2th4_sq) * x2a * x2b
    else
        corr = h.th4_sq * dza_dx1a * zb * x2a * x2b
    end
    return lead + corr
end

# Negative log marginal likelihood (and its gradient w.r.t. the 9 local parameters
# [Tc, c1, c3, c2, θ0, θ1, θ2, θ3, θ4]) of one dataset.
function dataset_nll_grad(c::NormalizedDataset, lp::AbstractVector{Float64},
                          correction::Symbol, need_grad::Bool)
    Tc, c1, c3, c2, th0, th1, th2, th3, th4 = lp
    abs(th2) > 1e-12 || return (Inf, zeros(9))
    dual = correction === :dual_gp
    dual && !(abs(th4) > 1e-12) && return (Inf, zeros(9))

    n = length(c.L)
    t = transformed(c, lp, correction)
    x1, x2, z, y, e = t.x1, t.x2, t.z, t.y, t.e
    if !(all(isfinite, x1) && all(isfinite, x2) && all(isfinite, y) && all(isfinite, e))
        return (Inf, zeros(9))
    end

    h = KernelHyper(lp, correction)
    B = Matrix{Float64}(undef, n, n)                     # leading RBF block
    E4 = dual ? Matrix{Float64}(undef, n, n) : B         # second-GP RBF factor (dual_gp only)
    K = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n
        for i in j:n
            dx = x1[i] - x1[j]
            dx2 = dx * dx
            bij = h.th1_sq * exp(-dx2 * h.inv_2th2_sq)
            B[i, j] = bij
            B[j, i] = bij
            e4 = dual ? exp(-dx2 * h.inv_2th4_sq) : 1.0
            cij = (h.th3_sq + h.th4_sq * z[i] * z[j]) * e4 * x2[i] * x2[j]
            if dual
                E4[i, j] = e4
                E4[j, i] = e4
            end
            kij = bij + cij
            if i == j
                kij += e[i] * e[i] + h.th0_sq
            end
            K[i, j] = kij
            K[j, i] = kij
        end
    end

    F = cholesky(Symmetric(K); check = false)
    issuccess(F) || return (Inf, zeros(9))

    alpha = F \ y
    logdet_half = 0.0
    @inbounds for i in 1:n
        logdet_half += log(F.factors[i, i])  # diagonal of either triangle; F.L would copy
    end
    nll = 0.5 * dot(y, alpha) + logdet_half + 0.5 * n * log(2π)
    need_grad || return (nll, zeros(9))

    # grad_m(NLL) = -0.5 tr(W dK_m) + α·dy_m with W = α αᵀ - K⁻¹
    Kinv = F \ Matrix{Float64}(I, n, n)
    W = alpha * transpose(alpha) - Kinv

    dx1_dTc = -t.pow_c1 ./ c.rx
    dx1_dc1 = x1 .* c.log_L_over_lmax
    dx2_dc3 = x2 .* c.log_lmin_over_L
    dy_dc2 = t.scaled_A .* c.log_lmax_over_L
    de_dc2 = e .* c.log_lmax_over_L

    th1_sq, th3_sq, th4_sq = h.th1_sq, h.th3_sq, h.th4_sq
    inv_2th2_sq = h.inv_2th2_sq
    inv_th2_sq = 1.0 / (th2 * th2)
    inv_th2_cu = inv_th2_sq / th2
    inv_th4_sq = dual ? 1.0 / (th4 * th4) : 0.0
    inv_th4_cu = dual ? inv_th4_sq / th4 : 0.0
    has_corr = correction !== :none

    g_Tc = 0.0
    g_c1 = 0.0
    g_c3 = 0.0
    g_c2 = dot(alpha, dy_dc2)
    g_th0 = 0.0
    g_th1 = 0.0
    g_th2 = 0.0
    g_th3 = 0.0
    g_th4 = 0.0

    @inbounds for j in 1:n
        wjj = W[j, j]
        g_c2 -= 0.5 * wjj * (2.0 * e[j] * de_dc2[j])
        g_th0 -= 0.5 * wjj * (2.0 * th0)
        g_th1 -= 0.5 * wjj * (2.0 * th1)
        x2j_sq = x2[j] * x2[j]
        if has_corr
            g_th3 -= 0.5 * wjj * (2.0 * th3 * x2j_sq)
            c_factor_jj = th3_sq + th4_sq * z[j] * z[j]
            g_c3 -= 0.5 * wjj * c_factor_jj * (2.0 * dx2_dc3[j] * x2[j])
        end
        if correction === :corr1
            g_Tc -= 0.5 * wjj * th4_sq * (2.0 * dx1_dTc[j] * x1[j]) * x2j_sq
            g_c1 -= 0.5 * wjj * th4_sq * (2.0 * dx1_dc1[j] * x1[j]) * x2j_sq
            g_th4 -= 0.5 * wjj * (2.0 * th4 * z[j] * z[j] * x2j_sq)
        elseif correction === :corr1u
            g_Tc -= 0.5 * wjj * th4_sq * (-2.0 * z[j] / c.rx) * x2j_sq
            g_th4 -= 0.5 * wjj * (2.0 * th4 * z[j] * z[j] * x2j_sq)
        end

        for i in (j + 1):n
            wij = W[i, j]
            dx = x1[i] - x1[j]
            dx2 = dx * dx
            bij = B[i, j]
            x2ij = x2[i] * x2[j]

            # Leading RBF (factor 2 of the symmetric off-diagonal pair is absorbed)
            b_coef = -bij * dx * inv_th2_sq
            g_Tc -= wij * b_coef * (dx1_dTc[i] - dx1_dTc[j])
            g_c1 -= wij * b_coef * (dx1_dc1[i] - dx1_dc1[j])
            exp_val = th1 == 0.0 ? exp(-dx2 * inv_2th2_sq) : bij / th1_sq
            g_th1 -= wij * (2.0 * th1 * exp_val)
            g_th2 -= wij * (bij * dx2 * inv_th2_cu)

            if has_corr
                e4 = dual ? E4[i, j] : 1.0
                c_factor = (th3_sq + th4_sq * z[i] * z[j]) * e4
                g_c3 -= wij * c_factor * (dx2_dc3[i] * x2[j] + x2[i] * dx2_dc3[j])
                g_th3 -= wij * (2.0 * th3 * e4 * x2ij)
            end

            if correction === :corr1
                g_Tc -= wij * th4_sq * (dx1_dTc[i] * x1[j] + x1[i] * dx1_dTc[j]) * x2ij
                g_c1 -= wij * th4_sq * (dx1_dc1[i] * x1[j] + x1[i] * dx1_dc1[j]) * x2ij
                g_th4 -= wij * (2.0 * th4 * z[i] * z[j] * x2ij)
            elseif correction === :corr1u
                g_Tc -= wij * th4_sq * ((-z[j] - z[i]) / c.rx) * x2ij
                g_th4 -= wij * (2.0 * th4 * z[i] * z[j] * x2ij)
            elseif dual
                cij = th3_sq * E4[i, j] * x2ij
                c_coef = -cij * dx * inv_th4_sq
                g_Tc -= wij * c_coef * (dx1_dTc[i] - dx1_dTc[j])
                g_c1 -= wij * c_coef * (dx1_dc1[i] - dx1_dc1[j])
                g_th4 -= wij * (cij * dx2 * inv_th4_cu)
            end
        end
    end

    return (nll, [g_Tc, g_c1, g_c3, g_c2, g_th0, g_th1, g_th2, g_th3, g_th4])
end

function nll_grad_internal(caches::Vector{NormalizedDataset}, v::AbstractVector{<:Real},
                           correction::Symbol, need_grad::Bool)
    total = 0.0
    grad = zeros(length(v))
    for d in eachindex(caches)
        off = 3 + 6 * (d - 1)
        nll_d, g_d = dataset_nll_grad(caches[d], local_view(v, d), correction, need_grad)
        isfinite(nll_d) || return (Inf, zeros(length(v)))
        total += nll_d
        if need_grad
            grad[1] += g_d[1]
            grad[2] += g_d[2]
            grad[3] += g_d[3]
            grad[(off + 1):(off + 6)] .= g_d[4:9]
        end
    end
    return (total, grad)
end

"""
    collapse_nll(datasets, correction, params; need_grad=true) -> (nll, grad)

Negative log marginal likelihood of all datasets at the global parameter vector
`params` and its gradient (same layout). Returns `(Inf, zeros)` when the kernel is
not positive definite or the transform overflows.
"""
function collapse_nll(datasets::AbstractVector{CollapseDataset}, correction::Symbol,
                      params::AbstractVector{<:Real}; need_grad::Bool = true)
    caches = [NormalizedDataset(d) for d in datasets]
    v, _ = to_internal(correction, Float64.(params), fill(false, length(params)))
    nll, g = nll_grad_internal(caches, v, correction, need_grad)
    return (nll, from_internal(correction, g))
end

## -------------------------------------------------------------------------- ##
##                      Box-transformed BFGS (Armijo backtracking)            ##
## -------------------------------------------------------------------------- ##

const BOUNDABLE = (:Tc, :c1, :c3)

function check_bounds(bounds::NamedTuple)
    for (k, b) in pairs(bounds)
        k in BOUNDABLE || throw(ArgumentError("bounds may only constrain $(BOUNDABLE), got :$k"))
        b === nothing && continue
        (length(b) == 2 && b[1] < b[2] && (isfinite(b[1]) || isfinite(b[2]))) ||
            throw(ArgumentError("bounds.$k must be (lo, hi) with lo < hi, at most one of them infinite"))
    end
    return bounds
end

# Internal index (1, 2, 3) → optional (lo, hi)
bound_for(bounds::NamedTuple, idx::Int) =
    idx <= 3 ? (b = get(bounds, BOUNDABLE[idx], nothing); b === nothing ? nothing : (Float64(b[1]), Float64(b[2]))) : nothing

sigmoid(z) = inv(1.0 + exp(-clamp(z, -35.0, 35.0)))

# Bounded parameter p ↔ optimiser coordinate z: logistic for (lo, hi), exponential for
# the one-sided (lo, Inf) (p = lo + exp(z)) and (-Inf, hi) (p = hi - exp(z)).
function bounded_value(b, z)
    isfinite(b[2]) || return b[1] + exp(z)
    isfinite(b[1]) || return b[2] - exp(z)
    return b[1] + (b[2] - b[1]) * sigmoid(z)
end
function bounded_chain(b, z, g)   # g · dp/dz
    isfinite(b[2]) || return g * exp(z)
    isfinite(b[1]) || return -g * exp(z)
    s = sigmoid(z)
    return g * (b[2] - b[1]) * s * (1.0 - s)
end
function bounded_coord(b, p)    # inverse of bounded_value (start clamped inside the bounds)
    isfinite(b[2]) || return log(max(p - b[1], 1e-6))
    isfinite(b[1]) || return log(max(b[2] - p, 1e-6))
    s = clamp((p - b[1]) / (b[2] - b[1]), 1e-6, 1.0 - 1e-6)
    return log(s / (1.0 - s))
end

# BFGS step policies tried by `fit_collapse` from the same start (see its docstring).
# `radius`: step bound in optimiser coordinates, ramping from `radius_init` to `radius_max`.
const LOCAL_POLICY = (natural_units = true, radius_init = 0.1, radius_max = 2.0, scale_h0 = true)
const LONG_POLICY = (natural_units = false, radius_init = 2.0, radius_max = 2.0, scale_h0 = false)

"""
    CollapseFit

Result of [`fit_collapse`](@ref) / [`evaluate_collapse`](@ref) (or of the CLI backend in
`BSACore.fit_bsa_collapse`). Fields: `datasets`, `correction`, `params` (global layout),
`mask` (free parameters of the fit), `loglik`, `ok`, `converged`, `iterations`.
"""
struct CollapseFit
    datasets::Vector{CollapseDataset}
    correction::Symbol
    params::Vector{Float64}
    mask::Vector{Bool}
    loglik::Float64
    ok::Bool
    converged::Bool
    iterations::Int
end

"""Number of free parameters of the fit (degrees of freedom are `N - n_free`)."""
n_free(fit::CollapseFit) = count(fit.mask)
n_free(start::CollapseStart) = count(start.mask)

function check_datasets(datasets, start::CollapseStart)
    isempty(datasets) && throw(ArgumentError("datasets must be non-empty"))
    n_datasets(start) == length(datasets) ||
        throw(ArgumentError("start describes $(n_datasets(start)) datasets but $(length(datasets)) were given"))
    return collect(CollapseDataset, datasets)
end

"""
    evaluate_collapse(datasets, start::CollapseStart) -> CollapseFit

Freeze the GP at `start.values` without optimisation (reconstruction / profile use).
`start.mask` is kept so that reduced χ² counts the free parameters of the original fit.
"""
function evaluate_collapse(datasets::AbstractVector, start::CollapseStart)
    ds = check_datasets(datasets, start)
    caches = [NormalizedDataset(d) for d in ds]
    v, _ = to_internal(start.correction, start.values, start.mask)
    nll, _ = nll_grad_internal(caches, v, start.correction, false)
    return CollapseFit(ds, start.correction, copy(start.values), copy(start.mask),
                       -nll, isfinite(nll), true, 0)
end

"""
    fit_collapse(datasets, start::CollapseStart; bounds=(;), max_iter=180, g_tol=1e-4) -> CollapseFit

Maximise the marginal likelihood (summed over datasets) over the free parameters of `start` with BFGS on
exact gradients (bounded step, Armijo backtracking, steepest-descent fallback).

The GP marginal likelihood is multimodal in its kernel hyper-parameters, and no single step
policy reaches the best mode reliably, so BFGS is run twice from `start` and the end point with
the higher likelihood is returned (the reported `iterations` count both runs):

- *local*: an unbounded `Tc` is measured in units of the data normalisation `rx` (the scaling
  variable is `(x - Tc)/rx`; every other parameter is already O(1)); the step bound starts at
  `$(LOCAL_POLICY.radius_init)` and doubles after every full step that reaches it, up to
  `$(LOCAL_POLICY.radius_max)` (cf. the step-doubling line search of `new_bfss-rs`); the inverse
  Hessian is initialised as `(sᵀy / yᵀy) I` after the first step (Nocedal & Wright, eq. 6.20).
  It stays near `start` before any curvature is known, which an unbounded crossing fit needs:
  otherwise its first unit-curvature steps can leave the data range for the flat
  `Tc → ∞, c1 → 0` valley.
- *long*: raw coordinates, constant step bound `$(LONG_POLICY.radius_max)`, `H0 = I`. Its long early
  steps across the hyper-parameters find the better mode more often in high-dimensional joint collapses.

`bounds` optionally constrains the shared parameters through a smooth logistic
map, e.g. `(Tc = (2.5, 4.5), c1 = (0.1, 4.0), c3 = (0.05, 12.0))`; one side may be
infinite, e.g. `c3 = (0.0, Inf)` (exponential map `c3 = lo + exp(z)`); unbounded by
default. `g_tol` applies to the max-norm gradient in the optimiser coordinates.

Thread-safe and deterministic: no global state, no files, no RNG.
"""
function fit_collapse(datasets::AbstractVector, start::CollapseStart;
                      bounds::NamedTuple = (;), max_iter::Integer = 180, g_tol::Real = 1e-4)
    ds = check_datasets(datasets, start)
    check_bounds(bounds)
    correction = start.correction
    caches = [NormalizedDataset(d) for d in ds]
    p_init, mask = to_internal(correction, start.values, start.mask)
    free_idx = findall(mask)
    isempty(free_idx) && return evaluate_collapse(ds, start)

    runs = [bfgs_run(caches, correction, p_init, free_idx, bounds, policy, max_iter, g_tol)
            for policy in (LOCAL_POLICY, LONG_POLICY)]
    best = argmax(r -> isfinite(r.f) ? -r.f : -Inf, runs)
    iterations = sum(r.iterations for r in runs)
    isfinite(best.f) || return CollapseFit(ds, correction, copy(start.values), copy(start.mask), NaN, false, false, iterations)

    v_final = best.v
    for d in eachindex(caches)
        off = 3 + 6 * (d - 1)
        for j in 2:6   # kernel amplitudes / lengths enter squared: report |θ|
            v_final[off + j] = abs(v_final[off + j])
        end
    end
    p_final = from_internal(correction, v_final)
    ok = all(isfinite, p_final)
    return CollapseFit(ds, correction, p_final, copy(start.mask), -best.f, ok, best.converged, iterations)
end

# One BFGS run under a step `policy`; returns the internal parameter vector, NLL, convergence flag
# and iteration count (`f = Inf` when the start itself is not evaluable).
function bfgs_run(caches, correction, p_init, free_idx, bounds, policy, max_iter, g_tol)
    # Natural units: an unbounded Tc enters only through (x - Tc)/rx
    unit = [policy.natural_units && idx == 1 ? minimum(c.rx for c in caches) : 1.0 for idx in free_idx]

    function unpack_u(u::Vector{Float64})
        p = copy(p_init)
        for (j, idx) in enumerate(free_idx)
            b = bound_for(bounds, idx)
            p[idx] = b === nothing ? unit[j] * u[j] : bounded_value(b, u[j])
        end
        return p
    end
    function pack_p(p::Vector{Float64})
        u = Vector{Float64}(undef, length(free_idx))
        for (j, idx) in enumerate(free_idx)
            b = bound_for(bounds, idx)
            u[j] = b === nothing ? p[idx] / unit[j] : bounded_coord(b, p[idx])
        end
        return u
    end
    function eval_u(u::Vector{Float64}, need_grad::Bool)
        p = unpack_u(u)
        nll, g_p = nll_grad_internal(caches, p, correction, need_grad)
        isfinite(nll) || return (Inf, zeros(length(u)))
        need_grad || return (nll, zeros(length(u)))
        g_u = Vector{Float64}(undef, length(free_idx))
        for (j, idx) in enumerate(free_idx)
            b = bound_for(bounds, idx)
            g_u[j] = b === nothing ? g_p[idx] * unit[j] : bounded_chain(b, u[j], g_p[idx])
        end
        return (nll, g_u)
    end

    u = pack_p(p_init)
    m_dim = length(u)
    H = Matrix{Float64}(I, m_dim, m_dim)
    f, g = eval_u(u, true)
    isfinite(f) || return (v = copy(p_init), f = Inf, converged = false, iterations = 0)

    converged = false
    iterations = 0
    radius = policy.radius_init
    first_update = policy.scale_h0
    for iter in 1:max_iter
        iterations = iter
        if maximum(abs, g) < g_tol
            converged = true
            break
        end
        dir = -(H * g)
        slope = dot(g, dir)
        if slope >= 0.0 || !isfinite(slope)
            H .= Matrix{Float64}(I, m_dim, m_dim)
            dir = -g
            slope = dot(g, dir)
        end

        # Armijo backtracking within the step bound
        alpha = min(1.0, radius / norm(dir))
        alpha0 = alpha
        accepted = false
        u_new, f_new, g_new = u, f, g
        for _ in 1:35
            u_try = u .+ alpha .* dir
            f_try, _ = eval_u(u_try, false)
            if isfinite(f_try) && f_try <= f + 1e-4 * alpha * slope
                f_chk, g_chk = eval_u(u_try, true)
                if isfinite(f_chk) && all(isfinite, g_chk)
                    u_new, f_new, g_new = u_try, f_chk, g_chk
                    accepted = true
                    break
                end
            end
            alpha *= 0.5
        end
        if !accepted
            # Steepest-descent rescue before giving up
            dir = -g
            alpha = min(1.0, min(radius, 1.0) / norm(dir))
            for _ in 1:30
                u_try = u .+ alpha .* dir
                f_try, _ = eval_u(u_try, false)
                if isfinite(f_try) && f_try < f
                    f_chk, g_chk = eval_u(u_try, true)
                    if isfinite(f_chk) && all(isfinite, g_chk)
                        u_new, f_new, g_new = u_try, f_chk, g_chk
                        H .= Matrix{Float64}(I, m_dim, m_dim)
                        accepted = true
                        break
                    end
                end
                alpha *= 0.5
            end
            accepted || break
        end

        s = u_new .- u
        y_diff = g_new .- g
        sy = dot(s, y_diff)
        rel_df = abs(f - f_new) / max(1.0, abs(f))
        u, f, g = u_new, f_new, g_new
        # Start-up ramp of the step bound: double after every full step that reached it
        alpha == alpha0 && norm(s) >= 0.99 * radius && (radius = min(2.0 * radius, policy.radius_max))

        if maximum(abs, s) < 1e-10 || rel_df < 1e-12
            converged = true
            break
        end
        if sy > 1e-12 * norm(s) * norm(y_diff)
            if first_update   # Nocedal & Wright (6.20): scale H0 before the first update
                H .= (sy / dot(y_diff, y_diff)) .* Matrix{Float64}(I, m_dim, m_dim)
                first_update = false
            end
            rho = 1.0 / sy
            Hy = H * y_diff
            yHy = dot(y_diff, Hy)
            H .+= (rho * (1.0 + rho * yHy)) .* (s * transpose(s)) .- rho .* (Hy * transpose(s) .+ s * transpose(Hy))
        end
    end
    return (v = unpack_u(u), f = f, converged = converged, iterations = iterations)
end

## -------------------------------------------------------------------------- ##
##                        Posterior predictions and diagnostics               ##
## -------------------------------------------------------------------------- ##

"""
    collapse_parameters(fit) -> Dict{String,Float64}

Fitted global parameters keyed by [`collapse_param_names`](@ref).
"""
collapse_parameters(fit::CollapseFit) =
    Dict(zip(collapse_param_names(fit.correction, length(fit.datasets)), fit.params))

# Local parameter vector of dataset `d` in the dataset's own scaling form (BSA single-dataset layout).
function local_params(fit::CollapseFit, d::Integer)
    p = fit.params
    if scaling_form(fit.correction) == 0
        o = 2 + 4 * (d - 1)
        return Float64[p[1], p[2], p[(o + 1):(o + 4)]...]
    end
    o = 3 + 6 * (d - 1)
    return Float64[p[1], p[2], p[3], p[(o + 1):(o + 6)]...]
end

# Factorised GP state of dataset `d`.
function posterior_state(fit::CollapseFit, d::Integer)
    v, _ = to_internal(fit.correction, fit.params, fit.mask)
    lp = local_view(v, d)
    c = NormalizedDataset(fit.datasets[d])
    t = transformed(c, lp, fit.correction)
    h = KernelHyper(lp, fit.correction)
    dual = fit.correction === :dual_gp
    n = length(c.L)
    K = Matrix{Float64}(undef, n, n)
    for j in 1:n, i in j:n
        kij = signal_kernel(h, dual, t.x1[i], t.x2[i], t.z[i], t.x1[j], t.x2[j], t.z[j])
        i == j && (kij += t.e[i]^2 + h.th0_sq)
        K[i, j] = kij
        K[j, i] = kij
    end
    F = cholesky(Symmetric(K); check = false)
    issuccess(F) || throw(ArgumentError("GP kernel of dataset $d is not positive definite at the given parameters"))
    return (; c, lp, t, h, dual, F, alpha = F \ t.y)
end

clamp_variance(v) = v >= 0.0 ? v : (v >= -1e-10 ? 0.0 : NaN)

# Latent predictions for internal queries (x1, x2, z, dz/dx1); returns mean, latent variance,
# derivative d mu/d x1 and the solved vectors K⁻¹ k_q (for cross covariances).
function predict_internal(st, qx1, qx2, qz, qdz)
    t, h, dual = st.t, st.h, st.dual
    n, m = length(t.x1), length(qx1)
    Kq = Matrix{Float64}(undef, n, m)
    dKq = Matrix{Float64}(undef, n, m)
    for q in 1:m, i in 1:n
        Kq[i, q] = signal_kernel(h, dual, qx1[q], qx2[q], qz[q], t.x1[i], t.x2[i], t.z[i])
        dKq[i, q] = signal_kernel_dx1(h, dual, qx1[q], qx2[q], qz[q], qdz[q], t.x1[i], t.x2[i], t.z[i])
    end
    S = st.F \ Kq
    mu = transpose(Kq) * st.alpha
    dmu = transpose(dKq) * st.alpha
    var = [clamp_variance(signal_kernel(h, dual, qx1[q], qx2[q], qz[q], qx1[q], qx2[q], qz[q]) -
                          dot(view(Kq, :, q), view(S, :, q))) for q in 1:m]
    return (; Kq, S, mu, dmu, var)
end

emitted_scales(c::NormalizedDataset, lp) =
    (mean_scale = c.ry / c.lmax^lp[4], y_shift = c.y0 / c.lmax^lp[4],
     deriv_scale = c.ry / (c.rx * c.lmax^(lp[2] + lp[4])))

"""
    point_predictions(fit, d=1) -> NamedTuple of column vectors

Posterior predictions at the data points of dataset `d`, in the emitted (physical)
coordinates of `new_bfss-rs`: `X1 = (x - Tc) L^c1`, `X2 = L^-c3`, `Y = y L^-c2`,
`E = dy L^-c2`. Columns follow the binary's `point_predictions` section:

- Form-0: `row X1 Y E mu std_latent dmu_dX1 L T A dA`
- Form-1: `row X1 X2 Y E mu_full std_full_latent std_full_legacy mu_zero std_zero_latent
  std_zero_legacy cov_full_zero_latent correction std_correction_latent dmu_full_dX1
  dmu_zero_dX1 L T A dA` (`*_zero` = leading function `F0` at `X2 = 0`).

`mu*` are posterior means of the latent scaling function and `dmu*_dX1` its analytic
derivative (for χ² with x-errors: `σ²_eff = E² + μ′² σ_X² − 2μ′σ_XY`).
"""
function point_predictions(fit::CollapseFit, d::Integer = 1)
    st = posterior_state(fit, d)
    c, lp, t = st.c, st.lp, st.t
    n = length(c.L)
    form = scaling_form(fit.correction)
    sc = emitted_scales(c, lp)
    Tc, c1, c3, c2 = lp[1], lp[2], lp[3], lp[4]
    X1 = (c.U .- Tc) .* c.L .^ c1
    Y = c.A .* c.L .^ (-c2)
    E = c.dA .* c.L .^ (-c2)
    row = Float64.(0:(n - 1))
    # d z / d x1 at fixed L: 1 for :corr1, 1/L-factor for :corr1u, unused otherwise
    dz = fit.correction === :corr1 ? ones(n) : fit.correction === :corr1u ? 1.0 ./ t.pow_c1 : zeros(n)
    full = predict_internal(st, t.x1, t.x2, t.z, dz)
    emit(m) = sc.mean_scale * m + sc.y_shift
    if form == 0
        return (; row, X1, Y, E, mu = emit.(full.mu), std_latent = sqrt.(full.var) .* sc.mean_scale,
                dmu_dX1 = full.dmu .* sc.deriv_scale, L = copy(c.L), T = copy(c.U), A = copy(c.A), dA = copy(c.dA))
    end
    zero = predict_internal(st, t.x1, zeros(n), t.z, dz)
    h = st.h
    cov = [signal_kernel(h, st.dual, t.x1[q], t.x2[q], t.z[q], t.x1[q], 0.0, t.z[q]) -
           dot(view(full.Kq, :, q), view(zero.S, :, q)) for q in 1:n]
    var_corr = clamp_variance.(full.var .+ zero.var .- 2.0 .* cov)
    mu_full, mu_zero = emit.(full.mu), emit.(zero.mu)
    return (; row, X1, X2 = c.L .^ (-c3), Y, E,
            mu_full, std_full_latent = sqrt.(full.var) .* sc.mean_scale,
            std_full_legacy = sqrt.(full.var .+ t.e .^ 2 .+ h.th0_sq) .* sc.mean_scale,
            mu_zero, std_zero_latent = sqrt.(zero.var) .* sc.mean_scale,
            std_zero_legacy = sqrt.(zero.var .+ h.th0_sq) .* sc.mean_scale,
            cov_full_zero_latent = cov .* sc.mean_scale^2,
            correction = mu_full .- mu_zero, std_correction_latent = sqrt.(var_corr) .* sc.mean_scale,
            dmu_full_dX1 = full.dmu .* sc.deriv_scale, dmu_zero_dX1 = zero.dmu .* sc.deriv_scale,
            L = copy(c.L), T = copy(c.U), A = copy(c.A), dA = copy(c.dA))
end

"""
    scaling_curve(fit, d=1; xscale=1.0, npoints=100) -> NamedTuple

Leading scaling function `F(X1)` (at `X2 = 0` for Form-1) on the `new_bfss-rs` output
grid: `npoints` control values spanning `xscale ×` the largest-size range. Returns
emitted `X`, `mu`, `sigma` (σ includes the nugget θ0, as in the binary) and the internal
`x1`, `mu_internal`, `sigma_internal`.
"""
function scaling_curve(fit::CollapseFit, d::Integer = 1; xscale::Real = 1.0, npoints::Integer = 100)
    st = posterior_state(fit, d)
    c, lp = st.c, st.lp
    Tc, c1 = lp[1], lp[2]
    mid, half = (c.tmin + c.tmax) * 0.5, (c.tmax - c.tmin) * 0.5
    x1 = [(mid + xscale * half * (2.0 * i / npoints - 1.0) - Tc) / c.rx for i in 0:(npoints - 1)]
    zq = zeros(npoints)
    pred = predict_internal(st, x1, zq, zq, zq)
    sigma_int = sqrt.(clamp_variance.(pred.var .+ st.h.th0_sq))
    sc = emitted_scales(c, lp)
    return (; X = x1 .* c.lmax^c1 .* c.rx, mu = sc.mean_scale .* pred.mu .+ sc.y_shift,
            sigma = sigma_int .* sc.mean_scale, x1, mu_internal = pred.mu, sigma_internal = sigma_int)
end

"""
    collapse_chi2(fit) -> NamedTuple

Raw (y-error only) χ² of the posterior mean against the data,
`χ²_d = Σ ((y - μ)/e)²`, per dataset and in total, with
`chi2_red = χ² / (N - n_free)` and `dataset_chi2_red = χ²_d / N_d`.
Datasets containing zero errors yield `NaN`.
"""
function collapse_chi2(fit::CollapseFit)
    n_ds = length(fit.datasets)
    dataset_chi2 = fill(NaN, n_ds)
    dataset_n = length.(fit.datasets)
    for d in 1:n_ds
        st = try
            posterior_state(fit, d)
        catch
            nothing
        end
        st === nothing && continue
        e = st.t.e
        any(<=(0.0), e) && continue
        # y - μ = (e² + θ0²) α exactly (K α = y)
        dataset_chi2[d] = sum((((e[i] * e[i] + st.h.th0_sq) * st.alpha[i]) / e[i])^2 for i in eachindex(e))
    end
    chi2 = sum(dataset_chi2)
    n_total = sum(dataset_n)
    dof = n_total - n_free(fit)
    return (; chi2, chi2_red = dof > 0 ? chi2 / dof : NaN, dataset_chi2,
            dataset_chi2_red = dataset_chi2 ./ dataset_n, n_points = n_total, n_free = n_free(fit))
end

function Base.show(io::IO, fit::CollapseFit)
    @printf(io, "CollapseFit(:%s, %d dataset(s), ok=%s, converged=%s, loglik=%.6g, n_free=%d)",
            fit.correction, length(fit.datasets), fit.ok, fit.converged, fit.loglik, n_free(fit))
end

end # module
