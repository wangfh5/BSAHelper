"""
    StatUtils

Small statistics and formatting helpers used by the bootstrap code. They are copied verbatim
from DataProcessforDQMC.jl `src/statistics.jl` at commit a5dc1c1 (so that BSAHelper no longer
depends on DataProcessforDQMC) and are deliberately not exported, so scripts that load both
packages see no name clash. Keep them identical to the originals unless a change is made on
purpose in both places.

- `iqr_fence_filter`          ← statistics.jl:19-73
- `round_error` (3 methods)   ← statistics.jl:184-235
- `format_value_error`        ← statistics.jl:237-398
- `compute_cr_m2_covariance`  ← statistics.jl:554-594 (3-argument form only)
"""
module StatUtils

using Printf
using Statistics: quantile

"""
    iqr_fence_filter(values; k=10.0, min_n=5)

Apply Tukey's IQR fence to remove extreme outliers.

Given samples `x₁,…,xₙ`, define the quartiles and fences; keep points in-range.

# Behaviour / edge cases
- Ignore `missing` / non-finite before quantiles.
- If finite samples `< min_n`, or `IQR <= 0`, keep all finite.
- If fence would remove all, fall back to keeping all finite.

# Returns
`(; keep::BitVector, filtered::Vector{Float64}, removed_min::Int, removed_max::Int)`
"""
function iqr_fence_filter(values; k::Real=10.0, min_n::Int=5)
    keep = falses(length(values))
    finite_idx = findall(x -> !ismissing(x) && isfinite(x), values)
    n_finite = length(finite_idx)
    removed_min = 0
    removed_max = 0

    if n_finite < min_n
        keep[finite_idx] .= true
        return (; keep, filtered=values[keep], removed_min, removed_max)
    end

    vals = Float64.(values[finite_idx])
    q1 = quantile(vals, 0.25)
    q3 = quantile(vals, 0.75)
    iqr = q3 - q1
    if !(isfinite(iqr) && iqr > 0)
        keep[finite_idx] .= true
        return (; keep, filtered=values[keep], removed_min, removed_max)
    end

    kk = Float64(k)
    kk <= 0 && throw(ArgumentError("iqrfence k must be > 0, got $kk"))
    lo = q1 - kk * iqr
    hi = q3 + kk * iqr

    inrange = (lo .<= vals) .& (vals .<= hi)
    if !any(inrange)
        keep[finite_idx] .= true
        removed_min = 0
        removed_max = 0
        return (; keep, filtered=values[keep], removed_min, removed_max)
    end

    keep[finite_idx[inrange]] .= true
    removed_min = count(<(lo), vals)
    removed_max = count(>(hi), vals)

    return (; keep, filtered=values[keep], removed_min, removed_max)
end

"""
    round_error(error_val, error_of_error)
Round an error value based on its error of error.

The error is rounded to be precise to one digit before the first significant digit of error of error.
This ensures that the reported error has appropriate precision.

Arguments:
- `error_val`: The error value to be rounded
- `error_of_error`: The error of the error (uncertainty in the error estimate)

Returns:
- Rounded error value with appropriate precision
- The number of significant digits in the rounded error

Examples:
```julia
round_error(23456, 2345)    # Returns (30000,1)
round_error(2.3456, 0.002345)  # Returns (2.35,3)
```
"""
function round_error(error_val::AbstractFloat, error_of_error::Number)
    # Handle zero error of error case
    if error_of_error == 0
        return error_val, -1
    end

    # Calculate the number of significant digits in the error
    # For example:
    # - If error = 23456, error_of_error = 2345, significant_digits = 4 - 3 = 1
    # - If error = 2.3456, error_of_error = 0.002345, significant_digits = 0 - (-3) = 3
    err_of_err_order = floor(log10(abs(error_of_error)))
    error_order = floor(log10(abs(error_val)))
    significant_digits = Int(error_order - err_of_err_order)

    # Round the error to the appropriate precision using RoundUp mode
    # This ensures we never underestimate the error
    result = round(error_val, RoundUp; sigdigits=significant_digits)

    return result, significant_digits
end
function round_error(error_val::Int, error_of_error::Number)
    result, significant_digits = round_error(Float64(error_val), error_of_error)

    return Int(result), significant_digits
end
function round_error(error_val::Complex{T}, error_of_error::Complex{T}) where T <: AbstractFloat
    real_rounded, real_sig_digits = round_error(real(error_val), real(error_of_error))
    imag_rounded, imag_sig_digits = round_error(imag(error_val), imag(error_of_error))

    return complex(real_rounded, imag_rounded), (real_sig_digits, imag_sig_digits)
end

"""
    format_value_error(value, error, error_sig_digits=1; format=:scientific)
格式化数值及其误差，支持科学计数法或普通小数表示。

误差会按照给定的有效数字数目进行向上取整，数值会匹配同样的精度。
若向上取整进位到更高一个数量级（如 0.0097 → 0.01），则多保留一位，
保持未取整误差的小数位（显示为 0.010，与 PDG 惯例一致）。
因此应传入未取整的误差；先取整再传入会丢失进位信息。

当 `error_sig_digits = 0` 时按量级引用误差：向上进到前导位的上一位
（如 0.0069 → 0.01），数值按同一精度显示。适用于 err_of_err 与 err
同量级、误差棒本身只可信到量级的情形（例如 bootstrap 成功样本太少）。

参数:
- `value`: 待格式化的数值
- `error`: 该数值的误差
- `error_sig_digits`: 误差保留的有效数字个数 (默认: 1；取 0 表示按量级引用)
- `format`: 输出格式，`:scientific`(默认) 返回科学计数法字符串，`:decimal` 返回普通小数

返回:
- `(formatted_value, formatted_error)` 字符串元组，格式由 `format` 决定

示例:
```julia
# 科学计数法 (默认)
format_value_error(2.36738, 0.0023)                      # ("2.367e+00", "0.003e0")
format_value_error(2367.38, 23, 2)                       # ("2.367e+03", "0.023e3")

# 普通小数
format_value_error(2.36738, 0.0023; format=:decimal)     # ("2.367", "0.003")
format_value_error(2367.38, 23; format=:decimal)         # ("2370", "30")

# 按量级引用 (error_sig_digits = 0)
format_value_error(5.4238, 0.0069, 0; format=:decimal)   # ("5.42", "0.01")

# 向上取整进位到更高数量级时保留原小数位
format_value_error(1.336759, 0.000979; format=:decimal)  # ("1.3368", "0.0010")
```
"""
function format_value_error(value::Number, error::Number, error_sig_digits::Int=1; format::Symbol=:scientific)
    @assert format in [:scientific, :decimal] "format must be :scientific or :decimal, got $format"
    # Step 0: Special-case zero error.
    if iszero(error)
        if format == :scientific
            x = Float64(value)
            raw = @sprintf("%.15e", x)
            mantissa, exp_str = split(raw, 'e')
            exponent = parse(Int, exp_str)
            if occursin('.', mantissa)
                mantissa = replace(mantissa, r"0+$" => "")
                mantissa = replace(mantissa, r"\.$" => "")
            end
            val_str = mantissa * "e" * exp_str
            err_str = "0e$(exponent)"
            return val_str, err_str
        elseif format == :decimal
            return string(value), "0"
        end
    end

    # Step 1: Determine the digits of the error based on its significant digits and error
    # Round the error first, then derive its order; this keeps value precision in sync
    if error_sig_digits == 0
        # Order-of-magnitude quoting: the error is already uncertain at its leading
        # digit, so round up to the position above it. Idempotent for exact powers of ten.
        raw_order = floor(Int, log10(abs(error)))
        error_order = error <= 10.0^raw_order * (1 + 1e-12) ? raw_order : raw_order + 1
        rounded_error = 10.0^error_order
        carried = false
    else
        rounded_error = round(error, RoundUp, sigdigits=error_sig_digits)
        # For non-zero errors, calculate order of magnitude (err = x.x × 10^error_order)
        # For example
        # - If error = 23456, error_order = 4;
        # - If error = 2.3456, error_order = 0;
        # - If error = 0.00943, error_sig_digits = 2, rounded_error = 0.0095, error_order = -3;
        # - If error = 0.00943, error_sig_digits = 1, rounded_error = 0.01, error_order = -2;
        error_order = floor(log10(abs(rounded_error)))
        # Rounding up can carry into the next decade (0.0097 -> 0.01). Keep the decimal
        # place of the unrounded error by showing one more digit, "0.010" (PDG convention).
        carried = error_order > floor(log10(abs(error)))
    end
    # Check if error_order is -Inf (can happen with very small numbers due to floating point precision)
    if isinf(error_order)
        # Use the smallest representable order for very small numbers
        error_order = -324  # Approximately the smallest exponent for Float64
    end
    # For example
    # - If error = 23456, error_sig_digits = 1, error_digits = - 4;
    # - If error = 23456, error_sig_digits = 2, error_digits = - 4 + 2 - 1 = - 3;
    # - If error = 2.3456, error_sig_digits = 1, error_digits = 0;
    # - If error = 2.3456, error_sig_digits = 3, error_digits = 0 + 3 - 1 = 2;
    # - If error = 0.00943, error_sig_digits = 2, error_digits = 3 + 2 - 1 = 4;
    # - If error = 0.00943, error_sig_digits = 1, error_digits = 2 + 1 - 1 = 2;
    # error_sig_digits == 0 shows the escalated error's single leading digit
    disp_sig_digits = error_sig_digits == 0 ? 1 : error_sig_digits + carried
    error_digits = - Int(error_order - disp_sig_digits + 1)

    # Step 2: Round the value to match the precision of the error
    value_digits = error_digits
    rounded_val = round(value, digits=value_digits)

    # Step 3: Determine the number of significant digits in the value
    # For example
    # - If value = 2.367, value_digits = 3, value_order = 0, value_sig_digits = 0 + 1 + 3 = 4;
    # - If value = 2367, value_digits = 0, value_order = 3, value_sig_digits = 3 + 1 + 0 = 4;
    # - If value = 2300, value_digits = -2, value_order = 3, value_sig_digits = - 2 + 1 + 3 = 2;
    # - If value = 0, handle as a special case
    if rounded_val == 0.0  # Exactly zero
        value_order = 0
        value_sig_digits = 1 + value_digits
    else
        value_order = floor(log10(abs(rounded_val)))
        # Check if value_order is -Inf (can happen with very small numbers due to floating point precision)
        if isinf(value_order)
            # Use the smallest representable order for very small numbers
            value_order = -324  # Approximately the smallest exponent for Float64
        end
        value_sig_digits = Int(value_order) + 1 + value_digits
    end

    # Step 4: Format the value and error as strings
    err_exponent = Int(value_order)  # Safe now because we've handled the zero case above

    if format == :scientific
        # Format as scientific notation
        # For clarity, the exponents are printed to be the same for both values
        # Value is automatically formatted, while error is formatted manually
        # For example
        # - If value = 2.36738, error = 0.0023, error_sig_digits = 1, then we want 2.367e+00 and 0.003e+00
        # - If value = 2.36738, error = 0.0023, error_sig_digits = 2, then we want 2.3674e+00 and 0.0023e+00
        # - If value = 2367.38, error = 23, error_sig_digits = 1, then we want 2.37e+03 and 0.03e+03
        # - If value = 2367.38, error = 23, error_sig_digits = 2, then we want 2.367e+03 and 0.023e+03
        val_str = @sprintf("%.*e", value_sig_digits - 1, rounded_val)

        if rounded_error == 0.0
            err_str = "0e$(err_exponent)"
        else
            err_magnitude = abs(rounded_error) / 10.0^err_exponent
            if carried
                # Print the trailing zero of a carried error explicitly, e.g. "0.0010e0"
                err_str = @sprintf("%.*fe%d", max(error_digits + err_exponent, 0), err_magnitude, err_exponent)
            else
                rounded_error_format = round(err_magnitude, sigdigits=disp_sig_digits)
                err_str = "$(rounded_error_format)e$(err_exponent)"
            end
        end
    elseif format == :decimal
        # Format as plain decimal
        # Both value and error are rounded to match precision, then printed with fixed decimal places
        # For example
        # - If value = 2.36738, error = 0.0023, error_sig_digits = 1, then we want "2.367" and "0.003"
        # - If value = 2367.38, error = 23, error_sig_digits = 1, then we want "2370" and "30"
        value_decimal_digits = max(value_digits, 0)
        error_decimal_digits = max(error_digits, 0)

        val_str = @sprintf("%.*f", value_decimal_digits, rounded_val)
        err_str = @sprintf("%.*f", error_decimal_digits, rounded_error)
    end

    return val_str, err_str
end

"""
    compute_cr_m2_covariance(scaled_m2, scaled_error, cr_value)

计算相关比和缩放m²之间的协方差（简化版，直接使用 scaled 值）。

由于 y = K·A 是线性缩放，相对误差保持不变：σ_y/y = σ_A/A
因此可以直接使用 scaled 值计算协方差。

# 参数
- `scaled_m2::Real`: Y = K·m²，缩放后的 m² 值
- `scaled_error::Real`: E = K·σ_m²，缩放后的误差
- `cr_value::Real`: x，相关比的值

# 返回值
- `(; covariance)` - 协方差值 σ_xy

# 示例
```julia
Y = 0.5    # scaled m²
E = 0.02   # scaled error
x = 0.3    # correlation ratio
result = compute_cr_m2_covariance(Y, E, x)
println("协方差: ", result.covariance)
```

# 参考
- `compute_cr_m2_covariance(m2_value, m2_error, cr_value, scaling_factor)`: 4参数版本
"""
function compute_cr_m2_covariance(
    scaled_m2::Real,
    scaled_error::Real,
    cr_value::Real
)
    @assert scaled_m2 > 0 "scaled_m2 must be positive, got $(scaled_m2)"
    @assert scaled_error >= 0 "scaled_error must be non-negative, got $(scaled_error)"

    relative_error = scaled_error / scaled_m2
    covariance = scaled_m2 * (1.0 - cr_value) * relative_error^2

    return (; covariance = covariance)
end

end # module
