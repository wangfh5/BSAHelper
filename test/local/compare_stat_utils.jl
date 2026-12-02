#=
Local (not CI) check that BSAHelper.StatUtils matches DataProcessforDQMC exactly on the same inputs.
Run in an environment that has both packages, e.g.

  mkdir /tmp/statcmp && cd /tmp/statcmp && echo '[deps]' > Project.toml
  julia --project=. -e 'using Pkg; Pkg.develop(path="<BSAHelper>"); Pkg.add(url="https://github.com/wangfh5/DataProcessforDQMC.jl.git", rev="a5dc1c1")'
  julia --project=. <BSAHelper>/test/local/compare_stat_utils.jl

Exits with status 1 and lists the first differences if any output differs (`isequal`, exceptions by type).
=#
# Compare BSAHelper.StatUtils with DataProcessforDQMC (a5dc1c1) on the same inputs.
using Random
import BSAHelper, DataProcessforDQMC
const B = BSAHelper.StatUtils
const D = DataProcessforDQMC

out(f, args...; kw...) = try (:ok, f(args...; kw...)) catch e; (:err, typeof(e)) end
same(a, b) = isequal(a, b)

rng = Xoshiro(20261202)
counts = Dict{String,Int}(); diffs = String[]
function check(name, fb, fd, args...; kw...)
    a, b = out(fb, args...; kw...), out(fd, args...; kw...)
    counts[name] = get(counts, name, 0) + 1
    same(a, b) || push!(diffs, "$name $(args) $(kw): $a vs $b")
end

# format_value_error: magnitudes 1e-6…1e6, carries (errors just below a power of ten), zero error,
# negative values, Int inputs, sig digits 0–3, both formats
vals = [0.0, 0.5, -0.5, 1.0, 5.423756758475438, 0.7012047252570854, 2367.38, -2367.38, 1.336759, 123456.789, 1e-6, -3.3e-5]
errs = [0.0, 0.0023, 0.009466208599346684, 0.000979, 0.0996, 0.0069434274377905714, 0.01, 0.99, 9.96, 23.0, 1e-7, 0.5, 2.0]
for v in vals, e in errs, s in 0:3, fmt in (:scientific, :decimal)
    check("format_value_error", B.format_value_error, D.format_value_error, v, e, s; format = fmt)
end
for _ in 1:20000
    v = (rand(rng) - 0.3) * 10.0^rand(rng, -6:6)
    e = rand(rng) < 0.3 ? (1 - 10.0^(-rand(rng, 1:4)) * rand(rng)) * 10.0^rand(rng, -6:4) :   # just below 10^k: carries
                         rand(rng) * 10.0^rand(rng, -7:4)
    check("format_value_error", B.format_value_error, D.format_value_error, v, e, rand(rng, 0:3); format = rand(rng, (:scientific, :decimal)))
end
for v in (3, -17, 2367), e in (0, 1, 23), s in 0:2, fmt in (:scientific, :decimal)
    check("format_value_error", B.format_value_error, D.format_value_error, v, e, s; format = fmt)
end
check("format_value_error", B.format_value_error, D.format_value_error, 1.0, 0.1, 1; format = :bogus)

# round_error: Float, Int, Complex; zero error of error; carries; equal orders
for _ in 1:20000
    e = rand(rng) < 0.3 ? (1 - 10.0^(-rand(rng, 1:4)) * rand(rng)) * 10.0^rand(rng, -6:4) : rand(rng) * 10.0^rand(rng, -7:4)
    ee = rand(rng) < 0.1 ? 0.0 : e * 10.0^(-rand(rng) * 4)
    check("round_error", B.round_error, D.round_error, e, ee)
end
for e in (1, 7, 23456, 99999), ee in (0, 0.5, 2345, 30000.0)
    check("round_error", B.round_error, D.round_error, e, ee)
end
for _ in 1:2000
    e = complex(rand(rng) * 10.0^rand(rng, -5:3), rand(rng) * 10.0^rand(rng, -5:3))
    check("round_error", B.round_error, D.round_error, e, e * 0.1 * rand(rng))
end

# iqr_fence_filter: NaN / Inf / missing, short vectors, zero IQR, k and min_n
for _ in 1:5000
    n = rand(rng, 0:40)
    v = Vector{Union{Missing,Float64}}(randn(rng, n) .* 10.0^rand(rng, -3:3))
    for i in 1:n
        r = rand(rng); r < 0.05 && (v[i] = NaN); 0.05 <= r < 0.08 && (v[i] = Inf); 0.08 <= r < 0.1 && (v[i] = missing)
        0.1 <= r < 0.15 && (v[i] = 1e6)
    end
    vv = rand(rng) < 0.5 ? collect(skipmissing(v)) : v
    check("iqr_fence_filter", B.iqr_fence_filter, D.iqr_fence_filter, vv; k = rand(rng, (0.5, 1.5, 3.0, 10.0, -1.0)), min_n = rand(rng, (1, 5, 8, 50)))
end
check("iqr_fence_filter", B.iqr_fence_filter, D.iqr_fence_filter, fill(2.0, 10))

# compute_cr_m2_covariance (3 arguments), including invalid inputs
for _ in 1:5000
    y = rand(rng) < 0.05 ? -rand(rng) : rand(rng) * 10.0^rand(rng, -4:2)
    e = rand(rng) < 0.05 ? -rand(rng) : (rand(rng) < 0.1 ? 0.0 : y * rand(rng) * 0.2)
    check("compute_cr_m2_covariance", B.compute_cr_m2_covariance, D.compute_cr_m2_covariance, y, e, rand(rng) * 1.2 - 0.1)
end

for k in sort(collect(keys(counts)))
    println(rpad(k, 26), counts[k], " inputs, ", count(startswith(k * " "), diffs), " differences")
end
foreach(println, first(diffs, 10))
isempty(diffs) || exit(1)
