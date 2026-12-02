# Deterministic synthetic FSS data shared by the GP collapse tests.
using Random

"""
Synthetic `y = L^{c2} F((x - Tc) L^{c1}) (1 + b L^{-ω})` data with relative noise `noise`.
`crossing=true` gives a dimensionless crossing observable (c2 = 0).
"""
function synthetic_dataset(rng; Tc = 3.75, c1 = 1.0, c2 = -0.5, b = 0.3, omega = 1.0,
                           noise = 0.01, sizes = (8, 12, 16, 24), xs = range(3.5, 4.0; length = 9))
    L, x, y, dy = Float64[], Float64[], Float64[], Float64[]
    for Ls in sizes, U in xs
        v = Ls^c2 * (1.2 + tanh((U - Tc) * Ls^c1)) * (1 + b * Ls^(-omega))
        push!(L, Ls); push!(x, U); push!(y, v * (1 + noise * randn(rng))); push!(dy, abs(v) * noise)
    end
    return CollapseDataset(L, x, y, dy)
end

"""Two-step `Y(R)` data: x is a crossing ratio R(U, L), y ∝ L^{c2} g(R)."""
function synthetic_YR_dataset(rng; c2 = -0.6, noise = 0.01)
    L, x, y, dy = Float64[], Float64[], Float64[], Float64[]
    for Ls in (8, 12, 16, 24), U in range(3.5, 4.0; length = 9)
        R = 0.5 + 0.4 * tanh((U - 3.75) * Ls)
        v = Ls^c2 * (0.3 + R^2)
        push!(L, Ls); push!(x, R * (1 + 0.002 * randn(rng))); push!(y, v * (1 + noise * randn(rng))); push!(dy, abs(v) * noise)
    end
    return CollapseDataset(L, x, y, dy)
end

"""Path of the `new_bfss-rs` binary for parity tests, or `nothing`."""
function find_bsa_binary()
    cands = [get(ENV, "BSA_BIN", ""),
             something(Sys.which("new_bfss-rs"), ""),
             normpath(joinpath(@__DIR__, "..", "..", "BSA", "target", "release", "new_bfss-rs"))]
    i = findfirst(p -> !isempty(p) && isfile(p), cands)
    return i === nothing ? nothing : cands[i]
end
