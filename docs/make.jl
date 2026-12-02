import Pkg

# Activate the docs environment (isolated from global)
Pkg.activate(@__DIR__)

try
    # Ensure docs environment uses the local, unregistered package
    Pkg.develop(path=joinpath(@__DIR__, ".."))
    Pkg.instantiate()
catch e
    @warn "Docs environment setup (Pkg.develop/instantiate) failed" e
end

using Documenter
using BSAHelper

DocMeta.setdocmeta!(BSAHelper, :DocTestSetup, :(using BSAHelper); recursive=true)

makedocs(;
    modules=[BSAHelper],
    authors="ssqc and contributors",
    sitename="BSAHelper.jl",
    format=Documenter.HTML(;
        canonical="https://wangfh5.github.io/BSAHelper",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "概览" => "index.md",
        "模块零：gp_collapse.jl" => "gp_collapse.md",
        "模块一：bsa_core.jl" => "bsa_core.md",
        "模块二：bsa_bootstrap.jl" => "bsa_bootstrap.md",
        "模块二(b)：window_joint.jl" => "window_joint.md",
        "模块二(c)：bootstrap_stats.jl" => "bootstrap_stats.md",
        "模块三：bsa_plotting.jl" => "bsa_plotting.md",
        "API Reference" => "api.md",
    ],
    checkdocs=:none,
)

deploydocs(;
    repo="github.com/wangfh5/BSAHelper",
    devbranch="main",
)

# Optional: Start local preview server
# Usage: DOCS_PREVIEW=true julia docs/make.jl
if get(ENV, "DOCS_PREVIEW", "false") == "true"
    build_dir = joinpath(@__DIR__, "build")
    port = parse(Int, get(ENV, "DOCS_PORT", "8275"))

    println("\n" * "="^60)
    println("Starting local documentation preview server...")
    println("URL: http://localhost:$(port)")
    println("Stop: Press Ctrl+C")
    println("="^60 * "\n")

    cd(build_dir) do
        run(`python3 -m http.server $(port)`)
    end
end
