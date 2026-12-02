module BSAHelper

include("gp_collapse.jl")
include("bsa_core.jl")
include("bsa_bootstrap.jl")

using .GPCollapse: CollapseDataset, CollapseStart, CollapseFit, GP_CORRECTIONS,
    scaling_form, collapse_param_names, collapse_start, collapse_nll,
    fit_collapse, evaluate_collapse, n_free, collapse_parameters, collapse_chi2,
    point_predictions, scaling_curve

using .BSACore: BSAConfig, BSAParameters, run_bsa_analysis, parse_bsa_output,
    get_point_predictions, has_point_predictions, extract_parameter_dict, extract_physical_params, print_summary, resolve_bsa_binary,
    chi2_interp, chi2red_interp,
    run_bsa_fit, fit_bsa_collapse, bsa_collapse_start, collapse_bsa_output,
    write_bsa_input, read_bsa_input, write_bsa_output

using .BSABootstrap: BSAProblem, BootstrapConfig, BootstrapResult,
    bootstrap_bsa_analysis, save_bootstrap_summary, success_rate,
    prepare_bootstrap_plot_data, extract_and_format_physical_params,
    chi2red_m2R

export BSAConfig, BSAParameters, BSAProblem, BootstrapConfig, BootstrapResult
export run_bsa_analysis, parse_bsa_output, get_point_predictions, has_point_predictions, extract_parameter_dict, extract_physical_params, print_summary
export bootstrap_bsa_analysis, save_bootstrap_summary, success_rate
export prepare_bootstrap_plot_data, extract_and_format_physical_params
export resolve_bsa_binary
export chi2_interp, chi2red_interp, chi2red_m2R

# Pure-Julia GP collapse (backend=:julia) and backend-agnostic fitting
export CollapseDataset, CollapseStart, CollapseFit, GP_CORRECTIONS
export scaling_form, collapse_param_names, collapse_start, collapse_nll
export fit_collapse, evaluate_collapse, n_free, collapse_parameters, collapse_chi2
export point_predictions, scaling_curve
export run_bsa_fit, fit_bsa_collapse, bsa_collapse_start, collapse_bsa_output
export write_bsa_input, read_bsa_input, write_bsa_output

# Optional plotting module (implemented via package extensions to avoid hard deps on PyPlot)
include("bsa_plotting.jl")

end
