module BSAHelper

include("gp_collapse.jl")
include("bootstrap_stats.jl")
include("bsa_core.jl")
include("stat_utils.jl")
include("bsa_bootstrap.jl")
include("window_joint.jl")

using .GPCollapse: CollapseDataset, CollapseStart, CollapseFit, GP_CORRECTIONS,
    scaling_form, collapse_param_names, collapse_start, collapse_nll,
    fit_collapse, evaluate_collapse, n_free, collapse_parameters, collapse_chi2,
    point_predictions, scaling_curve

using .BSACore: BSAConfig, BSAParameters, run_bsa_analysis, parse_bsa_output,
    get_point_predictions, has_point_predictions, extract_parameter_dict, extract_physical_params, print_summary, resolve_bsa_binary,
    effective_chi2, effective_chi2red, chi2_interp, chi2red_interp,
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
export effective_chi2, effective_chi2red, chi2red_m2R
export chi2_interp, chi2red_interp  # deprecated aliases

# Pure-Julia GP collapse (backend=:julia) and backend-agnostic fitting
export CollapseDataset, CollapseStart, CollapseFit, GP_CORRECTIONS
export scaling_form, collapse_param_names, collapse_start, collapse_nll
export fit_collapse, evaluate_collapse, n_free, collapse_parameters, collapse_chi2
export point_predictions, scaling_curve
export run_bsa_fit, fit_bsa_collapse, bsa_collapse_start, collapse_bsa_output
export write_bsa_input, read_bsa_input, write_bsa_output

# Window-joint bootstrap of sliding-window collapses
using .WindowJoint: FitWindow, sliding_windows, replicate_rng,
    CollapseFitSpec, jitter_start, fit_windows, run_param_names,
    WindowJointRun, n_replicates, window_samples, save_run, load_run, merge_runs,
    window_joint_bootstrap, window_estimates, window_covariance, window_gls,
    reconstruct_collapse, save_reconstruction, load_reconstruction
export FitWindow, sliding_windows, replicate_rng
export CollapseFitSpec, jitter_start, fit_windows, run_param_names
export WindowJointRun, n_replicates, window_samples, save_run, load_run, merge_runs
export window_joint_bootstrap, window_estimates, window_covariance, window_gls
export reconstruct_collapse, save_reconstruction, load_reconstruction

# Bootstrap statistics: correlated resampling, delta method, frozen-precision GLS
using .BootstrapStats: covariance_factor, CorrelatedGaussian, draw_correlated,
    delta_gradient, delta_covariance, precision_matrix, gls_line, gls_line_bootstrap
export covariance_factor, CorrelatedGaussian, draw_correlated
export delta_gradient, delta_covariance, precision_matrix, gls_line, gls_line_bootstrap

# Optional plotting module (implemented via package extensions to avoid hard deps on PyPlot)
include("bsa_plotting.jl")

end
