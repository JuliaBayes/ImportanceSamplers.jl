using Test
using ImportanceSamplers
using PureRNGs

include("support/proposals.jl")
include("support/dm_pmc.jl")

test_files = if isempty(ARGS)
    [
        "algorithm",
        "purerngs",
        "purerngs_adaptive",
        "purerngs_transitions",
        "static_mis",
        "fit_masses",
        "static_mis_kernel",
        "adaptive_schedule",
        "log_mixture_accumulator",
        "amis",
        "amis_kernel",
        "npmc",
        "dm_pmc",
        "dm_pmc_kernel",
        "apis",
        "lais",
        "hamiltonian",
        "lower_widths",
        "cais",
        "first_order_gramis",
        "first_order_gramis_kernel",
        "device_api",
        "target_derivatives",
        "batched_gradients",
        "plain_is",
        "batched_targets",
        "retarget",
        "threading",
        "results",
        "saved_logtargets",
        "retained_coordinates",
        "reweight",
        "psis",
        "design_point",
        "cross_entropy",
        "fitted_proposal",
        "fitted_mixture",
        "fitted_transport",
        "control_variates",
        "resampling",
        "device_results",
        "failures",
        "kernel_execution",
        "native_proposals",
        "conditional_proposals",
        "low_rank_proposals",
        "proposal_statistics",
        "independent_proposals",
        "laplace_proposals",
        "independent_adaptation",
        "laplace_population",
        "gamma_population",
        "transforms",
        "product_proposal",
        "distributions_ext",
        "support_table",
    ]
else
    ARGS
end
for test_file in test_files
    include("$(test_file).jl")
end
