include("compare.jl")
using LinearAlgebra, Printf, Statistics, TOML
const SC = SamplerComparison

function signal_background_accuracy(output)
    ispath(output) && error("Output already exists: $output")
    BLAS.set_num_threads(1)
    model = only(filter(m -> m.name == "signal-background", SC.models()))
    coordinate = 3
    seeds = 1001:1100
    nsamples = 2^18
    metadata = SC.metadata()
    delete!(metadata,"package_path")
    ref = SC.reference(model; seed=732_001)
    v, ref_se = ref["variance"][coordinate], ref["variance_mcse"][coordinate]
    @printf("Reference variance: %.4f ± %.4f MCSE\n", v, ref_se)
    println("| Method | Mean variance | Signed relative error ± SE | Median weight ESS |")
    println("|:--|--:|--:|--:|")
    results = Dict()
    for method in (:is, :amis)
        runs = map(seeds) do seed
            samples = SC.run_method(method,nothing,model,seed; nsamples).samples
            return (var(samples; corrected=false)[coordinate],
                inv(sum(abs2,SC.IS.normalized_weights(samples))))
        end
        variances, ess = first.(runs), last.(runs)
        avg = mean(variances)
        relative = avg/v-1
        # The reference and method runs use disjoint streams.
        se = hypot(std(variances)/sqrt(length(seeds))/v, avg*ref_se/v^2)
        results[string(method)] = Dict("variance"=>variances,"weight_ess"=>ess,
            "signed_relative_error"=>relative,"signed_relative_error_se"=>se)
        @printf("| %s | %.4f | %+.1f%% ± %.1f%% | %.0f |\n",
            uppercase(string(method)),avg,100relative,100se,median(ess))
    end
    record = Dict("reference"=>ref,"dimension"=>model.dimension,
        "observations"=>model.observations,"accuracy"=>results)
    report = Dict("metadata"=>metadata,"coordinate"=>coordinate,
        "seeds"=>collect(seeds),"nsamples"=>nsamples,"models"=>Dict(model.name=>record))
    open(io -> TOML.print(io,report; sorted=true),output,"w")
    return report
end

if abspath(PROGRAM_FILE) == @__FILE__
    signal_background_accuracy(only(ARGS))
end
