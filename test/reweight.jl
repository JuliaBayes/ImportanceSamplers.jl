using Test, ImportanceSamplers, PureRNGs, Statistics

@testset "Reweighting preserves the sampling law and coordinate map" begin
    target(x) = -x.scale
    retain(x) = (target(x), 2x.scale, log(2f0))
    result = importance_sample(
        Threefry4x32(911),
        LogTarget(target; retain=RetainCoordinates(retain, 0f0)),
        ImportanceSampling(SphericalGaussian(zeros(Float32, 1), 1f0); nsamples=32);
        transform=(scale=1 => PositiveTransform(),),
    )
    ratio(x, rate) = log(rate) - (rate - 1) * x.scale
    changed = @inferred reweight(result, ratio, 2f0)
    x = result.samples.scale
    z = log.(x)
    expected = log(2f0) .- 2x .+ z
    @test changed.samples === result.samples
    @test changed.retained === result.retained
    @test changed.logtargets ≈ expected
    @test changed.logweights ≈ expected .+ (z.^2 .+ log(2f0 * π)) ./ 2
    @test changed.diagnostics.method == result.diagnostics.method
    @test result.logtargets ≈ z .- x
end

@testset "Reweighting raw mass across targets" begin
    result = WeightedSamples(
        [-1.0, 1.0, 2.0], [-Inf, 1000.0, 0.0];
        provenance=(round=[1, 1, 2],), diagnostics=(method=:amis, round_ess=[1.0, 1.0]),
    )
    ratios = [0.0 0.0; -1000.0 -Inf; log(3.0) -Inf]
    changed, empty = map(r -> reweight(result, r), eachcol(ratios))
    @test changed.provenance === result.provenance
    @test !hasproperty(changed.diagnostics, :round_ess)
    @test changed.logtargets === nothing
    @test mean(changed) ≈ 7 / 4
    @test lognormalizer(changed) ≈ log(4 / 3)
    @test lognormalizer(empty) == -Inf
    @test reweight(result, log).logweights == [-Inf, 1000.0, log(2.0)]
    @test result.logweights == [-Inf, 1000.0, 0.0]
end

@testset "Zero weight can have finite target density" begin
    result = WeightedSamples([-1.0, 2.0, 3.0], [-Inf, -Inf, 0.0]; logtargets=[-Inf, 0.0, 0.0])
    changed = reweight(result, log)
    @test changed.logtargets == [-Inf, log(2.0), log(3.0)]
    @test changed.logweights == [-Inf, -Inf, log(3.0)]
end

@testset "Log shifts across precisions" begin
    counts = WeightedSamples([0.0, 1.0], fill(-2.0^60, 2); logtargets=fill(-2f0^60, 2))
    changed = reweight(counts, [2^60, 2^60+1])
    @test changed.logweights == changed.logtargets == [0, 1]

    result = WeightedSamples([0.0, 1.0], Float16[0, 1]; logtargets=Float16[0, 1])
    shifted = reweight(result, Float16[2048, 2048])
    @test mean(shifted) == mean(result)
    @test shifted.logtargets == [2048, 2049]

    low = WeightedSamples([1.0], Float16[-40000]; logtargets=Float16[-40000])
    changed = reweight(low, Float16[-40000])
    @test changed.logweights == changed.logtargets == [-80000]
end
