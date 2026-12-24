using Test, ImportanceSamplers, PureRNGs

@testset "pilot mixture allocation" begin
    # One draw per stratum from equal-mass boxes of widths 1 and 2.
    # Target masses are 4 and 2. Centering the indicator gives equal
    # integrated absolute deviations on the two boxes.
    bank = ProposalBank([BoxUniform(0f0, 1f0), BoxUniform(3f0, 4f0),
        BoxUniform(1f0, 3f0)], Float32[1, 0, 4])
    pilot = WeightedSamples(Float32[0.5, 2], log.(Float32[8, 4]);
        logtargets=log.(Float32[4, 1]))
    fitted = fit_masses(pilot, bank)
    @test fitted.masses ≈ Float32[2, 0, 1] / 3
    @test fit_masses(pilot, bank; functional=x -> x > 1).masses ≈ Float32[0.5, 0, 0.5]
    @test fit_masses(pilot, bank; min_mass=0.4f0).masses ≈ Float32[0.6, 0, 0.4]
    @test bank.masses ≈ Float32[0.2, 0, 0.8]
    # A common target offset cannot erase the width of the second box.
    # A finite target at a zero-weight draw must not affect the offset.
    shifted = WeightedSamples(Float32[0.5, 2, 0.75], Float32[1e8, 1e8, -Inf];
        logtargets=Float32[1e8, 1e8, 2e8])
    expected = Float32[1, 0, sqrt(2)]
    @test fit_masses(shifted, bank).masses ≈ expected / sum(expected)
    # Even when one normalized weight underflows, its complement has
    # the same weighted residual. Keep the functional's own precision.
    for (T, gap) in ((Float32, 110), (Float64, 750))
        rare = WeightedSamples(pilot.samples, T[0, -gap]; logtargets=T[0, -gap - log(2)])
        @test fit_masses(rare, bank; functional=T[0, 1]).masses ≈ T[0.5, 0, 0.5]
    end
    @test fit_masses(pilot, bank; functional=x -> 1.0 + 1e-10 * x).masses ≈ [0.5, 0, 0.5]

    # An exactly centered draw must not attract mass even at very low proposal density.
    boxes = ProposalBank([BoxUniform(0f0, 1f0), BoxUniform(2f0, 1f24), BoxUniform(1f0, 2f0)])
    uniform = WeightedSamples(Float32[0.5, 2.5, 1.5], zeros(Float32, 3);
        logtargets=fill(-log(3f0), 3))
    centered = fit_masses(uniform, boxes; functional=Float32[-1e6, 0, 1e6], min_mass=1f-4)
    @test centered.masses ≈ Float32[0.49995, 0.0001, 0.49995]

    # The fitted mixture is proportional to the target on both pilot points,
    # minimizing the sum of squared targets divided by mixture densities.
    gaussians = ProposalBank([FactorGaussian([m], ones(1, 1)) for m in (-1.0, 1.0)],
        [1e-14, 1])
    target(x) = log(0.75exp(-abs2(x[1] + 1)/2) + 0.25exp(-abs2(x[1] - 1)/2)) - log(2pi)/2
    xs = [-1.0 1.0]
    logs = target.(eachcol(xs)) .+ 1000
    result = fit_masses(WeightedSamples(xs, logs; logtargets=logs), gaussians)
    @test result.masses ≈ [0.75, 0.25] atol=1e-7
    production = importance_sample(Threefry4x32(42), target,
        ImportanceSampling(result; nsamples=32, mis_scheme=RandomMixture()))
    @test maximum(abs, production.logweights) < 1e-6
end
