using Test, ImportanceSamplers, Statistics, PureRNGs

@testset "Split, merge and defend a bimodal pilot" begin
    x = collect(range(-1, 1; length=128))
    logw = -4 .* abs2.(x)
    pilot = WeightedSamples([x .- 5; x .+ 5; NaN], [logw .+ log(3.0); logw; -Inf])
    fit = @inferred fit_mixture(pilot; max_components=5, defensive_mass=0.1, dof=3, ridge=0)
    bank = fit.bank
    @test fit.diagnostics.merges > 0
    @test mean.(bank.proposals) ≈ [-5.0, 5.0, -2.5]
    @test bank.masses ≈ [0.675, 0.225, 0.1]
    v = sum(exp.(logw) .* x.^2) / sum(exp, logw)
    @test var.(bank.proposals) ≈ [v, v, 4(v + 18.75)]

    # A t₃ of variance v has scale sqrt(v/3). Include the broad component
    # in the target to verify the production denominator independently.
    density(z, m, v) = 2 / (π * sqrt(v)) / (1 + (z - m)^2 / v)^2
    joint(z) = log(0.675density(z, -5, v) + 0.225density(z, 5, v) +
                   0.1density(z, -2.5, 4(v + 18.75)))
    result = importance_sample(Philox4x32(42), joint,
        ImportanceSampling(bank; nsamples=256, mis_scheme=RandomMixture()))
    @test maximum(abs, result.logweights) < 1e-12
end

@testset "Mixture precision and degenerate pilots" begin
    constant = WeightedSamples(zeros(Float32, 2, 4), zeros(Float32, 4))
    bank = (@inferred fit_mixture(constant; max_components=2)).bank
    @test cov(last(bank.proposals)) ≈ 4cov(first(bank.proposals))

    rare = WeightedSamples(Float32[0, 1f24], [0.0, -110.0])
    fit = fit_mixture(rare; max_components=2, defensive_mass=0)
    @test minimum(fit.bank.masses) ≈ exp(-110.0)

    offset = 2f0^24
    shifted = WeightedSamples(Float32[offset, offset + 2], Float32[0, log(3)])
    fit = fit_mixture(shifted; max_components=2, defensive_mass=0)
    @test fit.bank.masses ≈ Float32[0.25, 0.75]
end
