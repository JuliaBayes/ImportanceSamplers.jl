import Distributions
import DensityInterface
import LinearAlgebra: Symmetric, cholesky
import SpecialFunctions: erf
import Statistics: mean, var, cov

@testset "atomic mixture and truncated draws follow the scalar stream" begin
    left, right = Distributions.Normal(-1.0), Distributions.Normal(1.0)
    mix = Distributions.MixtureModel([left, right], [0.35, 0.65])
    marginal(x) = log(0.35 * Distributions.pdf(left, x) + 0.65 * Distributions.pdf(right, x))
    cut = Distributions.truncated(Distributions.Normal(), -1.0, 1.0)
    conditional(x) = -x^2 / 2 - log(sqrt(2π) * erf(1 / sqrt(2)))
    for (q, target) in ((mix, marginal), (cut, conditional))
        rng = Philox4x32(42, 17)
        sampler = prepare_sampler(rng, target, ImportanceSampling(q; nsamples=31))
        for _ in 1:2
            result = importance_sample!(sampler)
            expected = similar(result.samples)
            for i in eachindex(expected)
                expected[i], rng = rand_next(rng, q)
            end
            @test result.samples == expected
            @test current_rng(sampler) == rng
            @test maximum(abs, result.logweights) < 1e-13
        end
    end

    # Two mixture draws fit. A failed bulk reservation must retain both.
    r = Philox2x32(42)
    span = rngposition(last(rand_next(r, mix)))
    r = Philox2x32(42, 2^62 - 2span)
    sampler = prepare_sampler(r, marginal, ImportanceSampling(mix; nsamples=3))
    @test_throws SamplerExecutionError importance_sample!(sampler)
    @test current_rng(sampler) == last(rand_next(r, mix, 2))
end

@testset "narrow and remote truncations preserve absolute weights" begin
    lo, hi = 1.0, 1.0 + 1e-10
    q = Distributions.truncated(Distributions.Normal(), lo, hi)
    mass = Float64((erf(hi / sqrt(big(2))) - erf(lo / sqrt(big(2)))) / 2)
    target(x) = -x^2 / 2 - log(sqrt(2π) * mass)
    result = importance_sample(Philox4x32(42), target, ImportanceSampling(q; nsamples=32))
    @test maximum(abs, result.logweights) < 1e-13

    # Subtracting the distant mode rounds every point in this interval to the same value.
    left = Distributions.truncated(Distributions.Laplace(1e16, 1.0), 0.0, 1.0)
    result = importance_sample(Philox4x32(42), x -> x - log(expm1(1.0)),
        ImportanceSampling(left; nsamples=16))
    @test maximum(abs, result.logweights) < 1e-13

    # The relative error of the leading normal tail approximation is below 1e-18.
    far = Distributions.truncated(Distributions.Normal(-1e9, 1.0), 0.0, 1.0)
    result = importance_sample(Philox4x32(42), x -> log(1e9) - 1e9x - x^2 / 2,
        ImportanceSampling(far; nsamples=16))
    @test maximum(abs, result.logweights) < 1e-13

    # These endpoints have identical Float64 logarithms, but different densities.
    a, b = 1000.0, nextfloat(1000.0)
    μ, σ = log(a), 1e-16
    narrow = Distributions.truncated(Distributions.LogNormal(μ, σ), a, b)
    z(x) = (log(big(x)) - μ) / σ
    probability = (erf(z(b) / sqrt(big(2))) - erf(z(a) / sqrt(big(2)))) / 2
    reference(x) = Float64(-z(x)^2 / 2 - log(x * σ * sqrt(2π) * probability))
    result = importance_sample(Philox4x32(42), reference, ImportanceSampling(narrow; nsamples=16))
    @test maximum(abs, result.logweights) < 1e-13

    cuts = [Distributions.truncated(Distributions.Exponential(), a, a + 1) for a in (745.0, 1000.0)]
    # Translated intervals have identical conditional densities at their midpoints.
    pilot = WeightedSamples([745.5, 1000.5], zeros(2); logtargets=zeros(2))
    @test fit_masses(pilot, ProposalBank(cuts)).masses ≈ [0.5, 0.5]
    bank = ProposalBank([Distributions.MixtureModel(cuts, [0.2, 0.8]) for _ in 1:2])
    marginal(x) = -(x - (x <= 746 ? 745 : 1000)) - log(-2 * expm1(-1.0))
    sampler = prepare_sampler(Philox4x32(42), marginal, ImportanceSampling(bank; nsamples=32))
    reverse!(Distributions.probs(bank.proposals[2]))
    result = importance_sample!(sampler)
    @test Set(result.provenance.proposal_id) == Set((1, 2))
    @test maximum(abs, result.logweights) < 1e-13
end

@testset "native Gaussians convert to Distributions and prepare again" begin
    native = SphericalGaussian(1.0f0, 2.0f0)
    converted = Distributions.Normal(native)
    @test (mean(converted), var(converted)) === (1.0f0, 4.0f0)
    @test Distributions.logpdf(converted, 2.0f0) ≈ DensityInterface.logdensityof(native, 2.0f0)
    cases = (
        SphericalGaussian(Float32[1, -1], 2.0f0),
        DiagonalGaussian(Float32[1, -1], Float32[2, 3]),
        FactorGaussian(Float32[1, -1], Float32[2 0; 1 3]),
    )
    for proposal in cases
        distribution = Distributions.MvNormal(proposal)
        @test mean(distribution) == mean(proposal) && eltype(distribution) === Float32
        @test cov(distribution) ≈ cov(proposal)
        point = Float32[2, 1]
        @test Distributions.logpdf(distribution, point) ≈ DensityInterface.logdensityof(proposal, point)
        prepared = prepare_sampler(Threefry4x32(0x52), distribution,
            AMIS(distribution; rounds=1, round_size=16))
        snapshot = current_proposal(prepared)
        @test mean(snapshot) == mean(proposal) && cov(snapshot) ≈ cov(proposal)
        @test maximum(abs, importance_sample!(prepared).logweights) <= 32eps(Float32)
    end
    # This factor represents an SPD law whose rounded covariance loses definiteness.
    # Reusing the factor allows conversion without a failing covariance factorization.
    illconditioned = FactorGaussian(zeros(Float32, 2), Float32[1 0; 1 1e-4])
    distribution = Distributions.MvNormal(illconditioned)
    @test Distributions.logpdf(distribution, Float32[0, 1e-4]) ≈
          DensityInterface.logdensityof(illconditioned, Float32[0, 1e-4])
    roundtrip = current_proposal(prepare_sampler(Threefry4x32(0x53), distribution,
        AMIS(distribution; rounds=1, round_size=16)))
    @test proposal_scale_factor(roundtrip) == proposal_scale_factor(illconditioned)
    # Covariance-based ecosystem representations must not silently change the law.
    @test_throws ArgumentError Distributions.MvNormal(SphericalGaussian(zeros(Float32, 1), 1.0f-30))
    @test_throws ArgumentError Distributions.MvNormal(DiagonalGaussian(zeros(Float32, 1), Float32[1e30]))
end

@testset "Distributions normals configure adaptive sampling" begin
    for T in (Float32, Float64)
        proposal = Distributions.Normal(T(0.5), T(1.25))
        algorithm = AMIS(proposal; rounds=1, round_size=32)
        target(sample) = Distributions.logpdf(proposal, sample)

        result = importance_sample(Threefry4x32(0x4d91), target, algorithm)

        @test length(result) == 32
        @test all(isapprox(zero(T); atol=8eps(T)), result.logweights)
        bank_result = importance_sample(Threefry4x32(0x4d91), target,
            ImportanceSampling(ProposalBank([proposal, proposal]); nsamples=32))
        @test eltype(bank_result.logweights) === T
        @test maximum(abs, bank_result.logweights) <= 16eps(T)
    end

    for T in (Float32, Float64)
        location = T[0.5, -0.25]
        cases = (
            (
                proposal=Distributions.MvNormal(location, T(1.25)),
                native=SphericalGaussian(location, sqrt(T(1.25))),
            ),
            (
                proposal=Distributions.MvNormal(location, T[0.75, 1.5]),
                native=DiagonalGaussian(location, sqrt.(T[0.75, 1.5])),
            ),
            (
                proposal=Distributions.MvNormal(location, T[1.0 0.3; 0.3 2.0]),
                native=FactorGaussian(
                    location,
                    cholesky(Symmetric(T[1.0 0.3; 0.3 2.0])),
                ),
            ),
        )
        for case in cases
            proposal = case.proposal
            algorithm = AMIS(proposal; rounds=1, round_size=64)
            target = sample -> Distributions.logpdf(proposal, sample)

            result = importance_sample(Threefry4x32(0x74a3), target, algorithm)

            @test typeof(algorithm.proposal) === typeof(case.native)
            @test length(result) == 64
            @test all(isapprox(zero(T); atol=32eps(T)), result.logweights)
        end
    end
end

@testset "Distributions normal banks configure adaptive sampling" begin
    proposals = [
        Distributions.MvNormal([-1.0, 0.0], 1.5),
        Distributions.MvNormal([1.0, 0.0], 1.5),
    ]
    bank = ProposalBank(proposals, [1.0, 2.0])
    algorithm = DeterministicMixturePMC(bank; rounds=1, round_size=64)
    target(sample) = -sum(abs2, sample) / 2

    result = importance_sample(Threefry4x32(0x1c87), target, algorithm)

    @test length(result) == 64
    @test all(isfinite, result.logweights)
    @test Set(result.provenance.proposal_id) == Set((1, 2))
end

@testset "Distributions Student-t proposals use native storage" begin
    scalar_cases = (
        (
            source=Distributions.TDist(5.0f0),
            native=SphericalStudentT(5.0f0, 0.0f0, 1.0f0),
        ),
        (
            source=Distributions.Cauchy(1.5, 2.0),
            native=SphericalStudentT(1.0, 1.5, 2.0),
        ),
    )
    for (index, case) in enumerate(scalar_cases)
        algorithm = ImportanceSampling(case.source; nsamples=64)
        result = importance_sample(
            Threefry4x32(index),
            sample -> Distributions.logpdf(case.source, sample),
            algorithm;
            threaded=false,
        )
        @test typeof(algorithm.proposal) === typeof(case.native)
        @test maximum(abs, result.logweights) <= 64eps(eltype(result.logweights))
    end

    location = [0.5, -0.25]
    multivariate_cases = (
        (
            source=Distributions.IsoTDist(7.0, location, 1.25),
            native=SphericalStudentT(7.0, location, 1.25),
        ),
        (
            source=Distributions.DiagTDist(7.0, location, [0.75, 1.5]),
            native=DiagonalStudentT(7.0, location, [0.75, 1.5]),
        ),
        (
            source=Distributions.MvTDist(7.0, location, [1.0 0.3; 0.3 2.0]),
            native=FactorStudentT(
                7.0,
                location,
                cholesky(Symmetric([1.0 0.3; 0.3 2.0])),
            ),
        ),
    )
    for (index, case) in enumerate(multivariate_cases)
        algorithm = ImportanceSampling(case.source; nsamples=64)
        result = importance_sample(
            Threefry4x32(100 + index),
            sample -> Distributions.logpdf(case.source, sample),
            algorithm;
            threaded=false,
        )
        @test typeof(algorithm.proposal) === typeof(case.native)
        @test maximum(abs, result.logweights) <= 256eps()
    end
end

@testset "native Student-t density matches Distributions" begin
    for T in (Float32, Float64), dof in T.((0.5, 1, 8, 100, 1000)), dimension in (1, 8)
        location = zeros(T, dimension)
        sample = fill(T(0.75), dimension)
        source = Distributions.IsoTDist(Float64(dof), zeros(Float64, dimension), 1.0)
        native = SphericalStudentT(dof, location, one(T))
        tolerance = T === Float32 ? T(2e-5) : T(2e-12)
        @test DensityInterface.logdensityof(native, sample) ≈
              Distributions.logpdf(source, Float64.(sample)) rtol=tolerance atol=tolerance
    end
end
