import DensityInterface: logdensityof
import MLDataDevices

@testset "conditional proposal: Gaussian noise and continued stream" begin
    globals = SphericalGaussian(0f0, 1f0)
    q = ConditionalProposal(globals, 1, (x, j) -> (2x[1], 0.5f0 + abs(x[1])))
    rng = Threefry4x32(73)
    x, after_x = rand_next(rng, globals)
    y, after_y = rand_next(after_x, SphericalGaussian(2x, 0.5f0 + abs(x)))
    @test rand_next(rng, q) == ([x, y], after_y)
    function joint(z)
        scale = 0.5f0 + abs(z[1])
        return -log(2f0 * Float32(pi)) - log(scale) -
               (z[1]^2 + ((z[2] - 2z[1]) / scale)^2) / 2
    end
    prepared = prepare_sampler(rng, joint, ImportanceSampling(q; nsamples=64))
    @test_throws ArgumentError MLDataDevices.cpu_device(Float64)(prepared)
    result = importance_sample!(MLDataDevices.cpu_device(Float32)(prepared))
    @test eltype(result.samples) === eltype(result.logweights) === Float32
    @test maximum(abs, result.logweights) <= 16eps(Float32)
end

@testset "large conditional blocks retain Float32 density accuracy" begin
    q = ConditionalProposal(SphericalGaussian(0f0, 1f0), 32_768, (x, j) -> (0f0, 1f0))
    joint(z) = -(length(z) * log(2pi) + sum(v -> Float64(v)^2, z)) / 2
    point = zeros(Float32, 32_769)
    @test logdensityof(q, point) ≈ joint(point) rtol=2eps(Float32)
    point[2] = floatmax(Float32)
    @test logdensityof(q, point) == -Inf32
    result = importance_sample(Threefry4x32(73), z -> 0f0, ImportanceSampling(q; nsamples=4))
    @test result.logweights ≈ -joint.(eachcol(result.samples)) rtol=2eps(Float32)
end

@testset "invalid conditional scale stops the draw before target evaluation" begin
    q = ConditionalProposal(SphericalGaussian([0.0], 1.0), 2, (x, j) -> (x[1], 2 - j))
    calls = Ref(0)
    target(z) = (calls[] += 1; -sum(abs2, z))
    @test_throws DomainError rand_next(Threefry4x32(75), q)
    @test_throws SamplerExecutionError importance_sample(
        Threefry4x32(75), target, ImportanceSampling(q; nsamples=1))
    @test iszero(calls[])
end

@testset "independent conditional t draws and normalized joint density" begin
    globals = FactorStudentT(4.0, zeros(2), [1.0 0.0; 0.5 2.0])
    q = ConditionalProposal(globals, 2, (x, j) -> (x[1] + j*x[2], j + abs(x[1])); dof=2.0)
    residual(z, j) = (z[2+j] - z[1] - j*z[2]) / (j + abs(z[1]))
    function joint(z)
        r2 = z[1]^2 + ((z[2] - 0.5z[1]) / 2)^2
        value = -log(4pi) - 3log1p(r2 / 4)
        for j in 1:2
            value -= log(j + abs(z[1])) + 1.5log(2 + residual(z, j)^2)
        end
        return value
    end
    z = [1.0, -2.0, 3.0, -4.0]
    @test logdensityof(q, z) ≈ joint(z)
    result = importance_sample(Threefry4x32(74), joint, ImportanceSampling(q; nsamples=8192))
    @test maximum(abs, result.logweights) <= 128eps(Float64)
    # Each |t₂| exceeds sqrt(2/3) with probability 1/2. Test independence within six SEs.
    both = count(eachcol(result.samples)) do sample
        min(abs(residual(sample, 1)), abs(residual(sample, 2))) > sqrt(2/3)
    end
    @test abs(both / length(result) - 0.25) < 6sqrt(0.25 * 0.75 / length(result))
end

@testset "Conditional MIS evaluates every joint density at the same globals" begin
    parameters(x, j) = (x[1] + j * x[2], 1 + abs(x[1]))
    q(a) = ConditionalProposal(FactorStudentT(4 + a, [a, -a], [1.0 0.0; 0.5 2.0]),
                               2, parameters; dof=3 + a)
    bank = ProposalBank([q(-1.0), q(1.0)], [0.25, 0.75])
    method = ImportanceSampling(bank; nsamples=64)
    run = prepare_sampler(Philox4x32(5), z -> 0.0, method)
    @test_throws ArgumentError MLDataDevices.cpu_device(Float32)(run)
    result = importance_sample!(run)
    density(z) = sum(m * exp(logdensityof(p, z)) for (m, p) in zip(bank.masses, bank.proposals))
    @test result.logweights ≈ [-log(density(z)) for z in eachcol(result.samples)]
end
