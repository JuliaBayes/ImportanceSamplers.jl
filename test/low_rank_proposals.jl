import DensityInterface, LinearAlgebra, Statistics

@testset "low-rank proposals" begin
    rng = Threefry4x32(45)
    μ = [1.0, -0.5, 0.3, 0.0]
    σ = [0.2, 1.0, 0.5, 2.0]
    U = [1.0 0.0; 0.3 0.7; 0.0 -0.2; -1.0 0.5]
    S = LinearAlgebra.Diagonal(σ .^ 2) + U * U'
    L = LinearAlgebra.cholesky(S).L
    constant = -2log(2π) - sum(log, LinearAlgebra.diag(L))
    target(x) = -sum(abs2, x) / 2
    for (q, ν) in ((LowRankGaussian(μ, σ, U), Inf), (LowRankStudentT(5.0, μ, σ, U), 5.0))
        function dense(x)
            radius = sum(abs2, L \ (x - μ))
            return isinf(ν) ? constant - radius / 2 :
                constant + log1p(2 / ν) - (ν + 4) / 2 * log1p(radius / ν)
        end
        x, _ = rand_next(rng, q)
        @test DensityInterface.logdensityof(q, x) ≈ dense(x)
        @test Statistics.cov(q) ≈ (isinf(ν) ? S : 5 / 3 * S)
        result = importance_sample(rng, target, ImportanceSampling(q; nsamples=64))
        @test result.logweights ≈ [target(x) - dense(x) for x in eachcol(result.samples)]
    end

    # Reconstruct the shared Cauchy radius and both independent normal blocks.
    t = LowRankStudentT(1.0, μ, σ, U)
    z, state = randn_next(rng, Float64, 6)
    radial, state = randn_next(state, Float64)
    x, next = rand_next(rng, t)
    @test x ≈ μ + (σ .* z[1:4] + U * z[5:6]) / abs(radial)
    @test next == state
    normals, _ = randn_next(rng, Float64, 7, 8)
    sample = importance_sample(rng, target, ImportanceSampling(t; nsamples=8))
    expected = σ .* normals[1:4, :] + U * normals[5:6, :]
    @test sample.samples ≈ μ .+ expected ./ abs.(normals[7:7, :])

    # The leading direction overwhelms the diagonal in Float32 normal equations.
    q = LowRankGaussian(zeros(Float32, 2), ones(Float32, 2), fill(1f6, 2, 1))
    at(x) = DensityInterface.logdensityof(q, fill(x, 2))
    @test at(0f0) - at(1f6) ≈ 0.5f0

    # Two equal columns double the shared variance, not the diagonal noise.
    redundant = LowRankGaussian(zeros(Float32, 2), ones(Float32, 2), fill(1f7, 2, 2))
    peak = DensityInterface.logdensityof(redundant, zeros(Float32, 2))
    @test peak - DensityInterface.logdensityof(redundant, fill(1f7, 2)) ≈ 0.25f0
    # A one-ulp perturbation restores a second direction. For a 2×2 U,
    # det(I + U*U') = 1 + sum(abs2, U) + det(U)^2.
    s = 1f8
    U = Float32[s s; s nextfloat(s)]
    near = LowRankGaussian(zeros(Float32, 2), ones(Float32, 2), U)
    logdet = log1p(sum(abs2, Float64.(U)) + (Float64(s) * eps(s))^2)
    @test DensityInterface.logdensityof(near, zeros(Float32, 2)) ≈ Float32(-log(2π) - logdet / 2)

    # Each small term is below one ulp of the leading square, but their sum matters.
    x = fill(0.0625f0, 32768)
    x[1] = 256f0
    isotropic = LowRankGaussian(zero(x), ones(Float32, length(x)), zeros(Float32, length(x), 0))
    expected = Float32(-(length(x) * log(2π) + sum(abs2, Float64.(x))) / 2)
    @test DensityInterface.logdensityof(isotropic, x) ≈ expected atol=2eps(expected)

    # Split the radius along and perpendicular to the shared direction.
    d = 1024
    shared = LowRankGaussian(zeros(Float32, d), ones(Float32, d), fill(1f6, d, 1))
    point = fill(nextfloat(1f6), d)
    point[1] = 1f6
    center = Statistics.mean(Float64.(point))
    eigenvalue = 1 + d * 1e12
    radius = sum(abs2, point .- center) + d * center^2 / eigenvalue
    reference = -(d * log(2π) + log(eigenvalue) + radius) / 2
    for x in (point, reverse(point))
        @test DensityInterface.logdensityof(shared, x) ≈ reference atol=2eps(Float32(reference))
    end

    @test_throws ArgumentError LowRankGaussian(
        zeros(Float32, 2), fill(1f-30, 2), fill(1f20, 2, 1))

    # A finite Student-t log density even when the innovation overflows.
    tail = LowRankStudentT(1f0, zeros(Float32, 2), fill(1f-20, 2), zeros(Float32, 2, 0))
    xlarge = fill(1f30, 2)
    @test DensityInterface.logdensityof(tail, xlarge) ≈
        Float32(-log(2π) - 2log(1e-20) - 1.5log1p(2e100))
end

import MLDataDevices

@testset "Low-rank mixtures use the marginal density across ranks" begin
    q(r) = LowRankStudentT(4.0 + r, fill(Float64(r), 3), ones(3), fill(0.2, 3, r))
    bank = ProposalBank([q(0), q(2)], [0.3, 0.7])
    method = ImportanceSampling(bank; nsamples=64, mis_scheme=RandomMixture())
    result = importance_sample(Philox4x32(5), x -> 0.0, method)
    density(x) = sum(m * exp(DensityInterface.logdensityof(p, x))
                     for (m, p) in zip(bank.masses, bank.proposals))
    @test result.logweights ≈ [-log(density(x)) for x in eachcol(result.samples)]
end

# A rank-one update in two dimensions recovers the dense covariance plus the ridge.
function check_low_rank_rounds(A, T, move)
    q = LowRankStudentT(T(5), T[1, 2], ones(T, 2), reshape(T[0.4, -0.5], 2, 1))
    target(x) = -sum(abs2, x) / 2
    method = A(q; rounds=2, round_size=[37, 29])
    sampler = move(prepare_sampler(Philox4x32(5), target, method))
    result = importance_sample!(sampler)
    samples = Array(result.samples)
    density(p, x) = exp(DensityInterface.logdensityof(p, x))
    function moments(x, weights, previous)
        if A === NPMC
            weights = min.(weights, sort(weights; rev=true)[isqrt(length(weights))])
        end
        w = weights / sum(weights)
        μ = x * w
        z = x .- μ
        ridge = sqrt(eps(T)) * LinearAlgebra.tr(previous) / 2
        return μ, (z .* w') * z' + ridge * LinearAlgebra.I
    end
    xs = eachcol(samples)
    first_weights = [exp(target(x)) / density(q, x) for x in xs[1:37]]
    μ, C = moments(samples[:, 1:37], first_weights, Statistics.cov(q))
    next = FactorStudentT(T(5), μ, Matrix(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(C * T(0.6))).L))
    reference = map(eachindex(xs)) do i
        p, r = density(q, xs[i]), density(next, xs[i])
        denominator = A === AMIS ? (37p + 29r) / 66 : (i <= 37 ? p : r)
        target(xs[i]) - log(denominator)
    end
    @test Array(result.logweights) ≈ reference
    indices = A === AMIS ? (1:66) : (38:66)
    μ, C = moments(samples[:, indices], exp.(reference[indices]), C)
    fit = current_proposal(MLDataDevices.cpu_device(), sampler)
    @test Statistics.mean(fit) ≈ μ
    @test Statistics.cov(fit) ≈ C
end

@testset "Low-rank moment adaptation" begin
    for A in (AMIS, NPMC)
        check_low_rank_rounds(A, Float64, identity)
    end
    # Finite mean variance despite overflow of the unscaled Float32 trace.
    σ = fill(1.5f19, 2)
    q = LowRankGaussian(zeros(Float32, 2), σ, zeros(Float32, 2, 0))
    p = prepare_sampler(Philox4x32(5), x -> 0f0, AMIS(q; rounds=1, round_size=1))
    importance_sample!(p)
    @test Statistics.std(current_proposal(p)) ≈ sqrt(sqrt(eps(Float32))) * σ
end
