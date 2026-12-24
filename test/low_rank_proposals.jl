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
