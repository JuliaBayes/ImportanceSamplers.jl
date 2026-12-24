using ImportanceSamplers, PureRNGs, Statistics, LinearAlgebra, Test
import ADTypes, ForwardDiff

@testset "Projection and failure probability" begin
    g(u, p) = p.threshold - dot(p.axis, u)
    gradient!(out, u, p) = (out .= .-p.axis)
    p = (; threshold=5.0, axis=[0.6, 0.8])
    # A point on the plane need not minimize distance to the origin.
    fit = fit_design_point(g, p, [-1.0, 7.0]; grad=gradient!)
    @test mean(fit.proposal) ≈ [3.0, 4.0]
    @test fit.diagnostics.iterations == 1
    logfailure(u) = g(u, p) <= 0 ? -log(2π) - sum(abs2, u) / 2 : -Inf
    result = importance_sample(Threefry4x32(42), logfailure,
        ImportanceSampling(fit.proposal; nsamples=10_000))
    se = std(exp.(result.logweights)) / sqrt(length(result))
    @test abs(exp(lognormalizer(result)) - 2.866515718791939e-7) < 5se

    # At g(0) = 0 the residual tolerance scales with the gradient norm.
    near = fit_design_point(u -> 2u[1], [7e-5]; grad=u -> [2.0], tol=1e-4)
    @test near.diagnostics.iterations == 0
end

@testset "Curved failure surface" begin
    g(u, c) = c * (4 - u[1] + u[2]^2)
    fit = fit_design_point(g, 1f-6, Float32[0, 1]; adtype=ADTypes.AutoForwardDiff())
    @test mean(fit.proposal) ≈ Float32[4, 0]
    @test fit.diagnostics.backtracks > 0
    # A large derivative at the origin makes the first tangent step tiny.
    steep(u) = 4.5 - u[1] - 0.5tanh(1e9u[1])
    shifted = fit_design_point(steep, [0.0]; adtype=ADTypes.AutoForwardDiff())
    @test only(mean(shifted.proposal)) ≈ 4.0
    # The first projection needs a multiplier below eps(Float32).
    flat = fit_design_point(u -> 25f0 - u[1]^2, Float32[1f-20]; grad=u -> -2u)
    @test only(mean(flat.proposal)) ≈ 5f0
end

@testset "Two-sided failure uses a mixture denominator" begin
    g(u) = 9 - u[1]^2
    bank = fit_design_point(g, [[-1.0], [1.0]]; grad=u -> -2u).proposal
    @test only.(mean.(bank.proposals)) ≈ [-3.0, 3.0]
    logfailure(u) = g(u) <= 0 ? -log(2π)/2 - u[1]^2/2 : -Inf
    samples = importance_sample(Threefry4x32(14), logfailure,
        ImportanceSampling(bank; nsamples=128, mis_scheme=StratifiedMixture()))
    x = vec(samples.samples)
    # Equal masses and opposite means give q(x) / φ(x) = exp(-a²/2) cosh(ax).
    a = only(mean(last(bank.proposals)))
    @test exp.(samples.logweights) ≈ ifelse.(abs.(x) .>= 3, exp(a^2/2) ./ cosh.(a .* x), 0.0)
end
