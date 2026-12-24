using Test, ImportanceSamplers, Statistics, PureRNGs
import LinearAlgebra

@testset "Self-normalized functional proposal" begin
    for T in (Float32, Float64)
        x = T[0 2 4 NaN; 1 4 3 Inf]
        logs = log.(T[1, 2, 1, 0])
        pilot = WeightedSamples(x, logs)
        # A quarter of the pilot mass is in the event. The tilted masses
        # are 1:2:3 even if the offset hides the fractional mean.
        offset = inv(eps(T))
        f(v) = isfinite(v[1]) ? offset + (v[1] > 3) : error("zero-mass draw")
        fit = @inferred fit_proposal(pilot; functional=f, ridge=0, threaded=false)
        @test mean(fit.proposal) ≈ T[8/3, 3]
        @test cov(fit.proposal) ≈ T[20/9 2/3; 2/3 1]
        @test fit.diagnostics.fit_ess ≈ T(36/14)
        @test isequal(pilot.samples, x) && pilot.logweights == logs
        fresh = importance_sample(Threefry4x32(73), v -> -sum(abs2, v)/2,
            ImportanceSampling(fit.proposal; nsamples=32))
        @test eltype(fresh.samples) === T && all(isfinite, fresh.logweights)

        scalar = WeightedSamples(T[-1, 3], T[-60, 0])
        rare = fit_proposal(scalar; functional=T[-floatmax(T), floatmax(T)], ridge=0)
        @test mean(rare.proposal) ≈ one(T)
        @test var(rare.proposal) ≈ T(4)
        @test_throws ArgumentError fit_proposal(scalar; functional=x -> T(7))

        tiny = WeightedSamples(T[-1, 3], log.(T[floatmin(T)/4, 1]))
        adjacent = fit_proposal(tiny; functional=T[1, nextfloat(one(T))])
        @test mean(adjacent.proposal) ≈ one(T)

        plain = @inferred fit_proposal(WeightedSamples(T[offset, offset+1], zeros(T, 2)); ridge=0)
        @test var(plain.proposal) ≈ T(0.25)
    end
end

@testset "Two-point fits retain rare mass and wider functional precision" begin
    # For two distinct values the absolute centered terms carry equal mass,
    # even when one pilot probability rounds to zero.
    for (logs, f) in (([-110.0, 0.0], identity), ([-750.0, 0.0], identity),
                      (zeros(Float32, 2), Float32[0, nextfloat(0f0)]),
                      (zeros(Float32, 2), [1.0, 1 + 1e-8]))
        pilot = WeightedSamples(Float32[-1, 3], logs)
        fit = fit_proposal(pilot; functional=f, ridge=0)
        @test mean(fit.proposal) ≈ 1f0
        @test var(fit.proposal) ≈ 4f0
        @test fit.diagnostics.fit_ess ≈ 2f0
    end
    wide = WeightedSamples([-1e308, 1e308], [0.0, log(1e-310)])
    @test var(fit_proposal(wide; ridge=0).proposal) ≈ 4e306
    mixed = WeightedSamples([1e40, 0.0], Float32[-110, 0])
    @test var(fit_proposal(mixed; ridge=0).proposal) ≈ 1e80 * exp(-110)
    tiny = WeightedSamples(Float32[0, 1e24], Float32[0, -110])
    @test var(fit_proposal(tiny; ridge=0).proposal) ≈ Float32(1e48 * exp(-110))
end

@testset "Functional tilt retains products across scales" begin
    for (gap, f) in ((104, Float32[0, 1e-10, 1e38]), (200, Float32[0, 1e-30, 1e30]))
        pilot = WeightedSamples(Float32[0, 1, 2], Float32[0, 0, -gap])
        w = exp.(Float64.(pilot.logweights))
        tilted = w .* abs.(f .- sum(w .* f) / sum(w))
        fit = fit_proposal(pilot; functional=f)
        @test mean(fit.proposal) ≈ Float32(sum(tilted .* pilot.samples) / sum(tilted))
    end
end

@testset "Rank-one pilot fit retains the residual diagonal" begin
    A = [1 2 0; 3 0 0; -1 1 2]
    pilot = WeightedSamples(Float64.([A -A]), zeros(6))
    fit = fit_proposal(pilot; rank=1, ridge=1e-3)
    # The second row pivots first. The remaining off-diagonal drops out.
    @test cov(fit.proposal) ≈ [5 3 -1; 3 9 -3; -1 -3 6] / 3 + (20e-3/9) * LinearAlgebra.I
end
