using ImportanceSamplers, PureRNGs, Statistics, Test

@testset "Cross-entropy levels and likelihood ratios" begin
    rng = Threefry4x32(14)
    fit = fit_cross_entropy(rng, u -> 2 - u[1], [0.0]; nsamples=128, elite_fraction=1/8)

    # Replay the pilot independently: first take the top 16, then all failures.
    x, continued = randn_next(rng, Float64, 128)
    elite = sort(x; rev=true)[1:16]
    z, continued = randn_next(continued, Float64, 128)
    y = mean(elite) .+ z
    failed = y .>= 2
    ratios = exp.((z[failed].^2 .- y[failed].^2) ./ 2)
    @test fit.diagnostics.thresholds ≈ [2 - last(elite), 0.0]
    @test fit.diagnostics.elite_count == count(failed) > 16
    @test fit.diagnostics.ess ≈ sum(ratios)^2 / sum(abs2, ratios)
    @test only(mean(fit.proposal)) ≈ sum(y[failed] .* ratios) / sum(ratios)
    @test fit.rng == continued

    top = sort(first(randn_next(rng, Float32, 10)); rev=true)
    boundary = (top[1] + top[2]) / 2
    single = fit_cross_entropy(rng, u -> boundary - u[1], [0f0];
        nsamples=10, elite_fraction=0.1f0, maxiters=1)
    @test only(mean(single.proposal)) == top[1]

    # All unscaled Float32 ratios underflow. Include every tie at zero.
    shifted = SphericalGaussian(Float32[15], 1f0)
    tail = fit_cross_entropy(rng, u -> max(0f0, 15f0-u[1]), shifted; nsamples=64)
    z32, _ = randn_next(rng, Float32, 64)
    excess = Float64.(filter(>=(0), z32))
    w = exp.(-15 .* excess)
    @test tail.diagnostics.elite_count == length(excess)
    @test only(mean(tail.proposal)) ≈ Float32(15 + sum(w .* excess) / sum(w))
end

@testset "Nonsmooth joint failure" begin
    g(u, p) = p - min(u[1], u[2])
    start = SphericalGaussian(zeros(Float32, 2), 1f0)
    fit = fit_cross_entropy(Philox4x32(27), g, 3f0, start; nsamples=512)
    logfailure(u) = g(u, 3f0) <= 0 ? -log(2f0 * π) - sum(abs2, u) / 2 : -Inf32
    draws = importance_sample(fit.rng, logfailure, ImportanceSampling(fit.proposal; nsamples=4096))
    se = std(exp.(draws.logweights)) / sqrt(length(draws))
    @test abs(exp(lognormalizer(draws)) - 0.0013498980316300945^2) < 5se
    @test mean(start) == zeros(Float32, 2)
end
