using ImportanceSamplers, DensityInterface, MLDataDevices, Reactant, PureRNGs, Test
using CUDA # Reactant's KernelAbstractions compiler needs this even on CPU.

Reactant.set_default_backend("cpu")

@testset "Reactant CPU factor-Student-t sampling" begin
    device = MLDataDevices.with_eltype(ReactantDevice(), nothing)
    proposal = FactorStudentT(5.0f0, zeros(Float32, 2), Float32[1 0; 0.4 0.8])
    logtarget(x) = -sum(abs2, x) / 2.0f0
    # An uneven count exercises a partially filled final workgroup.
    sampler = device(prepare_sampler(
            Threefry4x32(42), logtarget,
        ImportanceSampling(proposal; nsamples=129)))
    result = importance_sample!(sampler)
    points, weights = Array(result.samples), Array(result.logweights)
    expected = [logtarget(x) - logdensityof(proposal, x) for x in eachcol(points)]
    @test size(points, 2) == length(weights) == 129
    @test weights ≈ expected rtol=32eps(Float32)
end

@testset "Reactant structured proposal banks" begin
    device = MLDataDevices.with_eltype(ReactantDevice(), nothing)
    target(x) = -sum(abs2, x) / 2f0
    conditional(a) = ConditionalProposal(SphericalGaussian([a], 1f0), 1,
        (x, j) -> (a * x[1], 1.2f0); dof=4f0 + a)
    lowrank(a) = LowRankGaussian([a, -a], ones(Float32, 2), Float32[0.4; -0.5;;])
    @testset "$proposal" for (proposal, method) in (
        (conditional, b -> ImportanceSampling(b; nsamples=32)),
        (lowrank, b -> DeterministicMixturePMC(b; rounds=2, round_size=32)),
    )
        bank = ProposalBank([proposal(-0.2f0), proposal(0.2f0)])
        sampler = prepare_sampler(Threefry4x32(42), target, method(bank); save_logtargets=true)
        result = importance_sample!(device(sampler))
        points = eachcol(Array(result.samples))
        @test Array(result.logtargets) ≈ target.(points) rtol=32eps(Float32)
        # Both first rounds use the initial equal-mass mixture.
        density(x) = sum(q -> exp(logdensityof(q, x)), bank.proposals) / 2f0
        expected = [target(x) - log(density(x)) for x in points[1:32]]
        @test Array(result.logweights)[1:32] ≈ expected rtol=32eps(Float32)
    end
end

@testset "Reactant CPU transition preflight preserves frozen execution" begin
    device = MLDataDevices.with_eltype(ReactantDevice(), nothing)
    bank = ProposalBank([FactorGaussian(zeros(Float32, 2), Float32[1 0; 0.2 1])])
    scalar(x) = -(abs2(x[1]) + abs2(x[2])) / 2.0f0
    batch!(out, xs) = (out .= .-vec(sum(abs2, xs; dims=1)) ./ 2.0f0; nothing)
    for (target, transition) in (
        (scalar, RAM(0.25f0; tuning=ContinuousTuning())),
        (scalar, RAM(0.25f0; tuning=WarmupTuning(2))),
        (LogTarget(scalar; batch=batch!), RAM(0.25f0; tuning=WarmupTuning(2))),
        (scalar, SampleMetropolisHastings(SphericalStudentT(6.0f0, zeros(Float32, 2), 1.0f0))),
    )
        algorithm = LAIS(bank; transition, rounds=1, round_size=8)
        source = prepare_sampler(Threefry4x32(72), target, algorithm)
        @test_throws SamplerDeviceError device(source)
        @test importance_sample!(source).samples ==
            importance_sample(Threefry4x32(72), target, algorithm).samples
    end
    algorithm = LAIS(bank; transition=RAM(0.25f0; tuning=WarmupTuning(0)),
        rounds=1, round_size=8)
    sampler = device(prepare_sampler(Threefry4x32(73), scalar, algorithm))
    result = importance_sample!(sampler)
    host = MLDataDevices.CPUDevice()(result)
    proposal = only(current_proposal(MLDataDevices.CPUDevice(), sampler).proposals)
    expected = [scalar(x) - logdensityof(proposal, x) for x in eachcol(host.samples)]
    @test host.logweights ≈ expected rtol=32eps(Float32)
    @test result.diagnostics.transition.warmup_proposals == 0
end

include("purerngs_reactant.jl")
