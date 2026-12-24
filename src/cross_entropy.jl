"""
    fit_cross_entropy(rng, g, [p,] start; nsamples=1024, elite_fraction=0.1,
                      maxiters=100, device=MLDataDevices.CPUDevice(), threaded=true)

Fit a unit-covariance Gaussian for `g(u) ≤ 0` under independent standard
normals, without gradients. Supply a finite signed margin `g(u)` or `g(u, p)`
returning Float32 or Float64. Start from a CPU mean vector (normally zeros)
or a vector [`SphericalGaussian`](@ref) with unit scale.

Each round draws `nsamples` points from the current proposal. The threshold
is the larger of zero and the `ceil(elite_fraction * nsamples)`-th smallest
margin. Update the mean using all points at or below it, weighted by the
standard-normal density divided by the current proposal density. Stop after
the update at zero, or error if `maxiters` runs out.

Return `(; proposal, diagnostics, rng)`. Diagnostics give the round thresholds,
final elite count and effective sample size of the final fit weights. Use the
continued PureRNGs stream (on its input backend) and CPU proposal for
**fresh** probability draws. One shift can miss separated failure regions.

Supports CPU and native CUDA. Pass a precision-preserving CUDA device and put
arrays in `p` for transfer, as for [`prepare_sampler`](@ref). Pilot samples
stay on the selected device. See [Rare-event probabilities](@ref design-point-tutorial).
"""
fit_cross_entropy(rng, g, start; kwargs...) =
    fit_cross_entropy(rng, g, _NoTargetContext(), start; kwargs...)

function fit_cross_entropy(
    rng::PureRNGs.AbstractPureRNG, g, p, start;
    nsamples::Int=1024, elite_fraction=0.1, maxiters::Int=100,
    device=MLDataDevices.CPUDevice(), threaded::Bool=true,
)
    0 < elite_fraction < 1 || throw(ArgumentError("elite_fraction must lie in (0, 1)"))
    maxiters > 0 || throw(ArgumentError("maxiters must be positive"))
    device isa Union{MLDataDevices.AbstractCPUDevice,MLDataDevices.CUDADevice} ||
        throw(ArgumentError("cross-entropy fitting requires CPU or native CUDA"))
    algorithm = ImportanceSampling(_ce_start(start); nsamples)
    prepared = prepare_sampler(rng, LogTarget(g), p, algorithm; threaded)
    pilot = if device isa MLDataDevices.CUDADevice
        eltype(device) === Nothing ||
            throw(ArgumentError("use a precision-preserving CUDA device"))
        device(prepared)
    else
        prepared
    end
    # Widening 0.1f0 before multiplying by 10 moves the rank from one to two.
    fraction = elite_fraction isa Float16 && nsamples > floatmax(Float16) ?
        Float32(elite_fraction) : elite_fraction
    rank = min(nsamples, ceil(Int, fraction * nsamples))
    proposal, diagnostics = _with_backend_device(device) do
        _fit_cross_entropy(pilot, rank, maxiters)
    end
    source_device = MLDataDevices.get_device(rng)
    return (; proposal, diagnostics, rng=source_device(current_rng(pilot)))
end

_ce_start(start::AbstractVector{T}) where {T<:_NativeGaussianFloat} =
    SphericalGaussian(start, one(T))

function _ce_start(start::_GaussianProposal{F,<:AbstractVector,<:_SphericalGaussianScale}) where {F}
    isone(start.scale.scale) || throw(ArgumentError("cross-entropy fitting requires unit scale"))
    return start
end

function _fit_cross_entropy(pilot, rank, maxiters)
    proposal = pilot.algorithm.proposal
    center = copy(proposal.location)
    T = eltype(center)
    samples = reshape(pilot.random_buffers.normal, length(center), :)
    sample = _native_binding_sample(samples)
    margin = _bind_resolved_target(pilot.target, sample)
    L = _resolve_native_logweight_type(margin, proposal, typeof(sample))
    margins = similar(center, L, size(samples, 2))
    scratch = similar(margins)
    weights = similar(center, length(margins))
    thresholds = L[]
    tasks = pilot.threaded ? Threads.nthreads(:default) : 1
    for iterations in 1:maxiters
        _rand_normal!(pilot, pilot.random_buffers.normal; threaded=pilot.threaded)
        AcceleratedKernels.foreachindex(margins; max_tasks=tasks, min_elems=512) do j
            # For u = μ + z, log(φ(u)/q(u)) = -μ'z up to a round constant.
            logratio = zero(eltype(center))
            for i in eachindex(center)
                logratio -= center[i] * samples[i, j]
                samples[i, j] += center[i]
            end
            weights[j] = logratio
            margins[j] = margin(view(samples, :, j))
        end
        all(isfinite, margins) || error("nonfinite cross-entropy margin")
        copyto!(scratch, margins)
        _sort_clipping_weights!(pilot.device, scratch, rank)
        threshold = max(zero(L), minimum(view(scratch, rank:rank)))
        push!(thresholds, threshold)
        @. weights = ifelse(margins <= threshold, weights, T(-Inf))
        peak = maximum(weights)
        isfinite(peak) || error("nonfinite cross-entropy likelihood ratio")
        @. weights = exp(weights - peak)
        weights ./= sum(weights)
        LinearAlgebra.mul!(center, samples, weights)
        if iszero(threshold)
            elite_count = count(<=(threshold), margins)
            diagnostics = (; iterations, thresholds, elite_count, ess=inv(sum(abs2, weights)))
            return SphericalGaussian(MLDataDevices.CPUDevice()(center), one(T)), diagnostics
        end
    end
    error("cross-entropy fit did not reach the failure threshold in $maxiters iterations")
end
