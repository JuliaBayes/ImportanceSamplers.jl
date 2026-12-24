"""
    reweight(result::WeightedSamples, logratio[, p]; threaded=true)

Reuse complete raw draws for a new target. Supply `log(new / old)` as a
callable `logratio(sample)` or `logratio(sample, p)` on logical samples, or
as an aligned vector on the result device. Ratios must have a concrete real
type inferable without evaluation. Use the same coordinates for both
densities. The new target must vanish wherever the old one does. Use finite
log ratios or `-Inf`. A zero weight stays zero, but its ratio is still needed
when the saved log target is finite.

The returned [`WeightedSamples`](@ref) adds the ratio to raw log weights and
any saved log targets. `Float16` sums use `Float32` arithmetic and storage.
Samples, provenance and retained maps are shared and read-only. Only the
sampling method and MIS scheme carry over from diagnostics.
Include all constants for [`lognormalizer`](@ref). Do not use subsets or
smoothed weights. On CUDA use a device-compatible callable and resident context.
`threaded=false` disables CPU workers. Reactant results are unsupported.
"""
function reweight(result::WeightedSamples, logratio; threaded::Bool=true)
    samples, weights, targets = result.samples, result.logweights, result.logtargets
    device = _storage_device(weights)
    device isa MLDataDevices.ReactantDevice &&
        throw(ArgumentError("reweight does not support Reactant results"))
    return _with_backend_device(device) do
        _validate_backend_state(device, logratio)
        R = _logratio_type(result, logratio)
        R <: Real && isconcretetype(R) ||
            throw(ArgumentError("log ratios must have a concrete real type"))
        updated = similar(weights, promote_type(eltype(weights), R, Float32))
        saved = isnothing(targets) ? nothing :
                similar(targets, promote_type(eltype(targets), R, Float32))
        tasks = threaded ? Threads.nthreads(:default) : 1
        neutral = zero(R)
        AcceleratedKernels.foreachindex(updated; max_tasks=tasks, min_elems=4096) do i
            weight = convert(eltype(updated), weights[i])
            skip = weight == -Inf && (isnothing(targets) || targets[i] == -Inf)
            ratio = skip ? neutral : _logratio_at(logratio, samples, i)
            updated[i] = _add_logratio(weight, ratio)
            if !isnothing(saved)
                saved[i] = _add_logratio(convert(eltype(saved), targets[i]), ratio)
            end
        end
        d = result.diagnostics
        method = hasproperty(d, :method) ? (; method=d.method) : (;)
        scheme = hasproperty(d, :mis_scheme) ? (; mis_scheme=d.mis_scheme) : (;)
        return _adopt_weighted_samples(
            samples, updated; provenance=result.provenance, diagnostics=(; method..., scheme...),
            logtargets=saved, retained=result.retained,
        )
    end
end

_add_logratio(x, ratio) = x + ratio
_add_logratio(x, ratio::Integer) = x + float(ratio)

# Cancel the high bits before adding the low bits. Each half fits exactly in Float64.
function _add_logratio(x, ratio::Union{Int64,UInt64})
    hi, lo = divrem(ratio, one(ratio) << 32)
    return (x + Float64(hi << 32)) + Float64(lo)
end

reweight(result::WeightedSamples, f, p; kwargs...) =
    reweight(result, _BoundContextualTarget(f, p); kwargs...)

_logratio_type(result, f) = Base.promote_op(f, _functional_sample_type(result))

function _logratio_type(result, ratios::AbstractVector)
    axes(ratios) == axes(result.logweights) ||
        throw(DimensionMismatch("log ratios must match the sample count"))
    device = _storage_device(ratios)
    isnothing(device) || device == _storage_device(result.logweights) ||
        throw(ArgumentError("log ratios must match the sample device"))
    return eltype(ratios)
end

@inline _logratio_at(f, samples, i) = f(_sample_at(samples, i))
@inline _logratio_at(ratios::AbstractVector, samples, i) = ratios[i]
