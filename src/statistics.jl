@kernel function _evaluate_functional_kernel!(values, samples, f)
    sample_index = @index(Global, Linear)
    @inbounds values[sample_index] = f(_sample_at(samples, sample_index))
end

"""
    Statistics.mean(result)

Return the self-normalized weighted mean of the sampled parameters.
"""
function Statistics.mean(result::_AbstractWeightedSamples)
    return _with_backend_device(_storage_device(result.logweights)) do
        _weighted_sum(result.samples, normalized_weights(result))
    end
end

"""
    Statistics.mean(f, result)

Return the self-normalized weighted expectation of the scalar function `f`.
Evaluate one value per sample without transferring a device-resident result to CPU.
"""
function Statistics.mean(f, result::_AbstractWeightedSamples)
    return _with_backend_device(_storage_device(result.logweights)) do
        weights = normalized_weights(result)
        _is_host_storage(result.logweights) &&
            return _weighted_functional_mean(f, result, weights)
        values = _device_functional_values(f, result)
        _weighted_sum(values, weights)
    end
end

function _functional_values(values::AbstractVector{<:Real}, result, weights, threaded, T=eltype(weights))
    Base.require_one_based_indexing(values)
    length(values) == length(result) ||
        throw(DimensionMismatch("cached values must match the sample count"))
    _storage_device(values) == _storage_device(weights) ||
        throw(ArgumentError("cached values must match the sample device"))
    return ifelse.(iszero.(weights), zero(T), T.(values))
end

function _functional_type(f, result)
    T = f isa AbstractVector ? eltype(f) : Base.promote_op(f, _functional_sample_type(result))
    T <: Real && isconcretetype(T) ||
        throw(ArgumentError("functional must return one concrete real value per sample"))
    return T
end

_fit_functional_type(::Nothing, result) = eltype(result.logweights)
function _fit_functional_type(f, result)
    T = _functional_type(f, result)
    return T <: Integer && T !== Bool ? float(T) : T
end

function _functional_values(f, result, weights, threaded, T=eltype(weights))
    values = similar(weights, T)
    samples = result.samples
    tasks = threaded ? Threads.nthreads(:default) : 1
    AcceleratedKernels.foreachindex(values; max_tasks=tasks, min_elems=4096) do k
        values[k] = iszero(weights[k]) ? zero(eltype(values)) : f(_sample_at(samples, k))
    end
    return values
end

function _functional_offsets(f, result, weights, k, threaded, roots=nothing)
    T = eltype(weights)
    R = _functional_type(f, result)
    # Subtract integer timestamps before converting to floating point.
    raw = _functional_values(f, result, weights, threaded, R <: Integer && R !== Bool ? R : T)
    origin = eltype(raw)(sum(view(raw, k:k)))
    values = eltype(raw) === T ? raw : similar(weights)
    if roots !== nothing
        values .= _scaled_deviation.(raw, origin, roots ./ 2)
        return origin, values
    end
    # Protect subnormal differences and leave room for the signed sum.
    # A global division by the largest spacing can erase smaller observations.
    bound = eltype(raw) <: Integer ? one(T) : maximum(abs, raw)
    isfinite(bound) || throw(ArgumentError("nonfinite functional on pilot support"))
    scale = bound < floatmin(T) / eps(T) ? inv(floatmin(T)) :
        bound > floatmax(T) / (2 * length(raw)) ? T(0.5) / length(raw) : one(T)
    values .= _scaled_deviation.(raw, origin, scale)
    return T(origin) * scale, values, scale
end

function _scaled_deviation(x::I, origin::I, scale::T) where {I<:Integer,T<:AbstractFloat}
    signbit(x) != signbit(origin) && return scale * (T(x) - T(origin))
    return scale * (x < origin ? -T(origin - x) : T(x - origin))
end

# Apply the two square-root factors separately: a probability can underflow
# even when the draw's contribution to a moment is representable.
function _root_weights!(roots::AbstractVector{T}, logw) where {T}
    peak = maximum(logw)
    isfinite(peak) || throw(AllZeroWeightsError())
    roots .= exp.((T.(logw) .- peak) ./ 2)
    roots ./= sqrt(sum(abs2, roots))
    return roots
end

function _logabs_centered_functional!(values::AbstractVector{T}, logw, peak) where {T}
    shifted = T.(logw) .- peak
    total = sum(exp, shifted)
    # Separate square-root factors preserve tiny weights times large values.
    # Keep the signed mean in linear arithmetic so exact cancellations survive.
    shifted .= ifelse.(iszero.(values), T(-Inf), shifted)
    anchor = maximum(shifted)
    isfinite(anchor) || throw(ArgumentError("nonfinite or constant functional on pilot support"))
    shifted .= exp.((shifted .- anchor) ./ 2)
    shifted .= (values .* shifted) .* shifted
    moment = sum(shifted) / total
    logdelta = log(abs(moment)) + anchor
    factor = exp(anchor / 2)
    delta = (moment * factor) * factor
    values .= ifelse.(iszero.(values), logdelta, log.(abs.(values .- delta)))
    return delta
end

function _centered_estimate(f, result, threaded)
    logw = result.logweights
    T = promote_type(Float32, eltype(logw), _fit_functional_type(f, result))
    roots = _root_weights!(similar(logw, T), logw)
    origin, values = _functional_offsets(f, result, roots, argmax(roots), threaded, roots)
    all(isfinite, values) || throw(ArgumentError("nonfinite functional values"))
    # Half-differences keep opposite extremes finite. Preserve the offset
    # separately so restoring a large common origin cannot erase run variation.
    delta = _weighted_sum(values, roots)
    return (; origin, delta, values, roots)
end

"""
    importance_mcse(f, result::WeightedSamples; threaded=true)
    importance_mcse(f, runs::AbstractVector{<:WeightedSamples}; threaded=true)

Estimate the Monte Carlo standard error of a self-normalized expectation.
For independent draws, return the norm of the normalized weights times the
centered values of `f`. Supply a function with one inferable real return type,
or an aligned vector on the sample device for a single run.
Zero-weight draws do not contribute. This asymptotic estimate assumes finite
second moments and cannot detect missing support.

Use one raw result only for fixed-proposal IS or [`RandomMixture`](@ref).
For manually constructed samples, independence is the caller's assumption.
For any design, including adaptive or stratified sampling, supply independent
complete runs of the same experiment and a function. The result estimates
the error of the **average** of the run means, not of one run.
"""
function importance_mcse(f, result::WeightedSamples; threaded::Bool=true)
    _require_independent_draws(result)
    return _with_backend_device(_storage_device(result.logweights)) do
        (; values, roots, delta) = _centered_estimate(f, result, threaded)
        values .= roots .* (values .- roots .* delta)
        2 * LinearAlgebra.norm(values)
    end
end

function importance_mcse(f, runs::AbstractVector{<:WeightedSamples}; threaded::Bool=true)
    n = length(runs)
    n >= 2 || throw(ArgumentError("MCSE requires at least two independent runs"))
    parts = map(runs) do run
        _with_backend_device(_storage_device(run.logweights)) do
            (; origin, delta) = _centered_estimate(f, run, threaded)
            (origin, delta)
        end
    end
    reference = first(parts)[1]
    means = map(parts) do (origin, delta)
        _scaled_deviation(origin, reference, oftype(delta, 0.5)) + delta
    end
    scale = maximum(abs, means)
    iszero(scale) && return scale
    means ./= scale
    return scale * (2 * Statistics.std(means) / sqrt(eltype(means)(n)))
end

"""
    Statistics.var(result; corrected=false)

Return the uncorrected weighted target variance. `corrected=true` is unsupported
because importance weights have no general sample-variance correction.
"""
function Statistics.var(result::_AbstractWeightedSamples; corrected::Bool=false)
    _require_uncorrected(corrected)
    return _with_backend_device(_storage_device(result.logweights)) do
        weights = normalized_weights(result)
        center = _weighted_sum(result.samples, weights)
        _weighted_variance(result.samples, weights, center)
    end
end

"""
    Statistics.var(f, result; corrected=false)

Return the weighted target variance of the scalar function `f`.
As with `var(result)`, `corrected=true` is unsupported.
"""
function Statistics.var(f, result::_AbstractWeightedSamples; corrected::Bool=false)
    _require_uncorrected(corrected)
    return _with_backend_device(_storage_device(result.logweights)) do
        weights = normalized_weights(result)
        if _is_host_storage(result.logweights)
            center = _weighted_functional_mean(f, result, weights)
            return _weighted_functional_variance(f, result, weights, center)
        end
        values = _device_functional_values(f, result)
        center = _weighted_sum(values, weights)
        _weighted_variance(values, weights, center)
    end
end

"""
    Statistics.std(result; corrected=false)

Return the square root of the corresponding weighted target variance.
"""
function Statistics.std(result::_AbstractWeightedSamples; corrected::Bool=false)
    return _with_backend_device(_storage_device(result.logweights)) do
        _sqrt_summary(Statistics.var(result; corrected=corrected))
    end
end

"""
    Statistics.std(f, result; corrected=false)

Return the square root of `var(f, result; corrected)`.
"""
function Statistics.std(f, result::_AbstractWeightedSamples; corrected::Bool=false)
    return _with_backend_device(_storage_device(result.logweights)) do
        _sqrt_summary(Statistics.var(f, result; corrected=corrected))
    end
end

"""
    Statistics.cov(result; corrected=false)

Return the uncorrected weighted covariance matrix for vector-valued samples.
`corrected=true` is unsupported.
"""
function Statistics.cov(result::_AbstractWeightedSamples; corrected::Bool=false)
    _require_uncorrected(corrected)
    return _with_backend_device(_storage_device(result.logweights)) do
        weights = normalized_weights(result)
        center = _weighted_sum(result.samples, weights)
        _weighted_covariance(result.samples, weights, center)
    end
end

"""
    Statistics.quantile(result, probability)
    Statistics.quantile(result, probabilities)

Return component-wise weighted quantiles using the StatsBase generic-weight
interpolation rule. Transfer device-resident results to CPU before calling.
"""
function Statistics.quantile(
    result::_AbstractWeightedSamples,
    probability::Real,
)
    _require_host_result_access(result)
    weights = normalized_weights(result)
    return _weighted_quantile(result.samples, weights, probability)
end

function Statistics.quantile(
    result::_AbstractWeightedSamples,
    probabilities::AbstractVector{<:Real},
)
    _require_host_result_access(result)
    weights = normalized_weights(result)
    return _weighted_quantile(result.samples, weights, probabilities)
end

"""
    Statistics.median(result)

Return `Statistics.quantile(result, 0.5)`.
"""
Statistics.median(result::_AbstractWeightedSamples) = Statistics.quantile(result, 0.5)

function _require_uncorrected(corrected)
    corrected && throw(
        ArgumentError("corrected moments are undefined for importance weights"),
    )
    return nothing
end

function _device_functional_values(
    f,
    result::Union{_AbstractWeightedSamples,UnweightedSamples},
)
    sample_type = _functional_sample_type(result)
    value_type = Base.promote_op(f, sample_type)
    value_type <: Number && isconcretetype(value_type) || throw(
        ArgumentError("device functionals must return one concrete number per sample"),
    )
    values = similar(_functional_prototype(result), value_type, length(result))
    return _evaluate_functional_values!(values, result.samples, f)
end

function _evaluate_functional_values!(values, samples, f)
    backend = KernelAbstractions.get_backend(values)
    kernel = _evaluate_functional_kernel!(backend)
    kernel(values, samples, f; ndrange=length(values))
    KernelAbstractions.synchronize(backend)
    return values
end

_functional_sample_type(::UnweightedSamples{R}) where {R} = R
_functional_sample_type(::_AbstractWeightedSamples{R}) where {R} = fieldtype(R, :sample)
_functional_prototype(result::UnweightedSamples) = _first_sample_leaf(result.samples)
_functional_prototype(result::_AbstractWeightedSamples) = result.logweights

function _weighted_functional_mean(f, result, weights)
    return mapreduce(
        sample_index -> weights[sample_index] *
                        f(_sample_at(result.samples, sample_index)),
        +,
        eachindex(weights),
    )
end

function _weighted_functional_variance(f, result, weights, center)
    return mapreduce(
        sample_index -> _weighted_squared_deviation(
            f(_sample_at(result.samples, sample_index)), center, weights[sample_index]),
        +,
        eachindex(weights),
    )
end

_weighted_sum(samples::AbstractVector, weights) = LinearAlgebra.dot(weights, samples)
_weighted_sum(samples::AbstractMatrix, weights) = samples * weights

function _weighted_sum(samples::NamedTuple, weights)
    summaries = map(sample -> _weighted_sum(sample, weights), values(samples))
    return NamedTuple{keys(samples)}(summaries)
end

_statistic_rounding_barrier(value) = value

function _weighted_squared_deviation(value, center, weight)
    deviation = value - center
    contribution = real(conj(deviation) * _statistic_rounding_barrier(weight * deviation))
    # Weight before subtracting when the distance overflows. ifelse also works
    # with traced scalar predicates, without host control flow.
    contribution = ifelse(isfinite(deviation), contribution,
        abs2(_scaled_deviation(value, center, sqrt(weight))))
    return ifelse(iszero(weight), zero(contribution), contribution)
end

function _weighted_variance(samples::AbstractVector, weights, center)
    return sum(_weighted_squared_deviation.(samples, center, weights))
end

function _weighted_variance(samples::AbstractMatrix, weights, center)
    return vec(sum(
        _weighted_squared_deviation.(samples, center, reshape(weights, 1, :)); dims=2))
end

function _weighted_variance(samples::NamedTuple, weights, center)
    summaries = map(
        (sample, sample_center) -> _weighted_variance(sample, weights, sample_center),
        values(samples),
        values(center),
    )
    return NamedTuple{keys(samples)}(summaries)
end

function _weighted_covariance(samples::AbstractMatrix, weights, center)
    scales = reshape(sqrt.(weights), 1, :)
    centered = _scaled_deviation.(samples, center, scales)
    return centered * adjoint(centered)
end

function _scaled_deviation(value, center, scale)
    deviation = value - center
    scaled_value = _statistic_rounding_barrier(scale * value)
    scaled_center = _statistic_rounding_barrier(scale * center)
    return ifelse(isfinite(deviation), scale * deviation, scaled_value - scaled_center)
end

function _weighted_covariance(samples, weights, center)
    throw(ArgumentError("covariance requires vector-valued samples"))
end

function _weighted_quantile(samples::AbstractVector{<:Real}, weights, probability::Real)
    return only(_weighted_quantile(samples, weights, [probability]))
end

function _weighted_quantile(
    samples::AbstractVector{<:Real},
    weights,
    probabilities::AbstractVector{<:Real},
)
    isempty(probabilities) && throw(ArgumentError("quantile probabilities cannot be empty"))
    all(probability -> 0 <= probability <= 1, probabilities) || throw(
        ArgumentError("quantile probabilities must lie in [0, 1]"),
    )

    T = promote_type(float(eltype(samples)), eltype(weights), eltype(probabilities))
    any(isnan, samples) && return fill(T(NaN), length(probabilities))

    positive_indices = findall(!iszero, weights)
    order = positive_indices[sortperm(view(samples, positive_indices))]
    values = samples[order]
    sorted_weights = weights[order]
    cumulative_weights = cumsum(sorted_weights)
    total_weight = last(cumulative_weights)
    first_weight = first(sorted_weights)
    zero_value = zero(T)

    return map(probabilities) do probability
        threshold = probability * (total_weight - first_weight) + first_weight
        upper = searchsortedlast(cumulative_weights, threshold) + 1
        upper > length(values) && return oftype(zero_value, last(values))
        lower = upper - 1
        lower_weight = cumulative_weights[lower]
        fraction = (threshold - lower_weight) /
                   (cumulative_weights[upper] - lower_weight)
        iszero(fraction) && return oftype(zero_value, values[lower])
        difference = values[upper] - values[lower]
        interpolated = isfinite(difference) ? values[lower] + fraction * difference :
            (one(fraction) - fraction) * values[lower] + fraction * values[upper]
        return oftype(zero_value, interpolated)
    end
end

function _weighted_quantile(samples::AbstractMatrix{<:Real}, weights, probability::Real)
    return map(
        row -> _weighted_quantile(view(samples, row, :), weights, probability),
        axes(samples, 1),
    )
end

function _weighted_quantile(
    samples::AbstractMatrix{<:Real},
    weights,
    probabilities::AbstractVector{<:Real},
)
    rows = map(
        row -> _weighted_quantile(view(samples, row, :), weights, probabilities),
        axes(samples, 1),
    )
    return reduce(vcat, transpose.(rows))
end

function _weighted_quantile(samples::NamedTuple, weights, probabilities)
    summaries = map(
        sample -> _weighted_quantile(sample, weights, probabilities),
        values(samples),
    )
    return NamedTuple{keys(samples)}(summaries)
end

function _weighted_quantile(samples, weights, probabilities)
    throw(ArgumentError("quantiles require real-valued sample storage"))
end

_sqrt_summary(value::Number) = sqrt(value)
_sqrt_summary(value::AbstractArray) = sqrt.(value)

function _sqrt_summary(value::NamedTuple)
    summaries = map(_sqrt_summary, values(value))
    return NamedTuple{keys(value)}(summaries)
end

"""
    Statistics.mean(samples::UnweightedSamples)
    Statistics.mean(f, samples::UnweightedSamples)

Return an ordinary unweighted expectation over logical samples.
"""
function Statistics.mean(samples::UnweightedSamples)
    device = _storage_device(_first_sample_leaf(samples.samples))
    return _with_backend_device(device) do
        _unweighted_mean(samples.samples)
    end
end

function Statistics.mean(f, samples::UnweightedSamples)
    device = _storage_device(_first_sample_leaf(samples.samples))
    return _with_backend_device(device) do
        if _is_host_storage(_first_sample_leaf(samples.samples))
            total = mapreduce(
                index -> f(_sample_at(samples.samples, index)),
                +,
                eachindex(Base.OneTo(length(samples))),
            )
            return total / length(samples)
        end
        return _unweighted_mean(_device_functional_values(f, samples))
    end
end

"""
    Statistics.var(samples::UnweightedSamples; corrected=true)
    Statistics.var(f, samples::UnweightedSamples; corrected=true)

Return the ordinary unweighted sample variance.
"""
function Statistics.var(samples::UnweightedSamples; corrected::Bool=true)
    device = _storage_device(_first_sample_leaf(samples.samples))
    return _with_backend_device(device) do
        _unweighted_variance(samples.samples, corrected)
    end
end

function Statistics.var(f, samples::UnweightedSamples; corrected::Bool=true)
    device = _storage_device(_first_sample_leaf(samples.samples))
    return _with_backend_device(device) do
        if _is_host_storage(_first_sample_leaf(samples.samples))
            center = Statistics.mean(f, samples)
            total = mapreduce(
                index -> abs2(f(_sample_at(samples.samples, index)) - center),
                +,
                eachindex(Base.OneTo(length(samples))),
            )
            return total / (length(samples) - Int(corrected))
        end
        return _unweighted_variance(_device_functional_values(f, samples), corrected)
    end
end

function Statistics.std(samples::UnweightedSamples; corrected::Bool=true)
    return _sqrt_summary(Statistics.var(samples; corrected=corrected))
end

function Statistics.std(f, samples::UnweightedSamples; corrected::Bool=true)
    return _sqrt_summary(Statistics.var(f, samples; corrected=corrected))
end

function Statistics.cov(samples::UnweightedSamples; corrected::Bool=true)
    device = _storage_device(_first_sample_leaf(samples.samples))
    return _with_backend_device(device) do
        _unweighted_covariance(samples.samples, corrected)
    end
end

function Statistics.quantile(samples::UnweightedSamples, probability)
    _is_host_storage(_first_sample_leaf(samples.samples)) || throw(
        ArgumentError(
            "quantiles are unavailable for device-resident unweighted samples; " *
            "transfer the samples to CPU first",
        ),
    )
    return _unweighted_quantile(samples.samples, probability)
end

Statistics.median(samples::UnweightedSamples) = Statistics.quantile(samples, 0.5)

_unweighted_mean(samples::AbstractVector) = Statistics.mean(samples)
_unweighted_mean(samples::AbstractMatrix) = vec(Statistics.mean(samples; dims=2))
function _unweighted_mean(samples::NamedTuple)
    summaries = map(_unweighted_mean, values(samples))
    return NamedTuple{keys(samples)}(summaries)
end

_unweighted_variance(samples::AbstractVector, corrected) =
    Statistics.var(samples; corrected=corrected)
_unweighted_variance(samples::AbstractMatrix, corrected) =
    vec(Statistics.var(samples; dims=2, corrected=corrected))
function _unweighted_variance(samples::NamedTuple, corrected)
    summaries = map(
        sample -> _unweighted_variance(sample, corrected),
        values(samples),
    )
    return NamedTuple{keys(samples)}(summaries)
end

_unweighted_covariance(samples::AbstractMatrix, corrected) =
    Statistics.cov(samples; dims=2, corrected=corrected)
_unweighted_covariance(samples, corrected) =
    throw(ArgumentError("covariance requires vector-valued samples"))

_unweighted_quantile(samples::AbstractVector{<:Real}, probability) =
    Statistics.quantile(samples, probability)
function _unweighted_quantile(samples::AbstractMatrix{<:Real}, probability)
    rows = map(
        row -> Statistics.quantile(view(samples, row, :), probability),
        axes(samples, 1),
    )
    probability isa Real && return rows
    return reduce(vcat, transpose.(rows))
end
function _unweighted_quantile(samples::NamedTuple, probability)
    summaries = map(
        sample -> _unweighted_quantile(sample, probability),
        values(samples),
    )
    return NamedTuple{keys(samples)}(summaries)
end
_unweighted_quantile(samples, probability) =
    throw(ArgumentError("quantiles require real-valued sample storage"))
