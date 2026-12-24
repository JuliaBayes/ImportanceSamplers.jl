abstract type _AbstractWeightedSamples{R} end

mutable struct _ValidatedResultToken end
const _VALIDATED_RESULT_TOKEN = _ValidatedResultToken()

struct _LogSumExpAccumulator{T<:AbstractFloat}
    maximum::T
    scaled_sum::T
end

@inline function _logsumexp_accumulator(value::T) where {T<:AbstractFloat}
    widened = convert(promote_type(T, Float32), value)
    return _LogSumExpAccumulator(widened, value == -Inf ? zero(widened) : one(widened))
end

@inline function _merge_logsumexp_accumulators(
    left::_LogSumExpAccumulator{T},
    right::_LogSumExpAccumulator{T},
) where {T}
    if left.maximum >= right.maximum
        left.maximum == -Inf && return left
        return _LogSumExpAccumulator(
            left.maximum,
            left.scaled_sum + right.scaled_sum * exp(right.maximum - left.maximum),
        )
    end
    return _LogSumExpAccumulator(
        right.maximum,
        right.scaled_sum + left.scaled_sum * exp(left.maximum - right.maximum),
    )
end

@inline function _finish_logsumexp(accumulator::_LogSumExpAccumulator)
    accumulator.maximum == -Inf && return accumulator.maximum
    return accumulator.maximum + log(accumulator.scaled_sum)
end

function _result_transfer_counter(diagnostics::NamedTuple)
    if !hasproperty(diagnostics, :transfers)
        return _ResultTransferCounter(0, 0)
    end
    transfers = diagnostics.transfers
    transfers isa _ResultTransferCounter && return transfers
    transfers isa NamedTuple &&
        hasproperty(transfers, :count) &&
        hasproperty(transfers, :bytes) || throw(
        ArgumentError("diagnostic transfers must contain count and bytes"),
    )
    count = transfers.count
    bytes = transfers.bytes
    count isa Int && bytes isa Int && count >= 0 && bytes >= 0 || throw(
        ArgumentError("diagnostic transfer count and bytes must be nonnegative Int values"),
    )
    return _ResultTransferCounter(count, bytes)
end

function _with_result_transfer_counter(diagnostics::NamedTuple)
    return merge(diagnostics, (transfers=_result_transfer_counter(diagnostics),))
end

"""
    WeightedSamples(samples, logweights; provenance=NamedTuple(), diagnostics=NamedTuple(),
                    logtargets=nothing, retained=nothing)

Construct a complete weighted-sample result with independent copies of the input arrays.

`samples` is a numeric vector, numeric matrix, or nonempty named-tuple tree of
those arrays. Its final logical axis must align with the raw, unnormalized
`logweights`. Plain importance sampling normally constructs this type through
[`importance_sample`](@ref) or [`importance_sample!`](@ref).

Scalar indexing and iteration return aligned named tuples with `sample`,
`logweight`, and `provenance` fields. Range, integer-vector, and Boolean-mask
indexing return a [`WeightedSampleView`](@ref).

`logtargets` is `nothing` unless target values were retained, or an aligned
vector on the same device. Samplers retain these values with `save_logtargets=true`.
They are exact log densities in sampling coordinates, including the forward
Jacobian for `transform=`, not necessarily densities of the returned logical
samples. Views retain aligned target values without adding them to iteration records.

`retained` is `nothing` unless a [`RetainCoordinates`](@ref) target saved mapped
parameters and Jacobians. Views and device copies preserve their alignment.

Apply an `MLDataDevices.AbstractDevice` to a complete result to create an
independent copy on that device. Device-resident results must be transferred to
CPU before scalar indexing, iteration, quantiles, or medians.
"""
struct WeightedSamples{R,S,W<:AbstractVector,P<:NamedTuple,D<:NamedTuple,L,C} <:
       _AbstractWeightedSamples{R}
    samples::S
    logweights::W
    provenance::P
    diagnostics::D
    logtargets::L
    retained::C

    function WeightedSamples{R}(
        samples::S,
        logweights::W,
        provenance::P,
        diagnostics::D,
        logtargets::L,
        retained::C,
        token::_ValidatedResultToken,
    ) where {R,S,W<:AbstractVector,P<:NamedTuple,D<:NamedTuple,L,C}
        token === _VALIDATED_RESULT_TOKEN || throw(
            ArgumentError("invalid internal result-construction token"),
        )
        return new{R,S,W,P,D,L,C}(samples, logweights, provenance, diagnostics, logtargets, retained)
    end
end

"""
    WeightedSampleView

An aligned descriptive view of a subset of weighted samples.

Views support indexing, iteration, and [`normalized_weights`](@ref), but not
[`lognormalizer`](@ref), because an arbitrary subset is not a complete
estimator result. Construct views by indexing a [`WeightedSamples`](@ref).
Device-resident views retain device storage. Apply an
`MLDataDevices.AbstractDevice` directly to create an independent aligned copy;
transfer to CPU before scalar indexing or iteration.
"""
struct WeightedSampleView{R,S,W<:AbstractVector,P<:NamedTuple,L,C} <:
       _AbstractWeightedSamples{R}
    samples::S
    logweights::W
    provenance::P
    transfers::_ResultTransferCounter
    logtargets::L
    retained::C

    function WeightedSampleView{R}(
        samples::S,
        logweights::W,
        provenance::P,
        transfers::_ResultTransferCounter,
        logtargets::L,
        retained::C,
        token::_ValidatedResultToken,
    ) where {R,S,W<:AbstractVector,P<:NamedTuple,L,C}
        token === _VALIDATED_RESULT_TOKEN || throw(
            ArgumentError("invalid internal view-construction token"),
        )
        return new{R,S,W,P,L,C}(samples, logweights, provenance, transfers, logtargets, retained)
    end
end

"""
    AllZeroWeightsError

Exception thrown when normalized weights are requested but every raw log
weight is `-Inf`. The samples remain available and [`lognormalizer`](@ref)
returns `-Inf`.
"""
struct AllZeroWeightsError <: Exception end

function Base.showerror(io::IO, ::AllZeroWeightsError)
    print(io, "normalized weights are undefined because all raw weights are zero")
end

function WeightedSamples(
    samples,
    logweights::AbstractVector;
    provenance=NamedTuple(),
    diagnostics=NamedTuple(),
    logtargets=nothing,
    retained=nothing,
)
    owned_samples = deepcopy(samples)
    owned_logweights = deepcopy(logweights)
    owned_provenance = deepcopy(provenance)
    owned_diagnostics = deepcopy(diagnostics)
    return _adopt_weighted_samples(
        owned_samples,
        owned_logweights;
        provenance=owned_provenance,
        diagnostics=owned_diagnostics,
        logtargets=deepcopy(logtargets),
        retained=deepcopy(retained),
    )
end

function _adopt_weighted_samples(
    samples,
    logweights::AbstractVector;
    provenance=NamedTuple(),
    diagnostics=NamedTuple(),
    logtargets=nothing,
    retained=nothing,
)
    return _adopt_weighted_samples(
        samples,
        logweights,
        Val(false);
        provenance=provenance,
        diagnostics=diagnostics,
        logtargets=logtargets,
        retained=retained,
    )
end

function _adopt_validated_weighted_samples(
    samples,
    logweights::AbstractVector;
    provenance=NamedTuple(),
    diagnostics=NamedTuple(),
    logtargets=nothing,
    retained=nothing,
)
    return _adopt_weighted_samples(
        samples,
        logweights,
        Val(true);
        provenance=provenance,
        diagnostics=diagnostics,
        logtargets=logtargets,
        retained=retained,
    )
end

function _adopt_weighted_samples(
    samples,
    logweights::AbstractVector,
    logweights_validated::Val;
    provenance,
    diagnostics,
    logtargets,
    retained=nothing,
)
    provenance isa NamedTuple || throw(
        ArgumentError("provenance must be a named tuple of aligned arrays"),
    )
    diagnostics isa NamedTuple || throw(
        ArgumentError("diagnostics must be a named tuple"),
    )

    sample_device = _validate_numeric_storage(samples, "sample")
    sample_count = _sample_count(samples)
    sample_count > 0 || throw(ArgumentError("weighted results must contain samples"))
    length(logweights) == sample_count || throw(
        ArgumentError("sample and log-weight counts must match"),
    )
    logweight_device = _storage_device(logweights)
    provenance_device = _validate_provenance(provenance, sample_count)
    _require_aligned_storage_device(
        sample_device,
        logweight_device,
        provenance_device,
    )
    diagnostics = _with_result_transfer_counter(diagnostics)
    _validate_logweights(logweights, diagnostics.transfers, logweights_validated)
    _validate_result_logtargets(logtargets, logweights, diagnostics.transfers, logweights_validated)
    _validate_retained(retained, sample_count, logweight_device)
    _validate_diagnostics(diagnostics)

    return _new_weighted_samples(samples, logweights, provenance, diagnostics, logtargets, retained)
end

_validate_result_logtargets(::Nothing, logweights, transfers, validated) = nothing
function _validate_result_logtargets(logtargets::AbstractVector, logweights, transfers, validated)
    length(logtargets) == length(logweights) || throw(ArgumentError("sample and log-target counts must match"))
    _storage_device(logtargets) == _storage_device(logweights) || throw(
        ArgumentError("log targets and log weights must use the same device"))
    _validate_logweights(logtargets, transfers, validated)
    return nothing
end

function (device::MLDataDevices.AbstractDevice)(result::WeightedSamples)
    samples = _transfer_result_storage(device, result.samples)
    logweights = _transfer_result_storage(device, result.logweights)
    provenance = _transfer_result_storage(device, result.provenance)
    diagnostics = _transfer_result_storage(device, result.diagnostics)
    logtargets = _transfer_result_storage(device, result.logtargets)
    retained = _transfer_result_storage(device, result.retained)
    return _new_weighted_samples(samples, logweights, provenance, diagnostics, logtargets, retained)
end

function (device::MLDataDevices.AbstractDevice)(result::WeightedSampleView)
    samples = _transfer_result_storage(device, result.samples)
    logweights = _transfer_result_storage(device, result.logweights)
    provenance = _transfer_result_storage(device, result.provenance)
    transfers = _transfer_result_storage(device, result.transfers)
    logtargets = _transfer_result_storage(device, result.logtargets)
    retained = _transfer_result_storage(device, result.retained)
    return _new_weighted_sample_view(samples, logweights, provenance, transfers, logtargets, retained)
end

function _new_weighted_sample_view(samples, logweights, provenance, transfers, logtargets, retained=nothing)
    R = _result_record_type(samples, logweights, provenance)
    return WeightedSampleView{R}(
        samples,
        logweights,
        provenance,
        transfers,
        logtargets,
        retained,
        _VALIDATED_RESULT_TOKEN,
    )
end

function _transfer_result_storage(device, storage::AbstractArray)
    transferred = device(storage)
    return transferred === storage ? copy(transferred) : transferred
end

function _transfer_result_storage(device, storage::NamedTuple)
    leaves = map(value -> _transfer_result_storage(device, value), values(storage))
    return NamedTuple{keys(storage)}(leaves)
end

_transfer_result_storage(device, storage::Tuple) =
    map(value -> _transfer_result_storage(device, value), storage)
function _transfer_result_storage(device, counter::_ResultTransferCounter)
    copy = _ResultTransferCounter(counter.count, counter.bytes)
    for reason in fieldnames(_ReportedTransferReasons)
        source = getfield(counter.reasons, reason)
        setfield!(copy.reasons, reason, source)
    end
    return copy
end
_transfer_result_storage(device, value) = value

_copy_result_logtargets(::Nothing) = nothing
_copy_result_logtargets(values::AbstractVector) = copy(values)

function _new_weighted_samples(samples, logweights, provenance, diagnostics, logtargets, retained=nothing)
    R = _result_record_type(samples, logweights, provenance)
    return WeightedSamples{R}(
        samples,
        logweights,
        provenance,
        diagnostics,
        logtargets,
        retained,
        _VALIDATED_RESULT_TOKEN,
    )
end

function _validate_numeric_storage(storage::AbstractArray{T,N}, label) where {T,N}
    Base.require_one_based_indexing(storage)
    N in (1, 2) || throw(
        ArgumentError("$label array leaves must be vectors or matrices"),
    )
    T <: Number && isconcretetype(T) || throw(
        ArgumentError("$label array leaves must have a concrete Number element type"),
    )
    return _storage_device(storage)
end

function _validate_numeric_storage(storage::NamedTuple, label)
    isempty(storage) && throw(
        ArgumentError("$label named tuples must contain numeric leaves"),
    )
    devices = map(leaf -> _validate_numeric_storage(leaf, label), values(storage))
    return _combine_storage_devices(devices)
end

function _validate_numeric_storage(storage, label)
    throw(
        ArgumentError(
            "$label storage must be a numeric vector, numeric matrix, or nonempty named-tuple tree",
        ),
    )
end

function _validate_logweights(logweights, transfers::_ResultTransferCounter, ::Val{V}) where {V}
    Base.require_one_based_indexing(logweights)
    T = eltype(logweights)
    T <: AbstractFloat || throw(
        ArgumentError("log weights must have an AbstractFloat element type"),
    )
    isconcretetype(T) || throw(
        ArgumentError("log-weight element type $T must be concrete"),
    )
    V && return nothing
    has_invalid = mapreduce(
        logweight -> isnan(logweight) || logweight == Inf,
        |,
        logweights;
        init=false,
    )
    _record_device_scalar_transfer!(transfers, logweights, Bool)
    has_invalid && throw(ArgumentError("log weights may not contain NaN or +Inf"))
    return nothing
end

_validate_provenance(::NamedTuple{(),Tuple{}}, sample_count) = nothing

function _validate_provenance(provenance::NamedTuple, sample_count)
    device = _validate_numeric_storage(provenance, "provenance")
    _sample_count(provenance) == sample_count || throw(
        ArgumentError("provenance and sample counts must match"),
    )
    return device
end

function _require_aligned_storage_device(sample_device, logweight_device, provenance_device)
    devices = isnothing(provenance_device) ?
              (sample_device, logweight_device) :
              (sample_device, logweight_device, provenance_device)
    all(==(first(devices)), devices) || throw(
        ArgumentError("samples, log weights, and provenance must use the same device"),
    )
    return nothing
end

function _validate_diagnostics(diagnostics::NamedTuple)
    foreach(_validate_diagnostic_value, values(diagnostics))
    return nothing
end

function _validate_diagnostic_value(value::NamedTuple)
    return _validate_diagnostics(value)
end

function _validate_diagnostic_value(value::Tuple)
    foreach(_validate_diagnostic_value, value)
    return nothing
end

function _validate_diagnostic_value(value::AbstractArray)
    Base.require_one_based_indexing(value)
    T = eltype(value)
    _safe_diagnostic_leaf_type(T) || throw(
        ArgumentError(
            "diagnostic arrays must have a concrete immutable scalar element type",
        ),
    )
    return nothing
end

function _validate_diagnostic_value(value::_ResultTransferCounter)
    value.count >= 0 && value.bytes >= 0 || throw(
        ArgumentError("diagnostic transfer count and bytes must be nonnegative"),
    )
    for reason in fieldnames(_ReportedTransferReasons)
        record = getfield(value.reasons, reason)
        record.count >= 0 && record.bytes >= 0 || throw(
            ArgumentError(
                "diagnostic reason transfer count and bytes must be nonnegative",
            ),
        )
    end
    return nothing
end

function _validate_diagnostic_value(value)
    _safe_diagnostic_leaf_type(typeof(value)) || throw(
        ArgumentError(
            "diagnostic values must be immutable scalars, arrays of such scalars, tuples, or named tuples",
        ),
    )
    return nothing
end

function _safe_diagnostic_leaf_type(::Type{T}) where {T}
    isconcretetype(T) || return false
    T <: AbstractString || T <: Symbol || T <: Char || T <: Missing ||
        T <: Nothing || return T <: Number && !ismutabletype(T)
    return true
end

Base.length(result::_AbstractWeightedSamples) = length(result.logweights)
Base.firstindex(::_AbstractWeightedSamples) = 1
Base.lastindex(result::_AbstractWeightedSamples) = length(result)
Base.IteratorSize(::Type{<:_AbstractWeightedSamples}) = Base.HasLength()
Base.IteratorEltype(::Type{<:_AbstractWeightedSamples}) = Base.HasEltype()
Base.eltype(::Type{<:_AbstractWeightedSamples{R}}) where {R} = R

@inline function _result_record(samples, logweights, provenance, sample_index)
    return (
        sample=_sample_at(samples, sample_index),
        logweight=logweights[sample_index],
        provenance=_provenance_at(provenance, sample_index),
    )
end

function _result_record_type(samples, logweights, provenance)
    R = Base.promote_op(
        _result_record,
        typeof(samples),
        typeof(logweights),
        typeof(provenance),
        Int,
    )
    isconcretetype(R) || error("could not infer the logical result record type")
    return R
end

function Base.getindex(
    result::_AbstractWeightedSamples{R},
    sample_index::Integer,
)::R where {R}
    _require_host_result_access(result)
    checkbounds(result.logweights, sample_index)
    return _result_record(
        result.samples,
        result.logweights,
        result.provenance,
        sample_index,
    )
end

function _require_host_result_access(result::_AbstractWeightedSamples)
    _is_host_storage(result.logweights) || throw(
        ArgumentError(
            "scalar indexing and iteration are unavailable for device-resident " *
            "weighted samples; transfer the result to CPU first",
        ),
    )
    return nothing
end

_provenance_at(::NamedTuple{(),Tuple{}}, sample_index) = NamedTuple()
_provenance_at(provenance::NamedTuple, sample_index) =
    _sample_at(provenance, sample_index)

function Base.iterate(result::WeightedSamples)
    return (result[1], 2)
end

function Base.iterate(result::WeightedSampleView)
    if length(result) == 0
        _require_host_result_access(result)
        return nothing
    end
    return (result[1], 2)
end

function Base.iterate(result::_AbstractWeightedSamples, state::Int)
    _require_host_result_access(result)
    state > length(result) && return nothing
    return (result[state], state + 1)
end

function Base.getindex(
    result::_AbstractWeightedSamples,
    sample_indices::AbstractRange{<:Integer},
)
    return _weighted_sample_view(result, sample_indices)
end

function Base.getindex(
    result::_AbstractWeightedSamples,
    sample_indices::AbstractRange{Bool},
)
    throw(ArgumentError("Boolean ranges are not valid result selectors"))
end

function Base.getindex(
    result::_AbstractWeightedSamples,
    sample_indices::AbstractVector{<:Integer},
)
    Base.require_one_based_indexing(sample_indices)
    frozen_indices = copy(sample_indices)
    return _weighted_sample_view(result, frozen_indices)
end

function Base.getindex(
    result::_AbstractWeightedSamples,
    sample_mask::AbstractVector{Bool},
)
    length(sample_mask) == length(result) || throw(BoundsError(result, sample_mask))
    Base.require_one_based_indexing(sample_mask)
    frozen_mask = copy(sample_mask)
    return _weighted_sample_view(result, frozen_mask)
end

function _weighted_sample_view(result, sample_indices)
    viewed_samples = _sample_view(result.samples, sample_indices)
    viewed_logweights = view(result.logweights, sample_indices)
    viewed_provenance = _provenance_view(result.provenance, sample_indices)
    return _new_weighted_sample_view(
        viewed_samples,
        viewed_logweights,
        viewed_provenance,
        _result_transfers(result),
        _logtarget_view(result.logtargets, sample_indices),
        _retained_view(result.retained, sample_indices),
    )
end

_result_transfers(result::WeightedSamples) = result.diagnostics.transfers
_result_transfers(result::WeightedSampleView) = result.transfers

_sample_view(samples::AbstractVector, sample_indices) = view(samples, sample_indices)
_sample_view(samples::AbstractMatrix, sample_indices) = view(samples, :, sample_indices)

function _sample_view(samples::NamedTuple, sample_indices)
    viewed_values = map(
        samples_leaf -> _sample_view(samples_leaf, sample_indices),
        values(samples),
    )
    return NamedTuple{keys(samples)}(viewed_values)
end

_provenance_view(::NamedTuple{(),Tuple{}}, sample_indices) = NamedTuple()
_provenance_view(provenance::NamedTuple, sample_indices) =
    _sample_view(provenance, sample_indices)

function _require_independent_draws(result)
    d = result.diagnostics
    get(d, :method, :importance_sampling) === :importance_sampling &&
        get(d, :mis_scheme, :random_mixture) === :random_mixture ||
        throw(ArgumentError("this sampling design requires independent runs for MCSE"))
    length(result) >= 2 || throw(ArgumentError("MCSE requires at least two draws"))
end

"""
    lognormalizer(result::WeightedSamples; mcse=false)
    lognormalizer(runs::AbstractVector{<:WeightedSamples}; mcse=false)

Return `logsumexp(result.logweights) - log(length(result))`, the log of the
plain-importance-sampling normalizer estimate.

This is Bayesian log evidence only if the supplied target retains every
required normalizing constant. It returns `-Inf` when all raw weights are zero.
It is unavailable on [`WeightedSampleView`](@ref), which is not a complete
estimator. Device reductions transfer only scalar summaries.

With `mcse=true`, return `(; logZ, mcse)`. The delta-method standard error of
`logZ` equals the estimated relative standard error of the linear estimate.
It requires at least two independent draws with finite weight variance from
plain IS or [`RandomMixture`](@ref). For manually constructed samples the
caller assumes independence. Zero total weight gives no log-scale error.

For any design, pass independent complete runs of the same experiment.
Average their normalizer estimates on the linear scale with equal weight
per run. The error uses variation between runs and does not measure bias.
"""
Base.@constprop :aggressive lognormalizer(result::WeightedSamples; mcse::Bool=false) =
    _lognormalizer(result, Val(mcse))

function _lognormalizer(result, ::Val{MCSE}) where {MCSE}
    MCSE && _require_independent_draws(result)
    return _with_backend_device(_storage_device(result.logweights)) do
        a = _result_logsumexp_accumulator(result)
        MCSE && return _logmean_with_error(result.logweights, a, _result_transfers(result))
        return _finish_logsumexp(a) - log(typeof(a.maximum)(length(result)))
    end
end

Base.@constprop :aggressive lognormalizer(runs::AbstractVector{<:WeightedSamples}; mcse::Bool=false) =
    _run_lognormalizer(runs, Val(mcse))

function _run_lognormalizer(runs, ::Val{MCSE}) where {MCSE}
    isempty(runs) && throw(ArgumentError("at least one run is required"))
    # Remove the common offset before applying each run's sample count.
    parts = map(runs) do run
        _with_backend_device(_storage_device(run.logweights)) do
            part = _result_logsumexp_accumulator(run)
            avg = part.scaled_sum / length(run)
            shift = avg > 0.5 ?
                log1p(_mean_deviation(run.logweights, part, _result_transfers(run))) : log(avg)
            (part.maximum, shift)
        end
    end
    peak = maximum(first, parts)
    if peak == -Inf
        MCSE && throw(AllZeroWeightsError())
        return peak
    end
    logs = map(p -> (p[1] - peak) + p[2], parts)
    a = _logsumexp_accumulator(logs)
    MCSE || return peak + (a.maximum + log(a.scaled_sum / length(runs)))
    estimate = _logmean_with_error(logs, a, nothing)
    return (logZ=peak + estimate.logZ, mcse=estimate.mcse)
end

function _mean_deviation(logs, a::_LogSumExpAccumulator{T}, transfers) where {T}
    center = sum(x -> expm1(T(x) - a.maximum), logs) / length(logs)
    isnothing(transfers) || _record_device_scalar_transfer!(transfers, logs, T)
    return center
end

function _logmean_with_error(logs, a::_LogSumExpAccumulator{T}, transfers) where {T}
    n = length(logs)
    n >= 2 || throw(ArgumentError("MCSE requires at least two independent estimates"))
    a.maximum == -Inf && throw(AllZeroWeightsError())
    # Center expm1 rather than exp to retain differences between nearly equal weights.
    center = _mean_deviation(logs, a, transfers)
    logZ = a.maximum + (center > -0.5 ? log1p(center) : log(a.scaled_sum / n))
    iszero(center) && return (; logZ, mcse=zero(T))
    squares = sum(x -> abs2((expm1(T(x) - a.maximum) - center) / center), logs)
    isnothing(transfers) || _record_device_scalar_transfer!(transfers, logs, T)
    mcse = -center * sqrt(squares * (T(n) / (n - 1))) / a.scaled_sum
    return (; logZ, mcse)
end

function lognormalizer(::WeightedSampleView; mcse::Bool=false)
    throw(
        ArgumentError(
            "lognormalizer is unavailable on a view because it is not a complete estimator",
        ),
    )
end

"""
    normalized_weights(result)

Derive an array of weights that sums to one from a complete result or
descriptive view.

The raw `result.logweights` remain unchanged. If every raw log weight is
`-Inf`, throw [`AllZeroWeightsError`](@ref) rather than inventing uniform
weights. For a device-resident result, the returned weight array stays on the
same device.
Float16 log weights use Float32 accumulation and normalized output.
"""
function normalized_weights(result::_AbstractWeightedSamples)
    return _with_backend_device(_storage_device(result.logweights)) do
        accumulator = _result_logsumexp_accumulator(result)
        accumulator.maximum == -Inf && throw(AllZeroWeightsError())
        return _normalized_weights(result.logweights, accumulator.maximum, accumulator.scaled_sum)
    end
end

_normalized_weights(logweights, maximum_logweight, scaled_sum) =
    exp.(logweights .- maximum_logweight) .* inv(scaled_sum)

function _result_logsumexp_accumulator(result::_AbstractWeightedSamples)
    accumulator = _logsumexp_accumulator(result.logweights)
    _record_device_scalar_transfer!(
        _result_transfers(result),
        result.logweights,
        typeof(accumulator),
    )
    return accumulator
end

function _logsumexp_accumulator(logweights::AbstractArray{T}) where {T}
    A = promote_type(T, Float32)
    neutral = _LogSumExpAccumulator(A(-Inf), zero(A))
    if _is_host_storage(logweights)
        maximum_logweight = A(maximum(logweights; init=T(-Inf)))
        maximum_logweight == -Inf && return neutral
        total = sum(value -> exp(A(value) - maximum_logweight), logweights)
        return _LogSumExpAccumulator(maximum_logweight, total)
    end
    return AcceleratedKernels.mapreduce(
        _logsumexp_accumulator, _merge_logsumexp_accumulators, logweights;
        init=neutral, neutral,
    )
end
