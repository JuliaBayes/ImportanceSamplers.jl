@inline function _native_inverse_sample!(
    coordinates,
    offset,
    sample::T,
    ::_NoSampleTransform,
) where {T<:_NativeGaussianFloat}
    @inbounds coordinates[offset] = sample
    return zero(T), UInt16(0)
end

@inline function _native_copy_coordinates!(coordinates, offset, sample::AbstractVector{T}) where {T}
    for index in eachindex(sample)
        @inbounds coordinates[offset + index - 1] = sample[index]
    end
    return zero(T), UInt16(0)
end

@inline _native_inverse_sample!(
    coordinates,
    offset,
    sample::AbstractVector,
    ::Union{_NoSampleTransform,IdentityTransform},
) = _native_copy_coordinates!(coordinates, offset, sample)

@inline function _native_inverse_sample!(
    coordinates,
    offset,
    sample::T,
    transform::_NativeScalarTransform,
) where {T<:_NativeGaussianFloat}
    coordinate, logabsjac, reason = _native_inverse_with_logjac(transform, sample)
    @inbounds coordinates[offset] = coordinate
    return logabsjac, reason
end

@inline function _native_inverse_sample!(
    coordinates,
    offset,
    sample::AbstractVector,
    transform::SimplexTransform,
)
    return _native_simplex_inverse!(coordinates, offset, transform, sample)
end

@inline function _native_inverse_flat_block!(coordinates, offset, sample, block::_LocatedTransform)
    return _native_inverse_sample!(
        coordinates,
        offset + first(_selector_indices(block.location)) - 1,
        sample,
        block.transform,
    )
end

@inline _native_inverse_flat_blocks!(coordinates, offset, ::Tuple{}, ::Tuple{}) =
    (zero(eltype(coordinates)), UInt16(0))

@inline function _native_inverse_flat_blocks!(coordinates, offset, samples, blocks)
    logabsjac, reason = _native_inverse_flat_block!(
        coordinates,
        offset,
        first(samples),
        first(blocks),
    )
    iszero(reason) || return logabsjac, reason
    tail_logabsjac, tail_reason = _native_inverse_flat_blocks!(
        coordinates,
        offset,
        Base.tail(samples),
        Base.tail(blocks),
    )
    return logabsjac + tail_logabsjac, tail_reason
end

@inline function _native_inverse_sample!(
    coordinates,
    offset,
    sample::NamedTuple,
    layout::_FlatTransformLayout,
)
    return _native_inverse_flat_blocks!(
        coordinates,
        offset,
        values(sample),
        values(layout.blocks),
    )
end

@inline function _native_generated_logdensity(
    base,
    transform,
    sample,
    coordinates,
    offset,
    exponents,
)
    logabsjac, reason = _native_inverse_sample!(coordinates, offset, sample, transform)
    iszero(reason) || return base.lognormalizer, _NATIVE_PROPOSAL_INVALID
    logdensity = _native_proposal_logdensity!(base, coordinates, offset,
        () -> _native_range_logradius!(base, transform, sample, coordinates, offset, exponents))
    return logdensity - logabsjac, UInt16(0)
end

function _native_range_logradius!(base, transform, sample, coordinates, offset, exponents)
    # The ordinary in-place solve consumed the base coordinates. Restore only on failure.
    _native_inverse_sample!(coordinates, offset, sample, transform)
    dimension = _gaussian_dimension(base.location)
    sample_at = i -> coordinates[offset + i - 1]
    location_at = i -> _packed_sample_coordinate(base.location, i)
    if base.scale isa _FactorGaussianScale
        indices = offset:(offset + dimension - 1)
        return _factor_range_logradius!(view(coordinates, indices), view(exponents, indices),
            dimension, sample_at, location_at, (i,j) -> base.scale.factor[i,j])
    end
    scale_at = base.scale isa _SphericalGaussianScale ?
               (_ -> base.scale.scale) : (i -> base.scale.scales[i])
    return _diagonal_range_logradius(dimension, sample_at, location_at, scale_at)
end

struct _ScaledNormals{A,T}
    values::A
    multiplier::T
end

@inline function _native_draw_inputs(base, normals, uniforms, offset, slot)
    multiplier, reason = _native_radial_multiplier(base, normals, uniforms, offset, slot)
    return _ScaledNormals(normals, multiplier), reason
end

@inline _native_sample_coordinate(base, inputs, offset, coordinate) =
    _gaussian_coordinate(base.location, base.scale, inputs, offset, coordinate)

_native_scalar_layout(base::_NativeRadialProposal) = base.location isa _NativeGaussianFloat

@inline Base.getindex(normals::_ScaledNormals, index) =
    @inbounds(normals.values[index]) * normals.multiplier

@inline _native_radial_multiplier(proposal, normals, uniforms, offset, slot) =
    _radial_multiplier_at(proposal, normals, uniforms, offset,
        (slot - 1) * _native_uniform_stride(proposal))

@inline _radial_multiplier_at(::_GaussianProposal, normals, uniforms, offset, uniform_offset) =
    (one(eltype(normals)), UInt16(0))

@inline function _radial_multiplier_at(
    proposal::_StudentTProposal,
    normals,
    uniforms,
    offset,
    uniform_offset,
)
    dof = proposal.family.dof
    dimension = _gaussian_dimension(proposal.location)
    return _student_t_radial_multiplier(dof, normals, uniforms,
        offset + dimension, uniform_offset)
end

@inline function _student_t_radial_multiplier(dof, normals, uniforms, offset, uniform_offset)
    # Cauchy buffers omit uniforms; keep the gamma branch out of device code.
    if uniforms isa Nothing || isone(dof)
        denominator = abs(@inbounds normals[offset])
        isfinite(denominator) && denominator > zero(dof) ||
            return zero(dof), _NATIVE_PROPOSAL_DRAW_EXHAUSTED
        return inv(denominator), UInt16(0)
    end

    shape = dof / typeof(dof)(2)
    gamma, reason = _buffered_unit_gamma(shape, normals, uniforms, offset - 1, uniform_offset)
    iszero(reason) || return zero(shape), reason
    return sqrt(dof / (typeof(dof)(2) * gamma)), UInt16(0)
end

@inline function _buffered_unit_gamma(shape::T, normals, uniforms, normal_offset, uniform_offset) where {T}
    adjusted = shape < one(T) ? shape + one(T) : shape
    offset, coefficient = _gamma_parameters(adjusted)
    for attempt in 1:_GAMMA_DRAW_ATTEMPTS
        gamma, accepted = _gamma_candidate(offset, coefficient,
            normals[normal_offset + attempt], uniforms[uniform_offset + attempt])
        accepted || continue
        shape < one(T) && (gamma *= uniforms[uniform_offset + _GAMMA_DRAW_ATTEMPTS + 1]^inv(shape))
        isfinite(gamma) && gamma > zero(T) || break
        return gamma, UInt16(0)
    end
    return zero(T), _NATIVE_PROPOSAL_DRAW_EXHAUSTED
end

_prepare_mis_normals!(normals, ::Nothing, bank, assignments, failures, execution) = nothing

@kernel function _scale_mis_normals_kernel!(normals, radial_normals, radial_uniforms,
    family, assignments, failures, dimension)
    sample = @index(Global, Linear)
    dof = _radial_family_at(family, assignments[sample]).dof
    multiplier, reason = _student_t_radial_multiplier(dof, radial_normals,
        radial_uniforms, (sample - 1) * _radial_normal_stride(family) + 1,
        (sample - 1) * _radial_uniform_stride(family))
    if !iszero(reason)
        _record_native_failure!(failures, sample, 0, reason)
        multiplier = oftype(multiplier, NaN)
    end
    offset = (sample - 1) * dimension
    for coordinate in 1:dimension
        normals[offset + coordinate] *= multiplier
    end
end

function _prepare_mis_normals!(normals, radial::NamedTuple, bank, assignments,
    failures, execution)
    backend = KernelAbstractions.get_backend(normals)
    kernel = _scale_mis_normals_kernel!(backend)
    kernel(normals, radial.normal, isempty(radial.uniform) ? nothing : radial.uniform,
        bank.family, assignments,
        failures, _mis_draw_stride(bank); ndrange=length(assignments),
        workgroupsize=_native_workgroupsize(execution, length(assignments)))
    KernelAbstractions.synchronize(backend)
    return nothing
end

@inline function _native_proposal_coordinate(
    base::Union{_GaussianProposal,_StudentTProposal},
    normals,
    offset,
    coordinate,
    proposal_slot,
)
    return _native_sample_coordinate(base, normals, offset, coordinate)
end

@inline function _native_proposal_coordinate(
    bank::_PackedDiagonalBank,
    normals,
    offset,
    coordinate,
    proposal_slot,
)
    return _gaussian_affine_coordinate(
        @inbounds(bank.locations[coordinate, proposal_slot]),
        @inbounds(bank.scales[coordinate, proposal_slot]),
        @inbounds(normals[offset + coordinate - 1]),
    )
end

@inline function _native_proposal_coordinate(
    bank::_PackedFactorBank,
    normals,
    offset,
    coordinate,
    proposal_slot,
)
    value = @inbounds bank.locations[coordinate, proposal_slot]
    for column in 1:coordinate
        value += @inbounds(
            bank.factors[coordinate, column, proposal_slot] *
            normals[offset + column - 1]
        )
    end
    return value
end

@inline _packed_sample_coordinate(sample::Real, coordinate) = sample
@inline _packed_sample_coordinate(sample::AbstractVector, coordinate) =
    @inbounds sample[coordinate]

@inline _packed_gaussian_location(bank::_PackedFactorBank, row, slot) =
    @inbounds bank.locations[row, slot]
@inline _packed_gaussian_location(history::_FactorProposalHistory, row, slot) =
    @inbounds history.means[row, slot]
@inline _packed_gaussian_factor(bank::_PackedFactorBank, row, column, slot) =
    @inbounds bank.factors[row, column, slot]
@inline _packed_gaussian_factor(history::_FactorProposalHistory, row, column, slot) =
    @inbounds history.factors[row, column, slot]
@inline _packed_gaussian_lognormalizer(bank::_PackedFactorBank, slot) =
    @inbounds bank.lognormalizers[slot]
@inline _packed_gaussian_lognormalizer(history::_FactorProposalHistory, slot) =
    @inbounds history.lognormalizers[slot]

_factor_batch_locations(bank::_PackedFactorBank) = bank.locations
_factor_batch_locations(history::_FactorProposalHistory) = history.means
_factor_batch_factors(bank::_PackedFactorBank) = bank.factors
_factor_batch_factors(history::_FactorProposalHistory) = history.factors

_factor_batch_location(proposal::_NativeRadialProposal, proposal_slot) =
    proposal.location
_factor_batch_factor(proposal::_NativeRadialProposal, proposal_slot) =
    proposal.scale.factor
_factor_batch_lognormalizers(bank::_PackedFactorBank) =
    bank.lognormalizers
_factor_batch_lognormalizers(history::_FactorProposalHistory) =
    history.lognormalizers
_factor_batch_lognormalizers(proposal::_NativeRadialProposal) =
    proposal.lognormalizer
_factor_batch_exponent_bound(proposal::_NativeRadialProposal, slot) =
    _scale_exponent_bound(proposal.scale)
_factor_batch_exponent_bound(source, slot) =
    _exponent_bound_at(source.exponent_bounds, slot)

@inline _packed_radial_logdensity(source, slot, squared_radius, coordinate_at, logradius_at, range_risk=false) =
    _radial_logdensity(_radial_family_at(source.family, slot),
        _packed_gaussian_lognormalizer(source, slot), squared_radius, _mis_dimension(source),
        coordinate_at, logradius_at, range_risk)

_factor_batch_location(source, proposal_slot) =
    view(_factor_batch_locations(source), :, proposal_slot)
_factor_batch_factor(source, proposal_slot) =
    view(_factor_batch_factors(source), :, :, proposal_slot)

function _factor_batch_draw!(samples, normals, bank, proposal_slot)
    factor = _factor_batch_factor(bank, proposal_slot)
    location = _factor_batch_location(bank, proposal_slot)
    LinearAlgebra.mul!(samples, factor, normals)
    samples .+= reshape(location, :, 1)
    return samples
end

function _factor_batch_solve!(scratch, samples, source, slot)
    factor = _factor_batch_factor(source, slot)
    location = _factor_batch_location(source, slot)
    scratch .= samples .- reshape(location, :, 1)
    LinearAlgebra.ldiv!(LinearAlgebra.LowerTriangular(factor), scratch)
    return scratch
end

function _factor_batch_solve!(scratch::_RangeSolveScratch, samples, source, slot)
    values = _factor_batch_solve!(scratch.values, samples, source, slot)
    return _RangeSolveScratch(values, scratch.exponents)
end

_factor_batch_supported(device) = false
_factor_batch_supported(::MLDataDevices.AbstractCPUDevice) = true
_resolved_factor_execution(::MLDataDevices.AbstractCPUDevice, ::_DefaultFactorExecution) =
    FusedFactorExecution()
_resolved_factor_execution(device, ::_DefaultFactorExecution) =
    _factor_batch_supported(device) ? BatchedFactorExecution() :
    FusedFactorExecution()
_resolved_factor_execution(device, factor_execution) = factor_execution
_factor_execution_name(device, ::_DefaultFactorExecution) =
    _factor_execution_name(
        _resolved_factor_execution(device, _DefaultFactorExecution()),
    )
_factor_execution_name(device, factor_execution) =
    _factor_execution_name(factor_execution)
_use_factor_batch_path(device, source, ::FusedFactorExecution) = false
_use_factor_batch_path(device, source, ::BatchedFactorExecution) =
    _factor_batch_supported(device)
_use_factor_batch_path(device, source, ::_DefaultFactorExecution) =
    _use_factor_batch_path(
        device,
        source,
        _resolved_factor_execution(device, _DefaultFactorExecution()),
    )

@inline function _packed_gaussian_logdensity!(
    bank::Union{_PackedFactorBank,_FactorProposalHistory},
    sample,
    proposal_slot,
    solve_scratch,
    sample_index,
)
    T = eltype(bank.lognormalizers)
    values = _solve_values(solve_scratch)
    squared_radius = zero(T)
    for row in 1:_mis_dimension(bank)
        standardized = _packed_sample_coordinate(sample, row) -
                       _packed_gaussian_location(bank, row, proposal_slot)
        for column in 1:(row - 1)
            standardized -= @inbounds(
                _packed_gaussian_factor(bank, row, column, proposal_slot) *
                values[column, sample_index]
            )
        end
        standardized /= _packed_gaussian_factor(
            bank,
            row,
            row,
            proposal_slot,
        )
        @inbounds values[row, sample_index] = standardized
        squared_radius += abs2(standardized)
    end
    if !isfinite(squared_radius)
        squared_radius = _repair_factor_squared_radius!(view(values, :, sample_index),
            squared_radius, _mis_dimension(bank), i -> _packed_sample_coordinate(sample, i),
            i -> _packed_gaussian_location(bank, i, proposal_slot),
            (i,j) -> _packed_gaussian_factor(bank, i, j, proposal_slot))
    end
    return _packed_radial_logdensity(bank, proposal_slot, squared_radius,
        coordinate -> values[coordinate, sample_index],
        () -> _packed_factor_range_logradius!(bank, sample, proposal_slot, solve_scratch, sample_index),
        _factor_range_risk(_exponent_bound_at(bank.exponent_bounds, proposal_slot), eltype(values)))
end

function _packed_factor_range_logradius!(source, sample, slot, scratch, sample_index)
    values = _solve_values(scratch)
    return _factor_range_logradius!(view(values, :, sample_index),
        view(_solve_exponents(scratch), :, sample_index), size(values, 1),
        i -> _packed_sample_coordinate(sample, i),
        i -> _packed_gaussian_location(source, i, slot),
        (i,j) -> _packed_gaussian_factor(source, i, j, slot))
end

function _packed_factor_range_logradius!(
    source::_NativeRadialProposal,
    sample,
    slot,
    scratch,
    sample_index,
)
    values = _solve_values(scratch)
    return _factor_range_logradius!(
        view(values, :, sample_index),
        view(_solve_exponents(scratch), :, sample_index),
        size(values, 1),
        i -> sample[i],
        i -> source.location[i],
        (i, j) -> source.scale.factor[i, j],
    )
end

@inline function _factor_batch_logdensity(::Type{T}, source, samples, scratch, slot, sample_index) where {T}
    values = _solve_values(scratch)
    squared_radius = zero(T)
    for coordinate in axes(values, 1)
        squared_radius += abs2(values[coordinate, sample_index])
    end
    if !isfinite(squared_radius)
        location = _factor_batch_location(source, slot)
        factor = _factor_batch_factor(source, slot)
        squared_radius = _repair_factor_squared_radius!(view(values, :, sample_index),
            squared_radius, size(values, 1), i -> samples[i, sample_index],
            i -> location[i], (i,j) -> factor[i,j])
    end
    return _radial_logdensity(_radial_family_at(source.family, slot),
        _factor_batch_slot_value(_factor_batch_lognormalizers(source), slot),
        squared_radius, size(values, 1), i -> values[i, sample_index],
        () -> _packed_factor_range_logradius!(source, view(samples, :, sample_index),
            slot, scratch, sample_index),
        _factor_range_risk(_factor_batch_exponent_bound(source, slot), eltype(values)))
end

@inline _packed_gaussian_location(bank::_PackedDiagonalBank, coordinate, slot) =
    @inbounds bank.locations[coordinate, slot]
@inline _packed_gaussian_location(history::_ScalarProposalHistory, coordinate, slot) =
    @inbounds history.means[slot]
@inline _packed_gaussian_scale(bank::_PackedDiagonalBank, coordinate, slot) =
    @inbounds bank.scales[coordinate, slot]
@inline _packed_gaussian_scale(history::_ScalarProposalHistory, coordinate, slot) =
    @inbounds history.scales[slot]
@inline _packed_gaussian_lognormalizer(bank::_PackedDiagonalBank, slot) =
    @inbounds bank.lognormalizers[slot]
@inline _packed_gaussian_lognormalizer(history::_ScalarProposalHistory, slot) =
    @inbounds history.lognormalizers[slot]

@inline function _packed_gaussian_logdensity(
    bank::Union{_PackedDiagonalBank,_ScalarProposalHistory},
    sample,
    proposal_slot,
)
    T = eltype(bank.lognormalizers)
    squared_radius = zero(T)
    for coordinate in 1:_mis_dimension(bank)
        standardized = (
            _packed_sample_coordinate(sample, coordinate) -
            _packed_gaussian_location(bank, coordinate, proposal_slot)
        ) / _packed_gaussian_scale(bank, coordinate, proposal_slot)
        squared_radius += abs2(standardized)
    end
    return _packed_radial_logdensity(bank, proposal_slot, squared_radius,
        coordinate -> _standardized_difference(_packed_sample_coordinate(sample, coordinate),
            _packed_gaussian_location(bank, coordinate, proposal_slot),
            _packed_gaussian_scale(bank, coordinate, proposal_slot)),
        () -> _diagonal_range_logradius(_mis_dimension(bank),
            i -> _packed_sample_coordinate(sample, i),
            i -> _packed_gaussian_location(bank, i, proposal_slot),
            i -> _packed_gaussian_scale(bank, i, proposal_slot)))
end

@inline _mis_proposal_logdensity(
    ::Type{T},
    bank::_PackedDiagonalBank,
    sample,
    proposal_slot,
) where {T} = convert(T, _packed_gaussian_logdensity(bank, sample, proposal_slot))

@inline _native_sample_at(samples::AbstractVector, slot) = @inbounds samples[slot]
@inline _native_sample_at(samples::AbstractMatrix, slot) = @view samples[:, slot]

@generated function _native_sample_at(samples::NamedTuple{Names}, slot) where {Names}
    leaves = map(Names) do name
        :(_native_sample_at(getfield(samples, $(QuoteNode(name))), slot))
    end
    return :(NamedTuple{$Names}(($(leaves...),)))
end

@inline function _native_store_sample!(
    samples::AbstractVector,
    slot,
    gaussian,
    normals,
    offset,
    proposal_slot,
)
    value = _native_proposal_coordinate(
        gaussian,
        normals,
        offset,
        1,
        proposal_slot,
    )
    @inbounds samples[slot] = value
    return isfinite(value)
end

@inline function _native_store_sample!(
    samples::AbstractMatrix,
    slot,
    gaussian,
    normals,
    offset,
    proposal_slot,
)
    valid = true
    for coordinate in axes(samples, 1)
        value = _native_proposal_coordinate(
            gaussian,
            normals,
            offset,
            coordinate,
            proposal_slot,
        )
        @inbounds samples[coordinate, slot] = value
        valid &= isfinite(value)
    end
    return valid
end

@inline function _native_generate_sample!(samples, slot, base, ::_NoSampleTransform, normals, offset)
    valid = _native_store_sample!(samples, slot, base, normals, offset, 0)
    reason = valid ? UInt16(0) : _NATIVE_GENERATED_NONFINITE
    return zero(base.lognormalizer), reason, 0
end

@inline function _native_generate_sample!(
    samples,
    slot,
    base,
    transform::_NativeFusedNonidentityScalarTransform,
    normals,
    offset,
)
    coordinate = _native_sample_coordinate(base, normals, offset, 1)
    sample, logabsjac, reason = _native_transform_with_logjac(transform, coordinate)
    @inbounds samples[slot] = sample
    return logabsjac, reason, 1
end

@inline function _native_generate_sample!(samples, slot, base, ::IdentityTransform, normals, offset)
    valid = _native_store_sample!(samples, slot, base, normals, offset, 0)
    reason = valid ? UInt16(0) : _NATIVE_GENERATED_NONFINITE
    return zero(base.lognormalizer), reason, 1
end

@inline function _native_simplex_transform!(
    output,
    slot,
    transform::SimplexTransform,
    base,
    normals,
    offset,
    selector,
)
    input_dimension = transform.dimension - 1
    coordinate_sum = zero(base.lognormalizer)
    coordinate_sum_correction = zero(base.lognormalizer)
    for output_index in 1:input_dimension
        coordinate_index = first(selector) + output_index - 1
        coordinate = _native_sample_coordinate(base, normals, offset, coordinate_index)
        isfinite(coordinate) ||
            return zero(coordinate), _NATIVE_TRANSFORM_NONFINITE_INPUT
        @inbounds output[output_index, slot] = coordinate
        coordinate_sum, coordinate_sum_correction = _compensated_add(
            coordinate_sum,
            coordinate_sum_correction,
            coordinate,
        )
    end
    isfinite(coordinate_sum) ||
        return coordinate_sum, _NATIVE_TRANSFORM_NONFINITE_OUTPUT

    inverse_root_dimension, shared_coefficient =
        _simplex_embedding_constants(typeof(coordinate_sum), transform.dimension)
    maximum_logit = inverse_root_dimension * coordinate_sum
    @inbounds output[transform.dimension, slot] = maximum_logit
    for output_index in 1:input_dimension
        logit = @inbounds(output[output_index, slot]) -
                shared_coefficient * coordinate_sum
        isfinite(logit) || return logit, _NATIVE_TRANSFORM_NONFINITE_OUTPUT
        @inbounds output[output_index, slot] = logit
        maximum_logit = max(maximum_logit, logit)
    end

    exponential_sum = zero(coordinate_sum)
    exponential_sum_correction = zero(coordinate_sum)
    for output_index in 1:transform.dimension
        weight = exp(@inbounds(output[output_index, slot]) - maximum_logit)
        @inbounds output[output_index, slot] = weight
        exponential_sum, exponential_sum_correction = _compensated_add(
            exponential_sum,
            exponential_sum_correction,
            weight,
        )
    end
    isfinite(exponential_sum) ||
        return exponential_sum, _NATIVE_TRANSFORM_NONFINITE_OUTPUT

    logabsjac = typeof(coordinate_sum)(0.5) * log(typeof(coordinate_sum)(transform.dimension))
    logabsjac_correction = zero(coordinate_sum)
    for output_index in 1:transform.dimension
        weight = @inbounds(output[output_index, slot]) / exponential_sum
        weight > zero(weight) || return logabsjac, _NATIVE_TRANSFORM_OUTSIDE_SUPPORT
        @inbounds output[output_index, slot] = weight
        logabsjac, logabsjac_correction = _compensated_add(
            logabsjac,
            logabsjac_correction,
            log(weight),
        )
    end
    isfinite(logabsjac) || return logabsjac, _NATIVE_TRANSFORM_NONFINITE_LOGJAC
    return logabsjac, UInt16(0)
end

@inline function _native_generate_sample!(
    samples,
    slot,
    base,
    transform::SimplexTransform,
    normals,
    offset,
)
    logabsjac, reason = _native_simplex_transform!(
        samples,
        slot,
        transform,
        base,
        normals,
        offset,
        1:(transform.dimension - 1),
    )
    return logabsjac, reason, 1
end

@inline function _native_transform_flat_block!(
    output,
    slot,
    block::_LocatedTransform{Int},
    base,
    normals,
    offset,
)
    coordinate = _native_sample_coordinate(base, normals, offset, block.location)
    sample, logabsjac, reason =
        _native_transform_with_logjac(block.transform, coordinate)
    @inbounds output[slot] = sample
    return logabsjac, reason
end

@inline function _native_transform_flat_block!(
    output,
    slot,
    block::_LocatedTransform{<:UnitRange},
    base,
    normals,
    offset,
)
    if block.transform isa SimplexTransform
        return _native_simplex_transform!(
            output,
            slot,
            block.transform,
            base,
            normals,
            offset,
            block.location,
        )
    end
    for output_index in eachindex(block.location)
        coordinate_index = first(block.location) + output_index - 1
        coordinate = _native_sample_coordinate(base, normals, offset, coordinate_index)
        @inbounds output[output_index, slot] = coordinate
        isfinite(coordinate) ||
            return zero(coordinate), _NATIVE_TRANSFORM_NONFINITE_INPUT
    end
    return zero(base.lognormalizer), UInt16(0)
end

@inline _native_transform_flat_blocks!(::Tuple{}, ::Tuple{}, slot, base, normals, offset, block) =
    (zero(base.lognormalizer), UInt16(0), 0)

@inline function _native_transform_flat_blocks!(
    outputs,
    blocks,
    slot,
    base,
    normals,
    offset,
    block_index,
)
    logabsjac, reason = _native_transform_flat_block!(
        first(outputs),
        slot,
        first(blocks),
        base,
        normals,
        offset,
    )
    iszero(reason) || return logabsjac, reason, block_index
    tail_logabsjac, tail_reason, failed_block = _native_transform_flat_blocks!(
        Base.tail(outputs),
        Base.tail(blocks),
        slot,
        base,
        normals,
        offset,
        block_index + 1,
    )
    return logabsjac + tail_logabsjac, tail_reason, failed_block
end

@inline function _native_generate_sample!(
    samples::NamedTuple,
    slot,
    base,
    layout::_FlatTransformLayout,
    normals,
    offset,
)
    return _native_transform_flat_blocks!(
        values(samples),
        values(layout.blocks),
        slot,
        base,
        normals,
        offset,
        1,
    )
end

@kernel function _native_fused_kernel!(
    samples,
    logweights,
    failure_storage,
    uniform_buffer,
    normal_buffer,
    target,
    base,
    transform,
    exponents,
)
    slot = @index(Global, Linear)
    normal_offset = (slot - 1) * _native_normal_stride(base) + 1
    inputs, multiplier_reason = _native_draw_inputs(
        base,
        normal_buffer,
        uniform_buffer,
        normal_offset,
        slot,
    )
    if !iszero(multiplier_reason)
        _record_native_failure!(failure_storage, slot, 0, multiplier_reason)
    else
        _, reason, block = _native_generate_sample!(
            samples,
            slot,
            base,
            transform,
            inputs,
            normal_offset,
        )
        if !iszero(reason)
            _record_native_failure!(failure_storage, slot, block, reason)
        else
            sample = _native_sample_at(samples, slot)
            target_log, target_reason, target_failed = target(sample, slot)
            if target_failed
                iszero(target_reason) ||
                    _record_native_failure!(failure_storage, slot, 0, target_reason)
            else
                proposal_log, density_reason = _native_generated_logdensity(
                    base,
                    transform,
                    sample,
                    normal_buffer,
                    normal_offset,
                    exponents,
                )
                proposal_reason = iszero(density_reason) ?
                                  _native_proposal_reason(proposal_log) : density_reason
                if !iszero(proposal_reason)
                    _record_native_failure!(failure_storage, slot, 0, proposal_reason)
                else
                    logweight, logweight_reason = _subtract_logweight(
                        target_log,
                        proposal_log,
                    )
                    if iszero(logweight_reason)
                        @inbounds logweights[slot] = logweight
                    else
                        _record_native_failure!(
                            failure_storage,
                            slot,
                            0,
                            logweight_reason,
                        )
                    end
                end
            end
        end
    end
end

_native_workgroupsize(::_SerialCPUExecution, nsamples) = nsamples
_native_workgroupsize(::_ThreadedCPUExecution, nsamples) = nothing
@inline _native_workgroupsize(execution::_KernelExecution, nsamples) =
    _native_workgroupsize(execution.cpu_execution, nsamples)

# Dense Student-t kernels benefit from smaller blocks, without changing other proposals.
_native_fused_workgroupsize(backend, proposal, execution, nsamples) =
    _native_workgroupsize(execution, nsamples)
_native_fused_workgroupsize(
    ::KernelAbstractions.GPU, ::_StudentTProposal{F,L,<:_FactorGaussianScale}, execution, nsamples,
) where {F,L} = 128

_native_failure_location(::_NoSampleTransform, block) = nothing
_native_failure_location(::_NativeScalarTransform, block) = nothing
_native_failure_location(transform::SimplexTransform, block) = 1:(transform.dimension - 1)
_native_failure_location(layout::_FlatTransformLayout, block) =
    getfield(values(layout.blocks), block).location

function _throw_native_failure(snapshot, transform)
    iszero(snapshot.count) && return nothing
    bits = snapshot.reason_bits
    index = snapshot.first_logical_index
    if bits & _NATIVE_TRANSFORM_REASONS != 0
        cause = InvalidTransformError(
            _native_transform_failure_reason(bits),
            _native_failure_location(transform, snapshot.first_block),
        )
        throw(SamplerExecutionError(:proposal_draw, index, CapturedException(cause, backtrace())))
    elseif bits & _NATIVE_PROPOSAL_DRAW_EXHAUSTED != 0
        cause = ErrorException("proposal sampler exhausted its random buffer")
        throw(SamplerExecutionError(:proposal_draw, index, CapturedException(cause, backtrace())))
    elseif bits & _NATIVE_CONDITIONAL_INVALID != 0
        cause = DomainError(bits, "conditional location and scale must be finite with positive scale")
        throw(SamplerExecutionError(:proposal_draw, index, CapturedException(cause, backtrace())))
    elseif bits & _NATIVE_GENERATED_NONFINITE != 0
        cause = DomainError(bits, "generated proposal samples must contain only finite values")
        throw(SamplerExecutionError(:proposal_draw, index, CapturedException(cause, backtrace())))
    elseif bits & (_NATIVE_TARGET_NAN | _NATIVE_TARGET_POSITIVE_INFINITY) != 0
        cause = DomainError(bits, "target log density may not be NaN or +Inf")
        throw(SamplerExecutionError(:target, index, CapturedException(cause, backtrace())))
    elseif bits & _NATIVE_LOGWEIGHT_INVALID != 0
        cause = DomainError(bits, "derived log weight may not be NaN or +Inf")
        throw(SamplerExecutionError(:logweight, index, CapturedException(cause, backtrace())))
    end
    cause = DomainError(bits, "proposal log density at a generated sample may not be NaN or -Inf")
    throw(
        SamplerExecutionError(
            :proposal_logdensity,
            index,
            CapturedException(cause, backtrace()),
        ),
    )
end

_take_first_native_target_failure!(::_NoNativeTargetFailures) = nothing

function _take_first_native_target_failure!(failures::_NativeCPUTargetFailures)
    index = failures.first_index[]
    index == typemax(Int) && return nothing
    failure = checkbounds(Bool, failures.slots, index) ?
              @inbounds(failures.slots[index]) : nothing
    fill!(failures.slots, nothing)
    failures.first_index[] = typemax(Int)
    return failure
end

function _throw_native_failures(snapshot, draw_snapshot, target_failures, transform)
    target_failure = _take_first_native_target_failure!(target_failures)
    _throw_native_failure(draw_snapshot, transform)
    isnothing(target_failure) || throw(target_failure)
    return _throw_native_failure(snapshot, transform)
end

function _launch_native_fused!(
    samples,
    logweights,
    failure_record,
    uniform_buffer,
    normal_buffer,
    target,
    base,
    transform,
    execution,
    exponents,
)
    if target isa _NativeBatchTarget
        _launch_native_fused!(samples, logweights, failure_record, uniform_buffer,
            normal_buffer, _deferred_target(target), base, transform, execution, exponents)
        return _finish_batch_weights!(logweights, target.target, samples,
            failure_record.storage, execution; transform)
    end
    backend = KernelAbstractions.get_backend(normal_buffer)
    kernel = _native_fused_kernel!(backend)
    kernel(
        samples,
        logweights,
        failure_record.storage,
        iszero(length(uniform_buffer)) ? nothing : uniform_buffer,
        iszero(length(normal_buffer)) ? nothing : normal_buffer,
        target,
        base,
        transform,
        exponents;
        ndrange=length(logweights),
        workgroupsize=_native_fused_workgroupsize(backend, base, execution, length(logweights)),
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

@inline function _factor_batch_sample_finite(samples, sample_index)
    valid = true
    @inbounds for coordinate in axes(samples, 1)
        valid &= isfinite(samples[coordinate, sample_index])
    end
    return valid
end

@kernel function _native_factor_batch_finish_kernel!(
    samples,
    logweights,
    failure_storage,
    target,
    radial_multipliers,
)
    sample_index = @index(Global, Linear)
    if !(radial_multipliers isa Nothing) && isnan(radial_multipliers[1, sample_index])
        # Radial exhaustion was already recorded. Preserve that draw failure.
        nothing
    elseif !_factor_batch_sample_finite(samples, sample_index)
        _record_native_failure!(
            failure_storage,
            sample_index,
            0,
            _NATIVE_GENERATED_NONFINITE,
        )
    else
        target_log, target_reason, target_failed = target(
            _native_sample_at(samples, sample_index),
            sample_index,
        )
        if target_failed
            iszero(target_reason) || _record_native_failure!(
                failure_storage,
                sample_index,
                0,
                target_reason,
            )
        else
            proposal_log = @inbounds logweights[sample_index]
            reason = _native_proposal_reason(proposal_log)
            if iszero(reason)
                value, reason = _subtract_logweight(target_log, proposal_log)
                iszero(reason) && (@inbounds logweights[sample_index] = value)
            end
            iszero(reason) || _record_native_failure!(
                failure_storage,
                sample_index,
                0,
                reason,
            )
        end
    end
end

@kernel function _native_factor_radial_kernel!(normals, uniforms, base, failures)
    sample = @index(Global, Linear)
    dimension = _gaussian_dimension(base.location)
    offset = (sample - 1) * _native_normal_stride(base) + 1
    multiplier, reason = _native_radial_multiplier(base, normals, uniforms, offset, sample)
    if !iszero(reason)
        _record_native_failure!(failures, sample, 0, reason)
        multiplier = oftype(multiplier, NaN)
    end
    normals[offset+dimension] = multiplier
end

function _native_factor_normals!(
    normals,
    uniforms,
    base::_GaussianProposal,
    count,
    failures,
    execution,
)
    reshape(normals, _gaussian_dimension(base.location), count)
end

function _native_factor_normals!(
    normals,
    uniforms,
    base::_StudentTProposal,
    count,
    failures,
    execution,
)
    backend = KernelAbstractions.get_backend(normals)
    # A dense matrix permits BLAS dispatch instead of generic strided GPU matmul.
    scaled = similar(normals, _gaussian_dimension(base.location), count)
    kernel = _native_factor_radial_kernel!(backend)
    kernel(
        normals,
        isempty(uniforms) ? nothing : uniforms,
        base,
        failures;
        ndrange = count,
        workgroupsize = _native_workgroupsize(execution, count),
    )
    KernelAbstractions.synchronize(backend)
    dimension = _gaussian_dimension(base.location)
    buffered = reshape(normals, _native_normal_stride(base), count)
    scaled .= view(buffered, 1:dimension, :) .* view(buffered, (dimension+1):(dimension+1), :)
    return scaled
end

function _launch_native_factor_batch!(
    samples,
    logweights,
    failure_record,
    normal_buffer,
    target,
    base,
    execution;
    uniform_buffer = nothing,
    range_exponents = nothing,
)
    if target isa _NativeBatchTarget
        _launch_native_factor_batch!(
            samples,
            logweights,
            failure_record,
            normal_buffer,
            _deferred_target(target),
            base,
            execution;
            uniform_buffer,
            range_exponents,
        )
        return _finish_batch_weights!(
            logweights,
            target.target,
            samples,
            failure_record.storage,
            execution,
        )
    end
    sample_count = length(logweights)
    dimension = _gaussian_dimension(base.location)
    normals = _native_factor_normals!(
        normal_buffer,
        uniform_buffer,
        base,
        sample_count,
        failure_record.storage,
        execution,
    )
    radial_multipliers =
        base isa _StudentTProposal ?
        view(
            reshape(normal_buffer, _native_normal_stride(base), sample_count),
            (dimension+1):(dimension+1),
            :,
        ) : nothing
    _factor_batch_draw!(samples, normals, base, 1)
    exponents =
        isnothing(range_exponents) ? nothing :
        view(reshape(range_exponents, _native_normal_stride(base), sample_count), 1:dimension, :)
    fill!(logweights, eltype(logweights)(-Inf))
    _launch_factor_batch_logmixture!(
        logweights,
        _range_scratch(normals, exponents),
        samples,
        base,
        1,
        zero(eltype(logweights)),
        failure_record.storage,
        execution,
        nothing,
        nothing,
        nothing,
    )
    backend = KernelAbstractions.get_backend(normal_buffer)
    finish_kernel = _native_factor_batch_finish_kernel!(backend)
    finish_kernel(
        samples,
        logweights,
        failure_record.storage,
        target,
        radial_multipliers;
        ndrange = sample_count,
        workgroupsize = _native_workgroupsize(execution, sample_count),
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

function _use_native_factor_batch_path(
    device,
    base,
    transform,
    factor_execution,
)
    return transform isa Union{_NoSampleTransform,IdentityTransform} &&
           base isa _NativeRadialProposal &&
           base.scale isa _FactorGaussianScale &&
           _use_factor_batch_path(device, base, factor_execution)
end
