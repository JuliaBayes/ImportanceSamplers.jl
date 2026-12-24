# Pad only the latent axis, so proposals of different ranks share a draw stride.
function _prepare_static_mis_bank(bank::ProposalBank{<:AbstractVector{<:_LowRankProposal}})
    ids, logmasses, cdf = _prepare_active_proposal_metadata(bank)
    eltype(logmasses) <: _NativeGaussianFloat ||
        return _prepare_generic_active_proposal_bank(bank, ids, logmasses, cdf)
    qs = view(bank.proposals, ids)
    _validate_radial_bank_family(qs)
    q = first(qs)
    d, k = length(q.location), length(ids)
    r = maximum(p -> size(p.U, 2), qs)
    T = eltype(q.location)
    loc = Matrix{T}(undef, d, k)
    σ, diag = similar(loc), similar(loc)
    U = zeros(T, d, r, k)
    basis = all(p -> p.basis === p.U, qs) ? U : zero(U)
    gains = zero(U)
    for (j, p) in enumerate(qs)
        eltype(p.location) === T && length(p.location) == d ||
            throw(ArgumentError("low-rank proposals must share dimension and precision"))
        loc[:, j] = p.location
        σ[:, j] = p.scales
        diag[:, j] = p.diagonal
        cols = axes(p.U, 2)
        U[:, cols, j] = p.U
        basis === U || (basis[:, cols, j] = p.basis)
        gains[:, cols, j] = p.gains
    end
    return _PackedLowRankBank(loc, σ, U, basis, diag, gains,
        [p.lognormalizer for p in qs], _packed_family(qs), logmasses, cdf, ids)
end

function _prepare_population_bank(b::ProposalBank{<:AbstractVector{<:_LowRankProposal}})
    eltype(b.masses) <: _NativeGaussianFloat ||
        throw(ArgumentError("population adaptation requires Float32 or Float64 masses"))
    return _prepare_static_mis_bank(b)
end
_accelerator_proposal_limit(::ProposalBank{<:AbstractVector{<:_LowRankProposal}}) = nothing
_independent_source_precision(q::_LowRankProposal, state) = eltype(q.location)
_independent_source_precision(b::ProposalBank{<:AbstractVector{<:_LowRankProposal}}, state) =
    eltype(first(b.proposals).location)
_copy_dm_pmc_active_proposal(device, q::_LowRankProposal) = _copy_to_device(device, q)
_active_proposal_count(b::_PackedLowRankBank) = size(b.locations, 2)
_mis_draw_stride(b::_PackedLowRankBank) = _mis_dimension(b) + size(b.U, 2)
_allocate_mis_solve_scratch(prototype, b::_PackedLowRankBank, count) =
    similar(prototype, eltype(b.locations), _mis_dimension(b) + 2size(b.U, 2), count)

_population_with_locations(b::_PackedLowRankBank, locations) =
    _PackedLowRankBank(locations, b.scales, b.U, b.basis, b.diagonal, b.gains,
        b.lognormalizers, b.family, b.logmasses, b.cdf, b.proposal_ids)
_population_snapshot_proposal(q::_LowRankProposal, location) =
    _LowRankProposal(q.family, location, q.scales, q.U, q.basis, q.diagonal,
        q.gains, q.lognormalizer)

function _copy_packed_bank(device, b::_PackedLowRankBank;
                           locations=_copy_to_device(device, b.locations))
    U = _copy_to_device(device, b.U)
    basis = b.basis === b.U ? U : _copy_to_device(device, b.basis)
    return _PackedLowRankBank(locations, _copy_to_device(device, b.scales),
        U, basis,
        _copy_to_device(device, b.diagonal), _copy_to_device(device, b.gains),
        _copy_to_device(device, b.lognormalizers), _copy_to_device(device, b.family),
        _copy_to_device(device, b.logmasses), _copy_to_device(device, b.cdf),
        _copy_to_device(device, b.proposal_ids))
end

@inline function _native_proposal_coordinate(b::_PackedLowRankBank, normals, offset, i, j)
    value = b.scales[i, j] * normals[offset + i - 1]
    for k in axes(b.U, 2)
        value += b.U[i, k, j] * normals[offset + _mis_dimension(b) + k - 1]
    end
    return b.locations[i, j] + value
end

@inline function _mis_proposal_logdensity(::Type{T}, b::_PackedLowRankBank,
                                         sample, j, scratch, i) where {T}
    q = _LowRankProposal(_radial_family_at(b.family, j), view(b.locations, :, j),
        view(b.scales, :, j), view(b.U, :, :, j), view(b.basis, :, :, j),
        view(b.diagonal, :, j), view(b.gains, :, :, j), b.lognormalizers[j])
    work = view(scratch, :, i)
    correction = view(work, _mis_draw_stride(b)+1:length(work))
    return T(_low_rank_logdensity!(work, 1, correction, q, sample))
end

# Pack globals once. The locals vary with the sample and the component.
@inline function Base.getproperty(b::_PackedConditionalBank, name::Symbol)
    if name === :proposal_ids || name === :cdf || name === :logmasses || name === :lognormalizers
        return getproperty(getfield(b, :globals), name)
    end
    return getfield(b, name)
end

function _prepare_static_mis_bank(bank::ProposalBank{<:AbstractVector{<:ConditionalProposal}})
    ids, logmasses, cdf = _prepare_active_proposal_metadata(bank)
    qs = view(bank.proposals, ids)
    q = first(qs)
    if !isconcretetype(eltype(qs)) || !all(p -> p.n == q.n, qs)
        return _prepare_generic_active_proposal_bank(bank, ids, logmasses, cdf)
    end
    globals = ProposalBank(map(p -> p.globals, bank.proposals), bank.masses, _PreparedProposalToken())
    packed = _pack_native_radial_bank(globals, ids, logmasses, cdf)
    isnothing(packed) && return _prepare_generic_active_proposal_bank(bank, ids, logmasses, cdf)
    return _PackedConditionalBank(packed, map(p -> p.parameters, qs), map(p -> p.noise, qs),
        q.n, maximum(_native_normal_stride, qs), maximum(_native_uniform_stride, qs))
end

_accelerator_proposal_limit(::ProposalBank{<:AbstractVector{<:ConditionalProposal}}) = nothing
function _copy_to_device(device, bank::ProposalBank{<:AbstractVector{<:ConditionalProposal}})
    _check_conditional_precision(device, _native_fused_float_type(first(bank.proposals)))
    return device(deepcopy(bank))
end

function _copy_packed_bank(device, b::_PackedConditionalBank)
    isbitstype(eltype(b.parameters)) ||
        throw(ArgumentError("conditional bank callbacks must be isbits on accelerators"))
    _check_conditional_precision(device, eltype(b.lognormalizers))
    # Reactant traces fixed callbacks and noise laws as tuples, not arrays of structs.
    metadata = device isa MLDataDevices.ReactantDevice ? Tuple : device
    return _PackedConditionalBank(_copy_packed_bank(device, b.globals),
        metadata(b.parameters), metadata(b.noise), b.n, b.normals, b.uniforms)
end

_static_bank_parameters(b::_PackedConditionalBank) = b.globals.locations
_mis_dimension(b::_PackedConditionalBank) = _mis_dimension(b.globals) + b.n
_mis_draw_stride(b::_PackedConditionalBank) = b.normals
_active_proposal_count(b::_PackedConditionalBank) = length(b.noise)
_allocate_mis_solve_scratch(prototype, b::_PackedConditionalBank, n) =
    _allocate_mis_solve_scratch(prototype, b.globals, n)
_allocate_packed_static_mis_samples(prototype, b::_PackedConditionalBank, n) =
    similar(prototype, eltype(b.lognormalizers), _mis_dimension(b), n)
_allocate_static_draw_buffers(prototype, b::_PackedConditionalBank, n) =
    similar(prototype, eltype(b.lognormalizers), b.uniforms * n)
_fill_radial_buffers!(rng, u::AbstractVector; threaded=false) =
    isempty(u) ? rng : _rand_uniform!(rng, u; threaded)
_prepare_mis_normals!(normals, u::AbstractVector, b::_PackedConditionalBank, args...) = nothing
_mis_draw_buffers(normal, u::AbstractVector) = (normal, u)

@inline _conditional_scale(g::_PackedDiagonalBank, j) =
    _DiagonalGaussianScale(view(g.scales, :, j))
@inline _conditional_scale(g::_PackedFactorBank, j) =
    _FactorGaussianScale(view(g.factors, :, :, j), _exponent_bound_at(g.exponent_bounds, j))

@inline function _conditional_component(b, j)
    g = b.globals
    global_law = _radial_proposal(_radial_family_at(g.family, j),
        view(g.locations, :, j), _conditional_scale(g, j), g.lognormalizers[j])
    return ConditionalProposal(global_law, b.n, b.parameters[j], b.noise[j])
end

@inline function _mis_draw!(samples, i, b::_PackedConditionalBank, random, offset, j)
    q = _conditional_component(b, j)
    normals, uniforms = random
    u = view(uniforms, (i-1)*b.uniforms+1:i*b.uniforms)
    inputs, reason = _native_draw_inputs(q, normals, u, offset, 1)
    iszero(reason) || return reason
    _, failure, _ = _native_generate_sample!(samples, i, q, _NoSampleTransform(), inputs, offset, false)
    return failure
end

@inline function _mis_proposal_logdensity(::Type{T}, b::_PackedConditionalBank,
                                         sample, j, scratch, i) where {T}
    d = _mis_dimension(b.globals)
    x = view(sample, 1:d)
    value = _mis_proposal_logdensity(T, b.globals, x, j, scratch, i)
    q = _conditional_component(b, j)
    density = correction = zero(eltype(sample))
    for k in 1:b.n
        law = _conditional_law(q, x, k)
        isnothing(law) && return T(NaN)
        density, correction = _add_conditional_logdensity(density, correction, law, sample[d+k])
    end
    return value + density
end
