"""
    ConditionalProposal(globals, n, parameters; dof=nothing)

Draw a vector `[x; y]` with normalized density `q(x) * prod(q(y[j] | x))`.
`globals` is a spherical, diagonal or factor Gaussian or Student-t proposal.
For each `j in 1:n`,
`parameters(x, j)` returns a finite location and a finite positive scale.
`x` is a read-only vector, even for one scalar global. The callback must be
deterministic and thread-safe. Its outputs are converted to the global precision.

The conditional coordinates have independent Gaussian noise by default.
Supply positive `dof` in the same precision as `globals` for independent
Student-t noise. Plain IS and static MIS use native kernels. On CUDA and Reactant,
preserve precision and use a device-compatible callback. Banks require one isbits
callback type. Parameters are fixed, not fitted.
"""
struct ConditionalProposal{G,F,R}
    globals::G
    n::Int
    parameters::F
    noise::R
end

function ConditionalProposal(globals::_NativeRadialProposal, n::Int, parameters; dof=nothing)
    n > 0 || throw(ArgumentError("a conditional proposal requires at least one local coordinate"))
    T = _native_fused_float_type(globals)
    noise = isnothing(dof) ? SphericalGaussian(zero(T), one(T)) :
            SphericalStudentT(dof, zero(T), one(T))
    return ConditionalProposal(globals, n, parameters, noise)
end

Adapt.@adapt_structure ConditionalProposal
DensityInterface.DensityKind(::ConditionalProposal) = DensityInterface.HasDensity()
_proposal_dimension(q::ConditionalProposal) = _proposal_dimension(q.globals) + q.n
_native_fused_float_type(q::ConditionalProposal) = _native_fused_float_type(q.globals)
_default_mass_type(q::ConditionalProposal) = _native_fused_float_type(q)

function _check_conditional_precision(device, precision)
    T = applicable(eltype, device) ? eltype(device) : Nothing
    if T <: AbstractFloat && T !== precision
        throw(ArgumentError("choose conditional proposal precision before device transfer"))
    end
end

function _copy_to_device(device, q::ConditionalProposal)
    _check_conditional_precision(device, _native_fused_float_type(q))
    return device(deepcopy(q))
end

@inline function _conditional_law(q, x, j)
    T = eltype(x)
    location, scale = q.parameters(x, j)
    μ, σ = T(location), T(scale)
    isfinite(μ) && isfinite(σ) && σ > zero(T) || return nothing
    return _radial_proposal(q.noise.family, μ, _SphericalGaussianScale(σ),
        q.noise.lognormalizer - log(σ))
end

function _checked_conditional_law(q, x, j)
    law = _conditional_law(q, x, j)
    isnothing(law) && throw(DomainError(j, "invalid conditional location or scale"))
    return law
end

function PureRNGs.rand_next(rng::PureRNGs.AbstractPureRNG, q::ConditionalProposal)
    global_draw, rng = PureRNGs.rand_next(rng, q.globals)
    sample = global_draw isa Number ? [global_draw] : global_draw
    d = length(sample)
    resize!(sample, d + q.n)
    x = view(sample, 1:d)
    for j in 1:q.n
        sample[d+j], rng = PureRNGs.rand_next(rng, _checked_conditional_law(q, x, j))
    end
    return sample, rng
end

@inline function _add_conditional_logdensity(total, correction, law, y)
    total, correction = _compensated_add(total, correction, DensityInterface.logdensityof(law, y))
    # A tail term of -Inf leaves a NaN correction that would poison the next addition.
    return total, isfinite(total) ? correction : zero(total)
end

function DensityInterface.logdensityof(q::ConditionalProposal, sample::AbstractVector)
    length(sample) == _proposal_dimension(q) ||
        throw(DimensionMismatch("sample length must match the joint dimension"))
    d = _proposal_dimension(q.globals)
    x = view(sample, 1:d)
    value = DensityInterface.logdensityof(q.globals, _native_scalar_layout(q.globals) ? x[1] : x)
    density = correction = zero(value)
    for j in 1:q.n
        law = _checked_conditional_law(q, x, j)
        density, correction = _add_conditional_logdensity(density, correction, law, sample[d+j])
    end
    return value + density
end

_supports_native_fused_cpu(::ConditionalProposal) = true
_accelerator_proposal_limit(::ConditionalProposal) = nothing
_native_fused_components(q::ConditionalProposal) = (q, _NoSampleTransform())
_resolve_native_logweight_type(target, q::ConditionalProposal, sample_type::Type) =
    _resolve_native_logweight_type(target, q.globals, sample_type)
_allocate_native_samples(prototype, q::ConditionalProposal, count) =
    similar(prototype, _native_fused_float_type(q), _proposal_dimension(q), count)
_native_range_exponents(q::ConditionalProposal, prototype, count) =
    _native_range_exponents(q.globals, prototype, count)
_native_normal_stride(q::ConditionalProposal) =
    _native_normal_stride(q.globals) + q.n * _native_normal_stride(q.noise)
_native_uniform_stride(q::ConditionalProposal) =
    _native_uniform_stride(q.globals) + q.n * _native_uniform_stride(q.noise)

@inline function _native_draw_inputs(q::ConditionalProposal, normals, uniforms, offset, slot)
    uniform_offset = (slot - 1) * _native_uniform_stride(q)
    multiplier, reason = _radial_multiplier_at(q.globals, normals, uniforms, offset, uniform_offset)
    return (_ScaledNormals(normals, multiplier), uniforms, uniform_offset), reason
end

@inline function _native_generate_sample!(
    samples, slot, q::ConditionalProposal, transform::_NoSampleTransform, inputs, offset,
    cache_density=true,
)
    scaled, uniforms, uniform_offset = inputs
    d = _proposal_dimension(q.globals)
    _, reason, block = _native_generate_sample!(
        view(samples, 1:d, :), slot, q.globals, transform, scaled, offset)
    density = correction = zero(eltype(samples))
    iszero(reason) || return density, reason, block
    x = view(samples, 1:d, slot)
    normals = scaled.values
    noise_offset = offset + _native_normal_stride(q.globals)
    uniform_offset += _native_uniform_stride(q.globals)
    for j in 1:q.n
        law = _conditional_law(q, x, j)
        isnothing(law) && return density, _NATIVE_CONDITIONAL_INVALID, 0
        multiplier, reason = _radial_multiplier_at(law, normals, uniforms, noise_offset, uniform_offset)
        iszero(reason) || return density, reason, 0
        y = _native_sample_coordinate(law, _ScaledNormals(normals, multiplier), noise_offset, 1)
        isfinite(y) || return density, _NATIVE_GENERATED_NONFINITE, 0
        samples[d+j, slot] = y
        if cache_density
            density, correction = _add_conditional_logdensity(density, correction, law, y)
        end
        noise_offset += _native_normal_stride(q.noise)
        uniform_offset += _native_uniform_stride(q.noise)
    end
    # Keep the conditional sum beyond the global solve scratch to evaluate parameters once.
    cache_density && (normals[offset+d] = density)
    return zero(density), UInt16(0), 0
end

@inline function _native_generated_logdensity(
    q::ConditionalProposal, transform::_NoSampleTransform, sample, normals, offset, exponents,
)
    d = _proposal_dimension(q.globals)
    value, reason = _native_generated_logdensity(
        q.globals, transform, view(sample, 1:d), normals, offset, exponents)
    return value + normals[offset+d], reason
end
