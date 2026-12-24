struct _LowRankProposal{F,V,M,T}
    family::F
    location::V
    scales::V
    U::M
    basis::M
    diagonal::V
    gains::M
    lognormalizer::T
end

"""
    LowRankGaussian(location, scales, U)

Gaussian with covariance `Diagonal(scales .^ 2) + U * U'`. Each column of
`U` loads one independent standard normal shared across coordinates.
Use finite, matching `Float32` or `Float64` vectors and matrix, with positive
scales. Inputs are copied. Construction fails when a diagonal rotation
underflows. Use fixed IS or static MIS, [`AMIS`](@ref) or [`NPMC`](@ref) with
fixed rank, or [population methods](@ref proposal-method-support).
"""
LowRankGaussian(location, scales, U) =
    _low_rank_proposal(GaussianFamily(), location, scales, U)

"""
    LowRankStudentT(dof, location, scales, U)

Student-t with the elliptical scale matrix of [`LowRankGaussian`](@ref) and
one shared radial multiplier. Positive `dof` must match the parameter precision.
For `dof > 2` covariance is `dof / (dof - 2)` times the scale matrix.
"""
function LowRankStudentT(dof, location, scales, U)
    ν = _validated_student_t_dof(dof, eltype(location))
    family = StudentTFamily(ν, _student_t_logconstant(ν, length(location)))
    return _low_rank_proposal(family, location, scales, U)
end

function _low_rank_proposal(family, location, scales, U)
    μ = _validated_native_parameter(location)
    μ isa AbstractVector || throw(ArgumentError("low-rank proposals require a vector location"))
    T = eltype(μ)
    σ = _validated_diagonal_scales(scales, T, length(μ))
    U isa AbstractMatrix{T} && size(U, 1) == length(μ) && all(isfinite, U) ||
        throw(ArgumentError("U must be a finite matrix matching location length and precision"))
    factors = Matrix(U)
    basis = _innovation_basis(factors, σ)
    diagonal, gains = _low_rank_cholesky(σ, basis)
    lognormalizer = _radial_lognormalizer(family, T, length(μ), sum(log, diagonal))
    return _LowRankProposal(family, μ, σ, factors, basis, diagonal, gains, lognormalizer)
end

# If the diagonal variance is below one ulp of a loading's square, align
# the strongest remaining row with one latent axis. Rotating columns keeps
# U*U' unchanged. Draw with the original U to preserve the seeded stream.
function _innovation_basis(U::Matrix{T}, scales) where {T}
    basis = U
    d, r = size(U)
    for i in 1:min(d, r - 1)
        current = basis
        strength, pivot = findmax(axes(U, 1)) do k
            maximum(abs, view(current, k, i:r)) / scales[k]
        end
        strength * sqrt(eps(T)) > 1 || break
        for j in (i + 1):r
            a, b = basis[pivot, i], basis[pivot, j]
            iszero(b) && continue
            basis === U && (basis = copy(U))
            h = hypot(a, b)
            isfinite(h) || throw(ArgumentError("low-rank factorization overflow"))
            c, s = a / h, b / h
            for k in axes(U, 1)
                x, y = basis[k, i], basis[k, j]
                # Retain small orthogonal loadings when the products nearly cancel.
                sx = s * x
                basis[k, i] = fma(c, x, s*y)
                basis[k, j] = fma(c, y, -sx) - fma(s, x, -sx)
            end
        end
    end
    return basis
end

# C is a square root of the remaining latent covariance. For each row,
# rotate [σᵢ UᵢC; 0 C] to [diagonalᵢ 0; gainᵢ Cnew]. This factors the
# joint law without squaring its condition number or storing a dense L.
function _low_rank_cholesky(scales, U)
    T = eltype(U)
    r = size(U, 2)
    C = Matrix{T}(undef, r, r)
    diagonal, gains = similar(scales), similar(U)
    _low_rank_cholesky!(diagonal, gains, C, scales, U) ||
        throw(ArgumentError("nonfinite or unrepresentable low-rank rotation"))
    return diagonal, gains
end

function _low_rank_cholesky!(diagonal, gains, C, scales, U)
    T = eltype(U)
    for j in axes(C, 2), k in axes(C, 1)
        C[k, j] = T(j == k)
    end
    for i in eachindex(scales)
        diagonal[i] = scales[i]
        for j in axes(U, 2)
            gains[i, j] = zero(T)
        end
    end
    for i in axes(U, 1), j in axes(U, 2)
        a = diagonal[i]
        b = zero(T)
        for k in axes(C, 1)
            b += U[i, k] * C[k, j]
        end
        h = hypot(a, b)
        isfinite(h) || return false
        diagonal[i] = h
        c, s = a / h, b / h
        iszero(c) && return false
        for k in axes(C, 1)
            g, v = gains[i, k], C[k, j]
            gains[i, k] = c * g + s * v
            C[k, j] = c * v - s * g
        end
    end
    return true
end

_proposal_dimension(q::_LowRankProposal) = length(q.location)
_default_mass_type(q::_LowRankProposal) = typeof(q.lognormalizer)
_low_rank_normals(q) = length(q.location) + size(q.U, 2)

@inline function _native_proposal_coordinate(q::_LowRankProposal, normals, offset, i, slot)
    value = q.scales[i] * normals[offset + i - 1]
    for j in axes(q.U, 2)
        value += q.U[i, j] * normals[offset + length(q.location) + j - 1]
    end
    return q.location[i] + value
end

function PureRNGs.rand_next(
    rng::PureRNGs.AbstractPureRNG,
    q::_LowRankProposal{F,Vector{T}},
) where {F,T}
    normals, rng = PureRNGs.randn_next(rng, T, _low_rank_normals(q))
    if q.family isa StudentTFamily
        multiplier, rng = _student_t_multiplier_next(rng, q.family.dof)
        normals .*= multiplier
    end
    sample = similar(q.location)
    for i in eachindex(sample)
        sample[i] = _native_proposal_coordinate(q, normals, 1, i, 0)
    end
    return sample, rng
end

# Each innovation updates the conditional mean of the latent normals.
# Accumulate squared residuals, not a difference of squared norms.
function _low_rank_solve!(work, offset, correction, q, sample, shift)
    T = eltype(work)
    r = size(q.U, 2)
    latent = offset + length(q.location) - 1
    for j in axes(q.U, 2)
        work[latent + j] = zero(T)
        correction[j] = zero(T)
    end
    squared = roundoff = zero(T)
    for i in eachindex(q.location)
        x, μ = sample[i], q.location[i]
        if !iszero(shift)
            x, μ = ldexp(x, -shift), ldexp(μ, -shift)
        end
        # A small latent increment can be below one ulp but still affect
        # every subsequent row. Apply both parts before standardizing.
        residual = x - μ
        for j in axes(q.U, 2)
            residual = fma(-q.basis[i, j], work[latent + j], residual)
        end
        for j in axes(q.U, 2)
            residual = fma(-q.basis[i, j], correction[j], residual)
        end
        y = residual / q.diagonal[i]
        if isfinite(y)
            remainder = fma(-q.diagonal[i], y, residual) / q.diagonal[i]
        else
            y = _factor_standardized_coordinate(x, μ, r + 1,
                j -> j == r + 1 ? q.diagonal[i] : q.basis[i, j],
                j -> work[latent + j])
            if !isfinite(y)
                work[offset + i - 1] = y
                for k in (i + 1):length(q.location)
                    work[offset + k - 1] = zero(T)
                end
                return abs2(y)
            end
            remainder = zero(T)
        end
        work[offset + i - 1] = y
        squared, roundoff = _compensated_add(squared, roundoff, y * y)
        # Preserve overflow for the Student-t log-radius fallback.
        isfinite(squared) || (roundoff = zero(T))
        # Carry the division, product and addition roundoff into the next row.
        for j in axes(q.U, 2)
            gain = q.gains[i, j]
            old = work[latent + j]
            increment = gain * y
            high = old + increment
            error = abs(old) >= abs(increment) ?
                (old - high) + increment : (increment - high) + old
            low = correction[j] + error + fma(gain, y, -increment) + gain * remainder
            work[latent + j] = high + low
            correction[j] = (high - work[latent + j]) + low
        end
    end
    return squared
end

# Only a Student-t innovation that itself overflowed needs another solve.
function _low_rank_range_logradius!(work, offset, correction, q, sample)
    T = eltype(work)
    for x in sample
        isfinite(x) || return isnan(x) ? T(NaN) : T(Inf)
    end
    step = exponent(floatmax(T)) ÷ 2
    # Cover floatmax / smallest subnormal, stopping once its square fits.
    for shift in step:step:(5 * step)
        scaled = _low_rank_solve!(work, offset, correction, q, sample, shift)
        isfinite(scaled) && return log(scaled) + T(2 * shift) * log(T(2))
    end
    return T(Inf)
end

function _low_rank_logdensity!(work, offset, correction, q, sample)
    squared = _low_rank_solve!(work, offset, correction, q, sample, 0)
    return _radial_logdensity(q.family, q.lognormalizer, squared, length(q.location),
        i -> work[offset + i - 1],
        () -> _low_rank_range_logradius!(work, offset, correction, q, sample))
end

DensityInterface.DensityKind(::_LowRankProposal) = DensityInterface.HasDensity()

function DensityInterface.logdensityof(
    q::_LowRankProposal{F,Vector{T}},
    sample::AbstractVector{T},
) where {F,T}
    _check_gaussian_sample_length(q.location, sample)
    n = _low_rank_normals(q)
    work = similar(q.location, n + size(q.U, 2))
    return _low_rank_logdensity!(work, 1, view(work, n+1:length(work)), q, sample)
end

_supports_native_fused_cpu(::_LowRankProposal) = true
_accelerator_proposal_limit(::_LowRankProposal) = nothing
_native_fused_components(q::_LowRankProposal) = (q, _NoSampleTransform())
_native_normal_stride(q::_LowRankProposal) = _low_rank_normals(q) + _radial_normal_stride(q.family)
_native_uniform_stride(q::_LowRankProposal) = _radial_uniform_stride(q.family)
_radial_normal_stride(::GaussianFamily) = 0
_radial_uniform_stride(::GaussianFamily) = 0
_allocate_native_samples(prototype, q::_LowRankProposal, count) =
    similar(prototype, _proposal_dimension(q), count)

@inline _native_radial_multiplier(::_LowRankProposal{GaussianFamily}, normals, uniforms, offset, slot) =
    (one(eltype(normals)), UInt16(0))

@inline function _native_radial_multiplier(
    q::_LowRankProposal{<:StudentTFamily}, normals, uniforms, offset, slot,
)
    return _student_t_radial_multiplier(q.family.dof, normals, uniforms,
        offset + _low_rank_normals(q), (slot - 1) * _native_uniform_stride(q))
end

# The fused kernel's extra solve scratch holds one correction per latent.
_native_range_exponents(q::_LowRankProposal, prototype, count) =
    similar(prototype, size(q.U, 2) * (count ÷ _native_normal_stride(q)))

@inline function _native_generated_logdensity(q::_LowRankProposal, ::_NoSampleTransform,
    sample, coordinates, offset, corrections)
    r = size(q.U, 2)
    start = ((offset - 1) ÷ _native_normal_stride(q)) * r
    correction = view(corrections, start+1:start+r)
    return _low_rank_logdensity!(coordinates, offset, correction, q, sample), UInt16(0)
end

Statistics.mean(q::_LowRankProposal) =
    q.family isa StudentTFamily && q.family.dof <= 1 ? oftype.(q.location, NaN) : q.location

function _low_rank_std_multiplier(q)
    T = typeof(q.lognormalizer)
    q.family isa StudentTFamily && q.family.dof <= 2 && return T(NaN)
    return sqrt(_covariance_multiplier(q.family, T))
end

function Statistics.std(q::_LowRankProposal)
    multiplier = _low_rank_std_multiplier(q)
    isempty(q.U) && return multiplier .* q.scales
    scale = max.(q.scales, vec(maximum(abs, q.U; dims=2)))
    residual = vec(sum(abs2, q.U ./ scale; dims=2))
    return multiplier .* scale .* sqrt.(abs2.(q.scales ./ scale) .+ residual)
end

Statistics.var(q::_LowRankProposal) = abs2.(Statistics.std(q))

function Statistics.cov(q::_LowRankProposal)
    multiplier = _low_rank_std_multiplier(q)
    if isnan(multiplier)
        d = length(q.location)
        return fill!(similar(q.U, d, d), multiplier)
    end
    factors = q.family isa GaussianFamily ? q.U : multiplier .* q.U
    covariance = factors * factors'
    covariance[LinearAlgebra.diagind(covariance)] .+= abs2.(multiplier .* q.scales)
    return covariance
end

Adapt.@adapt_structure _LowRankProposal
MLDataDevices.isleaf(::_LowRankProposal) = true
MLDataDevices.get_device(q::_LowRankProposal) = MLDataDevices.get_device(q.location)
MLDataDevices.get_device_type(q::_LowRankProposal) = MLDataDevices.get_device_type(q.location)

function Adapt.adapt_structure(device::MLDataDevices.AbstractDevice, q::_LowRankProposal)
    T = applicable(eltype, device) ? eltype(device) : Nothing
    if T isa Type && T <: AbstractFloat && T !== typeof(q.lognormalizer)
        # Rebuild the square root from rounded parameters before transfer.
        q.location isa Vector ||
            throw(ArgumentError("change low-rank proposal precision on CPU"))
        args = (T.(q.location), T.(q.scales), T.(q.U))
        q = q.family isa GaussianFamily ? LowRankGaussian(args...) :
            LowRankStudentT(T(q.family.dof), args...)
    end
    U = device(q.U)
    basis = q.basis === q.U ? U : device(q.basis)
    return _LowRankProposal(q.family, device(q.location), device(q.scales), U, basis,
        device(q.diagonal), device(q.gains), q.lognormalizer)
end
