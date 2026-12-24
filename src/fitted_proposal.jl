"""
    fit_proposal(pilot; functional=nothing, dof=5, ridge=1e-6, rank=nothing, threaded=true)

Fit a Student-t proposal from weighted Float32 or Float64 scalars or flat vectors.
By default match the pilot mean and covariance. For a self-normalized expectation
of `f`, supply `functional=f` or aligned values on the pilot device. Fit instead
with weights proportional to `wᵢ * abs(f(xᵢ) - μ)`, where `μ` is the weighted
pilot mean of `f`. Fitting promotes sample, log-weight and functional precision.
The proposal retains the sample precision. Evaluation skips `-Inf` log weights.
A constant functional on the positive-weight draws gives no fit.

Return `(; proposal, diagnostics)` with CPU proposal parameters, the pilot
`functional_mean` (otherwise `nothing`), and `fit_ess`, the inverse sum of squared
normalized fitting weights. Add `ridge * max(tr(covariance)/d, 1)` to the covariance
diagonal before converting to Student-t scale with `dof > 2`.
For vector samples, `rank=r` fits a [low-rank Student-t](@ref LowRankStudentT)
by pivoted Cholesky. Retain the residual diagonal and add a positive ridge.
Rank zero fits independent scales with a shared Student-t radius.
`threaded=false` disables CPU workers for callable evaluation.

Freeze the proposal and use fresh draws with the original target. The pilot and
production weights are not modified. Moment matching does not guarantee lower
variance. See [Proposals](@ref proposals-guide).
"""
function fit_proposal(pilot::_AbstractWeightedSamples;
                      functional=nothing, dof=5, ridge=1e-6, rank=nothing, threaded::Bool=true)
    samples = pilot.samples
    samples isa AbstractVecOrMat{<:_NativeGaussianFloat} && !isempty(samples) ||
        throw(ArgumentError("proposal fitting requires Float32/Float64 scalars or flat vectors"))
    T = eltype(samples)
    nu, regularization = _student_t_fit_parameters(T, dof, ridge)
    if rank !== nothing
        samples isa AbstractMatrix && rank isa Int && 0 <= rank <= size(samples, 1) ||
            throw(ArgumentError("rank must be an integer from zero to the vector dimension"))
        rank > 0 && iszero(regularization) &&
            throw(ArgumentError("low-rank fitting requires a positive ridge at pivot coordinates"))
    end
    return _with_backend_device(_storage_device(samples)) do
        roots, functional_mean = _proposal_fit_roots(pilot, functional, threaded)
        x = samples isa AbstractVector ? reshape(samples, 1, :) : samples
        centered = similar(x, eltype(roots))
        location = _center_pilot!(centered, x, roots)
        μ = samples isa AbstractVector ? T(only(location)) : convert(Vector{T}, location)
        proposal = if rank === nothing
            covariance = Array(centered * adjoint(centered))
            _moment_student_t(μ, convert(Matrix{T}, covariance), nu, regularization)
        else
            _fit_low_rank_student(μ, centered, nu, regularization, rank)
        end
        diagnostics = (; functional_mean, fit_ess=inv(sum(x -> abs2(abs2(x)), roots)))
        return (; proposal, diagnostics)
    end
end

function _pilot_moments!(shifted, x, roots::AbstractVector{S}) where {S}
    location = _center_pilot!(shifted, x, roots)
    return location, Array(shifted * adjoint(shifted))
end

function _center_pilot!(shifted, x, roots::AbstractVector{S}) where {S}
    center = similar(roots, size(x, 1))
    _center_pilot!(shifted, x, roots, center, view(x, :, argmax(roots)))
    return Array(center)
end

function _center_pilot!(shifted, x, roots::AbstractVector{S}, center, origin) where {S}
    # Half-differences keep opposite extremes finite. Restore the factor
    # of two in the mean and in each square-root covariance weight.
    row = reshape(roots, 1, :)
    shifted .= ifelse.(iszero.(row), zero(S),
        _scaled_deviation.(S.(x), S.(origin), row ./ 2))
    LinearAlgebra.mul!(center, shifted, roots)
    shifted .= 2 .* (shifted .- center .* row)
    center .= origin .+ 2 .* center
    return nothing
end

# Orthogonalize the rows of the weighted residual matrix in sample space.
# Only a pivot row, the loadings and the residual diagonal are needed.
function _pivoted_loadings!(U, residual, Z, direction)
    for k in axes(U, 2)
        pivot = argmax(residual; dims=1)
        direction .= _pivot_coordinate.(Ref(Z), Ref(residual), pivot, axes(Z, 2))
        column = view(U, :, k)
        LinearAlgebra.mul!(column, Z, direction)
        Z .-= column .* transpose(direction)
        sum!(abs2, residual, Z)
    end
    return U
end

@inline function _pivot_coordinate(Z, residual, i, j)
    variance = residual[i]
    return variance > 0 ? Z[i, j] / sqrt(variance) : zero(eltype(Z))
end

function _fit_low_rank_student(μ, Z, nu::T, ridge, rank) where {T}
    d, n = size(Z)
    U = similar(Z, d, rank)
    residual = vec(sum(abs2, Z; dims=2))
    shift = ridge * max(sum(v -> v / d, residual), one(eltype(Z)))
    _pivoted_loadings!(U, residual, Z, similar(Z, n))
    scale = sqrt((nu - T(2)) / nu)
    residual .= scale .* sqrt.(residual .+ shift)
    U .*= scale
    return LowRankStudentT(nu, μ, convert(Vector{T}, Array(residual)), convert(Matrix{T}, Array(U)))
end

function _proposal_fit_roots(pilot, functional, threaded)
    logw = pilot.logweights
    T = promote_type(eltype(pilot.samples), eltype(logw), _fit_functional_type(functional, pilot))
    if functional === nothing
        return _root_weights!(similar(logw, T), logw), nothing
    end
    peak, index = findmax(logw)
    isfinite(peak) || throw(AllZeroWeightsError())
    roots = T.(isfinite.(logw))
    origin, values, scale = _functional_offsets(functional, pilot, roots, index, threaded)
    delta = _logabs_centered_functional!(values, logw, peak)
    functional_mean = (origin + delta) / scale
    values .+= T.(logw) .- peak
    return _root_weights!(roots, values), functional_mean
end

function _student_t_fit_parameters(T, dof, ridge)
    nu, regularization = T(dof), T(ridge)
    isfinite(nu) && nu > T(2) || throw(ArgumentError("dof must be finite and > 2"))
    isfinite(regularization) && regularization >= zero(T) ||
        throw(ArgumentError("ridge must be finite and nonnegative"))
    return nu, regularization
end

function _moment_student_t(location, covariance, nu, regularization, width=one(nu))
    T, d = eltype(location), length(location)
    all(isfinite, location) && all(isfinite, covariance) ||
        throw(ArgumentError("nonfinite pilot moments"))
    diagonal_ridge =
        regularization * max(sum(x -> x / d, LinearAlgebra.diag(covariance)), one(T))
    for index = 1:d
        covariance[index, index] += diagonal_ridge
    end
    factor = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(covariance))
    scale = (width * sqrt((nu - T(2)) / nu)) * Matrix(factor.L)
    return location isa Real ? SphericalStudentT(nu, location, only(scale)) :
        FactorStudentT(nu, location, scale)
end
