"""
    fit_design_point(g, [p,] start; grad=nothing, adtype=NoAutoDiff(),
                     scale=1, tol=sqrt(eps(T)), maxiters=100)

Fit a proposal for a rare event `g(u) ≤ 0` in independent standard-normal
coordinates. Supply a differentiable, signed limit state, not the event
indicator. The improved Hasofer–Lind–Rackwitz–Fiessler (iHLRF) iteration
seeks a stationary point of minimum distance to `g(u) = 0`.

Use a CPU `Float32` or `Float64` vector as the start. Supply `grad(u)`,
`grad!(out, u)` or a DifferentiationInterface `adtype`. If supplied, `p` is
the last argument to both the limit state and its gradient.

Return `(; proposal, diagnostics)`. The [`SphericalGaussian`](@ref) has
standard deviation `scale` and centre `mean(proposal)`. Diagnostics report
the unsigned distance to the origin, signed residual, projection step length,
iterations and backtracks. A vector of starts gives an equal-mass
[`ProposalBank`](@ref) and one diagnostic per start, in input order.
The search does not merge repeated solutions or guarantee a global optimum.

Convergence requires a projection step of length at most `tol * max(1, norm(u))`
and a residual at most `tol * abs(g(0))` in magnitude. If the origin lies on
the boundary, the initial gradient norm supplies the residual scale.
A singular gradient, failed line search or exhausted
iteration budget raises an error rather than returning an unverified proposal.
The fit does not draw samples or estimate a probability. Pass the proposal
to an importance sampler with the desired target.
"""
fit_design_point(g, start; kwargs...) = fit_design_point(g, _NoTargetContext(), start; kwargs...)

function fit_design_point(g, p, starts::AbstractVector{<:AbstractVector}; kwargs...)
    isempty(starts) && throw(ArgumentError("provide at least one start"))
    fits = map(u -> fit_design_point(g, p, u; kwargs...), starts)
    proposal = ProposalBank(map(f -> f.proposal, fits))
    return (; proposal, diagnostics=map(f -> f.diagnostics, fits))
end

function fit_design_point(
    g, p, start::AbstractVector{T};
    grad=nothing, adtype::ADTypes.AbstractADType=ADTypes.NoAutoDiff(),
    scale=one(T), tol=sqrt(eps(T)), maxiters::Int=100,
) where {T<:_NativeGaussianFloat}
    _reject_cpu_gradient_on_accelerator(start)
    u = _validated_native_parameter(start)
    σ = _validated_gaussian_scale(T(scale), T)
    tolerance = T(tol)
    zero(T) < tolerance < one(T) || throw(ArgumentError("tol must lie in (0, 1)"))
    maxiters > 0 || throw(ArgumentError("maxiters must be positive"))
    grad === nothing && adtype isa ADTypes.NoAutoDiff &&
        throw(ArgumentError("fit_design_point requires grad or adtype"))

    derivative = _prepare_bound_gradient(_PreparedLogTarget(g, p, adtype, grad), u, 1)
    normal, direction, trial = similar(u), similar(u), similar(u)
    residual_scale = zero(T)
    backtracks = 0
    for iterations in 0:maxiters
        residual = T(_value_and_gradient!(normal, derivative, u))
        isfinite(residual) || throw(DomainError(residual, "nonfinite limit state"))
        magnitude = LinearAlgebra.norm(normal)
        isfinite(magnitude) && magnitude > 0 ||
            throw(DomainError(magnitude, "the limit state needs a finite, nonzero gradient"))
        if iterations == 0
            origin = iszero(u) ? residual : T(_batch_target_value(g, zero(u), p))
            isfinite(origin) || throw(DomainError(origin, "nonfinite limit state at the origin"))
            residual_scale = iszero(origin) ? magnitude : abs(origin)
        end

        # Project the origin onto the current tangent plane. The full step
        # includes both distance to the boundary and tangential stationarity.
        normal ./= magnitude
        offset = residual / magnitude
        projection = LinearAlgebra.dot(normal, u) - offset
        @. direction = projection * normal - u
        distance = LinearAlgebra.norm(u)
        step = LinearAlgebra.norm(direction)
        isfinite(distance) && isfinite(step) || error("nonfinite design-point distance or step")
        if abs(residual) <= tolerance * residual_scale && step <= tolerance * max(one(T), distance)
            diagnostics = (; distance, residual, step, iterations, backtracks)
            return (; proposal=SphericalGaussian(u, σ), diagnostics)
        end
        iterations == maxiters && break
        backtracks += _design_step!(trial, g, p, u, direction, magnitude, offset, distance, step)
        u, trial = trial, u
    end
    error("design-point search did not converge in $maxiters iterations")
end

function _design_step!(trial, g, p, u, direction, magnitude, offset, distance, step)
    T = eltype(u)
    # Divide the merit test by its fixed penalty before forming products.
    # A shallow margin can give a finite projection whose square overflows.
    invpenalty = T(0.5) / max(one(T), distance, abs(offset))
    radial = sum(i -> (invpenalty * u[i]) * direction[i], eachindex(u))
    curvature = (step * invpenalty) * (step / 2)
    slope = radial - abs(offset)
    α = one(T)
    backtracks = 0
    while true
        @. trial = u + α * direction
        trial == u && break
        value = T(_batch_target_value(g, trial, p))
        change = α * (radial + α * curvature) + (abs(value) / magnitude - abs(offset))
        isfinite(change) && change <= T(1e-4) * α * slope && return backtracks
        α /= 2
        backtracks += 1
    end
    error("design-point line search failed to reduce the merit function")
end
