"""
    fit_mixture(pilot; max_components=8, defensive_mass=0.05, dof=5, ridge=1e-6)

Fit a fixed Student-t [`ProposalBank`](@ref) to weighted scalar or vector draws.
Return `(; bank, diagnostics)`. Use fresh draws and a full-mixture denominator
with [`RandomMixture`](@ref) or [`StratifiedMixture`](@ref).

Split the group with the largest mass times total variance at its mean
along the leading principal axis. Then merge overlapping groups.
`max_components` counts all components, including the optional defensive
component. A positive `defensive_mass` reserves the last slot for the global
fit with twice its scale. Set it to zero to omit that component. A broad
component cannot guarantee coverage of unobserved modes.

As in [`fit_proposal`](@ref), use flat Float32 or Float64 samples, `dof > 2`
and a covariance ridge. With `ridge=0`, each fitted covariance must be
positive definite. Pilot arrays stay on the CPU or native CUDA device.
The split and merge decisions and the returned bank use CPU moments.
"""
function fit_mixture(pilot::_AbstractWeightedSamples; max_components::Int=8,
                     defensive_mass=0.05, dof=5, ridge=1e-6)
    samples = pilot.samples
    samples isa AbstractVecOrMat{<:_NativeGaussianFloat} && !isempty(samples) ||
        throw(ArgumentError("mixture fitting requires flat Float32 or Float64 samples"))
    T = eltype(samples)
    nu, regularization = _student_t_fit_parameters(T, dof, ridge)
    α = promote_type(T, eltype(pilot.logweights))(defensive_mass)
    0 <= α < 1 && (iszero(defensive_mass) || α > 0) ||
        throw(ArgumentError("defensive_mass must be representable in [0, 1)"))
    defensive = !iszero(α)
    max_components > Int(defensive) ||
        throw(ArgumentError("reserve at least one fitted component"))
    device = _storage_device(samples)
    device isa MLDataDevices.ReactantDevice &&
        throw(ArgumentError("mixture fitting requires CPU or native CUDA"))
    return _with_backend_device(device) do
        roots, _ = _proposal_fit_roots(pilot, nothing, true)
        x = samples isa AbstractVector ? reshape(samples, 1, :) : samples
        groups, global_fit = _split_pilot(x, roots, max_components - defensive)
        splits = length(groups) - 1
        _merge_pilot!(groups, regularization)
        merges = splits + 1 - length(groups)
        masses = [g.mass for g in groups]
        if defensive
            masses .*= (1 - α) / sum(masses)
            all(>(0), masses) || throw(ArgumentError("defensive allocation erased a fitted mass"))
            push!(masses, α)
            push!(groups, global_fit)
        end
        proposals = map(eachindex(groups)) do i
            group = groups[i]
            location = samples isa AbstractVector ? T(only(group.location)) :
                convert(Vector{T}, group.location)
            # The unsplit group can also be the defensive component. Ridge each copy once.
            covariance = Matrix{T}(group.covariance)
            width = defensive && i == length(groups) ? T(2) : one(T)
            _moment_student_t(location, covariance, nu, regularization, width)
        end
        return (; bank=ProposalBank(proposals, masses), diagnostics=(; splits, merges))
    end
end

function _split_pilot(x, roots::AbstractVector{T}, limit) where {T}
    scratch = similar(x, T)
    location, covariance = _pilot_moments!(scratch, x, roots)
    global_fit = (; mass=one(T), location, covariance)
    groups = [global_fit]
    limit == 1 && return groups, global_fit
    labels = fill!(similar(roots, Int), 1)
    local_roots = similar(roots)
    projection = similar(roots)
    axis = similar(roots, size(x, 1))
    center = similar(axis)
    scores = [LinearAlgebra.tr(covariance)]
    while length(groups) < limit
        score, i = findmax(scores)
        score > 0 || break
        group = groups[i]
        direction = LinearAlgebra.eigen(LinearAlgebra.Symmetric(group.covariance)).vectors[:, end]
        # Eigenvector signs are arbitrary, but bank order affects subsequent draws.
        direction[argmax(abs.(direction))] < 0 && (direction .*= -1)
        copyto!(axis, direction)
        copyto!(center, group.location)
        scratch .= _scaled_deviation.(x, center, T(0.5))
        LinearAlgebra.mul!(projection, transpose(scratch), axis)
        j = length(groups) + 1
        # A rounded mean can coincide with the largest point in a narrow cloud.
        local_roots .= ifelse.((labels .== i) .& (projection .> 0), roots, zero(T))
        right = sum(abs2, local_roots)
        if iszero(right)
            local_roots .= ifelse.((labels .== i) .& (projection .>= 0), roots, zero(T))
            right = sum(abs2, local_roots)
        end
        labels .= ifelse.(iszero.(local_roots), labels, j)
        local_roots .= ifelse.(labels .== i, roots, zero(T))
        left = sum(abs2, local_roots)
        if iszero(left) || iszero(right)
            labels .= ifelse.(labels .== j, i, labels)
            scores[i] = zero(T)
            continue
        end
        push!(groups, group)
        push!(scores, zero(T))
        for (index, mass) in ((i, left), (j, right))
            local_roots .= ifelse.(labels .== index, roots ./ sqrt(mass), zero(T))
            μ, C = _pilot_moments!(scratch, x, local_roots)
            groups[index] = (mass=mass, location=μ, covariance=C)
            scores[index] = mass * LinearAlgebra.tr(C)
        end
    end
    return groups, global_fit
end

# Compare the cost of labelling two clouds with the gain in Gaussian log
# density along their line of centres. This is a geometric heuristic.
function _merge_gain(a, b, ridge)
    axis = a.location - b.location
    distance = LinearAlgebra.norm(axis)
    iszero(distance) && return oftype(distance, Inf)
    axis ./= distance
    mass = a.mass + b.mass
    p, q = a.mass / mass, b.mass / mass
    variance(g) = max(zero(distance), LinearAlgebra.dot(axis, g.covariance, axis)) + ridge
    u, v = variance(a), variance(b)
    pooled = p*u + q*v + (p*distance)*(q*distance)
    return mass * (p * (log(u) / 2 - log(p)) + q * (log(v) / 2 - log(q)) - log(pooled) / 2)
end

function _merge_pilot!(groups, ridge)
    while length(groups) > 1
        best, i, j = zero(ridge), 0, 0
        for r in 2:length(groups), l in 1:r-1
            gain = _merge_gain(groups[l], groups[r], ridge)
            gain > best && ((best, i, j) = (gain, l, r))
        end
        iszero(i) && break
        a, b = groups[i], groups[j]
        mass = a.mass + b.mass
        p, q = a.mass / mass, b.mass / mass
        location = p .* a.location .+ q .* b.location
        delta = (sqrt(p) * sqrt(q)) .* (a.location .- b.location)
        covariance = p .* a.covariance .+ q .* b.covariance .+ delta .* transpose(delta)
        groups[i] = (; mass, location, covariance)
        deleteat!(groups, j)
    end
end
