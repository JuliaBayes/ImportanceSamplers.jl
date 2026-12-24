_prepare_cais_bank(b::ProposalBank{<:AbstractVector{<:_LowRankProposal}}) =
    _prepare_population_bank(b)
_first_order_gramis_factor_bank(b::ProposalBank{<:AbstractVector{<:_LowRankProposal}}) =
    _prepare_population_bank(b)

function _copy_cais_bank!(to::_PackedLowRankBank, from::_PackedLowRankBank)
    copyto!(to.locations, from.locations)
    copyto!(to.scales, from.scales)
    copyto!(to.U, from.U)
    to.basis === to.U || copyto!(to.basis, from.basis)
    copyto!(to.diagonal, from.diagonal)
    copyto!(to.gains, from.gains)
    copyto!(to.lognormalizers, from.lognormalizers)
    return nothing
end

function _low_rank_snapshot(sampler, bank)
    source = sampler.algorithm.bank
    locations, scales, U = _with_backend_device(sampler.device) do
        Array(bank.locations), Array(bank.scales), Array(bank.U)
    end
    proposals = map(eachindex(source.proposals)) do j
        q = source.proposals[j]
        _low_rank_proposal(q.family, locations[:,j], scales[:,j], U[:,axes(q.U, 2),j])
    end
    return ProposalBank(proposals, copy(source.masses), _PreparedProposalToken())
end

function _population_covariance_storage(b::_PackedLowRankBank, source, plan)
    x = b.locations
    r = size(b.U, 2)
    # Only the fixed slice bounds belong on the host.
    return (; ranks=_HostIntSequence([size(q.U, 2) for q in source.proposals]),
            counts=_HostIntSequence(vec(plan.counts)),
            multipliers=[_covariance_multiplier(q.family, eltype(x)) for q in source.proposals],
            rotation=similar(x, r, r, length(source.proposals)),
            direction=similar(x, maximum(plan.counts) + r))
end

function _cais_fit!(s::_PreparedCAIS{<:_PackedLowRankBank}, views, round, execution)
    _fit_low_rank_population!(s.workspace, s.candidate_bank, s.run_bank, views.samples,
                              round, nothing, zero(eltype(views.samples)), execution)
end

function _fit_local_covariances!(s::_PreparedFirstOrderGRAMIS{<:_PackedLowRankBank},
                                 round, execution)
    _prepare_local_covariance_weights!(s, round, execution)
    _fit_low_rank_population!(s.workspace, s.candidate, s.run, s.workspace.samples,
        round, s.covariance_rate, s.covariance_regularization, execution)
end

# Append the previous loadings to the weighted data before projecting.
# Retain the independent part separately, without a dense covariance.
function _fit_low_rank_population!(w, next, old, samples, round, rates, ridge, execution)
    c = w.covariances
    d, k = size(old.locations)
    T = eltype(samples)
    rate = isnothing(rates) ? one(T) : view(rates, round:round)
    start = 1
    for j in 1:k
        n = c.counts[(round-1)*k+j]
        r = c.ranks[j]
        group = start:start+n-1
        start += n
        width = isnothing(rates) ? n : n+r
        Z = reshape(view(vec(w.solve_scratch), 1:d*width), d, width)
        X = view(Z, :, 1:n)
        roots = view(c.direction, 1:n)
        roots .= sqrt.(view(w.normalized_weights, group))
        row = transpose(roots)
        origin = view(old.locations, :, j)
        x = view(samples, :, group)
        X .= ifelse.(iszero.(row), zero(T), _scaled_deviation.(x, origin, row ./ 2))
        shift = view(w.covariance_centres, :, j)
        LinearAlgebra.mul!(shift, X, roots)
        shift .= ifelse.(view(w.tempering_powers, j:j) .< one(T), shift, zero(T))
        X .= (2 .* sqrt.(rate)) .* (X .- shift .* row)
        if !isnothing(rates) && r > 0
            κ = view(c.multipliers, j:j)
            view(Z, :, n+1:width) .= sqrt.((one(T) .- rate) .* κ) .* view(old.U, :, 1:r, j)
        end
        residual = view(next.scales, :, j)
        sum!(abs2, residual, Z)
        _pivoted_loadings!(view(next.U, :, 1:r, j), residual, Z, view(c.direction, 1:width))
    end
    backend = KernelAbstractions.get_backend(samples)
    _finish_population_fit!(backend)(next, old, c.rotation, w.factor_status, w.factor_info,
        rates, round, ridge; ndrange=k, workgroupsize=_population_workgroupsize(execution, backend, k))
    KernelAbstractions.synchronize(backend)
    return nothing
end

@kernel function _finish_population_fit!(next, old, rotation, status, info, rates, round, ridge)
    j = @index(Global, Linear)
    T = eltype(next.locations)
    info[j] = 0
    if status[j] == _POPULATION_COVARIANCE_READY
        retained = isnothing(rates) ? zero(T) : one(T) - rates[round]
        c = (; scales=view(next.scales, :, j), U=view(next.U, :, :, j),
             diagonal=view(next.diagonal, :, j), gains=view(next.gains, :, :, j),
             rotation=view(rotation, :, :, j))
        locations = isnothing(rates) ? next.locations : old.locations
        ok = _finish_low_rank!(view(locations, :, j), c, c.scales,
            view(next.lognormalizers, j:j), old, j, ridge, retained)
        info[j] = Int32(!ok)
        for k in axes(next.U, 2), i in axes(next.U, 1)
            next.basis[i,k,j] = next.U[i,k,j]
        end
    else
        # GRAMIS moves the centre independently of the local covariance fit.
        for i in axes(next.locations, 1)
            next.scales[i,j] = old.scales[i,j]
            next.diagonal[i,j] = old.diagonal[i,j]
            for k in axes(next.U, 2)
                next.U[i,k,j] = old.U[i,k,j]
                next.basis[i,k,j] = old.basis[i,k,j]
                next.gains[i,k,j] = old.gains[i,k,j]
            end
        end
        next.lognormalizers[j] = old.lognormalizers[j]
    end
end

_gramis_scale(b::_PackedFactorBank) = b.factors
_gramis_scale(b::_PackedLowRankBank) = b

@inline function _precondition_gradient_slot!(moves, gradients, b::_PackedLowRankBank, j, family)
    T = eltype(moves)
    κ = _covariance_multiplier(_radial_family_at(family, j), T)
    for i in axes(gradients, 1)
        moves[i,j] = b.scales[i,j] * (b.scales[i,j] * gradients[i,j])
    end
    for k in axes(b.U, 2)
        dot = zero(T)
        for i in axes(gradients, 1)
            dot += b.U[i,k,j] * gradients[i,j]
        end
        for i in axes(gradients, 1)
            moves[i,j] += b.U[i,k,j] * dot
        end
    end
    for i in axes(gradients, 1)
        moves[i,j] *= κ
    end
    return nothing
end

# For pooled covariance D + VV', keep the diagonal and concatenate the
# scaled loadings. If V is wide, factor [sqrt(D); V'] instead.
function _gramis_pool(b::_PackedLowRankBank, active)
    d, r, k = size(b.U)
    l = active ? r*k : 0
    m = min(d, l)
    pool = (; diagonal=similar(b.locations, d), root=similar(b.locations, d+l, m),
             factor=similar(b.locations, d, m),
             correction=similar(b.locations, l < d ? l : 0, k))
    return pool, similar(b.locations, l < d ? d+l : d, k)
end

_pool_matrix(pool::NamedTuple) = pool.root
_factor_gramis_pool!(::Nothing, pool::NamedTuple) = nothing

@kernel function _gramis_pooled_rows!(diagonal, root, b)
    i = @index(Global, Linear)
    T = eltype(root)
    d, r, k = size(b.U)
    s = zero(T)
    for j in 1:k
        κ = _covariance_multiplier(_radial_family_at(b.family, j), T)
        factor = sqrt(κ / T(k))
        s = hypot(s, factor * b.scales[i,j])
        for a in 1:r
            col = (j-1)*r+a
            v = factor * b.U[i,a,j]
            if r*k < d
                root[i,col] = v
            else
                root[d+col,i] = v
            end
        end
    end
    diagonal[i] = s
    if r*k >= d
        for col in 1:d
            root[i,col] = i == col ? s : zero(T)
        end
    end
end

@kernel function _gramis_pool_innovations!(diagonal, gains, root)
    d = length(diagonal)
    U = view(root, 1:d, :)
    rotation = view(root, d+1:size(root, 1), :)
    if !_low_rank_cholesky!(diagonal, gains, rotation, diagonal, U)
        root[1] = eltype(root)(NaN)
        diagonal[1] = eltype(root)(NaN)
    end
end

function _gramis_pool!(pool, b::_PackedLowRankBank, execution, family)
    backend = KernelAbstractions.get_backend(b.locations)
    d = size(b.locations, 1)
    _gramis_pooled_rows!(backend)(pool.diagonal, pool.root, b; ndrange=d,
        workgroupsize=_population_workgroupsize(execution, backend, d))
    if 0 < size(pool.root, 2) < d
        _gramis_pool_innovations!(backend)(pool.diagonal, pool.factor, pool.root; ndrange=1)
    end
    return nothing
end

@kernel function _whiten_pooled_differences!(output, pool, means)
    j = @index(Global, Linear)
    d = size(means, 1)
    U = view(pool.root, 1:d, :)
    # Only pairwise differences enter the force.
    q = (; location=view(means, :, 1), U, basis=U, gains=pool.factor, diagonal=pool.diagonal)
    _low_rank_solve!(view(output, :, j), 1, view(pool.correction, :, j), q, view(means, :, j), 0)
    for i in d+1:size(output, 1)
        output[i,j] = zero(eltype(output))
    end
end

function _whiten_means!(output, pool::NamedTuple, means)
    d, k = size(means)
    if size(pool.root, 2) == d
        LinearAlgebra.qr!(pool.root)
        pool.factor .= transpose(view(pool.root, 1:d, :))
        return _whiten_means!(output, pool.factor, means)
    end
    backend = KernelAbstractions.get_backend(output)
    _whiten_pooled_differences!(backend)(output, pool, means; ndrange=k)
    return nothing
end
