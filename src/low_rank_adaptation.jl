_validate_moment_proposal(q::_LowRankProposal) = _validate_moment_family(q.family)

_moment_storage_prototype(q::_LowRankProposal) = q.location
_moment_binding_sample(q::_LowRankProposal) = view(q.location, :)
_moment_history_parameters(h::_PackedLowRankBank) = h.locations
_moment_history_binding_sample(h::_PackedLowRankBank) = view(h.locations, :, 1)
_moment_workspace_candidate(::_PackedLowRankBank, accelerator) = true
_initialize_moment_workspace!(::_MomentWorkspace, ::_PackedLowRankBank) = nothing
_reset_moment_history!(::_PackedLowRankBank, rounds) = nothing
_copy_moment_history(device, h::_PackedLowRankBank) = _copy_packed_bank(device, h)

function _allocate_moment_history(prototype, q::_LowRankProposal, rounds)
    # Slot one is the last committed proposal. Later slots are written before use.
    cols(x) = repeat(x, 1, rounds)
    blocks(x) = repeat(x, 1, 1, rounds)
    return _PackedLowRankBank(cols(q.location), cols(q.scales), blocks(q.U),
        blocks(q.basis), cols(q.diagonal), blocks(q.gains), fill(q.lognormalizer, rounds),
        q.family, nothing, nothing, nothing)
end

function _allocate_moment_workspace(x, q::_LowRankProposal, n, ::Type{L}) where {L}
    d,r = size(q.U)
    candidate = (scales=similar(x), U=similar(q.U), gains=similar(q.U),
                 diagonal=similar(x), rotation=similar(x, r, r), direction=similar(x, n))
    return _MomentWorkspace(similar(x, d, n), similar(x, L, n), similar(x, L, n),
        similar(x, L, n), similar(x, n), similar(x, d + 2r, n), similar(x),
        similar(x), candidate, similar(x, 1), nothing)
end

_allocate_random_buffers(::MLDataDevices.AbstractDevice, ::_LowRankProposal,
                         state::_PreparedMomentSampler, budget) =
    _moment_radial_buffers(state, budget)
_preflight_gaussian_factorization!(device,
    ::_PreparedMomentSampler{S,O,L,H}) where {S,O,L,H<:_PackedLowRankBank} = nothing

function _moment_snapshot_parameters(state::_PreparedMomentSampler{S,O,L,H}) where
                                     {S,O,L,H<:_PackedLowRankBank}
    if state.committed_in_workspace
        w = state.workspace
        return w.candidate_mean, w.candidate_scale.scales, w.candidate_scale.U
    end
    b = state.history
    return view(b.locations, :, 1), view(b.scales, :, 1), view(b.U, :, :, 1)
end

_moment_proposal_snapshot(h::_PackedLowRankBank, μ, σ, U) =
    _low_rank_proposal(h.family, μ, σ, U)

function _store_moment_candidate!(h::_PackedLowRankBank, slot, w::_MomentWorkspace)
    c = w.candidate_scale
    copyto!(view(h.locations, :, slot), w.candidate_mean)
    copyto!(view(h.scales, :, slot), c.scales)
    copyto!(view(h.U, :, :, slot), c.U)
    copyto!(view(h.basis, :, :, slot), c.U)
    copyto!(view(h.gains, :, :, slot), c.gains)
    copyto!(view(h.diagonal, :, slot), c.diagonal)
    copyto!(view(h.lognormalizers, slot:slot), w.candidate_lognormalizer)
    return nothing
end

function _fit_moment_proposal!(w::_MomentWorkspace, h::_PackedLowRankBank, slot, n)
    _normalize_moment_weights!(w.normalized_weights, w.logweights, n)
    _fit_low_rank_moments!(w, h, slot, n, nothing)
end

function _fit_moment_proposal!(device::MLDataDevices.AbstractAcceleratorDevice,
                               w::_MomentWorkspace, h::_PackedLowRankBank, slot, n,
                               transfers, failures)
    summary = _normalize_moment_weights!(w.normalized_weights, w.logweights, n, transfers)
    _fit_low_rank_moments!(w, h, slot, n, failures)
    return summary
end

function _fit_low_rank_moments!(w, h, slot, n, failures)
    x = view(w.samples, :, 1:n)
    weights = view(w.normalized_weights, 1:n)
    # Reuse the solve buffer contiguously so mul! dispatches to device BLAS.
    Z = reshape(view(vec(w.centered_scaled), 1:length(x)), size(x))
    c = w.candidate_scale
    # Keep the largest-weight draw on device. Centre before rounding the absolute mean.
    origin = w.covariance
    origin .= getindex.(Ref(x), axes(x, 1), argmax(weights; dims=1))
    roots = view(c.direction, 1:n)
    roots .= sqrt.(weights)
    _center_pilot!(Z, x, roots, w.candidate_mean, origin)
    sum!(abs2, w.covariance, Z)
    _pivoted_loadings!(c.U, w.covariance, Z, roots)
    args = (w.candidate_mean, c, w.covariance, w.candidate_lognormalizer, h, slot)
    if isnothing(failures)
        _finish_low_rank!(args...) || _moment_invalid_fit(h)
    else
        backend = KernelAbstractions.get_backend(x)
        _finish_low_rank_kernel!(backend)(args..., failures, n + 1; ndrange=1)
        KernelAbstractions.synchronize(backend)
    end
    return nothing
end

# The previous proposal sets the ridge, as for dense moment matching.
# Scale both the loadings and the residual deviations for a Student-t.
function _finish_low_rank!(μ, c, residual, lognorm, h, slot,
                           regularization=sqrt(eps(eltype(μ))), retained=nothing)
    T = eltype(μ)
    d = length(μ)
    family = _radial_family_at(h.family, slot)
    multiplier = _covariance_multiplier(family, T)
    factor = sqrt(inv(multiplier))
    # Scale before squaring: the trace may overflow even when the ridge is finite.
    scale = sqrt(regularization) * sqrt(multiplier / T(d))
    ridge = correction = zero(T)
    for i in eachindex(μ)
        ridge, correction = _compensated_add(ridge, correction, abs2(scale * h.scales[i, slot]))
        for j in axes(c.U, 2)
            ridge, correction = _compensated_add(ridge, correction, abs2(scale * h.U[i,j,slot]))
        end
    end
    for i in eachindex(μ)
        variance = residual[i] + ridge
        row_scale = factor
        if !isnothing(retained)
            variance += abs2(sqrt(retained * multiplier) * h.scales[i, slot])
            # A pivot can exhaust its row. Reserve independent variance
            # without changing the fitted marginal variance.
            power = zero(T)
            for j in axes(c.U, 2)
                power += abs2(c.U[i,j])
            end
            reserve = sqrt(eps(T)) * power
            if variance < reserve
                row_scale *= sqrt(one(T) - (reserve - variance) / power)
                variance = reserve
            end
        end
        for j in axes(c.U, 2)
            c.U[i,j] *= row_scale
        end
        σ = sqrt(variance) * factor
        isfinite(μ[i]) && isfinite(σ) && σ > 0 || return false
        c.scales[i] = σ
    end
    _low_rank_cholesky!(c.diagonal, c.gains, c.rotation, c.scales, c.U) || return false
    logdet = correction = zero(T)
    for x in c.diagonal
        logdet, correction = _compensated_add(logdet, correction, log(x))
    end
    lognorm[1] = _radial_lognormalizer(family, T, d, logdet)
    return isfinite(lognorm[1])
end

@kernel function _finish_low_rank_kernel!(μ, candidate, residual, lognorm, history,
                                         slot, failures, index)
    if !_finish_low_rank!(μ, candidate, residual, lognorm, history, slot)
        _record_native_failure!(failures, index, 0, _MOMENT_FIT_INVALID)
    end
end

function _preflight_moment_fit_kernels(device,
        state::_PreparedMomentSampler{S,O,L,H}, buffers) where {S,O,L,H<:_PackedLowRankBank}
    kernel = _finish_low_rank_kernel!(KernelAbstractions.get_backend(buffers.normal))
    _preflight_kernel_argument(device, kernel, state.workspace.candidate_scale)
    return nothing
end
