"""
    fit_masses(pilot, bank; functional=nothing, min_mass=eps(eltype(bank.masses)),
               maxiters=100, threaded=true)

Fit the positive masses of a [`ProposalBank`](@ref) for fresh [`RandomMixture`](@ref)
draws. Use a complete plain or full-mixture IS pilot with `save_logtargets=true`
and flat scalar or vector samples. The bank must use the returned coordinates.

Target the normalizer's second moment, or the self-normalized asymptotic variance
for a scalar `functional` (callable or cached vector). Keep inactive entries at
zero and enforce `min_mass` on active entries. A zero floor can lose support.
The iterative fit is approximate; see [Static MIS](@ref static-mis).
"""
function fit_masses(pilot::WeightedSamples, bank::ProposalBank;
                    functional=nothing, min_mass=eps(eltype(bank.masses)),
                    maxiters::Integer=100, threaded::Bool=true)
    samples = pilot.samples
    samples isa AbstractVecOrMat{<:_TransformFloat} ||
        throw(ArgumentError("mass fitting requires flat Float32 or Float64 samples"))
    pilot.logtargets === nothing && throw(ArgumentError("use save_logtargets=true for the pilot"))
    scheme = get(pilot.diagnostics, :mis_scheme, nothing)
    get(pilot.diagnostics, :method, :importance_sampling) === :importance_sampling &&
        scheme in (nothing, :random_mixture, :stratified_mixture) ||
        throw(ArgumentError("use a plain or full-mixture IS pilot"))
    active = _prepare_static_mis_bank(bank)
    ids = active.proposal_ids
    T = promote_type(eltype(bank.masses), eltype(samples), eltype(pilot.logweights),
        eltype(pilot.logtargets), _fit_functional_type(functional, pilot))
    lower = T(min_mass)
    0 <= lower <= inv(T(length(ids))) && (iszero(min_mass) || lower > 0) ||
        throw(ArgumentError("infeasible minimum proposal mass"))
    maxiters > 0 || throw(ArgumentError("maxiters must be positive"))
    device = _storage_device(samples)
    device isa MLDataDevices.ReactantDevice &&
        throw(ArgumentError("mass fitting does not support Reactant"))
    return _with_backend_device(device) do
        prepared = _proposal_density(active)
        if active isa _PackedStaticBank
            scalar = active isa Union{_PackedDiagonalBank,_PackedIndependentBank} &&
                     active.layout isa _ScalarGaussianLayout
            expected = scalar ? (length(pilot),) : (_mis_dimension(active), length(pilot))
            size(samples) == expected ||
                throw(DimensionMismatch("pilot and bank sample layouts differ"))
            eltype(_static_bank_parameters(active)) === eltype(samples) ||
                throw(ArgumentError("pilot and bank sample precisions differ"))
            if !(device isa MLDataDevices.AbstractCPUDevice)
                prepared = _copy_packed_bank(MLDataDevices.with_eltype(device, nothing), active)
            end
        elseif !(device isa MLDataDevices.AbstractCPUDevice)
            throw(ArgumentError("device fitting requires a native static MIS bank"))
        end
        terms, logq = _mass_fit_data(T, pilot, prepared, functional, threaded)
        masses = zeros(T, length(bank.masses))
        masses[ids] = _fit_active_masses(terms, logq, T.(bank.masses[ids]), lower, maxiters, threaded)
        return ProposalBank(bank.proposals, masses)
    end
end

function _mass_fit_data(::Type{T}, pilot, bank, functional, threaded) where {T}
    samples, logw, target = pilot.samples, pilot.logweights, pilot.logtargets
    peak, index = functional === nothing ? (maximum(logw), 0) : findmax(logw)
    isfinite(peak) || throw(AllZeroWeightsError())
    terms = similar(logw, T)
    k = length(bank.logmasses)
    logq = similar(terms, length(terms), k)
    rowpeak = similar(terms)
    scratch = bank isa _ActiveProposalBank ? nothing :
        _allocate_mis_solve_scratch(samples, bank, length(terms))
    tasks = threaded ? Threads.nthreads(:default) : 1
    AcceleratedKernels.foreachindex(terms; max_tasks=tasks, min_elems=4096) do i
        sample = _sample_at(samples, i)
        largest = T(-Inf)
        for j in 1:k
            value = isfinite(logw[i]) ?
                _mis_proposal_logdensity(T, bank, sample, j, scratch, i) : zero(T)
            logq[i, j] = value
            largest = max(largest, value)
        end
        # Dividing numerator and densities by the same row maximum cancels
        # the potentially large common log-density offset before iteration.
        for j in 1:k
            logq[i, j] -= largest
        end
        # A finite target can have zero weight under an infinite pilot density.
        # Exclude that row from both maxima.
        terms[i] = isfinite(logw[i]) ? target[i] : T(-Inf)
        rowpeak[i] = !isfinite(logw[i]) ? T(-Inf) :
            isfinite(largest) && isfinite(target[i]) ? largest : T(NaN)
    end
    # Remove common offsets before combining the target with the row density
    # or the smaller contribution can be rounded away.
    terms .= ifelse.(isfinite.(logw), (terms .- maximum(terms)) .-
        (rowpeak .- maximum(rowpeak)) .+ (T.(logw) .- peak), T(-Inf))
    if functional !== nothing
        # A finite log weight may underflow in the mean but still contribute
        # to the second moment if the new bank has low density there.
        mask = T.(isfinite.(logw))
        _, values = _functional_offsets(functional, pilot, mask, index, threaded)
        _logabs_centered_functional!(values, logw, peak)
        terms .+= 2 .* values
    end
    offset = maximum(terms)
    isfinite(offset) ||
        throw(ArgumentError("bank misses pilot support or second moment is invalid or zero"))
    terms .-= offset
    return terms, logq
end

function _normalize_masses!(masses, lower)
    masses ./= sum(masses)
    while minimum(masses) < lower
        fixed = masses .<= lower
        masses[fixed] .= lower
        free = .!fixed
        masses[free] .*= (1 - count(fixed) * lower) / sum(masses[free])
    end
    return masses
end

function _fit_active_masses(terms, logq, masses::Vector{T}, lower, maxiters, threaded) where {T}
    k = length(masses)
    logmasses = similar(terms, k)
    scores = similar(logq)
    tasks = threaded ? Threads.nthreads(:default) : 1
    _normalize_masses!(masses, lower)
    for _ in 1:maxiters
        copyto!(logmasses, log.(masses))
        AcceleratedKernels.foreachindex(terms; max_tasks=tasks, min_elems=4096) do i
            mixture = T(-Inf)
            for j in 1:k
                mixture = LogExpFunctions.logaddexp(mixture, logmasses[j] + logq[i, j])
            end
            for j in 1:k
                scores[i, j] = isfinite(terms[i]) ? terms[i] - 2 * mixture + logq[i, j] : T(-Inf)
            end
        end
        # Jensen's inequality with current responsibilities majorizes
        # sum(b / q_mix) by sum(c_j / new_mass_j), with
        # c_j = mass_j^2 * sum(b * q_j / q_mix^2). Allocate as sqrt(c_j).
        totals = mapreduce(_logsumexp_accumulator, _merge_logsumexp_accumulators,
            scores; dims=1, init=_logsumexp_accumulator(T(-Inf)))
        proposal = log.(masses) .+ _finish_logsumexp.(vec(Array(totals))) ./ 2
        proposal .= exp.(proposal .- maximum(proposal))
        _normalize_masses!(proposal, lower)
        all(isfinite, proposal) || throw(ArgumentError("nonfinite mixture update"))
        all(isapprox.(proposal, masses)) && return proposal
        masses = proposal
    end
    return masses
end
