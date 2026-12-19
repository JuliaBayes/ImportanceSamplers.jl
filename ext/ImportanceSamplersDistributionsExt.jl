module ImportanceSamplersDistributionsExt

import DensityInterface: logdensityof, logfuncdensity
import Distributions
import Distributions: logccdf, logcdf, logpdf
import ImportanceSamplers
import LinearAlgebra
import LogExpFunctions: logsubexp, logsumexp
import SpecialFunctions: erfcx
import Statistics

function _cpu_gaussian_location(proposal)
    location = Statistics.mean(proposal)
    device = ImportanceSamplers.MLDataDevices.get_device(location)
    device === nothing || device isa ImportanceSamplers.MLDataDevices.AbstractCPUDevice ||
        throw(ArgumentError("Distributions Gaussian conversion requires a CPU proposal; transfer it explicitly first"))
    return location
end

function _representable_gaussian_variance(variance)
    all(value -> isfinite(value) && value > zero(value), variance) || throw(
        ArgumentError("MvNormal conversion requires finite positive covariance in the proposal precision"),
    )
    return variance
end

function Distributions.Normal(proposal::ImportanceSamplers._GaussianProposal{F,L}) where {F,L<:Number}
    return Distributions.Normal(_cpu_gaussian_location(proposal), Statistics.std(proposal))
end

function Distributions.MvNormal(
    proposal::ImportanceSamplers._GaussianProposal{F,L,S},
) where {F,L<:AbstractVector,S<:ImportanceSamplers._SphericalGaussianScale}
    location = _cpu_gaussian_location(proposal)
    variance = _representable_gaussian_variance(abs2(ImportanceSamplers.proposal_scale_factor(proposal)))
    return Distributions.MvNormal(location, variance * LinearAlgebra.I)
end

function Distributions.MvNormal(
    proposal::ImportanceSamplers._GaussianProposal{F,L,S},
) where {F,L<:AbstractVector,S<:ImportanceSamplers._DiagonalGaussianScale}
    location = _cpu_gaussian_location(proposal)
    variance = _representable_gaussian_variance(Statistics.var(proposal))
    return Distributions.MvNormal(location, LinearAlgebra.Diagonal(variance))
end

function Distributions.MvNormal(
    proposal::ImportanceSamplers._GaussianProposal{F,L,S},
) where {F,L<:AbstractVector,S<:ImportanceSamplers._FactorGaussianScale}
    location = _cpu_gaussian_location(proposal)
    # PDMat retains this existing factor; it materializes covariance but does not refactor it.
    factor = LinearAlgebra.Cholesky(copy(ImportanceSamplers.proposal_scale_factor(proposal)), 'L', 0)
    return Distributions.MvNormal(location, Distributions.PDMat(factor))
end

ImportanceSamplers._default_mass_type(proposal::Distributions.Distribution) =
    float(eltype(proposal))

const _Truncated = Distributions.Truncated{<:Union{
    Distributions.Normal, Distributions.LogNormal, Distributions.Exponential,
    Distributions.Laplace, Distributions.Pareto, Distributions.Rayleigh,
}}
const _Mixture = Distributions.MixtureModel{Distributions.Univariate,Distributions.Continuous}

ImportanceSamplers._supports_bulk_draw(::Union{_Truncated,_Mixture}) = true

function _interval_logmass(base, lo, hi)
    # The cached CDF difference can lose the entire right tail. Subtract on
    # the smaller side and resolve close endpoints once, outside the draw loop.
    f = logccdf(base, lo) < -log(2) ? logccdf : logcdf
    a, b = f(base, lo), f(base, hi)
    logmass = if lo ≈ hi || isapprox(a, b; atol=sqrt(eps()), rtol=sqrt(eps()))
        Float64(logsubexp(f(base, big(lo)), f(base, big(hi))))
    else
        logsubexp(a, b)
    end
    isfinite(logmass) || throw(ArgumentError("truncation requires finite log probability"))
    return logmass
end

function _conditional_logpdf(base, lo, hi)
    logmass = _interval_logmass(base, lo, hi)
    return x -> logpdf(base, x) - logmass
end

function _conditional_logpdf(d::Distributions.Laplace, lo, hi)
    # Moving an external mode to the nearest bound only rescales the density.
    μ, σ = Distributions.params(d)
    base = Distributions.Laplace(clamp(μ, lo, hi), σ)
    logmass = _interval_logmass(base, lo, hi)
    return x -> logpdf(base, x) - logmass
end

function _conditional_logpdf(d::Distributions.Normal, lo, hi)
    μ, σ = Float64.(Distributions.params(d))
    anchor = clamp(μ, lo, hi)
    a = (anchor - μ) / σ
    # Measure both the quadratic and the integral relative to the nearest
    # point to the mode. Absolute tail log densities can round to one value.
    logscale = if abs(a) < 1
        logpdf(d, anchor) - _interval_logmass(d, lo, hi)
    else
        -_normal_tail_logwidth(abs(a), σ, hi - lo)
    end
    return function (x)
        t = (x - anchor) / σ
        return logscale - t * (a + t / 2)
    end
end

function _normal_tail_logwidth(a, σ, width)
    w = width / σ
    loss(t) = t * (a + t / 2)
    # Avoid subtracting nearly equal scaled tails. For a ≥ 1 Simpson's
    # relative error here is O(loss(w)^4).
    if loss(w) < sqrt(sqrt(eps()))
        return log(width) + log((1 + 4exp(-loss(w / 2)) + exp(-loss(w))) / 6)
    end
    tail(t) = erfcx(t / sqrt(2))
    return log(σ) + log(sqrt(π / 2) * (tail(a) - exp(-loss(w)) * tail(a + w)))
end

function _conditional_logpdf(base::Distributions.Exponential, lo, hi)
    # Shift to the lower bound before dividing by the scale.
    d = convert(Distributions.Exponential{Float64}, base)
    logmass = logcdf(d, hi - lo)
    return x -> logpdf(d, x - lo) - logmass
end

function _conditional_logpdf(base::Distributions.LogNormal, lo, hi)
    # Center log coordinates before division by a small scale. Adjacent x can
    # have identical rounded logarithms but very different conditional densities.
    μ, σ = Float64.(Distributions.params(base))
    median = clamp(exp(μ), lo, hi)
    anchor = isfinite(median) && median > 0 ? median : 1.0
    center = Float64(μ - log(big(anchor)))
    z(x) = abs(x - anchor) < anchor / 2 ? log1p((x - anchor) / anchor) : log(x) - log(anchor)
    score = _conditional_logpdf(Distributions.Normal(center, σ), z(lo), z(hi))
    return x -> x > 0 ? score(z(x)) - log(x) : -Inf
end

function ImportanceSamplers._proposal_density(q::_Truncated)
    T = Distributions.partype(q)
    lo, hi = Float64.(extrema(q))
    score = _conditional_logpdf(q.untruncated, lo, hi)
    return logfuncdensity(x -> lo <= x <= hi ? T(score(Float64(x))) : T(-Inf))
end

function ImportanceSamplers._proposal_density(q::_Mixture)
    weights = Distributions.probs(q)
    active = findall(!iszero, weights)
    components = map(i -> ImportanceSamplers._proposal_density(Distributions.component(q, i)), active)
    # PureRNGs selects in proportion to the weights, whose sum need not be exactly one.
    logs = map(i -> log(weights[i]), active)
    logs .-= log(sum(Float64, weights))
    return logfuncdensity(x -> logsumexp(
        logs[i] + logdensityof(components[i], x) for i in eachindex(logs)
    ))
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.Uniform)
    return ImportanceSamplers.BoxUniform(Distributions.params(proposal)...)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.Gamma)
    return ImportanceSamplers.IndependentGamma(Distributions.params(proposal)...)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.Laplace)
    return ImportanceSamplers.IndependentLaplace(Distributions.params(proposal)...)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.Normal)
    location, scale = Distributions.params(proposal)
    return ImportanceSamplers.SphericalGaussian(location, scale)
end

# Older Distributions releases restrict the covariance aliases to Float64.
function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.MvNormal{<:Real,<:Distributions.ScalMat})
    location = collect(Statistics.mean(proposal))
    scale = first(Statistics.std(proposal))
    return ImportanceSamplers.SphericalGaussian(location, scale)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.MvNormal{<:Real,<:Distributions.PDiagMat})
    location = collect(Statistics.mean(proposal))
    scales = collect(Statistics.std(proposal))
    return ImportanceSamplers.DiagonalGaussian(location, scales)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.MvNormal{<:Real,<:Distributions.PDMat})
    location = collect(Statistics.mean(proposal))
    _, covariance = Distributions.params(proposal)
    factor = LinearAlgebra.cholesky(covariance)
    return ImportanceSamplers.FactorGaussian(location, factor)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.TDist)
    dof = only(Distributions.params(proposal))
    T = typeof(dof)
    return ImportanceSamplers.SphericalStudentT(dof, zero(T), one(T))
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.Cauchy)
    location, scale = Distributions.params(proposal)
    return ImportanceSamplers.SphericalStudentT(one(location), location, scale)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.IsoTDist)
    dof, location, _ = Distributions.params(proposal)
    scale_matrix = Distributions.scale(proposal)
    scale = sqrt(first(LinearAlgebra.diag(scale_matrix)))
    return ImportanceSamplers.SphericalStudentT(dof, collect(location), scale)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.DiagTDist)
    dof, location, _ = Distributions.params(proposal)
    scales = sqrt.(LinearAlgebra.diag(Distributions.scale(proposal)))
    return ImportanceSamplers.DiagonalStudentT(dof, collect(location), scales)
end

function ImportanceSamplers._prepare_proposal_input(proposal::Distributions.GenericMvTDist)
    dof, location, _ = Distributions.params(proposal)
    factor = LinearAlgebra.cholesky(
        LinearAlgebra.Symmetric(Distributions.scale(proposal)),
    )
    return ImportanceSamplers.FactorStudentT(dof, collect(location), factor)
end

function ImportanceSamplers._prepare_proposal_inputs(
    proposals::AbstractVector{<:Union{
        Distributions.Normal,
        Distributions.Uniform,
        Distributions.Gamma,
        Distributions.Laplace,
        Distributions.MvNormal,
        Distributions.TDist,
        Distributions.Cauchy,
        Distributions.IsoTDist,
        Distributions.DiagTDist,
        Distributions.GenericMvTDist,
    }},
)
    return map(ImportanceSamplers._prepare_proposal_input, proposals)
end

end
