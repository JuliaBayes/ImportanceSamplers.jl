# [Weighted samples](@id results-guide)

Every sampler returns `WeightedSamples`.
The samples and their weights together define the estimate.

## Weighted moments

```@example results
using ImportanceSamplers, PureRNGs, Statistics

samples = importance_sample(
    Threefry4x32(42), x -> -sum(abs2, x) / 2,
    ImportanceSampling(SphericalGaussian(zeros(3), 1.5); nsamples=5_000),
)

(mean=mean(samples), variance=var(samples), covariance=cov(samples))
```

These `Statistics` methods use normalized importance weights.
`var`, `std`, and `cov` describe the weighted target approximation.
They use `corrected=false`. The usual unweighted sample-size correction is not valid here.

Compute a scalar function of each sampled parameter vector directly:

```@example results
(
    expectation=mean(x -> sum(abs2, x), samples),
    mcse=importance_mcse(x -> sum(abs2, x), samples),
    variance=var(x -> sum(abs2, x), samples),
    probability=mean(x -> x[1] > 0, samples),
)
```

`std(f, samples)` follows the same convention.
The variance describes `f(X)` under the target, not the Monte Carlo error of its estimated mean.
Use [`importance_mcse`](@ref) for independent draws, as in the
[logistic tutorial](@ref logistic-mc-error). For adaptive or stratified designs,
`importance_mcse(f, runs)` estimates the error of the average across independent runs.

## Indexing and provenance

```@example results
samples[1]
```

Scalar indexing returns `(; sample, logweight, provenance)`.
Iteration returns the same aligned records.

| One draw | Storage in `samples.samples` |
|:--|:--|
| Scalar | Length-`n` vector |
| Length-`d` vector | `d × n` matrix |
| Named tuple | Named tuple of vector/matrix leaves |

`samples.logweights` holds the raw log weights.
`samples.provenance` holds aligned identifiers when the method has proposals or rounds.
`samples.diagnostics` contains run-level information.

Pass `save_logtargets=true` to `prepare_sampler` or `importance_sample` to retain
the exact target log densities used in weighting as `samples.logtargets`.
These values are in sampling coordinates, including the forward log Jacobian
when `transform=` is used, even when returned samples have logical coordinates.
They are recorded during sampling without evaluating the target again.
The default is `nothing`, with no additional sample-sized storage or work.
Retained values remain aligned through slicing and explicit device copies;
scalar indexing and iteration still return the same three-field records.

Population methods expose `provenance.proposal_id`.
Adaptive methods expose `provenance.round`.
These are generating identifiers, not a request to recompute weights.

Interpret method diagnostics according to the samples and weights they summarize:

| Diagnostic | Interpretation |
|:--|:--|
| AMIS `round_ess` | Cumulative retained history after retrospective reweighting |
| N-PMC `round_ess`, `adaptation_ess` | Current-round raw estimator weights versus clipped fitting weights |
| CAIS `local_ess` | Proposal-local weights used for covariance fitting |
| LAIS `transition` | Initial, warmup, and production upper-chain work |

The [pilot example](@ref logistic-diagnostics) interprets an AMIS trace.
Compare concentration with retained counts and independent estimates, not an arbitrary ESS cutoff.

## Sample subsets

```@example results
subset = samples[1:100]
(length(subset), mean(subset))
```

Ranges, integer vectors, and Boolean masks return an aligned `WeightedSampleView`.
Its weighted summaries normalize within that subset.

A subset does not preserve the complete estimator.
`lognormalizer(subset)` is therefore unavailable.
A target-dependent selection also changes the population described by the summary.

Results contain separate arrays. Later sampler calls do not change an earlier result.
Treat result arrays as read-only to preserve alignment and weight semantics.

## Weighted quantiles

```@example results
(
    median=median(samples),
    interval=quantile(samples, [0.025, 0.975]),
)
```

Quantiles are component-wise weighted quantiles.
A vector of probabilities gives one output column per probability for vector samples.

Quantiles, medians, scalar indexing, and iteration require CPU storage.
Transfer a GPU result explicitly before using them.

## Resampling

```@example results
draws, next_rng = resample_next(Threefry4x32(7), samples)
(length(draws), mean(draws))
```

The default is multinomial resampling with replacement.
Omitting the count requests `length(samples)` draws.
Use `resample_next(rng, samples, n)` for another count. Pass the returned RNG to
continue the stream.

The returned `UnweightedSamples` contains no importance weights.
Its summaries use ordinary unweighted definitions.
Resampling adds randomness and does not increase the information in the weighted result.
Keep the original result for weighted summaries and normalizer estimates.

## Effective sample size and normalizers

```@example results
weights = normalized_weights(samples)
(ess=inv(sum(abs2, weights)), lognormalizer=lognormalizer(samples))
```

Weight ESS is ``1/\sum_i\bar w_i^2``.
It measures concentration, not mode coverage, tail accuracy, or chain mixing.
Adaptive dependence also prevents treating it as a general independent-sample count.

For a complete result with `n` draws,

```math
\log\widehat Z=\operatorname{logsumexp}(\ell_1,\ldots,\ell_n)-\log n.
```

The linear estimate may be unbiased under a method's assumptions.
Taking its logarithm does not preserve unbiasedness.
Self-normalized expectations generally have finite-sample bias.
AMIS has additional [retrospective-weight caveats](@ref amis-method).

For Bayesian evidence, include all prior and likelihood normalization constants.
With plain IS or [`RandomMixture`](@ref), `lognormalizer(samples; mcse=true)`
returns `(; logZ, mcse)`. The [integration example](@ref integration-tutorial)
converts the log-scale error to the linear scale.

For stratified or adaptive designs, use `lognormalizer(runs; mcse=true)`
with independent complete runs. Each run contributes one linear estimate,
including zeros. The result is the log of their mean, not the mean of their logs.

If every raw log weight is `-Inf`, the plain IS result remains inspectable and
`lognormalizer` returns `-Inf`. Normalized summaries throw `AllZeroWeightsError`.

## Pareto smoothing

[`psis(samples)`](@ref psis) creates a separate result with smoothed weights.
The [Pareto smoothing guide](@ref psis-guide) compares it with raw IS on the same
draws and explains diagnostics, bias, normalizers, and device support.

## Score control variates

[`fit_control_variate`](@ref) fits a correction for one functional from a pilot.
[`control_variate_mean`](@ref) applies it to independent production samples.
The [control-variate guide](@ref control-variates-guide) gives an example and
the required target-score and boundary conditions. Samples and weights stay unchanged.

## Device results

`normalized_weights`, moments, scalar functionals, slicing, and resampling have device paths.
Array outputs stay on the device. Scalar reductions can require synchronization.

For explicit CPU access:

```julia
import MLDataDevices
host_samples = MLDataDevices.CPUDevice()(samples)
```

See [Devices](@ref devices-guide) for backend limits and Reactant scalar results.
