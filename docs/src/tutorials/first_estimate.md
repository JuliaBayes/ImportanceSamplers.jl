# [Weighted estimation](@id first-estimate)

This tutorial estimates the moments of a three-dimensional Gaussian.
The preparation and estimation interface is shared by all samplers.

## Log target

```@example first
using ImportanceSamplers, PureRNGs, Statistics

logtarget(x) = -sum(abs2, x) / 2
nothing # hide
```

Here `x` is the vector being sampled. The function returns
``\log\pi(x)=-\lVert x\rVert^2/2``, not ``\pi(x)``.
The corresponding normalized target is a standard Gaussian in three dimensions.

The omitted normalizing constant does not affect weighted means or variances.

## Proposal and sampling

```@example first
proposal = SphericalGaussian(zeros(3), 1.5)
algorithm = ImportanceSampling(proposal; nsamples=20_000)
samples = importance_sample(Threefry4x32(42), logtarget, algorithm)

(size(samples.samples), length(samples.logweights))
```

The proposal determines the sample dimension. Its second argument is a standard
deviation, not a variance. This proposal is wider than the target.

`Threefry4x32(42)` fixes the random stream for this execution environment.
`nsamples` belongs to the algorithm and specifies the exact output count.

The result stores one sample per column: `samples.samples[:, i]` is the
three-dimensional draw at index `i`.

## Weighted moments

```@example first
(
    mean=round.(mean(samples); digits=3),
    variance=round.(var(samples); digits=3),
    covariance=round.(cov(samples); digits=3),
)
```

The reference mean is `zeros(3)`. The reference covariance is the identity matrix.
Finite-sample estimates differ from these reference values.

These methods use normalized importance weights. In contrast,
`mean(samples.samples; dims=2)` ignores the weights and describes the proposal draws.

```@setup first
Main.Figures.histograms(samples)
```

![The weighted histogram is narrower and follows the standard normal density.](histograms.svg)

Weighting changes the contribution of each draw, not its location.
Both histograms use the same 20,000 first coordinates and bin edges.
The left counts draws. The right sums normalized weights. Both use a density
scale, with the exact target marginal in blue.

Functions of the sampled parameters use the same interface:

```@example first
(
    squared_radius=mean(x -> sum(abs2, x), samples),
    first_coordinate_second_moment=mean(x -> x[1]^2, samples),
)
```

The reference values are three and one, respectively.

## Log weights and effective sample size

```@example first
weights = normalized_weights(samples)
weight_ess = inv(sum(abs2, weights))
(weight_sum=sum(weights), weight_ess=weight_ess, draws=length(samples))
```

The raw log weight is

```math
\ell_i=\log\pi(x_i)-\log q(x_i).
```

`samples.logweights` stores these values. `normalized_weights` returns a new array
``\bar w_i=\exp(\ell_i)/\sum_j\exp(\ell_j)`` without changing the raw log weights.

Weight ESS measures concentration. It lies between one and the draw count when
the weights are valid. It does not test whether important regions were missed.

## Normalizing constant

```@example first
(
    estimate=lognormalizer(samples),
    reference=3log(2pi) / 2,
)
```

`lognormalizer` estimates the logarithm of ``Z=\int\pi(x)\,dx``.
Here ``Z=(2\pi)^{3/2}``, since the target omitted the Gaussian normalization.

Adding a constant to the log target adds that constant to this result.
For Bayesian evidence, retain all prior and likelihood normalization constants.

## Related examples

[Logistic regression](@ref logistic-tutorial) adds observed data and an adaptive proposal.
[Weighted samples](@ref results-guide) covers indexing, intervals, resampling, and diagnostics.
