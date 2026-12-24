# [Numerical integration](@id integration-tutorial)

Importance sampling also estimates ordinary integrals.
No Bayesian model or observed data is required.

Consider

```math
I=\int_{\mathbb R^3}\exp(-\lVert x\rVert^2)\,dx=\pi^{3/2}.
```

## Nonnegative integrands

```@example integration
using ImportanceSamplers, PureRNGs, Statistics

logintegrand(x) = -sum(abs2, x)
proposal = SphericalGaussian(zeros(3), 1.0)
samples = importance_sample(
    Threefry4x32(8), logintegrand,
    ImportanceSampling(proposal; nsamples=20_000),
)

(estimate=exp(lognormalizer(samples)), reference=pi^(3/2))
```

The log target is the logarithm of the integrand.
The normalized proposal supplies draws over the integration domain.

For plain IS, the estimate is the average of ``f(x_i)/q(x_i)``.
The package stores this ratio in log form.

## Monte Carlo error

For independent contributions with finite variance, the relative standard
error of the integral estimates the standard error of its logarithm:

```@example integration
(; logZ, mcse) = lognormalizer(samples; mcse=true)
Z = exp(logZ)
(estimate=Z, monte_carlo_se=Z * mcse, interval=exp.((logZ - 1.96mcse, logZ + 1.96mcse)))
```

The interval uses a normal approximation on the log scale. Keep `logZ`
and `mcse` if exponentiation would overflow or underflow. The error
describes Monte Carlo variation, not bias or missed tails.

```@setup integration
contributions = exp.(samples.logweights)
Main.Figures.integration(contributions)
```

![The running integral estimate approaches the exact value as the sample size grows.](integral.svg)

The blue line shows the estimate from the first `n` draws of the same run.
The band spans two estimated Monte Carlo standard errors on either side.
The dashed line marks the exact integral. Nearby estimates share draws.

## Signed integrands

A signed integrand has no real logarithm everywhere.
Choose a positive envelope ``g`` and write the integrand as ``g(x)h(x)`` instead.

The same samples estimate

```math
J=\int_{\mathbb R^3}e^{-\lVert x\rVert^2}\cos(x_1)\,dx
=\pi^{3/2}e^{-1/4}.
```

```@example integration
estimate = exp(lognormalizer(samples)) * mean(x -> cos(x[1]), samples)
(estimate=estimate, reference=pi^(3/2) * exp(-1/4))
```

Here `logintegrand` defines ``\log g`` and the function passed to `mean` defines ``h``.
The product equals the ordinary weighted average
``n^{-1}\sum_i g(x_i)h(x_i)/q(x_i)``.

This estimate can have either sign. It needs proposal support wherever ``g h`` contributes
and finite variance for conventional Monte Carlo error estimates.
The displayed product can overflow if its positive normalizer is too large.
Large-scale signed integrals need sign/log-absolute accumulation instead of that product.

## Constrained domains

A proposal may live directly on the domain, or a transform may map unconstrained draws into it.
The target must use the same reference measure as the proposal.

[Constraints and named parameters](@ref transforms-guide) explains Jacobian adjustments.
The standalone [integration example](https://github.com/JuliaBayes/ImportanceSamplers.jl/blob/main/examples/numerical_integration.jl)
also treats a one-dimensional integral.
