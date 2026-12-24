# ImportanceSamplers.jl

```@meta
CurrentModule = ImportanceSamplers
```

Importance sampling estimates integrals and expectations using weighted draws.
ImportanceSamplers provides fixed and adaptive proposals, multiple-proposal methods,
and explicit CPU or accelerator execution.

Inputs are a log target, a normalized proposal, and a random-number generator.
The result contains samples and raw log weights.

## Installation

Requires Julia 1.13 or later. Install ImportanceSamplers and PureRNGs with Pkg:

```julia
using Pkg
Pkg.add(["ImportanceSamplers", "PureRNGs"])
```

Prefer an explicit PureRNGs generator on CPU and accelerators.
For compatibility, an explicit `Random.AbstractRNG` supplies one seed for a
new PureRNGs stream. There is no default RNG.
Accelerator and automatic-differentiation packages are optional.

## Weighted sampling

Estimate the mean of a three-dimensional standard Gaussian. Its log density is
`-sum(abs2, x) / 2`, up to an additive constant. Each `x` is a vector of the three
parameters being sampled.

```@example overview
using ImportanceSamplers, PureRNGs, Statistics

logtarget(x) = -sum(abs2, x) / 2
proposal = SphericalGaussian(zeros(3), 1.5)
algorithm = ImportanceSampling(proposal; nsamples=10_000)
samples = importance_sample(Threefry4x32(42), logtarget, algorithm)

(
    mean=round.(mean(samples); digits=3),
    variance=round.(var(samples); digits=3),
    shape=size(samples.samples),
)
```

The proposal is a Gaussian with mean `zeros(3)` and standard deviation `1.5` in
each coordinate. The result stores one draw per column, with a matching raw log
weight in `samples.logweights`.

The reference mean is `[0, 0, 0]` and the marginal variances are `[1, 1, 1]`.
These estimates use the importance weights.
`mean(samples.samples; dims=2)` ignores them and describes the proposal instead.

For plain IS, each log weight is `logtarget(x) - logdensityof(proposal, x)`.
The weights correct for drawing from the proposal rather than the target.

```@setup overview
Main.Figures.overview(samples, proposal)
```

![The proposal has a longer radial tail than the target. Red markers shrink with distance.](weights.svg)

The proposal puts more mass far from the origin. The curves show the distance
distribution under the target (solid) and proposal (dashed). Each red dot marks
one of the first 32 draws on the proposal curve. Its area represents its weight.
All three coordinates contribute to the distance.

The proposal must cover every region that contributes to the expectation.
Weight ESS measures concentration, not whether a run found every mode or tail.

## Tutorials

[Weighted estimation](@ref first-estimate) samples a three-dimensional
target and computes its mean, covariance, and normalizing constant.

The application tutorials cover:

- [Logistic regression](@ref logistic-tutorial): define a posterior, adapt a proposal, and predict a probability.
- [Numerical integration](@ref integration-tutorial): estimate ordinary integrals, including signed integrands.
- [Rare-event probabilities](@ref design-point-tutorial): fit proposals near a failure boundary.

Every tutorial defines its data and runs from top to bottom.
The [plotting functions](https://github.com/JuliaBayes/ImportanceSamplers.jl/blob/main/docs/figures.jl)
use the same draws as the examples. Only the documentation build requires CairoMakie.

## User guide

| Task | Page |
|:--|:--|
| Pass data or use an existing density | [Targets and data](@ref targets-guide) |
| Choose a proposal family and scale | [Proposals](@ref proposals-guide) |
| Use positive, bounded, or simplex parameters | [Constraints and named parameters](@ref transforms-guide) |
| Compute expectations, intervals, or resampled draws | [Weighted samples](@ref results-guide) |
| Reuse a fitted proposal | [Adaptation and reuse](@ref reuse-guide) |
| Choose an importance-sampling method | [Method comparison](@ref choosing-method) |
| Evaluate many samples with matrix operations | [Batch targets](@ref batch-guide) |
| Supply gradients or use automatic differentiation | [Gradients](@ref gradients-guide) |
| Execute on CUDA, Metal, or Reactant | [Devices](@ref devices-guide) |
| Look up a signature | [API reference](@ref api-reference) |

## Documentation versions

`dev` documents the current `dev` branch. Tagged releases retain their own
documentation. `stable` points to the latest release. The site's version selector
provides documentation for each release.
