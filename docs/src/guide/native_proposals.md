# [Proposals](@id proposals-guide)

A proposal supplies normalized draws and their log density.
Its support must cover the regions that contribute to the target integral.

## Reading native proposal parameters

Native Gaussian, Student-t, Gamma, Laplace, and box proposals support
`Statistics.mean`, `var`, `std`, and `cov`. Scalar proposals return scalar
moments; vector proposals return marginal means, variances and standard
deviations, and a covariance matrix. Independent and spherical covariances
retain a `Diagonal` representation; correlated covariances are materialized.
Array results preserve precision and device placement without implicit host
transfers. Means and diagonal standard deviations can borrow proposal storage;
treat returned parameters as read-only or explicitly `copy` them before mutation.
Moments are computed at the proposal's precision. Unrepresentable covariance
matrices can contain `Inf` or `NaN` from overflow; `std` or the stored scale
factor can remain usable when a variance or covariance cannot be represented.

```@example proposals
using ImportanceSamplers, Statistics

q = DiagonalGaussian(Float32[1, -1], Float32[2, 3])
(mean(q), var(q), cov(q), proposal_scale_factor(q))
```

[`proposal_scale_factor`](@ref) reads a Gaussian or Student-t proposal's stored
scale: a scalar for spherical proposals, a `Diagonal` wrapper for diagonal
proposals, or the stored lower-triangular matrix for factor proposals. The result
borrows storage without copying or transferring parameters. For Student-t
proposals this is an elliptical scale factor, not a covariance factor.
Low-rank proposals store diagonal scales and loadings instead of a single factor.

[`current_proposal`](@ref) still returns an independent native snapshot, so its
parameters remain unchanged when the prepared sampler runs again. No methods
for `ProductProposal` or `TransformedProposal` are supplied: named block layouts
need an explicit covariance convention, and nonlinear transformed moments are
not the moments of the base proposal. Individual product blocks or an explicit
transformed proposal's `.base` can be inspected in their own coordinates.

With Distributions.jl loaded, `Normal(q)` converts a scalar native Gaussian and
`MvNormal(q)` converts a spherical, diagonal or factor Gaussian vector. These constructors require CPU
parameters: transfer accelerator proposals explicitly first. Spherical and
diagonal Gaussian representations are retained. Factor conversion copies the
stored lower factor and materializes the covariance required by Distributions,
without refactorization or inversion. Vector means may share storage with the
native proposal and must be treated as read-only.
Spherical and diagonal conversion rejects coordinate variances that underflow
to zero or overflow, since their ecosystem representation requires positive
finite covariance values.

## Gaussian proposals

For a rare event in standard-normal coordinates, [fit a proposal at the
failure boundary](@ref design-point-tutorial) with [`fit_design_point`](@ref).

```@example proposals
using ImportanceSamplers, PureRNGs, LinearAlgebra

scalar = SphericalGaussian(0.0, 2.0)
spherical = SphericalGaussian(zeros(3), 2.0)
diagonal = DiagonalGaussian(zeros(3), [0.5, 1.0, 2.0])

C = [1.0 0.6 0.0; 0.6 2.0 0.2; 0.0 0.2 1.0]
correlated = FactorGaussian(zeros(3), cholesky(Symmetric(C)))

draw, next_rng = rand_next(Threefry4x32(7), correlated)
draw
```

| Constructor | Scale argument | Gaussian covariance |
|:--|:--|:--|
| `SphericalGaussian(mu, sigma)` | Standard deviation | ``\sigma^2 I`` |
| `DiagonalGaussian(mu, scales)` | Marginal standard deviations | `Diagonal(scales .^ 2)` |
| `FactorGaussian(mu, L)` | Lower factor or `Cholesky` | `L * L'` |

The spherical form accepts a scalar or a vector location.
The diagonal and factor forms take vector locations.

```@setup proposals
Main.Figures.proposals()
```

![A narrow proposal gives high log weights in the tails. A matched proposal gives constant weights.](widths.svg)

Width determines which draws carry the most weight. For a standard normal
target, the left panel shows three Gaussian proposals. The right shows their
log weights. A narrow proposal (dotted) rarely visits the tails but gives
those draws large weights. A wide one (dashed) favours central draws.
Matching the target (solid) gives every draw weight one.

Factor a covariance once. Do not pass the covariance itself as `L`.
The implementation uses multiplication and triangular solves, not a covariance inverse.

## Student-t proposals

```@example proposals
proposal = FactorStudentT(
    5.0, zeros(3),
    cholesky(Symmetric(C)),
)
draw, next_rng = rand_next(Threefry4x32(7), proposal)
draw
```

Student-t constructors follow the same layouts:

```julia
SphericalStudentT(nu, mu, sigma)
DiagonalStudentT(nu, mu, scales)
FactorStudentT(nu, mu, L)
```

The first argument is the positive degrees of freedom `nu`.
The factors define a scale matrix ``S``, not the covariance:

```math
\operatorname{Cov}(X)=\frac{\nu}{\nu-2}S,\qquad \nu>2.
```

To obtain a desired covariance factor `Lcov`, use
`sqrt((nu - 2) / nu) * Lcov` as the Student-t factor.

A multivariate Student-t draw uses one shared random radial scale.
A diagonal scale therefore does not make its coordinates independent.

`mean` is the location when `nu > 1` and otherwise returns shape-preserving
`NaN` values. Finite covariance exists only for `nu > 2`. Following
Distributions.jl conventions, scalar `var` and `std` are `Inf` for
`1 < nu <= 2` and `NaN` for `nu <= 1`; multivariate `var`, `std`, and `cov`
return shape-preserving `NaN` values whenever `nu <= 2`. These values retain
the proposal's floating-point precision.

The adaptive methods keep `nu` fixed.
AMIS, NPMC, CAIS, and FirstOrderGRAMIS require `nu > 2` because they fit covariance.
Location-only methods accept any finite `nu > 0`.
None fits `nu` by maximum likelihood.

### Fit from a weighted pilot

To estimate the second moment of a standard normal, give more fitting
weight to draws whose square differs most from the pilot estimate:

```@example proposals
target = SphericalGaussian(0.0, 1.0)
pilot = importance_sample(Threefry4x32(41), target,
    ImportanceSampling(scalar; nsamples=1024))
fit = fit_proposal(pilot; functional=abs2)
production = importance_sample(Threefry4x32(42), target,
    ImportanceSampling(fit.proposal; nsamples=8192))
(estimate=mean(abs2, production), mcse=importance_mcse(abs2, production), reference=1.0)
```

For a self-normalized expectation, [`fit_proposal`](@ref) matches moments
using masses proportional to ``w_i |f(x_i)-\sum_j w_j f(x_j)|`` for normalized
pilot weights ``w_i``. The fit combines these factors in log space: a finite
log weight can matter even if the corresponding probability rounds to zero.
Omit `functional` to fit the ordinary pilot moments.
Neither fit guarantees lower variance. Use the same target and fresh production
draws. [`importance_mcse`](@ref) estimates the error conditional on the fitted
proposal, not the uncertainty in the fit. For device pilots, only scalar
summaries and fitted moments return to CPU. Transfer the prepared sampler as usual.

## Conditional proposals

Use [`ConditionalProposal`](@ref) when local effects depend on global parameters.
Here one global log scale controls the spread of two local effects:

```@example proposals
globals = SphericalGaussian([0.0], 1.0)
parameters(x, j) = (0.0, exp(x[1]))
conditional = ConditionalProposal(globals, 2, parameters)
joint(z) = -z[1]^2 / 2 - 2z[1] - (z[2]^2 + z[3]^2) * exp(-2z[1]) / 2
draws = importance_sample(Threefry4x32(71), joint, ImportanceSampling(conditional; nsamples=256))
extrema(draws.logweights)
```

The target omits only the Gaussian constants, so the log weights agree up to
roundoff. The callback receives the global vector and a one-based local index.
Pass `dof=8.0` for independent Student-t residuals instead. Fit any coefficients
separately and hold them fixed for sampling. For CUDA and Reactant, choose the
proposal precision before transfer and use a device-compatible callback.

For static MIS, give each component the same global layout, number of locals
and callback type. On CUDA and Reactant, store callback parameters in an isbits value.
Each denominator term evaluates its own conditional density at the observed
global and local coordinates.

## [Low-rank correlations](@id low-rank-correlations)

Use one column of `U` per shared Gaussian factor. The diagonal scales
describe the independent noise left after accounting for those factors.

```@example proposals
U = [1.0 0.0; 0.4 0.3; 0.0 -0.5]
q = LowRankGaussian(zeros(3), ones(3), U)
heavy = LowRankStudentT(5.0, zeros(3), ones(3), U)
draws = importance_sample(Threefry4x32(45), q, ImportanceSampling(heavy; nsamples=1024))
mean(draws)
```

The Gaussian covariance and Student-t scale matrix are both
`Diagonal(scales .^ 2) + U * U'`. For `d` coordinates and `r` factors,
preparation costs `O(d (1 + r²))` and each draw and density costs `O(d (1 + r))`.
Static MIS accepts different ranks within one family. On CUDA, use a
device-compatible target. Standalone `rand_next` and `logdensityof` use CPU storage.

Fit a proposal to the pilot above, then adapt it with fresh draws:

```@example proposals
initial = fit_proposal(draws; rank=1).proposal
method = AMIS(initial; rounds=3, round_size=1024)
run = prepare_sampler(Threefry4x32(46), q, method)
result = importance_sample!(run)
mean(result), cov(current_proposal(run))
```

The fit selects the largest remaining marginal variance at each pivot.
It retains the residual diagonal and adds a ridge. Rank zero fits marginal
scales only. A Student-t still has one shared random radius.
The fit works on weighted sample rows without forming a dense covariance.
It approximates correlations, not the density used for weighting.

AMIS and N-PMC keep the initial rank. DM-PMC and APIS move centres and keep
the loadings and scales fixed. LAIS and HAIS can also adapt marginal widths
with `adapt_scales=true`, preserving the correlation matrix.

[CAIS](@ref cais-method) and [FirstOrderGRAMIS](@ref gramis-method) fit
each component at its initial rank. Ranks may differ. Use one low-rank
family throughout the bank:

```@example proposals
bank = ProposalBank([LowRankGaussian(fill(m, 3), ones(3), U[:, 1:1]) for m in (-0.5, 0.5)])
run = prepare_sampler(Threefry4x32(47), q, CAIS(bank; rounds=3, round_size=1024))
mean(importance_sample!(run))
```

Each fit preserves the marginal variances. If a loading row accounts for
nearly all its variance, the fit shifts a small share to the independent
diagonal. A zero marginal variance still fails without regularization.
The weights use the actual proposal density, not a projected target.

## Uniform boxes

`BoxUniform(lower, upper)` defines a scalar interval or a product of coordinate
intervals. Bounds must be finite, ordered, and have matching precision and shape.
The proposal copies vector bounds and has constant density within the box.

```@example proposals
box = BoxUniform([-2.0, 0.0], [2.0, 3.0])
box_samples = importance_sample(
    Threefry4x32(17), box, ImportanceSampling(box; nsamples=256),
)
extrema(box_samples.logweights)
```

The target equals the normalized proposal, so every log weight is zero.
Scalar bounds, such as `BoxUniform(0.0, 1.0)`, produce scalar samples.
Density evaluation includes the endpoints and returns `-Inf` outside the box.
Intervals with a finite pair of bounds remain supported even when their width
overflows the chosen floating-point type.

Plain IS and static MIS accept fixed boxes. Covariance-adaptive methods do not
adapt their bounds. A box cannot cover an unbounded target. For overlapping or
disjoint boxes, the MIS scheme determines whether support coverage is required
from the complete mixture, each proposal, or each group.

## Independent Gamma proposals

`IndependentGamma(shape, scale)` uses the shape–scale convention, not shape–rate.
Scalar parameters define one Gamma variable. Matching vectors define independent
coordinates with means `shape .* scale` and variances `shape .* scale.^2`.

```@example proposals
gamma = IndependentGamma([0.5, 5.0], [2.0, 0.2])
gamma_samples = importance_sample(
    Threefry4x32(18), gamma, ImportanceSampling(gamma; nsamples=256),
)
extrema(gamma_samples.logweights)
```

Parameters are fixed in plain IS and homogeneous static MIS banks. AMIS and N-PMC
fit Gamma shapes and scales from weighted marginal means and variances.
Direct Gamma proposals differ from exponentiated Gaussian proposals, especially near zero.

DM-PMC and APIS instead retain each configured coordinate variance `v` and update
the mean `m`. They reconstruct `shape = m^2/v` and `scale = v/m`.
Holding the constructor's Gamma scale fixed would not preserve variance.
The target must have positive-coordinate support. Resampling near zero can
produce tiny shapes and cause underflow in later draws, especially in `Float32`.
These calls fail explicitly without clipping parameters or discarding samples.

```@example proposals
gamma_bank = ProposalBank([
    IndependentGamma([20.0, 30.0], [0.25, 0.25]),
    IndependentGamma([24.0, 28.0], [0.25, 0.25]),
])
gamma_target = IndependentGamma([30.0, 36.0], [0.2, 0.2])
gamma_prepared = prepare_sampler(Threefry4x32(20), gamma_target,
    APIS(gamma_bank; rounds=3, round_size=1_024))
importance_sample!(gamma_prepared)
current_proposal(gamma_prepared)
```

Native sampling reserves eight rejection candidates per coordinate. Gamma
random buffers occupy `17 * dimension * nsamples` floating-point elements;
packed MIS also retains a coordinate draw buffer. Exhaustion, underflow to zero,
or a nonfinite draw fails the complete call. No sample is discarded or clipped.
Very small shapes may therefore be unusable at a chosen precision.

## Independent Laplace proposals

`IndependentLaplace(location, scale)` defines a scalar Laplace law or independent
coordinates. Its mean is `location` and its coordinate variances are `2 .* scale.^2`.
Each coordinate uses one uniform draw, without rejection sampling.

```@example proposals
laplace = IndependentLaplace([0.0, 1.0], [1.0, 0.5])
prepared = prepare_sampler(Threefry4x32(19), laplace,
    AMIS(laplace; rounds=3, round_size=1_000))
laplace_samples = importance_sample!(prepared)
current_proposal(prepared)
```

AMIS and N-PMC fit independent Gamma and Laplace proposals by marginal moment
matching. Gamma uses `shape = mean^2 / variance` and `scale = variance / mean`.
Laplace uses `location = mean` and `scale = sqrt(variance / 2)`.
These fits do not learn correlations and are not maximum-likelihood fits.
Nonpositive variances or unrepresentable fitted parameters fail the call without
replacing the last committed proposal. No parameter clipping or Gaussian ridge is applied.

DM-PMC, APIS and LAIS also accept independent Laplace populations. They update
locations and preserve coordinate scales. APIS uses local weighted means, not
weighted medians. LAIS moves locations through its upper MCMC transition.

## [Method compatibility](@id proposal-method-support)

| Family | Fixed IS/static MIS | AMIS/N-PMC | DM-PMC/APIS | LAIS | CAIS/FirstOrderGRAMIS |
|:--|:--|:--|:--|:--|:--|
| Spherical, diagonal, factor Gaussian and Student-t | Yes | Yes | Yes | Yes | Yes |
| Low-rank Gaussian and Student-t | Yes | Fixed rank | Fixed scales and loadings | Yes | Fixed rank |
| Conditional | Yes | No | No | No | No |
| Box-uniform | Yes | No | No | No | No |
| Independent Gamma | Yes | Marginal moment fits | Fixed coordinate variance | No | No |
| Independent Laplace | Yes | Marginal moment fits | Fixed coordinate scale | Fixed coordinate scale | No |

Moving or shrinking boxes can remove target support, so boxes remain fixed.
Unshifted Gamma is not the lower translation family used by LAIS.

## Proposal populations

```@example proposals
bank = ProposalBank([
    SphericalGaussian([-2.0, 0.0, 0.0], 1.0),
    SphericalGaussian([ 2.0, 0.0, 0.0], 1.5),
], [1.0, 2.0])

bank.masses
```

`ProposalBank` copies the inputs and normalizes the masses.
Omitting masses gives equal masses. Some adaptive methods require equal positive masses.

A bank is sampler configuration, not a distribution.
It has no standalone `rand` or `logdensityof` method.
The [MIS scheme](@ref static-mis) defines assignment and weighting.

Native banks use one scalar/vector layout, dimension, floating type, and proposal family.
Mixed-family banks are not supported.
Student-t components may have different degrees of freedom.

## Precision

Native proposals support `Float32` and `Float64` and copy their input arrays.
Use matching types for locations, scales, factors, and Student-t degrees of freedom.

Omitted bank masses use the proposals' precision for native and Distributions.jl
inputs. Unknown generic proposals default to `Float64` masses. Explicit masses
retain their precision, so use single-precision masses for a wholly
single-precision weighted bank:

```@example proposals
bank32 = ProposalBank([
    SphericalGaussian(Float32[-1, 0], 1f0),
    SphericalGaussian(Float32[ 1, 0], 1f0),
], Float32[1, 1])

eltype(bank32.masses)
```

Masses participate in numerical promotion.
A device changes precision only when you request that conversion explicitly.
For boxes, independent Gamma, and independent Laplace, a precision change
revalidates rounded parameters and rebuilds density constants on CPU.
Choose precision before accelerator transfer. To change an already resident
proposal's precision, explicitly return it to CPU first.

## Distributions.jl interface

Loading Distributions.jl activates native conversion for `Uniform`, `Gamma`, `Laplace`,
`Normal`, conventional `MvNormal` forms, `TDist`, `Cauchy`, and supported
multivariate Student-t forms. Uniform remains fixed. Gamma and Laplace also work
with the AMIS/N-PMC marginal moment fits described above.

```julia
using Distributions, ImportanceSamplers

proposal = MvNormal(zeros(3), [1.0 0.6 0.0; 0.6 2.0 0.2; 0.0 0.2 1.0])
algorithm = AMIS(proposal; rounds=4, round_size=2_000)
```

### Mixtures and truncation

Plain IS and static MIS accept a mixture as one CPU proposal.

```julia
using Distributions, ImportanceSamplers, PureRNGs

q = MixtureModel([Normal(-1.0), Normal(1.0)], [0.35, 0.65])
draws = importance_sample(Philox4x32(42), Normal(), ImportanceSampling(q; nsamples=10_000))
```

The denominator is the marginal density `0.35q₁(x) + 0.65q₂(x)`, regardless
of which component generated the draw. A mixture occupies one slot in a bank.
Use `ProposalBank(components(q), probs(q))` to assign separate proposal IDs.

With PureRNGs 0.0.4 and Distributions 0.25.126 or later in the 0.25 series:

| Proposal | Requirements |
|:--|:--|
| `truncated(d, lo, hi)` | Normal, LogNormal, Exponential, Laplace, Pareto or Rayleigh. One or both bounds, with positive probability. |
| `MixtureModel` | One concrete continuous univariate component type. The six families above, their truncations, or Uniform, Weibull, Logistic, Gumbel, Frechet, Cauchy, TriangularDist, Gamma, Chisq, InverseGamma, Beta or TDist. |

Use Float32 or Float64. Components must have valid parameters even at zero
weight. The component type determines the sample precision. Bounds can widen
it. These proposals also work in [products and transforms](@ref transforms-guide)
on CPU. They do not support adaptation or accelerator transfer.

For narrow intervals and remote tails, the sampler computes the proposal's
log probability separately. A target that calls `logpdf` on a truncated
distribution can still use an inaccurate normalization constant. For example,
the conditional log density of a unit exponential on `[1000, 1001]` is
`-(x - 1000) - log(-expm1(-1))` inside the interval. Draws can round to
an endpoint when the interval approaches machine precision.

## Custom CPU proposals

Implement these two operations for the same normalized measure:

```julia
PureRNGs.rand_next(rng, proposal)
DensityInterface.logdensityof(proposal, sample)
```

`rand_next` returns the draw and the continued RNG. A draw may be a scalar,
vector, or named tuple of scalar/vector leaves.
Every draw must keep the same structure, numeric types, and dimensions.

See [Custom proposals and transitions](@ref extension-guide) for a complete example.
Use [transforms](@ref transforms-guide) for constrained support.
