# [Static multiple importance sampling](@id static-mis)

Static MIS samples a fixed bank of proposals.
A complete scheme selects both the generating proposal and the weight denominator.

## Bimodal example

```@example static
using ImportanceSamplers, PureRNGs, Statistics

function logtarget(x)
    a = -abs2(x + 2) / 2 + log(0.3)
    b = -abs2(x - 2) / 2 + log(0.7)
    m = max(a, b)
    return m + log(exp(a - m) + exp(b - m)) - log(2pi) / 2
end

bank = ProposalBank([
    SphericalGaussian(-2.0, 1.2),
    SphericalGaussian( 2.0, 1.2),
], [0.3, 0.7])
algorithm = ImportanceSampling(
    bank; nsamples=10_000, mis_scheme=StratifiedMixture(),
)
samples = importance_sample(Threefry4x32(42), logtarget, algorithm)

(mean=mean(samples), reference_mean=0.8, lognormalizer=lognormalizer(samples))
```

The target is a normalized two-mode Gaussian mixture.
The population's masses match its two mixture masses, while the proposals are wider.

```@setup static
Main.Figures.mixture(bank, logtarget)
```

![The weighted component densities overlap between the two modes.](mixture.svg)

The two shaded densities include their respective masses, 0.3 and 0.7.
Their sum (dashed) supplies the denominator for every draw under
`StratifiedMixture()`. The solid blue curve is the target.

`samples.provenance.proposal_id` identifies the generating bank entry.
The bank keeps its input order and stable one-based identifiers.

## Selection and weighting schemes

For masses ``\alpha_j``, define
``\psi(x)=\sum_j\alpha_jq_j(x)``.
Every raw weight has the form ``\log\pi(x)-\log d_i(x)``.

| Scheme | Proposal assignment | Denominator | Density cost per draw |
|:--|:--|:--|:--|
| `StratifiedMixture()` | Stratified masses | Full mixture ``\psi`` | All active proposals |
| `RandomMixture()` | Independent categorical draws | Full mixture ``\psi`` | All active proposals |
| `StandardMIS()` | Stratified masses | Generating proposal | One proposal |
| `PartialDeterministicMixture(groups)` | Stratified masses | Mixture within the generating proposal's group | Group size |

Stratification spreads assignment uniforms across equal strata before applying the mass CDF.
It does not promise identical component counts in every run.

Partial groups must partition every bank identifier exactly once:

```julia
scheme = PartialDeterministicMixture([[1, 2], [3, 4]])
algorithm = ImportanceSampling(four_proposal_bank; nsamples=10_000, mis_scheme=scheme)
```

Within a group, nominal masses are renormalized to sum to one.
Zero-mass proposals keep their identifiers but generate no samples.

## Density cost and support conditions

A full-mixture denominator shares density information across proposals.
Its cost grows with the number of active proposals.
A generating-proposal denominator is cheaper but has a stricter support condition.

For an unbiased linear normalizer estimate:

- Full-mixture schemes need the aggregate mixture to cover the target.
- `StandardMIS` needs each active proposal to cover the target.
- Partial mixtures need each active group mixture to cover the target.

These statements also require integrability.
They do not imply finite variance or unbiased logarithms.

## Fitting components from pilot draws

When the component locations are unknown, start with a broad proposal.
Use [`fit_mixture`](@ref) to fit a bank, then estimate the mean with fresh draws.

```@example static
wide = SphericalStudentT(5.0, 0.0, 3.0)
exploratory = importance_sample(Threefry4x32(45), logtarget,
    ImportanceSampling(wide; nsamples=8192))
fit = fit_mixture(exploratory; max_components=6, defensive_mass=0.05)
draws = importance_sample(Threefry4x32(46), logtarget,
    ImportanceSampling(fit.bank; nsamples=10_000, mis_scheme=RandomMixture()))
(masses=fit.bank.masses, diagnostics=fit.diagnostics,
 estimate=mean(draws), mcse=importance_mcse(identity, draws), reference=0.8)
```

The fit splits weighted draws along principal axes, then merges groups
when the gain in projected Gaussian log density does not justify separate
group labels. The number of components need not equal the number of modes.
Use comparable coordinate scales since the split criterion uses total variance.

Here, the last of at most six components has 5% of the proposal mass.
It fits the entire pilot with twice the fitted scale. Include it in the
mixture denominator. It cannot guarantee coverage of modes the pilot missed.
Set `defensive_mass=0` to omit it. The bank returns on the CPU even for
a CUDA pilot.

## Fitting mixture masses

If the components are known, fit only their masses. This changes all
active masses, including any defensive allocation. Start with equal masses,
then use an independent run for the estimate:

```@example static
initial = ProposalBank(bank.proposals)
pilot = importance_sample(Threefry4x32(43), logtarget,
    ImportanceSampling(initial; nsamples=1024); save_logtargets=true)
fitted = fit_masses(pilot, initial; functional=identity, min_mass=0.05)
production = importance_sample(Threefry4x32(44), logtarget,
    ImportanceSampling(fitted; nsamples=10_000, mis_scheme=RandomMixture()))
(masses=fitted.masses, estimate=mean(production),
 mcse=importance_mcse(identity, production), reference=0.8)
```

For pilot density ``p``, target ``\pi`` and raw weights ``w_i=\pi(x_i)/p(x_i)``,
[`fit_masses`](@ref) approximately minimizes

```math
\sum_i \frac{w_i\,\pi(x_i)\,h_i^2}{\sum_j \alpha_j q_j(x_i)}.
```

Omit `functional` for the normalizer (``h_i=1``; He and Owen, Eq. 15, without controls).
For a self-normalized expectation use ``h_i=f(x_i)-\hat\mu``, centered at the
pilot weighted mean. This targets asymptotic variance under random mixture
assignment, not the exact variance of stratified sampling.

Each iteration minimizes a reciprocal upper bound using the current mixture
responsibilities. It stops when each mass changes by at most `sqrt(eps(T))`
in relative terms, or returns the last iterate after `maxiters` updates.
Highly overlapping components can converge slowly. Both pilot and fitted
mixtures must cover the target. A positive floor keeps every initially active
proposal, but cannot recover unseen modes or guarantee lower variance.

Use the bank in the returned coordinates, including after a volume-preserving
[`QuadraticCoupling`](@ref). Native proposals must match the sample precision.
Named layouts and Reactant are unsupported. For a CUDA pilot, use a native
static bank. Sample-sized work stays on device; only checks, summaries and
component masses cross devices.

## Sources

- He and Owen, [*Optimal mixture weights in multiple importance sampling*](https://arxiv.org/abs/1411.3954).
- Elvira et al., [*Generalized Multiple Importance Sampling*](https://arxiv.org/abs/1511.03095).
- [CPU reproducer](https://github.com/JuliaBayes/ImportanceSamplers.jl/blob/main/validation/reproducers/static_mis.jl).
- [Standalone example](https://github.com/JuliaBayes/ImportanceSamplers.jl/blob/main/examples/static_mis.jl).

Use [Devices](@ref devices-guide) for backend support and [Proposals](@ref proposals-guide) for bank construction.
