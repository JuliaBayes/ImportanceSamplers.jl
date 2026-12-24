# [Adaptive multiple importance sampling](@id amis-method)

AMIS fits one proposal using all retained samples.
Each new generating proposal changes the weights of both new and earlier samples.

## Example

```@example amis
using ImportanceSamplers, PureRNGs, Statistics

function logtarget(x)
    a = x[1] - 1
    b = (x[2] + 1 - 0.8a) / 0.6
    return -(a^2 + b^2) / 2
end

initial = SphericalStudentT(5.0, zeros(2), 2.0)
algorithm = AMIS(initial; rounds=4, round_size=2_000)
rng = Threefry4x32(42)
prepared = prepare_sampler(rng, logtarget, algorithm)
samples = importance_sample!(prepared)

(count=length(samples), mean=mean(samples), covariance=cov(samples))
```

The reference mean is `[1, -1]`.
The initial proposal is spherical, but adaptation learns a full covariance.

```@setup amis
# Replay prefixes to retrieve each generating proposal via the public snapshot API.
fits = map(1:(algorithm.rounds - 1)) do rounds
    prefix = prepare_sampler(rng, logtarget, AMIS(initial; rounds, round_size=algorithm.round_size))
    importance_sample!(prefix)
    current_proposal(prefix)
end
Main.Figures.amis((initial, fits...))
```

![The proposal shifts and rotates towards the elongated target over four rounds.](rounds.svg)

The solid ellipse describes the proposal that generates each round.
The dashed ellipse describes the target. Each contour lies one Mahalanobis
unit from its own mean, using its covariance. The enclosed probabilities
differ between the Student-t and Gaussian laws.

`round_size` is a total count per round.
Use `round_size=[1_000, 2_000, 3_000, 4_000]` for unequal counts.

## Adaptation recurrence

1. Draw new samples from the current proposal.
2. Evaluate their target values.
3. Update every retained sample's temporal-mixture denominator.
4. Fit proposal parameters by weighted moment matching using all retained samples.
5. Retain the fitted proposal for the next round or prepared call.

Target values are not reevaluated for earlier samples.
Student-t adaptation keeps the degrees of freedom fixed and requires `nu > 2`.
The fitted covariance is converted to Student-t scale.

Gaussian and Student-t vector fits learn full covariance. Independent Gamma and
Laplace proposals instead fit marginal means and variances, without correlations
or a covariance ridge. Gamma uses `shape = mean^2 / variance` and
`scale = variance / mean`. Laplace uses `location = mean` and
`scale = sqrt(variance / 2)`. These are moment fits, not maximum-likelihood fits.
Degenerate or unrepresentable independent fits fail without committing new parameters.

## [Covariance stabilization](@id moment-ridge)

Gaussian and Student-t fits add a scale-relative ridge to the weighted covariance:

```math
\Sigma_{t+1}=\widehat{\operatorname{Cov}}_{w_t}(X)
+\sqrt{\operatorname{eps}(T)}\,
  \frac{\operatorname{tr}(\Sigma_t)}{d}I_d.
```

Here `d` is the sampling dimension, `T` is the sample floating-point type, and
``\Sigma_t`` is the previous proposal's actual covariance. The fitting weights ``w_t``
are normalized; the covariance uses their fitted mean and no sample-size correction.
For scalar samples, `d = 1`.
Student-t fits convert the result to scale only after this update.

The coefficient depends on precision and is not a tuning keyword.
It reduces degeneracy risk but does not guarantee a finite, valid factorization.
Independent Gamma and Laplace fits do not use this ridge.

## Retrospective denominator

After round ``t``, with counts ``N_1,\ldots,N_t``, the denominator is

```math
\psi_t(x)=\frac{\sum_{s=1}^tN_sq_s(x)}{\sum_{s=1}^tN_s},
\qquad
\ell_i^{(t)}=\log\pi(x_i)-\log\psi_t(x_i).
```

Counts determine the mixture coefficients.
The final fitted proposal generated no returned draw and does not enter that denominator.

The result includes every round under the final retrospective weights.
`diagnostics.round_ess` and `round_lognormalizers` summarize cumulative history at each round,
not each round in isolation.

## Cost and interpretation

AMIS retains samples and proposal history.
For `T` rounds and `N` total draws, it performs `N` target evaluations and `T * N` proposal-density evaluations.
It accumulates denominators without storing a dense sample-by-proposal density matrix.

The package makes no general finite-sample unbiasedness or consistency claim for adaptive AMIS.
The related MAMIS consistency results concern a different learning rule.
Weight ESS still measures concentration, not proof of tail coverage.

A successful call retains its final fitted proposal.
A failed call preserves the previously committed proposal and leaves the RNG advanced.
See [Adaptation and reuse](@ref reuse-guide).

## Sources

- Cornuet et al., [*Adaptive Multiple Importance Sampling*](https://arxiv.org/abs/0907.1254).
- Marin et al., [modified AMIS consistency analysis](https://arxiv.org/abs/1211.2548).
- [Equation reproducer](https://github.com/JuliaBayes/ImportanceSamplers.jl/blob/main/validation/reproducers/amis.jl).
- [Standalone example](https://github.com/JuliaBayes/ImportanceSamplers.jl/blob/main/examples/amis.jl).
