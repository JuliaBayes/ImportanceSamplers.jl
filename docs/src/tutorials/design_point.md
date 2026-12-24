# [Rare-event probabilities](@id design-point-tutorial)

Let `u` have two independent standard normal coordinates. Failure occurs
when the load `0.6u[1] + 0.8u[2]` reaches five. The load is standard normal,
so the exact failure probability is about `2.8665e-7`. A direct simulation
of 20,000 draws usually sees no failures.

## Proposal fit

Define a signed margin `g`, positive on the safe side. The design point is
the point on `g(u) = 0` closest to the origin in standard-normal coordinates.
Find it using the smooth margin, **not** its indicator:

```@example reliability
using ImportanceSamplers, PureRNGs, Statistics

g(u) = 5 - 0.6u[1] - 0.8u[2]
gradient(u) = [-0.6, -0.8]
fit = fit_design_point(g, zeros(2); grad=gradient)
(centre=mean(fit.proposal), diagnostics=fit.diagnostics)
```

The fitted Gaussian has centre `[3, 4]` and unit covariance. The boundary
bisects this proposal, so exactly half its probability lies in failure.
This symmetry does not hold for general curved boundaries. A 50% failure
rate alone does not ensure finite variance. For example, `scale=0.5`
preserves the split here but makes the proposal tails too light.

## Probability estimate

Use the **normalized** input density on the failure region and zero elsewhere.
Its integral is the failure probability.

```@example reliability
logfailure(u) = g(u) <= 0 ? -log(2π) - sum(abs2, u) / 2 : -Inf
algorithm = ImportanceSampling(fit.proposal; nsamples=20_000)
samples = importance_sample(Threefry4x32(42), logfailure, algorithm)
contributions = exp.(samples.logweights)
(
    fraction_in_failure=mean(isfinite, samples.logweights),
    probability=exp(lognormalizer(samples)),
    monte_carlo_se=std(contributions) / sqrt(length(samples)),
)
```

```@setup reliability
using CairoMakie
fig = Figure(size=(680, 380), fontsize=17)
ax = Axis(fig[1, 1]; xlabel="u₁", ylabel="u₂", aspect=DataAspect(),
          topspinevisible=false, rightspinevisible=false)
θ = range(0, 2π; length=200)
for radius in 1:3
    lines!(ax, radius .* cos.(θ), radius .* sin.(θ); color=("#4063d8", 0.6))
end
lines!(ax, [-1, 7], [7, 1]; color=:black, linestyle=:dash, linewidth=2)
draws = samples.samples[:, 1:400]
fail = isfinite.(samples.logweights[1:400])
for (idx, color, label) in ((.!fail, "#9558b2", "Safe"), (fail, "#cb3c33", "Failure"))
    scatter!(ax, draws[1, idx], draws[2, idx]; color=(color, 0.55), markersize=6, label)
end
scatter!(ax, mean(fit.proposal)...; color=:black, marker=:xcross, markersize=16,
         label="Design point")
axislegend(ax; position=:rb, framevisible=false)
limits!(ax, -3.5, 7.5, -3.5, 7.5)
save("boundary.svg", fig; pt_per_unit=1)
```

![The original density lies mostly below the boundary. The shifted proposal samples both sides.](boundary.svg)

The blue circles mark distances one, two and three from the original mean.
The proposal centres on the cross, five units from the origin. Of the first
400 proposal draws, those above the dashed line are failures.

The fraction counts failures under the proposal. Each failure contributes
the original density divided by the proposal density. Safe draws contribute
zero. The mean over **all** draws estimates the original probability:

```math
\widehat P_f=\frac{1}{n}\sum_{i=1}^n
\mathbf{1}\{g(u_i)\leq 0\}\frac{\phi(u_i)}{q(u_i)}, \qquad u_i\sim q.
```

Normalizing the weights first would instead condition on failure.
The standard error above applies to independent fixed-proposal draws.

## Fitting without gradients

[`fit_cross_entropy`](@ref) uses a pilot run to move the Gaussian mean.
It needs a signed margin, which can have corners. Use the continued RNG
for fresh production draws:

```@example reliability
pilot = fit_cross_entropy(Threefry4x32(14), g, zeros(2); nsamples=1024)
production = importance_sample(pilot.rng, logfailure,
    ImportanceSampling(pilot.proposal; nsamples=20_000))
(
    thresholds=pilot.diagnostics.thresholds,
    centre=mean(pilot.proposal),
    probability=exp(lognormalizer(production)),
    monte_carlo_se=std(exp.(production.logweights)) / sqrt(length(production)),
)
```

By default the pilot selects the lowest 10% of margins, including ties,
until that cutoff reaches zero. The last update uses **all** failures.
Each update weights selected draws by the original density divided by
the current proposal density. The fitted mean therefore targets the mean
conditional on failure, not the closest boundary point. This is the
fixed-covariance Gaussian case of
[de Boer et al., Algorithm 2.1](https://people.smp.uq.edu.au/DirkKroese/ps/aortut.pdf#page=13).
One shift can miss separated failure regions.

## Adaptive and multiple proposals

The fitted proposal also initializes AMIS or N-PMC. To measure uncertainty
with adaptive or stratified draws, repeat the entire run independently:

```@example reliability
function failure_summary(target, algorithm)
    estimates = map(1:16) do seed
        draws = importance_sample(Threefry4x32(seed), target, algorithm)
        exp(lognormalizer(draws))
    end
    (probability=mean(estimates), monte_carlo_se=std(estimates) / sqrt(length(estimates)))
end

adaptive = AMIS(fit.proposal; rounds=3, round_size=2_048)
failure_summary(logfailure, adaptive)
```

The standard error describes the average of 16 runs. It does not measure
[AMIS bias](@ref amis-method) or detect missed failure regions.
For a two-sided load, start on opposite sides and use a mixture denominator:

```@example reliability
margin(u) = 9 - u[1]^2
both = fit_design_point(margin, [[-1.0], [1.0]]; grad=u -> -2u)
logtails(u) = margin(u) <= 0 ? -log(2π)/2 - u[1]^2/2 : -Inf
mis = ImportanceSampling(both.proposal; nsamples=20_000, mis_scheme=StratifiedMixture())
(centres=mean.(both.proposal.proposals), estimate=failure_summary(logtails, mis))
```

The reference probability for `abs(u[1]) ≥ 3` is approximately 0.002700.
Each draw uses the full mixture in its denominator. A proposal near +3
alone rarely draws below −3. A method that divides by each generating
density separately can therefore give unstable estimates even with both
centres present.

The same bank can initialize DM-PMC, APIS, CAIS, LAIS, HAIS or first-order
GRAMIS under their usual [conditions](@ref choosing-method). For a hard
indicator, a fitted centre may have zero target density. Check initial
support for MCMC moves. The gradient of the margin is **not** a target
gradient for HMC or GRAMIS.

## Search and limitations

[`fit_design_point`](@ref) projects the origin onto each linearized boundary.
It shortens the step until a merit function combining squared distance and
absolute margin decreases sufficiently. This is a local search. Different
starts may reach the same point or a stationary point that is not closest.
Inspect the centres and diagnostics before sampling.

Fit design points on the CPU. For non-Gaussian inputs, express the margin and target in
independent standard-normal coordinates first. Pass the fitted proposal to
the sampler before [device transfer](@ref devices-guide).

See [Zhang and Der Kiureghian (1995)](https://doi.org/10.1007/978-0-387-34866-7_32)
for the reliability problem and [Haukaas and Der Kiureghian, §3.5.5](https://peer.berkeley.edu/sites/default/files/0314_t._haukaas_a._der_kiureghian.pdf#page=129)
for the improved HLRF search and Armijo condition.
