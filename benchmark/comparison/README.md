# Cross-package sampler comparison

From the repository root, use Julia 1.13 and the committed manifest:

```sh
julia --project=benchmark/comparison -e 'using Pkg; Pkg.instantiate()'
julia --threads=16 --project=benchmark/comparison benchmark/comparison/compare.jl --cuda
```

Omit `--cuda` for CPU only. CUDA is a benchmark dependency, but CPU runs do not
require CUDA hardware. The script prints Markdown tables, package versions, hardware,
thread counts, the package revision, and the manifest SHA-256. It saves each
completed seed to `benchmark/comparison/results.toml` and refuses to overwrite
an existing result unless `--resume` is given. Resume requires the same package
revision, manifest, hardware, thread count, and sample budgets:

```sh
julia --threads=16 --project=benchmark/comparison benchmark/comparison/compare.jl --cuda --resume
```

Print a saved result without sampling again:

```sh
julia --project=benchmark/comparison benchmark/comparison/compare.jl --report benchmark/comparison/results.toml
```

The default uses three timed seeds per method and model. Independent-chain MCMC retains
16,384 draws from each of 16 independent chains. Each importance-sampling run
returns 262,144 weighted draws. Accuracy checks use the analytic linear-regression
posterior and eight reference chains of 8,192 draws for the other models.
Reference runs are untimed and use different seeds.
Keep the accelerator otherwise idle. On a shared CPU host, record load and
inspect timing ranges. BLAS and FFTW use one thread. Julia uses the thread count
given at launch. The 16 CPU MCMC chains use Julia's default thread pool.

Each seed uses up to three timed executions within a five-second BenchmarkTools
budget. A full execution may exceed that budget. The median supplies the seed's
elapsed time. Raw elapsed and GC times remain in the TOML file. CPU and CUDA
calls for the same importance sampler run consecutively, not concurrently.

The headline uses weight ESS for importance samplers, minimum bulk ESS for
NUTS, MH, and slice sampling, and minimum mean ESS for EnsembleMCMC.
These are different diagnostics, each divided by elapsed time.
The report also prints R-hat, divergences, posterior-mean error, and timing ranges.
EnsembleMCMC includes DE, Stretch, snooker, and Gaussian replacement candidates
with model-specific settings. The headline shows only the selected move per
model. All held-out move rows remain in the detailed report. Width-screen trials
remain in the raw screening file.
The September 17 measurements used remote `main` at
`2942c10d5de675863ec5c216e9137ff4e28b81be`, including its workload-aware CPU
scheduling. The current environment pins `5fcb74c1a7c19bedf95795644fb6296901d25d0e`
(0.0.2). The September 22 refresh measures that revision on fresh held-out seeds.
It does not relabel archived measurements or establish a cross-version speedup.
Each report records its measured revision in addition to the package version.

## Conditional signal-background proposal

`signal_background_conditional.jl` compares LAIS-RAM with a model-specific
conditional proposal used through ordinary importance sampling:

```sh
julia --threads=16 --project=benchmark/comparison benchmark/comparison/signal_background_conditional.jl signal-conditional.toml
julia --threads=16 --project=benchmark/comparison benchmark/comparison/signal_background_conditional.jl --cuda signal-conditional-cuda.toml
julia --project=benchmark/comparison benchmark/comparison/signal_background_conditional.jl --report signal-conditional-cuda.toml
```

Use a Git checkout and the committed manifest. Each run returns 262,144 weighted
draws. The conditional workflow first draws 65,536 CPU LAIS samples, fits a
proposal, discards the pilot draws, and uses an independent production stream.
Both workflows retain LAIS's separate 4,096-draw width pilot. All pilot,
fitting, setup, transfer, production and final-mean costs are timed.

The frozen proposal has three four-dimensional Student-t components, 5% of
the exact global prior, and five conditionally independent Student-t detector
effects. All Student-t laws have eight degrees of freedom. The full mixture
density enters every weight. This does not alter LAIS or the target model.
The native adapter uses private package hooks and stays in this benchmark.

Six fresh seeds alternate workflow order. BenchmarkTools measures each complete
run once after compilation. The TOML records elapsed and GC times, host
allocations, load, moments, weights' ESS, versions, and source/data hashes.
The script refuses to overwrite a result file and can print partial saved runs.
CPU and CUDA tables remain separate. Fitting stays on CPU for both paths.
CUDA production keeps proposal parameters, target data, draws and weights on
device until the final mean, apart from the fixed-size failure summary.

The moment checks retain the archived NUTS reference and existing tolerances.
Neither these checks nor weight ESS certify tail accuracy. The new table does
not replace the repository's headline results or its reference estimates.

## Scalar and batch regression targets

`batch.jl` compares explicit batch callbacks with the scalar targets on linear,
logistic, Poisson and robust regression. It uses all six importance samplers,
three seeds and 262,144 retained draws per run. It preserves the existing
proposal settings, adaptation budgets and independent DM-PMC/LAIS pilot.
Both the pilot and main run use the selected target mode.

```sh
julia --threads=16 --project=benchmark/comparison benchmark/comparison/batch.jl
julia --project=benchmark/comparison benchmark/comparison/batch.jl --report benchmark/comparison/batch-results.toml
```

The default runs CUDA only. Add `--cpu` for both backends or `--cpu-only` for CPU.
Use `--resume` to continue a saved run with matching settings and provenance.
The script saves raw measurements after each seed and writes a Markdown table.
CPU scalar and CUDA runs use one BLAS thread. Batch CPU uses sixteen BLAS
threads throughout the timed run, including fitting and setup, because the
callback owns parallelism. Each row records this setting.
Compare the full execution strategies, not only callback dispatch overhead.

The CPU callback reuses an observation-by-8192 scratch matrix and threads the
likelihood sums across samples. The GPU callback allocates scratch directly on
the device, once per call, capped at 8192 columns or the actual batch width.
At 1024 observations in Float64, this is at most 64 MiB. Both paths evaluate
likelihood values without computing unused gradients. Scratch allocation and
required data transfers remain inside the timed run. The reported bytes and
allocation counts are **host** measurements, not device memory measurements. CUDA memory
pools and compilation are warm. Each seed interleaves four complete executions
per mode in ABBA and BAAB blocks. Starting order changes across seeds, models
and methods. Both full workloads compile before timing. Full GC runs before
each measured execution, outside timing. CUDA synchronizes inside the timed
operation after the final mean transfer.

Times include fitting, pilot tuning, scratch setup, transfers, sampling and
posterior-mean estimation. Post-run ESS and accuracy diagnostics are excluded.
Each seed uses median timing and the last same-seed result. Diagnostics run only
after both balanced blocks. The report retains execution order, per-call times,
GC time, host allocations and load. Its paired ratio divides mean batch time by
mean scalar time within each block, then reports the median and range across
blocks. A ratio above one means batching took longer.

Interleaving reduces drift but does not remove rapid contention. CPU load also
affects GPU setup. Compare package revisions with the same driver, dependency
versions and settings in interleaved executions. Scalar/batch comparisons do not
test whether the original scalar path regressed. Older blocked-timing reports
remain readable, but cannot resume under this paired protocol.

The September 28 reports cover AMIS and LAIS-RAM on all four regression
models at package revision `680fc23`, including the threaded/value-only callback
and native device-scratch changes described above.
The [CPU report](batch-cpu-2026-09-28-paired.md) and
[CUDA report](batch-cuda-2026-09-28-paired.md) retain every measured time and
accuracy warning. Their raw TOML files include the execution chronology and
source hashes. These are separate scalar/batch comparisons, not replacements
for the cross-package table below. The earlier
[CPU](batch-cpu-2026-09-22-paired.md) and
[CUDA](batch-cuda-2026-09-22-paired.md) reports remain archived. Do not infer
cross-version speedups from separate timing windows.

The paired ratios favour batching for all measured CPU cases and CUDA LAIS-RAM.
CUDA AMIS ratios for Poisson and robust regression span one across blocks,
so these cases do not establish a consistent benefit. Scalar/batch posterior
means agree within `1.1e-12` and variances within `4.2e-14` across both backends.
Linear LAIS-RAM fails moment checks in both modes on both backends; all other
measured cases pass. CUDA LAIS batch targets also make substantially more host
allocations than scalar targets. The reports retain these costs and warnings.
Those linear rows used the archived 1,024-step RAM warmup. The
[linear rerun](batch-linear-2026-09-28-population.md) with the diagnosed
warmup of 16 (see [Linear population settings](#linear-population-settings))
passes both modes on both backends, with maximum mean error 0.013 posterior SD
and variance error 0.020, and paired batch/scalar ratios of 0.285 (CPU) and
0.428 (CUDA). Its host allocations are far lower because the shorter warmup
makes far fewer dependent steps.

Run this subset with the current callbacks from the repository root in a session launched with
`--threads=16 --project=benchmark/comparison`:

```julia
include("benchmark/comparison/batch.jl")
BatchComparison.compare(methods=(:amis, :lais), cpu=true, cuda=false,
    output="batch-cpu-new.toml")
BatchComparison.compare(methods=(:amis, :lais), cpu=false, cuda=true,
    output="batch-cuda-new.toml")
```

## Published results

The [current combined report](results-2026-09-22-refresh-comparison.md) shows one
selected EnsembleMCMC move per model. It refreshes all four moves at 0.0.2 and
retains every non-Ensemble row unchanged.
Selection uses the highest mean ESS / mean seconds among the accuracy-eligible,
width-selected candidates in the independent screen. It never selects on the
reporting seeds. This selects DE for eight schools and Gaussian replacement
with shrinkage 1 for the other five models. All 18 selected-move runs pass the
moment checks. Signal-background retains an R-hat warning. Measurements use a
shared host and a different window from the archived non-Ensemble rows.
Raw files retain their original source hashes, versions, and timings.
Print the report without sampling:

```sh
julia --project=benchmark/comparison benchmark/comparison/compare.jl --report benchmark/comparison/results-2026-09-22-refresh-comparison.toml
```

Rebuild the combined TOML and Markdown from the saved raw artifacts:

```julia
include("benchmark/comparison/ensemble.jl")
EnsembleComparison.report(
    ensemblefile="benchmark/comparison/ensemble-results-2026-09-22-refresh.toml",
    screenfile="benchmark/comparison/ensemble-screen-2026-09-22-refresh.toml",
    output="benchmark/comparison/rebuilt-comparison.toml",
)
```

Run this in the comparison environment. It reuses the archived
`signal-background-results-2026-09-17.toml` and writes TOML and Markdown without
sampling or changing the raw files. The fresh screen uses seeds 8301–8303 and
held-out validation uses 9401–9403. The frozen selection and screen hash are in
`ensemble-selection-2026-09-22-refresh.toml`. The combined report records the
screening hash and retains a baseline when no screening candidate passes.
This occurred only for signal-background DE, which is ineligible for the
headline. Both DE and snooker fail held-out variance checks on that model.
The archived CAIS CPU and LAIS-RAM CUDA warnings remain visible.

The [September 17 selection report](results-2026-09-22-comparison.md) remains
unchanged. The default `ensemble.jl --report` command rebuilds that archive,
not the fresh report above.

The [previous combined report](results-2026-09-16-comparison.md) remains archived.
Print it without sampling:

```sh
julia --project=benchmark/comparison benchmark/comparison/compare.jl --report benchmark/comparison/results-2026-09-16-comparison.toml
```

That previous report reuses the published IS, AMIS, CAIS, NUTS, MH, and slice rows.
Only DM-PMC and LAIS with the independent 4,096-draw pilot, first-order GRAMIS,
and the three ensemble moves receive new measurements. Main populations remain
at 16 proposals and four rounds. Existing reference moments are reused.
Every row names its raw source. Archived rows use seeds 1001–1003 and one
timed execution per seed. Refreshed rows use seeds 7101–7103 and the bounded
repeat policy above. Archived rows lack per-run variance checks.

`refresh.jl` reproduces that earlier selective refresh. It reuses
completed importance-sampler rows from `results-2026-09-16-partial.toml`.
Use `--resume` to continue its saved run or `--report` to rebuild the combined
table without sampling. For a fresh run on another machine, use `compare` with
a new output path and the same explicit settings. Do not reuse recorded timings
as measurements of that machine.

The refreshed measurements record host load and CPU affinity. On Linux,
`taskset --cpu-list` can select a fixed set of cores. No cores are reserved.

CPU and GPU tables are separate. Only the highest CPU rate per model is bold.
The separate [fitted-LAIS study](lais.md) includes full AMIS pilot costs,
matched static controls, and the longer-run degradation case. Its named README
rows use two fresh seeds and do not replace the main LAIS-RAM measurements.
First-order GRAMIS-CAIS uses the same 16-proposal Student-t bank and four-round
budget, repulsion strength 0.1, and the models' checked analytic gradients.
The [earlier report](results-2026-09-16-long.md) remains archived. Its benchmark
source is retained at commit `11dbb99`.
The earlier short-chain results remain in `results-2026-09-16.toml`.
The earlier, larger accuracy run is retained in `accuracy-2026-09-16.toml`. Print its separate
accuracy-based comparison with:

```sh
julia --project=benchmark/comparison benchmark/comparison/compare.jl --accuracy-report benchmark/comparison/accuracy-2026-09-16.toml
```

To reuse those completed reference moments without sampling new references:

```julia
include("benchmark/comparison/compare.jl")
references = SamplerComparison.TOML.parsefile("benchmark/comparison/accuracy-2026-09-16.toml")
SamplerComparison.compare(; cuda=true, references)
```

See the [benchmark guide](../../docs/src/guide/benchmarks.md) for the models,
cost basis, ESS definitions, and limits of the comparison.

## Ensemble ESS

Fresh comparisons use `4d` walkers and retain **16,384 sweeps per walker**.
This is a time-axis budget, not 262,144 pooled walker positions. The old linear
configuration had only 2,048 sweeps. Longer histories improve the stability of
the diagnostic, but do not remove autocorrelation or guarantee good mixing.

DE keeps `gamma0=2.38/sqrt(2d)` and `sigma=1e-5`. Linear starts exactly at
stationarity under the fitted Gaussian, so its warmup is zero. Its Stretch width
is `1+2.151/sqrt(d)`, supported by the independent Gaussian study. Other models
start with 1,024 warmup sweeps and their move's default width. These choices are
starting points, not a requirement to use one setting across different targets.
All moves use `ThreadedExecutor` and pay for the common timed Laplace fit.

`ensemble.jl` screens Stretch and snooker widths separately for each model.
It also screens Gaussian replacement shrinkage at 0.5, 0 and 1 using the same
4d walkers. It retains the reviewed DE baseline. It uses three screening seeds, keeps every
trial, and selects by standardized posterior-mean squared error times run time,
subject to the usual mean and variance checks. The subsequent run freezes those
settings and uses three different seeds with 16,384 retained sweeps. Offline
configuration search is separate from each run's timed fit and warmup.

```sh
julia --threads=16 --project=benchmark/comparison benchmark/comparison/ensemble.jl --screen
julia --threads=16 --project=benchmark/comparison benchmark/comparison/ensemble.jl
```

The first command writes `ensemble-screen.toml`; the second writes
`ensemble-results.toml` and prints the table. Both refuse to overwrite results.
The driver requires a completed screen for every requested model and move.
To reuse an older screen without Gaussian replacement, restrict `only_methods`
to `(:ensemble, :stretch, :snooker)`. Gaussian replacement needs a fresh screen.
New screens reuse the [updated signal-background reference](signal-background-accuracy.toml)
and the other references from `results-2026-09-17-comparison.toml`.
The September 22 refresh uses held-out seeds 9401–9403. Reproduce its protocol
in a Julia session launched with `--threads=16 --project=benchmark/comparison`:

```julia
include("benchmark/comparison/ensemble.jl")
EnsembleComparison.screen(output="screen-new.toml")
EnsembleComparison.compare(screenfile="screen-new.toml", seed_start=9401,
    output="ensemble-new.toml")
```

To select settings directly, pass `ensemble_settings` to `compare`:

```julia
settings = Dict("linear" => Dict("EnsembleMCMC Stretch / CPU" =>
    Dict("scale" => 1.38, "warmup" => 0, "walkers" => 128)))
SamplerComparison.compare(; only_methods=(:stretch,), ensemble_settings=settings)
```

The accepted override keys are `walkers`, `sweeps`, `warmup`, and the move's
`gamma0`/`sigma`, `scale`, or Gaussian `shrinkage`. Results store the resolved values for every seed.
Resume checks the settings, budget, and configuration-search provenance. The
ensemble driver records its source hash, screening file hash, seeds, criterion,
and cases with no eligible candidate. Archived tables keep their original
shorter histories and are not relabelled as measurements of the new settings.

For each coordinate, average the walkers within each sweep. Estimate the mean's
MCSE from this time series with MCMCDiagnosticTools, then divide the marginal
variance by the squared MCSE. The reported ESS is the smallest coordinate value.
This follows the ensemble-average construction in
[Goodman and Weare, section 3](https://cims.nyu.edu/~weare/papers/d13.pdf).
The [MCSE implementation](https://julia.arviz.org/MCMCDiagnosticTools/#Monte-Carlo-standard-error)
accounts for serial dependence. Cross-walker lag covariance enters through the
sweep means. R-hat splits that time series, not the walkers. This mean ESS is
not rank-normalized bulk ESS. Short ensemble histories can give noisy estimates.

## Signal-background

The sixth model is the signal-plus-background posterior from the
[BAT.jl paper example](https://github.com/bat/BAT.jl/blob/3ab3baf1d1666fcd22c08e6f4db3089feec57c39/examples/paper-example/paper_example.jl).
Its unchanged CSV data and license are in [data/signal-background](data/signal-background/README.md).
The target has nine free parameters and 37 events from five detectors. It uses
the original Poisson counts, exponential background, fixed Gaussian signal,
and hierarchical background priors.

The four bounded parent parameters use logistic coordinates. Detector rates use
a noncentred lognormal representation. The target includes the corresponding
Jacobian and prior, and supplies an analytic gradient for NUTS and GRAMIS.
The scalar target serves CPU and CUDA. Diagnostics use these common sampling
coordinates for every method. The benchmark omits parameter-independent density
constants, so its log normalizer is not BAT's absolute evidence.

To measure the non-ensemble methods against the updated reference:

```julia
include("benchmark/comparison/compare.jl")
references = SamplerComparison.TOML.parsefile("benchmark/comparison/signal-background-accuracy.toml")
SamplerComparison.compare(; selected=[6], cuda=true, references, seed_start=8501,
    only_methods=(:is, :amis, :dmpmc, :cais, :lais, :gramis, :nuts, :mh, :slice),
    pilot=(nsamples=4096, scale_limits=(0.25, 2.0)),
    output="benchmark/comparison/signal-background-results.toml")
```

The archived report records both source CSV hashes. The target does not use
truth columns or event source labels. The archived reference used eight NUTS
chains with 8,192 retained draws each. Its maximum R-hat was 1.0004 and minimum
bulk ESS was 23,801.

### Variance check

The variance of coordinate 3, the logit of the background mean, depends
strongly on upper-tail draws. The archived reference of 0.3143 is low.
Fresh comparisons use 512 NUTS chains with 8,192 draws each for this model.
The chain count does not depend on Julia's thread count.

Run the [accuracy comparison](signal_background_accuracy.jl) without
repeating the archived timing measurements:

```sh
julia --threads=8 --project=benchmark/comparison \
  benchmark/comparison/signal_background_accuracy.jl signal-background-accuracy.toml
```

The [accuracy artifact](signal-background-accuracy.toml) records the NUTS
seed, the benchmark environment, and coordinate-3 variance and weight ESS for
100 separate runs of IS and AMIS. Pass it as `references=TOML.parsefile(path)`
to `compare` to reuse the reference. The variance is 0.3410 ± 0.0021 (MCSE).
Each run uses 262,144 draws. Errors below use seeds 1001–1100 and include
reference uncertainty.

| CPU method | Signed coordinate-3 variance error ± SE | Median weight ESS |
|:--|--:|--:|
| IS | −10.2% ± 3.7% | 10,775 |
| AMIS | −16.1% ± 0.9% | 60,594 |

The signed errors show a shortfall that the per-run gate does not detect.
Weight ESS does not measure variance precision. The archived timing
reports retain their original reference and settings.

The September 28 diagnosis measured the following per-run failure rates
against the archived reference over seeds 8501–8512 and 8601–8650:

| Sampler | CPU failures | CUDA failures |
|:--|--:|--:|
| CAIS | 5/62 | 5/62 |
| LAIS-RAM | 2/62 | 3/62 |

These are seed variation, not backend differences. Matched random streams give
the same CPU and CUDA results. Three seeds per row cannot resolve such rates.
Report failure rates over many seeds for tail-dominated coordinates.

New importance-sampling rows therefore store `variance_mcse`, the delta-method
standard error of each weighted variance. With normalized weights `w`, it is
`sqrt(sum(w_i^2 * ((x_ik - mu_k)^2 - v_k)^2))`. A coordinate fails only when its
variance error exceeds both 30% and three combined standard errors. The
comparison uses `hypot(run_mcse, reference_mcse)` for independent estimates.
The reference MCSE comes from the autocorrelation-aware standard deviation
MCSE and the delta method. The detailed table divides the absolute variance
error by that combined MCSE. Missing reference MCSE preserves the old
comparison. Rows without a run MCSE keep the 30% rule.

The run MCSE sees only the drawn points. It can be low under heavy-tailed
weights and tends to zero when one weight dominates.
In a 512-draw Gaussian test with infinite weight variance, its median was
0.3–0.9 of the spread of the variance estimate over repeated runs. A
low standard error makes the check stricter. The gate does not detect missed
tail mass or replace signed comparisons over independent seeds. Passing rows
can show z values above 10 when their variance error is below 30%.

The [September 28 rerun](signal-background-results-2026-09-28-gates.md) of the
importance-sampling rows reproduces every September 17 estimate, ESS, and
variance exactly. Only the gate result changes. LAIS-RAM CUDA seed 8501 now
passes: its coordinate-3 variance error is 0.44, but only 1.3 standard errors.
CAIS CPU seeds 8501 and 8502 still fail the mean check. Timings are
provisional shared-host measurements at load average 114–123.

### Conditional proposal at comparable CPU time

Use the model-specific conditional proposal when coordinate-3 variance accuracy
matters. Fit it to an independent AMIS pilot, then discard the pilot draws.
The benchmark times the fit and fresh importance draws together. The conditional
law models detector effects given the global parameters, including the background
mean. General AMIS remains unchanged.

```sh
julia --threads=8 --project=benchmark/comparison \
  benchmark/comparison/signal_background_time_accuracy.jl \
  "$PWD/benchmark/comparison" conditional-time-results.toml
```

The [raw results](signal-background-time-accuracy.toml) record the source and
environment. Timing seeds 1901–1906 select the conditional draw count without
using accuracy. Seeds 2201–2300 compare both methods in alternating order
against the same reference. Times are medians with interquartile ranges.

| CPU method | Total draws | Signed variance error ± SE | Variance RMSE [95% interval] | Seconds [IQR] |
|:--|--:|--:|--:|--:|
| AMIS | 262,144 | −16.2% ± 0.9% | 17.6% [16.2%, 18.8%] | 0.097 [0.096, 0.101] |
| Conditional fit + fresh IS | 98,304 | −2.0% ± 0.9% | 7.1% [6.3%, 7.9%] | 0.103 [0.072, 0.128] |

The conditional budget includes 24,576 pilot draws and 73,728 retained draws.
The paired bootstrap RMSE ratio is 0.40 [0.36, 0.46]. Error intervals include
reference uncertainty. Median host allocation volume was 228 MB for the
conditional fit and 102 MB for AMIS. These are CPU results for this model and
functional, not a change to the archived ESS/s comparison.

## Independent width pilot

The optional pilot tunes one common multiplier for the Gaussian or Student-t bank's existing
scale factors. It preserves centres, correlation shapes, degrees of freedom,
proposal count, and masses. Its own draw budget does not change the main
sampler's budget or round schedule. A separate random stream supplies pilot
draws, which are discarded from the main result.

```julia
include("benchmark/comparison/compare.jl")
SamplerComparison.compare(;
    pilot=(nsamples=4096, scale_limits=(0.25, 2.0)),
    output="width-pilot-results.toml",
)
```

This pilot applies to DM-PMC and LAIS-RAM. The full pilot cost counts in ESS/s,
and the report saves its duration, draw count, and selected width multiplier.
It uses a bounded scalar search for the estimated importance-weight second
moment. Pilot samples and distance buffers stay on the selected device. The
optimizer reads one scalar objective between evaluations.

The pilot improves the initial fixed linear bank in a controlled check, but
does not resolve its later DM-PMC or LAIS centre adaptation. It remains opt-in.
The linear population settings below address that adaptation problem.
This is benchmark code, not a new package tuning API. The objective follows the
weight-variance criterion discussed by
[Akyildiz and Miguez](https://arxiv.org/abs/1903.12044).
Their exponential-family convergence results do not establish a guarantee for
this finite Student-t mixture pilot.

## Linear population settings

`compare` and `batch.jl` default to `LINEAR_POPULATION_SETTINGS`: linear
DM-PMC uses 256 proposals over two rounds, and linear LAIS-RAM keeps 16
proposals over four rounds with a RAM warmup of 16 steps instead of 1,024.
Every other model and method keeps `DEFAULT_POPULATION`. Pass `settings=Dict()`
to reproduce the archived count-16, warmup-1,024 rows. The `warmup` key applies
to LAIS-RAM only; MCMC chain warmup is unchanged.

The September 28 diagnosis established the cause of the archived linear
failures. With 262,144 draws, the 1,024-step RAM warmup moves the 16 upper
centres to posterior-typical positions (whitened squared radius per dimension
about 1), and DM-PMC's first resampling does the same. Sixteen fixed-width
kernels at such centres in 32 dimensions form an over-dispersed mixture
(whitened mixture variance about 2.3), so weight ESS collapses to tens and a
few draws dominate the moments. The LAIS and DM-PMC weight laws were verified
against independent `Distributions` mixtures to `1e-13`, and DM-PMC resampling
frequencies passed chi-square checks, so this is a configuration problem, not
an implementation defect. No lower width from 0.5 to 2.0 times the pilot value
passes. A static oracle mixture with exact posterior-draw centres needs 256
components to pass, which sets the DM-PMC count. Warmup 16 passed 10 of 10
held-out seeds for LAIS-RAM; count 256 with two rounds passed 15 of 15 for
DM-PMC. Warmup 16 keeps the LAIS centres near the pilot bank, so that
configuration behaves mostly as static MIS with a light upper chain; it is not
evidence that adaptation helps on this model.

The [linear rerun](results-2026-09-28-linear-population.md) with these
settings on seeds 8301–8303 passes every check:

| Sampler / device | Mean seconds | ESS/s range | Max pooled-mean error / SD | Max variance error |
|:--|--:|--:|--:|--:|
| DM-PMC / CPU | 8.67 | 49–130 | 0.049 | 0.125 |
| DM-PMC / CUDA | 0.774 | 740–1,200 | 0.039 | 0.156 |
| LAIS-RAM / CPU | 3.57 | 11,000–20,000 | 0.004 | 0.019 |
| LAIS-RAM / CUDA | 0.365 | 71,000–220,000 | 0.007 | 0.024 |

These are shared-host timings at load above 100 on the 128-thread host, taken
in a separate window from the published comparison; they reuse that
comparison's reference and are not a cross-version speedup claim. The archived
linear DM-PMC and LAIS-RAM rows in the published comparison remain as measured.

## Fixed Gaussian covariances

[Elvira et al., section 5.3](https://victorelvira.github.io/assets/papers/elvira2017improving_pre.pdf)
use Gaussian proposals with fixed covariances `sigma^2 * I`. Resampling changes
their centres, not their covariances. The paper tests several widths. It does
not prescribe an automatic covariance update or a universal bandwidth.

Select this family explicitly in the comparison:

```julia
include("benchmark/comparison/compare.jl")
settings = Dict("linear" => Dict("DM-PMC / CPU" => Dict(
    "family" => "gaussian", "scale" => 1.0, "count" => 256, "rounds" => 4,
)))
SamplerComparison.compare(; selected=[1], only_methods=[:dmpmc], settings,
    output="gaussian-dmpmc.toml")
```

Here the covariance is `scale^2 * L * L'`, where `L` is the timed Laplace factor.
This preserves correlations and applies the isotropic bandwidth in whitened
coordinates. It adapts the paper's setup to regression, rather than copying
its absolute widths into coefficient units. The value above is an example,
not a recommended bandwidth. The optional width pilot also supports this family.

Omitting `family` retains Student-t proposals with eight degrees of freedom.
Their covariance is `8/6 * scale^2 * L * L'`. Archived settings and result
tables retain that interpretation. Family and width changes require new runs.
The pilot fits the initial bank only. It does not prevent later centre
adaptation from degrading the mixture approximation.

## Archived offline configuration search

`tune.jl` searches DM-PMC and LAIS proposal width, population size, and round
count at the full 262,144-draw budget. It preserves every measured trial.
Seed 2101 screens the grid. Seeds 2102 and 2103 check the three best eligible
settings. Eligibility requires mean errors below 0.2 posterior standard
deviations and marginal variance errors below 30% on every pilot seed.
Selection uses the geometric mean of pilot ESS/s. These checks do not establish
tail or mode accuracy.

```julia
include("benchmark/comparison/tune.jl")
PopulationTuning.tune(; cuda=true, output="population-pilots-cuda.toml")
# In a separate process, with the same CPU thread count as the final run:
PopulationTuning.tune(; output="population-pilots-cpu.toml")
```

The archived search used separate seeds 5001–5003 for final comparisons and froze
settings before those runs. Each final run still paid for its own Laplace fit, proposal
preparation, warmup or adaptation, sampling, and mean calculation. The offline
configuration search is separate and must be disclosed with its raw trials.
Any additional per-run proposal-tuning step belongs inside `run_method` and
the timing interval.

The raw pilot artifacts remain separate from the headline table:

| Artifact | Scope |
|:--|:--|
| `population-pilots-2026-09-16-cuda.toml` | Full offline configuration search |
| `results-2026-09-16-tuned-cuda.toml` | Held-out results with the selected population counts and rounds |
| `width-pilot-20260916.toml` | Earlier CPU prototype with stratified pilot draws, not the final random-mixture pilot |
| `rejected-cais-pilot-20260916.toml` | Rejected covariance-pilot experiment |
| `gramis-cuda-20260916.toml` | Initial CUDA GRAMIS validation, superseded by the refresh |
