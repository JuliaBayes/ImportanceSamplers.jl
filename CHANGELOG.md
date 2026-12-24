# Changelog

## Unreleased (0.0.4)

### Added

- Use low-rank and conditional proposal banks in static MIS on CPU, CUDA and Reactant.
- Run low-rank DM-PMC on Reactant and low-rank APIS on Reactant GPU.
- Fit a low-rank Student-t with `fit_proposal(pilot; rank=r)` without forming a dense covariance.
- Adapt low-rank Gaussian and Student-t proposals in AMIS, N-PMC, DM-PMC, APIS, LAIS, HAIS, CAIS and FirstOrderGRAMIS on CPU and CUDA.

### Breaking changes

- Packed low-rank and conditional banks use batched random draws. Seeded static MIS samples and continued streams can differ from 0.0.3.

## 0.0.3

### Added

- Fit Gaussian proposals or proposal banks near a failure boundary with `fit_design_point`.
- Use `fit_cross_entropy` to fit a Gaussian mean shift for rare events without gradients.
- Fit a Student-t proposal to pilot draws with `fit_proposal`, optionally for a specific expectation.
- Fit a Student-t proposal bank with an optional broad component from weighted pilot draws with `fit_mixture`.
- Fit random-mixture probabilities for an existing proposal bank with `fit_masses`.
- Estimate the Monte Carlo standard error of a weighted expectation with `importance_mcse`.
- Estimate log evidence and its Monte Carlo error from independent draws or runs with `lognormalizer(...; mcse=true)`.
- Apply a target log-density ratio to existing draws with `reweight` without changing the original samples.
- Draw local Gaussian or Student-t effects given global parameters with `ConditionalProposal`.
- Represent correlations with diagonal scales and shared factors using `LowRankGaussian` and `LowRankStudentT`.

### Documentation

- Add 19 figures from the worked examples to illustrate proposal choice, weight concentration, adaptation and estimation error.
- Publish the manual once the documentation build and doctests pass, independently of the package tests.

## 0.0.2

### Breaking changes

- Replace `resample(rng, samples)` with `draws, next_rng = resample_next(rng, samples)`. Pass a PureRNGs stream and use the returned stream for the next draw.
- Custom proposals implement `PureRNGs.rand_next(rng, proposal)` instead of `Random.rand` and return `(sample, next_rng)`.
- Custom LAIS transitions return `(next_rng, failure)` from `transition!`. Return `nothing` as the second element on success.
- Sampling and retargeting consume one `UInt64` from an explicit `Random.AbstractRNG` to seed Philox4x32. The same seed no longer reproduces 0.0.1 draws.

### Added

- Native PureRNGs continuation across sampling, adaptation, transitions, and resampling.
- `current_rng` snapshots prepared streams.
- Retain mapped coordinates and Jacobians during importance draws without recording adaptation or MCMC trials.
- Optional `save_logtargets=true` retains sampling-coordinate target log densities without reevaluation.
- Native fixed-length HMC transitions and Hamiltonian adaptive importance sampling.
- Optional local marginal-width adaptation for LAIS and HAIS.
- Batched value/gradient callbacks for HMC and first-order GRAMIS accelerator execution.
- Native proposal moments and scale-factor access, with optional Gaussian conversion to Distributions.jl.
- Native Pareto-smoothed importance sampling with tail diagnostics and separate smoothed results.
- Fitted pairwise quadratic transport with weighted moment or cached-score fitting.
- Pilot-fitted score control variates for scalar weighted expectations.

### Changed

- Device transfer preserves the native random stream without reseeding.
- Require PureRNGs 0.0.4 and, when loaded, Distributions 0.25.126 or later in the 0.25 series.
- Document batch-target sample ordering, including proposal banks and AMIS round concatenation.

### Fixed

- Restore homogeneous continuous univariate mixtures and supported truncated distributions in CPU importance sampling. Score each mixture as one proposal and resolve narrow or remote truncation probabilities separately.
- Preserve Float32 Gaussian conversion with older Distributions covariance aliases.
- Retain completed draws after a proposal transform fails or a later random buffer exhausts the stream.
- Respect explicit Reactant client and device selection during preparation and compiled operations.
- Reuse compiled Reactant operations across changes to RNG keys and stream positions.
- Preserve the inferred type of the continued RNG in CUDA resampling.
- Fix accelerator AutoEnzyme gradients for reductions over sampled parameters.
- Fix cold CUDA HMC execution with reduction-based target functions.

## 0.0.1

Initial feature set. Requires Julia 1.13 or later.

### Added

- Plain importance sampling and static multiple importance sampling with selectable weighting schemes.
- AMIS, N-PMC, DM-PMC, GR-PMC, LR-PMC, APIS, CAIS, and LAIS.
- First-order GRAMIS-CAIS with gradients and local covariance adaptation, distinct from the Hessian-based GRAMIS algorithm.
- Spherical, diagonal, and factor Gaussian and Student-t proposals, uniform boxes, and independent Gamma and Laplace proposals.
- Proposal banks, product proposals, and optional Distributions.jl integration. Adaptive support depends on the method and proposal family.
- Scalar and batch log targets, target contexts, and DensityInterface and LogDensityProblems integration.
- Named parameters and identity, interval, positive, softplus, and simplex transforms.
- Explicit gradients and DifferentiationInterface-based CPU automatic differentiation.
- Reusable prepared samplers, adapted proposals, and target replacement through `retarget`.
- Weighted moments and functionals, log-normalizer estimates, weight ESS, resampling, and sample provenance.
- Serial and threaded CPU execution, with explicit device transfer through MLDataDevices.
- Optional CUDA, Metal, and Reactant execution. Supported methods, precision, and gradient routes vary by backend.
- Tutorials, method guides, equation reproducers, and CPU/CUDA model comparisons with recorded environments and accuracy checks.
- A density-ratio logo in SVG and PNG formats, used in the README and documentation.

The API is experimental. Backend and method restrictions are documented in the manual.
