# [Proposals and transforms](@id proposal-reference)

[Proposals](@ref proposals-guide) explains scale conventions.
[Constraints and named parameters](@ref transforms-guide) explains coordinates and Jacobian adjustments.

## Native families

```@docs
AbstractProposalFamily
AbstractRadialProposalFamily
SphericalGaussian
DiagonalGaussian
FactorGaussian
LowRankGaussian
SphericalStudentT
DiagonalStudentT
FactorStudentT
LowRankStudentT
BoxUniform
IndependentGamma
IndependentLaplace
proposal_scale_factor
fit_proposal
```

## Rare-event fitting

```@docs
fit_design_point
fit_cross_entropy
```

## Composition and populations

```@docs
AbstractProposalPopulation
ProposalBank
fit_masses
fit_mixture
ProductProposal
ConditionalProposal
TransformedProposal
```

## Coordinate transforms

```@docs
AbstractSampleTransform
IdentityTransform
PositiveTransform
SoftplusTransform
IntervalTransform
SimplexTransform
QuadraticCoupling
fit_transport
```
