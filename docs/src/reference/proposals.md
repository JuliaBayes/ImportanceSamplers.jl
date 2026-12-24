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
SphericalStudentT
DiagonalStudentT
FactorStudentT
BoxUniform
IndependentGamma
IndependentLaplace
proposal_scale_factor
```

## Design-point fitting

```@docs
fit_design_point
```

## Composition and populations

```@docs
AbstractProposalPopulation
ProposalBank
ProductProposal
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
