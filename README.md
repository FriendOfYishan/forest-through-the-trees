# AP-Tree Reproduction

This repository contains a minimal, modular reproduction scaffold for
`Forest through the Trees: Building Cross-Sections of Stock Returns`.

## Current scope

- Lag stock characteristics to enforce `X_{t-1} -> R_t`
- Enumerate intermediate and terminal AP-Tree nodes
- Build a `T x N` return matrix from sequential conditional splits
- Estimate mean and covariance of managed-portfolio returns
- Recover a sparse SDF with elastic-net mean-variance optimization
- Prune portfolios by keeping nonzero optimized weights

## Important note

The current implementation is a faithful engineering scaffold, not yet a
full paper-accurate empirical replication. The biggest remaining step is
to replace exhaustive node enumeration with the paper's split-selection and
cross-section construction details once your data and exact replication
targets are finalized.
