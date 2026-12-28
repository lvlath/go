<!-- SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran -->
# Logistic regression

Fit a finite binary probability model with explicit slope regularization and an optional balanced intercept prior. The input is row-major, with no intercept column. The caller owns causal label admission and preprocessing.

![Objective](https://latex.codecogs.com/svg.image?J%3D%28%5Csum_i%5Cell%28z_i%2Cy_i%29%2Ba%5Cell%28b%2C1%2F2%29%29%2Fn%2B%5Clambda%5C%7Cw%5C%7C%5E2%2F2)

Divide by real rows, not rows plus prior mass. Penalize slopes only. At zero slopes the initial probability is (k+a/2)/(n+a). Without prior, single-class samples are rejected. A positive prior is not post-fit calibration.

The ordinary kernel uses row-order Neumaier reductions and stable binary softplus and sigmoid. Exact rational replay is reserved for exceptional scalar reductions; it can be substantially more expensive. The solver is limited-memory BFGS with eight correction pairs. No dense Hessian is allocated. The accepted objective and full gradient are recomputed before publication.

## Migration from Newton

If the old objective is n*J, its gradient is n times the new gradient. Compare both infinity and Euclidean norms in the same units, probability deltas and decision crossings at 0.5 and 0.6. Use identical fit-only population scaling and clipping [-5,5], including constant-column handling at scale <= 1e-12. Do not alter pins_v23.json. Keep Newton for small matrices unless measured evidence supports migration. Actual application reproduction has not been performed.

## Temporal composition

Fit preprocessing and logistic on the training window, fit isotonic on a disjoint later calibration window and score on a still later window. Admit only labels available at each cutoff. Test future-suffix invariance and detached coefficient ownership. Isotonic is absent from the inspected main tree; no composed example is registered.
