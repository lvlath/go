<!-- ISOTONIC.md | github.com/lvlath/go/ml/isotonic | Weighted binary calibration | First-release candidate | Batch fit and immutable prediction | AGPL-3.0-only -->
# Isotonic binary calibration

Import `github.com/lvlath/go/ml/isotonic`. This package fits a nondecreasing probability map to finite scalar scores, binary labels and positive integer multiplicities. It does not train a classifier, select a direction, smooth probabilities, infer timestamps, or choose a decision threshold.

## Mathematics

At each distinct score, aggregate positive weight P and total weight T. The objective is

$$
\min_{q_1\le\cdots\le q_K}\sum_i w_i(q_{g(i)}-y_i)^2.
$$

![Weighted objective](https://latex.codecogs.com/svg.image?%5Cmin_%7Bq_1%5Cle%5Ccdots%5Cle%20q_K%7D%5Csum_i%20w_i(q_%7Bg(i)%7D-y_i)%5E2)

A block minimizes its loss at P/T. Pool neighboring blocks whenever the left fraction is greater than or equal to the right fraction, using exact 128-bit cross-products. Equal rounded probabilities need not imply equal fractions. The fitted values at knots are unique, and equal neighboring fractions form maximal plateaus.

```text
validate -> stable index merge sort -> group equal scores
         -> push knot, pool adjacent violations repeatedly
         -> validate block totals and order -> compact immutable copy
```

The input is borrowed during Fit only. Both signs of zero denote one knot; published zero endpoints are positive zero. Nonzero subnormals remain distinct. Row count is capped at one million, individual and aggregate weights at 2^53. The preallocation check bounds two native index arrays and two block arrays (48 bytes per block on amd64). Fit is O(n log n) time and O(n) workspace; a model retains O(B) blocks. Cancellation is checked at most every 1024 positions in each phase and before publication. No error publishes a partial model.

## Prediction

`Fit(ctx, rows)` returns a `*FitResult`. `Blocks()` returns an independent slice; `Predict(score, mode, boundary)` returns a detached `*PredictionResult`. Both methods reject nil or uninitialized models. Both policy enumerations require explicit valid values. For a score inside a plateau, both indices coincide. Strict gaps return both neighboring indices. StepLeft returns the left frequency. Linear uses the nearest endpoints H and L and exact rational arithmetic:

$$
q=q_L+(q_R-q_L)\frac{s-H}{L-H}.
$$

Only the final result rounds to binary64. There is no floating subtraction of extreme endpoints. Reject returns ErrOutOfRange; Clamp returns the nearest endpoint frequency and Outside=true. Neither extrapolates a slope. Predict is O(log B) plus bounded rational arithmetic for a linear gap. Concurrent reads are safe; callers must not mutate input concurrently with Fit.

See `ml/isotonic/example_test.go` for executable examples of repeated scores, reversed ranking, interpolation, domain shift and independent rare-event evaluation. Use `errors.Is` to classify errors. A zero probability is valid; it is not missing data.

## Four chronological cohorts

Freeze the primary model on cohort one, fit the additional classifier on cohort two, fit the calibration map on cohort three using only mature outcomes and frozen scores, and evaluate on untouched cohort four. Select Linear and Clamp before test outcomes. Compare the same admitted episode IDs, target and horizon against raw probabilities, the existing model and a frequency fixed from training. Record block count, Outside count and denominator, rejected counts, Brier and strict log loss. A contradictory outcome at probability zero or one has infinite log loss; do not clip it. A single plateau, substantial extrapolation-domain violations or poor held-out performance warrants further investigation. Counts cannot turn correlated copies of one event into independent evidence. The application owns temporal alignment, provenance and decision policy.
