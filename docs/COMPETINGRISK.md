<!--
  File: docs/COMPETINGRISK.md
  Package: github.com/lvlath/go/evaluation/competingrisk
  Purpose: Aalen-Johansen estimation of two absorbing causes with right censoring.
  Contract: implemented API; one unweighted common-origin cohort, no extrapolation.
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
-->
# CompetingRisk — cumulative incidence under competing outcomes

[Package charter](../evaluation/competingrisk/doc.go) · [API](../evaluation/competingrisk/api.go) · [Examples](../evaluation/competingrisk/example_test.go) · [Tutorial](TUTORIAL.md#competingrisk-foundations) · [FAQ](FAQ_%26_TIPS.md#competingrisk-faq)

## 1. Choose the right estimand

A drive assembly may fail electrically or mechanically; a recovery job may complete or fail terminally; a research trajectory may hit a target or stop. The second event makes the first impossible **in the same episode**. A disconnected monitor does not establish either event. A fixed calendar timeout proves no event through its deadline, while a premature observation loss does not.

`competingrisk` estimates cohort state probabilities, not conditional hazards alone, individual predictions, causal effects, confidence intervals or realized PnL. Conditional independence of censoring and the underlying event process within the compared cohorts is needed for population interpretation. A quote outage correlated with volatility and stops may violate that premise; stratify and report sensitivity, not a fictitious corrected probability.

## 2. Public API and data boundary

```go
import "github.com/lvlath/go/evaluation/competingrisk"
```

| Symbol | Contract |
|---|---|
| `Subject{Duration, Cause}` | One terminal history, nonnegative normalized discrete ticks from a common origin. |
| `First=1`, `Second=2`, `Censor=3` | Mutually exclusive classification; censor time is last confirmed event-free tick inclusive. |
| `Estimate(ctx, rows, maxRows)` | Canonical full curve, explicit limit, nil on every error. |
| `EstimateAt(ctx, rows, maxRows, t)` | One canonical estimate followed by `At`; returns `(Point, bool, error)`. |
| `EstimateFinal(ctx, rows, maxRows)` | Last observed point, not a preselected common horizon; `(Point, error)`. |
| `(*CurveResult).At(t)` | Right-continuous support query, `(Point, bool)`. |
| `(*CurveResult).IsNil()` | Structural pointer nilability, not curve validity. |

`CurveResult.Initial` is the positive admitted cohort size. `Points` is a detached ordered slice, with one point for every unique observed duration, including censor-only times. `Point.Time` identifies the actual group; `AtRisk` counts objects before all same-tick removals. `FirstCount`, `SecondCount`, `Censored` are exact group counts. `Survival`, `FirstCIF`, `SecondCIF` are post-transition binary64 estimates.

All calls require a usable non-nil context and stable read-only input during computation. Unknown Cause zero is invalid; duration zero and MaxInt64 are legal. A subject has no identity field: deduplication and common-grid normalization belong to the caller. No weights, delayed entry, interval censoring, hidden causes or recurrent transitions are supported.

## 3. Mathematical derivation

For each distinct time t, let Y count all rows with Duration >= t, d1 and d2 count absorbing events, and c count censors. Starting with row vector (1,0,0), multiply the following transition matrix in ascending time order:

$$
P_t=\begin{pmatrix}(Y-d_1-d_2)/Y&d_1/Y&d_2/Y\\0&1&0\\0&0&1\end{pmatrix}.
$$

The production kernel is its scalar specialization:

$$
F_j(t)=F_j(t^-)+S(t^-)\frac{d_j}{Y},\qquad
S(t)=S(t^-)\frac{Y-d_1-d_2}{Y}.
$$

![CIF increment](https://latex.codecogs.com/svg.image?%5CDelta%20F_j%3DS%28t%5E-%29d_j%2FY)

Only after this transition does the next risk set become Y-d1-d2-c. Thus censors at t remain in the denominator for both events at t. Censoring is **not a state** of the transition matrix. In exact arithmetic, the matrix is stochastic; S+F1+F2=1. Before risk exhaustion, S >= Y_after/n follows by induction: S_before >= Y/n implies S_after >= (Y-d1-d2)/n >= Y_after/n. Floating results approximate these exact laws.

```text
                 ┌───────────────────┐
          ┌─────►│ First (absorbing) │
          │      └───────────────────┘
┌─────────┴───┐
│ Event-free  │─────► Second (absorbing)
│   S(t)      │
└─────────────┘ - - - right censor: observation ends, not absorption
```

### Why cause-specific 1-KM is wrong here

Removing Second as though it were independent censoring estimates a hypothetical net first-cause risk, not actual first-cause incidence. Its survival product excludes the second cause's depletion of the event-free state. For the golden five-subject fixture:

| t | Y | d1 | d2 | c | S | F1 | F2 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 5 | 1 | 0 | 1 | 4/5 | 1/5 | 0 |
| 2 | 3 | 0 | 1 | 0 | 8/15 | 1/5 | 4/15 |
| 3 | 2 | 1 | 0 | 0 | 4/15 | 7/15 | 4/15 |
| 4 | 1 | 0 | 0 | 1 | 4/15 | 7/15 | 4/15 |

The observed first-cause fraction is 2/5; the estimated CIF is 7/15; naive cause-specific 1-KM is 1-(4/5)(1/2)=3/5. At t=4 the risk set becomes zero because the remaining observation is censored. No extra event occurred, so S stays 4/15. Allocating that residual to First would manufacture events.

## 4. Implementation, numerical policy and complexity

```text
validate context, budget, payload, empty and original rows
copy privately in bounded chunks
sort by duration (cancellation checks before/after)
count distinct times m; allocate exactly m points
for each tied group:
    capture Y and S_before; count d1, d2, c
    prove subtraction safe; calculate integer remainder
    add both increments with separate Neumaier accumulators
    preserve S bits for d1+d2=0; use +0 for d1+d2=Y
    otherwise S <- S_before * (float64(remainder) / float64(Y))
    check finite nonnegative probabilities and residual
    remove all observations; append validated point
check exact group count, exhausted risk and cancellation; publish
```

The actual survival expression is `S_before * (float64(remainder) / float64(Y))`; the parentheses fix its floating-point evaluation order. Both CIF increments use the same S_before. Neumaier retains high and low parts per cause, not the rounded public total as the next sum. Positive products rounded to zero and nonfinite/negative values fail. Positive subnormals are not silently flushed. The residual threshold is

$$
\tau_g=32(g+1)2^{-52},\quad |(S+F_1)+F_2-1|\le\tau_g,
$$

where g counts processed groups, not subjects. There is no clipping or renormalization. The tolerance is not a confidence interval. The 10-million-subject ceiling keeps counts exactly representable as binary64; the unweighted risk bound prevents public underflow on valid admitted data in exact arithmetic. Defensive arithmetic guards remain independently testable.

Time O(n log n) including sorting; Space O(n+m) including the private copy and exact m-point output, O(log n) sorting stack. On supported scalar layouts Subject is bounded by 16 bytes, Point by 64 bytes, and 80n payload bytes are checked before allocation using division against native int capacity. Actual payload is at most 16n+64m, excluding runtime overhead. No promise of physical allocation success. Context polling every 256 logical objects and before/after standard sort and publication bounds work checkpoints, not wall-clock latency.

## 5. Support, errors and ownership

| Query | Result |
|---|---|
| 0 <= t < first.Time | `{Time:t, AtRisk:Initial, Survival:1}`, true; zero counts. |
| first.Time <= t <= last.Time | Last stored point with Time <= t, true. |
| Negative, beyond last, nil/empty curve | `Point{}, false`, even after complete absorption. |

Counts describe the returned witness Time, not necessarily the requested coordinate. Repeated `At` calls cost O(log m) time and O(1) space. Both wrappers execute the full Estimate; use one curve for repeated queries. They preserve admission errors even if the query is unsupported. A false support flag is not a statistical zero. Never replace an unsupported common horizon with the last point of each cohort.

| Error | Condition in priority order |
|---|---|
| `ErrNilContext` | nil context interface |
| context error | already canceled or expired; later at logical checkpoints |
| `ErrBudget` | maxRows outside 1..10,000,000, count above budget or unrepresentable combined payload |
| `ErrEmpty` | zero rows after budget admission |
| `ErrTime` | first malformed row has negative duration |
| `ErrCause` | unsupported cause (after time check within that row) |
| `ErrNumeric` | internal risk, group, operand/product or conservation violation |

Classify with `errors.Is`; row errors include original index, not data contents. No partial curve or partial wrapper point is returned on failure. After success the input can be changed; the result has no source alias. Independent estimates and concurrent read-only queries are safe. Do not mutate the exported curve while querying; a copied CurveResult value aliases its Points slice. IsNil checks pointer identity only.

## 6. Operational examples

The five executable examples use engineered data (not confidential or live records) and exact deterministic Output blocks. They cover electrical versus mechanical first failures (16 assets), completion versus terminal job error (20 jobs), laboratory results with a fixed 48-hour deadline (16 samples), quote outages and fixed-denominator bounds (16 episodes), and a cause-code migration that checks every group (16 tickets).

```go
curve, err := competingrisk.Estimate(ctx, rows, approvedBudget)
if err != nil {
    return err
}
p, ok := curve.At(horizon)
if !ok {
    return fmt.Errorf("horizon outside observed support")
}
fmt.Printf("witness=%d risk-before=%d target=%.4f stop=%.4f\n",
    p.Time, p.AtRisk, p.FirstCIF, p.SecondCIF)
```

This is a fragment for an error-returning caller with `context` and `fmt` as needed; `rows`, `ctx`, `approvedBudget` and `horizon` are caller-provided. See the complete executable examples for data construction, error handling and reporting.

## 7. Temporal composition and market evidence

Keep an immutable registry of all scheduled episodes, one ID per initial entry, not one per partial exit. A position-origin task starts at confirmed entry; an availability task starts at published decision. Different origins, horizons, predicates or source versions define different cohorts. Candle labels from `katalvlaran/internal/entrytrial/train.go:label` and quote cycles from `scripts/book_v23.py:cycle` require distinct source versions; a candle with both barriers cannot establish within-second quote order or the outcome of a time-exit experiment. The library does not read either private source.

```text
fixed registry + source revision + calendar deadline
       │
       ├──► firstpassage.Evaluate ──► six outcomes + proof availability
       │          │
       │          └──► BinaryLabel ──► walkforward.Split ──► binary scoring mask
       └──► fixed maturity and role gate ──► cohort adapter ──► competingrisk.Estimate
                                                    ├──► ambiguity scenarios
                                                    └──► raw fixed-denominator bounds
```

These are caller-owned data paths, not Go import dependencies inside the estimator. Convert inclusive End to exclusive HorizonEnd with checked End+1; never shorten it after an early outcome. Apply the same calendar maturity gate before selecting early winners. For normalized durations, convert event coordinates to ticks from Origin on the admitted Step grid; `firstpassage.Result.Confirmed` is a count of contiguous valid observations, not an absolute timestamp. A loss before the first valid tick becomes duration zero.

| FirstPassage outcome | Cohort mapping | Binary target |
|---|---|---|
| TargetFirst | First at event tick | known true |
| StopFirst | Second at event tick | known false |
| Timeout | Censor at H | known false |
| Censored | Censor at Confirmed, not the recovered quote | unknown |
| Pending | separate count, no manufactured outcome | unknown |
| Ambiguous | report separately; run both all-First and all-Second assignments at the observed ambiguous tick | unknown |

CIF admission is not the same as WalkForward's binary `CanScore` mask: excluding all unknown binary labels would discard the censoring evidence this estimator needs. A baseline curve without ambiguous histories is explicitly a conditional diagnostic; its denominator is not the original cohort. Both sensitivity curves include the same mature classified histories and all ambiguous histories, excluding unresolved Pending. Pending and calendar-immature histories remain in the registry and denominator for descriptive bounds. Never reinterpret late proof, absent observations or administrative timeouts as financial losses.

Let N0 be all preregistered episodes, K known target events, U all episodes that could still contain a target (including Ambiguous, loss, Pending and immature). Then the raw identification bounds are K/N0 and (K+U)/N0, with known Stop and full Timeout excluded from U. They are not confidence limits and the two CIF scenarios are not general identification bounds on the population CIF.

Report source/task, regime, original counts, maturity, coverage, gap duration distribution, risk support, censor fraction and sensitivity at a common supported horizon. Gap/coverage groups formed retrospectively are descriptive diagnostics, not causal adjustment or issue-time features. If rankings change with uncertainty handling, hold promotion to training; informative censoring, insufficient risk support, unapproved criteria or incompatible source versions also prevent deployment. A statistical censor does not close an open financial position. Never change capital or execution policy automatically.

## 8. Verification

```sh
go test ./evaluation/competingrisk -count=1
go test -race ./evaluation/competingrisk -count=1
go test ./evaluation/competingrisk -coverprofile=competingrisk.cover
go test ./evaluation/competingrisk -run '^Example' -v
go test ./evaluation/competingrisk -run '^$' -fuzz FuzzEstimateAdmission -fuzztime=10s
go test ./evaluation/competingrisk -run '^$' -bench BenchmarkEstimate -benchmem
go run examples/verify.go -only event_cohort -repeat -race
```

The external tests use independent `math/big.Rat` matrix multiplication with risk recomputed from the original cohort and enumerate all 597,870 ordered sequences on three times and three causes up to six subjects. The test-only bridge injects invalid private numerical states without adding production API. Guards cover product underflow, bounds, ownership, cancellation, support and cause symmetry. The bounded fuzz test independently predicts admission errors and compares valid cohorts against the rational oracle. Coverage is weighted by executable statements, separately per file and package; declaration-only files are N/A. See the source and actual verification logs rather than treating coverage as proof of mathematical or product validity.

Reference: Therneau et al., [Multi-state models and competing risks](https://cran.r-project.org/web/packages/survival/vignettes/compete.pdf), for the multi-state estimator and competing-event interpretation.
