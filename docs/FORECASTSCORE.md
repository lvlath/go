<!--
File: docs/FORECASTSCORE.md
Package: github.com/lvlath/go/evaluation/forecastscore
Purpose: exact paired binary probability evaluation, coverage and reliability evidence.
Contract status: implemented on main after v1.0.0; source and GoDoc are authoritative.
Scope: Brier, signed paired Gain, independent availability, exact equal-width bins and ECE.
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->

# ForecastScore - exact paired binary probability evaluation

[Charter](../evaluation/forecastscore/doc.go) · [API](../evaluation/forecastscore/api.go) · [Types](../evaluation/forecastscore/types.go) · [Examples](../evaluation/forecastscore/example_test.go) · [Composite audit](../examples/binary_forecast_audit.go) · [Tutorial](TUTORIAL.md#forecastscore-foundations) · [FAQ](FAQ_%26_TIPS.md#forecastscore-faq)

## 1. What, why and when

Two probability forecasts of the **same** binary event must be compared on the same
observations, with the same target version and horizon. A score computed on a
candidate's available rows and another score on a reference's different available
rows do not establish paired skill. Reliability is a separate question: does a
range of issued probabilities correspond to the observed event frequency?

`forecastscore.ScoreBinary` returns three kinds of evidence in one detached artifact:

| Evidence | Fields | Interpretation |
|---|---|---|
| Availability | `Rows`, `Models`, `Baselines`, `Targets`, `ModelTargets`, `BaselineTargets`, `Paired`, `Included` | How much of the original grid is comparable? |
| Proper quadratic score | `Model.Brier`, `Baseline.Brier`, `Gain` | Which forecast has less paired squared probability error? |
| Calibration diagnostics | `Events`, `Observed`, both `Mean`, `Bins`, `ECE` | Where is confidence systematically above or below observed frequency? |

Brier is a proper score for binary probabilities (the expected loss is minimized
by the true event probability). Grouped ECE is a descriptive finite-sample,
partition-dependent quantity, not a proper scoring rule. Neither one establishes
ranking skill, statistical significance, realized economic value or a safe action.
For rankings and operational thresholds use independently specified evaluation.

A vision-based reject predictor, chargeback model, incident-risk forecast or
next-hour service-level breach forecast can all use the same API. The application
must define what counts as a positive event, when it matures and what was known
when the probability was issued. Do not mix unrelated events or horizons.

## 2. Public surface and selection

```go
func ScoreBinary(ctx context.Context, rows []BinaryRow, bins int) (Result, error)
func (r *Result) IsNil() bool
```

Import `github.com/lvlath/go/evaluation/forecastscore`. The v1.0.0 tag predates this
package; pin a reviewed revision or release containing the package. `MaxBins = 1024` is a
resource ceiling, not a recommended statistical resolution. The canonical
operation has no optional arithmetic modes, auto-fitted reference, default bin
count, checkpoint or alternative kernel. Use explicit rows and choose the
partition before observing evaluation outcomes. A separate caller-side comparison
can substitute a frozen constant into available reference values while retaining
all flags. The API does not silently make missing forecasts available.

### 2.1. Input, output and ownership

| Carrier | Field or group | Contract |
|---|---|---|
| `BinaryRow` | `Model`, `Baseline` | finite probability in [0,1] when its own flag is true |
| | `Event` | true is an event; false is a genuine negative only when `EventValid` |
| | `ModelValid`, `BaselineValid`, `EventValid` | independent availability; false suppresses payload access |
| `Result` | `Rows`, `Models`, `Baselines`, `Targets` | scheduled count and three independent availability counts |
| | `ModelTargets`, `BaselineTargets` | respective forecast/target intersections, not conditional on the other forecast |
| | `Paired`, `Events`, `Defined`, `Observed` | triple intersection; positives within it; definition; paired prevalence |
| | `Model`, `Baseline`, `Gain` | reports on identical admitted observations; positive Gain favors Model |
| | `Included` | original-index mask; non-nil even on empty success |
| `Report` | `Mean`, `Brier`, `ECE` | independently rounded ratios on Paired |
| | `Bins` | exactly bins entries, increasing probability interval index |
| `Bin` | `Count`, `Events`, `Mean`, `Observed`, `Defined` | common-cohort bin membership, positives, independently rounded means, Count > 0 |

There is no sorting, implicit joining, weighting, clipping or imputation. The
caller owns the result's three independent slices; they do not alias the input
or each other. A shallow result copy still shares its original slice storage.
Read-only stable inputs may be reused by concurrent independent calls. Concurrent
mutation of inputs is unsupported. An error always returns `Result{}` (nil slices).

### 2.2. Coverage and zero cases

Let availability flags be $V_i^m,V_i^b,V_i^y$. Define the common cohort

$$
I=\{i:V_i^m\land V_i^b\land V_i^y\},\qquad n=|I|.
$$

`Rows` includes every scheduled opportunity. `Paired` equals the number of true
values in `Included`. `Events` counts true labels only in $I$. A successful
report satisfies `0 <= Events <= Paired`, each `Paired <= ModelTargets` and
`Paired <= BaselineTargets`, and each side's bin counts sum to `Paired` and its
bin event counts sum to `Events`. Model and baseline may occupy different bins.

For scheduled coverage, calculate `Paired/Rows` when Rows is positive. For
known-target coverage use `Paired/Targets` when Targets is positive. These are
caller-selected denominators, not a single implicit package metric. Report
both numerator and denominator and never compact the missing positions away.

If `Paired == 0`, `Defined` is false and every divisive field is positive zero;
`Included` is non-nil and both histograms retain the requested length. An empty
bin has `Defined == false`; a populated bin with zero events has `Defined == true`
and `Observed == +0`. Neither absence nor an undefined ratio is an observed zero.
`IsNil` distinguishes a nil pointer from any non-nil `Result` pointer, not a
successful from a failed or undefined result. Always check `error` first.

## 3. Mathematical contract

### 3.1. Brier, signed Gain and prevalence

For the candidate probability $p_i$, reference $q_i$ and known outcome
$y_i\in\{0,1\}$ on $I$ with $n>0$:

$$
B_M=\frac{1}{n}\sum_{i\in I}(p_i-y_i)^2,\qquad B_B=\frac{1}{n}\sum_{i\in I}(q_i-y_i)^2.
$$

$$
G=\frac{\sum_{i\in I}(q_i-y_i)^2-\sum_{i\in I}(p_i-y_i)^2}{n},\qquad r=\frac{\sum_{i\in I}y_i}{n}.
$$

[Gain formula (CodeCogs rendering)](https://latex.codecogs.com/svg.image?G%3D%5Cfrac%7B1%7D%7Bn%7D%5Csum_i%5B%28q_i-y_i%29%5E2-%28p_i-y_i%29%5E2%5D)

Both Brier scores and prevalence lie in [0,1]; Gain lies in [-1,1]. Positive
Gain favors the candidate. Gain is not a relative skill score and is not obtained
by subtracting the published rounded errors. For self-comparison its exact
numerator is zero. A rounded zero can also arise from underflow, so it does not
certify equality of the exact sums.

For example, outcomes `[false,false]`, candidate `[1,0]` and reference
`[1,2^-30]` produce published Brier scores both equal to `0.5`, while Gain equals
$2^{-61}$. The exact squared sums are $1$ and $1+2^{-60}$.

### 3.2. Exact intervals and independent calibration

For a positive integer bin count $b$, interval $j$ is $[j/b,(j+1)/b)$, except
that the last interval includes probability one. The bin index for the exact
**represented** binary64 input is

$$
j(p)=\min\{b-1,\lfloor bp\rfloor\}.
$$

For each side and bin, let $C_j$ be the paired count, $H_j$ the number of positive
outcomes in that bin and $S_j$ the exact sum of probabilities. For occupied bins:

$$
\operatorname{Mean}_j=\frac{S_j}{C_j},\quad \operatorname{Observed}_j=\frac{H_j}{C_j},\quad \operatorname{ECE}=\frac{1}{n}\sum_{j:C_j>0}|S_j-H_j|.
$$

[ECE formula (CodeCogs rendering)](https://latex.codecogs.com/svg.image?%5Cmathrm%7BECE%7D%3D%5Cfrac%7B1%7D%7Bn%7D%5Csum_j%7CS_j-H_j%7C)

The scalar Mean is the exact overall probability sum divided by n. Group sums
are not reconstructed from rounded `Bin.Mean`; ECE is not computed from
`Count*abs(Mean-Observed)`. For `[0.5, Nextafter(0.5,1)]` and `[false,true]` with
one bin, both published means are 0.5, while ECE is exactly $2^{-54}$.

**Boundary counterexample.** The closest binary64 to decimal 0.3 is
$5404319552844595/2^{54}$. Therefore ten times the represented probability is
$3-2^{-53}$, and the exact index is 2. A rounded binary64 product is 3.0 and
`int(float64(b)*p)` incorrectly selects index 3. `Nextafter(0.3,1)` belongs to
bin 3 for ten bins. A UI may display either probability as 0.30 only *after*
membership is assigned. Empty intervals remain in the output.

**Resolution is a diagnostic policy.** For candidate `[0.25,0.75]` and outcomes
`[false,true]`, one bin has ECE=0 while two bins have ECE=0.25. Brier remains
1/16 and paired Gain against an unchanged reference is invariant. Never tune the
reported bin partition to make a test-period ECE look smaller.

### 3.3. Equal ECE is not equal skill

| Forecast on outcomes `[0,1,0,1]` | Brier | ECE (two bins) | Counts |
|---|---:|---:|---|
| Retrospective perfect witness `[0,1,0,1]` | 0 | 0 | 2, 2 |
| Candidate `[0,0.5,0.5,1]` | 1/8 | 0 | 1, 3 |
| Reference `[0.5,0.5,0.5,0.5]` | 1/4 | 0 | 0, 4 |

The perfect witness uses labels and is not an admissible held-out forecast.
The candidate improves paired Brier by 1/8 over the reference despite equal
ECE. ECE does not measure resolution or individual classification quality.

## 4. Exact implementation and proof

Let $D=2^{1074}$, the reciprocal of the smallest positive binary64 subnormal.
Every admitted probability has a nonnegative integer representation $P=pD$.
`math.Float64bits` gives the stored fraction f and biased exponent e. Subnormal
probabilities (including both zero signs) have P=f. Normal probabilities have
$P=(2^{52}+f)2^{e-1}$, because the common grid cancels the exponent bias and
fraction shift. No floating multiplication, approximate square or decimal
conversion occurs in the accumulator.

Use $R=P$ for y=0 and $R=D-P$ for y=1. Squared residuals share scale $D^2$.
Exact bin assignment uses integer multiplication by b and a right shift of
1074 bits, clamping only the index b to b-1 for p=1.

For an int count at most $2^{63}-1$, probability sums are strictly below
$2^{1137}$ and squared sums strictly below $2^{2211}$:

$$
\sum P_i\le(2^{63}-1)2^{1074}<2^{1137},\quad \sum R_i^2\le(2^{63}-1)2^{2148}<2^{2211}.
$$

| Exact value | Sufficient bit length |
|---|---:|
| One probability / residual | 1075 |
| Bin product (b <= 1024) | 1085 |
| Probability total / bin sum / ECE numerator magnitude | 1137 |
| Squared residual | 2149 |
| Squared sum / signed Gain numerator magnitude | 2211 |

The ECE numerator bound follows from $|S_j-H_jD|\le C_jD$ and $\sum C_j=n$.
The Gain difference magnitude is bounded by the larger nonnegative squared sum.
These bounds do not claim that internal `math/big` allocation capacity equals the
logical bit length. The exact working state is private, each side has its own
bin sums/counts, and reusable `big.Int` buffers remain at stable addresses.
Never copy a populated `big.Int` value or range-copy a populated accumulator.

Each exact rational is built in a reusable `big.Rat` and `Float64` rounds once,
nearest with ties to even. No ratio can overflow because all published metrics
are bounded by one in magnitude. Subnormal rounding and underflow are allowed;
zero is canonicalized to positive sign. The tests compare bit representations,
not epsilon tolerances.

## 5. Architecture, errors and resources

```text
┌─────────────────────────────────────────────────────────────┐
│ ScoreBinary: context → bins → payload → all available fields │
└─────────────────────────────┬───────────────────────────────┘
                              ▼
                  allocate detached result / scratch
                              ▼
                   count masks in original order
                              │
                       triple intersection
                      ┌───────┴───────┐
                      ▼               ▼
                Model exact       Baseline exact
                Q, S, bins        Q, S, bins
                      └───────┬───────┘
                              ▼
             exact ECE numerators / signed Gain numerator
                              ▼
           independent nearest-even publication / final ctx poll
```

| Priority | Error | Admission boundary |
|---:|---|---|
| 1 | `ErrNilContext` | nil context interface |
| 2 | `ctx.Err()` | entry cancellation or deadline |
| 3 | `ErrBins` | outside [1, MaxBins] |
| 4 | `ErrSize` | combined representable payload guard |
| 5 | `ErrNaNInf` / `ErrProbability` | first available invalid field, row order, Model before Baseline; nonfinite before finite-range within field |
| later | `ctx.Err()` | first observed cancellation at a documented poll |

A malformed available reference is rejected even if `EventValid` or `ModelValid`
is false. A masked NaN/Inf is never validated or accumulated. Error diagnostics
wrap the zero-based row and field with `%w`; use `errors.Is`, not string parsing.
All failures return `Result{}`, never partial statistics. Cancellation polls
occur at entry, before allocation, at indices 0,256,... in both row passes,
at indices 0,64,... in both bin finalizations (including empty bins), and before
publication. This is logical work polling, not a hard time limit.

The payload guard admits the combined Included byte array, both output/private
histogram envelopes and a bounded workspace envelope before result allocation.
On supported gc targets with int width <=64 the fixed arithmetic stays below
1 MiB. It is a representability guard, not an allocation cap or OOM guarantee.
Typed-nil contexts with unusable methods are outside the supported domain.

Time is O(n+b) for n scheduled rows and b bins at fixed binary64/int width. In a
variable-width model, the two squares per paired row cost O(M(W)), plus wide
addition and bin-product costs; publication performs O(b) exact rational
reductions/divisions. Auxiliary state is O(b*W) bits plus bounded arithmetic
scratch; output is O(n+b). Lazy backing-word growth and rational finalization
can allocate; high occupied-bin counts increase publication overhead. There is
no input-sized transpose, sort or shared mutable workspace.

## 6. Complete executable usage: frozen reference and zero-stress audit

The following engineered witness has a missing reference and a later missing
label; it preserves both source positions. The frozen prior is specified from
an earlier period (1/4), not fitted from the example's test labels.

<!-- executable: forecastscore-fixed-cohort -->
```go
package main

import (
    "context"
    "fmt"
    "math"
    "slices"

    "github.com/lvlath/go/evaluation/forecastscore"
)

func main() {
    const prior = .25
    const bins = 2
    rows := []forecastscore.BinaryRow{
        {Model: .25, Baseline: prior, ModelValid: true, BaselineValid: true, EventValid: true},
        {Model: .75, Baseline: prior, ModelValid: true, BaselineValid: true, EventValid: true, Event: true},
        {Model: .75, Baseline: math.NaN(), ModelValid: true, EventValid: true, Event: true},
        {Model: .25, Baseline: prior, ModelValid: true, BaselineValid: true},
    }
    ctx := context.Background()
    historical, err := forecastscore.ScoreBinary(ctx, rows, bins)
    if err != nil {
        fmt.Println(err)
        return
    }
    stressRows := append([]forecastscore.BinaryRow(nil), rows...)
    for i := range stressRows {
        if stressRows[i].BaselineValid {
            stressRows[i].Baseline = 0
        }
    }
    stress, err := forecastscore.ScoreBinary(ctx, stressRows, bins)
    if err != nil {
        fmt.Println(err)
        return
    }
    if !historical.Defined || !stress.Defined || !slices.Equal(historical.Included, stress.Included) {
        fmt.Println("invalid comparison cohort")
        return
    }
    fmt.Printf("scheduled=%d known=%d paired=%d mask=%v\n", historical.Rows, historical.Targets, historical.Paired, historical.Included)
    fmt.Printf("Brier model=%.4f prior=%.4f zero=%.4f\n", historical.Model.Brier, historical.Baseline.Brier, stress.Baseline.Brier)
    fmt.Printf("Gain prior=%.4f zero=%.4f ECE model=%.4f\n", historical.Gain, stress.Gain, historical.Model.ECE)
}
```

```text
scheduled=4 known=3 paired=2 mask=[true true false false]
Brier model=0.0625 prior=0.3125 zero=0.5000
Gain prior=0.2500 zero=0.4375 ECE model=0.2500
```

The full [package examples](../evaluation/forecastscore/example_test.go) cover
16 manufactured lots, 40 pump shifts, 16 payment authorizations, the 16-unit
battery witness and 24 service-hour opportunities. These are engineered,
reproducible fixtures, not claimed industrial measurements. The payment audit
keeps the same 10/16 pairs under a zero reference and holds the release review
because scheduled coverage is below the predeclared 75% gate; mature-target
coverage is separately 10/13. The pump audit shows low historical and zero
Brier while the candidate misses the only failure and raises ten false alerts
against a six-inspection capacity. The manufacturing example retains four
highest-risk lots on the candidate side versus an undefined legacy bin, and
reports approximately 3.31 expected versus four observed defects as a display
statistic (not an exact ECE numerator). The battery example refines the partition
without changing Brier or Gain, isolating eight mid-confidence units versus 16
under the constant forecast. The service example keeps the precommitted 1/8
reference across two disjoint 12-hour blocks; their Gains and ECEs remain separate
from the pooled report, which is calculated from the original 24 rows. These
operational rules are explicitly caller-owned, not threshold or deployment
policies in ScoreBinary. Inspect counts and calibration gaps before review.

## 7. Composition and rare-event evaluation

```text
source/target identity + release metadata (caller)
  → walkforward.Split → issue-time Role/CanIssue → frozen forecasts
  → reconcile mature labels → Test/CanScore + independent forecast masks
  ├─→ forecastscore.ScoreBinary (Brier, Gain, ECE, Included)
  └─→ pairedloss.ScoreRows on the same mask (MAE, separate exact Gain)
      Both reports → ranking, coverage gate and calendar-block analysis (caller)
```

These arrows denote caller-owned artifacts, never Go import dependencies. Use
issue-time metadata only when generating forecasts; do not expose CanScore or
outcome-dependent reasons to predictors. At audit time preserve every scheduled
Test slot and set EventValid from retrospective admission. Use ActualValid for
the same target in pairedloss; convert a known bool to exact 0 or 1 without
reading hidden values. Do not feed rounded squared losses into pairedloss to
reconstruct Gain. `pairedloss` measures MAE and has different result and state
contracts. Read [WALKFORWARD](WALKFORWARD.md) and [PAIREDLOSS](PAIREDLOSS.md).

The [binary forecast audit](../examples/binary_forecast_audit.go) uses three
actual packages, checks future-label isolation, freezes 1/8 from training,
keeps 16 scheduled test slots with 11 pairs and three events, and verifies
Brier/MAE independently. It prints candidate/prior Brier 0.066051/0.220170,
Gain +0.154119, zero stress Brier 0.272727, candidate/prior MAE
0.215909/0.329545, and equal ECE 0.147727. The fixture is not live model evidence.

```bash
go run ./examples/binary_forecast_audit.go
go run ./examples/verify.go -only binary_forecast -repeat -race
```

### 7.1. Rare events and comparator governance

For prevalence r and constant probability q the Brier score is

$$
B(q)=(q-r)^2+r(1-r).
$$

Its sample minimum is q=r. Estimating q from held-out outcomes would train the
reference on the evaluation cohort. Freeze a historical prevalence on a prior
eligible window and separately use a zero-probability stress reference on the
same fixed intersection. A constant zero forecast has Brier=r but no ability
to rank observations; it is not a deployment or alarm policy.

A supplied historical research summary reports 593 events among 23,898
overlapping windows, mean forecast about 5.43%, model Brier 0.025107. The zero
reference gives 593/23898 = 0.024813791949... on that identical cohort, lower
than the reported model Brier. These figures are supplied research evidence,
not reproduced raw observations in this repository. The windows are not
independent executions. Require an independent ranking/operational audit and
predeclared calendar-block evaluation, not a significance claim from the count.

### 7.2. Pooling and archive-preserving reconciliation

Keep original IDs, issue times, horizon, label revision, availability masks,
forecast binary64 payloads, frozen reference identity, partition and report
version in the caller's archive. A new audit writes a separate artifact, never
rewrites historical histograms. Compare matched IDs and exact sums first;
classify boundary migrations near rational j/b separately from rounding and
coverage changes. A decimal display may not recover the original binary64.

To pool **disjoint, comparable** periods, replay original rows under one explicit
partition. Do not average rounded Brier, Gain or ECE. Even weighted exact fold
ECE is generally wrong for a pooled histogram: one period with a 0.5 forecast
and no event has ECE=0.5; another period with two 0.5 forecasts and two events
also has ECE=0.5. Pooled ECE on those three rows is 1/6 because signed bin
residuals cancel before the absolute value. No merge/state API is supplied.
Preserve fold boundaries separately for block resampling; a pooled mean does
not create independent evidence.

## 8. Verification and limitations

The [external score suite](../evaluation/forecastscore/imp_score_test.go),
[guard suite](../evaluation/forecastscore/imp_guards_test.go) and [independent
rational oracle](../evaluation/forecastscore/test_helper_test.go) cover the
nine-row gold fixture, all mask combinations, tiny Gain and ECE, exact bin
boundaries and their neighbors, subnormal ties, signed zeros, permutations,
duplications, self-comparison, exchange of sides, partition independence,
pooled-calibration cancellation, fixed-cohort stress replay, first-error
precedence, cancellation, nilability and detached ownership. A deterministic
exponent-band sweep tests 8,192 singleton reports (four significands in each
complete normal band below one, both outcome states, and explicit endpoint and
subnormal cases). Nested partitions reconcile occupancy and test monotone ECE
under refinement, not across arbitrary non-nested resolutions. A synthetic
23,898-row/593-event constant-forecast audit checks analytic integer ratios at
scale. Independent mask substitution tests six malformed payload classes on
both probability fields for all eight validity combinations. The oracle uses
`big.Rat.SetFloat64` and rational boundary comparisons rather than the production
bit decoder. Test helpers are external; no test-only production export exists.

```bash
gofmt -l evaluation/forecastscore
go vet ./evaluation/forecastscore
go test -count=1 ./evaluation/forecastscore
go test -race -count=1 ./evaluation/forecastscore
go test -covermode=atomic -coverprofile=forecastscore.cover ./evaluation/forecastscore
go tool cover -func=forecastscore.cover
go test ./evaluation/forecastscore -run '^ExampleScoreBinary_' -v
go test ./evaluation/forecastscore -run '^$' -fuzz '^FuzzScoreBinaryOracle$' -fuzztime=30s
go test ./evaluation/forecastscore -run '^$' -bench '^BenchmarkScoreBinary' -benchmem
golangci-lint run ./evaluation/forecastscore
go run ./examples/verify.go -only binary_forecast -repeat -race
```

[UES §28](lvlath_UES.md) requires at least 92% weighted statement coverage for
the package and each instrumented file without rounding into compliance;
`doc.go` has no statements and is N/A. Derive per-file numerators/denominators
from a fresh coverage profile, not just the total printed by `go tool cover`.
The size guard is not safely forced by ordinary representable input slices;
never fabricate slice headers to cover it. Report actual uncovered blocks,
toolchain and commands separately from the algorithm's mathematical contract.
The benchmark grid covers 1,000/100,000 rows, 1/10/1024 bins, dense/sparse masks,
normal/subnormal operands and late validation errors; setup is outside timing.
Allocation traffic, resident workspace and latency are different measurements.

Further reading: [Gneiting and Raftery, Strictly Proper Scoring Rules, Prediction,
and Estimation (2007)](https://doi.org/10.1198/016214506000001437).
