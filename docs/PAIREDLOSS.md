<!--
File: docs/PAIREDLOSS.md
Package: github.com/lvlath/go/evaluation/pairedloss
Purpose: mathematical reference, API selection, evaluation and checkpoint replay.
Contract status: v1; PLL1 binary grammar; public source and GoDoc are authoritative.
Scope: exact paired absolute forecast losses, detached traces and transactional summaries.
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->

# PairedLoss - exact paired forecast evaluation

[GoDoc](https://pkg.go.dev/github.com/lvlath/go/evaluation/pairedloss) · [Charter](../evaluation/pairedloss/doc.go) · [Examples](../evaluation/pairedloss/example_test.go) · [Executable audit](../examples/forecast_quality_monitor.go) · [Tutorial](TUTORIAL.md#pairedloss-foundations) · [FAQ](FAQ_%26_TIPS.md#pairedloss-faq)

## 1. What and why

Compare two forecasts of the **same target** using the same eligible observations. The candidate may come from a fitted OLS, Ridge, ARIMA or an external service; the baseline may be an incumbent, persistence prediction or zero-return comparator. The kernel does not train, align time, infer maturity, choose a baseline, weight folds, select thresholds, infer significance or measure realized PnL. It is independent of market and of graph/matrix representations. Use it for forecast-release audits, model monitoring, load predictions, telemetry, demand planning and other scalar targets.

A common mistake is to compare a model MAE from its own eligible observations with a baseline MAE from a different set. Another is to subtract two already rounded MAEs. PairedLoss fixes both: all losses use exactly the three-way intersection and the signed advantage is accumulated exactly before rounding.

## 2. Admission and readiness

The caller joins by `(profile, decision ID, horizon, target version)`, freezes forecasts at their decision cutoff, and admits a target only when its actual release/maturity time is known. The arrays describe the same scheduled index grid; no implicit join, sorting, interpolation, clock inference or gap compression occurs. No internal warmup: if a predictor is warming up or unavailable, its flag is false. A valid forecast of zero is not a missing forecast. A label revision requires replay from an appropriate source-bound checkpoint or full recomputation.

For a registered chronological experiment, apply [WalkForward](WALKFORWARD.md) before scoring: freeze predictions using Role/CanIssue only, then admit `Test && CanScore` targets after reconciliation. CanScore requires the predeclared risk end and final label availability at or before that period end. Keep all scheduled Test slots; ActualValid describes admitted target availability and the two forecast flags come from their independent frozen ledger. Pair coverage is not scheduled coverage. PairedLoss itself does not enforce those cutoffs or authenticate releases. See the [pressure audit](../examples/causal_split_audit.go).

For binary probability forecasts use [ForecastScore](FORECASTSCORE.md) for exact
Brier/Gain and independent reliability evidence. It has a distinct batch-only
contract; do not pass rounded squared errors to PairedLoss or use PLL1 as a Brier
checkpoint. Both metrics can share the exact same admitted labels and masks,
as verified by the [binary forecast audit](../examples/binary_forecast_audit.go).

```text
index          0  1  2  3  4  5
actual valid   1  1  0  1  1  1
model valid    1  0  1  1  1  0
baseline valid 1  1  1  1  1  1
               ----------------
paired         1  0  0  1  1  0
trace          d0 0  0  d3 d4 0
```

For this grid Scheduled=6, ActualCount=5, ModelCount=4, BaselineCount=6, PairedCount=3, Coverage=3/5. Nil column masks mean universal availability; **every non-nil mask** must have exactly the column length even when empty. Every available component must be finite even on an unpaired row. A masked NaN or infinity does not cause an error. For row records, flags are explicit; `Row{}` schedules one entirely unavailable slot. All values share the same physical target units (decimal return, MW, ms, etc.); Coverage is dimensionless. Never aggregate incompatible targets or horizons merely because they are numeric.

## 3. Public surface and selection

```go
func Score(ctx context.Context, actual, model, baseline []float64,
    actualValid, modelValid, baselineValid []bool) (Result, error)
func ScoreRows(ctx context.Context, rows []Row) (Result, error)
func ScoreZeroBaseline(ctx context.Context, actual, model []float64,
    actualValid, modelValid []bool) (Result, error)
func Summarize(ctx context.Context, actual, model, baseline []float64,
    actualValid, modelValid, baselineValid []bool) (Summary, error)
func SummarizeRows(ctx context.Context, rows []Row) (Summary, error)
func (r *Result) IsNil() bool
func (a *Accumulator) Add(r Row) error
func (a *Accumulator) AddRows(ctx context.Context, rows []Row) error
func (a *Accumulator) Merge(other *Accumulator) error
func (a *Accumulator) Summary() (Summary, error)
func (a *Accumulator) MarshalBinary() ([]byte, error)
func (a *Accumulator) UnmarshalBinary(data []byte) error
```

| Boundary | When to choose | Artifact / range policy |
|---|---|---|
| `Score` | Explicit actual/model/baseline columns | Summary and original-index trace; each paired delta must round finite |
| `ScoreRows` | Records already joined by the caller | Same semantics, no column copies |
| `ScoreZeroBaseline` | Explicitly always-available zero forecast | Same as `Score` with all-zero baseline and nil baseline mask; no baseline array |
| `Summarize`, `SummarizeRows` | Scalar reporting, no per-row diagnostics | No trace allocation or row-delta rounding; only summary outputs must round finite |
| `Accumulator.Add` | One scheduled row at a time | Exact continuation, no publication |
| `Accumulator.AddRows` | Context-aware transactional chunk | Whole chunk commits or none; no publication |
| `Merge` | Disjoint compatible folds | Exact counts/sums; source unchanged |
| `Summary` | Publication after any successful accumulation | Rounded scalar fields, undefined flags, no mutation |
| `MarshalBinary`, `UnmarshalBinary` | Durable continuation | Canonical 586-byte PLL1 frame, atomic restore |

These are explicit output boundaries, not hidden numerical modes. A `Summarize` success does not prove that all RowDelta values were publishable. Do not catch a failed `Score` and silently retry it as `Summarize` if the consumer requires a trace. No options are needed: loss, sign, denominator, rounding and mask policies are fixed by v1. Use `Score` rather than `ScoreZeroBaseline` if the comparator can be unavailable.

`Row` contains `Actual`, `Model`, `Baseline` (`float64`) and `ActualValid`, `ModelValid`, `BaselineValid` (`bool`). `Summary` contains five `uint64` counts (`Scheduled`, `ActualCount`, `ModelCount`, `BaselineCount`, `PairedCount`), four `float64` metrics (`Coverage`, `ModelMAE`, `BaseMAE`, `Gain`) and `CoverageDefined`, `LossDefined`. `Result` embeds `Summary` and owns `RowDelta []float64` and `Paired []bool`. `(*Result).IsNil()` implements the structural nilability convention: nil pointer → true; `&Result{}` → false. It never validates contents. Check errors first; `Score` returns a **value** `Result`, not a pointer.

## 4. Mathematics and numerical proof

Let A, M, B denote individual availability and p their intersection. For each paired row, in exact represented-input arithmetic:

$$
p_i=A_i\land M_i\land B_i,\qquad m_i=|\widehat y_i-y_i|,\qquad b_i=|\widehat y_i^{base}-y_i|,\qquad d_i=b_i-m_i
$$

![Exact paired losses](https://latex.codecogs.com/svg.image?m_i%3D%7C%5Chat%7By%7D_i-y_i%7C%2C%5Cquad%20d_i%3Db_i-m_i)

With P paired rows and exact sums Lm, Lb, publish each expression rounded independently to nearest binary64, ties-to-even:

$$
\mathrm{ModelMAE}=\mathrm{RN}_{64}(L_m/P),\quad
\mathrm{BaseMAE}=\mathrm{RN}_{64}(L_b/P),\quad
\mathrm{Gain}=\mathrm{RN}_{64}((L_b-L_m)/P)
$$

![Exact gain](https://latex.codecogs.com/svg.image?%5Coperatorname%7BGain%7D%3D%5Coperatorname%7BRN%7D_%7B64%7D%28%28L_b-L_m%29%2FP%29)

$$
\mathrm{Coverage}=\mathrm{RN}_{64}(P/\mathrm{ActualCount})
$$

CoverageDefined iff ActualCount>0; LossDefined iff P>0. All undefined numeric values and every rounded zero are +0. RowDelta is RN64(d_i) on a pair, otherwise +0. Positive Gain favors the candidate, negative favors the baseline. A defined zero is not a statistical equivalence decision.

| Case | Coverage | LossDefined | Trace |
|---|---|---|---|
| Empty | +0, undefined | false | non-nil empty slices |
| No available actuals | +0, undefined | false | all false/+0 |
| Available actuals, no pairs | +0, defined | false | all false/+0 |
| Pairs with identical errors | P/A, defined | true | paired +0, others +0/false |

### 4.1 Width and exact integer representation

Every finite binary64 is an integer multiple of u=2^-1074. The maximum absolute error in units of u is `(2^53-1)*2^2046 < 2^2099`. At most `2^64-1` scheduled rows can be accumulated, so the nonnegative exact total satisfies

$$
(2^{64}-1)(2^{53}-1)2^{2046}<2^{2163}.
$$

The kernel uses 34 little-endian uint64 words per sum (2176 physical bits, 13 unused high bits). Normal inputs decode the fraction plus the hidden bit shifted by encoded exponent minus one; subnormals use the unshifted fraction. The exponent is retained in its native unsigned type, which avoids narrowing and does not alter the binary64 decomposition. Opposite signs add magnitudes; equal signs subtract the smaller magnitude from the larger. The actual is decoded once for both losses. No floating subtraction, overflow-prone intermediate float, or compensated approximation is used. Kahan/Neumaier cannot repair already-rounded individual losses or represent an intermediate 2*MaxFloat64.

### 4.2 Exact division and one nearest-even decision

Divide the nonnegative numerator by the positive count using high-to-low word division, retaining quotient Q and remainder R with 0<=R<P. Set `shift=max(0, bitlen(Q)-53)`. For shift=0 compare R with P-R (not 2*R). For positive shift, the guard bit locates the midpoint, lower sticky bits or a nonzero remainder distinguish a strict excess, and retained parity breaks exact ties. Increment once, normalize a carry if necessary, and reject only a rounded infinity. The retained significand is exactly representable; power-of-two scaling produces the already selected binary64. Apply the sign only to nonzero values. This covers the subnormal/normal transition, ties at zero, binade crossings and the finite/infinite boundary. An exact value slightly above MaxFloat64 may round back to MaxFloat64.

### 4.3 Row versus summary overflow

Let F=MaxFloat64. For actual `[-F,0]`, model and baseline `[F,0]`, both first-row losses are 2F but the delta is zero and both means are F: Score succeeds. Change baseline to `[-F,0]`: the first delta is -2F, so Score returns ErrRange at RowDelta[0], whereas Summarize and Add/Summary give ModelMAE=F, BaseMAE=0, Gain=-F. With the first row only, Add and checkpoint still succeed; Summary fails. Adding a second zero row can make publication legal. A rejected publication does not discard accepted exact state.

## 5. Architecture, complexity and failure law

```text
Score / ScoreRows / ScoreZeroBaseline       Summarize / SummarizeRows
                 │                                     │
                 └───────── admitted Row accessor ─────┘
                                     │
Add ──────► row admission ───────► exact accept ◄───── AddRows (private copy)
                                     │
                           ┌─────────┴─────────┐
                           ▼                   ▼
                         Lm [34]             Lb [34]
                           └─────────┬─────────┘
                                     │
                      Merge / PLL1 / exact division
                                     │
                       Summary  (+ trace if requested)
```

`api.go` admits inputs and adapts their representation. `score.go` controls ordered scanning and optional trace publication. `accumulator.go` owns counts, transactions and summary. `wide.go` owns exact arithmetic. `state.go` owns wire admission, `types.go` owns artifacts, and `errors.go` owns sentinel identity. All paths use the same exact loss kernel.

```text
admit context and shape; check trace payload only if requested
for each original row i:
    poll context at block boundary
    validate available actual, model, baseline in order
    reserve Scheduled; count each independent flag
    if all three flags true:
        accumulate both exact losses
        if trace requested: round d_i or fail with row-indexed ErrRange
poll context; publish exact summary (if requested); poll before return
```

For W=34 fixed words, trace facades take O(nW) time and O(n+W) space, with two detached vectors totaling 9n raw payload bytes. `Summarize*` and `AddRows` take O((n+1)W) time, O(W) scratch without output vectors. `Add`, `Merge`, `Summary` and checkpoint operations are O(W), constant under v1. The accumulator carries 584 raw payload bytes; stack padding/allocator overhead are not wire bytes. Before allocating traces, reject combined payload length not representable by native int. Runtime OOM is outside the recoverable sentinel protocol. No graph or matrix import is justified for these scalar operations.

| Condition | Error / status | Publication |
|---|---|---|
| Nil context, nil receiver, nil or self merge | `ErrInput` | zero result or unchanged state |
| Observed cancellation/deadline | original `ctx.Err()` | zero batch report, unchanged AddRows |
| Bad columns or non-nil mask length | `ErrShape` | zero result |
| Non-finite available component | `ErrValue` | first row/field; no partial report |
| Count capacity, trace payload, rounded infinity | `ErrRange` | no partial report or mutation |
| Invalid checkpoint | `ErrState` | receiver unchanged |
| Undefined denominator | nil error; inspect flags | zero numeric field |

Batch precedence is context nil, context error, shape, trace capacity if requested, then first failing row by index. Validate actual/model/baseline before count and row-delta range. Poll at admission, each 256 slots including index zero, before summary and immediately before success; cancellation after the last poll cannot revoke success. AddRows checks context then receiver, validates each row in order in a local state copy, checks context before commit; there is no summary check. Add checks receiver, values, capacity; Merge checks distinct pointers then Scheduled capacity. Since each subordinate count<=Scheduled, a successful total Scheduled admission proves all five additions fit. `errors.Is` classifies errors; diagnostic names and indices are human-facing. Typed-nil/broken custom contexts are unsupported.

Inputs are borrowed read-only for the call; no retention. Detached output buffers may be mutated by the caller; a shallow value copy of Result aliases slices. A copied Accumulator value owns separate fixed state. Use one owner per mutable accumulator and stable sources for Merge. Concurrent reads with no writes and independent calls are supported; concurrent mutation requires external synchronization. Error atomicity does not make source-offset or external output commits atomic.

## 6. PLL1 checkpoint and fold algebra

| Inclusive offset | Field | Bytes |
|---|---|---:|
| 0-3 | ASCII PLL1 | 4 |
| 4-11 | Scheduled | 8 |
| 12-19 | ActualCount | 8 |
| 20-27 | ModelCount | 8 |
| 28-35 | BaselineCount | 8 |
| 36-43 | PairedCount | 8 |
| 44-314 | Model sum | 271 |
| 315-585 | Baseline sum | 271 |

All counts and sums are unsigned big-endian; each sum has leading zero padding (top five bits must be zero). Empty golden frame: PLL1 plus 582 zero bytes. Require exact size/magic, P<=min(A,M,B), max(A,M,B)<=S, A+M+B<=2S+P and each sum<=P*2*MaxFloat64/u. With P=0 the same bound forces both sums zero. Avoid overflowing marginal sums by checking `left=A-P`, `gap=S-M`, then `left<=gap || left-gap<=S-B` after basic relations. Decode into a detached candidate, then commit. Marshaled bytes are freshly allocated, and restored state does not alias the input. Structural admission cannot establish that an arbitrary accepted frame came from real observations; PLL1 is not a checksum or authentication scheme.

Merge exact totals and counts from disjoint comparable folds. Exact addition is commutative and associative within capacity; the same admitted multiset yields identical Summary bits and PLL1 bytes regardless of fold order and partition. A weighted average of already rounded fold means is not equivalent in general. The caller must authenticate source/revision, target version, units, profile, fold bounds and cursor; prevent overlapping IDs and coordinate checkpoint and source-offset commit. A rejected chunk must be retried in full. Never reconstruct continuation from rounded metrics.

## 7. Executable usage

```go
package main

import (
    "context"
    "fmt"
    "github.com/lvlath/go/evaluation/pairedloss"
)

func main() {
    actual := []float64{1, -1, 2}
    model := []float64{0.5, -0.5, 9}
    report, err := pairedloss.ScoreZeroBaseline(context.Background(), actual, model, nil, []bool{true, true, false})
    if err != nil {
        fmt.Println(err)
        return
    }
    fmt.Printf("pairs=%d coverage=%.3f gain=%.1f\n", report.PairedCount, report.Coverage, report.Gain)
    fmt.Println(report.RowDelta, report.Paired)
}
```

Expected output:

```text
pairs=2 coverage=0.667 gain=0.5
[0.5 0.5 0] [true true false]
```

| GoDoc example | Operational decision / evidence |
|---|---|
| `ExampleScore` | 16 scheduled daily returns, 13 pairs, 92.86% coverage; positive gain does not meet a caller's 95% coverage gate |
| `ExampleScore_hiddenGain` | Both MAEs are 2^53; exact Gain=+0.5 and reversed=-0.5 despite zero display subtraction |
| `ExampleAccumulator_Merge` | Two energy-demand folds of 4 and 9 pairs; peak fold -6 MW, normal fold +5.111 MW, pooled +1.692 MW |
| `ExampleAccumulator_UnmarshalBinary` | Cooling telemetry: reject an invalid late chunk, preserve exact bytes, retry and reproduce uninterrupted state |
| `ExampleScoreRows_maskedBlocks` | Service latency: only complete length-three original-index blocks inside predeclared folds; no CI fabricated |

The [standalone audit](../examples/forecast_quality_monitor.go) preserves an audit of 22 engineered basis-point forecasts across three chronological folds; independent integer/rational checks verify every paired trace and report, restart rollback and exact replay. It produces 18 pairs out of 20 matured targets, gain +7.667 bps, and fails a caller-owned 95% coverage gate. These are illustrative, not actual exchange data. Run from module root:

```sh
go test ./evaluation/pairedloss -run '^Example' -count=1
go run ./examples/forecast_quality_monitor.go
```

## 8. Integration: v10, bootstrap and monitoring

Keep published v10 artifacts unchanged. Compare new runs using exact Gain and identical aligned input grids and masks, not reconstructed MAEs. The migration example actual `[0,0]`, model `[2^54,1]`, baseline `[2^54,2]` yields both rounded MAEs 2^53 but Gain +0.5. A second example model `[1,2^54]`, baseline `[2^54,2]` yields exact Gain +0.5 while the mean of the rounded row deltas differs. A change in cohort changes the estimand. Report Scheduled, individual availability counts, P, denominator A, coverage, both MAEs and Gain. Historical JSON parity requires the actual aligned v10 inputs and source revision.

For a future uncertainty analysis, retain `RowDelta` and `Paired` by predeclared fold. Select valid contiguous blocks that do not cross masked slots or fold boundaries; define treatment of short runs and the block sampling policy before observing the evaluation. The bootstrap package generates indices; caller-side mapping must validate the domain before using those indices. Resampling already rounded RowDelta is not exact hidden-sum arithmetic and its mean need not match Gain bitwise. The interval of an average is not the probability that one forecast is right. For sequential degradation, use an independently frozen CUSUM calibration and a documented aligned loss/delta grid; no alarm implies causal proof or automatic release. The packages are independent imports.

## 9. Verification and pitfalls

```sh
gofmt -l evaluation/pairedloss
go test ./evaluation/pairedloss -count=1
go test -race ./evaluation/pairedloss -count=1
go vet ./evaluation/pairedloss
go test ./evaluation/pairedloss -coverprofile=coverage.out -count=1
go tool cover -func=coverage.out
go test ./evaluation/pairedloss -run '^$' -fuzz '^FuzzPairedlossExact$' -fuzztime=30s
go test ./evaluation/pairedloss -run '^$' -fuzz '^FuzzPLL1Admission$' -fuzztime=30s
go test ./evaluation/pairedloss -run '^$' -bench . -benchmem
go test ./...
golangci-lint run
```

External tests compare independent big.Rat and big.Int/high-precision big.Float references, all finite exponent encodings with representative fractions, exact extrema, subnormal ties, invalid masks, context polls, wrapper parity, all small feasible marginal combinations, MaxUint64 counts, corruption, split/merge and chunk rollback. Coverage is a statement metric, not a proof of every branch. The trace byte-admission guard is protective and cannot practically be reached with normal public allocations; do not expose private helpers or use invalid memory to inflate coverage. Benchmark trace and summary-only workloads separately, include extreme finite means and report toolchain/architecture, input shape and allocations. Do not infer actual repository CI from isolated package verification.

Never average separately eligible MAEs, round losses before subtraction, compact masks, merge duplicates, use a display Gain as exact unrounded evidence, impute missing labels, reuse a stale source cursor, or interpret a forecast comparison as realized return or confidence. A positive score with poor coverage may require more investigation, not release.
