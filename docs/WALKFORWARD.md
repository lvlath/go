<!--
File: docs/WALKFORWARD.md
Package: github.com/lvlath/go/evaluation/walkforward
Purpose: causal chronological admission, predetermined risk purge and mature-label evaluation.
Contract status: implemented on main after v1.0.0; source and GoDoc are authoritative.
Scope: signed time coordinates, three-way windows, independent masks, deterministic errors and caller-side composition.
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->

# WalkForward — causal chronological admission

[Package charter](../evaluation/walkforward/doc.go) · [API](../evaluation/walkforward/api.go) · [Types](../evaluation/walkforward/types.go) · [Executable examples](../evaluation/walkforward/example_test.go) · [Causal split audit](../examples/causal_split_audit.go) · [Tutorial](TUTORIAL.md#walkforward-foundations) · [FAQ](FAQ_%26_TIPS.md#walkforward-faq)

## 1. What and why

A forecast issued before a boundary is not necessarily a training example at
that boundary. For example, an opportunity issued at 11:55 with a fixed
four-hour risk horizon cannot enter a training cohort closed at noon, even if
its protective stop was triggered at 11:58. Retaining only the quickly resolved
boundary-crossing cases would condition the sample on the outcome itself.

`walkforward.Split` evaluates one explicitly scheduled training, calibration
and test triple. It separates **issuance** (information available at the
original issue) from **scoring** (both maximum risk and the final target fit
inside that issue period's cutoff). It preserves every original row, including
excluded rows, embargoes and unavailable evidence. The result is an admission
artifact, not a fitted model, a cross-validation scheduler or a trading signal.

Typical uses include delayed settlement and market research, meter-data
reconciliation in electricity-demand forecasts, frozen recalibration of an
industrial sensor predictor, and incident forecasts whose final labels depend
on independent postmortems. The same exact rules apply to each domain.

## 2. Public API and ownership

```go
func Split(ctx context.Context, rows []Observation, window Window) (Result, error)
func (r *Result) IsNil() bool
```

All types and fields below are defined in [types.go](../evaluation/walkforward/types.go).
The single canonical computation has no `Option`, inferred schedule or mode
that bypasses risk or label admission. Repeated calls with explicit `Window`
values implement rolling and expanding evaluation without a second kernel.

| Observation field | Type | Meaning and validation |
| --- | --- | --- |
| `Issue` | `int64` | Original scheduled forecast coordinate. |
| `HorizonEnd` | `int64` | Predeclared exclusive end of maximum risk; strictly after `Issue`, even for missing labels. |
| `Key` | `uint64` | Stable opportunity identity within an equal-Issue group; zero and MaxUint64 are valid. |
| `FeaturesReady` | `bool` | Every mandatory input has known availability; false requires `FeaturesAt == 0`. |
| `FeaturesAt` | `int64` | Latest availability of all required inputs and fitted transformations; a ready time after `Issue` is a classification, not an error. |
| `LabelReady` | `bool` | Required final target version is available in the supplied snapshot; false requires `LabelAt == 0`. |
| `LabelAt` | `int64` | First availability of that target version; when ready, strictly after `Issue`. May precede, equal or follow `HorizonEnd`. |

`Window` contains `Start`, `TrainEnd`, `CalibrationStart`, `CalibrationEnd`,
`TestStart`, `TestEnd` (all `int64`) and `MaxRows` (`int`). `Result` contains a
value copy of `Window` and caller-owned `Rows []Admission`. `Admission` contains
`Role`, `Reason`, `CanIssue`, `CanScore`; the first two have underlying `uint8`
types. All outputs correspond to the **same input indices**.

| Role | Code | Issue membership |
| --- | ---: | --- |
| `Outside` | 0 | Exterior or either explicit embargo |
| `Train` | 1 | `[Start, TrainEnd)` |
| `Calibration` | 2 | `[CalibrationStart, CalibrationEnd)` |
| `Test` | 3 | `[TestStart, TestEnd)` |

The zero `Window` is invalid; the zero `Observation` is invalid because its
risk end does not follow its issue. `Admission{}` is uncomputed (Reason 0), not
an accepted row. A failed `Split` returns `Result{}` with a zero Window and nil
Rows. A successful empty or nil input returns the supplied Window and a non-nil
empty Rows slice. Check `error` first. `(*Result).IsNil()` tests pointer identity
only, including a typed-nil pointer in an interface; `&Result{}` is not nil.
Copying a `Result` value copies the slice header and therefore aliases Rows;
independent calls allocate independent buffers. Borrowed input is read-only
for the duration of a call; concurrent mutation is unsupported. There are no
retained input references, global clocks, graph/matrix imports or hidden workers.

## 3. Time domain and mathematical law

All coordinates use one caller-defined signed integer scale, including negative
coordinates and real zero. For example, use minutes from a documented origin
or nanoseconds on one normalized clock. The kernel performs comparisons, not
addition, subtraction, conversion, calendar inference or duration estimation.

The required endpoint order is

$$
Start < TrainEnd \le CalibrationStart < CalibrationEnd \le TestStart < TestEnd.
$$

The two non-strict inequalities allow empty embargoes. Each decision period
is nonempty. For a row in period $p$, let $E_p$ be that period's own end. Let
$F_i$ indicate required feature readiness and $L_i$ final label readiness.
For a validated row, define

$$
I_i=\mathbf{1}_{\{R_i\ne Outside\}} F_i\,\mathbf{1}_{\{FeaturesAt_i\le Issue_i\}},
$$

$$
S_i=I_i\,\mathbf{1}_{\{HorizonEnd_i\le E_p\}} L_i\,\mathbf{1}_{\{LabelAt_i\le E_p\}}.
$$

Outside rows have $S_i=I_i=0$ without a period cutoff; the indicator involving
an absent label is zero, regardless of its zero storage timestamp. The masks
are exact booleans, not floating-point quantities. [CodeCogs: issuance law](https://latex.codecogs.com/svg.image?I_i%3D%5Cmathbf%7B1%7D_%7B%5C%7BR_i%5Cne%20Outside%5C%7D%7DF_i%5Cmathbf%7B1%7D_%7B%5C%7BFeaturesAt_i%5Cle%20Issue_i%5C%7D%7D) · [CodeCogs: scoring law](https://latex.codecogs.com/svg.image?S_i%3DI_i%5Cmathbf%7B1%7D_%7B%5C%7BH_i%5Cle%20E_p%5C%7D%7DL_i%5Cmathbf%7B1%7D_%7B%5C%7BA_i%5Cle%20E_p%5C%7D%7D) (where $H_i$ is `HorizonEnd` and $A_i$ is `LabelAt`).

For a validated issue within a period, `[Issue,HorizonEnd)` is contained in that
period iff `HorizonEnd <= E_p`. This follows directly from half-open interval
containment: equality excludes the next period's first tick. The final label may
also become available exactly at $E_p$, provided the caller has proven that
its publication precedes the next fit or decision phase at that coordinate.
Where physical timestamps cannot resolve the ordering, use distinct logical
coordinates or an externally stricter cutoff. Do not silently add a tick.

### 3.1 Decision-time projection and retrospective audit

```text
    Start            TrainEnd   CalibrationStart       CalibrationEnd
      |==================|............|======================|
      [       Train      )  embargo   [     Calibration      )
                                                              .......
                                                             TestStart        TestEnd
                                                                 |===============|
                                                                 [     Test      )

    Issue phase:  Role + CanIssue ──► immutable forecast ledger
    Audit phase:  Role + CanScore + Reason ──► admitted target / diagnostics
```

`Role` depends solely on Issue and the fixed window. All equal-Issue records
share the same role, even across instruments or horizons; their masks may
independently differ. `CanIssue` does not depend on either maturity coordinate.
A gap after a period forbids new issues during that gap; it never moves the
previous maturity cutoff. `Reason` is retrospective diagnostic metadata, not
a permissible feature. Even when an overlap is precomputable, project only
`Role` and `CanIssue` into the decision path to maintain a clean boundary.

### 3.2 Ordered classification

Apply this table top to bottom after structural validation. The first true
condition wins. The numeric Reason code is an identity, not the priority.

| Priority | Condition | Role | Reason (code) | CanIssue | CanScore |
| ---: | --- | --- | --- | --- | --- |
| 1 | `Issue < Start` or `Issue >= TestEnd` | Outside | `OutOfWindow` (2) | false | false |
| 2 | Issue in either explicit gap | Outside | `Embargo` (3) | false | false |
| 3 | `!FeaturesReady` | Period | `MissingFeatures` (4) | false | false |
| 4 | `FeaturesAt > Issue` | Period | `LateFeatures` (5) | false | false |
| 5 | `HorizonEnd > periodEnd` | Period | `Overlap` (6) | true | false |
| 6 | `!LabelReady` | Period | `MissingLabel` (7) | true | false |
| 7 | `LabelAt > periodEnd` | Period | `LateLabel` (8) | true | false |
| 8 | Otherwise | Period | `Accepted` (1) | true | true |

For `[0,10)`, a timely row `(Issue=2, Key=1, HorizonEnd=11, LabelAt=5)` is
`Train/Overlap`. Both an issue-only rule and a label-only rule would accept it.
A same-issue row with `HorizonEnd=10`, `LabelAt=10` is `Train/Accepted`.
Missing label metadata cannot hide an overlap. A long embargo after 10 cannot
make `LabelAt=11` acceptable in Train.

## 4. Validation, cancellation and resource admission

| Precedence | Error category | Exact boundary |
| ---: | --- | --- |
| 1 | `ErrNilContext` | Nil context interface; unusable typed-nil implementations are outside the contract. |
| 2 | wrapped `ctx.Err()` | Entry cancellation or deadline. |
| 3 | `ErrWindow` | Empty/reversed periods or overlap between adjacent periods. |
| 4 | `ErrLimit` | `MaxRows <= 0` or `len(rows) > MaxRows`, including exterior rows. |
| 5 | `ErrSize` | Output byte count not representable as `int`. |
| 6a | `ErrOrder` | First non-increasing lexicographic `(Issue, Key)` pair. |
| 6b | `ErrMask` | Nonzero hidden feature or label timestamp under false readiness. |
| 6c | `ErrTime` | `HorizonEnd <= Issue` or ready `LabelAt <= Issue`. |

Per-row priorities apply to each original index before moving to the next;
an earlier row's ErrTime wins over a later row's ErrOrder. Every input row is
validated even if outside the selected periods. The row error carries the
original zero-based index via wrapping. Use `errors.Is`, not string matching.
Missing or late features and missing/late labels in structurally valid rows
are ordinary results, not API errors. A valid zero time is distinguished by
a true flag, not by a special numerical value.

Cancellation is polled at entry, before indices 0, 256, 512, ... in each pass,
before allocating the result and before final publication. A previously
observed structural error is not replaced by later cancellation. No partial
classification buffer is returned, even if cancellation arrives in the second
pass. Cancellation is cooperative, not a hard real-time deadline. The final
successful check is the publication boundary; later cancellation is not a
retroactive failure.

```text
Validate context -> admit window/count/bytes -> validate ALL rows
    -> context check -> allocate detached Rows -> classify ALL rows
    -> context check -> publish Window + Rows
```

The four one-byte fields have one-byte alignment on gc/386, gc/amd64 and
gc/arm64. The result payload is `4*n` bytes, excluding the slice header,
allocator size-class rounding, input records and GC metadata. The guarded
bound is `n <= math.MaxInt/4` (no unchecked multiplication):

| Target | Largest arithmetic row count |
| --- | ---: |
| gc/386 | 536,870,911 |
| gc/amd64 and gc/arm64 | 2,305,843,009,213,693,951 |

These are representability limits, not heap guarantees. In a safe real
`[]Observation` on these targets the larger input element is already a much
stricter physical bound; do not synthesize invalid slice headers merely to
exercise `ErrSize`. Use an explicit application resource budget through
`MaxRows`. Time is O(n) (one validation and one classification pass), auxiliary
space O(1), output space O(n). Independent k-fold calls cost O(kn); retaining
all k results costs O(kn) payload, while consuming each in turn needs O(n).

## 5. Complete reproducible admission example

The fixture is engineered, in logical ticks. It includes both exact cutoff
maturity and an early event with risk overlap. The negative coordinate and
exterior row are deliberately retained. Paste this program into a file in a
module that resolves a revision containing WalkForward, or run the package
examples on a matching checkout. The v1.0.0 tag predates this package.

<!-- executable: walkforward-admission -->
```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/evaluation/walkforward"
)

func main() {
    w := walkforward.Window{
        Start: 0, TrainEnd: 10,
        CalibrationStart: 12, CalibrationEnd: 20,
        TestStart: 21, TestEnd: 30, MaxRows: 16,
    }
    rows := []walkforward.Observation{
        {Issue: -1, HorizonEnd: 1, FeaturesReady: true, FeaturesAt: -1, LabelReady: true, LabelAt: 1},
        {Issue: 2, Key: 0, HorizonEnd: 10, FeaturesReady: true, FeaturesAt: 2, LabelReady: true, LabelAt: 10},
        {Issue: 2, Key: 1, HorizonEnd: 11, FeaturesReady: true, FeaturesAt: 2, LabelReady: true, LabelAt: 5},
        {Issue: 5, HorizonEnd: 8, FeaturesReady: true, FeaturesAt: 5, LabelReady: true, LabelAt: 11},
        {Issue: 10, HorizonEnd: 11, FeaturesReady: true, FeaturesAt: 10, LabelReady: true, LabelAt: 11},
        {Issue: 12, HorizonEnd: 13, FeaturesReady: true, FeaturesAt: 12, LabelReady: true, LabelAt: 13},
        {Issue: 19, HorizonEnd: 20, FeaturesReady: true, FeaturesAt: 19},
        {Issue: 20, HorizonEnd: 21, FeaturesReady: true, FeaturesAt: 20, LabelReady: true, LabelAt: 21},
        {Issue: 21, HorizonEnd: 30, FeaturesReady: true, FeaturesAt: 21, LabelReady: true, LabelAt: 29},
        {Issue: 22, HorizonEnd: 24, FeaturesReady: true, FeaturesAt: 23, LabelReady: true, LabelAt: 24},
        {Issue: 23, HorizonEnd: 24, LabelReady: true, LabelAt: 24},
        {Issue: 30, HorizonEnd: 31, FeaturesReady: true, FeaturesAt: 30, LabelReady: true, LabelAt: 31},
    }
    result, err := walkforward.Split(context.Background(), rows, w)
    if err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
    // Retrospective audit only: never expose this entire artifact to a forecast.
    for i, a := range result.Rows {
        fmt.Printf("%d/%d role=%d reason=%d issue=%t score=%t\n",
            rows[i].Issue, rows[i].Key, a.Role, a.Reason, a.CanIssue, a.CanScore)
    }
}
```

Expected complete stdout:

```text
-1/0 role=0 reason=2 issue=false score=false
2/0 role=1 reason=1 issue=true score=true
2/1 role=1 reason=6 issue=true score=false
5/0 role=1 reason=8 issue=true score=false
10/0 role=0 reason=3 issue=false score=false
12/0 role=2 reason=1 issue=true score=true
19/0 role=2 reason=7 issue=true score=false
20/0 role=0 reason=3 issue=false score=false
21/0 role=3 reason=1 issue=true score=true
22/0 role=3 reason=5 issue=false score=false
23/0 role=3 reason=4 issue=false score=false
30/0 role=0 reason=2 issue=false score=false
```

## 6. Expanding, rolling and fixed release schedules

Register all endpoints, target version and embargo policies before opening
held-out targets. `MaxRows` counts the complete supplied source, not merely
eligible rows. These example schedules use hours; do not derive them from a
compacted eligible slice.

| Fold | Start | TrainEnd | CalibrationStart | CalibrationEnd | TestStart | TestEnd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanding A | 0 | 8 | 10 | 16 | 18 | 24 |
| Expanding B | 0 | 16 | 18 | 24 | 26 | 32 |
| Rolling A | 0 | 25 | 30 | 40 | 45 | 55 |
| Rolling B | 20 | 45 | 50 | 60 | 65 | 75 |

The rolling rows use minutes and equal 25-minute training lengths. The two
expanding folds use hours and retain their first training origin. Separate
folds can assign a historical issue a different role. This is permitted only
as a new protocol/model version; earlier issued forecasts remain immutable.
Do not merge duplicate target identities or assume independent folds merely
because their window structs differ.

In `ExampleSplit_expandingDemandForecast`, a fixed constant model is fitted
at the Train cutoff; its frozen calibration predictions estimate an additive
bias on admitted calibration targets. Both forecasts are then evaluated on
exactly the same Test cohort. The engineered outcomes intentionally show that
calibration can hurt rather than automatically improve a held-out forecast.
Do not choose the correction or the fold length from these Test losses.

## 7. Regular-bar bridge and irregular arrival counterexample

For a regular five-minute grid with horizon parameter $h$ in minutes, assume
$5\mid h$, $q=h/5$, an issue at boundary $i+1$, and a latest possible price-bar
opening at $i+3+q$. The exclusive risk end is $i+4+q$. In exact integer algebra:

$$
H_i\le end\iff i+4+q\le end\iff i\le end-4-q\iff i<end-3-h/5.
$$

This reproduces the stated legacy fixed-bar purge when the same grid, warmup,
issue convention, maximum horizon and label readiness are used. It does not
prove equality with any external application's executed code or validate
historical source provenance. Compare both accepted ID sets under one frozen
regular-grid protocol before introducing real delivery delays; record the
first differing ID, timestamps, cutoffs and both masks.

After gaps, a compacted array is not a time axis. For example, with cutoff 10,
$q=1$ and source ticks `[0,1,2,3,4,5]` versus `[0,1,2,6,7,8]`, both arrays have
six rows. At compacted index 3 their issue coordinates are 4 and 7 and risk
ends 8 and 11, respectively. The first fits Train, the second overlaps even
if its final label is already known. An index-only predicate cannot distinguish
these two schedules. Additionally a delayed final target may cross the cutoff
without any gap or risk overlap. Keep both timestamps and original coordinates.

## 8. Composition: from decision evidence to matched outcomes

```text
    revisioned events                     independent target registry
           │                                         │
        [asof]                                       │
           │   original source index + Ready          │ final release
    caller feature availability / [series] grid       │
           │                                         │
    [walkforward.Split] (no labels)                   │
           │ Role + CanIssue                         │
    frozen fit / calibration / forecast ledger        │
           │                                         ▼
           └────────► caller retrospective snapshot ──┘
                                │
                     [walkforward.Split]
                                │ Test/CanScore + reason audit
                   aligned actual / model / baseline
                                │
                       [pairedloss.ScoreRows]
                                │
                     Summary + RowDelta + Paired
                                │
                 eligible calendar blocks within folds
```

Arrows are caller-owned artifact flow, not direct Go dependencies. `asof`
selects source evidence available at decision time. The adapter must verify
source/session identity and clocks, select the latest required availability
including transformations, and set `FeaturesReady=false, FeaturesAt=0` if a
mandatory input is missing. An ASOF Ready match alone does not prove readiness
of a composed feature or final label. `series.Validate` checks a source grid;
it does not fill missing slots. `walkforward` can use signed arbitrary ticks
whereas ASOF uses its own nanosecond domain; explicit conversion is a caller
responsibility. Check representability before computing a risk end from an
inclusive last-bar coordinate or converting units.

For issue-time replay use labels absent, run Split, and project only Role and
CanIssue. At the training release, supply only training labels finalized by
TrainEnd; fit all supervised transformations and parameters there. Freeze the
model for calibration predictions; at CalibrationEnd admit the final calibration
labels and fit the calibrator without refitting the training model. At TestStart
freeze both. Retrospective Split may contain later label metadata for diagnostics,
but late availability never permits scoring at the original cutoff. This is
an offline replay pattern; an actual live scheduler must prove availability
and persist forecasts before outcomes, rather than trusting a reconstructed
metadata flag. For fixed Window and valid unchanged Issue/Key/features,
attaching/changing label metadata cannot change Role or CanIssue.

For a Test report retain every scheduled Test slot, including missing features,
late labels and overlaps. In `pairedloss.Row`, set `ActualValid` only for a
`Test && CanScore` target that also matches the intended identity, version and
units. Set `ModelValid` and `BaselineValid` from their independent frozen
forecast ledger, not from CanScore. Pair validity is their intersection with
ActualValid. Keep target availability independent of a model-specific missing
prediction; if a model has extra feature requirements, report model-specific
availability separately and choose a common predeclared target cohort. Do not
compact false slots before block resampling. Report scheduled count, issuable
count, admitted targets, independent prediction counts, paired count and reason
histograms. PairedLoss Coverage is `PairedCount/ActualCount` when defined, not
`PairedCount/Scheduled`.

For binary probability pairs, adapt the same admitted slots to `forecastscore.BinaryRow`
with EventValid instead of ActualValid. The two frozen probabilities and their
independent flags stay unchanged. Compare Brier/Gain and separate reliability
histograms through [ForecastScore](FORECASTSCORE.md), not rounded squared inputs
to PairedLoss. The [binary audit](../examples/binary_forecast_audit.go) checks
identical Included and Paired masks, frozen prior, and zero-stress evidence.

### 8.1 Executable industrial pressure audit

The flat [causal_split_audit.go](../examples/causal_split_audit.go) uses real
`series.Validate`, two `walkforward.Split` calls and `pairedloss.ScoreRows`.
The engineered instrument has 26 readings in 30 scheduled one-minute slots,
with four explicit missing feature slots. The baseline is persistence; the
precommitted candidate is current pressure plus 2 kPa, predicting maximum
pressure through a protective shutdown or the fixed two-minute risk end.
No model is fitted or selected on these outcomes.

| Expected Test evidence | Value |
| --- | ---: |
| Scheduled | 10 |
| Issuable (both precommitted forecasts) | 7 |
| Admitted targets / paired | 4 / 4 |
| Candidate MAE | 1.25 kPa |
| Baseline MAE | 2.75 kPa |
| Gain | 1.50 kPa |
| PairedLoss Coverage | 1.0 (4/4) |
| Scheduled pair coverage | 0.4 (4/10) |

The final admitted pair at minute 26 has actual 114, model 112 and baseline
110 kPa: `|114-110| - |114-112| = 2`. The Test paired minutes are 18, 19, 21,
26, so the only contiguous two-minute block starts at 18. The scenario verifies
this witness before its PASS marker; it enumerates eligible blocks, not actual
bootstrap draws or a confidence interval.

```sh
go run ./examples/causal_split_audit.go
go run ./examples/verify.go -only causal_split -repeat -race
```

The source has a complete deterministic `// Output:` contract. These commands
require a matching module checkout, not the old v1.0.0 release or an unverified
Playground share link. The fixture is not field measurements or evidence of
production forecast skill.

## 9. Verification and limitations

The [external tests](../evaluation/walkforward/imp_split_test.go) and
[guard suite](../evaluation/walkforward/imp_guards_test.go) cover exact boundary
roles, all reason gates, same-time groups, signed extrema, hidden timestamps,
first-error precedence, deterministic cancellation and detached results. The
independent short-calendar oracle enumerates all risk ticks instead of copying
the endpoint comparison; the grid spans 210 valid windows and 1,760 row variants
per window. Additional regressions anchor two-phase reconciliation and the
regular-index bridge. The five GoDoc examples cover expanding model releases,
rolling cold-chain history, simultaneous market horizons, delayed incident
telemetry, and early-stop boundary bias.

```sh
gofmt -l evaluation/walkforward
go vet ./evaluation/walkforward
go test -count=1 ./evaluation/walkforward
go test -race ./evaluation/walkforward
go test -covermode=atomic -coverprofile=walkforward.cover ./evaluation/walkforward
go tool cover -func=walkforward.cover
go test -run='^$' -bench='^BenchmarkSplit' -benchmem ./evaluation/walkforward
golangci-lint run ./evaluation/walkforward
```

UES requires at least 92% statement coverage per algorithm package and each
instrumented production file. A file with no instrumented statements is N/A.
Coverage is not branch completeness, mathematical proof or release admission.
The [benchmarks](../evaluation/walkforward/bench_test.go) use 10,080 and
1,000,000 rows, groups of 1 or 12, 0% or 20% late labels, and a duplicate final
key; generation is outside the timer. Interpret `ns/row`, B/op and allocs/op
on the recorded Go version, hardware and concurrency settings. Do not assume a
universal speedup or exact allocator overhead from the 4-byte logical payload.

| Incorrect use | Correct interpretation |
| --- | --- |
| Admit by Issue or early LabelAt only | Require the predeclared risk end and final label within the same role cutoff. |
| Use the start of the next period for old labels | Embargo never extends previous maturity. |
| Use complete Admission in a decision model | Project Role and CanIssue only; keep target metadata and diagnostics retrospective. |
| Interpret `FeaturesAt=0` as absent | Consult FeaturesReady; true zero is valid. |
| Sort duplicate keys or silently drop outside invalid rows | Normalize and verify source identity explicitly in the adapter; Split rejects malformed input. |
| Fit scaling, model or calibration using Test targets | Freeze each artifact at its declared prior phase. |
| Infer IID observations, significance or confidence from an admitted mask | Register a dependent-data analysis and preserve block/fold identity. |
| Infer execution or profit from improved paired loss | Keep execution, costs, risk and model evidence separate. |
| Treat successful empty result as valid fitted model | Inspect error, then the independent admitted counts and model-specific minimum sample policy. |

For general chronological validation motivation, see [Hyndman and Athanasopoulos,
Time series cross-validation](https://otexts.com/fpp3/tscv.html). WalkForward
implements the stricter explicit risk/availability contract described here;
it does not implement all cross-validation or financial purging methods.
