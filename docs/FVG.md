<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  File: docs/FVG.md
  Package reference: github.com/lvlath/go/market/fvg
  Purpose: exact causal event detection, deterministic archival replay and research integration.
  Contract status: implemented batch API; fvg/doc.go and exported GoDoc define the contract.
  Scope: closed high/low bars, exact threshold decisions, detached events and caller-side outcomes.
  License: lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->
# FVG - causal three-bar fair value gaps

> Detect confirmed intervals without look-ahead, rounded-width false positives or future-fill suppression.

`fvg` identifies strict separation between the price ranges of the first and third
bars of a three-bar window. It preserves original endpoint values and the index
at which the pattern becomes observable. Use it to construct reproducible event
ledgers, partitioned historical features or hypotheses about subsequent crossings.
The package does not measure resting liquidity, infer institutional activity,
predict price movement or place orders. The chosen geometry is a research feature,
not a universal definition of every trading-platform imbalance indicator.

## Contents

1. [Domain and information set](#1-domain-and-information-set)
2. [Public API and ownership](#2-public-api-and-ownership)
3. [Mathematics and exact width decisions](#3-mathematics-and-exact-width-decisions)
4. [Algorithm, errors and cancellation](#4-algorithm-errors-and-cancellation)
5. [Executable usage](#5-executable-usage)
6. [Prefix invariance and distributed replay](#6-prefix-invariance-and-distributed-replay)
7. [Caller-side feature composition](#7-caller-side-feature-composition)
8. [External lifecycle and event-study design](#8-external-lifecycle-and-event-study-design)
9. [Complexity and verification](#9-complexity-and-verification)
10. [Pitfalls and references](#10-pitfalls-and-references)

## 1. Domain and information set

| Input                  | Admitted domain                                                             | Responsibility                                                                           |
|:-----------------------|:----------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------|
| `ctx`                  | Usable non-nil `context.Context`                                            | Caller controls cancellation/deadline; `context.Background()` for an uninterrupted scan. |
| `high`, `low`          | Non-nil, equal-length slices of finite binary64 values; `low[i] <= high[i]` | Same instrument, price units, index grid and finalized bar population.                   |
| `Options.MinimumWidth` | Finite, nonnegative binary64; inclusive absolute price threshold            | Caller chooses a policy before scanning. Both signs of zero mean no positive cutoff.     |

Signed prices, subnormal values, signed zero and point bars (`low == high`) are
legal. An empty **non-nil** pair is valid; nil slices are not. Every price and bar
is validated, including the middle bar and histories of length 0, 1 or 2.
There is no requirement that the middle candle be bullish/bearish, have a minimum
body, meet a volume condition or cover the interval. Open, close and volume are
not inputs. Touching endpoints never form a gap.

A caller must supply closed consecutive bars from an admitted source: retain
venue, instrument, timeframe, timezone, price adjustment/roll policy, data
revision, finality and actual availability time. Aggregate ticks upstream.
A finalized historical close timestamp is not evidence that the data was already
available to the decision process at that time. Keep an as-of ingestion watermark.
Do not delete missing rows or concatenate separate instruments/sessions to invent
adjacency. Split discontinuities into independent histories unless bridging is an
explicit research choice.

## 2. Public API and ownership

```go
// Public types and function signatures (declarations, not a standalone program).
type Options struct { MinimumWidth float64 }
type Direction uint8
const (
    Bullish Direction = iota + 1
    Bearish
)
type Gap struct {
    First, Middle, ConfirmedAt int
    Lower, Upper float64
    Direction Direction
}
type Result struct {
    Gaps []Gap
    BarCount int
    Options Options
}
func Detect(ctx context.Context, high, low []float64, opts Options) ([]Gap, error)
func DetectDefault(ctx context.Context, high, low []float64) ([]Gap, error)
func DetectWithMinimumWidth(ctx context.Context, high, low []float64, minimumWidth float64) ([]Gap, error)
func DetectBullish(ctx context.Context, high, low []float64, opts Options) ([]Gap, error)
func DetectBearish(ctx context.Context, high, low []float64, opts Options) ([]Gap, error)
func DetectResult(ctx context.Context, high, low []float64, opts Options) (*Result, error)
func (r *Result) IsNil() bool
func (r *Result) Clone() *Result
```

| Surface                           | Select when                                   | Exact relation to `Detect`                                                                                   |
|:----------------------------------|:----------------------------------------------|:-------------------------------------------------------------------------------------------------------------|
| `Detect`                          | Full event ledger with explicit policy        | Canonical validation and scan.                                                                               |
| `DetectDefault`                   | Every positive-width gap                      | `Detect(ctx, high, low, Options{})`.                                                                         |
| `DetectWithMinimumWidth`          | One caller-defined absolute cutoff            | Constructs only `Options{MinimumWidth: minimumWidth}`.                                                       |
| `DetectBullish` / `DetectBearish` | One directional screen                        | Stable projection of **all** validated events; the opposite direction cannot hide an invalid bar.            |
| `DetectResult`                    | Archive/report needs scan metadata            | Transfers the canonical slice, records `BarCount` and the supplied `Options` by value, then checks context.  |
| `(*Result).IsNil`                 | Optional/typed-nil result behind an interface | Pure pointer check, structurally implements `core.Nilable`; no production import of `core`.                  |
| `(*Result).Clone`                 | Independent mutable consumer                  | Copies metadata and event values; preserves original float bits and slice nilness; nil receiver returns nil. |

`Bullish = 1`, `Bearish = 2`; zero is not an emitted direction. The three indices
are zero-based relative to the provided slice. On a successful result, `Lower < Upper`,
`Middle = First+1`, `ConfirmedAt = First+2`, and confirmation order is strictly
increasing. No `Width`, `Fill`, readiness mask, timestamp or per-bar flag is published.
Overlapping zones at different indices are distinct events.

Every successful detection returns a non-nil slice (including `Result.Gaps`),
even if it contains no events. Every error returns a nil slice or nil `*Result`.
`BarCount` counts the entire validated slice, including its first two context bars;
it is neither a durable feed cursor nor a timestamp. `Options` does not record
external tick sizes, basis-point references or instrument identity. A zero-value
`Result` made by a caller is non-nil but does not prove a scan was performed.

Results are detached and mutable by their owner. Independent invocations may read
one immutable history concurrently. Do not mutate inputs during any call. A shallow
copy of `Result` aliases `Gaps`; `Clone` allocates an independent backing array of
exact length if `Gaps` is non-nil, including an empty slice with spare capacity.
It preserves a nil slice in caller-created results, does not repair invalid fields,
and is synchronous (no context parameter). Do not mutate its source concurrently.
Directional projection returns an exact-size detached proper subset, including
an empty selection; it may reuse the canonical slice if every event matches.
No package state, input reference or external I/O is retained.

## 3. Mathematics and exact width decisions

Let `H[i]` and `L[i]` denote the admitted high and low of bar `i`, and let `w`
be the represented `MinimumWidth`. For `i >= 2`:

![Bullish predicate](https://latex.codecogs.com/svg.image?L_i%3EH_%7Bi-2%7D%5C%3B%5Cland%5C%3BL_i-H_%7Bi-2%7D%5Cge%20w)

![Bearish predicate](https://latex.codecogs.com/svg.image?H_i%3CL_%7Bi-2%7D%5C%3B%5Cland%5C%3BL_%7Bi-2%7D-H_i%5Cge%20w)

| Direction | Strict geometry | Original interval | Confirmation |
|:----------|:----------------|:------------------|:-------------|
| Bullish   | `L[i] > H[i-2]` | `[H[i-2], L[i]]`  | `i`          |
| Bearish   | `H[i] < L[i-2]` | `[H[i], L[i-2]]`  | `i`          |

```text
Price        Bullish separation                 Bearish separation
  ^                        H[i]                 H[i-2]
  |                          |                    |
  | upper = L[i] ------------+                  --+---------- upper = L[i-2]
  |               gap                                gap
  | lower = H[i-2] --+                          ----------+-- lower = H[i]
  |                  |                                    |
  |                L[i-2]                                L[i]
  +----------------------------------------------------------------> time
                   first  third                  first  third
             (middle bar validated but omitted from both panels)
```

Both directions cannot occur at the same confirmation: simultaneous predicates
would imply `H[i-2] < L[i] <= H[i] < L[i-2] <= H[i-2]`, a contradiction.
Consequently no conflict resolution or post-sort is needed. A gap is not published
before the third bar closes, regardless of its provisional intrabar range.

### Exact represented-input comparison

The mathematical width `U-L` can be larger than `MaxFloat64` or differ from its
rounded subtraction by less than an ULP. FVG publishes endpoints rather than a
rounded width. Let `d = RN64(U-L)` with nearest-even binary64 rounding. Because
`w` itself is representable and rounding is monotone, `d > w` implies `U-L > w`
and `d < w` implies `U-L < w`. Positive infinity from subtraction is decisive:
all allowed thresholds are finite. This does not publish an infinite endpoint.

The only ambiguous case is finite `d == w`. Define `a=U`, `b=-L` (negation is exact),
then exchange them if `abs(a) < abs(b)`. Under round-to-nearest and gradual
underflow, magnitude-ordered FastTwoSum restores the exact residual:

![FastTwoSum residual](https://latex.codecogs.com/svg.image?z%3D%5Coperatorname%7BRN%7D_%7B64%7D%28d-a%29%2C%5Cquad%20e%3D%5Coperatorname%7BRN%7D_%7B64%7D%28b-z%29%2C%5Cquad%20a%2Bb%3Dd%2Be)

The identity `a+b = d+e` is exact in real arithmetic (not a new floating-point
addition to perform). The acceptance decision on the tie is exactly `e >= 0`.
Finite binary64 inputs lie on the least-subnormal lattice; the transformation
also works at the subnormal boundary with gradual underflow. Explicit `float64`
conversions in `width.go` fix the rounding points under Go's floating-point
rules. Do not execute the residual branch for an infinite rounded difference,
remove the magnitude ordering or replace the equality branch with `d >= w`.
No epsilon, rational heap allocation or overflow sentinel is needed for this predicate.

| Lower         | Upper        | Threshold                 | Decision and reason                                       |
|:--------------|:-------------|:--------------------------|:----------------------------------------------------------|
| `10`          | `12`         | `2`                       | Accept: exact equality.                                   |
| `10`          | `12`         | `math.Nextafter(2, +Inf)` | Reject: strictly below threshold.                         |
| `2^-54`       | `1`          | `1`                       | Reject: `d=1`, `e=-2^-54`.                                |
| `-2^-54`      | `1`          | `1`                       | Accept: `d=1`, `e=+2^-54`.                                |
| `-MaxFloat64` | `MaxFloat64` | `MaxFloat64`              | Accept: unrepresentable width, finite original endpoints. |
| `-10`         | `-2`         | `8`                       | Accept: negative quotes are valid.                        |
| `0`           | `2^-1074`    | `2^-1074`                 | Accept: minimum subnormal gap.                            |
| `10`          | `10`         | `0`                       | Reject: no strict separation.                             |

## 4. Algorithm, errors and cancellation

```text
Detect(ctx, H, L, options):
    check context presence and existing error
    validate finite nonnegative MinimumWidth
    validate equal lengths, then non-nil slices
    for each bar ascending: poll; validate finite H then finite L
    for each bar ascending: poll; validate L <= H
    check context
    events := non-nil empty slice
    for i = 2 .. n-1:                         # poll from i=2, every 1024 candidates
        first := i-2
        if L[i] > H[first]:
            if exactWidthAtLeast(H[first], L[i], w):
                append original bullish event (first, i-1, i)
        else if H[i] < L[first] and exactWidthAtLeast(H[i], L[first], w):
            append original bearish event (first, i-1, i)
    check context
    publish events
```

The separate price passes preserve global finiteness precedence; short inputs do
not bypass validation. With no newly observed cancellation, the order is:

| Priority | Classification (`errors.Is`) | Example                                                 |
|---------:|:-----------------------------|:--------------------------------------------------------|
|        1 | `ErrNilContext`              | `ctx == nil`                                            |
|        2 | `ctx.Err()`                  | Already canceled/deadline exceeded                      |
|        3 | `ErrInvalidOption`           | Negative, NaN or infinite minimum                       |
|        4 | `ErrShape`                   | `nil` high and length-one low; lengths differ           |
|        5 | `ErrNilInput`                | `nil` high and non-nil empty low; lengths match         |
|        6 | `ErrNonFinite`               | Any NaN or either infinity, including short/middle bars |
|        7 | `ErrBar`                     | Finite low strictly greater than high                   |

Within the finite-price category the earliest index wins, with high checked
before low. Within geometry the earliest invalid index wins. A later NaN outranks
an earlier finite reversed range. Indexed errors wrap sentinels; diagnostic strings
are not a protocol. Typed-nil custom contexts are not supported.

Each linear price-validation phase polls at index 0 and every 1024 bars. The scan
polls at `i=2` and every 1024 candidates. There is a check after validation and
before publication, even for empty results. Directional wrappers poll their own
compaction every 1024 events from index zero, copy a proper subset if necessary,
and poll again before returning. `DetectResult` adds a final check. Cancellation
observed at a poll returns `ctx.Err()` unchanged with a nil result, discarding all
unpublished work. Cancellation after the last poll may not be observed. Allocation
and copying are ordinary Go operations, not individually cancellable or recoverable
OOM operations. No partial-result API exists.

## 5. Executable usage

A complete minimal program shows the two boundaries, directional projection,
scan metadata and ownership. All prices are engineered for reproducibility.

<!-- executable: guide-basic -->
```go
package main

import (
    "context"
    "fmt"
    "slices"

    "github.com/lvlath/go/market/fvg"
)

func main() {
    ctx := context.Background()
    high := []float64{10, 13, 14, 13, 11, 9}
    low := []float64{8, 9, 12, 11, 9, 7}
    opts := fvg.Options{MinimumWidth: 2}
    result, err := fvg.DetectResult(ctx, high, low, opts)
    if err != nil {
        fmt.Println("error:", err)
        return
    }
    for _, gap := range result.Gaps {
        fmt.Printf("%d %d %d direction=%d zone=[%.0f,%.0f]\n",
            gap.First, gap.Middle, gap.ConfirmedAt, gap.Direction, gap.Lower, gap.Upper)
    }
    bearish, err := fvg.DetectBearish(ctx, high, low, opts)
    if err != nil {
        fmt.Println("error:", err)
        return
    }
    clone := result.Clone()
    fmt.Printf("bars=%d gaps=%d bearish=%d clone-equal=%t\n",
        result.BarCount, len(result.Gaps), len(bearish), slices.Equal(clone.Gaps, result.Gaps))
    // Mutate a copy only; the original archive remains unchanged.
    clone.Gaps[0].Lower = 0
    fmt.Printf("original-lower=%.0f clone-lower=%.0f\n", result.Gaps[0].Lower, clone.Gaps[0].Lower)
}
```

Expected output:

```text
0 1 2 direction=1 zone=[10,12]
3 4 5 direction=2 zone=[9,11]
bars=6 gaps=2 bearish=1 clone-equal=true
original-lower=10 clone-lower=0
```

The width filter is inclusive but does not admit a width of one at a threshold
of two: the candidate at index 4 is rejected. The two accepted events have
exact width two. Clone equality before mutation and the unchanged original
lower boundary after mutation illustrate detached ownership.

### Executable scenarios in the package

| Checked example                    | Operational use                                            | Evidence                                                                                                    |
|:-----------------------------------|:-----------------------------------------------------------|:------------------------------------------------------------------------------------------------------------|
| `ExampleDetect_openingDrive`       | NQ-like 5-minute session; 80 ticks at 0.25 points/tick     | At 15:05 UTC the seventh bar confirms `[20014,20040]`; no event before the close, one remains after replay. |
| `ExampleDetect_chunks`             | Parallel feature-store backfill; four five-bar core ranges | 15 events match the serial reference; confirmations 5 and 15 exercise real seams.                           |
| `ExampleDetect_crossAsset`         | 50 crypto-style markets; fixed pre-window 25 bps threshold | 10 markets with alerts, 30 bearish events; distinct quote scales.                                           |
| `ExampleDetectResult_signedSpread` | Engineered signed energy calendar spreads                  | 14 bars, four bullish/two bearish events; detached Result clone.                                            |
| `ExampleDetect_futureFill`         | Fixed three-bar outcome study                              | Historical event retained; full crossing, untested, touch-only and censored kept separate.                  |

Read [example_test.go](../fvg/example_test.go) for complete programs and checked
outputs. Run `go test ./fvg -run '^Example' -count=1` and
`go run ./examples/fvg` for a standalone versioned session archive and outcome audit.
The examples are deterministic engineered market-like data, not exchange-audited
historical observations or evidence of economic performance.

### Standalone session audit

```bash
go run ./examples/fvg
```

Expected output (40 ticks at 0.25 points per tick, horizon of three later bars):

```text
source=research-v1 market=NQ frame=5m engineered=true minimum=10.00
before-close=0 as-of-bars=7 as-of-events=1 archive-bars=12 archive-events=2 replay-identical=true
research-v1/NQ/5m/2026-11-24T15:05:00Z/1 first=4 middle=5 confirmed=6 zone=[20014.00,20040.00] outcome=touch-only
research-v1/NQ/5m/2026-11-24T15:30:00Z/2 first=9 middle=10 confirmed=11 zone=[20022.00,20032.00] outcome=censored
```

The first event is confirmed exactly at the second chunk's first core bar.
The program checks equality of the earlier event subset and of serial/chunked
replay before emitting records. The two events have different observation
coverage: the first has a full three-bar future window with a touch but no
full crossing, and the final event is censored. Outcome labels are application
fields, not `fvg.Gap` fields; the source event is retained unchanged. These
fixtures use positive integer-valued prices, so Go value equality suffices for
the demonstration; the package's regression suite also tests endpoint bits,
including signed zero.

## 6. Prefix invariance and distributed replay

For successful scans of a valid prefix `X` and valid extension `X || Y` with the
same options and unchanged original values:

![Prefix law](https://latex.codecogs.com/svg.image?D%28X%5CVert%20Y%2Cw%29%5Cvert_%7B%5Cmathrm%7BConfirmedAt%7D%3C%7CX%7C%7D%3DD%28X%2Cw%29)

The candidate at `i` depends only on the first/third bar endpoints (the middle
bar must be valid), so appending new bars cannot change the earlier predicate or
boundary bits. Validation of a future invalid row may cause the extended batch to
fail instead of publishing events. The guarantee does not cover revised history,
changed threshold or chronology. `Result.BarCount` naturally changes with an
extension; the prefix law concerns events, not equality of whole Result metadata.

For a chunk whose core range is `[s,e)`, use `base=max(0,s-2)`. Scan
`H[base:e], L[base:e]` with the same policy and immutable source version. Add
`base` to First, Middle and ConfirmedAt, retain only confirmations in `[s,e)`,
and concatenate successful chunks in core order. Two preceding bars are sufficient
and necessary in general for the first two confirmations in a noninitial chunk.

```text
Global index:        0 1 2 3 4 5 6 7 8 9
Core A [0,5):        C C C C C
Core B [5,10):             p p C C C C C
                              ^ confirmation 5 uses first 3, middle 4
C = owned core, p = preceding context
```

The consumer, not FVG, owns worker limits, synchronization, global chronology,
error aggregation and atomic publication. Reject the complete distributed job if
any worker fails; per-chunk error order cannot promise global category precedence.
If exact serial error precedence is part of an application protocol, validate
all history with equivalent category ordering before dispatch. Do not publish
completion-order results or simply concatenate locally indexed events.
For `c` disjoint nonempty core chunks, at most `n+2c` bars are scanned across all
workers; total detection work is O(n+c+g) including merge, and result/merge storage
is O(g+c) excluding inputs and worker infrastructure. Repeated full-prefix scans
at every bar are quadratic in total bars; bounded chunk replay is a different
caller-side operation, not a built-in `Stream` or `Snapshot`.

A corrected price row `k` can change candidate geometry at `i=k` and `i=k+2`
when those indices exist; its role as middle at `i=k+1` has no predicate effect
for still-valid bars. Revalidate the affected source and windows; a changed grid,
bar insertion/deletion, threshold or data-finality policy requires rebuilding the
relevant versioned history. Keep a versioned event key including venue/instrument,
timeframe, direction, confirmation time and policy identity (if multiple cutoffs
are archived). Do not rewrite an earlier as-of research record using later corrections.

## 7. Caller-side feature composition

```mermaid
flowchart LR
    A[Versioned admitted closed bars] --> B[Caller: continuity and units]
    B --> C[fvg.DetectResult]
    B --> D[ATR or prior Donchian / session levels]
    C --> E[Caller: as-of join at ConfirmedAt]
    D --> E
    E --> F[Immutable event ledger]
    F --> G[Separate later outcome labeling]
```

Arrows depict application data flow, **not** Go imports. FVG has no production
cross-package dependencies. A `series` validation result can help inspect cadence,
but masks and missing slots must be resolved into continuous histories upstream.
Join an earlier ready `atr` value or prior `donchian`/`sessionlevels` boundary
only with an explicitly justified information set. A current-bar feature may be
usable after the same close, not before it. Use aligned `cvd`/`volumeprofile` or
`vwap` observations as independent features only after admitting their respective
source coverage, classification, reset and units; FVG alone does not measure volume.

### Width policies across instruments

`MinimumWidth` is one absolute threshold per call. Convert exchange tick count
`t` using a positive tick size `q`, or basis points `b` using a positive finite
reference price `P_ref` available before the window:

![Threshold conversion](https://latex.codecogs.com/svg.image?w_%7B%5Cmathrm%7Btick%7D%7D%3Dtq%2C%5Cquad%20w_%7B%5Cmathrm%7Bbps%7D%7D%3DP_%7B%5Cmathrm%7Bref%7D%7D%5Cfrac%7Bb%7D%7B10000%7D)

E.g. 80 ticks at 0.25 = 20 price points; 25 bps of a pre-window 95,000 quote
is 237.5 quote units. Check conversion finiteness and domain before calling.
The exact comparison applies to the **supplied binary64** threshold, not to an
unrounded decimal or rational upstream policy. If a tick-grid/decimal boundary
requires exact exchange-unit semantics, establish that representation and
conversion policy outside FVG. Do not assume a percent-of-price policy is valid
for signed/near-zero spreads. A time-varying ATR-normalized cutoff is not an option;
for a separate causal per-event policy, admit the preknown threshold externally
and use an exact comparison of original endpoints, not a rounded-width shortcut.

## 8. External lifecycle and event-study design

A detector produces appearance events; the application can maintain a separate
state ledger, never modifying the original events. One possible observed-crossing
policy on bars **strictly after** confirmation is:

| Direction | Touch              | Full crossing      |
|:----------|:-------------------|:-------------------|
| Bullish   | `low[j] <= Upper`  | `low[j] <= Lower`  |
| Bearish   | `high[j] >= Lower` | `high[j] >= Upper` |

```text
confirmed appearance -> Open -> Touched -> Full crossing / Expired
                          +--------------> Full crossing / Expired
```

These are possible application states, not implemented FVG fields or methods.
A single later bar can cross the whole zone; a separate touch event need not occur
first. Predefine expiry and ordering (for instance, observed full crossing before
expiry at the same close). A price jump may cross the entire zone without an
execution at either boundary. OHLC cannot resolve intrabar ordering or guarantee
queue position, fill, or tradable price. Preserve observation age, timestamps,
window length and source completeness; distinguish right-censored records from
unresolved outcomes. In a complete-window study, incomplete horizons are marked
censored even if a partial path is visible; in a time-to-first-crossing study,
retain already observed crossings and censor only unresolved records. State the
chosen estimand before examining future data. The checked `futureFill` example
uses the former complete-window convention.

Use chronological train/validation/holdout splits and a policy fixed at the event
information cutoff. Retain noncrossing and overlapping events; account for dependent
observations and overlapping horizons in inference. Purge train labels whose future
windows extend into the evaluation split; report horizon coverage, costs, slippage,
market regime, source revisions and uncertainty. Do not infer profitability or
institutional causation from the presence or later crossing of a zone.

## 9. Complexity and verification

Let `n` be admitted bars, `g` all canonical events, `k` the number selected by a
directional wrapper. At most `max(0,n-2)` events are possible.

| Operation                                     | Time             | Additional storage                                   |
|:----------------------------------------------|:-----------------|:-----------------------------------------------------|
| Validation                                    | O(n), two passes | O(1) on success                                      |
| Exact width decision                          | O(1)             | O(1), no variable-precision heap allocation          |
| `Detect`, default and absolute-width wrappers | O(n) amortized   | O(g+1) output including growth, O(1) other workspace |
| `DetectResult`                                | O(n)             | Canonical output plus O(1) metadata                  |
| Directional projection                        | O(n+g)           | O(g+1) transient, proper subset O(k+1) detached      |
| `IsNil`                                       | O(1)             | O(1)                                                 |
| `Clone`                                       | O(g+1)           | O(g+1) for stored events and metadata                |

No n-sized event reservation is made for an empty scan. Dense output can incur
repeated backing-array allocations and copies; `B/op` counts allocation traffic,
not peak live memory. A directional projection is not an O(k) transient detector.
Neither complexity nor periodic polling establishes a hard real-time or OOM guarantee.

Tests use external `package fvg_test`, procedural fixtures and an independent
`math/big.Rat.SetFloat64` oracle over exact represented endpoints; the oracle does
not duplicate FastTwoSum. Golden, signed-zero, overflow, neighboring-threshold,
short-history, global precedence, cancellation, wrapper, clone, concurrent ownership,
prefix and chunking regressions protect the documented contract. Use a fresh
instrumented profile; the quality target is at least 92% overall and per executable
production file (noninstrumented files are N/A). Statement coverage is not an
exhaustive proof. No test-only production exports, reflection, embedded fixtures,
unsafe shortcuts or ordinary-input panic are needed.

```bash
gofmt -l fvg examples/fvg
go test ./fvg -count=1
go test -race ./fvg
go test ./fvg -coverprofile=fvg.coverage.out
go tool cover -func=fvg.coverage.out
go test ./fvg -run '^Example' -count=1
go run ./examples/fvg
go test ./fvg -run '^$' -fuzz '^FuzzDetect$' -fuzztime=30s
go test ./fvg -run '^$' -fuzz '^FuzzDetectRanges$' -fuzztime=30s
go test ./fvg -run '^$' -bench . -benchmem -benchtime=500ms -count=5
go test ./...
go test -race ./...
go vet ./...
golangci-lint run
govulncheck ./...
```

Benchmark regimes include 1,000 / 100,000 / 1,000,000 bars with no events, dense
events and boundary comparisons, plus canonical/result/directional facades.
Check fixture shape before timing and report Go version, OS/architecture, CPU,
regime, allocations and repetitions. Use actual CI and coverage output for release
claims, not an earlier report or this guide.

## 10. Pitfalls and references

| Failure mode                                                                  | Correct consumer behavior                                                            |
|:------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| Backdating to First or Middle                                                 | Attach release to the third closed bar and actual availability.                      |
| Removing filled zones                                                         | Keep event ledger; classify later outcomes separately.                               |
| Testing rounded width or epsilon                                              | Use canonical exact acceptance; finite boundaries may span an unrepresentable width. |
| Treating nil as an empty success                                              | Check `err`; non-nil empty result means successful admitted scan.                    |
| Requiring middle candle impulse                                               | Explicit separate research feature; no such filter in FVG.                           |
| Chunks without context or local-index merge                                   | Two preceding bars, translate all indices, core-owned confirmations, ordered merge.  |
| Mixing direction with trade recommendation                                    | Direction is geometry only; no order, fill or return prediction.                     |
| Comparing a positive bps threshold to signed price without a reference policy | Convert units using a known valid reference or use an explicit absolute threshold.   |

Further reading:

- [Package charter](../fvg/doc.go), [public API](../fvg/api.go), [types](../fvg/types.go), [numeric comparator](../fvg/width.go).
- [Tutorial: FVG foundations](TUTORIAL.md#11aj-fvg-foundations-causal-events-and-exact-width), [FVG FAQ](FAQ_%26_TIPS.md#13ai-fvg-faq-confirmation-width-and-replay), [engineering standard](lvlath_UES.md).
- [Go floating-point operators](https://go.dev/ref/spec#Floating-point_operators): explicit rounding conversions and fused-operation rules.
- [TradingView: repainting](https://www.tradingview.com/pine-script-docs/concepts/repainting/): distinction between historical and realtime information sets; not the normative definition of this package's geometry.
