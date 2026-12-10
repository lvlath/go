<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/CANDLESHAPE.md
  Package reference: github.com/lvlath/go/market/candleshape
  Purpose: closed-bar morphology, correct rounding, integration and verification.
  Contract status: numerical version 1; source and public GoDoc define the API.
  Scope: scalar and masked row/column batches, detached results and causal use.
  License: lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->
# CandleShape - correctly rounded closed OHLC morphology

[Package charter](../candleshape/doc.go) · [API](../candleshape/api.go) · [Go reference](https://pkg.go.dev/github.com/lvlath/go/market/candleshape) · [Tutorial](TUTORIAL.md#candleshape-foundations) · [FAQ](FAQ_%26_TIPS.md#candleshape-faq) · [Executable examples](../candleshape/example_test.go) · [Standalone audit](../examples/market_structure_surveillance.go)

## Table of contents

- [1. What and why](#1-what-and-why)
- [2. API, states and ownership](#2-api-states-and-ownership)
- [3. Mathematics and numerical policy](#3-mathematics-and-numerical-policy)
- [4. Admission, errors and algorithm](#4-admission-errors-and-algorithm)
- [5. Practical workflows and executable examples](#5-practical-workflows-and-executable-examples)
- [6. Causal composition and evaluation](#6-causal-composition-and-evaluation)
- [7. Chunking, revisions and concurrency](#7-chunking-revisions-and-concurrency)
- [8. Complexity, allocations and verification](#8-complexity-allocations-and-verification)
- [9. Pitfalls and selection checklist](#9-pitfalls-and-selection-checklist)

<a id="what-and-why"></a>
## 1. What and why

A price level is not a shape. A USD 10 range can contain a full directional
body, a long lower shadow, or equal opening and closing prices. CandleShape
extracts a dimensionless vector `(Body, Upper, Lower)` and an independent
movement direction from **one completed observation**. Each proportion is the
correctly rounded binary64 value of an exact ratio. This lets a feature store
compare geometric measurements across instruments without dividing endpoints
by a large nominal price or inventing a tolerance for a flat candle.

Useful workflows include closed-bar surveillance, candidate screening before
pattern retrieval, feature-store revision audits and consistent representations
of signed spreads, spot and futures prices. A shape is not a named pattern,
trend, reversal probability, recommendation, execution or calibrated signal.
The caller supplies the source, instrument, price units, original index,
observation/availability times and completion policy. No ticks, calendar,
volume, previous close, resampling or history are used. A nonlinear quote
conversion (such as taking a reciprocal) is not morphology-invariant; an
inverse contract's payoff is not its quoted OHLC geometry. Linear USD-M and
coin-margined inverse products are separate conventions.

| Need | Owning package or application |
| --- | --- |
| One finalized bar's body, shadows and direction | `candleshape` |
| Gap-aware range relative to previous close | [`atr`](ATR.md) |
| Observed prior-window extremes | [`donchian`](DONCHIAN.md) |
| Confirmed local extremum and its confirmation index | [`pivots`](pivots.md) |
| Later strict neckline crossing of consecutive pivots | [`doubleturn`](DOUBLETURN.md) |
| Alignment of complete feature sequences | [`dtw`](DTW.md), with caller-defined representation and cost |
| Actual trade direction, quantity or volume at price | [`cvd`](CVD.md), [`volumeprofile`](VOLUMEPROFILE.md), admitted execution tape |
| Predictive significance, execution and PnL | Caller-owned experiment and execution ledger |

<a id="api-and-ownership"></a>
## 2. API, states and ownership

### 2.1 Public types and entry points

```go
// Public surface (signatures, not a replacement implementation).
type Bar struct { Open, High, Low, Close float64 }
type Shape struct {
    Body, Upper, Lower float64
    Direction int8
    Valid, Defined bool
}
type Result struct { Shapes []Shape }

const (
    DirectionDown int8 = -1
    DirectionUnchanged int8 = 0
    DirectionUp int8 = 1
)

func Describe(b Bar) (Shape, error)
func DescribeOHLC(open, high, low, closePrice float64) (Shape, error)
func Series(ctx context.Context, bars []Bar, valid []bool) ([]Shape, error)
func SeriesOHLC(ctx context.Context, open, high, low, closePrices []float64, valid []bool) ([]Shape, error)
func Analyze(ctx context.Context, bars []Bar, valid []bool) (*Result, error)
func AnalyzeOHLC(ctx context.Context, open, high, low, closePrices []float64, valid []bool) (*Result, error)

func (r *Result) IsNil() bool
func (r *Result) Len() int
func (r *Result) At(index int) (Shape, error)
func (r *Result) Clone() *Result
```

| Facade | Input | Output and selection |
| --- | --- | --- |
| `Describe` | Value-copy `Bar` | One `Shape`; natural closed-bar callback |
| `DescribeOHLC` | Four scalar prices, in OHLC order | Same shape; avoids constructing a literal at the call site |
| `Series` | `[]Bar`, optional mask | Detached, index-aligned `[]Shape`; direct batch slice |
| `SeriesOHLC` | Four aligned price columns, optional mask | Same slice; no transposition to `[]Bar` |
| `Analyze` | `[]Bar`, optional mask | `*Result` owns the slice returned by `Series` |
| `AnalyzeOHLC` | Aligned price columns, optional mask | `*Result` owns the slice returned by `SeriesOHLC` |

All facades use the same scalar computation. There are no options, approximate
modes or threshold defaults. A caller may compare a published ratio with its
own registered threshold but this is not an exact-rational threshold comparison.
A result from `Describe` is valid on success; it is not always defined.

### 2.2 Shape fields and readiness

| Field | Meaning on a measurable observation |
| --- | --- |
| `Body` | Rounded absolute Open-to-Close length divided by the full range |
| `Upper` | Rounded distance from the larger body endpoint to High divided by the range |
| `Lower` | Rounded distance from Low to the smaller body endpoint divided by the range |
| `Direction` | `DirectionDown`, `DirectionUnchanged`, or `DirectionUp`, determined before division |
| `Valid` | The observation was admitted, not proof of external source completeness |
| `Defined` | Exact range is positive; the proportions are measurable |

| Observation | Valid | Defined | Numeric fields | Meaning for a consumer |
| --- | --- | --- | --- | --- |
| Masked | false | false | +0, direction 0 | No admitted observation; exclude from morphology |
| Flat, all prices equal | true | false | +0, direction 0 | Present but no denominator; count separately |
| Positive range | true | true | Three ratios in [0,1], direction -1/0/+1 | Eligible for a morphology rule |

A positive-range unchanged-close bar is measurable; a flat bar is not. A
rounded zero body need not mean equal endpoints: check `Direction`. A nil
mask admits every row; every non-nil mask must match the length exactly, even
when its length is zero. No masked OHLC payload is read. Every input index
has a result slot. No warm-up or preceding bar is required.

### 2.3 Result and ownership

`*Result` structurally satisfies `core.Nilable` without a production import of
`core`. `IsNil` reports pointer nilness only. `Len` counts slots, not measurable
observations. `At` checks the receiver before checking the zero-based index;
it copies a `Shape`, including the flags. `Clone` copies the current stored
values and preserves nil versus non-nil empty slices. Neither helper validates
caller edits or reconstructs original prices.

| Receiver / slot | `IsNil()` | `Len()` | `At(0)` | `Clone()` |
| --- | --- | --- | --- | --- |
| `(*Result)(nil)` | true | 0 | `Shape{}, ErrNilResult` | nil |
| `&Result{}` | false | 0 | `Shape{}, ErrIndex` | non-nil, nil Shapes |
| Successful empty batch | false | 0 | `Shape{}, ErrIndex` | non-nil, non-nil empty Shapes |
| Masked first slot | false | n | `Shape{}, nil` | detached rows |
| Flat first slot | false | n | `Shape{Valid:true}, nil` | detached rows |
| Measurable first slot | false | n | value copy, nil | detached rows |

Input slices are borrowed read-only for the duration of the call; read-only
column aliases are allowed. Output does not alias inputs or another call's
output. Analyze transfers ownership of one computed slice rather than copying
it. A shallow struct copy aliases the `Shapes` backing array; use `Clone` for
an independently mutable artifact. Do not mutate the source during reads or
cloning. See [the type definitions](../candleshape/types.go) for details.

<a id="mathematics-and-numerical-policy"></a>
## 3. Mathematics and numerical policy

### 3.1 Geometry and independent rounding

Let O, H, L, C be the represented finite binary64 prices, all in the same unit.
Put A=min(O,C), B=max(O,C). The inequalities are checked directly, not via a
potentially overflowing subtraction.

$$
L\le A\le B\le H,\qquad R=H-L.
$$

![Geometry domain](https://latex.codecogs.com/svg.image?L%5Cle%20A%5Cle%20B%5Cle%20H)

For a positive exact R, define the unrounded numerators and the published fields:

$$
N_B=B-A,\qquad N_U=H-B,\qquad N_L=A-L.
$$

$$
\mathrm{Body}=\mathrm{RN}_{64}\left(\frac{N_B}{R}\right),\qquad
\mathrm{Upper}=\mathrm{RN}_{64}\left(\frac{N_U}{R}\right),\qquad
\mathrm{Lower}=\mathrm{RN}_{64}\left(\frac{N_L}{R}\right).
$$

![Body](https://latex.codecogs.com/svg.image?%5Cmathrm%7BBody%7D%3D%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7BB-A%7D%7BH-L%7D%5Cright%29)
![Upper](https://latex.codecogs.com/svg.image?%5Cmathrm%7BUpper%7D%3D%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7BH-B%7D%7BH-L%7D%5Cright%29)
![Lower](https://latex.codecogs.com/svg.image?%5Cmathrm%7BLower%7D%3D%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7BA-L%7D%7BH-L%7D%5Cright%29)

RN64 means rounding the **exact represented-input ratio**, once, to nearest
binary64, ties to even. It does not mean dividing two already rounded
subtractions. All numerators are nonnegative and sum exactly to R, so each
exact fraction is in [0,1] and their sum is one. Since the largest spacing in
[0,1] below one is 2^-53, each rounding error is at most 2^-54 in absolute
value. The exact sum of the three published fields can therefore differ from
one by at most 3*2^-54; summing those fields in binary64 adds further rounding.
Do not renormalize or derive the last fraction by subtraction from one.

$$
\mathrm{Direction}=\begin{cases}+1 & C>O\\0 & C=O\\-1 & C<O.\end{cases}
$$

Direction is a comparison, not a floating-point subtraction or the sign of
Body. Zero ratios, including those produced by underflow, are positive zero.
If H=L, geometry forces all endpoints equal; no division occurs.

```text
   Price     Up bar         Down bar        Measurable doji
      H        ┬                ┬                 ┬
               │ Upper          │                 │
      B       ┌┴┐ C            ┌┴┐ O              │
              │ │ Body         │ │              ──┼── O=C
      A       └┬┘ O            └┬┘ C              │
               │ Lower          │                 │
      L        ┴                ┴                 ┴
           Direction +1     Direction -1      Direction 0
```

For exactly representable affine transformations x'=s*x+t with s>0,
all three ratios and direction are invariant because each length scales by s.
The implementation guarantees the geometry of the supplied binary64 prices;
rounding or losing a tick during a prior transformation can change that
geometry. Swapping Open and Close keeps the fractions and reverses direction;
reflecting all prices about zero (and exchanging High/Low) also swaps shadows.

### 3.2 Certified direct arithmetic

For a nonnegative difference `hi-lo`, exchange and negate operands when
necessary to ensure `abs(hi)>=abs(lo)`. With round-to-nearest and gradual
underflow, the FastTwoSum error-free transformation yields an exact residual
`(-lo)-(d-hi)` for finite `d=hi-lo`. The difference is certified exactly
representable if `d-hi == -lo`; equal endpoints directly return +0. All four
differences must be certified before the direct division path is used. Close
same-sign prices may have exact differences by Sterbenz's lemma, even when
their absolute levels are huge. Finiteness alone is insufficient: an inexact
but finite subtraction can move the rounded quotient across a midpoint.

### 3.3 Fixed-width exact fallback and proof of capacity

Let u=2^-1074. Every finite binary64 price is an integer multiple of u.
For a normal value, decode the 53-bit significand (including the hidden bit)
and shift it by the raw exponent minus one in units of u. Subnormal values
have shift zero and no hidden bit. Signs are handled by integer magnitude
addition or subtraction. In these units the largest finite magnitude is

$$
I_M=(2^{53}-1)2^{2045},\qquad I_R\le 2 I_M<2^{2099}.
$$

![Maximum range in integer units](https://latex.codecogs.com/svg.image?I_R%5Cle%202%282%5E%7B53%7D-1%292%5E%7B2045%7D%3C2%5E%7B2099%7D)

An exact range therefore requires at most 2099 bits. During binary division
the aligned numerator is below twice the denominator and the doubled
remainder is also below twice it. These values need at most 2100 bits.
The 33-word unsigned representation has 2112 bits of capacity. No large
floating-point difference or dynamically sized rational is needed. The common
unit u cancels in the ratio of the exact integer numerator N and denominator D.

For nonzero N, choose k so that `D <= N*2^k < 2*D` and the ratio is in
[2^-k,2^(1-k)). Extract at most 52 fractional bits after the leading one.
For a normal ratio retain 52; for a subnormal with k>1022 retain `1074-k`
when k<=1074. When k=1075 compare the midpoint directly; equality goes to
positive zero and strictly above it rounds to u. A smaller ratio rounds to
zero. The leading-bit alignment avoids unbounded shifts or long loops over
all exponent positions.

If the truncated scaled quotient is q and the exact remainder is r, with
0<=r<D, the rounding decision is

$$
q_{\mathrm{RN}}=q+\begin{cases}
1 & 2r>D\ \text{or }(2r=D\ \text{and }q\text{ odd})\\
0 & \text{otherwise}.
\end{cases}
$$

The rounded integer is at most 2^53 and converts exactly to binary64.
`math.Ldexp` places it directly on the chosen final grid, including a carry
into the next binade or the minimum normal. No second lossy rounding is
introduced. See [scale.go](../candleshape/scale.go) for the limb invariants and
exact midpoint checks. The exact path implements the same contract as the
certified path, not a caller-selectable precision mode.

### 3.4 Reference cases

M=MaxFloat64, u=SmallestNonzeroFloat64. RN denotes nearest-even rounding.

| Input `(O,H,L,C)` | Body | Upper | Lower | Direction | Flags `(Valid,Defined)` |
| --- | ---: | ---: | ---: | ---: | --- |
| 10,15,5,12 | .2 | .3 | .5 | +1 | true,true |
| 12,15,5,10 | .2 | .3 | .5 | -1 | true,true |
| 10,15,5,10 | 0 | .5 | .5 | 0 | true,true |
| 7,7,7,7 | 0 | 0 | 0 | 0 | true,false |
| 0,M,-M,M | .5 | 0 | .5 | +1 | true,true |
| u,3u,0,2u | RN(1/3) | RN(1/3) | RN(1/3) | +1 | true,true |
| 0,M,-M,u | 0 | .5 | .5 | +1 | true,true |
| u,M,-M,0 | 0 | .5 | .5 | -1 | true,true |
| b,b+8,b-2,b+2; b=10^16 | .2 | .6 | .2 | +1 | true,true |

Opposite extremes have exact range 2M, which is not finite binary64, yet their
fractions are representable. For the vanishing body, the dimensionless ratio u/(2M) lies below the
binary64 midpoint 2^-1075, but C>O still determines positive direction. At 10^16,
a two-unit price increment is representable: the body is 2/10, not zero.

<a id="algorithm-and-failure-protocol"></a>
## 4. Admission, errors and algorithm

```text
Describe(bar):
  check all four prices finite; otherwise Shape{}, ErrValue
  check inclusive geometry; otherwise Shape{}, ErrOHLC
  return describeValidated(bar)

Series or SeriesOHLC:
  check nil context, then ctx.Err(), then non-nil mask length
  for columns: require every column length == len(open)
               and len(open) <= math.MaxInt/32
  allocate zero-initialized detached Shape slice of length n
  for i in ascending input order:
    poll context before positive multiples of 256
    if mask exists and mask[i] is false: continue without reading prices
    read only the current bar; check finiteness, then geometry
    if invalid: return nil and index-wrapped sentinel
    out[i] = describeValidated(bar)
  check ctx.Err() again, including empty input
  return complete non-nil slice

describeValidated(bar):
  mark Valid=true
  if High == Low: return flat Shape (Defined=false)
  mark Defined=true
  compare Open/Close and set Direction; order body endpoints
  certify all four nonnegative differences
  if all exact: divide each numerator by the exact range
  else: decode exact integer differences; round each ratio independently
  return Shape

Analyze or AnalyzeOHLC:
  call corresponding slice facade; if error return nil, error
  transfer detached slice into Result (no second row buffer)
```

| Stage / precedence | Error | Publication |
| --- | --- | --- |
| Nil context interface | `ErrInput` | nil |
| Context already canceled or expired | `ctx.Err()` | nil |
| Non-nil mask length mismatch | `ErrShape` | nil |
| Column length mismatch or output bound | `ErrShape` (dimension diagnostic) | nil |
| Scan checkpoint detects cancellation | `ctx.Err()` | nil |
| First admitted invalid row, nonfinite component | `ErrValue` (indexed) | nil |
| First admitted invalid row, finite inverted/inconsistent OHLC | `ErrOHLC` (indexed) | nil |
| Final publication checkpoint detects cancellation | `ctx.Err()` | nil |
| `Result.At` nil receiver | `ErrNilResult` | `Shape{}` |
| `Result.At` outside current slice | `ErrIndex` | `Shape{}` |

Scalar calls return `Shape{}` on failure and check ErrValue before ErrOHLC.
For batches, precedence is phase-local: the first rejected **present** row
wins, even if a later row has a nonfinite value. A cancellation observed at a
checkpoint wins before that row is read; cancellation not yet observed does
not retroactively replace an earlier row error. Use `errors.Is` even for
wrapped dimension and row errors. A valid empty call still checks admission
and final cancellation, and returns a non-nil empty slice (or non-nil Result).
Arbitrary typed-nil contexts are unsupported; supply a functioning
`context.Context`. No `ErrOverflow` is needed for valid finite geometry;
allocation exhaustion is not a recoverable numerical error. Cancellation
polls bound logical work, not wall-clock response time.

<a id="practical-example"></a>
## 5. Practical workflows and executable examples

### 5.1 Scalar close callback: geometry-only candidate

<!-- executable: candleshape-scalar -->
```go
package main

import (
	"fmt"
	"os"

	"github.com/lvlath/go/market/candleshape"
)

func main() {
	// Engineered BTC-like quote, already closed and admitted by the caller.
	const minLower, maxBody = 0.60, 0.25
	s, err := candleshape.DescribeOHLC(67120, 67200, 66500, 67160)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Test published rounded proportions only after successful admission.
	candidate := s.Valid && s.Defined && s.Lower >= minLower && s.Body <= maxBody
	fmt.Printf("body=%.3f upper=%.3f lower=%.3f direction=%+d\n", s.Body, s.Upper, s.Lower, s.Direction)
	fmt.Printf("geometry candidate=%t\n", candidate)
}
```

```text
body=0.057 upper=0.057 lower=0.886 direction=+1
geometry candidate=true
```

This lower-shadow rule is caller-owned. A hammer may also require preceding
trend, body placement, upper-shadow limits or a later confirming bar. No
institutional activity or reversal is established by OHLC geometry alone.

### 5.2 Column store, gaps and detached revisions

The following small standalone program exercises the column facade and result
queries. The larger [Tutorial](TUTORIAL.md#candleshape-foundations) demonstrates
cohort accounting on a complete 12-slot replay. Here the four rows are a
focused law demonstration, not live quotations.

<!-- executable: candleshape-columns -->
```go
package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/market/candleshape"
)

func run() error {
	// One original time grid: measured, missing, flat, signed spread.
	open := []float64{10, math.NaN(), 7, -30}
	high := []float64{15, math.Inf(1), 7, 0}
	low := []float64{5, 100, 7, -150}
	closePrice := []float64{12, math.NaN(), 7, -15}
	mask := []bool{true, false, true, true}
	ctx := context.Background()
	result, err := candleshape.AnalyzeOHLC(ctx, open, high, low, closePrice, mask)
	if err != nil {
		return err
	}
	// At copies a row; a missing slot is successful, not an index error.
	for i := 0; i < result.Len(); i++ {
		s, err := result.At(i)
		if err != nil {
			return err
		}
		fmt.Printf("slot=%d valid=%t defined=%t body=%.2f lower=%.2f\n", i, s.Valid, s.Defined, s.Body, s.Lower)
	}
	// Correct the final source row in a separate artifact, keeping the original.
	revision := result.Clone()
	closePrice[3] = -20
	suffix, err := candleshape.SeriesOHLC(ctx, open[3:], high[3:], low[3:], closePrice[3:], mask[3:])
	if err != nil {
		return err
	}
	copy(revision.Shapes[3:], suffix)
	_, indexErr := revision.At(revision.Len())
	if !errors.Is(indexErr, candleshape.ErrIndex) {
		return fmt.Errorf("unexpected index classification: %v", indexErr)
	}
	fmt.Printf("original-body=%.2f corrected-body=%.2f index-error=true\n", result.Shapes[3].Body, revision.Shapes[3].Body)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
```

```text
slot=0 valid=true defined=true body=0.20 lower=0.50
slot=1 valid=false defined=false body=0.00 lower=0.00
slot=2 valid=true defined=false body=0.00 lower=0.00
slot=3 valid=true defined=true body=0.10 lower=0.80
original-body=0.10 corrected-body=0.07 index-error=true
```

For large aligned OHLC columns, use `SeriesOHLC` when a slice is sufficient
or `AnalyzeOHLC` when the result helpers are useful. No additional `[]Bar`
materialization is necessary. The signed spread is deliberately not a return
series; do not compare its PnL to a spot instrument's using these ratios.

### 5.3 Package example suite and standalone audit

The six examples in [example_test.go](../candleshape/example_test.go) are
executed by Go's example runner; all fixtures are engineered, offline and
reproducible rather than exchange-audited historical records.

| GoDoc example | Operational scenario | Expected evidence |
| --- | --- | --- |
| `ExampleDescribe` | 12 closed BTC-like price slots, geometry surveillance | 11 measurable, 5 review candidates |
| `ExampleSeries_marketFeedGaps` | Reject invalid present feed row, repair/replay, retain gaps | 12 slots, 10 present, 2 missing, 1 flat, 9 measurable; 83.33% presence and 75% morphology coverage |
| `ExampleSeries_instrumentUnits` | Spot, USD-M, inverse quote and signed spread | Four groups of three: first proportions .10/.10/.80; one candidate, one expansion, one unchanged-close per group |
| `ExampleSeries_cohort` | 16-slot causal next-close scoring on matched events | 14 eligible, 7 candidates, 5 matured, 1 label gap, 1 pending; paired MAE 3.00 versus 3.00 |
| `ExampleDescribe_extremeRange` | Opposite extrema, signed underflow, adjacent large prices, subnormals | Finite fractions, direction preserved without false overflow |
| `ExampleAnalyzeOHLC_featureStoreRevision` | Signed energy quotes, revision of four-row suffix | Row 8 body .533 -> .133; original unchanged and full replay match |

Run `go test ./candleshape -run '^Example' -count=1 -v` or open an example's
source. The [standalone audit](../examples/market_structure_surveillance.go)
checks original-slot accounting, independent fixture candidate indices,
scalar/batch parity, proportions and every split boundary. Its exact output:

```text
candidate=0 direction=+1 label_at=1 delta=+220
candidate=4 direction=-1 label_at=5 delta=+200
candidate=7 direction=+1 label_at=8 delta=+140
candidate=10 direction=+1 label_at=11 delta=+80
slots=12 missing=1 flat=1 measurable=10
candidates=4 matured=4 mean_abs_delta=160.00
PASS candleshape morphology audit
```

`mean_abs_delta` is the average absolute subsequent price change on these
four admitted labels, not a forecast MAE or a profit metric. Run the flat
program or the selected verifier route from the repository root:

```sh
go run ./examples/market_structure_surveillance.go
go run ./examples/verify.go -only structure -repeat
```

A Playground share URL is not asserted: the public module proxy and Playground
must actually resolve and execute the selected API version before publication.

## 6. Causal composition and evaluation

```text
                Final OHLC + original grid + mask
                              │
             ┌────────────────┼─────────────────┐
             ▼                ▼                 ▼
        candleshape      pivots / close     doubleturn
        dense shapes     sparse extrema     sparse breakouts
        availability t      KnownAt            BreakAt
             │                │                 │
             └────────────────┼─────────────────┘
                              ▼
                  Caller-owned causal join
                  (identity, units, availability)
                     ┌────────┴────────┐
                     ▼                 ▼
               DTW alignment     Matched matured labels
               complete windows   coverage / paired MAE
```

These are alternative caller-side artifact flows, not Go import dependencies.
`doubleturn` actually uses `pivots`; `candleshape` imports neither. The input
of doubleturn must satisfy its positive-close domain even though candleshape
admits negative prices. FVG's three-bar confirmation and Donchian's prior
window are also distinct information sets. A shape at t is available only
after the caller has final OHLC at t; the package does not publish timestamp
or KnownAt. A pivot's `Index` is a location; decisions wait for `KnownAt` and
actual availability. A doubleturn `GeometryKnownAt` is not its `BreakAt`.
Joining an earlier shape with a later confirmation makes the combined rule
available no earlier than the latest required input.

### 6.1 Preparing feature windows for DTW

Choose an explicit representation, such as one scalar Lower per sample for
`dtw.Align`, or rows `[Body, Upper, Lower]` in an admitted dense matrix for
`dtw.AlignMatrix`. The actual public APIs are documented in [DTW](DTW.md).
The three fractions are redundant in exact arithmetic; including all three
chooses a particular metric weighting, not three independent factors. A
signed Direction channel requires an explicitly justified encoding and weight.
Use only complete, contiguous, same-provenance windows whose required shapes
are valid and defined. Do not compact missing rows into adjacency. If the
application needs imputation or a masked distance, define and verify it outside
this package; these DTW facades do not consume `[]Shape` or infer its masks.
Freeze feature scaling, cost, window, penalty, reference bank and tie policy
on training/validation data before the held-out query. DTW distance is a
similarity objective, not itself a predicted return, probability or trade.

### 6.2 Preregistered comparison: DTW with and without morphology

A research hypothesis, not an implemented trading strategy: at close t,
register `Defined && Lower >= 0.60 && Body <= 0.25` on published ratios.
Keep instrument, source revision, grid, feature schema, threshold bits,
training cutoff, forecast horizon, reference-label availability and both
forecasting policies fixed in the evaluation plan. Use only reference windows
whose outcome labels were already available at the query's decision time.
Define a baseline DTW-based predictor and a morphology-conditioned variant
(or a baseline plus an abstention gate). Retain all eligible decisions and
mark whether each arm emitted a prediction. A next-bar confirmation is a
separate rule whose availability must move later; it cannot backdate a signal.

For a horizon h and matured label y_t, report the eligible N, selected count,
number of matured labels, exclusions by reason, each arm's coverage and their
intersection P. On identical paired decisions use

$$
\mathrm{MAE}_j=\frac{1}{|P|}\sum_{t\in P}|y_t-\hat y_{j,t}|,
\qquad
\Delta_{\mathrm{MAE}}=\frac{1}{|P|}\sum_{t\in P}(|y_t-\hat y_{1,t}|-|y_t-\hat y_{0,t}|).
$$

![Paired absolute error difference](https://latex.codecogs.com/svg.image?%5CDelta_%7B%5Cmathrm%7BMAE%7D%7D%3D%5Cfrac%7B1%7D%7B%7CP%7C%7D%5Csum_%7Bt%5Cin%20P%7D%28%7Cy_t-%5Chat%20y_%7B1%2Ct%7D%7C-%7Cy_t-%5Chat%20y_%7B0%2Ct%7D%7C%29)

If P is empty report NA, not zero. Coverage is separate from accuracy; a
pure abstention filter does not change the predictions on shared decisions.
Differences between unconditional and filtered MAE may be selection effects.
Do not compare losses on unmatched populations as paired evidence. Choose
label units and transformations explicitly; absolute next-close changes are
not comparable percentages across instruments. Preserve pending and censored
labels rather than removing them from the denominator silently. Use independent
held-out or chronological walk-forward evaluation, accounting for overlap and
source revisions. The package cohort example demonstrates the mechanics with
two fixed forecasts, **not** a fitted DTW model or proof of predictive value.

<a id="chunking-and-continuation"></a>
## 7. Chunking, revisions and concurrency

For any split k, concatenate successful independent calls on `[0,k)` and
`[k,n)` (including aligned mask slices). For identical admitted inputs this
is bit-identical to the full successful call. No overlap or previous-close
state is needed for morphology. A valid changed suffix cannot change prior
numeric rows. A failed full call publishes no prefix; successful calls on
independent chunks remain separate artifacts, not evidence of a successful
full batch. A nil mask stays nil in every chunk. Keep global index offsets in
the caller when interpreting chunk-local diagnostics.

Record profile ID, numerical/API version, source hash/revision, instrument,
quote unit, grid/time zone as appropriate, actual availability and next index
with the stored result. No package snapshot is required. Corrections create a
new artifact revision; recompute changed rows, then invalidate/recompute any
downstream windows, pivots or labels affected by that change under their own
contracts. A public hash and prefix invariance do not authenticate data or
prove historical release time. Independent calls and read-only input sharing
are safe; mutation during computation or result reads/cloning is unsupported.

<a id="performance-and-verification"></a>
## 8. Complexity, allocations and verification

Let n be the number of original slots, w=33 limbs, p<=52 retained fractional
steps. Bounds include validation and output preparation.

| Operation | Time | Storage and allocation model |
| --- | --- | --- |
| `Describe` / `DescribeOHLC` | O(1) fixed binary64; exact branch O(w*(p+1)) | O(w) bounded scratch, no heap work buffers on success |
| `Series` / `SeriesOHLC` | O(n) fixed binary64, including masked slots | O(n) detached output and O(1) auxiliary; one result slice, no transposition |
| `Analyze` / `AnalyzeOHLC` | Same O(n) | Same slice plus constant-size Result header |
| `IsNil`, `Len`, `At` | O(1) | O(1), no new row buffer |
| `Clone` | O(n) | O(n) detached copy, O(1) for nil or empty |

A Shape occupies at most 32 payload bytes on supported Go architectures; an
existing row-oriented Bar slice bounds the result payload. Independent
columns do not imply that bound, so admission requires at most `math.MaxInt/32`
rows. The raw payload is not a runtime heap limit, memory budget or promise
that allocation will succeed. Even an all-masked batch reserves its output.
Successful scalar paths are designed without heap buffers. Measure actual
allocation counts including escape behavior and output retention on the
selected toolchain. Exact fallback can be much more expensive than direct
arithmetic; benchmark it separately. Error diagnostics may allocate.

```sh
gofmt -l candleshape examples/market_structure_surveillance.go examples/verify.go
go test -count=1 ./candleshape
go test -race ./candleshape
go vet ./candleshape
go test ./candleshape -run '^Example' -count=1 -v
go test ./candleshape -coverprofile=coverage.out
go tool cover -func=coverage.out
go test ./candleshape -run '^$' -fuzz '^FuzzDescribe_BigRat$' -fuzztime=30s
go test ./candleshape -run '^$' -bench . -benchmem
go run ./examples/verify.go -only structure -repeat
go test ./...
go test -race ./...
go vet ./...
golangci-lint run
```

The independent `math/big.Rat` oracle evaluates exact represented-input
ratios, not the production fixed-width division. External tests cover golden
signed geometry, extreme values, subnormal midpoint boundaries, direction,
zero bits, all nonfinite field placements, mask precedence, deterministic
cancellation, column/row parity, ownership, chunking and prefix invariance.
They also exercise result nilability, index classification and clone behavior,
reflection about zero and power-of-two equivariance for exact transforms.
The UES gate requires >=92% statement coverage overall and independently in
each instrumented production file; noninstrumented files are N/A. A function
coverage listing is not a substitute for statement-weighted file aggregation,
branch analysis or a mathematical oracle. Run the relevant full-repository
CI gates on the actual `go.mod` toolchain; do not infer current CI or a universal
latency guarantee from earlier benchmark or coverage results.

<a id="pitfalls"></a>
## 9. Pitfalls and selection checklist

- Never normalize endpoints by High and subtract one to recover a small spread.
- Never clamp an overflowing raw range, use finiteness as an exactness certificate,
  or substitute rounded normal arithmetic for direct subnormal rounding.
- Never derive a third fraction as the residual of two rounded fractions.
- Check errors first, then `Valid` and `Defined`; check `Direction` for exact
  Open/Close equality. Never equate masked, flat and measured zero.
- Preserve OHLC argument order, equal column lengths and original masks. A
  length match does not certify timestamps or source completion.
- Do not use `Len` as a candidate count or `IsNil` as a validity check. `At`
  reads current values and `Clone` detaches, not validates, caller edits.
- Do not use close-to-close changes, True Range or volume as candle geometry.
- Do not backdate pivot, breakout or next-bar confirmation. A morphology
  candidate is not evidence of liquidity, order direction or profitability.
