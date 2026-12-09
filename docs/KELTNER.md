<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  File: docs/KELTNER.md
  Package: github.com/lvlath/go/indicators/keltner
  Purpose: mathematical contract, usage, composition and verification of Keltner channels.
  Contract status: guide to the public batch API; package charter and source are authoritative.
  Scope: finite ordered H/L/C observations, exact affine EMA(close), Wilder ATR, joint readiness.
-->
# Keltner Channels - EMA and Wilder ATR composition

> A causal, current-inclusive volatility envelope with independently configured trend and range horizons, one shared readiness mask, and one nearest-even rounding per band.

`keltner` is a stateless batch feature extractor. It composes the public
[`ema`](EMA.md) and [`atr`](ATR.md) algorithms and owns only the final channel
assembly. It accepts aligned finite signed prices (including negative spreads,
zeros and subnormals) and returns detached price bands in the same units.
There is no private EMA/ATR recurrence, calendar, stream, execution rule,
statistical confidence interval or profit guarantee.

## Contents

- [1. Choose the correct channel](#1-choose-the-correct-channel)
- [2. Public API and result contract](#2-public-api-and-result-contract)
- [3. Mathematics and numerical guarantees](#3-mathematics-and-numerical-guarantees)
- [4. Warmup and causal alignment](#4-warmup-and-causal-alignment)
- [5. Implementation and resource model](#5-implementation-and-resource-model)
- [6. Errors and cancellation](#6-errors-and-cancellation)
- [7. Working Go example](#7-working-go-example)
- [8. Applied scenarios and composition](#8-applied-scenarios-and-composition)
- [9. Operational pitfalls and replay](#9-operational-pitfalls-and-replay)
- [10. Verification and performance](#10-verification-and-performance)

## 1. Choose the correct channel

| Mathematical question                       | Package                             | Information set and output                                                        |
|---------------------------------------------|-------------------------------------|-----------------------------------------------------------------------------------|
| Smoothed price baseline                     | [`ema`](EMA.md)                     | EMA of one series, separate seed readiness; batch/stream.                         |
| Gap-aware range                             | [`atr`](ATR.md)                     | TR at every index, Wilder ATR after its seed; batch/stream.                       |
| EMA trend with a range envelope             | `keltner`                           | Current-inclusive EMA(close) +/- k times Wilder ATR; shared mask; batch.          |
| Observed high/low extremes                  | [`donchian`](DONCHIAN.md)           | Include/exclude current bar, exact midpoint; batch.                               |
| Rolling dispersion about an arithmetic mean | [`bbands`](BBANDS.md)               | Current-inclusive SMA/std bands and separately defined PercentB/Bandwidth; batch. |
| Volume-weighted benchmark                   | [`vwap`](VWAP.md)                   | Explicit reset origins and positive-weight readiness.                             |
| Last completed session extremes             | [`sessionlevels`](SESSIONLEVELS.md) | Explicit preceding-session manifest; no inferred calendar.                        |

The Keltner multiplier is a **half-width in ATR units**, not a standard-deviation
multiplier, percentage or forecast coverage probability. ATR responds to both
intrabar range and changes from the previous close. BBands measures dispersion
of closes; the two widths need not respond alike. Donchian does not smooth its
extrema and offers a prior-only mode that Keltner does not implement.

## 2. Public API and result contract

Import `github.com/lvlath/go/indicators/keltner`; import `github.com/lvlath/go/indicators/ema` when
selecting a seed explicitly in `Options`. All facades return `(*Result, error)`.

```go
// API declarations (reference, not a standalone program).
type Options struct {
    MeanPeriod int
    ATRPeriod  int
    Multiplier float64
    Seed       ema.Seed
}
type Result struct {
    Middle []float64
    Upper  []float64
    Lower  []float64
    Valid  []bool
}
```

| Operation                                                                      | Policy                                                                                         |
|--------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| `Compute(ctx, high, low, closePrices, opts)`                                   | Canonical batch with fully explicit Options.                                                   |
| `ComputeSMA(ctx, high, low, closePrices, meanPeriod, atrPeriod, multiplier)`   | Explicit periods and multiplier; selects `ema.SeedSMA`.                                        |
| `ComputeFirst(ctx, high, low, closePrices, meanPeriod, atrPeriod, multiplier)` | Same caller-selected parameters; selects `ema.SeedFirst`.                                      |
| `ComputeClassic(ctx, high, low, closePrices)`                                  | Explicit modern preset EMA(20), Wilder ATR(10), k=2, `SeedSMA`.                                |
| `(*Result).IsNil()`                                                            | Pointer identity only; safe on a typed nil receiver and satisfies `core.Nilable` structurally. |

`ComputeClassic` does not reproduce the original typical-price Keltner formula
or every charting platform's preset. All wrappers delegate to `Compute` without
changing validation, rounding, ownership, or error identity. `Options{}` is
invalid; the named preset is opt-in. There are no hidden defaults.

| Option           | Domain and interpretation                                                                          |
|------------------|----------------------------------------------------------------------------------------------------|
| `MeanPeriod` (P) | Integer `1 <= P < math.MaxInt`; EMA requires representable `P+1`.                                  |
| `ATRPeriod` (Q)  | Integer `1 <= Q <= math.MaxInt`; counts admitted observations.                                     |
| `Multiplier` (k) | Finite and strictly positive binary64, including positive subnormals; either zero sign is invalid. |
| `Seed`           | `ema.SeedSMA` (zero enum) or `ema.SeedFirst`; no other value accepted.                             |

Periods count observations, not minutes or sessions. Each H/L/C input has length
n, identical price units and chronological ordering established upstream.
All values must be finite and satisfy `low[i] <= closePrices[i] <= high[i]`.
Inputs are borrowed read-only. Every successful result has four non-nil slices
of length n. All combinations of nil and non-nil zero-length inputs are allowed
for n=0, after context and options admission. If any channel is nonempty, all
three must be non-nil and equal length. Short histories succeed even if no row
is ready; a large period never allocates a period-sized buffer.

| Result field | Ready row                           | Unavailable row |
|--------------|-------------------------------------|-----------------|
| `Middle[i]`  | Bitwise copy of published EMA value | +0              |
| `Upper[i]`   | Fused rounded EMA + k*ATR           | +0              |
| `Lower[i]`   | Fused rounded EMA - k*ATR           | +0              |
| `Valid[i]`   | true                                | false           |

Check `err` first. `IsNil` is not a shape/validity test; an empty successful
result or an allocated all-warmup result is not nil. The package retains no
history or shared buffers. A shallow struct copy shares slice backing arrays;
clone each slice if independently mutable copies are needed.

## 3. Mathematics and numerical guarantees

Let `RN64(x)` be round-to-nearest, ties-to-even in binary64. Expressions below
use exact represented input values, not exact decimal market quotes. All
dependency recurrences use the **previous published rounded** value.

### EMA centerline

For SMA seed, `E[P-1] = RN64(sum(C[0:P])/P)` with exact summation.
For First seed, `E[0] = C[0]` after canonicalizing zero. Later values follow

![EMA recurrence](https://latex.codecogs.com/svg.image?E_t%3D%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7B%28P-1%29E_%7Bt-1%7D%2B2C_t%7D%7BP%2B1%7D%5Cright%29)

`E[t] = RN64(((P-1)*E[t-1] + 2*C[t])/(P+1))`.

At P=1 EMA publishes the current close (canonical +0). See [EMA](EMA.md) for
exact seed bounds and the versioned recurrence `ema/affine-rn/v1`.

### True Range and Wilder ATR

The first True Range is `TR[0] = RN64(H[0]-L[0])`. At later indices:

![True Range](https://latex.codecogs.com/svg.image?TR_t%3D%5Coperatorname%7BRN%7D_%7B64%7D%28%5Cmax%28H_t,C_%7Bt-1%7D%29-%5Cmin%28L_t,C_%7Bt-1%7D%29%29)

`TR[t] = RN64(max(H[t], C[t-1]) - min(L[t], C[t-1]))`.
This selects the same exact maximum as the conventional three ranges (H-L,
|H-prevClose|, |L-prevClose|) before rounding. A discontinuity between observed
bars contributes to TR; it does not authorize invented bars. Seed ATR with
`A[Q-1] = RN64(sum(TR[0:Q])/Q)`; subsequent updates are

![Wilder recurrence](https://latex.codecogs.com/svg.image?A_t%3D%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7B%28Q-1%29A_%7Bt-1%7D%2BTR_t%7D%7BQ%7D%5Cright%29)

`A[t] = RN64(((Q-1)*A[t-1] + TR[t])/Q)`.

ATR averages already rounded nonnegative TR values; Q=1 assigns ATR=TR.
The ATR seed and recurrence are independent of the EMA seed. See [ATR](ATR.md)
for `atr/wilder-rn/v1`. Required TR overflow rejects the entire Keltner call,
even during joint warmup.

### Final bands: one rounding, not a rounded intermediate width

At jointly ready indices:

![Keltner bands](https://latex.codecogs.com/svg.image?M_t%3DE_t%2C%5Cquad%20U_t%3D%5Coperatorname%7BRN%7D_%7B64%7D%28E_t%2BkA_t%29%2C%5Cquad%20L_t%3D%5Coperatorname%7BRN%7D_%7B64%7D%28E_t-kA_t%29)

`M=E; U=RN64(E+k*A); L=RN64(E-k*A)`. The production loop uses
`math.FMA(k, A, E)` and `math.FMA(-k, A, E)`. It neither exposes `width` nor
forms a separately rounded product. Correct rounding here is of the published
EMA and ATR operands, **not** of an unrounded entire-history expression.

Why FMA matters: choose `E=1`, `k=1+2^-27`, `A=1-2^-27`. The exact product is
`1-2^-54`. A separately rounded product becomes 1, so naive subtraction
returns 0; fused subtraction gives the representable `2^-54`. Intermediate
underflow can likewise alter the correctly rounded band. No epsilon is used.

The bands must both be finite after RN64. Overflow of either rounded band
fails atomically. This is a **rounded-output** overflow law, not BBands' strict
exact-magnitude admission: an exact value slightly outside MaxFloat64 may
round to MaxFloat64 and succeed. The larger magnitude of the exact two bands
is `abs(E)+k*A`; at or above the nearest-even overflow midpoint of binary64
(`MaxFloat64 + 2^970`) at least one band rounds to infinity. Do not test overflow
with `k*A` or with a floating computation of that midpoint. Valid underflow may
produce signed zero; every masked payload is strictly +0. Numerically,
`Lower <= Middle <= Upper`; displayed bands can coincide with positive exact
width and need not contain the current close. They are not future price bounds.

## 4. Warmup and causal alignment

Let `rE=P-1` for SMA or `0` for First; `rA=Q-1`. Both components publish
continuous readiness after their respective seed. For a successful history:

![Joint readiness](https://latex.codecogs.com/svg.image?V_t%3DV_t%5E%7BEMA%7D%5Cland%20V_t%5E%7BATR%7D%3D%28t%5Cgeq%5Cmax%28r_E,r_A%29%29)

`Valid[t] = EMA.Valid[t] && ATR.Valid[t]`, equivalently `t >= max(rE,rA)`.
If `max(rE,rA) >= n`, there is no ready row. All three bands remain +0 until
both components are ready; a valid zero is never a missing observation.

```text
Index (zero-based)        0   1   2   3   4   5
EMA(2), First             1   1   1   1   1   1
ATR(4)                    0   0   0   1   1   1
KC(2,4,k,First)           0   0   0   1   1   1

EMA(5), SMA               0   0   0   0   1   1
ATR(2)                    0   1   1   1   1   1
KC(5,2,k,SMA)             0   0   0   0   1   1
```

First seed can be ready even when P exceeds n, provided ATR is ready. SMA with
P>n or either seed with Q>n has no joint readiness. Do not derive readiness
from the numeric period alone without seed policy, or copy the EMA slice early.
Flat candles with H=L=C over the whole history yield zero ATR, equal ready
bands and a true mask. An individual flat candle after a gap can have nonzero TR.

Successful prefixes have bitwise identical values and masks to corresponding
rows of a longer successful history with unchanged origin and options. This is
causality of arithmetic, not a guarantee of source-time availability. Whole-history
validation or later overflow can reject a full batch that had a successful prefix.
The current row uses the current close and range; it is available only after the
bar and its source revision are admitted. Use an earlier ready row for a threshold
that had to be known before the current bar. A trailing slice with a new origin
reseeds both dependencies and is not generally equivalent to the same suffix of
a full-history result.

## 5. Implementation and resource model

Actual production imports of the package (arrows denote Go imports):

```text
             keltner
             /     \
           ema     atr
             \     /
          Go standard library

bbands: independent package; only caller/example composition with keltner.
```

Data flow (arrows denote execution order, not import relationships):

```mermaid
flowchart TD
 A[Context and options] --> B[Shape and capacity]
 B --> C[Scan all prices for finiteness]
 C --> D[Scan all candle geometry and check context]
 D --> E{Empty history?}
 E -->|Yes| R[Non-nil empty Result]
 E -->|No| F[Public ema.Compute]
 F --> G[Context checkpoint]
 G --> H[Public atr.Compute]
 H --> I[Context checkpoint]
 I --> J[Allocate four private output slices]
 J --> K[Intersect masks; FMA and finite check for ready rows]
 K --> L[Final context checkpoint]
 L --> M[Publish detached Result]
```

Any failure exits with nil result. Equivalent pseudocode:

```text
admit context, options, shape, aggregate byte capacity
scan finite prices in ascending order, polling at 0, 1024, ...
scan candle geometry in ascending order, polling and checking context at end
if n == 0: return non-nil empty Result
E = ema.Compute(ctx, closes, mean policy); check error and context
A = atr.Compute(ctx, highs, lows, closes, range policy); check error and context
allocate four independent zero-initialized channels
for i in ascending order:
    poll context at block boundary
    if not (E.Valid[i] AND A.Valid[i]): continue
    m = E.Values[i]
    u = FMA(k, A.ATR[i], m); l = FMA(-k, A.ATR[i], m)
    if u or l is nonfinite: return nil, ErrOverflow
    write m,u,l,true into the private result
check context; transfer ownership
```

With W=34 limbs fixed by binary64 and machine integer bounds in the dependency
kernels, time is O(n*W)=O(n), including validation, dependency work, allocation,
and assembly. Workspace is O(n) for the public intermediate histories; assembly
uses O(1) additional scalar scratch beyond the O(n) output. No P- or Q-sized
allocation occurs even for short histories. Raw slice-element accounting:

| Channels                           | Bytes per bar | At n=1,000,000 (decimal MB) |
|------------------------------------|--------------:|----------------------------:|
| EMA Values + Valid                 |             9 |                           9 |
| ATR TR + ATR + Valid               |            17 |                          17 |
| Keltner Middle/Upper/Lower + Valid |            25 |                          25 |
| Combined                           |            51 |                          51 |

This excludes the borrowed inputs, slice headers, allocator rounding, runtime
and fixed numerical scratch. The check `n <= math.MaxInt/51` bounds aggregate
payload arithmetic; it does not promise physical memory availability. Benchmark
B/op counts allocated bytes, not peak resident memory. A caller join, repeated
replays, copies, source conversion and BBands computations have additional costs.

## 6. Errors and cancellation

Every error returns a nil `*Result`; no partially ready prefix is exposed.
Classify with `errors.Is`, not diagnostic strings. This table lists sequential
admission priority in the absence of concurrent cancellation.

| Stage        | Error                                            | Condition                                                           |
|--------------|--------------------------------------------------|---------------------------------------------------------------------|
| Context      | `ErrNilContext`                                  | Nil context interface.                                              |
| Context      | `context.Canceled`, `context.DeadlineExceeded`   | Already canceled or expired; later checks also detect these.        |
| Options      | `ErrInvalidOption`                               | Invalid P, Q, k or seed, even for empty input.                      |
| Shape        | `ErrNilInput`                                    | Any nonempty channel with any nil H/L/C channel.                    |
| Shape        | `ErrShape`                                       | Otherwise unequal lengths.                                          |
| Capacity     | `ErrOverflow`                                    | Aggregate raw channel byte count would exceed MaxInt.               |
| Finiteness   | `ErrNonFinite`                                   | Any NaN or either infinity, even during warmup.                     |
| Geometry     | `ErrBar`                                         | First finite row violating low <= close <= high.                    |
| Dependencies | `ErrOverflow` and underlying dependency overflow | Required TR or dependency output failure; both identities retained. |
| Assembly     | `ErrOverflow`                                    | Either jointly ready rounded band nonfinite.                        |

The global finite pass precedes the global geometry pass. A later NaN therefore
wins over an earlier finite invalid candle. This differs from ATR's direct
per-row precedence. Nil/shape errors are distinct: `ErrNilInput` need not match
`ErrShape`. For admitted empty input, the final admission checkpoint precedes
publication without calling dependencies. Both dependency calls retain their
original errors; their overflow additionally matches `keltner.ErrOverflow`.
For example `errors.Is(err, atr.ErrOverflow)` and
`errors.Is(err, keltner.ErrOverflow)` can both be true after a TR overflow.
Ordinary dependency validation errors are excluded by Keltner admission for
immutable inputs and matching dependency contracts. Context errors from a
public dependency can be stage-wrapped, preserving `errors.Is`.

Polling is phase-local at index 0 and every 1024 observations, between EMA and
ATR, after ATR, and immediately before publication (or final admission for
empty input). Concurrent cancellation and data errors have no prescribed
relative order after entry: the first observed failure wins. Cancellation
cannot revoke a completed publication after the last successful check. A
custom Context must satisfy Go's context contract; typed-nil implementations
or methods that themselves panic are outside the supported input domain.

## 7. Working Go example

This complete program uses a three-bar arithmetic reference with a gap from
close 9 to the next high 13. P=Q=2, SMA seed and k=2. It deliberately keeps the
unavailable index instead of compressing the series.

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/lvlath/go/indicators/keltner"
)

func main() {
    high := []float64{10, 13, 12}
    low := []float64{8, 11, 10}
    closes := []float64{9, 12, 11}
    r, err := keltner.ComputeSMA(context.Background(), high, low, closes, 2, 2, 2)
    if err != nil {
        log.Fatal(err)
    }
    for i := range closes {
        if !r.Valid[i] {
            fmt.Printf("%d unavailable\n", i)
            continue
        }
        fmt.Printf("%d middle=%.6f upper=%.6f lower=%.6f\n", i, r.Middle[i], r.Upper[i], r.Lower[i])
    }
}
```

Expected output:

```text
0 unavailable
1 middle=10.500000 upper=16.500000 lower=4.500000
2 middle=10.833333 upper=15.833333 lower=5.833333
```

TR is [2,4,2], ATR first ready is 3 then 2.5, EMA first ready is 10.5 then
RN64(65/6). The warmup row has three positive zeros and false. A separate
[standalone volatility audit](../examples/keltner/main.go) shows multiple
horizons, prior thresholds and a caller-owned containment state machine.

Its engineered 40-bar tape has a quiet phase and subsequent repricing. The
following selected rows are printed by `go run ./examples/keltner` (intervening
rows omitted here). Both KC policies use SMA; fast is 10/10/1.5, slow is 20/20/2.

```text
bar close fast-width slow-width contained release above-prior-fast-upper
30 100.25 6.0000 8.0000 true false false
31 102.75 6.7500 8.5000 true false false
32 106.00 7.6500 9.1250 true false true
33 109.25 8.4600 9.7188 false true true
containment-unknown=19
```

The earlier-threshold excursion at bar 32 and the containment release at bar
33 are distinct observations. Their temporal separation is intentional; neither
observation constitutes a trade. The separate `ComputeClassic` preset uses
ATR(10), not the slow scenario's ATR(20).

## 8. Applied scenarios and composition

The five executable examples in [`keltner/example_test.go`](../keltner/example_test.go)
cover distinct use cases. Bar/session labels printed by the examples are one-based;
array indices and first-ready formulas throughout this guide are zero-based.

| Scenario and function                | Policy and source                                                                                | Observable result and intended use                                                                                   |
|--------------------------------------|--------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| `ExampleCompute_trendAcceleration`   | 24 engineered energy-price sessions, 10/7/2/SMA                                                  | Session 20 close 77.80, prior upper 74.01, current upper 76.18, center change 0.93; price-risk review.               |
| `ExampleCompute_volatilityExpansion` | 30 published BTC-USD daily H/L/C rows, 2025-10-14 through 2025-11-12; 10/10/1.5 and 20/20/2, SMA | Compare each displayed width against its own earlier value; risk monitoring.                                         |
| `ExampleCompute_squeezeComposition`  | 36 engineered index-futures bars; KC 20/10/2/SMA and BB 20/2/DDOF=0                              | Strict containment at bar 20, release at bar 31, 19 unknown warmup bars.                                             |
| `ExampleCompute_signedSpread`        | 16 engineered signed calendar-spread bars; 6/4/2/First                                           | Bar 3 unknown; bar 4 valid plateau at -2.50; later wider signed envelope.                                            |
| `ExampleCompute_insufficientHistory` | Engineered 12-to-26-bar restore and source correction; Classic                                   | Startup 0 ready; first ready at bar 20; last center changes 107.14975 to 107.16419 while the prior row is unchanged. |

The BTC-USD fixture is a fixed transcription of published Yahoo Finance daily
history at displayed two-decimal precision; source links and dates are retained
in the example. It is not a live, exchange-audited or point-in-time availability
certificate. The other four examples are explicitly engineered stress/replay
data, not historical quotes. None evaluates execution or profitability.

### 8.1 Prior thresholds versus post-close features

For a new upside crossing against a previously available threshold, require
`Valid[i-2]`, `Valid[i-1]`, `Valid[i]` and i>=2; compare
`close[i-1] <= Upper[i-2]` and `close[i] > Upper[i-1]`. A rising current
centerline requires `Middle[i] > Middle[i-1]` and is itself post-close evidence.
The threshold `Upper[i-1]` could have been known before bar i; the event and
current band cannot be known until the current close is admitted. An excursion
against `Upper[i]` is a separate current-inclusive observation, not a prior-band
crossing. Neither observation specifies an order or a fill.

### 8.2 Multi-period displayed widths

At the three dates in the historical example (2025-11-02, 11-07, 11-12), the
fast displayed full width changes 9696.97 -> 12425.25 -> 11796.12 USD; the
slow width changes 13747.23 -> 15629.38 -> 15319.23 USD. The fast expansion
is +28.14%, then -5.06%; slow +13.69%, then -1.98%. Compare within the same
policy, not fast versus slow raw widths as if they had equal k.

Subtracting `Upper-Lower` measures the **displayed** width, not exact `2*k*A`.
The subtraction can collapse a positive width or overflow even when both bands
are finite. For range normalization call ATR directly, check its mask and the
intended joint mask, and guard derived arithmetic and zero denominators. A
change in displayed width is neither a recovered exact ATR nor a volatility
forecast. The historical example's ordinary market-scale operands are safely
within range for the displayed subtraction and ratio.

### 8.3 Bollinger/Keltner containment belongs to the caller

Compute BBands and Keltner on the same admitted H/L/C and close history with
explicit policies. Use the band masks, not BBands' PercentBValid or BandwidthValid.
The following is a caller-side fragment (kc and bb are successful aligned
results with len(Valid)==len(closes), both using the same source revision):

```go
previousKnown, previousInside := false, false
for i := range closes {
    if !kc.Valid[i] || !bb.Valid[i] {
        previousKnown, previousInside = false, false // Unknown breaks adjacency.
        continue
    }
    inside := bb.Lower[i] > kc.Lower[i] && bb.Upper[i] < kc.Upper[i]
    release := previousKnown && previousInside && !inside
    fmt.Printf("index=%d contained=%t release=%t\n", i, inside, release)
    previousKnown, previousInside = true, inside
}
```

This compares published binary64 bands; rounded equality is not strict
containment. It is not a certified comparison of hidden exact bands. Release
requires adjacent known true/false states; unknown never creates release. For
missing source rows or revisions, reset adjacency in the caller according to
its continuity policy. This is not a proprietary TTM Squeeze reproduction,
momentum oscillator or buy/sell indicator. BBands remains an independent import
in caller/example code only. Its own strict range and independent ratio errors
must be handled even if the consumer uses only band levels.

## 9. Operational pitfalls and replay

- **Admit source history first.** Preserve instrument, units, interval, order,
  bar finality, revision and availability timestamp. Use [`series`](SERIES.md)
  where its grid contract fits; Keltner does not sort, resample or fill gaps.
- **Never backfill early centers.** Keep the shared mask. Do not encode unknown
  as a measured zero or an in-band event. Zero ATR after a flat history is valid.
- **Respect correction origin.** For a corrected close, EMA may change from the
  corrected row onward; TR also uses previous close at the next row. High/low
  corrections may change TR immediately. Wilder ATR and EMA may retain the effect
  throughout the suffix. Recompute from the same original history origin with the
  same policy; Keltner has no Stream or Snapshot. On success prior unaffected
  rows are bitwise identical. Never assert a fixed P- or Q-bar correction horizon.
- **Protect ownership.** Keep input immutable during Compute; independent calls
  may share read-only history. Results are caller-owned; concurrent writers need
  caller synchronization. Persist parameters and source identity separately.
- **Do not conflate validation and trading policy.** Numerical readiness says
  nothing about data freshness, market liquidity, model calibration, or safe action.
- **Compare like with like.** Match EMA seed, periods, Wilder rather than SMA/EMA
  smoothing for TR, close rather than typical price, rounding and bar origin.

## 10. Verification and performance

The [package charter](../keltner/doc.go), [API](../keltner/api.go) and public
external tests are the authoritative implemented contract. Regression paths:

| Evidence                                                                                                        | Source                                                                                                 |
|-----------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| Golden arithmetic, warmups, flat history, errors, overflow, ownership, Nilable, cancellation, dependency parity | [`keltner_test.go`](../keltner/keltner_test.go)                                                        |
| Wrapper parity, options and failure preservation                                                                | [`api_test.go`](../keltner/api_test.go)                                                                |
| Prefix causality, 27 nil/empty/nonempty shapes, late failure, masked overflow, empty cancellation, concurrency  | [`contract_test.go`](../keltner/contract_test.go)                                                      |
| Exact rational independent oracle, FMA boundary cases, sequential rounding                                      | [`oracle_test.go`](../keltner/oracle_test.go), [`test_helper_test.go`](../keltner/test_helper_test.go) |
| Public-boundary and valid-history fuzzing                                                                       | [`fuzz_test.go`](../keltner/fuzz_test.go)                                                              |
| End-to-end batch performance                                                                                    | [`bench_test.go`](../keltner/bench_test.go)                                                            |

```bash
go test ./keltner -count=1
go test -race ./keltner -count=1
go test ./keltner -run '^Example' -count=1 -v
go run ./examples/keltner
go test ./keltner -coverprofile=keltner.cover.out -count=1
go tool cover -func=keltner.cover.out
go test ./keltner -run '^$' -fuzz '^FuzzCompute$' -fuzztime=10s
go test ./keltner -run '^$' -fuzz '^FuzzComputeValidHistory$' -fuzztime=10s
go test ./keltner -run '^$' -bench '^BenchmarkCompute$' -benchmem
```

Coverage target: at least 92% overall and per executable production file;
noninstrumented declaration-only files are N/A. Inspect a fresh profile,
not the presence of a test name. The benchmark matrix uses n=1,000/100,000/1,000,000,
P=Q=14/64/512, k=2, SMA seed, fixed offline input generation outside the timed
loop. Report toolchain, CPU, OS/architecture, ns/op, B/op and allocs/op from
actual runs; do not treat the raw payload table as a timing measurement.
The full repository gates are listed in [AGENTS.md](../AGENTS.md) and
[lvlath_UES.md](lvlath_UES.md). See [Tutorial](TUTORIAL.md#11ag-keltner-foundations-composed-volatility-and-joint-readiness)
and [FAQ](FAQ_%26_TIPS.md#13af-keltner-faq-joint-readiness-rounding-and-causality)
for learning and troubleshooting.
