<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/BBANDS.md
  Package: github.com/lvlath/go/indicators/bbands
  Purpose: operational and mathematical guide for exact-input Bollinger Bands.
  Contract: v1 batch; public GoDoc and source define the implemented contract.
  Scope: current-inclusive rolling statistics and two independently masked ratios.
-->

# BBANDS - Bollinger Bands, PercentB and Bandwidth

[![Go Reference](https://pkg.go.dev/badge/github.com/lvlath/go/indicators/bbands.svg)](https://pkg.go.dev/github.com/lvlath/go/indicators/bbands)

## 1. What and why

`bbands` measures observed dispersion around an arithmetic rolling mean. It
publishes three price-level channels and two dimensionless features. A narrow
bandwidth can describe a compression regime; PercentB preserves the magnitude
and direction of excursions beyond the bands. Neither feature predicts future
prices, guarantees a normal distribution, or guarantees a trading profit.

| Channel     | Units       | Mask             | Interpretation                       |
|-------------|-------------|------------------|--------------------------------------|
| `Middle`    | input units | `Valid`          | rolling arithmetic mean              |
| `Upper`     | input units | `Valid`          | mean plus k standard deviations      |
| `Lower`     | input units | `Valid`          | mean minus k standard deviations     |
| `PercentB`  | ratio       | `PercentBValid`  | relative current position, unclamped |
| `Bandwidth` | ratio       | `BandwidthValid` | full band width / positive mean      |

A width of `0.04` means 4% of the mean, not 0.04%. PercentB=0 and 1 represent
the mathematical lower and upper boundaries respectively. A finite rounded
PercentB can coincide with a boundary despite a tiny exact excursion, so a
comparison on the published channel is a comparison at binary64 resolution.

## 2. Public contract

Import `github.com/lvlath/go/indicators/bbands`. All four entry points return the same
complete owning `*Result`; the wrappers only assemble explicit options.

| Entry point (parameters after ctx, x)           | Configuration                       | Use                                    |
|-------------------------------------------------|-------------------------------------|----------------------------------------|
| `Compute(ctx, x, opts)`                         | `Options{Period, DDOF, Multiplier}` | Explicit reproducible policy           |
| `ComputePopulation(ctx, x, period, multiplier)` | DDOF=0, caller P/k                  | Descriptive observed-window dispersion |
| `ComputeSample(ctx, x, period, multiplier)`     | DDOF=1, caller P/k                  | P-1 denominator, P>=2                  |
| `ComputeClassic(ctx, x)`                        | P=20, DDOF=0, k=2                   | Conventional explicitly chosen preset  |

`ComputeClassic` does not default `Compute`; all other entry points preserve
caller-selected period and multiplier. No Stream, Snapshot, partial result,
optional channel selection or prior-only window is exposed.

Use `Period >= 1`, `DDOF` equal to 0 (population) or 1 (sample), `Period > DDOF`,
and a finite strictly positive `Multiplier`. The zero Options value is invalid.
There are no hidden defaults. `Result` has five `[]float64` fields named above
and three `[]bool` masks. `(*Result).IsNil()` detects a typed nil receiver; it
does not inspect slice contents.

Inputs are ordered finite binary64 values of a consistent unit. Negative and
zero values, including signed zeros and subnormals, are supported. A nil or
empty slice is a successful empty history after validation; all eight result
slices are non-nil. A period larger than the history yields all-warmup output,
without allocating a period-sized buffer or skipping input validation.

For index `t`, the complete window is `x[t-P+1:t+1]`. `t<P-1` is warmup. There
is no padding, interpolation, sorting, resampling, forward-fill or time-grid
inference. Caller code must check bar closure, timestamp alignment, revision
availability and gaps (e.g. with `series`); positions are not calendar days.
A corrected observation at index j affects complete windows ending from
max(j,P-1) through min(n-1,j+P-1) (bounded using checked index arithmetic).
For full-batch replay call the same facade with corrected admitted history. Whole-history
validation may reject a later invalid input even if earlier windows would
otherwise be computable; numerical values of successful prefixes are causal.

### Mask state table

| Window condition       | Valid | PercentBValid | BandwidthValid |
|------------------------|-------|---------------|----------------|
| Warmup                 | false | false         | false          |
| Nonconstant, mean > 0  | true  | true          | true           |
| Constant, mean > 0     | true  | false         | true           |
| Nonconstant, mean <= 0 | true  | true          | false          |
| Constant, mean <= 0    | true  | false         | false          |

False means absence of that measurement: its payload is strictly positive
zero. A valid zero is not missing. In particular a positive constant price has
zero width and valid bandwidth. `Period=1, DDOF=0` has zero dispersion at every
index; the two derivative masks still follow their own laws. Masks use exact
mean sign and exact dispersion, not the rounded `Middle` or displayed width.
For exact zero the output is canonical +0; a nonzero defined value that rounds
to zero is still valid and retains the IEEE rounding sign.

## 3. Mathematics

Let a full window have P observations, the current one `x_t`, multiplier k,
and denominator P-DDOF.

![mean](https://latex.codecogs.com/svg.image?%5Cmu_t%3D%5Cfrac%7B1%7D%7BP%7D%5Csum_%7Bi%3D0%7D%5E%7BP-1%7Dx_%7Bt-i%7D)

![variance](https://latex.codecogs.com/svg.image?%5Csigma_t%5E2%3D%5Cfrac%7B%5Csum_%7Bi%3D0%7D%5E%7BP-1%7D%28x_%7Bt-i%7D-%5Cmu_t%29%5E2%7D%7BP-%5Cmathrm%7BDDOF%7D%7D)

![bands](https://latex.codecogs.com/svg.image?U_t%3D%5Cmu_t%2Bk%5Csigma_t%2C%5Cquad%20L_t%3D%5Cmu_t-k%5Csigma_t)

![ratios](https://latex.codecogs.com/svg.image?%5C%25b_t%3D%5Cfrac12%2B%5Cfrac%7Bx_t-%5Cmu_t%7D%7B2k%5Csigma_t%7D%2C%5Cquad%20BW_t%3D%5Cfrac%7B2k%5Csigma_t%7D%7B%5Cmu_t%7D)

Text equivalent: `mu = sum(x)/P`, `sigma = sqrt(sum((x-mu)^2)/(P-DDOF))`,
`upper = mu+k*sigma`, `lower = mu-k*sigma`, `%b = 0.5+(x_t-mu)/(2*k*sigma)`,
`BW = 2*k*sigma/mu`. Derivative denominators are tested before conversion to
binary64. PercentB is never clamped to `[0,1]`.

### 3.1 Exact centered representation

Every finite binary64 sample is a signed integer on a dyadic grid: `x_i =
X_i*u`, where `u=2^e>0`. The universal grid is `e=-1074`. Let `A=X_0`,
`d_i=X_i-A`, `S=sum(d_i)`, `M=P*A+S`, `D=P*d_last-S` and
`Q=sum((P*d_i-S)^2)`. Then:

```
mean     = u*M/P
residual = u*D/P
std      = u*sqrt(Q/(P-DDOF))/P
H        = k*sqrt(Q/(P-DDOF))
Middle   = u*M/P
Upper    = u*(M+H)/P
Lower    = u*(M-H)/P
PercentB = 1/2 + D/(2*H)   if Q>0
Bandwidth= 2*H/M           if M>0
```

The reduction uses two exact centered passes, not the cancellation-prone
`E[x*x]-E[x]^2`. `Q` is nonnegative and exactly zero only for a constant
window; `M` has the sign of the true mean. The dyadic scale cancels in both
ratios. This avoids loss of small deviations at large offsets, underflow of
variance or std, and overflow of intermediate width. Exact inputs are the
represented binary64 values, not hypothetical decimal originals.

### 3.2 Two representations, one reduction

- For P<=512, try a local grid with exponent `Frexp(first)-53`. Every sample
  must scale reversibly to an integer of magnitude strictly below 2^53.
  Offsets and their sums fit int64: maximum offset is less than 2^54 and P<=512.
  A centered residual is at most (P-1) times the sample range, less than 2^63.
  Squared residuals accumulate exactly using `bits.Mul64`, `bits.Add64` and
  three 64-bit limbs (Q<2^135). The square input is the exact unsigned
  magnitude of the signed residual: handle MinInt64 before negation (although
  unreachable under the compact bound), then convert only after an explicit
  positive sign check; zero contributes zero. This uses no sign-bit mask or
  signed wraparound. The resulting M,D,Q are converted to reusable big integers.
- Otherwise decode the original sign, significand and exponent on the
  universal `2^-1074` lattice and compute the same centered formula with
  `math/big.Int`. No floating scaling can lose a distant small observation.
  The wide passes poll cancellation inside the window; the compact attempt and
  second pass together examine at most 1024 observations before a poll.

These are representation dispatches, not different user-facing modes. They
make no tolerance-based decision about constancy or definedness.

### 3.3 Rounding certificate

For nonconstant windows put `V=P-DDOF`, `F=128`,
`T=floor(Q*2^(2F)/V)` and `J=floor(sqrt(T))`. Integer division and integer
square root are exact. The exact unscaled root lies between `J*2^-F` and
`(J+1)*2^-F`, with equality at the lower endpoint detected by `J*J*V == Q*2^(2F)`.
The root enclosure, multiplier and exact numerators are converted into 96-bit
outward-rounded `big.Float` intervals. Arithmetic maintains inclusion;
negative numerators choose the appropriate positive denominator endpoint.

If the entire output interval lies in `[-MaxFloat64,MaxFloat64]` and its
endpoints convert to the same binary64 bits, that value is certified. Otherwise
compare the exact algebraic expression against rational thresholds. For a
comparison `a+b*sqrt(h2)` with opposite signs, compare `a^2` against `b^2*h2`,
where `h2=k^2*Q/V` is rational. A monotone search over finite positive binary64
bit patterns locates adjacent magnitudes; the exact rational midpoint and its
low bit determine nearest-even. Exact zero is canonical +0. This fallback
also distinguishes a true out-of-range output from a finite value rounding to
MaxFloat64. No fixed ULP tolerance is used in production.

## 4. Architecture and pseudocode

```mermaid
flowchart TD
    A[Compute: context and options] --> B[Scan every input for finiteness]
    B --> C[Checked aligned result allocation]
    C --> D{Complete windows?}
    D -->|no| H[Final cancellation check]
    D -->|yes| E[Exact centered moments M D Q]
    E --> F[Independent masks and rounding certificates]
    F --> G{More windows?}
    G -->|yes| E
    G -->|no| H
    H --> I[Publish caller-owned Result]
    A -. error .-> X[nil result plus error]
    B -. error .-> X
    C -. error .-> X
    E -. error .-> X
    F -. error .-> X
    H -. canceled .-> X
```

```text
validate context, options, all finite observations (in order)
allocate aligned zero-initialized result after checked size arithmetic
for each complete window, in increasing ending index:
    poll context
    calculate exact M, D, Q from centered offsets
    if Q == 0:
        publish equal bands; position remains undefined
        mark bandwidth valid iff the constant is positive (zero bandwidth)
    else:
        enclose root and multiply by k
        certify or exactly round Middle, Upper, Lower and PercentB
        if M > 0: certify or exactly round Bandwidth
        mark the appropriate masks
    if any required computation fails: return nil and error
poll context immediately before returning the result
```

## 5. Errors and lifecycle

| Condition                                                                    | Error classification                          |
|------------------------------------------------------------------------------|-----------------------------------------------|
| nil context                                                                  | `bbands.ErrNilContext`                        |
| context canceled/deadline exceeded                                           | `ctx.Err()` (including before any validation) |
| invalid Period, DDOF or Multiplier                                           | `bbands.ErrInvalidOption`                     |
| any NaN/Inf observation, even in warmup                                      | `bbands.ErrNonFinite`                         |
| defined output outside finite binary64 range or checked result-size overflow | `bbands.ErrOverflow`                          |

Precedence: context (nil then ctx.Err), options (Period and P>DDOF, then DDOF,
then Multiplier), finite input in index order, checked allocation, compute and
final context gate. Validation polls at index 0 and every 1024 observations;
wide reduction polls at the same phase-local stride, and compact reduction is
bounded. Cancellation is cooperative, not a hard latency guarantee. A single vector has no mismatched length condition. Nil input is
empty, so there is no `ErrNilInput` or `ErrShape` in this API. During a race
between cancellation and another error after start, the first observed
failure wins. The package does not return partial results or substitute false
masks for overflows. A nonzero defined value rounding to zero is not overflow.
The size guard is not a promise to recover from exhausted system memory.

Results own separate numeric and mask slices; no package-side retention,
no input mutation, no live views. A shallow copy of Result aliases its slices;
copy individual slices for independently mutable reports. Independent calls can share immutable inputs
concurrently. Mutating a slice being read by Compute is unsupported. Check
errors before accessing result fields; classify with `errors.Is` rather than
parsing diagnostic strings. For example:

```go
package main

import (
    "context"
    "errors"
    "fmt"

    "github.com/lvlath/go/indicators/bbands"
)

func main() {
    x := []float64{100, 101, 99, 100, 104}
    result, err := bbands.Compute(context.Background(), x, bbands.Options{
        Period: 5, DDOF: 0, Multiplier: 1.5,
    })
    if errors.Is(err, bbands.ErrOverflow) {
        fmt.Println("defined feature outside finite range")
        return
    }
    if err != nil {
        fmt.Println(err)
        return
    }
    i := len(x)-1
    if result.PercentBValid[i] {
        fmt.Printf("relative position: %.4f\n", result.PercentB[i])
    }
    if result.BandwidthValid[i] {
        fmt.Printf("relative width: %.4f\n", result.Bandwidth[i])
    }
}
```

## 6. Integration and operational scenarios

### 6.1 Choose the information set, not just the indicator name

| Question                                                | Package and boundary                                                                 |
|---------------------------------------------------------|--------------------------------------------------------------------------------------|
| Dispersion and relative position around a rolling SMA   | `bbands`, includes the current observation                                           |
| Current or strictly preceding observed high/low extrema | `donchian`, explicit current-bar policy                                              |
| Gap-aware candle range and Wilder smoothing             | `atr`, not standard deviation                                                        |
| Exponentially weighted level                            | `ema`, not the arithmetic BBands center                                              |
| Exact anchored volume-weighted level                    | `vwap`, not rolling or unweighted                                                    |
| Previous completed session high/low/final close         | `sessionlevels`, explicit supplied partition                                         |
| General moments or train-only feature scaling           | `stats`; its published rounded moments cannot substitute the unrounded BBands kernel |

Keltner-style EMA/ATR channels are a different consumer formula, not an option
in this package. BBands includes the current observation in its own center and
width. For a threshold fixed before that observation use a previously admitted
window or a prior-only Donchian range as appropriate; do not call PercentB[t]
a prior-window breakout. A rounded PercentB of 0 or 1 is not a certificate of
exact equality to the mathematical boundary. A positive scale change preserves
the exact ratios (when the transformed input is represented exactly); translation
preserves exact PercentB but changes Bandwidth and can change its readiness.

### 6.2 Five checked scenarios

[example_test.go](../bbands/example_test.go) contains these offline pipelines.

| Example                          | Data and policy                                                                                       | Operational evidence                                                                                                            |
|----------------------------------|-------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| `ExampleCompute_squeeze`         | 44 synthetic session closes; Classic 20/2/0                                                           | Session 30 compression (BW 0.1049 vs prior minimum 0.1080); session 42 expansion (position 1.576, BW 0.0616 vs previous 0.0130) |
| `ExampleCompute_breakout`        | 24 synthetic energy observations; P=8, k=1.5, DDOF=0                                                  | Review bar 9 at PercentB 1.379 and bar 17 at -0.380 using external excess threshold 0.1                                         |
| `ExampleCompute_spreadMasks`     | 18 aligned historical WTI/Brent spot observations; P=3, k=2, DDOF=0; separate synthetic flat controls | Negative-mean stress has valid absolute bands/position but unavailable BW; positive flat control has valid zero BW              |
| `ExampleCompute_roundedBands`    | Three represented counter observations near 1e16; P=3, k=0.1, DDOF=0                                  | Identical displayed bands, PercentB=7.571068 and BW=1.885618e-17, both valid                                                    |
| `ExampleCompute_estimatorPolicy` | 24 synthetic one-minute p99 latency measurements; P=6, k=2                                            | Population upper 150.80 ms; sample upper 153.82 ms; actual p99 150 ms does not breach 152 ms budget                             |

The historical fixture records U.S. EIA daily [Cushing WTI](https://www.eia.gov/dnav/pet/hist/RWTCD.htm)
and [Europe Brent](https://www.eia.gov/dnav/pet/hist/rbrteD.htm) spot prices,
April 14 through May 7, 2020, on common published dates only. The basis is
formed by subtracting integer cents then dividing by 100 for binary64 USD/barrel.
It is a fixed retrospective fixture, not an authenticated as-of vintage, live
feed or executable arbitrage quote. On April 20, the basis is -54.34, center
-18.2167 and PercentB 0.147; BW is unavailable. On May 4, the center is 0.8067
and BW=2.5926 is defined. Do not treat the common-date join as proof of a
regular elapsed-time grid or of simultaneous source availability.

The other four scenarios use explicitly engineered data. The squeeze example
requires ten consecutive preceding *valid* widths, excludes the current width
from its reference minimum, and tests expansion only after a preceding squeeze.
The latency example compares descriptive bands to an externally chosen budget;
it does not estimate a percentile or future SLO coverage. The counter example
cannot recover integer resolution lost before conversion to binary64.

### 6.3 Consumer pipeline and replay

```text
source IDs / units / availability / gap policy (caller)
  -> admitted ordered values
  -> bbands.Compute / ComputeClassic
  -> check err (nil Result on any failure)
  -> independently gate bands, position, relative width
  -> original-index feature rows + policy/revision metadata
  -> caller-owned research / review thresholds / model release
```

This is data composition, not an import graph. If combining with other
indicators or matrix-based models, intersect only the masks needed by the
feature row and retain the original indices; do not independently compact
channels or fit on warmup placeholders. Keep the chosen P, DDOF, k, input unit,
source revision and availability policy with the report. If splitting training
and holdout, use only available prior observations for context; fit any
normalizer on training data only. A successful batch is not proof of source
finality. No snapshot ABI is provided; recompute from admitted history.

Run the canonical examples and the standalone synthetic settlement audit:

```sh
go test ./bbands -run '^ExampleCompute_' -count=1 -v
go run ./examples/bbands
```

The standalone [program](../examples/bbands/main.go) uses a separate synthetic
P=5, k=1.5, DDOF=0 replay and zero-based observation indices. Do not compare
its indices or settings with the Classic scenario's one-based session labels.
Neither two sigma nor a squeeze/expansion observation proves future coverage,
profitability or an executable decision.

## 7. Complexity and performance envelope

Let n be input length, P the period, and W=max(0,n-P+1). Validation and output
allocation are O(n). Centered recomputation is O(W*P) bounded-width arithmetic
operations. Each nonconstant window also performs a fixed number of interval
operations and, when needed, a bounded binary64 comparison search per channel.
In arbitrary-precision terms the operation cost depends on integer bit length:
input lattice integers need at most 2098 bits, sums and residuals add at most
Go-int-width bits, and squared sums have at most roughly 4400 bits for 64-bit
int. Exact midpoint comparisons also have bounded binary64-derived bit widths.

Result memory is O(n), with 43*n bytes of raw slice payload plus headers and
allocator overhead. Numeric workspace is O(1) with respect to n and P for
fixed Go int and binary64 domains; the wide integers use dynamically allocated
bounded storage. The fixed 512-element compact buffer is not resized by P.

`math/big` operations still allocate temporary backing storage in the hot
path despite reuse of workspace receivers. Benchmark `B/op` is total allocated
bytes per batch, not peak resident memory. The current batch implementation is not a low-allocation or O(n) rolling
recurrence. ComputeClassic has O(n) work only because its period is fixed at 20.
Every wrapper returns the full result and retains the same workspace cost.
Do not advertise real-time latency for arbitrary periods without measurement.

```sh
go test ./bbands -run '^$' -bench '^BenchmarkCompute' -benchtime=1x -benchmem
```

The benchmark matrix covers n=1e3,1e5,1e6 and P=14,64,512, plus a mixed-exponent
wide-path case. Setup is outside timing. A one-iteration result is a baseline
observation, not a statistically stable speed comparison.

## 8. Verification and pitfalls

The independent oracle uses `big.Rat` direct mean and centered residuals,
exact rational square-root detection and exact channel formulas for rational
roots, 8192-bit `big.Float` roots/ratios for irrational fixtures, and no production
helper. The finite precision oracle is a regression reference for the selected
fixtures, not a proof of rounding for all algebraic midpoints. Golden vectors use
a predeclared <=32 ULP bound for well-conditioned sqrt values; the selected
oracle fixtures use bit equality. Additional external tests cover exact
boundaries, subnormals, strict overflow, large offsets, sign and masks, eviction,
causality, ownership, cancellation, compact residual signs and accumulator
bounds, exact rational cancellation, midpoint ties, representation transitions,
power-of-two scaling, facade parity and fuzzed public input bits. All tests
use `package bbands_test`. Run `go test -race ./bbands`, `go vet ./bbands`,
`go test ./bbands -coverprofile=coverage.out` and the repository lint/security
gates; inspect a fresh per-file statement profile rather than quoting old CI.
No embedded
fixture, reflection, explicit panic or recover is used.

Do not subtract the displayed bands to reconstruct width. Do not infer zero
variance from rounded variance or collapsed price levels. Do not use one mask
for all channels. Do not infer mean sign from rounded Middle when it is zero.
Do not treat 0 as missing without checking its mask. Do not change P or DDOF
based on history length. Do not use an unvalidated current/incomplete bar.

See the package charter in [doc.go](../bbands/doc.go), executable examples and
[repository README](../README.md) for the ecosystem route.
