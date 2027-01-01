<!--
  File: docs/RV.md
  Package reference: github.com/lvlath/go/econometrics/rv
  Purpose: exact trailing realized variation, bipower variation and observed-regime evidence.
  Contract status: implemented; Method = rolling-rv-bpv-uncorrected-v1.
  Scope: externally scheduled log-return grids, batch measurement and causal composition.
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
-->

# RV - exact rolling realized and bipower variation

[Package charter](../econometrics/rv/doc.go) · [API](../econometrics/rv/api.go) · [Executable examples](../econometrics/rv/example_test.go) · [Composition](../examples/realized_regime.go) · [Tutorial](TUTORIAL.md#rv-foundations) · [FAQ](FAQ_%26_TIPS.md#rv-faq)

## 1. Choose the right evidence

`rv` measures variation **already observed** in a complete trailing window of a caller-scheduled return grid. Use it to describe a market regime, audit a realized-risk feed or construct a matured target for a forecast. It does not estimate a forecast, infer a price across a missing observation, or certify a jump. A positive excess is a diagnostic, sensitive to sampling frequency and microstructure noise, not an identified jump probability. The interpretation of bipower variation as continuous variation needs assumptions beyond this finite-window definition; see [Barndorff-Nielsen and Shephard (2004)](https://doi.org/10.1093/jjfinec/nbh001).

| Question | Owner | Distinction |
| --- | --- | --- |
| What was measured in the last complete hour? | `rv` | Observed uncentered variation, adjacent-product evidence and exact rounding. |
| What conditional variance is assigned to a future return? | [`gjrgarch`](GJRGARCH.md) | A lagged model-based conditional variance, not realized variation. |
| What hidden state is likely now? | [`hmm`](HMM.md) | Model posterior, not a substitute for observed returns. |
| What is the range of an OHLC bar? | [`atr`](ATR.md) | Price range in price units, not a sum of squared log returns. |
| How do two frozen forecasts compare on mature targets? | [`pairedloss`](PAIREDLOSS.md) | Common-mask losses, with separate coverage. |

One canonical measurement belongs in `econometrics/rv`, not a second implementation in `indicators`. HAR fitting, frequency selection, annualization, OHLC estimators and policy decisions belong outside this kernel. Do not add an observed RV to a GJR-GARCH estimate of the same volatility as if they represented independent sources of risk.

## 2. Public API and ownership

Import `github.com/lvlath/go/econometrics/rv`. `Method` is `rolling-rv-bpv-uncorrected-v1`; persist it with cadence, window, return units and source provenance. `MaxRows = 1 << 20` limits scheduled input rows, including gaps and warmup.

| Symbol | Contract and intended use |
| --- | --- |
| `Observation{EndNS, LogReturn, Valid, Reset}` | One interval `(EndNS-CadenceNS, EndNS]`, not an unstructured price record. `Valid` and `Reset` are explicit. |
| `Options{CadenceNS, Window}` | Positive int64 nanosecond cadence and at least two consecutive returns; zero Options is invalid. No defaults or duration multiplication. |
| `Compute(ctx, rows, opts) (*VariationResult, error)` | Full validation and full exact scan; one detached point per input index. Nil result on every failure. |
| `ComputeAt(ctx, rows, opts, i) (Point, error)` | Full Compute, then `At(i)`. Does not truncate the input at i. |
| `ComputeLast(ctx, rows, opts) (Point, error)` | Full Compute, then `Last()`. Final scheduled coordinate, even if unavailable. |
| `(*VariationResult).At(i) (Point, error)` | Constant-time copy; nil receiver or invalid current slice index is an error. |
| `(*VariationResult).Last() (Point, error)` | Constant-time final point of an already computed result; nil or empty result is an error. Never searches backward for Ready. |
| `(*VariationResult).IsNil() bool` | Pointer identity; safe for typed nil in an interface. Does not establish result integrity. |

`VariationResult.Options` is a value copy; `Points` belongs to the caller. A shallow copy of the result aliases its slice, but `At` and `Last` return scalar copies. Mutating input after return cannot mutate the result, and mutating the result does not change input. Independent calls may run concurrently on stable input; concurrent caller mutation is unsupported. A caller-mutated result is not an immutable certificate of the original scan. The accessor uses its current slice length. Reuse `Compute` and its accessors for multiple lookups: the Compute projections still cost the complete batch, including all earlier and later publication checks.

## 3. Time, units and readiness

The return at close k is the natural logarithm of the adjacent price ratio, in decimal fractions:

$$
r_k=\ln(P_k/P_{k-1}).
$$

A 1% simple return is `log(1.01)`, not `1` and not necessarily `0.01`. A log return supplied in percent must be divided by 100 exactly once before admission; basis points by 10,000. For a five-minute grid `Window=12` needs twelve adjacent returns, normally thirteen observed prices. `EndNS` is the scheduled coordinate, not the actual availability time. The first endpoint must be at least `CadenceNS`; later endpoints must increase by exactly the cadence. No alignment to an artificial epoch is required. Gaps and resets still require their scheduled rows.

| Status | Count | Four numeric fields | Consumer policy |
| --- | ---: | --- | --- |
| `Gap` | 0 | +0 | Missing observation; ignore its payload, including NaN and Inf. |
| `Warmup` | 1 to W-1 | +0 | Valid observation, insufficient contiguous history. |
| `Ready` | W | Independently rounded values, possibly +0 | Complete measured window. |

The numeric zero is not an availability marker. `Reset=true` discards history before the current row; a valid reset row starts at Count=1. A gap clears both sums, regardless of Reset. For example, with W=3:

```text
row       0       1       2       3       4       5       6       7
return    1      -2       0       3       ?       2       0       1
status    Warmup  Warmup  Ready   Ready   Gap     Warmup  Warmup  Ready
Count     1       2       3       3       0       1       2       3
                          [1 -2 0]                                [2 0 1]
                                  [-2 0 3]
```

A missing price at index k invalidates the return ending at k **and** the one ending at k+1. Never delete either interval or bridge the outage with a multi-interval return. For closed prices use `series.Validate` to admit the timestamps and `series.LogReturns` on each positive contiguous price run; map valid returns back to the original interval indices. Validate nonnegative grid origin separately. If a price is delayed, withhold the feature until every required close is available. `series` cannot supply an exchange release timestamp or infer a calendar. Do not present the first close of a session as a return without an eligible predecessor.

## 4. Mathematics and exact publication

For a Ready point i, the inclusive return interval is `[i-W+1,i]`. There are W squares and W-1 adjacent products, all inside the window.

$$
A_i=\sum_{j=i-W+1}^{i}r_j^2,\qquad C_i=\sum_{j=i-W+2}^{i}|r_j|\,|r_{j-1}|.
$$

![RV and bipower variation](https://latex.codecogs.com/svg.image?A%3D%5Csum%20r_j%5E2%2C%5Cquad%20B%3Dc%5Csum%20%7Cr_j%7C%7Cr_%7Bj-1%7D%7C%2C%5Cquad%20J%3D%5Cmax%280%2CA-B%29)

$$
c=\frac{884279719003555}{2^{49}},\qquad B_i=c C_i,\qquad J_i=\max(0,A_i-B_i).
$$

The coefficient is exactly the binary64 constant `0x1.921fb54442d18p+0`, not arbitrary-precision mathematical pi/2. Its 53-bit significand has three trailing zero bits, hence the reduced denominator 2^49. The Go numerator is derived from the untyped constant `c*2^49`, with no runtime exponent cast. The result publishes four independent nearest-even roundings:

| Field | Exact quantity | Units |
| --- | --- | --- |
| `Variance` | A | Squared return fractions (uncentered sum, not sample variance) |
| `Volatility` | sqrt(A) | Return fractions |
| `Bipower` | B | Squared return fractions |
| `PositiveExcess` | max(0,A-B) | Squared return fractions |

There is no W/(W-1) finite-sample correction, centering, division by W, or annualization. `Bipower` can exceed `Variance`; only the exact difference is clamped. Neither `math.Sqrt(point.Variance)` nor `math.Max(0, point.Variance-point.Bipower)` implements the publication law.

### 4.1 Exact products and rolling invariant

For finite binary64 x, let m be its unsigned significand and s its shift in minimum-subnormal units. Normals restore the implicit bit and use s=encodedExponent-1; subnormals use s=0. Both signed zeros map to zero.

$$
|x|=m2^{s-1074},\qquad |xy|=(m_xm_y)2^{s_x+s_y-2148}.
$$

The short significand product is at most 106 bits before its exact shift. The two `big.Int` sums use units of 2^-2148; no binary64 product is formed. The largest finite magnitude in minimum-return units is strictly below 2^2098. At most 2^20 terms implies both sums are strictly below 2^4216. They therefore need at most 4216 bits, or 66 64-bit words (528 bytes each) of magnitude payload on amd64. Wider publication scratch is still bounded: multiplication by the 50-bit numerator of c needs at most 4266 bits, shifting A by 49 at most 4265 bits, and positive subtraction no greater than shifted A. The denominator for B/J is 2^2197 before exact power-of-two reduction. These bounds exclude implementation capacity, allocator and object headers.

When a complete window slides one row, remove the old square **and** the old left-boundary pair before adding the new terms:

$$
A_i=A_{i-1}-r_{i-W}^2+r_i^2,\qquad C_i=C_{i-1}-|r_{i-W}r_{i-W+1}|+|r_{i-1}r_i|.
$$

`[1,-2,0,3]` with W=3 gives (A,C)=(5,2), then (13,0), not (13,2). With `[1,1,1]`, A=3 and B=2c>3; J is +0. Every subtraction removes an existing term from its nonnegative exact sum. On a reset or gap no old pair may survive. The kernel borrows the input at the guarded outgoing indices; it never allocates a ring sized by W.

### 4.2 Certified rounding of the root

Let N be the integer square sum, with A=N*2^-2148. A zero N returns +0. For positive N, let

$$
e=\left\lfloor\frac{\operatorname{BitLen}(N)-1}{2}\right\rfloor-1074.
$$

The exact root is in `[2^e,2^(e+1))`. Since Variance is checked first and rounds finite, -1074 <= e <= 511; both endpoints are exact finite binary64 powers. The implementation constructs them with `math.Ldexp(1,e)` and `math.Float64bits`, avoiding signed-to-unsigned exponent conversions. Positive finite binary64 codes are monotone, and each such binade contains at most 2^52 code intervals. Binary search requires at most 52 exact squared-candidate comparisons. It preserves a feasible lower endpoint and infeasible upper endpoint. After they are adjacent, compare `4*N` with the square of the sum of their exact integer magnitudes. The lower or upper candidate wins by that comparison; on equality choose the even low bit. This is a comparison to the **square of the midpoint**, not the midpoint of the squares.

The rational publications remove common powers of two before constructing the exact `big.Rat`, then use `Float64` once. For `[math.SmallestNonzeroFloat64,0]`, Variance is +0, while Volatility is the minimum positive subnormal. A concrete excess regression is `[1,0x1.c635c394f7663p-1,1]`: the two published A/B values coincide but the independently rounded J is `0x1.78195479f6929p-54`.

## 5. Admission, errors and cancellation

| Stage | Error/class and precedence |
| --- | --- |
| Context | `ErrNilContext`, then `ctx.Err()` (canceled/deadline exceeded). Typed-nil custom contexts are outside the supported domain. |
| Options | `ErrOptions` if Window<2 or CadenceNS<=0. |
| Input | `ErrNilInput` for nil; `ErrEmptyInput` for non-nil empty; `ErrLimit` for count/payload bounds. |
| Full row scan | `ErrGrid` then `ErrNonFinite` at each original row, in ascending order. The payload of a gap is ignored. |
| Ready publication | `ErrOverflow` if correctly rounded Variance or Bipower is +Inf. Root/excess are necessarily finite after finite A; order is A, root, B, J. |
| Accessors | `ErrNilResult` on nil receiver; `ErrIndex` for negative/out-of-range or empty slice. |

A late grid error wins over any earlier numerical window overflow because all input validation precedes output allocation and arithmetic. At a row, grid wins over nonfinite observed return; an earlier invalid payload still wins over a later invalid grid. Error witnesses name the original zero-based row and `EndNS`, `LogReturn`, `Variance` or `Bipower`. Classify via `errors.Is`, not diagnostic text. `ComputeAt` validates its index only after successful computation; `ComputeLast` likewise preserves all Compute failures. Every failed computation returns nil, and every failed projection/accessor returns `Point{}`. A valid finite input can still yield an infinite correctly rounded publication: `[MaxFloat64,0]` fails for W=2, succeeds as Warmup for W=MaxInt.

Context is checked at entry, before computation/allocation, before each block of up to 128 rows in both scans, before the root and at most every 16 search comparisons, then before returning the full result. Cancellation discards all output. These are logical work bounds, not real-time guarantees. Do not supply a custom context whose methods violate the context contract.

### Canonical computation stages

```text
admit context, options and resource bound
for each original row: poll; check time, then observed payload
allocate one Point per row; initialize exact A, C, count
for each row i:
    poll at block boundary
    if Reset or invalid: clear A, C, count
    if invalid: emit private Gap; continue
    if W <= n:
        if count == W: remove square at i-W and pair (i-W, i-W+1)
        add current square
        if count > 0: add pair (i-1, i)
    count = min(count+1, W)  # conceptual; the implementation increments only when count<W
    if count < W: emit private Warmup
    else: round exact A, sqrt(A), B, J in order; reject an infinite field
check context; publish the complete detached result, or nil on error
```

## 6. Complexity, resource admission and replay

Time is O(n) at fixed binary64/MaxRows bounds; each ready row also incurs bounded wide rational conversion and up to 52 exact root bisections plus midpoint resolution. Memory is O(n) detached output and a constant number of bounded wide temporaries. `Point` is 56 bytes on amd64: 56 MiB output payload at MaxRows, excluding input, scratch, allocation capacity and runtime overhead. Total allocation traffic can be considerably larger than retained output. No allocation or cadence multiplication depends on W; if W>n, the kernel still validates everything but only computes statuses and coordinates. All projected computations retain the same temporary memory cost as Compute.

Batch replay is causal on unchanged admitted inputs: appending a valid suffix leaves the successful prefix bitwise unchanged. For chunked processing, prepend up to W-1 original rows of preceding context (bounded by available history and the MaxRows admission limit), retaining flags and timestamps, and discard their overlap outputs. Do not truncate away a required reset or gap; do not reconstruct state from rounded fields. If W>MaxRows no ready window is possible under this batch contract. When overlap exceeds the row limit, choose a smaller legal new payload or use the original complete batch; no streaming/snapshot guarantee is provided. A malformed future suffix can make a full call fail; prefix invariance is not a promise of partial-result recovery.

## 7. Runnable example and research boundary

This compact complete program demonstrates the left-pair removal and reuse of the result. It uses deliberately small dimensionless values to make the arithmetic visible; the package examples use more realistic engineered market data.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/econometrics/rv"
)

func main() {
    rows := []rv.Observation{
        {EndNS: 1, LogReturn: 1, Valid: true},
        {EndNS: 2, LogReturn: -2, Valid: true},
        {EndNS: 3, LogReturn: 0, Valid: true},
        {EndNS: 4, LogReturn: 3, Valid: true},
    }
    result, err := rv.Compute(context.Background(), rows, rv.Options{CadenceNS: 1, Window: 3})
    if err != nil { fmt.Println(err); return }
    first, err := result.At(2)
    if err != nil { fmt.Println(err); return }
    last, err := result.Last()
    if err != nil { fmt.Println(err); return }
    if first.Status != rv.Ready || last.Status != rv.Ready { return }
    fmt.Printf("first A=%.0f B=%.6f\n", first.Variance, first.Bipower)
    fmt.Printf("last A=%.0f B=%.6f J=%.0f\n", last.Variance, last.Bipower, last.PositiveExcess)
}
```

Expected:

```text
first A=5 B=3.141593
last A=13 B=0.000000 J=13
```

The six executable examples cover treasury monitoring, a shock entering/leaving the window, oscillation versus isolated price movement, session cutover, matured-label evaluation and recovery of a stale-data dashboard using 37 synthetic closing prices. The flat [realized_regime scenario](../examples/realized_regime.go) composes actual `series`, `rv` and `pairedloss` APIs. It uses 145 synthetic closes, a training-only baseline, two missing return intervals and an explicit evaluation cutoff. On that fixture, persistence loses to the frozen baseline; this is intentionally not a demonstration of predictive success.

```text
closed prices and availability ──► series.Validate / LogReturns
                                           │
                                           ▼
                                  original return grid
                                           │
                                           ▼
                                   rv.Compute (past W)
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    ▼                                             ▼
          feature at decision t                         target ending t+H
        (available history only)                       (matured separately)
                    │                                             │
                    ▼                                             ▼
           frozen candidate / baseline ─────────────► common target mask
                                                               │
                                                               ▼
                                                     pairedloss.Score
```

For a regimes23-style consumer using W=12 and a five-minute cadence, the past window ends at t, while the target is the next disjoint hour `(t,t+60m]`, not a retrospective target at t. Fix units once and compute actual availability separately from EndNS. Preserve episode identity, source revision, instrument, session, feature readiness and label maturity. A private adapter is responsible for converting real closes and binding issue time; this library does not alter that application.

### Regime ablation protocol

Before opening holdout data, register the same forecast target, horizon, time split, feature transformations, model training cutoff, evaluation and risk thresholds for three variants: baseline; baseline plus past RV; baseline plus past RV and PositiveExcess. Use the same matured common cohort and separately report scheduled, ready, actual and paired denominators. Compare forecast loss and paired differences, high-cost episodes and missingness; estimate uncertainty with predeclared calendar blocks preserving overlapping horizons. A positive diagnostic is not a trading decision. Insufficient independent history, unresolved availability or inadequate coverage blocks claims of economic usefulness. Do not optimize a model and claim success on the same reused holdout.

## 8. Verification and performance

```sh
go test ./econometrics/rv -count=1
go test -race ./econometrics/rv -count=1
go test ./econometrics/rv -coverprofile=rv.cover -count=1
go tool cover -func=rv.cover
go vet ./econometrics/rv
golangci-lint run ./econometrics/rv/...
go test ./econometrics/rv -run '^Example' -count=1 -v
go run ./examples/verify.go -only realized_regime -repeat -race
go test ./econometrics/rv -run '^$' -bench BenchmarkCompute -benchmem -benchtime=1x
```

Tests live in `package rv_test`. The independent oracle rebuilds each complete window using `big.Rat.SetFloat64` and verifies the root's rounding cell against exact squared midpoints of `math.Nextafter` neighbors, including parity. Regression checks cover all admitted root binades, exact c scaling, underflow/midpoint/overflow boundaries, sign and power-of-two scaling, gap/reset/left-pair laws, resource admission, accessors, ownership, cancellation, chunk replay and concurrent calls. Coverage is a statement gate (92% for the package and every instrumented file), not a proof of correct mathematics. Benchmarks separate input and Ready denominators, include n=288, 10,080 and MaxRows, W=12, 288 and MaxInt, and normal/mixed exponents and gap regimes. `ns/ready` is the full invocation cost divided by the number of ready rows, not a separately timed root kernel. Report actual Go version, architecture, CPU, repetitions, allocation bytes/counts and readiness; do not infer live-service latency or economic usefulness from a single microbenchmark.
