<!-- SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
Repository: github.com/lvlath/go | Package: sortino -->

# Sortino: target-relative downside RMS

[Package GoDoc](../sortino/doc.go) · [Executable examples](../sortino/example_test.go) · [Risk audit scenario](../examples/sortino/main.go)

[Tutorial](TUTORIAL.md#11ad-sortino-foundations-target-relative-downside-risk) · [FAQ](FAQ_%26_TIPS.md#13ac-sortino-faq-full-count-downside-and-reporting) · [Documentation index](README.md)

## Contents

- [Purpose and scope](#purpose-and-scope)
- [Public API](#public-api)
- [Mathematics](#mathematics)
- [Numerical implementation and guarantees](#numerical-implementation-and-guarantees)
- [Admission and publication](#admission-and-publication)
- [Executable usage](#executable-usage)
- [Five operational scenarios](#five-operational-scenarios)
- [Verification and benchmarks](#verification-and-benchmarks)
- [Integration pitfalls](#integration-pitfalls)

## Purpose and scope

Sortino measures arithmetic mean excess return over a caller-specified minimum acceptable return (MAR), divided by the root mean square of the negative excesses **over all admitted observations**. Unlike Sharpe, positive excursions from MAR are not penalized in the denominator; unlike drawdown, the metric does not depend on the chronology of paired observations. These metrics are complementary, not substitutes for each other. Sortino is neither a tail-quantile estimator nor a guarantee of profit or absence of risk.

The v1 batch kernel accepts aligned, finite simple period-return fractions and their target fractions. For example, `0.01` is 1% per observation period. Both positive and negative finite values are admissible numerically. The caller is responsible for economic validity, consistent period lengths, calendar, fees, missing bars, as-of availability, and alignment. For price inputs, use `series.SimpleReturns` according to its contract first, and pass only aligned valid periods. The Sortino package does not import `series`, `sharpe`, or `drawdown`.

### Select the metric by the risk question

| Metric                  | Numerator / denominator                      | Time-order sensitivity                              | Undefined boundary                                  |
|-------------------------|----------------------------------------------|-----------------------------------------------------|-----------------------------------------------------|
| Sortino                 | Mean excess over MAR / full-count lower RMS  | Invariant under paired permutations                 | Empty or no exact negative excess                   |
| [Sharpe](SHARPE.md)     | Mean excess over funding / centered total SD | Invariant under paired permutations                 | Fewer than two periods or constant exact excess     |
| [Drawdown](DRAWDOWN.md) | Relative loss from an attained equity peak   | Chronological; witness and recovery depend on order | Not a ratio of moments; see its equity-domain rules |

A higher Sortino is not universally better evidence of safety. A return
strategy with a rare tail loss can have an undefined or optimistic sample
score until the loss arrives. Use consistent period definitions, target policies
and net-return conventions; assess path risk, dependence, liquidity and capital
constraints separately. No thresholds, trade direction or risk-limit approval
are inferred by this package.

## Public API

```go
import "github.com/lvlath/go/evaluation/sortino"

// Options{} disables annualization.
// The target is an explicit series, even if it is a zero or constant MAR.
result, err := sortino.Compute(ctx, returns, targetPerPeriod,
    sortino.Options{PeriodsPerYear: 12})
```

`Compute` is the canonical facade. Both wrappers return the same complete
artifact and error, without copying input or selecting a different estimator.

```go
func Compute(ctx context.Context, returns, targetPerPeriod []float64, opts Options) (*Result, error)
func ComputeDefault(ctx context.Context, returns, targetPerPeriod []float64) (*Result, error)
func ComputeWithAnnualization(ctx context.Context, returns, targetPerPeriod []float64, periodsPerYear float64) (*Result, error)
func (r *Result) IsNil() bool
```

| Facade                     | Policy                       | When to use                                           |
|----------------------------|------------------------------|-------------------------------------------------------|
| `Compute`                  | Caller supplies `Options`    | Configurable report or pipeline                       |
| `ComputeDefault`           | `Options{}` (K=0)            | Same-period comparisons without scaling               |
| `ComputeWithAnnualization` | `Options{PeriodsPerYear: K}` | Explicit caller-selected frequency; K=0 is also legal |

No additional mode, DDOF, scalar-MAR overload, stream, snapshot or implicit
target is introduced. `Options{}` does not construct a zero target. Supply a
vector of matching length even if the intended MAR is zero or constant.

| Field                    | Contract                                                                                                      |
|--------------------------|---------------------------------------------------------------------------------------------------------------|
| `Options.PeriodsPerYear` | Finite K >= 0; either signed zero disables annualization. Positive fractional K is allowed.                   |
| `Result.Value`           | Correctly rounded per-period Sortino if `Valid`; otherwise +0.                                                |
| `Result.Annualized`      | Independently rounded exact ratio times sqrt(K) if `AnnualizedValid`; otherwise +0.                           |
| `Result.Valid`           | True exactly when the admitted nonempty sample has a strictly negative exact excess and computation succeeds. |
| `Result.AnnualizedValid` | On success, equivalent to `Valid && K > 0`.                                                                   |
| `Result.Reason`          | `""` for defined results; `ReasonInsufficient` or `ReasonZeroDownside` otherwise.                             |
| `Result.Count`           | Number of all admitted pairs, not the number of shortfalls.                                                   |

`(*Result).IsNil()` is nil-safe, structurally implements `core.Nilable` without importing `core`, and reports pointer nilness, not statistical validity. A successful result owns scalar fields only; no input alias or retained workspace. Independent calls on immutable inputs are safe concurrently. Mutating a slice during computation is not supported. The caller owns the returned result and may copy or mutate it after return.

### Successful status versus failure

| Admitted input / output policy           | Value     | Annualized      | Valid | AnnualizedValid | Reason          | Count |
|------------------------------------------|-----------|-----------------|-------|-----------------|-----------------|-------|
| n=0, any valid K                         | +0        | +0              | false | false           | `insufficient`  | 0     |
| n>0, all exact excess >=0                | +0        | +0              | false | false           | `zero_downside` | n     |
| B>0, K=0                                 | RN64(S)   | +0              | true  | false           | empty string    | n     |
| B>0, K>0, both required outputs in range | RN64(S)   | RN64(S sqrt(K)) | true  | true            | empty string    | n     |
| Any observed error                       | no Result | no Result       | —     | —               | —               | —     |

`RN64` denotes nearest-even binary64 rounding with canonical positive zero.
`ReasonInsufficient` and `ReasonZeroDownside` are stable machine reason codes,
not errors. `IsNil()` is false for either undefined result. A nonzero exact
score that rounds to +0 is valid; positive K can restore a representable
annualized value even when Value rounds to zero. A manually constructed zero
Result is not evidence that a computation ran.

## Mathematics

Define exact excess `e[i] = returns[i] - targetPerPeriod[i]`. For `n > 0`, set `A = sum(e[i])`, `B = sum(min(e[i], 0)^2)`.

![Sortino](https://latex.codecogs.com/svg.image?S_D%3D%5Cfrac%7B%5Cbar%7Be%7D%7D%7B%5Csqrt%7B%5Cfrac%7B1%7D%7Bn%7D%5Csum_i%5Cmin%28e_i%2C0%29%5E2%7D%7D)

Equivalently, `S = A / sqrt(n*B)` when `B > 0`. Do not divide B by the count of negative excesses; do not center the negative observations about a mean; do not apply Bessel's correction. For `e = [-1, 0, 0, 3]`, the mean and downside RMS are both 0.5 and the ratio is 1. The incorrect negative-only RMS gives 0.5 instead.

For `e[i] = -c` with `c > 0`, `A=-n*c` and `B=n*c*c`, so `S=-1`, even for n=1. More generally, Cauchy-Schwarz gives `-1 <= S` because `A >= -sum(abs(negative excesses)) >= -sqrt(n*B)`. No artificial clamp implements this bound. There is no universal mathematical upper bound: an arbitrarily small negative excess can coexist with positive mean excess. The exact finite-output range still applies.

For empty samples the metric is undefined (`insufficient`). For nonempty samples without negative exact excess it is undefined (`zero_downside`), even when the mean is positive. Neither case is infinity or a ranking score of zero. If B > 0 and A = 0, the result is instead a **defined** positive zero.

### Golden vectors (mathematical excesses)

| Returns / target (fractions, unless shown as excess) |   K | Expected result                                          |
|------------------------------------------------------|----:|----------------------------------------------------------|
| e=[-1,2]                                             |   0 | S=1/sqrt(2), valid                                       |
| e=[-2] or [-2,-2]                                    |   0 | S=-1 exactly                                             |
| e=[1,2] or [0,0]                                     |  12 | `zero_downside`, both flags false                        |
| e=[-1,1]                                             |  12 | Value=Annualized=+0, both flags true                     |
| e=[-1,0,0,3]                                         |   0 | S=1 (all four observations count)                        |
| r=[2,2], t=[3,0]                                     |   0 | S=1/sqrt(2) (target affects both moments)                |
| r=[Max,-Max], t=[-Max,Max]                           |   0 | S=+0, valid, despite unrepresentable individual excesses |
| e=[-1,2]                                             |   8 | Annualized=2 exactly                                     |
| r=[], t=[]                                           |   0 | `insufficient`, Count=0                                  |

Max is `math.MaxFloat64`. Mathematical notation e here denotes known exact
excesses; it is not a recommendation to subtract arbitrary input slices in
float64 before invoking Sortino. Decimal literals in Go are themselves
rounded to binary64; the kernel preserves the represented operands, not the
unavailable pre-conversion decimal source.

### Annualization

![Annualization](https://latex.codecogs.com/svg.image?S_{annual}%3DS_D%5Csqrt%7BK%7D)

`AnnualizationIIDScaling` is the stable convention label `iid_scaling_assumed`. K is selected explicitly by the caller; the square-root rule does not test independence, correct serial dependence, compound simple returns, or infer a calendar. For dependent or heteroskedastic returns, treat the annualized score as a reporting convention rather than a calibrated annual risk estimate. `Value` is never rescaled after it has been rounded. Even under independent
identically distributed returns, the lower partial moment of aggregated returns
is not generally K times the single-period lower partial moment; the convention
is not a theorem about the distribution of annual compounded returns. K can be
fractional and positive; `K=1` is an explicit identity scaling request, not the
same availability policy as K=0. If either exact output magnitude exceeds
MaxFloat64, neither output is returned.

## Numerical implementation and guarantees

Binary64 inputs are interpreted exactly, not as idealized decimal literals. Every finite input x is `I(x)*2^-1074` for an integer `I(x)`. Decode sign, exponent, fraction and the implicit normal bit. With `d[i]=I(r[i])-I(t[i])`, accumulate exact integer `P=sum(d[i])` and `Q=sum(min(d[i],0)^2)` in a single pass. Strip trailing powers of two before squaring and restore them on the square; this reduces work for ordinary financial inputs without losing information. Equal pairs take a zero-contribution path after finiteness validation.

The common scale cancels: `S = sign(P)*sqrt(P^2/(n*Q))`. For positive K, decode `K=I(K)*2^-1074`; the annual square is `P^2*I(K)/(n*Q*2^1074)`. No binary64 excess, square, mean, RMS, or intermediate ratio need be materialized. Thus, paired opposite MaxFloat64 excesses cancel exactly and a nonzero downside smaller than a representable float remains nonzero. Summation and paired permutation are bit-invariant, subject to valid inputs and uncanceled execution.

### Exact accumulation pipeline

```text
finite (r_i, t_i)                caller-owned aligned operands
          |
          v
I(r_i), I(t_i)                   signed integer units of 2^-1074
          |
          v
 d_i = I(r_i) - I(t_i)           exact, even if floating difference overflows
          |
          +-- all pairs -------> P += d_i
          |
          +-- d_i < 0 ---------> Q += d_i^2 (factor trailing powers of two first)
          |
          v
 n > 0, Q > 0?                  classify only after finite input scan
          |
          v
 N=P^2, D=nQ                    positive rational denominator
          +--------------------> exact signed root -> Value
          +-- K > 0 -----------> exact signed root of K*N/D -> Annualized
```

No separate floating mean or RMS is published. A tiny negative excess always
contributes positive exact lower-square mass; neither epsilon nor a rounded
RMS can redefine its status. Permuting the matched pairs cannot change exact P,
Q or n; permuting returns alone changes the target coupling and may change S.
Repeating the entire matched batch leaves S invariant because all three
quantities scale by the repetition count. Padding zero-excess observations
changes n and may change S; zero-excess rows are not disposable warmup cells.

### Correct rounding

For a nonzero rational square N/D, determine its exact binary exponent by bit lengths and an integer comparison; the square root exponent is floor(log2(N/D)/2). Choose the output spacing `2^u`, where `u=max(exponent-52,-1074)`. Form exact scaled integers a,b such that `a/b = (N/D)*2^(-2*u)`. The floor significand is `q=floor(sqrt(floor(a/b)))`. Compare `4*a` to `b*(2*q+1)^2`:

- Below midpoint: retain q.
- Above midpoint: increment q.
- Exactly midpoint: increment only when q is odd (ties to even).

Rescale the integer with `math.Ldexp`, applying the sign only to nonzero output. The significand fits exactly in binary64. Carry at a binade boundary and the normal/subnormal transition use the same rule. Exact output magnitudes greater than `math.MaxFloat64` return `ErrOverflow` before rounding; this includes exact values just above MaxFloat64 that would otherwise round back down. Underflow to canonical +0 is successful. Both outputs are rounded independently; any requested output overflow rejects the entire result. For finite defined results the numerical error relative to the exact real result is the nearest-even binary64 rounding error (at most half the local spacing); exact ties obey even parity. Compared with a correctly rounded binary64 reference the bound is 0 ULP.

### Integer shift and midpoint invariants

With `N>0` and `D>0`, bit lengths first bracket `floor(log2(N/D))` within one;
one exact shifted comparison selects the exponent. Arithmetic right shift by
one implements floor division for negative odd exponents. After rejecting
root binades above 1023, `u=max(exponent-52,-1074)` lies in `[-1074,971]`.
The exact squared-root grid scaling is therefore:

| Grid | Numerator a              | Denominator b         | Shift magnitude |
|------|--------------------------|-----------------------|----------------:|
| u<0  | N shifted left by 2*(-u) | D                     |    at most 2148 |
| u>=0 | N                        | D shifted left by 2*u |    at most 1942 |

The sign branch establishes a nonnegative shift magnitude, which is converted
to `uint` **before** doubling. Both magnitudes fit even on 32-bit Go; do not
convert a signed multiplication or an unchecked negative exponent to uint.
No new range approximation is introduced. The u=0 branch performs a zero
shift. At exponent 1023, compare a against b times the squared all-ones
53-bit significand before rounding; roots in a higher binade have already
failed. Lower binades are inside the strict finite range.

Since `q^2 <= a/b < (q+1)^2`, the nearest lattice decision can be made by
comparing a/b with `(q+1/2)^2`. Multiplying by positive 4b gives the exact
integer comparison above. Neither integer quotient truncation nor the floor
square root changes the lower lattice point. The largest rounded significand
is at most 2^53 (including exact carry); it is exactly representable before
`Ldexp`. The scale is a legal binary64 grid, including subnormal spacing.
The sign is applied only to nonzero output. These properties cover the entire
finite-input domain, not just ordinary financial magnitudes.

### Complexity and storage

All finite binary64 coefficients have at most 2098 bits, differences at most 2099 bits, and squared differences at most 4198 bits. For a machine `int` length with at most 63 magnitude bits, P has at most 2162 bits and Q at most 4261 bits. Base squared-ratio numerator and denominator are bounded by 4324 bits; the annual numerator by 6422 bits and annual denominator by 5398 bits. Final scaling shifts are bounded by binary64's exponent grid. These are conservative upper bounds, not per-observation storage allocations. A fixed number of reusable `big.Int` scratch values and accumulators is used. Space is O(1) in n for fixed binary64 and machine-int widths, time O(n) bounded-width arithmetic steps, with operand-width-dependent integer multiplication, division and square-root costs. Exact arithmetic has a higher constant cost than an approximate float-only loop. No O(n) auxiliary history, sorting, or second input scan.

## Admission and publication

```mermaid
flowchart TD
    A[Compute] --> B[Context then options then shape]
    B --> C[Single scan: poll, validate pair, accumulate exact P and Q]
    C --> D{n = 0?}
    D -->|yes| E[insufficient]
    D -->|no| F{Q = 0?}
    F -->|yes| G[zero_downside]
    F -->|no| H[Round base ratio; annual ratio if requested]
    E --> I[Final cancellation check]
    G --> I
    H --> I
    I --> J[Publish complete Result]
    B -->|error| X[nil, error]
    C -->|error| X
    H -->|overflow| X
    I -->|canceled| X
```

```text
validate context, K, equal lengths
P = Q = 0
for i in [0,n):
    if i % 1024 == 0: check context
    validate finite returns[i], then target[i]
    d = integer_units(returns[i]) - integer_units(target[i])
    P += d
    if d < 0: Q += d*d
result = {Count: n, Value: +0, Annualized: +0, flags: false, Reason: ""}
if n == 0: result.Reason = insufficient
else if Q == 0: result.Reason = zero_downside
else:
    result.Value = round_signed_root(P*P/(n*Q), sign(P))
    result.Valid = true
    if K > 0:
        result.Annualized = round_signed_root(K*P*P/(n*Q), sign(P))
        result.AnnualizedValid = true
check context before publication
return detached result (any failure returns nil, error)
```

| Priority | Failure                                                    | Identity                                          |
|----------|------------------------------------------------------------|---------------------------------------------------|
| 1        | Nil context interface                                      | `ErrNilContext`                                   |
| 2        | Canceled/deadline context                                  | `ctx.Err()`                                       |
| 3        | Nonfinite or negative K                                    | `ErrInvalidOption`                                |
| 4        | Different input lengths                                    | `ErrShape`                                        |
| 4        | Nil slice versus nonempty counterpart                      | Both `ErrShape` and `ErrNilInput` via `errors.Is` |
| 5        | Nonfinite return or target (ascending index; return first) | `ErrNonFinite` wrapped with offending index       |
| 6        | Exact required output outside finite range                 | `ErrOverflow`                                     |

Nil and non-nil empty slices are equivalent for zero-length batches. Context is polled at admission, at index 0 and every 1024 pairs, and before publication. During scanning a concurrent cancellation and another failure follow the first observed failure. Undefined classification happens only after validation, so a late NaN never hides behind `zero_downside`. The contract requires a usable context implementation; arbitrary typed-nil or broken custom context implementations are not inspected with reflection.

### Error handling and ownership in services

Treat an error as failure to produce a report, then interpret analytical
availability separately. `ErrShape` and `ErrNilInput` may both match the same
error; use `errors.Is`, not string inspection or equality on wrapped errors.
`ErrNonFinite` identifies the offending pair by index. Cancellation is a
cooperative boundary, not a hard real-time limit; no partial prefix is
returned. A final poll gates even an empty/undefined successful publication.
A failure already observed during arithmetic or input scanning returns directly.

Keep read-only snapshots of both slices for the call. Independent calls may
run concurrently against stable inputs, including overlapping slices. Results
contain only scalars and immutable strings, so a value copy is sufficient for
independent mutation. No internal state is available for merging ratios or
restarting a batch; recompute from the admitted history after revisions.

## Executable usage

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/lvlath/go/evaluation/sortino"
)

func main() {
    returns := []float64{-0.01, 0.02, 0.01, 0.005}
    target := []float64{0.002, 0.003, 0.002, 0.002}
    result, err := sortino.Compute(context.Background(), returns, target,
        sortino.Options{PeriodsPerYear: 12})
    if err != nil { log.Fatal(err) }
    if !result.Valid {
        fmt.Println("undefined:", result.Reason)
        return
    }
    fmt.Println("per period:", result.Value, "observations:", result.Count)
    if result.AnnualizedValid {
        fmt.Println("annual:", result.Annualized, sortino.AnnualizationIIDScaling)
    }
}
```

The code above uses a variable MAR and prints only defined numerical values.
For the same policy with less boilerplate, use `ComputeWithAnnualization(ctx,
returns, target, 12)`. For a per-period report use `ComputeDefault`. Always
check `err`, then the validity flags.

### Prepare inputs from observed levels

`series.SimpleReturns(levels)` returns a length-preserving `*series.TransformResult`.
Index 0 is invalid warmup; each later valid cell corresponds to the interval
between original adjacent levels. The caller must verify that those intervals
match the MAR intervals and have appropriate time units. A missing price or
period is not a zero return. The metric is exact for the represented return
fractions supplied to it; it cannot undo rounding in upstream return conversion.
For annual interest quotes, apply the appropriate documented day-count or
compounding convention outside Sortino. Do not divide by an inferred 252 or
365 inside the metric.

```text
caller admitted NAV / price levels -> series.SimpleReturns -> Values + Valid
caller matched MAR and period IDs -----------------------------> aligned pairs
aligned valid pairs -> sortino.Compute -> flags / reason / Count / values
                                                |
                                    external comparable-report policy
```

The arrows describe caller composition. Sortino's production imports are
standard library only (`context`, `errors`, `fmt`, `math`, `math/big`); it
imports neither `series` nor `core`, `stats`, `matrix`, `sharpe` or `drawdown`.

## Five operational scenarios

These checked `Example...` functions in [example_test.go](../evaluation/sortino/example_test.go)
are complete offline workflows, not performance forecasts. The outputs below
are rounded for display only; the public results themselves are nearest-even
binary64. Engineered financial data are not exchange or fund history.

| Example suffix       | Regime  | Operational use                                                             |
|----------------------|---------|-----------------------------------------------------------------------------|
| `shortVolatility`    | Medium+ | Compare premium-selling books with/without tail hedges                      |
| `floatingInflation`  | Medium+ | Compare nominal portfolio returns against realized CPI and a fixed hurdle   |
| `equalMeanTailAudit` | Medium  | Compare equally profitable source ledgers with different loss concentration |
| `zeroDownside`       | Special | Prevent unavailable scores from entering an automated ranking               |
| `onboarding`         | Special | Separate mathematical validity, feed admission and release eligibility      |

### Options tail protection

A twelve-month synthetic settlement ledger accounts for premiums, option
payouts, execution costs, hedge premiums and receipts on a common hypothetical
collateral base. An August shock produces the largest downside. The committee
compares the same MAR vector across both books.

| Book     | Shortfalls | Worst excess | Per-period | Scaled K=12 |
|----------|-----------:|-------------:|-----------:|------------:|
| Unhedged |          1 |       -5.44% |    -0.1088 |     -0.3768 |
| Hedged   |          3 |       -1.02% |     0.1216 |      0.4212 |

Protection can increase the frequency of modest shortfalls while reducing
large losses. The score measures the particular observed sample, not the
optimal hedge or a guarantee that the next shock will be covered. Review
margin, liquidity, path drawdown and tail stress before making a release decision.

### Floating inflation mandate

The frozen example uses BLS CPI-U, all items, U.S. city average, not seasonally
adjusted, series CUUR0000SA0, Dec 2023 through Dec 2024. The 13 levels form 12
monthly targets via `(CPI[i+1]-CPI[i])/CPI[i]`. The historical CPI source is
[the BLS table](https://www.bls.gov/regions/mid-atlantic/data/consumerpriceindexhistorical_us_table.htm);
the portfolio return vector and fixed 0.4% monthly hurdle are illustrative.
The annual index change is 2.89%, not a MAR applied to each month.

| Mandate      | Shortfalls | Per-period | Scaled K=12 |
|--------------|-----------:|-----------:|------------:|
| Realized CPI |          2 |     4.4061 |     15.2631 |
| Fixed budget |          3 |     0.8189 |      2.8368 |

The two scores answer different economic questions; the higher score does not
prove that a manager improved. Actual CPI releases arrive after the measured
month. A retrospective audit may use realized values, but an ex-ante feature
must use only an admitted target known at the decision time. Arithmetic excess
`return-inflation` is not the exact geometric real return `(1+r)/(1+i)-1`.

### Equal-mean manager audit

Both synthetic source ledgers sum to 620 bp of arithmetic excess against the
same monthly hurdle. Distributed losses (four months) give 1.7593; a single
concentrated loss gives 0.8949. Equal source-integer totals do not imply equal
binary64 sums after conversion. The committee ranks defined scores on the same
periodic scale and retains the first candidate on equal published scores. This
is a review shortlist, not a proof of manager skill. No K is requested.

### No observed downside and onboarding

After 12 synthetic daily periods above or at MAR, the zero-downside example
excludes the sample with reason `zero_downside`. The next admitted shock gives
a defined score of -0.1261. The onboarding example reports `insufficient` at
zero observations, -1.0 (valid but not release-eligible) after the first loss,
shape failure for a missing benchmark and a valid 0.1998 after 12 complete
months. The minimum-history policy remains in the consumer; it is not a
hidden algorithmic minimum.

### Standalone risk report

[examples/sortino/main.go](../examples/sortino/main.go) evaluates three synthetic
net monthly bp ledgers against one matched floating MAR, prints shortfall
counts/worst deviations, reports independent annualization when requested and
selects a due-diligence candidate only from defined scores with sufficient
observations. A series with no negative excess is excluded, not awarded an
infinite rating. All inputs and policy choices are visible in the program.

```text
Synthetic monthly audit; K=12 convention=iid_scaling_assumed
unhedged short volatility (n=12 shortfalls=1 worst=-1120bp): per-period=+0.043817 annual=+0.151786 eligible=true
defined-risk spread (n=12 shortfalls=1 worst=-300bp): per-period=+0.375278 annual=+1.300000 eligible=true
all observed above target (n=12 shortfalls=0 worst=0bp): NA (zero_downside); excluded
Due-diligence candidate: defined-risk spread (+0.375278)
Review drawdown, tail concentration, liquidity, margin and dependence separately; no trade is implied.
```

## Verification and benchmarks

```sh
go test ./sortino -run '^Example' -v
go run ./examples/sortino
go test ./sortino -run '^$' -bench BenchmarkCompute -benchmem
go test ./sortino -run '^$' -fuzz FuzzCompute -fuzztime 10s
```

The oracle uses exact `math/big.Rat` mean and second lower moment, independent
8192-bit `big.Float.Sqrt`, and exact neighbor-midpoint certification. All tested
outputs must match bit-for-bit. Tests cover strict overflow, cancellation,
subnormal restoration by annualization, tie rounding and metamorphic exact
transforms. No embedded fixtures are required. The power-of-two sweep checks
all 2098 positive binary64 powers from 2^-1074 through 2^1023; the grid-sign
regression checks even and odd midpoint decisions around 2^51, 2^52 and 2^53,
including a base-to-annual grid transition. All tests call public APIs in
`package sortino_test`; shared fixtures and oracle helpers live in
`test_helper_test.go`.

```sh
go test ./sortino -count=1 -coverprofile=coverage.out
go tool cover -func=coverage.out
go test -race ./sortino -count=1
go test ./...
go test -race ./...
go vet ./...
golangci-lint run
govulncheck ./...
```

Require at least 92% statement coverage overall and per executable production
file; `doc.go` and `errors.go` contain no instrumentable function bodies.
Coverage does not prove every branch combination. Verify on the selected module
revision and actual Go toolchain, and consult CI/coverage results instead of
assuming a historical run passed. Do not suppress numeric warnings to satisfy
lint. Preserve exact midpoint/overflow oracles when changing integer shifts.

`BenchmarkCompute` measures full admission and exact accumulation for mixed
MAR at n=1,000, 100,000 and 1,000,000, plus a full-width exact-excess workload
at n=1,000. Fixture construction is outside timed work. Use `-benchmem` and
record Go/OS/architecture, CPU, workload, K and ns/op, B/op, allocs/op. Big-int
cost depends on operand width and machine; no universal latency or allocation-free
claim is made. The kernel's O(1) workspace excludes caller-owned input arrays,
upstream time-grid admission, return conversion, reporting and serialization.

## Integration pitfalls

- Do not pass prices, log returns, percent points, or mixed period lengths as simple fractions.
- Do not infer a zero target from nil when returns are nonempty. Construct a same-length target explicitly.
- Do not pre-subtract a float64 excess array: subtraction can erase information or overflow before Sortino sees the inputs.
- Do not use Sharpe's centered variance or DDOF, and do not replace downside with maximum drawdown.
- Do not treat a positive ratio as proof of a safe strategy. A short sample can miss rare severe losses, and an undefined ratio may still describe risky exposure.
- Never rank `Value` without checking the error and `Valid`, nor `Annualized` without `AnnualizedValid`.
- Pair permutations preserve Sortino, but not drawdown; a causal workflow must still preserve time alignment and prevent look-ahead.

## Related references

- [Package charter](../evaluation/sortino/doc.go), [API](../evaluation/sortino/api.go), [numeric rounding](../evaluation/sortino/rounding.go) and [tests](../evaluation/sortino/precision_test.go).
- [Series](SERIES.md), [Sharpe](SHARPE.md), [Drawdown](DRAWDOWN.md), [ACF](ACF.md) and [PACF](PACF.md) for complementary data preparation and risk diagnostics.
- [TradingView Sortino definition](https://www.tradingview.com/support/solutions/43000681697-sortino-ratio/) for terminology; the implemented denominator, statuses and rounding are defined by the package charter, not by an external platform's undocumented policies.
- [UES](lvlath_UES.md) and [AGENTS](../AGENTS.md) for contribution and verification discipline.
