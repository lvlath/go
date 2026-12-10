<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  File: docs/SHARPE.md
  Package reference: github.com/lvlath/go/evaluation/sharpe
  Purpose: executable usage, exact numerical derivation, reporting and verification.
  Contract status: implemented batch API; sharpe/doc.go and exported GoDoc define the contract.
  Scope: matched excess returns, population/sample SD, independent IID annualization,
         undefined statuses, ownership, cancellation, and report provenance.
  License: lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->

# Sharpe - excess-return performance and conditional annualization

> Compare risk-adjusted returns without inventing volatility, calendars or infinite scores.

## Table of contents

1. [Purpose and boundaries](#1-purpose-and-boundaries)
2. [Input admission and estimator policy](#2-input-admission-and-estimator-policy)
3. [Public API](#3-public-api)
4. [Result and error protocol](#4-result-and-error-protocol)
5. [Mathematical derivation](#5-mathematical-derivation)
6. [Exact rounding and finite-range proof](#6-exact-rounding-and-finite-range-proof)
7. [Implementation and complexity](#7-implementation-and-complexity)
8. [Executable reporting workflows](#8-executable-reporting-workflows)
9. [Composition and information boundaries](#9-composition-and-information-boundaries)
10. [Pitfalls](#10-pitfalls)
11. [Verification and benchmarks](#verification-and-benchmarks)

## 1. Purpose and boundaries

`sharpe` summarizes the arithmetic mean of **matched per-period excess returns**
divided by their standard deviation. A treasury report, manager review, research
experiment or retrospective strategy comparison can use it after admitting the
same observations for the investment and funding series. It is dimensionless;
it is not a return forecast, capital allocation rule or universal pass threshold.

Unlike a naive floating-point calculation, it never materializes an excess,
mean or standard deviation as binary64 before forming the final ratio. Exact
constant excess has no defined Sharpe, even if the excess is positive. A zero
mean with positive variance does have a defined zero Sharpe.

The package is independent of graph/matrix storage and has only standard-library
imports. `series` supplies caller-side return preparation, `drawdown` supplies
complementary sampled NAV loss evidence, and `acf`/`pacf` can diagnose dependence.
None is a hidden dependency or a replacement for this arithmetic contract.

## 2. Input admission and estimator policy

| Input               | Contract                                                                                                                                               |
|---------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ctx`               | Non-nil active `context.Context`; a standard canceled/deadline context returns its original error. A typed-nil custom context is not a usable context. |
| `returns`           | Ordered finite binary64 simple return fractions; `0.01` is 1%, not 0.01%.                                                                              |
| `riskFreePerPeriod` | One finite funding-return fraction for each identical period, in the same currency and order.                                                          |
| `DDOF`              | Exactly `DDOFPopulation` (0) or `DDOFSample` (1); both require n >= 2.                                                                                 |
| `PeriodsPerYear`    | Finite K >= 0, including fractional positive values; zero (including negative zero) disables annualization.                                            |

`Options{}` is population variance and no annualization. This is an explicit
zero-value policy, not an implicit recommendation. The sample convention uses
Bessel correction in the variance denominator; it does not make the ratio an
unbiased estimator. All finite signed operands, including negative rates and
returns below -1, are mathematically admitted; the economic domain belongs to
the caller. Nil and empty slices are equivalent at length zero; unequal lengths
are always `ErrShape`, never an assumed zero funding rate.

### Convert rates before calling

An annual percentage quote is not a per-period return. For example, a caller
may choose a simple ACT/360 accrual proxy `annualPercent / 100 * actualDays / 360`
for a known interval, or derive a compounded period return from an admitted
funding index. Use the actual product convention and matching period boundaries;
this example proxy does not reconstruct compounded overnight funding. Monthly
averages of overnight rates are retrospective and are not automatically available
at the start of the month. K is a separate scaling parameter, not a conversion
factor for risk-free inputs. Never infer a calendar from 252, 365 or 12.

## 3. Public API

```go
package sharpe

import "context"

type Options struct {
    DDOF           int
    PeriodsPerYear float64
}

type Result struct {
    Value           float64
    Annualized      float64
    Valid           bool
    AnnualizedValid bool
    Reason          string
    Count           int
}

func Compute(ctx context.Context, returns, riskFreePerPeriod []float64, opts Options) (*Result, error)
func ComputeDefault(ctx context.Context, returns, riskFreePerPeriod []float64) (*Result, error)
func ComputePopulation(ctx context.Context, returns, riskFreePerPeriod []float64, periodsPerYear float64) (*Result, error)
func ComputeSample(ctx context.Context, returns, riskFreePerPeriod []float64, periodsPerYear float64) (*Result, error)
func (r *Result) IsNil() bool
```

The signatures above describe the public surface; actual implementations live in
[`api.go`](../sharpe/api.go) and [`types.go`](../sharpe/types.go).

| Entry point         | Exact equivalent policy                            | Use                                               |
|---------------------|----------------------------------------------------|---------------------------------------------------|
| `Compute`           | Explicit `Options`                                 | Config-driven review and replay.                  |
| `ComputeDefault`    | `Options{}`                                        | Complete population description, per-period only. |
| `ComputePopulation` | `Options{DDOF: DDOFPopulation, PeriodsPerYear: K}` | Population denominator with explicit K.           |
| `ComputeSample`     | `Options{DDOF: DDOFSample, PeriodsPerYear: K}`     | Sample denominator with explicit K.               |

All wrappers delegate directly to `Compute`. They do not discard status,
substitute missing observations, apply default calendars or bypass validation.
Constants `ReasonInsufficient` and `ReasonZeroVariance` are machine reason codes;
`AnnualizationIIDScaling` is the string `iid_scaling_assumed` for caller-side
report metadata, not a new field or option.

## 4. Result and error protocol

| Outcome                       | `Value` / `Valid` | `Annualized` / `AnnualizedValid`    | `Reason`        | error   |
|-------------------------------|-------------------|-------------------------------------|-----------------|---------|
| Fewer than two admitted pairs | +0 / false        | +0 / false                          | `insufficient`  | nil     |
| Exact constant excess, n >= 2 | +0 / false        | +0 / false                          | `zero_variance` | nil     |
| Defined, K = 0                | finite / true     | +0 / false                          | empty           | nil     |
| Defined, K > 0                | finite / true     | independently rounded finite / true | empty           | nil     |
| Any failure                   | no Result         | no Result                           | no Result       | non-nil |

`Count` is n on every successful outcome. A valid ratio can round to +0, and
its annualization may be nonzero. All rounded zero values are canonical +0;
no `NaN`, infinity, partial artifact or clipped score is published. `IsNil`
implements the structural `core.Nilable` contract; it is not a validity check.
A manually constructed `Result{}` is not proof that a calculation ran.

### Validation order

| Stage | Error (`errors.Is`)                            | Condition                                                          |
|-------|------------------------------------------------|--------------------------------------------------------------------|
| 1     | `ErrNilContext`                                | Nil context interface.                                             |
| 1     | `context.Canceled`, `context.DeadlineExceeded` | Context already canceled or expires during evaluation.             |
| 2     | `ErrInvalidOption`                             | Invalid DDOF or negative/nonfinite K.                              |
| 3     | `ErrShape`                                     | Unequal slice lengths, including one missing nonempty counterpart. |
| 4     | `ErrNonFinite`                                 | NaN or either infinity in the ascending paired scan.               |
| 5     | `ErrOverflow`                                  | Exact base or requested annualized magnitude exceeds MaxFloat64.   |

There is no `ErrNilInput`: nil/empty semantics are defined by shape. Invalid
input always wins over analytical undefined status. Context polls at index 0,
1024, 2048, ... and immediately before publication. During the scan, if
cancellation and an input failure compete, the first observed failure wins;
there is no deterministic ordering of concurrent events. No partial result.

## 5. Mathematical derivation

Let d = DDOF, n >= 2 and the exact represented-input excess be `e[i] = r[i] - rf[i]`.

![Sharpe equation](https://latex.codecogs.com/svg.image?S%3D%5Cfrac%7B%5Cbar%7Be%7D%7D%7B%5Csqrt%7BM_2%2F%28n-d%29%7D%7D)

```text
mean = sum(e[i]) / n
M2   = sum((e[i] - mean)^2)
sd   = sqrt(M2 / (n-d))
S    = mean / sd
```

Every finite IEEE 754 binary64 value is an integer multiple of `2^-1074`.
Decode sign, significand and exponent to obtain exact integer coefficients
R and F, then E = R-F. Center at the first exact E, A = E[0]. In a single pass:

```text
D[i] = E[i] - A
T    = sum(D[i])
Q    = sum(D[i]^2)
B    = n*A + T                 # exact sum of E
V    = n*Q - T^2               # n times centered sum of squares of E
```

The exact mean in integer units is B/n. The centered sum of squares is V/n,
so the common scale cancels from the ratio:

![Squared ratio](https://latex.codecogs.com/svg.image?S%5E2%3D%5Cfrac%7BB%5E2%28n-d%29%7D%7BnV%7D)

The signed output is `sign(B) * sqrt(B^2*(n-d)/(n*V))` when V > 0. V is exactly
nonnegative since `V = sum_{i<j}(E[i]-E[j])^2`; this identity is a proof, not an
all-pairs implementation. V = 0 iff all E are identical. Thus division by zero
is excluded by the exact gate. Exact integer arithmetic makes paired
permutations, exact common positive scaling and exact common shifts of the two
input channels invariant when they preserve the intended represented inputs.

### Worked cases

| Inputs                           | Correct behavior                                                                            |
|----------------------------------|---------------------------------------------------------------------------------------------|
| excess `[1,2,3]`, d=1            | S=2 exactly.                                                                                |
| excess `[1,2,3]`, d=0            | S=sqrt(6), nearest-even.                                                                    |
| excess `[1,2,3]`, d=1, K=12      | Annualized=2sqrt(12), independently rounded.                                                |
| `r=[Max,-Max]`, `rf=[-Max,Max]`  | Excess ±2Max, positive variance, defined +0.                                                |
| `r=[1e16,1e16+2,1e16+6]`, `rf=0` | Exact centered deltas in physical units [0,2,6], V scaled back =56; d=1 variance=28/3.      |
| `r=[Max,Max]`, `rf=[1,-1]`, d=0  | Exactly MaxFloat64, defined.                                                                |
| `r=[Max,Max]`, `rf=[0,-2]`, d=0  | Exact MaxFloat64+1; strict ErrOverflow even though ordinary RN64 would round to MaxFloat64. |

### Annualization

For K > 0 and V > 0, the annualized exact squared magnitude is `K*S^2`, with
K interpreted as its exact binary64 value. Independently round the two roots:

![Annualization](https://latex.codecogs.com/svg.image?S_{a}%3D%5Coperatorname%7Bsign%7D%28B%29%5Csqrt%7BK%5Cfrac%7BB%5E2%28n-d%29%7D%7BnV%7D%7D)

The IID square-root-of-K convention presumes compatible periods and independent,
identically distributed excess increments (zero cross-covariances and stable
moments suffice for the variance scaling). It is not a general annual compounded
return or long-run variance estimator. Serial correlation, nonstationarity,
heterogeneous intervals and valuation smoothing can invalidate its interpretation.
Record `AnnualizationIIDScaling`, DDOF, K, funding convention, observation IDs and
source revision. K=0 is the appropriate per-period-only request when scaling is
not justified. No HAC, ACF adjustment, PSR or DSR is implemented here.

## 6. Exact rounding and finite-range proof

[`round.go`](../evaluation/sharpe/round.go) rounds each nonnegative rational squared magnitude
`q = N/D` independently, applying the sign only after the magnitude is selected.

1. If q=0, return canonical +0. If q > MaxFloat64^2, return ErrOverflow; the
   contract is a strict mathematical range, not the IEEE overflow rounding threshold.
2. Let L = floor(log2(q)), computed by integer bit lengths and one shifted exact
   comparison. The root binade is floor(L/2), including negative odd L. Let
   `u=max(floor(L/2)-52,-1074)`, the exponent of the local binary64 quantum.
3. Scale the square by `2^(-2u)` to exact N'/D'. Compute the lower lattice
   index `m = floor(sqrt(floor(N'/D')))`. Integer quotient plus integer square
   root gives exactly `floor(sqrt(N'/D'))` because m^2 is integral.
4. Compare `4N'` with `D'*(2m+1)^2`. Below midpoint keep m; above choose m+1;
   equality selects the even integer. This works for normal binade carries,
   subnormal-to-normal carries and ties at zero. The selected index is <= 2^53.
5. `math.Ldexp(float64(index),u)` is exact at that quantum; then apply the sign
   unless the magnitude is zero. No approximate floating square root or repeated
   rounding influences the answer.

For a concrete underflow witness let `s=math.SmallestNonzeroFloat64`,
`r=[2,-2]`, `rf=[-s,-s]`, population denominator. Exact S=s/2 rounds to +0;
K=4 independently yields s, so both flags are true. Using `Value*sqrt(K)` would
incorrectly erase the annualized value. The signed-negative counterpart yields
canonical +0 and -s.

## 7. Implementation and complexity

```mermaid
flowchart TD
    A[Compute or named facade] --> B[Validate context options shape]
    B --> C[Scan finite pairs and exact centered moments]
    C --> D{At least two pairs?}
    D -->|No| I[insufficient]
    D -->|Yes| E{Exact V is zero?}
    E -->|Yes| Z[zero_variance]
    E -->|No| F[Round exact base root]
    F --> G{K greater than zero?}
    G -->|Yes| H[Round exact K-scaled root]
    G -->|No| P[Final context check]
    H --> P
    I --> P
    Z --> P
    P --> R[Publish detached Result]
    B -. failure .-> X[nil and error]
    C -. failure .-> X
    F -. failure .-> X
    H -. failure .-> X
    P -. canceled .-> X
```

```text
validate context, options, equal lengths
for i from 0 to n-1:
    poll context if i modulo 1024 is zero
    reject nonfinite return or funding
    decode exact common-scale integers
    accumulate anchor, T and Q
if n < 2: candidate = insufficient
else:
    derive V and B
    if V == 0: candidate = zero_variance
    else:
        q = B^2*(n-d)/(n*V)
        value = exact_round_signed_root(q)
        if K > 0: annualized = exact_round_signed_root(K*q)
        candidate = defined result with independent flags
check context; publish candidate
on any error: return nil and original error
```

| File                              | Responsibility                                                          |
|-----------------------------------|-------------------------------------------------------------------------|
| `api.go`, `validators.go`         | Canonical entry, thin policies and admission.                           |
| `compute.go`                      | One input pass, undefined statuses and atomic finalization.             |
| `moments.go`                      | Exact dyadic decode, anchored integer sums and rational squared ratio.  |
| `round.go`                        | Exact range, lattice selection, integer sqrt and nearest-even midpoint. |
| `types.go`, `errors.go`, `doc.go` | Public contracts, sentinel identity and package charter.                |

For n observations there are O(n) bounded-width arithmetic operations, no input
copy or excess array, O(1) result storage and O(1) auxiliary workspace on a fixed
binary64/machine-int platform. A coefficient needs at most 2098 bits, E at most
2099, D at most 2100. With c=ceil(log2(n)), T needs at most 2100+c bits, Q at most
4200+c; subsequent exact products add bounded count bits. Rational scaling and
root quantization also have bounded exponents. The more precise bit-cost model
is O(n*M(b)+F(b)), where M is integer multiplication cost for the bounded operand
width b, and F includes rational normalization, division and sqrt. The workspace
is bounded, **not heap-allocation-free**; `math/big` may allocate or grow scratch.
There is no performance claim independent of the measured workload or toolchain.

All inputs are read-only during computation and never retained. Independent calls
on stable data are safe concurrently; mutation during a call is unsupported.
A returned `Result` is detached and contains only scalar fields/immutable strings.
A value copy is sufficient; synchronize caller-side mutations of shared results.

## 8. Executable reporting workflows

The package examples are deliberately offline, with checked outputs. See
[`example_test.go`](../evaluation/sharpe/example_test.go) and the procedural fixtures in
[`test_helper_test.go`](../evaluation/sharpe/test_helper_test.go). No credentials, live network,
embedded fixture files or unaudited exchange claims enter tests.

| Scenario                       | Operational evidence                                                                                                                                                                                           |
|--------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ExampleCompute_dailyStrategy` | 252 synthetic sessions, varying market regime, explicit net cost and simple ACT/360 funding. Baseline annual=0.3491, lower-exposure/lower-cost candidate=1.4479. A comparison for further review, not a trade. |
| `ExampleCompute_monthlyFunds`  | Ten synthetic mandates over the 2025 monthly calendar. Eight complete defined scores ranked; cash-control and late launch excluded. Historical FEDFUNDS rates are converted to a simple proxy.                 |
| `ExampleCompute_flatYield`     | Twelve matched control periods; score NA, `zero_variance`, not infinite performance.                                                                                                                           |
| `ExampleCompute_insufficient`  | One valid observation gives NA; missing funding gives ErrShape; NaN gives ErrNonFinite.                                                                                                                        |
| `ExampleCompute_population`    | Twelve equally weighted stress scenarios; population 0.1596 vs sample 0.1528; no calendar scaling.                                                                                                             |

For the historical-rate fixture, source is Federal Reserve Board, H.15, monthly
Federal Funds Effective Rate ([FRED FEDFUNDS table](https://fred.stlouisfed.org/data/FEDFUNDS)),
January-December 2025: eight 4.33% monthly averages followed by 4.22%, 4.09%,
3.88%, 3.72%. These observations are annualized percentage quotes, not net
fund returns or a compound funding index. Portfolio returns are explicitly
synthetic; the daily SOFR-like schedule is also synthetic. Do not present these
scores as realized historical fund performance.

### Complete report consumer

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/evaluation/sharpe"
)

func main() {
    returns := []float64{0.012, -0.008, 0.016, 0.006, -0.011, 0.013}
    funding := []float64{0.0032, 0.0031, 0.0032, 0.0031, 0.0030, 0.0029}
    const K = 12 // Explicit reporting convention for these completed monthly periods.
    result, err := sharpe.ComputeSample(context.Background(), returns, funding, K)
    if err != nil {
        fmt.Println("report failed:", err)
        return
    }
    if !result.Valid {
        fmt.Printf("n=%d score=NA (%s)\n", result.Count, result.Reason)
        return
    }
    fmt.Printf("n=%d per-period=%.4f\n", result.Count, result.Value)
    if result.AnnualizedValid {
        fmt.Printf("annual=%.4f convention=%s\n", result.Annualized, sharpe.AnnualizationIIDScaling)
    }
}
```

For a richer dated ledger, run [`examples/sharpe/main.go`](../examples/sharpe/main.go):

```bash
go test ./sharpe -run '^Example' -count=1 -v
go run ./examples/sharpe
```

## 9. Composition and information boundaries

```text
caller: source revisions / cashflow-adjusted marks / fees / funding convention
                  |                         |
           admitted return pairs       admitted equity/NAV
                  |                         |
           sharpe.Compute              drawdown.Compute
                  |                         |
         flags + ratio + K policy      depths + exact witness
                  +-----------+-------------+
                              |
             review report / explicit decision policy
```

This is data composition, not imports. A caller may use `series` to prepare
simple returns from admitted levels: preserve its aligned `Valid` mask and pair
funding by the same interval; never drop gaps and accidentally shift the series.
Sharpe measures excess mean relative to total variability, drawdown measures
path-dependent capital loss. The Calmar ratio uses annualized return divided by
maximum drawdown, **not** annualized Sharpe in the numerator. ACF/PACF can reveal
serial dependence but do not certify IID scaling. Bootstrap resampling can help
application-side uncertainty research only with explicit pairing and block policy.
The full-window Sharpe is retrospective; a rolling audit must use only the
prefix available at the evaluation cutoff. Repeated batch prefixes cost O(n^2)
in total; there is no implemented Stream, State or Snapshot.

## 10. Pitfalls

| Mistake                                                              | Correct response                                                              |
|----------------------------------------------------------------------|-------------------------------------------------------------------------------|
| Passing prices, percent values or annual interest quotes             | Prepare matched per-period return fractions and record conversion.            |
| Using `nil` as the funding series for nonempty returns               | Supply explicit zeros only if the caller intentionally chooses zero funding.  |
| Pre-subtracting r-rf in binary64                                     | Pass both original finite operands so exact subtraction retains cancellation. |
| Treating `Valid=false` as zero performance                           | Preserve NA and the machine reason; don't rank unavailable results.           |
| Treating a defined zero as unavailable                               | Check Valid rather than the numeric payload.                                  |
| Calling IsNil to check statistical quality                           | IsNil checks pointer presence only.                                           |
| Multiplying returned Value by sqrt(K)                                | Request K in the same canonical call for independently rounded annualization. |
| Comparing annualized ratios across incompatible calendars or regimes | Align source, intervals, rate method, DDOF, costs and evaluation convention.  |
| Annualizing a correlated or sparse scenario ensemble as though IID   | Use per-period mode or a separate validated dependence model.                 |
| Assuming Sharpe measures downside tails or guarantees profit         | Inspect drawdown and other risk measures separately.                          |

## Verification and benchmarks

External `package sharpe_test` protects the public contract. The independent
oracle forms exact rational excess, mean and direct central deviations; a
high-precision root candidate is accepted only after exact rational checks at
both adjacent binary64 midpoint boundaries. Test fixtures cover strict finite
range, signed and subnormal ties, binade carries, wide subtraction, shifted
variance, independent annualization, exact metamorphic invariance, readiness,
error precedence, wrapper parity, deterministic cancellation and concurrent
read-only ownership. Fuzzing raw float bits also checks the public grammar.

```bash
gofmt -w sharpe/*.go examples/sharpe/main.go
go test ./sharpe -count=1
go test -race ./sharpe -count=1
go test ./sharpe -coverprofile=sharpe.cover
go tool cover -func=sharpe.cover
go test ./sharpe -run '^$' -fuzz '^FuzzSharpeOracle$' -fuzztime=10s
go test ./sharpe -run '^$' -bench . -benchmem -count=3
go test ./...
go test -race ./...
go vet ./...
golangci-lint run
govulncheck ./...
```

Require at least 92% statement coverage overall and per instrumented source file;
files without executable statements are N/A. Coverage is not proof of all branch
combinations or correctness. Benchmark sizes are 1,000, 100,000, 1,000,000 paired
observations plus a 12-month short-window finalization regime. All fixture setup
is outside the timed region. Record Go/OS/CPU, sizes, options, ns/op, B/op and
allocs/op; use repeated runs rather than a universal timing or latency guarantee.
