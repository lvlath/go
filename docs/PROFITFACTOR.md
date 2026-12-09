<!--
File: docs/PROFITFACTOR.md
Package: github.com/lvlath/go/evaluation/profitfactor
Purpose: technical reference and integration guide for realized profit factor.
Contract status: public batch API; package doc.go and source define the contract.
Scope: exact closed-cycle net PnL aggregation; no strategy or execution policy.
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->

# Profit Factor - exact realized trade performance

[Package GoDoc](https://pkg.go.dev/github.com/lvlath/go/evaluation/profitfactor) · [Source](../profitfactor/) · [Executable scenario](../examples/profitfactor/main.go)

## 1. What and why

`profitfactor` measures the ratio of profitable to loss-making **completed trading cycles**, while preserving both monetary totals exactly. It is a pure batch algorithm. A caller supplies one signed `int64` per completed cycle in a common currency and a single fixed unit, such as USD cents, USDT micros or satoshis. The ledger must already group fills into completed cycles and incorporate the selected fees, funding and conversion policy. Here “gross” means aggregated positive or negative **net** outcomes, not pre-fee revenue.

Use PF to reconcile realized outcomes in a backtest or a settled journal. Drawdown instead measures equity-path declines; Sharpe and Sortino use periodic returns and measure different risk-adjusted quantities. PF does not measure drawdown, execution quality, sample uncertainty, duration, open-position exposure or future profitability. Maintain a separate marked-to-market equity series for risk analysis. Never mix monetary units or count open positions as completed cycles.

## 2. Public API

```go
import "github.com/lvlath/go/evaluation/profitfactor"
```

```go
func Compute(ctx context.Context, netPnLUnits []int64) (*Result, error)

type Result struct {
    Value            float64
    Valid            bool
    Reason           string
    GrossProfitUnits string
    GrossLossUnits   string
    Wins             int
    Losses           int
    Flat             int
}

func (r *Result) IsNil() bool
```

| Symbol            | Contract                                                                                                 |
|-------------------|----------------------------------------------------------------------------------------------------------|
| `Compute`         | Canonical and only algorithm entry point. One read-only pass.                                            |
| `Result`          | Detached report; exact decimal strings and counts, rounded ratio.                                        |
| `(*Result).IsNil` | Safe structural implementation of `core.Nilable`, including typed-nil receivers; independent of `Valid`. |
| `ReasonNoTrades`  | Stable code `no_trades`.                                                                                 |
| `ReasonNoLosses`  | Stable code `no_losses`.                                                                                 |
| `ErrNilContext`   | Nil context interface before data inspection.                                                            |
| `ErrOverflow`     | Defensive exact-ratio range boundary; unreachable within the current addressable slice domain.           |

There are no options, stream, snapshots, hidden thresholds, graph dependencies or nested modules. A default wrapper would merely repeat `Compute`; a scalar-only wrapper would hide the status or the exact monetary evidence. The complete report is intentionally the canonical boundary. All `int64` values are admissible; nil and empty slices are equivalent. `Result{}` is not a computed report: its string fields have not been initialized to `"0"`.

## 3. Mathematics and numerical policy

Let `p[i]` be the realized net PnL in integer currency quanta. Define:

![Gross profit](https://latex.codecogs.com/svg.image?G_P%3D%5Csum_i%5Cmax%28p_i%2C0%29)

![Gross loss](https://latex.codecogs.com/svg.image?G_L%3D%5Csum_i%5Cmax%28-p_i%2C0%29)

![Profit factor](https://latex.codecogs.com/svg.image?PF%3D%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7BG_P%7D%7BG_L%7D%5Cright%29)

In plain text: `P = sum(max(p[i], 0))`, `L = sum(max(-p[i], 0))`; for `L > 0`, PF is the exact ratio `P/L` rounded once to nearest-even IEEE 754 binary64. Mathematical negation is not an `int64` operation. Every element contributes exactly one to `Wins`, `Losses` or `Flat`, so `Wins + Losses + Flat = len(netPnLUnits)`.

### 3.1 Exact accumulation, including MinInt64

The accumulator owns two nonnegative `big.Int` sums and one reusable signed `big.Int` scratch integer. For a loss, it executes `L.Sub(&L, term.SetInt64(p))`. Widening precedes subtraction; `-9223372036854775808` contributes `9223372036854775808` units exactly. No signed `abs`, machine-width sum or unsigned conversion is required. Three `MaxInt64` wins and three `MinInt64` losses yield:

```text
P = 27670116110564327421
L = 27670116110564327424
```

Both sums exceed `MaxUint64`. Their ratio rounds to `1`, although the exact ratio is strictly below `1`. For audit decisions that require exact comparison, parse the strings into `big.Int` and use integer cross multiplication or `big.Rat`. Do not infer exact break-even from `Value == 1`.

### 3.2 Single canonical rounding

With a strictly positive denominator, the kernel constructs `big.Rat.SetFrac(&P, &L)` and calls `Float64()` once. The returned exactness flag only describes whether the rational is exactly representable, not whether the metric is valid. Converting both sums first would introduce double rounding. For `d = 2^53`, input `[d+1, -(d+2)]` correctly rounds to the immediately preceding binary64 value below `1`, not the result of independently rounding both operands.

The final guard rejects an exact ratio above `math.MaxFloat64`, including hypothetical ratios that round back to `MaxFloat64`. For the public domain this is a defensive, unreachable condition (see bounds below). A positive denominator excludes a zero-denominator call to `SetFrac`. No successful result is NaN, infinity or negative zero.

### 3.3 Defined and undefined states

| Input            | Exact P / L             | Value | Valid | Reason       | Wins / Losses / Flat |
|------------------|-------------------------|-------|-------|--------------|----------------------|
| nil or empty     | 0 / 0                   | +0    | false | `no_trades`  | 0 / 0 / 0            |
| `[0, 0]`         | 0 / 0                   | +0    | false | `no_losses`  | 0 / 0 / 2            |
| `[1, 2]`         | 3 / 0                   | +0    | false | `no_losses`  | 2 / 0 / 0            |
| `[-3, -2]`       | 0 / 5                   | +0    | true  | empty string | 0 / 2 / 0            |
| `[200, -100, 0]` | 200 / 100               | 2     | true  | empty string | 1 / 1 / 1            |
| `[MinInt64]`     | 0 / 9223372036854775808 | +0    | true  | empty string | 0 / 1 / 0            |

All rows above return a non-nil report and nil error. Undefined is not an error, nor a measured zero. `GrossProfitUnits` and `GrossLossUnits` are always `"0"` or unsigned base-10 digits without leading zeros, signs, decimal points, exponents or whitespace. The denominator is the magnitude of losses, not a negative signed amount.

## 4. Architecture and canonical algorithm

```text
Compute(ctx, netPnLUnits)
    |
    +-- validateContext (nil, ctx.Err)
    |
    +-- compute (read-only increasing index)
    |     +-- every 1024 elements: ctx.Err
    |     +-- accumulator.add: classify and exact sum
    |     +-- accumulator.summary: decimal strings + counts
    |     +-- empty / zero loss / positive loss
    |           +-- positive loss: big.Rat -> nearest-even float64
    |           +-- defensive exact range guard
    |
    +-- ctx.Err immediately before publication
    |
    +-- detached Result or nil,error
```

```text
if context is nil: return nil, ErrNilContext
if context reports error: return nil, context error
P, L := exact integers initialized to 0
W, D, F := 0, 0, 0
for i, p in original input order:
    if i mod 1024 == 0 and context reports error:
        return nil, context error
    if p > 0: P += widen(p); W += 1
    else if p < 0: L -= widen(p); D += 1
    else: F += 1
candidate := detached report with decimal(P), decimal(L), W, D, F
if n == 0: candidate.Reason = no_trades
else if L == 0: candidate.Reason = no_losses
else:
    r := exact rational P/L
    v := nearest-even binary64(r)
    if v >= MaxFloat64 and r > exact(MaxFloat64): return nil, ErrOverflow
    candidate.Valid = true
    candidate.Value = v
if context reports error: return nil, context error
return candidate, nil
```

`api.go` owns admission and publication, `validators.go` owns context validation, `compute.go` owns the one-pass kernel and ratio policy, `accumulator.go` owns mutable local arithmetic, `types.go` owns the result contract, `errors.go` owns sentinels, and `doc.go` owns the package charter. No facade duplicates the kernel.

## 5. Errors, cancellation, ownership

| Condition                      | Classification                               | Result  |
|--------------------------------|----------------------------------------------|---------|
| Nil context interface          | `errors.Is(err, profitfactor.ErrNilContext)` | nil     |
| Canceled context               | `errors.Is(err, context.Canceled)`           | nil     |
| Deadline reached               | `errors.Is(err, context.DeadlineExceeded)`   | nil     |
| Exact ratio above finite range | `errors.Is(err, profitfactor.ErrOverflow)`   | nil     |
| Empty or no losses             | nil error; inspect `Valid` and `Reason`      | non-nil |

Context admission precedes any input access. Every 1024 trades the kernel checks `ctx.Err()`, including index zero; the facade checks again immediately before returning any successful result. Cancellation racing after the last check may not be observed. On any observed failure the result is nil, no partial report escapes, and the input remains unchanged. A usable context implementation is required; typed-nil custom contexts and broken implementations are outside the contract (no reflection-based inspection).

The caller owns the input slice and every returned result. The package performs no input mutation, copying, retention or sorting, and exposes no mutable `big.Int`. Independent calls on shared read-only input are supported concurrently. Do not mutate an input during computation or mutate a shared result concurrently without caller synchronization. A value copy of the result suffices; strings are immutable Go values.

## 6. Determinism and complexity

The traversal order is increasing input index, yet the exact integer sums and counts are commutative: every permutation yields equal strings, counts, statuses and identical `Value` bits. Scaling every trade by the same positive integer (without overflowing input `int64`) preserves PF. Same-sign subdivision preserves monetary sums and PF but not necessarily win rate or counts. For example, `[10,-5]` and `[4,6,-2,-3]` have PF 2 and different counts. Splitting a winning cycle into mixed signs can change PF: `[20,-10,-5]` has the same net sum as `[10,-5]`, but PF 4/3 instead of 2.

For `n >= 1`, each total is at most `n * 2^63`, requiring at most `64 + floor(log2(n))` bits. On a fixed 64-bit Go architecture, `n <= MaxInt` implies totals strictly below `2^126`; on 32-bit, strictly below `2^94`. The smallest positive numerator and denominator are 1. Thus any nonzero defined ratio lies strictly between `2^-126` and `2^126`: binary64 overflow or underflow is unreachable. Counters cannot exceed `n`. The explicit `ErrOverflow` guard is kept to preserve the specified defensive contract, not to imply a reachable failure for valid input.

Time: O(n) on fixed Go architectures, with one exact classification/addition per input. In the variable-width model, each integer operation costs O(ceil(B/w)) word operations for B-bit integers and w-bit words, plus rational normalization, rounding and decimal formatting at finalization. Auxiliary space: O(1) on fixed architectures, O(64+log n) bits for the arithmetic workspace in the variable-width model, plus bounded output strings. Input construction and storage are caller costs. No input-sized workspace or second pass is required. Small `big.Int` buffers are reused; initial growth and finalization allocate.

## 7. Usage and scenarios

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/evaluation/profitfactor"
)

func main() {
    // One net amount per completed trade, all in USD cents.
    report, err := profitfactor.Compute(context.Background(), []int64{200, -100, 0})
    if err != nil {
        fmt.Println(err)
        return
    }
    fmt.Printf("gross profit=%s gross loss=%s\n", report.GrossProfitUnits, report.GrossLossUnits)
    if !report.Valid {
        fmt.Printf("PF undefined: %s\n", report.Reason)
        return
    }
    fmt.Printf("PF=%.2f, wins=%d losses=%d flat=%d\n", report.Value, report.Wins, report.Losses, report.Flat)
}
```

Expected output:

```text
gross profit=200 gross loss=100
PF=2.00, wins=1 losses=1 flat=1
```

### 7.1 Executable engineering scenarios

All input journals in [example_test.go](../evaluation/profitfactor/example_test.go) are engineered offline fixtures, not actual market or exchange records. Their purpose is to demonstrate complete admission, calculation and consumption pipelines.

| Scenario                      | Report evidence                                                                                                                | Decision boundary                                                                                                      |
|-------------------------------|--------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|
| `ExampleCompute`              | 12 completed cycles; one open mark excluded. Pre-cost PF 3.1825, net PF 2.8788; two gross winners change category after costs. | Compare identical closed-cycle populations before and after ledger costs; use the net report for realized performance. |
| `ExampleCompute_centAudit`    | 5,000 incumbent plus 5,000 candidate cycles; win rates 40% and 70%, PF 1.2308 and 0.7545; pooled PF 0.9845.                    | A higher win rate does not establish economic improvement; do not average cohort ratios.                               |
| `ExampleCompute_satoshiAudit` | 12,000 variable-size completed cycles, exact P=599850000000, L=399900000000; settlement delta 199950000000 satoshis.           | Reconcile `P-L` as exact integers against the independent accounting report; never reconstruct money from PF.          |
| `ExampleCompute_noLosses`     | Empty, winning/flat, all-flat and loss-only reports.                                                                           | Publish NA with the reason for undefined ratios; sample eligibility is an external rule, not `Valid`.                  |
| `ExampleCompute_extremeUnits` | Both sums exceed uint64; rounded PF=1 but exact net PnL=-3.                                                                    | Test fixed-point migration and use integer comparison for exact break-even.                                            |

The standalone command implements a portfolio-review report with two separate cohorts and their pooled journal, plus explicit undefined statuses. It keeps monetary strings intact, reconciles exact signed net amounts, and uses a caller-owned minimum-history rule distinct from `Valid`:


```sh
go run ./examples/profitfactor
```

### 7.2 Exact decisions and pooled reports

For downstream reporting, preserve the exact decimal strings in serialization. `Value` is a finite rounded display/analysis ratio, not an exact money quantity. For a policy threshold `a/b` with positive denominator and nonnegative numerator, compare `b*P` against `a*L` using exact integers, only after `Valid` is true. At break-even, compare `P` with `L` directly. Do not reconstruct monetary amounts from `Value`.

For disjoint comparable cohorts, the pooled ratio is `(P1+P2)/(L1+L2)` when the pooled denominator is positive. This is not the arithmetic mean of their PFs. If both cohorts have losses, weighting exact ratios by gross loss is mathematically equivalent; rounding each cohort first may change the final bits. A loss-free cohort still contributes its profit and counts to the pooled report. Call `Compute` on the combined raw completed-cycle input when available; for downstream exact aggregation, parse the decimal totals and sum them before division. Avoid combining overlapping cohorts or unlike currencies.

For example, `[100,-50]` has PF 2 and `[50,-200]` has PF 0.25, but their combined PF is 0.6, not 1.125. Adding a third loss-free cohort `[100,0]` yields a pooled PF of 1.0. The third cohort is individually undefined, not zero and not infinity.

### 7.3 Integration and provenance

Keep the report window and immutable source revision, currency/scale, completed-cycle grouping policy, accounting treatment of fees and funding, and completeness policy alongside each report. Check `err`, then `IsNil` if working through a generic result interface, then `Valid` and `Reason`. A non-nil `Result` with `Valid=false` is not a transport failure. Recompute admitted journals when settlements or historical records are revised; the package does not infer corrections, time boundaries or data availability.

Use drawdown on admitted chronological equity/NAV and Sharpe/Sortino on comparable aligned per-period returns; do not feed trade PnL currency quanta directly into those return-based metrics. PF is retrospective, order-invariant, and not a measure of tail risk, uncertainty, leverage, exposure, or future performance.

## 8. Verification and performance

```sh
go test ./profitfactor -count=1
go test -race ./profitfactor -count=1
go test ./profitfactor -coverprofile=coverage.out
go tool cover -func=coverage.out
go test ./profitfactor -run '^Example' -v
go test ./profitfactor -run '^$' -fuzz '^FuzzCompute$' -fuzztime=30s
go test ./profitfactor -run '^$' -bench '^BenchmarkCompute$' -benchmem
```

The external test suite uses independent signed-loss accumulation and exact midpoint comparisons between adjacent binary64 values, including tie parity. Golden fixtures check literal decimal strings and ratio bits, exhaustive permutations cover a six-trade fixture, and cancellation tests use a real underlying cancelable context triggered at deterministic checkpoints. The suite additionally enumerates all 2,801 journals of length zero through four over a seven-value signed-extreme alphabet, checks every logical cancellation poll around 1024/2048 boundaries, verifies ownership of sub-slice backing storage, tests JSON round trips and checks pooled cohorts with undefined individual ratios. Fuzzing checks arbitrary int64 bit patterns, canonical strings, unchanged input, permutations, nearest-even rounding and public context failures, with a seed crossing the first checkpoint. Benchmarks cover mixed ordinary cents and extreme-width totals at 1,000, 100,000 and 1,000,000 trades, with setup outside the measured loop. The protective overflow return cannot be covered via this public domain; do not introduce a test-only production export or invalid memory to force it.

## 9. Pitfalls and non-goals

- Never negate `MinInt64` in a signed machine integer.
- Never replace the exact accumulators with `int64`, `uint64` or floating sums.
- Never round the totals separately before computing the ratio.
- Never substitute `+Inf` for a loss-free sample or ignore `Valid`.
- Never rank by win rate alone, average independently rounded cohort PFs, or infer exact break-even from `Value == 1`.
- Never mix fills, open positions or currency units as if they were comparable closed cycles.
- Never classify errors by string text or publish a partial result after observed cancellation.
- PF alone is not a strategy, a risk policy, a confidence estimate or an investment recommendation.
