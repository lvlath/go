<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/TAILRISK.md
  Package: github.com/lvlath/go/evaluation/tailrisk
  Purpose: exact empirical quantile and expected shortfall with atomic boundary mass.
  Contract status: implemented batch API; application release eligibility is external.
  Scope: one equally weighted cohort of signed integer losses.
-->

# Tail risk: exact empirical VaR and Expected Shortfall

## 1. What and why

`tailrisk.Compute` describes the adverse tail of an admitted, equally weighted
sample. VaR is a left empirical quantile; Expected Shortfall averages exactly the
prescribed worst probability mass, even when that mass cuts an atom of equal
losses. These are descriptive retrospective statistics, not predictions,
confidence intervals or proof of sufficient data.

Use positive losses, negative profits and zero outcomes in the same integer unit.
For net PnL, negate each value only after rejecting `math.MinInt64` in the caller.
The loss kernel itself accepts every `int64`, including both extremes. Do not
saturate, clip negative ES, convert to floating point before sorting, or discard
zero outcomes. A closed-cycle cohort measures loss per completed cycle. A full
capital-period cohort measures loss per declared, nonoverlapping period, with
open positions marked under an externally specified rule. Do not pool the two.

The canonical API has one mathematical operation and four convenience facades.
All five entry points execute the same admission, stable ordering, exact arithmetic
and publication law:

```go
func Compute(ctx context.Context, losses []int64, level Level) (Result, error)
func Compute95(ctx context.Context, losses []int64) (Result, error)
func Compute99(ctx context.Context, losses []int64) (Result, error)
func ComputeVaR(ctx context.Context, losses []int64, level Level) (int64, bool, error)
func ComputeRoundedES(ctx context.Context, losses []int64, level Level) (float64, bool, error)
```

| Entry point | Selection and retained evidence | Typical consumer |
|---|---|---|
| `Compute` | Arbitrary valid rational confidence; all witnesses | Audit, exact thresholds, archived reports |
| `Compute95` | Explicit `19/20`, full report | 5% empirical-tail review |
| `Compute99` | Explicit `99/100`, full report | 1% empirical-tail review |
| `ComputeVaR` | Exact `int64` boundary and `Defined`; discards all other witnesses | Integer boundary column only |
| `ComputeRoundedES` | Nearest-even binary64 ES and `Defined`; discards exact fraction and mass evidence | Display-only consumer |

The two scalar projections return `(0, false, nil)` for a successful empty
cohort and `(0, false, err)` on failure. Check the error first, then the boolean.
They still execute the entire kernel and allocate the same workspace; do not
call both when a single full report suffices. There are no implicit confidence
defaults and neither preset asserts statistical sufficiency.

```go
package main

import (
    "context"
    "fmt"
    "github.com/lvlath/go/evaluation/tailrisk"
)

func main() {
    r, err := tailrisk.Compute(context.Background(), []int64{1, 2, 3, 10},
        tailrisk.Level{Numerator: 5, Denominator: 8})
    if err != nil {
        fmt.Println(err)
        return
    }
    if !r.Defined {
        fmt.Println("undefined")
        return
    }
    fmt.Printf("VaR=%d ES=%s/%s T=%s B=%s\n",
        r.VaR, r.ESNumerator, r.ESDenominator, r.TailMass, r.BoundaryMass)
    // VaR=3 ES=23/3 T=12 B=4
}
```

No floating-level adapters or alternative quantile conventions are provided. Use `19/20` for
95% confidence (5% tail), not `1/20`. Equivalent fractions such as `95/100` and
`19/20` yield identical reports. No options alter the fixed empirical law.

## 2. Exact mathematics and proof

Let the reduced level be $a/b$, with $0<a<b$. Let $x_{(i)}$ denote the sorted
ascending losses, $n>0$ their count. Then:

$$
r=\left\lceil\frac{na}{b}\right\rceil,\qquad v=x_{(r)}.
$$

![Rank](https://latex.codecogs.com/svg.image?r%3D%5Clceil%20na%2Fb%5Crceil%2C%5Cquad%20v%3Dx_%7B%28r%29%7D)

Let $m$ count losses strictly greater than $v$, $c$ count losses equal to $v$,
and $S$ sum strictly worse losses exactly. Use integer subunits of observations,
with denominator $b$:

$$
T=n(b-a),\qquad B=T-bm,\qquad ES=\frac{bS+Bv}{T}.
$$

![Atomic mass and exact ES](https://latex.codecogs.com/svg.image?T%3Dn%28b-a%29%2C%5Cquad%20B%3DT-bm%2C%5Cquad%20ES%3D%5Cfrac%7BbS%2BBv%7D%7BT%7D)

The rank gives $m\le n-r$ and $m+c\ge n-r+1$. From
$b(r-1)<na\le br$, we have $B\ge br-na\ge0$ and
$B<b(n-r+1-m)\le bc$. Thus the tail assigns every strictly worse observation
its full mass and only the required share of the tied atom. The exact result is
a convex combination of observed losses no smaller than $v$:

$$
\min(x)\le v\le ES_{\mathrm{exact}}\le\max(x).
$$

For `[1,2,3,10]` at `5/8`, one complete observation of 10 and half of 3 give
`ES=23/3`; the strict-exceedance average 10 is wrong. For `[0,0,10,10]` at `3/4`,
there is no strict exceedance, but one observation unit of the boundary atom is
selected and `ES=10`. The tail may be smaller than a single observation.

| Losses | Level | Rank | VaR | Worse, tied | T, B | Exact ES |
|---|---:|---:|---:|---:|---:|---:|
| 1, 2, 3, 10 | 5/8 | 3 | 3 | 1, 1 | 12, 4 | 23/3 |
| 0, 0, 10, 10 | 3/4 | 3 | 10 | 0, 2 | 4, 4 | 10/1 |
| 1, 2, 3, 10 | 1/2 | 2 | 2 | 2, 1 | 4, 0 | 13/2 |
| -9, -7, -2 | 1/2 | 2 | -7 | 1, 1 | 3, 1 | -11/3 |
| -5, 0, 0, 7, 7 | 2/5 | 2 | 0 | 2, 2 | 15, 5 | 14/3 |

## 3. Public evidence and error law

| Field | Interpretation and verification |
|---|---|
| `Level` | Reduced fraction; both components `uint32` and `0<a<b`. |
| `N`, `Defined` | Count and nonempty status; no minimum statistical sample size is imposed. |
| `Rank`, `VaR` | One-based ascending rank, exact signed `int64` boundary. |
| `StrictlyWorse`, `Tied` | Exact counts; verify against original losses. |
| `TailMass`, `BoundaryMass` | Canonical base-10 integer strings for T and B; divide by b for observation units. |
| `ESNumerator`, `ESDenominator` | Coprime decimal integers, signed numerator and positive denominator. Zero is `0/1`. |
| `ES` | Single `big.Rat.Float64()` nearest-even rounding of the exact fraction. |

On success with no observations, `Defined=false`, reduced `Level` remains,
all other scalar values are zero and all four strings are empty. On success
with a nonempty all-zero cohort, `Defined=true`, exact ES is `0/1`, and the
binary64 bit pattern is positive zero. A nonempty all-profit cohort may have
negative VaR and ES. `(*Result).IsNil` tests only pointer presence.

Admission precedence: nil context (`ErrNilContext`), existing context error,
invalid level (`ErrLevel`), combined workspace overflow (`ErrSize`). Wrap
operation errors with `%w` and classify using `errors.Is`. Any error, including
cancellation after admission or a defensive internal invariant failure,
returns `Result{}`. The final context poll is the publication boundary. Broken
custom or typed-nil context implementations are outside the contract.

## 4. Algorithm and resource bounds

```text
admit context / level / size / reduce level
                  |
                  v
copy read-only losses in chunks of 256
                  |
                  v
stable bottom-up merges across two private arrays
                  |
                  v
exact quotient/remainder -> rank and VaR
                  |
                  v
count strict/tied atoms and accumulate exact strict sum
                  |
                  v
construct integer masses and cross-multiplied bounds
                  |
                  v
reduce exact rational -> one Float64 rounding -> decimal evidence
                  |
                  v
final cancellation check -> publish detached report
```

Before allocating, require `n <= maxInt/16`. Two work arrays have exactly
`16n` bytes of useful payload, plus allocator overhead and bounded wide arithmetic.
Time is O(n log n) for merging and O(n) for the exact sum/count scan; on fixed
Go architectures the wide arithmetic has bounded width. With the size limit on
64-bit Go, n is below 2^59, masses below 2^91, the sum magnitude below 2^122,
and weighted numerator magnitude below 2^154. The limit is a representability
check, not a memory quota or a guarantee against runtime allocation failure.

Merge endpoints are bounded by remaining length. Left values win ties. Width
is never doubled once it exceeds n/2. The original input is never a merge
buffer and is not retained in the result. Independent calls on read-only
slices may execute concurrently. The caller must not mutate a borrowed input
while computing. Polling occurs before each 256-element copy chunk, every 256
merge writes (including tails), every 256 scan elements, before formatting,
and immediately before publication. Polling bounds logical work, not allocation
latency or wall-clock response. Do not add a silent approximate fallback.

The exact ES bounds are enforced by integer cross products before any rounding.
`float64(math.MaxInt64)` equals 2^63, one greater than exact `MaxInt64`; this is
valid nearest-even rounding, not overflow. The exact VaR and reduced ES strings
retain the evidence. Never compare the rounded ES to exact integer bounds as if
both represented exact values. Do not copy populated `big.Int` or `big.Rat`
values by assignment; use `Set` or a fresh local value.

## 5. Practical workflows and exact thresholds

All package examples use deterministic engineered observations, not claimed
historical or live data. They demonstrate preparation, computation and an
explicit caller-side use of the returned evidence.

| Executable example | Cohort and units | Operational lesson |
|---|---|---|
| `ExampleCompute_stockout` | 24 weekly hospital-depot demand counts, replayed under two stock policies; USD cents | Compare like-for-like cost distributions including expedited and holding costs. Exact 90% ES is 113200/3 vs 53200/3 cents; only the latter meets the illustrative 20000-cent limit. |
| `ExampleCompute_insurance` | 32 matured equipment policies; USD cents | Zero VaR and positive ES coexist. One paid claim and 31 zero outcomes yield ES 300000/1, tail 32/20 and boundary 12/20 at 95%; dropping zeros changes the population. |
| `ExampleCompute_profit` | Two separate books of 16 settled net-PnL cycles; USD cents | All-profit ES is -100; the mixed book wins 14/16 cycles but has ES 6750 and negative net PnL. Never clamp a negative ES. |
| `ExampleCompute_money` | 24 settled losses in micro-USDT | Exact ES 8400007/6 exceeds the integer limit 1400001 even though six-decimal USDT display is 1.400001. |
| `ExampleCompute_levels` | 40 complete daily capital changes; USD cents | At 95% and 99% the tail weights are 2 and 0.4 observations, respectively; numerical definition is separate from the illustrative external mass floor. |

### Exact integer-limit comparison

A caller that consumes a successful defined report may reconstruct its exact ES
from the two canonical strings. This is decoding published evidence, not
re-estimating the metric. For example, in an error-returning caller:

```go
// Imports: context, fmt, math/big, and github.com/lvlath/go/evaluation/tailrisk.
r, err := tailrisk.Compute95(ctx, settledLossUnits)
if err != nil { return err }
if !r.Defined { return fmt.Errorf("no completed observations") }
exact, ok := new(big.Rat).SetString(r.ESNumerator + "/" + r.ESDenominator)
if !ok { return fmt.Errorf("invalid persisted ES evidence") }
exceeds := exact.Cmp(big.NewRat(reviewLimitUnits, 1)) > 0
fmt.Printf("exact limit exceeded: %t\n", exceeds)
```

The limit must use the same unit and horizon as the cohort. For full runnable
examples, see [example_test.go](../evaluation/tailrisk/example_test.go).
Keep the full report for exact comparisons. A scalar rounded ES may conceal
fractional micro-units or represent a different integer at large magnitudes.
A threshold result is only one externally defined review check, not a policy
approval, forecast, or guarantee of future losses.

## 6. Composition and offline report admission

```text
reconciled ledger -- net closed-cycle PnL --> profitfactor.Compute
                 |-- checked signed loss --> tailrisk.Compute
                 `-- chronological NAV ---> drawdown.Compute
```

These are caller-owned data routes, not Go imports between kernels. Profit
factor compares realized gross profits and losses; drawdown depends on capital
order; VaR and ES depend only on the admitted loss distribution. For an
independently engineered end-to-end example, run:

```sh
go test ./evaluation/tailrisk -run '^Example' -count=1 -v
go run ./examples/closed_cycle_risk.go
go run ./examples/verify.go -only closed_cycle_risk -repeat -race
```

The first consumer integration is an offline report, not automated budgeting.
The adapter owns cohort identity, fixed unit, source revision, cutoff, completed
cycle definition, fees and open-position valuation. The intended application
integration points are `scripts/budget_v21.py:summarize` and
`internal/portfolio/risk.go`; this package does not modify those consumers.
The report must disclose:

- reduced level, N, actual observation mass `T/b`, boundary witness and exact ES;
- cohort kind (completed cycles or complete capital periods), unit, source/revision,
  cutoff timestamp, open/unresolved positions and their valuation policy;
- inclusion/exclusion counts, missing or unresolved outcomes, and the external
  eligibility rule; an undefined report must not be ranked as zero risk.

At 95% confidence, 71 completed cycles have tail mass 71/20 = 3.55 observations;
two cycles have tail mass 2/20 = 0.10. These are mathematically defined but do
not provide adequate evidence for an automatic risk-budget change. No fixed
minimum-N policy is built into the kernel. A stalled trade must not disappear
from reporting merely because it has not closed. Full-period risk requires a
complete capital marking policy; absent marks are not zero loss. Never average
weekly VaRs or ESs; recompute from pooled comparable observations, preserving
cohort identity and dependence. A valid report is descriptive, not investment
or execution advice.

Out of scope: weighted observations, EVT, extrapolation outside observed losses,
portfolio optimization, annualization, exceedance backtesting and confidence
intervals. Independent observations and statistical precision are not implied.

## 7. Verification and references

The external tests compare every field against two independent references:
expanded subobservations for small denominators and exact quantile-interval
integration for arbitrary uint32 fractions. Regression cases cover empty strict
tails, zero boundary mass, negative-only profits, signed extremes, adjacent
integers above 2^53, canonical fractions, permutations, replication, monotonicity,
affine transformations, exact signed midpoint rounding, cancellation to positive
zero, facade equivalence, pointer nilability, ownership and deterministic
cancellation across power-of-two merge and 256-element copy boundaries. The size boundary is
exercised through a test-build-only bridge without allocating a giant slice.

- [Acerbi and Tasche, On the coherence of Expected Shortfall](https://arxiv.org/abs/cond-mat/0104295).
- [Go math/big.Rat.Float64](https://pkg.go.dev/math/big#Rat.Float64).
- [Package charter](../evaluation/tailrisk/doc.go), [API](../evaluation/tailrisk/api.go),
  [five executable examples](../evaluation/tailrisk/example_test.go),
  [tutorial](TUTORIAL.md#tailrisk-foundations), [FAQ](FAQ_%26_TIPS.md#tailrisk-faq),
  [Profit Factor](PROFITFACTOR.md), [Drawdown](DRAWDOWN.md).
