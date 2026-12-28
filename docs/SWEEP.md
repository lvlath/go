<!--
File: docs/SWEEP.md
Package: github.com/lvlath/go/execution/sweep
Purpose: deterministic visible-depth feasibility, exact execution witness and integration boundaries
Contract status: visible-depth-sweep-v1; source and GoDoc define the public API
Scope: one admitted immutable order book, whole lots, exact nominal and rational price diagnostics
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->
# Sweep: deterministic visible-depth execution estimates

[Package charter](../execution/sweep/doc.go) · [API](../execution/sweep/api.go) · [Types](../execution/sweep/types.go) · [Executable examples](../execution/sweep/example_test.go) · [Package map](README.md) · [Tutorial](TUTORIAL.md#sweep-visible-depth-workflow) · [FAQ](FAQ_%26_TIPS.md#sweep-faq)

Import `github.com/lvlath/go/execution/sweep`. Method: `visible-depth-sweep-v1`.
This package consumes an immutable, admitted `market/orderbook.SnapshotResult`.
It models one hypothetical order against one observed book, not an exchange fill,
liquidity reservation, queue model, latency model or price-impact forecast.

## When to use Sweep

| Input and question | Owner | Evidence returned |
|---|---|---|
| Synchronized displayed L1/L2; is the full snapshot admissible? | [orderbook](ORDERBOOK.md) | Immutable rank storage, exact quote/depth metrics. |
| Admitted book; how much of a requested quantity fits explicit static constraints? | `sweep.Compute` | Positive parts, exact nominal, modeled average price, adverse distance, unmet quantity and stop. |
| Recorded executions; where did quantity trade? | [volumeprofile](VOLUMEPROFILE.md) | Executed-volume histogram, not an estimate of available book liquidity. |
| Recorded price/volume series; what is an anchored average? | [vwap](VWAP.md) | Anchored price-volume statistic, not a visible-depth witness. |

A deterministic sweep is useful for a pre-execution feasibility check, a shadow
liquidity study, an inventory-reduction scenario or an exact audit of a static
execution hypothesis. Source gaps, queue priority, actual order timing, venue
minimum size and fees require an external policy. Missing observations must
remain missing; a successful zero-taken witness is not a missing observation.

## Contract and units

Prices are positive signed 64-bit ticks, quantities unsigned 64-bit whole lots,
participation integer basis points (1 through 10000), and budget/notional tick-lots.
The caller owns the instrument, grid revision, source and observation time.
A buy consumes asks in increasing price order; a sell consumes bids in decreasing
price order. Feature depth K does not truncate the full immutable side.

| Field | Meaning |
|---|---|
| Side | Buy=1 or Sell=2 |
| Lots | Positive requested lots, also required for budgeted buys |
| ParticipationBPS | Explicit 1..10000; no implicit default |
| UseLimit / LimitTick | Disabled requires zero; enabled requires positive tick |
| UseBudget / BudgetTickLots | Buy only when enabled; enabled zero is valid; disabled requires zero |

## Exact mathematics

For rank i, displayed quantity q, price p, participation B, remaining lots R
and optional remaining budget C:

$$
A_i=\left\lfloor\frac{q_i B}{10000}\right\rfloor
$$

![Independent available lots](https://latex.codecogs.com/svg.image?A_i%3D%5Cleft%5Clfloor%5Cfrac%7Bq_iB%7D%7B10000%7D%5Cright%5Crfloor)

$$
t_i=\min(R_i,A_i,\lfloor C_i/p_i\rfloor)
$$

The budget term is omitted when disabled. With q=10000u+v, compute
`u*B + (v*B)/10000`. Both products and their sum fit uint64 because B<=10000,
v<10000 and the resulting available quantity is at most q. Never carry the
fractional remainder to another rank. In particular, two 99-lot levels at 1%
produce no executable lots, not one.

$$
N=\sum_i p_it_i,\qquad N\le(2^{63}-1)(2^{64}-1)<2^{127}
$$

![Exact nominal bound](https://latex.codecogs.com/svg.image?N%3D%5Csum_i%20p_it_i%3C2%5E%7B127%7D)

The kernel uses two unsigned words and checked carries. Taken is Requested minus
Remaining; the full displayed-side volume need not fit uint64. The largest exact
nominal is `170141183460469231704017187605319778305`. A local positive-tick range
guard precedes the signed-to-unsigned conversion at rank access; a nonpositive
tick fails with both `ErrSnapshot` and `orderbook.ErrPrice`. It cannot arise
from an admitted immutable snapshot. When budget is enabled, the quotient bound
proves that the debit product fits the current budget. No overflow is converted
into a zero or saturated nominal.

### Why best-to-worst is optimal in this static model

For any two admitted buy ranks i<j, if the earlier capacity is not exhausted
and a later rank has positive allocation, moving one lot from j to i preserves
quantity and decreases cost (strict prices). It also preserves affordability.
For sell ranks the same exchange increases gross proceeds. Repeated exchanges
show that an optimal allocation is a best-to-worst prefix of positive capacities:
maximize modeled lots first, then minimize buy cost or maximize sale proceeds.
There is no probability, queue model, hidden-depth guarantee or optimization of
real-time order routing in this argument.

$$
VWAP=N/Taken
$$

$$
CostFromBest=\begin{cases}VWAP-bestAsk&Buy\\bestBid-VWAP&Sell\end{cases}
$$

Both are exact reduced rationals in ticks (average price or deterioration per
lot). The baseline is original rank zero even if its available volume is zero.
There is no extra spread charge. A zero-taken result has nil VWAP and CostFromBest,
nil Parts and a non-nil zero Notional. A zero cost on a positive fill is distinct
from an undefined cost.

### Granularity example: XRP/USDT

1% of 199 whole XRP rounds down to 1 XRP. On a 0.1 XRP/lot grid, the same
quantity is 1990 lots; 1% rounds down to 19 lots = 1.9 XRP. Grid choice is an
explicit input contract, not a display preference.

On a 0.0001 USDT/tick and 0.1 XRP/lot grid, one tick-lot represents 0.00001 USDT.
100 USDT is 10,000,000 tick-lots. At 0.7700 USDT/XRP (7700 ticks), at most 1298
lots (129.8 XRP) are affordable, assuming sufficient available quantity. The
nominal is 9,994,600 tick-lots = 99.946 USDT; the remainder is 5400 tick-lots =
0.054 USDT. The next lot would cost 100.023 USDT in total. Fees are not included.

## Stop law and witness

| Stop | Meaning |
|---|---|
| Filled (1) | Requested quantity reached; immediate stop |
| PriceLimit (2) | Next inspected price violates the inclusive limit |
| BudgetLimit (3) | Inspected admissible buy price is unaffordable, or a partially consumed level cannot fund another lot |
| EndOfBook (4) | All available ranks exhausted with remaining quantity |

At every inspected rank, check price before affordability, even when participation
would round to zero. PriceLimit wins over BudgetLimit at that rank. If a rank is
fully consumed and quantity remains, inspect the next rank if it exists. If no
rank exists, return EndOfBook, including exact exhaustion of budget. Filled wins
immediately after a consumption satisfying the request.

```text
for each rank in the complete matching side:
    poll context at bounded block boundaries
    Checked++
    if price violates limit: stop PriceLimit
    if budget enabled and C < p: stop BudgetLimit
    A = independently floored participation
    if A == 0: continue
    t = min(A, R, optional floor(C/p))
    append positive Part(rank, p, A, t)
    N += p*t; R -= t; debit C when enabled
    if R == 0: stop Filled
    if t < A and budget enabled and C < p: stop BudgetLimit
otherwise: stop EndOfBook
```

Counting and materializing passes share that single kernel. The first computes
scalar facts and exact positive-part count; resource admission precedes exact
allocation; the second repeats the law and verifies scalar agreement. Checked
counts logical ranks, not total reads in both passes. Part.Rank is the original
book index; Part(i) addresses the compact positive witness slice instead.

For asks `(101,3),(103,5)` with K=1 and FullBPS unless stated otherwise:

| Request and gate | Taken / Remaining | Checked | Notional | Stop |
|---|---|---:|---:|---|
| Buy 6, no gate | 6 / 0 | 2 | 612 | Filled |
| Buy 6, budget 508 | 4 / 2 | 2 | 406 | BudgetLimit |
| Buy 6, inclusive limit 101 | 3 / 3 | 2 | 303 | PriceLimit |
| Buy 6, limit 100, budget 0 | 0 / 6 | 1 | 0 | PriceLimit |
| Buy 6, budget 303, limit 101 | 3 / 3 | 2 | 303 | PriceLimit |
| Buy 9, budget 818 | 8 / 1 | 2 | 818 | EndOfBook |
| Buy 8, budget 818 | 8 / 0 | 2 | 818 | Filled |
| Buy 2, asks `(101,99),(102,199)`, 100 bps | 1 / 1 | 2 | 102 | EndOfBook |

In the last row only Part.Rank=1 is present, VWAP=102, CostFromBest=1: the
initial ask at tick 101 is still the reference even though it rounds to zero.
At budget 508 the exact VWAP is 203/2 and CostFromBest is 1/2; 102 tick-lots
remain, not enough for another lot at tick 103. At budget 818 no next rank exists
when the full side is consumed; do not manufacture a BudgetLimit event.

## API and practical example

`Compute(ctx, book, req) (*Result, error)` is the only mathematical entry point.
 All facades below require explicit `lots uint64` and `participationBPS uint16` after
`ctx` and `book`. They assemble the corresponding Request and delegate to
Compute without changing validation, stop priority, error classification, output
ownership or cost. They return the complete witness, not a scalar projection.

| Facade | Extra arguments (after lots, participationBPS) | Request policy |
|---|---|---|
| `ComputeBuy` | none | Buy, no price/budget limit |
| `ComputeSell` | none | Sell, no price/budget limit |
| `ComputeBuyLimit` | `limitTick int64` | Buy, inclusive ceiling |
| `ComputeSellLimit` | `limitTick int64` | Sell, inclusive floor |
| `ComputeBuyBudget` | `budgetTickLots uint64` | Buy, enabled budget even when zero |
| `ComputeBuyBudgetLimit` | `limitTick int64, budgetTickLots uint64` | Buy, both gates enabled |

Use `FullBPS` explicitly to model the entire displayed quantity. The canonical
Request is preferable for persisted scenarios, validation of externally decoded
configurations, and comparisons that vary multiple policy fields. There is no
functional-options assembly, hidden default participation, or family aggregator.
A sell does not accept a nominal budget; any minimum total proceeds requirement
is a caller-side result criterion.

### A complete budget audit

This program uses a small exact control book so every number can be checked by
hand. Run it with a module revision containing `execution/sweep`.

```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/execution/sweep"
    "github.com/lvlath/go/market/orderbook"
)

func run() error {
    ctx := context.Background()
    book, err := orderbook.Analyze(ctx,
        []orderbook.Level{{PriceTick: 100, VolumeLots: 8}},
        []orderbook.Level{{PriceTick: 101, VolumeLots: 3}, {PriceTick: 103, VolumeLots: 5}},
        1)
    if err != nil { return err }
    const budget uint64 = 508
    r, err := sweep.ComputeBuyBudget(ctx, book, 6, sweep.FullBPS, budget)
    if err != nil { return err }
    // A successful zero-taken result has no rational price.
    if r.Taken == 0 {
        fmt.Printf("no modeled lots; stop=%d\n", r.Stop)
        return nil
    }
    for i := range r.Parts {
        part, err := r.Part(i)
        if err != nil { return err }
        fmt.Printf("rank=%d tick=%d available=%d taken=%d\n",
            part.Rank, part.PriceTick, part.AvailableLots, part.TakenLots)
    }
    // The enabled budget proves this nominal fits uint64.
    fmt.Printf("taken=%d remaining=%d cost=%s VWAP=%s unused=%d stop=%d\n",
        r.Taken, r.Remaining, r.Notional, r.VWAP.RatString(), budget-r.Notional.Uint64(), r.Stop)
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
rank=0 tick=101 available=3 taken=3
rank=1 tick=103 available=5 taken=1
taken=4 remaining=2 cost=406 VWAP=203/2 unused=102 stop=3
```

### Five executable operational scenarios

| [GoDoc example](../execution/sweep/example_test.go) | Decision artifact |
|---|---|
| `ExampleCompute_budgetedPurchase` | 100 USDT envelope, 150 XRP target, external 0.10 USDT reserve; modeled 129.7 XRP meets a 125 XRP review floor. |
| `ExampleCompute_inventoryExitFloor` | Inclusive sale floor; 85 XRP modeled, 15 XRP residual remains open; gross and adverse quote amounts reported independently. |
| `ExampleCompute_participationRounding` | Same physical 8 XRP target under whole-XRP and tenth-XRP grids; first positive rank and exact deterioration change. |
| `ExampleCompute_thinDepth` | All 12 asks exhausted; 0.0076 BTC modeled, 0.0024 BTC unmet, 0.009 BTC minimum review size not reached. |
| `ExampleCompute_independentScenarios` | Compare three ETH policies under common full-size, quote ceiling and cost constraints; select one for review and verify deterministic replay. |

All examples use engineered market-shaped inputs (12 ranks per side), not
historical or live market quotes. Thresholds are explicit illustrative caller
policies, not trading recommendations or package defaults. Decimal display uses
exact rationals; it does not feed rounded values back into the calculation.

## Admission, ownership and resources

Compute validates nil context, context error, Metrics (including nil/zero
snapshot), Side, Lots, participation, limit and budget in that order. Cancellation
is observed at phase boundaries, after metadata, before each block of at most
256 ranks in both passes and before publication. Snapshot accessor failures
preserve ErrSnapshot and the original cause via errors.Is. All failures return
nil result; unmet quantity is a complete successful witness. Part distinguishes
ErrNilResult from ErrIndex and returns a scalar copy or zero Part. `IsNil()`
checks pointer identity only, including typed nil through a structural interface.
A non-nil zero `Result{}` is not a published calculation. A non-nil successful
zero-taken result has a defined zero Notional, nil Parts and undefined price
rationals. Neither IsNil nor the presence of a result establishes Filled.

| Stage | Failure and priority |
|---|---|
| Context | `ErrNilContext`, then `ctx.Err()` |
| Snapshot | `ErrSnapshot` plus `orderbook.ErrNilResult` or `orderbook.ErrUninitialized`; no invalid request masks these |
| Request | `ErrSide`, `ErrQuantity`, `ErrParticipation`, `ErrLimit`, `ErrBudget` |
| Walk and publication | Observed cancellation; `ErrSnapshot` retaining rank-access or price cause; defensive `ErrResource` for unrepresentable amount, extent or inconsistent passes |
| Part access | `ErrNilResult` before `ErrIndex`; zero Part on failure |

The witness owns its slice and exact-number objects independently of the book and
other Compute calls. Copying Result by value is shallow; mutable big.Int,
big.Rat and Parts storage are then shared. Concurrent read-only calls on the same
admitted snapshot are safe; overwriting shared input/result state is not supported.

Time O(d) for d logical inspected ranks, two passes; retained output O(k) for k
positive parts, O(1) bounded-width auxiliary state. The result payload is admitted
against MaxLevels=65536 and 32 bytes per Part on amd64 (2 MiB maximum); metadata,
allocator overhead and bounded exact-number storage are additional. Zero parts
allocate no part slice. Metrics itself produces detached bounded-size rationals.
ErrResource is a defensive extent/consistency or wide-amount refusal, not an OOM
recovery guarantee.

## Application integration and limitations

```text
validated L1/L2 cut --> orderbook --> sweep --> modeled parts and exact cost
                                             |
                                             v
                               caller scenario / reconciliation ledger
confirmed exchange executions ----------------> impact.Measure (independent ledger)
```

Only sweep imports orderbook; the arrows otherwise describe caller-side data
flow. Never synthesize L2 from L1, or record Part as a confirmed exchange Fill.
Repeated independent scenarios do not reserve depth: the caller must track already
consumed capacity before any sequential execution simulation. Legacy whole-XRP
rounding can be reproduced outside sweep by computing residual capacities in the
original units, excluding zero levels, preserving original rank mapping and using
FullBPS on the residual book. A rebuilt residual book may have a new best tick;
preserve the original quote externally when comparing legacy deterioration.
Never apply the participation rate twice or report the synthetic book as an
actual venue observation. Fees, latency, minimum exit residuals, order lifecycle,
source readiness, price impact, and money-to-signal policy belong to the caller.
The [book execution audit](../examples/book_execution.go) is registered in
`examples/verify.go` as `book_execution`; it independently pairs synthetic confirmed
fills with horizon quotes and preserves the modeled witness separately.

## Verification

```sh
gofmt -l execution/sweep
go vet ./execution/sweep
go test -count=1 ./execution/sweep
go test -race -count=1 ./execution/sweep
go test -coverprofile=sweep.cover ./execution/sweep
go test ./execution/sweep -run '^Example' -count=1 -v
go test ./execution/sweep -run '^$' -fuzz '^FuzzSmallBooks$' -fuzztime=10s
go test ./execution/sweep -run '^$' -fuzz '^FuzzWideParticipation$' -fuzztime=10s
go test ./execution/sweep -run '^$' -bench . -benchmem -count=3
golangci-lint run ./execution/sweep/...
```

External tests reconstruct exact amounts independently, enumerate all feasible
allocations on small books and derive the binding stop/rank from the optimum.
They check every admitted participation rate at MaxUint64, wide-value fuzz seeds,
facade equivalence (including errors), nilability, extreme values, stop precedence,
ownership, logical cancellation, concurrency and metamorphic invariants. All tests
are in `package sweep_test`, use the public API and require no external dataset.
Statement coverage is a separate package-and-file gate, not proof of all branches.
Some defensive errors (invalid tick on a successfully admitted immutable book,
wide accumulator overflow, impossible count mismatch) cannot be manufactured by
valid public inputs; do not add unsafe test constructors to activate them. Benchmarks isolate
Metrics and provide a caller-side reference for result assembly; the latter does
not claim to measure the private production publisher in isolation.
