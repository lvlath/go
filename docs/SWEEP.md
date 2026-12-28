<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->
# Sweep: deterministic visible-depth execution estimates

Import `github.com/lvlath/go/execution/sweep`. Method: `visible-depth-sweep-v1`.
This package consumes an immutable, admitted `market/orderbook.SnapshotResult`.
It models one hypothetical order against one observed book, not an exchange fill,
liquidity reservation, queue model, latency model or price-impact forecast.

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

$$A_i=\left\lfloor\frac{q_i B}{10000}\right\rfloor$$

![Independent available lots](https://latex.codecogs.com/svg.image?A_i=\left\lfloor\frac{q_iB}{10000}\right\rfloor)

$$t_i=\min(R_i,A_i,\lfloor C_i/p_i\rfloor)$$

The budget term is omitted when disabled. With q=10000u+v, compute
`u*B + (v*B)/10000`. Both products and their sum fit uint64 because B<=10000,
v<10000 and the resulting available quantity is at most q. Never carry the
fractional remainder to another rank. In particular, two 99-lot levels at 1%
produce no executable lots, not one.

$$N=\sum_i p_it_i,\qquad N\le(2^{63}-1)(2^{64}-1)<2^{127}$$

![Exact nominal bound](https://latex.codecogs.com/svg.image?N=\sum_i%20p_it_i%3C2%5E%7B127%7D)

The kernel uses two unsigned words and checked carries. Taken is Requested minus
Remaining; the full displayed-side volume need not fit uint64. When budget is
enabled, the quotient bound proves that the debit product fits the current budget.

$$VWAP=N/Taken$$

$$CostFromBest=\begin{cases}VWAP-bestAsk&Buy\\bestBid-VWAP&Sell\end{cases}$$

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

For asks (101,3),(103,5) with K=1, Buy 6 at FullBPS gives 3+3 lots, nominal 612,
VWAP 102, cost 1 and Filled. Budget 508 gives 3+1 lots, nominal 406, VWAP 203/2,
remaining 2 and BudgetLimit. Budget 818 and request 9 consumes the entire side
and returns EndOfBook, not BudgetLimit.

## API and practical example

```go
ctx := context.Background()
book, err := orderbook.Analyze(ctx,
    []orderbook.Level{{PriceTick: 100, VolumeLots: 8}},
    []orderbook.Level{{PriceTick: 101, VolumeLots: 3}, {PriceTick: 103, VolumeLots: 5}},
    1)
if err != nil { return err }
r, err := sweep.Compute(ctx, book, sweep.Request{
    Side: sweep.Buy, Lots: 6, ParticipationBPS: sweep.FullBPS,
    UseBudget: true, BudgetTickLots: 508,
})
if err != nil { return err }
fmt.Println(r.Taken, r.Remaining, r.Notional, r.VWAP.RatString(), r.Stop)
// 4 2 406 203/2 3
```

See [API](../execution/sweep/api.go), [types](../execution/sweep/types.go),
[charter](../execution/sweep/doc.go) and [five executable scenarios](../execution/sweep/example_test.go).
There is no convenience mode, default participation or family aggregator.

## Admission, ownership and resources

Compute validates nil context, context error, Metrics (including nil/zero
snapshot), Side, Lots, participation, limit and budget in that order. Cancellation
is observed at phase boundaries, after metadata, before each block of at most
256 ranks in both passes and before publication. Snapshot accessor failures
preserve ErrSnapshot and the original cause via errors.Is. All failures return
nil result; unmet quantity is a complete successful witness. Part distinguishes
ErrNilResult from ErrIndex and returns a scalar copy or zero Part.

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
confirmed exchange executions ----------------> future impact consumer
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
The combined `examples/book_execution.go` and its `examples/verify.go` entry are
deferred until package 07 (`market/impact`) exists; no nonexistent scenario is
registered.

## Verification

```sh
gofmt -l execution/sweep
go vet ./execution/sweep
go test -count=1 ./execution/sweep
go test -race -count=1 ./execution/sweep
go test -coverprofile=sweep.cover ./execution/sweep
go test ./execution/sweep -run '^Example' -count=1 -v
go test ./execution/sweep -run '^$' -bench . -benchmem -count=3
golangci-lint run ./execution/sweep/...
```

External tests reconstruct exact amounts independently, enumerate all feasible
allocations on small books and check extreme values, stop precedence, ownership,
cancellation, concurrency and metamorphic invariants. Statement coverage is a
separate package-and-file gate, not proof of all branches. Benchmarks isolate
Metrics and provide a caller-side reference for result assembly; the latter does
not claim to measure the private production publisher in isolation.
