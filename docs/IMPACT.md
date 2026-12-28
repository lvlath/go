<!--
File: docs/IMPACT.md
Package: github.com/lvlath/go/market/impact
Purpose: exact filled execution attribution
Contract status: source implementation; release admission requires repository CI
Scope: filled-markout-asof-v1
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->
# Impact: exact filled execution attribution

Import `github.com/lvlath/go/market/impact`. Measure one confirmed execution ledger, anchored to one intention, one decision midpoint, one explicit horizon and one inclusive knowledge cut. The package explains the price component of filled implementation shortfall and the subsequent observed midpoint movement; it neither executes orders nor estimates causal market impact.

## 1. Choose the correct evidence owner

| Artifact | Owner | What it proves |
|---|---|---|
| Displayed L1/L2 | [orderbook](ORDERBOOK.md) | Admitted two-sided snapshot and exact quote features |
| Modeled capacity | [sweep](SWEEP.md) | Static feasible consumption under explicit request constraints |
| As-of quote index | [asof](ASOF.md) | Latest eligible observation under declared clock and revision policy |
| Confirmed executions | Application/venue reconciliation | Unique execution identity, original price, lots, event and confirmation clocks |
| Filled attribution | impact | Exact signed price differences on admitted confirmed fills and quote witnesses |

The application joins these artifacts; impact imports only the standard library. A modeled `sweep.Part` is not an actual fill. Cumulative order updates alone cannot reconstruct per-fill prices and clocks. Keep instrument, account, venue, source revisions, quote validity, unique fill IDs and the attempted-order denominator in the caller.

## 2. Mathematics, sign and population laws

Let $s=+1$ for Buy and $s=-1$ for Sell, $M_0=(b_0+a_0)/2$ the decision midpoint, $P_i$ the execution tick and $M_i=(b_i+a_i)/2$ the midpoint available by the fill's horizon. Every value is in price ticks per lot, weighted by the fill's integer lot count $q_i$.

$$
C_i=s(P_i-M_0),\quad V_i=s(M_i-M_0),\quad K_i=s(M_i-P_i).
$$

![Attribution identity](https://latex.codecogs.com/svg.image?s%28M_i-M_0%29%3Ds%28P_i-M_0%29%2Bs%28M_i-P_i%29)

Positive Cost is adverse to the executing side. Positive Markout favors the executing side. Move describes observed signed midpoint movement, not causality. Midpoints may be half ticks; there is no additional spread adjustment.

For all confirmed rows $F$ and jointly observed rows $J\subseteq F$, the four averages are:

$$
\operatorname{CostAll}=\frac{\sum_{i\in F}q_i C_i}{\sum_{i\in F}q_i},\qquad
\operatorname{CostMatched}=\frac{\sum_{i\in J}q_i C_i}{\sum_{i\in J}q_i}.
$$

$$
\operatorname{MoveMatched}=\frac{\sum_{i\in J}q_i V_i}{\sum_{i\in J}q_i},\qquad
\operatorname{MarkoutMatched}=\frac{\sum_{i\in J}q_i K_i}{\sum_{i\in J}q_i}.
$$

The exact identity is `MoveMatched = CostMatched + MarkoutMatched`, when MatchedLots is positive. It does not generally hold with CostAll. Quantity reconciliation is independent of observation coverage:

```text
Order.Lots = FilledLots + RemainingLots
FilledLots = PendingLots + MissingLots + MatchedLots
```

### Exact integer widths

The kernel uses signed numerators in double ticks: $R=b_0+a_0$, $X_i=2P_i$, $Y_i=b_i+a_i$. Compute `R`, `X_i` and `Y_i` in `big.Int` before addition or doubling. Numerators are $s(X_i-R)$, $s(Y_i-R)$ and $s(Y_i-X_i)$. Multiply by lots, add exact wide integers and divide only at publication by twice the corresponding lot sum. Since each unweighted difference has magnitude less than $2^{64}$ and total lots at most $2^{64}-1$, every weighted accumulation has magnitude below $2^{128}$. The doubled denominator can require 65 bits. No float conversion, rounding or overflow-prone signed price addition is necessary. Reduced rational zero is `0/1`, not nil.

### Golden counterexample

Buy six lots with reference bid/ask 99/101, decision 10 ns, horizon 10 ns, age 2 ns, cut 30 ns. Marks for the first two fills have midpoint 103 and 98; no mark for the last two.

| Fill | Event | Confirmed | Lots | Tick | Due | Status | Cost | Move | Markout |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 11 | 12 | 2 | 101 | 21 | Matched | 1 | 3 | 2 |
| 2 | 15 | 16 | 1 | 99 | 25 | Matched | -1 | -2 | -1 |
| 3 | 18 | 19 | 1 | 102 | 28 | Missing | 2 | nil | nil |
| 4 | 22 | 23 | 1 | 104 | 32 | Pending | 4 | nil | nil |

Filled 5, remaining 1, matched 3, missing 1, pending 1. CostAll = 7/5, CostMatched = 1/3, MoveMatched = 4/3, MarkoutMatched = 1. Matched coverage is 3/5 of filled lots, not 3/6 of requested lots. Report both denominators when comparing routes. An unfilled residual may have been canceled; it is not position inventory.

## 3. Clocks, availability and observation state

```text
reference available <= Decision <= fill event <= confirmation <= Cut
                                  | + H
                                  v
                     quote available <= Due
```

Both reference and horizon quotes require `0 <= EventNS <= AvailableNS <= boundary`, `boundary - EventNS <= MaxAgeNS`, and `0 < BidTick < AskTick`. Reference uses DecisionNS; Mark uses checked `EventNS + HorizonNS`, never the confirmation time or CutNS. Horizon > 0, 0 <= MaxAge < Horizon, Cut >= 0. Age equality is admitted. Age zero requires event and availability exactly at the boundary. Equal timestamps require caller-certified ordering.

A fill is admissible if `DecisionNS <= EventNS <= AvailableNS <= CutNS`. Sequence is strictly increasing and positive, availability is nondecreasing, event times may be out of order. A confirmation arriving after its horizon is legal: the label matures no earlier than max(Due, fill availability), but the quote must still have been known by Due. An adapter selects the latest eligible observation; this kernel verifies its admissibility, not source completeness.

| Condition | Status or error | Cost | Move/Markout |
|---|---|---|---|
| Due > Cut; absent zero mark | Pending | defined | nil |
| Due <= Cut; absent zero mark | Missing | defined | nil |
| Due <= Cut; valid present mark | Matched | defined | defined |
| Future due with HasMark=true, or absent mark carrying payload | ErrQuote | no report | no report |
| Present elapsed mark fails time/age | ErrClock | no report | no report |
| Present elapsed mark fails price bounds | ErrQuote | no report | no report |

The adapter keeps the reason for absent marks (missing, stale, invalid, feed gap) separately. It must not pass a malformed witness as if valid or silently replace an invalid supplied mark with absence inside Measure.

## 4. Public API and ownership

| API | Contract |
|---|---|
| `Measure(ctx, order, fills, opts)` | Canonical two-pass admission and exact computation |
| `MeasureAt(ctx, order, fills, opts, cutNS)` | Replaces only CutNS in a value copy of Options; does not filter, clear or join input |
| `MeasureExact(ctx, order, fills, horizonNS, cutNS)` | Explicit zero-age policy, delegates to Measure |
| `(*Result).At(i)` | Detached copy of the current row; independently clones defined rationals |
| `(*Result).IsNil()` | Structural Nilable pointer check; not a readiness, provenance or integrity check |

`Result` is the owning report type. `Order`, `Fill`, `Quote` and `Options` carry scalar values; `Row` and `Result` expose owning pointers. Public result mutation is caller-owned. A shallow copy aliases rationals and Rows. At returns fresh rational words even for zero; nil fields stay nil. Errors publish a nil result. An explicit empty ledger (`[]impact.Fill{}`) succeeds with full remaining lots, nil Rows and undefined averages. A nil slice is ErrNilInput. A non-nil zero Result is not a published audit and has no row at index zero. Concurrent independent calls or read-only access are supported; concurrent writes to borrowed input or shared report are unsupported.

See the [public facade](../market/impact/api.go) and [type definitions](../market/impact/types.go) for all fields and error behavior.

### Minimal executable example

```go
package main

import (
    "context"
    "fmt"
    "os"
    "github.com/lvlath/go/market/impact"
)

func main() {
    order := impact.Order{Side: impact.Buy, Lots: 6, DecisionNS: 10,
        Reference: impact.Quote{EventNS: 10, AvailableNS: 10, BidTick: 99, AskTick: 101}}
    fills := []impact.Fill{
        {Sequence: 1, EventNS: 11, AvailableNS: 12, PriceTick: 101, Lots: 2,
            HasMark: true, Mark: impact.Quote{EventNS: 21, AvailableNS: 21, BidTick: 102, AskTick: 104}},
        {Sequence: 2, EventNS: 15, AvailableNS: 16, PriceTick: 99, Lots: 1,
            HasMark: true, Mark: impact.Quote{EventNS: 25, AvailableNS: 25, BidTick: 97, AskTick: 99}},
        {Sequence: 3, EventNS: 18, AvailableNS: 19, PriceTick: 102, Lots: 1},
        {Sequence: 4, EventNS: 22, AvailableNS: 23, PriceTick: 104, Lots: 1},
    }
    r, err := impact.Measure(context.Background(), order, fills,
        impact.Options{HorizonNS: 10, MaxAgeNS: 2, CutNS: 30})
    if err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
    fmt.Println(r.CostAll.RatString(), r.CostMatched.RatString(),
        r.MoveMatched.RatString(), r.MarkoutMatched.RatString())
    // 7/5 1/3 4/3 1
}
```

## 5. Admission, error priority and computation

| Scope | Ordered checks |
|---|---|
| Context | ErrNilContext, then ctx.Err() |
| Header | ErrOptions, ErrOrder, decision ErrClock, reference ErrClock, ErrQuote |
| Ledger | ErrNilInput, ErrLimit (extent/representability) |
| Each row | ErrSequence (including decreasing delivery), ErrClock, ErrFill, ErrOverfill, ErrOverflow, ErrQuote (mark presence), ErrClock (mark clocks), ErrQuote (mark prices) |
| Row access | ErrNilResult, then ErrIndex |

All row failures retain their original index and wrap the sentinel. Use `errors.Is`; do not classify by message strings. Cancellation wins when observed at an explicit polling boundary. The first pass validates even a malformed unobservable tail before result allocation. The second pass reuses local wide scratch, preserves index order and separately sums the four numerators. Publish independent rational values only after the final cancellation check. No retained partial report escapes. `MaxFills=65536` bounds row count; structural payload is at most 64 bytes per row on conventional Go targets, plus rational objects, integer words and allocator overhead. Time O(n), retained space O(n), bounded scratch O(1); At takes O(1) for unmodified bounded values. No physical RSS or latency bound is claimed.

## 6. Reproducible workflows

Five public [GoDoc examples](../market/impact/example_test.go) use explicitly engineered, heterogeneous market-like records rather than historical data. They cover side asymmetry, delayed confirmation, observation coverage, delivery/event ordering and report ownership. Run `go test ./market/impact -run '^Example' -count=1 -v`.

The standalone [book execution audit](../examples/book_execution.go) compares independent modeled and engineered-confirmation branches under one episode ID. Its intended 1s, 15s and 60s policies use 50ms, 100ms and 200ms quote ages respectively, with one cut at 16s. The adapter sorts due queries, not the fill ledger, then restores original indices. It retains source absence reasons, checks all row values with an independent rational oracle, and alters only excluded future source payloads for replay comparison. Execute it with `go run ./examples/book_execution.go`, or through the scenario registry with `go run ./examples/verify.go -only book_execution -repeat -race`.

For operational use, build separate mark witnesses per horizon from a fixed source revision. Never reuse a mark from another horizon. Keep no-fill attempts in the attempt denominator, Pending in filled weights, and stratify coverage by source, side and spread. Disable publication on provenance, reconciliation, freshness or coverage failure; do not alter order or accounting state. Report price contribution separately from fees, funding, opportunity cost, position P&L, causal effects, Kyle lambda, Amihud or Roll. Do not subtract midpoint cost again from P&L based on actual prices.

## 7. Verification

```sh
go test ./market/impact -count=1 -coverprofile=impact.cover
go tool cover -func=impact.cover
go test ./market/impact -race -count=2
go vet ./market/impact
go test ./market/impact -run '^$' -fuzz '^FuzzMeasureSmallLedger$' -fuzztime=10s
go test ./market/impact -run '^$' -bench . -benchmem -count=5
go run ./examples/verify.go -only book_execution -repeat -race
```

Package and each instrumented production file must independently meet UES coverage >=92% without rounding. Coverage is not proof of correctness: retain the independent unit-lot oracle, precedence matrix, maximum-width counterexamples, cancellation, ownership and temporal boundary tests. Full release admission also requires the repository's pinned Go toolchain, linter, whole-suite tests and scenario inventory verification.

See [Tutorial](TUTORIAL.md#impact-confirmed-execution-workflow), [FAQ](FAQ_%26_TIPS.md#impact-faq), [composition maps](PACKAGE_COMPOSITION.md) and [UES](lvlath_UES.md).
