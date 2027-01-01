<!--
File: docs/ORDERBOOK.md
Package: github.com/lvlath/go/market/orderbook
Purpose: exact snapshot admission, immutable rank access and microstructure features
Contract status: orderbook-snapshot-v1; source and GoDoc define the public API
Scope: single-timestamp aggregated L1/L2, no feed reconstruction or execution model
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->
# OrderBook - admitted L1/L2 snapshots and exact displayed-liquidity features

[Package charter](../market/orderbook/doc.go) · [API](../market/orderbook/api.go) · [Types](../market/orderbook/types.go) · [Executable examples](../market/orderbook/example_test.go) · [Package map](README.md) · [Tutorial](TUTORIAL.md#orderbook-snapshot-workflow) · [FAQ](FAQ_%26_TIPS.md#orderbook-faq)

## Contents

- [1. When to use OrderBook](#1-when-to-use-orderbook)
- [2. Data preparation and units](#2-data-preparation-and-units)
- [3. Mathematics and range proof](#3-mathematics-and-range-proof)
- [4. Public API](#4-public-api)
- [5. Admission, error precedence and cancellation](#5-admission-error-precedence-and-cancellation)
- [6. Ownership, concurrency and rank consumption](#6-ownership-concurrency-and-rank-consumption)
- [7. Executable scenarios](#7-executable-scenarios)
- [8. Integration and evaluation](#8-integration-and-evaluation)
- [9. Complexity, resources and verification](#9-complexity-resources-and-verification)

## 1. When to use OrderBook

Use `orderbook` when the application already has one synchronized, aggregated book of displayed bid and ask levels on a known instrument grid. The package validates *every* supplied level, stores an immutable detached copy, and derives exact best-price and depth-specific metrics. The result is an admission artifact suitable for feature extraction, quality gates, archival comparisons and subsequent rank-based analysis.

| Available evidence | Owning package or adapter | Distinction |
| --- | --- | --- |
| Observed displayed price levels | `orderbook.Analyze`, `AnalyzeL1` | Positive price ticks and displayed lots; no executed quantities. |
| Recorded executed price/quantity | [volumeprofile](VOLUMEPROFILE.md) | Fixed-grid execution histogram, POC and contiguous value area; different numeric domain. |
| Classified execution direction | [cvd](CVD.md) | Signed trade flow with explicit unknown-volume policy, not resting liquidity. |
| Admitted price/weight sequence | [vwap](VWAP.md) | Explicit anchored price-volume mean; not a best-quote weighted mid. |
| Deltas, missing sequences, quote freshness | Caller / venue adapter | Transport, sequencing, deletion, timestamp and grid validation are outside the kernel. |

OrderBook is deliberately not a streaming reconstructor, L3 queue estimator, order execution simulator, or learned micro-price model. It does not estimate fill probability, cancellations, latency, hidden depth, impact or profitability. The displayed quantities describe only the supplied observation. It has no package dependencies outside the standard library.

## 2. Data preparation and units

An admitted `Level` has a strictly positive `int64` `PriceTick` and a strictly positive `uint64` `VolumeLots`. A tick is an integer price coordinate, not a currency amount. A lot is an indivisible quantity. For example, on an instrument with tick size 0.01 quote units and lot size 0.00001 base units, `(6249950,840)` represents price 62499.50 and displayed quantity 0.00840 base units. These are illustrative grid values, not an actual market observation or universal exchange filters.

Convert source decimals exactly using the instrument's versioned grid; reject an unrepresentable or off-grid value rather than silently rounding a floating-point conversion. Persist the source, instrument, grid revision, sequence, event timestamp, available-at timestamp, and declared L1/L2 coverage with the caller's observation. Never join different source cuts simply because the two timestamps print the same value.

- Both slices must be present and nonempty. Bids strictly decrease in tick, asks strictly increase; rank zero is best. A repeated tick is a malformed aggregated side, not an invitation to merge records.
- Each side contains at most `MaxLevels = 65536` levels. `1 <= depth <= min(len(bids),len(asks))`. Depth selects only the feature prefix, never storage. There is no default K, silent clamp, or hidden full-book aggregation.
- For an actual best-quote pair (`bookTicker`), use `AnalyzeL1` or explicitly call `Analyze` with one level per side and K=1. If either side is missing, retain an unavailable record; a scalar zero `Level` is invalid rather than a missing-side flag.
- For L2, materialize the venue's synchronized snapshot and update sequence first. Apply deletion deltas (zero lots) in the adapter; do not pass them as materialized levels. On a gap, follow that venue's resynchronization protocol and withhold features until admission is justified. The library cannot attest that a structurally valid book is fresh, authentic or complete.

## 3. Mathematics and range proof

Let b,a be best bid/ask ticks, u,v their displayed lots; B and A are the independent checked totals of the first K levels of each side. K is fixed before inspecting the outcome.

$$
S=a-b,\qquad M=\frac{a+b}{2}
$$

$$
W=\frac{au+bv}{u+v},\qquad I(K)=\frac{B-A}{B+A}
$$

![Spread and arithmetic mid](https://latex.codecogs.com/svg.image?S%3Da-b%2C%5Cquad%20M%3D%5Cfrac%7Ba%2Bb%7D%7B2%7D)

![Weighted mid](https://latex.codecogs.com/svg.image?W%3D%5Cfrac%7Bau%2Bbv%7D%7Bu%2Bv%7D)

![Imbalance](https://latex.codecogs.com/svg.image?I%28K%29%3D%5Cfrac%7BB-A%7D%7BB%2BA%7D)

| Metric | Units | Guaranteed domain |
| --- | --- | --- |
| `SpreadTicks` | ticks | Integer [1, MaxInt64-1]. Positivity and ordering are checked before subtraction. |
| `Mid` | ticks | Exact rational strictly inside (b,a). It may be a fractional tick. |
| `WeightedMid` | ticks | Exact opposite-side-weighted best-price mean strictly inside (b,a). |
| `Imbalance` | dimensionless | Exact rational in (-1,+1). Balanced prefixes give canonical 0/1. |

The strict bounds follow because u,v,B,A are positive; M and W are convex combinations of two distinct prices. The weighted mean moves toward the ask as the best bid quantity grows, holding other operands fixed. The identity

$$
W=M+\frac{S}{2}I(1)
$$

is valid **only for the top-level imbalance**. If K changes, M and W stay fixed for the same quote pair. I(K) can change sign. `WeightedMid` is a static snapshot statistic, not the learned Markov micro-price of [Stoikov, The micro-price (2018)](https://doi.org/10.1080/14697688.2018.1489139), which requires state transitions, future prices, estimation and held-out validation. Do not use that name for W in a feature registry.

**Worked vector:** bid `(100,8),(99,2)`; ask `(102,2),(104,18)`.

| K | B | A | S | M | W | I(K) | Counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 2 | 2 | 101 | 508/5 | 3/5 | 2/2 |
| 2 | 10 | 20 | 2 | 101 | 508/5 | -1/3 | 2/2 |

The second rank remains accessible at K=1. Replacing u,v with B,A in W at K=2 would return 302/3, which is not this method.

**Wide arithmetic:** each prefix sum must fit uint64 independently. Addition uses `bits.Add64` and rejects a carry; tail totals beyond K are not calculated. The sum of two unsigned 64-bit values may require 65 bits; so may the best-level lot denominator. The signed imbalance numerator must not use unsigned subtraction. The weighted numerator is bounded above by `2*MaxInt64*MaxUint64 < 2^128` and can require 128 bits. Even the sum of two positive price ticks can exceed MaxInt64. All arithmetic for M, W and I widens each operand to a local `big.Int` before summing, subtracting or multiplying, then uses `big.Rat.SetFrac` to produce independent reduced fractions. No float64 conversion occurs. For b=MaxInt64-1, a=MaxInt64, u=v=MaxUint64, S=1 and both means are `18446744073709551613/2`, with I=0/1. Rounding at an application boundary is an explicit, separately documented policy.

## 4. Public API

Import `github.com/lvlath/go/market/orderbook`. The method identifier `Method = "orderbook-snapshot-v1"` is stable for this mathematical contract. There is no `Options` type because no tunable mode changes the law.

| Entry | Input / returned value | Cost and ownership |
| --- | --- | --- |
| `Analyze(ctx, bids, asks, depth)` | Complete sides and explicit K → `*SnapshotResult, error` | O(nb+na+K) time, owning copies of both full sides. |
| `AnalyzeL1(ctx, bid, ask)` | Two actual scalar `Level` values → `*SnapshotResult, error` | Exact delegation to `Analyze` at K=1; no alternative kernel. |
| `(*SnapshotResult).Metrics()` | `Metrics, error` | O(1) in length, fresh `Mid`, `WeightedMid`, `Imbalance` pointers. |
| `(*SnapshotResult).Counts()` | `bidCount, askCount int, err error` | O(1), zero allocations on success; counts not limited by K. |
| `(*SnapshotResult).Bid(rank)` | `Level, error` | O(1), zero allocations on success, highest tick at rank 0. |
| `(*SnapshotResult).Ask(rank)` | `Level, error` | O(1), zero allocations on success, lowest tick at rank 0. |
| `(*SnapshotResult).IsNil()` | `bool` | O(1), structural Nilable method; pointer identity only. |

`Metrics` includes `BestBid`/`BestAsk`, full `BidCount`/`AskCount`, the exact requested `Depth`, `BidLots`/`AskLots` for that depth, and the four mathematical values described above. No method exposes a raw stored slice or a mutable cached rational. The package's result satisfies the structural `IsNil() bool` interface without importing graph/core.

A complete minimal program (small law demonstration, not a substitute for the larger executable scenarios):

```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/market/orderbook"
)

func run() error {
    bids := []orderbook.Level{{PriceTick: 100, VolumeLots: 8}, {PriceTick: 99, VolumeLots: 2}}
    asks := []orderbook.Level{{PriceTick: 102, VolumeLots: 2}, {PriceTick: 104, VolumeLots: 18}}
    snapshot, err := orderbook.Analyze(context.Background(), bids, asks, 1)
    if err != nil { return err }
    nb, na, err := snapshot.Counts()
    if err != nil { return err }
    m, err := snapshot.Metrics()
    if err != nil { return err }
    tail, err := snapshot.Ask(na-1)
    if err != nil { return err }
    fmt.Printf("%s counts=%d/%d K=%d M=%s W=%s I=%s tail=%d:%d\n",
        orderbook.Method, nb, na, m.Depth, m.Mid.RatString(),
        m.WeightedMid.RatString(), m.Imbalance.RatString(), tail.PriceTick, tail.VolumeLots)
    return nil
}

func main() {
    if err := run(); err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
}
```

Expected output:

```text
orderbook-snapshot-v1 counts=2/2 K=1 M=101 W=508/5 I=3/5 tail=104:18
```

## 5. Admission, error precedence and cancellation

```text
                         ┌────────────────────────────┐
                         │ Borrow full sides read-only│
                         └─────────────┬──────────────┘
                                       ▼
                    context → nil → empty → limit → depth
                                       │
                  all bids → all asks → best-price relation
                                       │
                   checked bid prefix → checked ask prefix
                                       │
                   copy full bids → copy full asks → final poll
                                       ▼
                         ╔═══════════════════════════╗
                         ║    owning SnapshotResult  ║
                         ╚═══════╤═══════════╤═══════╝
                                 ▼           ▼
                          Counts/Bid/Ask    Metrics
                             scalar        fresh rats
```

Admission is deliberately phased. Errors are classified using `errors.Is`, not by matching diagnostic text. Within a row the first failure is Price, then Volume, then Order. The side and zero-based rank appear in row and overflow diagnostics. The first detected error wins.

| Stage | Error / condition |
| ---: | --- |
| 1 | `ErrNilContext`; then original `ctx.Err()` for an already canceled or expired call. Typed-nil context implementations are outside the contract. |
| 2 | `ErrNilSide`: bid then ask; all nil checks precede either empty check. |
| 3 | `ErrEmptySide`: bid then ask. |
| 4 | `ErrLimit`: side length or combined byte/index arithmetic is inadmissible. |
| 5 | `ErrDepth`: K unavailable on at least one side. |
| 6 | `ErrPrice`, `ErrVolume`, `ErrOrder`: full bid scan then full ask scan, in increasing rank order. |
| 7 | `ErrCrossed`: best bid >= best ask. |
| 8 | `ErrOverflow`: checked bid prefix then checked ask prefix. |
| 9 | Context cancellation during copying or final check; no partial snapshot. |

Context checks also occur at entry to each nonempty linear phase and before each block of up to 256 levels. Copy checks before allocation and before each block. Cancellation is cooperative, not a hard wall-clock deadline: it wins when observed. There is no retrospective invalidation after successful publication. A later structural failure on an ask must beat an earlier bid prefix overflow, because prefix accumulation cannot begin before structural admission. No partial snapshots on any failure.

Accessors (`Metrics`, `Counts`, `Bid`, `Ask`) reject a nil receiver with `ErrNilResult`, then a non-nil zero receiver with `ErrUninitialized`; rank methods subsequently reject an invalid index with `ErrIndex`. Errors return zero values (zero `Metrics`, zero counts or zero `Level`). `IsNil` is safe for both receiver states and distinguishes only a nil pointer; it is not a readiness check.

## 6. Ownership, concurrency and rank consumption

The caller borrows its arrays to the package read-only until `Analyze` returns. The result owns two exact-length arrays; even a short input subslice does not retain the caller's larger backing allocation. After successful return, the feed can reuse or clear the original buffers. Concurrent readers of the same published result are safe provided nobody overwrites the shared result object. A returned `Level` is a scalar value. Each `Metrics()` call allocates three independently mutable rationals from private integers. A plain assignment of the `Metrics` struct shares its returned rational pointers, so call the accessor again for independent ownership; never copy initialized `big.Rat` values by structure assignment.

For rank-oriented processing, read `Counts()` once and iterate the desired side from zero to count-1, checking every accessor error. `Depth` is not the full extent. The prefix sum guarantee does not bound the sum of the full side. A consumer computing band quantities or notional must implement its own exact accumulation and overflow/range policy. Neither available rank nor displayed lots prove future fills. `Counts` does not compute rational metrics and does not scan the book.

## 7. Executable scenarios

All inputs are deterministic engineered fixtures in Go source, not private order logs or claimed historical exchange observations. The six self-contained GoDoc examples use explicit nonuniform levels or twelve scheduled quote observations. They check errors rather than suppressing them and have fixed `// Output:` blocks.

| Example | Input | Practical result |
| --- | --- | --- |
| `ExampleAnalyze_depth` | 12 bid / 12 ask, K=1,5,12 | Pressure changes sign across depths without changing W; feature identity includes K. |
| `ExampleAnalyze_asymmetry` | 16 bid / 12 ask | Thin top offer, exact W, inspect visible price band beyond K through `Counts` and `Ask`. |
| `ExampleAnalyze_tail` | 12 bid / 15 ask | Reject damaged tail even at K=1; admit a separately supplied replacement. |
| `ExampleSnapshotResult_Metrics` | 12/12 | Retain evidence after adapter buffer reuse and mutation of returned rationals. |
| `ExampleAnalyze_mirror` | 12/13 reflected to 13/12 | Check spread, both price means and signed imbalance exactly. |
| `ExampleAnalyzeL1` | 12 scheduled observations | Coverage 9/12; separate missing, crossed, zero-volume refusal and valid balance. |

Run:

```sh
go test ./market/orderbook -run '^Example' -count=1 -v
```

Each example function can be extracted into a standalone `package main` with its used imports, retaining the fixture and body; the complete package tests also run locally. The source files import the owning family path, not the historical flat path. A public Playground URL requires publishing against an accessible module revision containing these APIs; no such URL is fabricated here.

## 8. Integration and evaluation

```text
Venue events / snapshots
          │  caller: grid, sequence, availability, L1/L2 status
          ▼
     orderbook ──────► full rank consumer (displayed liquidity only)
          │
          │  caller: explicit feature depth, event and available-at identity
          ▼
     readiness ledger ──► asof / walkforward ──► matured forecastscore
          │
          └──► coverage report (all scheduled observations)
```

Arrows are caller-side data flow, not Go dependencies. Preserve `Method`, K, grid and source identity in each feature record. Compare I(1) and I(K) only on matched observations with known common availability; keep the original denominator and per-reason refusals. A valid zero imbalance remains a ready value. Never infer depth K>1 from historical L1 or OHLCV. No trained or forecast model is included here. If a subsequent model requires binary64 features, explicitly define the rational conversion and retain the exact source values for diagnostics; do not round inputs before admitting the book.

The [execution/sweep](SWEEP.md) consumer reads full immutable sides directly. It owns its own request, independent per-rank participation, inclusive price and buy-budget gates, exact nominal and rational price diagnostics. Modeled parts remain distinct from confirmed fills. The [book execution audit](../examples/book_execution.go) uses orderbook, sweep, asof and [impact](IMPACT.md) to compare independent engineered ledgers and fixed-cut quote evidence; no modeled Part becomes a confirmed Fill.

## 9. Complexity, resources and verification

| Phase | Time | Additional payload |
| --- | --- | --- |
| Shape and resource admission | O(1) | O(1) |
| Full ordered validation | O(nb+na) | O(1) |
| Checked independent prefixes | O(K) | O(1) |
| Detached copy and publication | O(nb+na) | 16*(nb+na) bytes plus metadata |
| Counts and rank access | O(1) | O(1), zero allocations on success |
| Metrics | O(1) in lengths | Bounded-width integer/rational work and new rational allocations |

The maximum owned level payload is 2,097,152 bytes (2 MiB) for two sides of 65,536 levels; if equally sized input arrays remain alive, their logical payload adds another 2 MiB. This is not peak RSS or a promise that arbitrary caller backing arrays fit. Fixed metadata, allocator rounding, garbage-collection timing and simultaneously retained snapshots are excluded. Cancellation discards local copies without exposing them; physical reclamation follows Go GC. No explicit panic or recovery is used for domain errors; runtime OOM is outside the contract.

The tests are external `orderbook_test` tests: sentinel precedence, exact wide cross multiplication, unit-lot oracles, maximum ranks, both wrappers, nilability, mutation and race isolation, deterministic phase cancellation and irregular-input fuzzing. No test-only production export or external fixture is required. Run the package gate on the actual module toolchain:

```sh
gofmt -l market/orderbook
go test -count=1 ./market/orderbook
go test -race -count=1 ./market/orderbook
go vet ./market/orderbook
go test -coverprofile=orderbook.cover ./market/orderbook
go tool cover -func=orderbook.cover
go test ./market/orderbook -run '^$' -fuzz '^FuzzIrregularLots$' -fuzztime=10s
go test ./market/orderbook -run '^$' -bench . -benchmem -count=3
golangci-lint run ./market/orderbook/...
```

Evaluate the fresh coverage profile by statement weights per file as well as package total (>=92% without rounding; files without executable statements are N/A). The benchmarks isolate admission, scalar rank access, `Counts`, full sequential rank iteration, rational metrics, late-tail refusal and the L1 wrapper. Inputs are prepared before timers. Compare same-toolchain measurements; do not present cumulative allocation bytes as peak memory or a numerical correctness proof. Run the repository-wide gate and existing scenario runner separately before release.
