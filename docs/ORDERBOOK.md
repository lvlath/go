<!--
File: docs/ORDERBOOK.md
Package: github.com/lvlath/go/market/orderbook
Purpose: exact snapshot validation and feature extraction
Contract status: orderbook-snapshot-v1
Scope: single timestamp aggregated L1/L2
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->
# Order book snapshots

`Analyze(ctx, bids, asks, depth)` admits complete ordered sides and returns an owning `*SnapshotResult`. No venue, clock, sequence, grid conversion or execution model is inferred. A positive tick is an integer coordinate, not a currency amount. A positive lot is an indivisible quantity. The adapter must certify the same instrument, grid and observation time on both sides. L1 provides only K=1; a delta with zero lots deletes a level in the adapter.

## Mathematics

Let b,a be best bid/ask ticks, u,v their lots, B,A sums over the first K levels on each side.

$$S=a-b,\qquad M=\frac{a+b}{2}$$

$$W=\frac{au+bv}{u+v},\qquad I(K)=\frac{B-A}{B+A}$$

![Weighted mid](https://latex.codecogs.com/svg.image?W%3D%5Cfrac%7Bau%2Bbv%7D%7Bu%2Bv%7D)

![Imbalance](https://latex.codecogs.com/svg.image?I%3D%5Cfrac%7BB-A%7D%7BB%2BA%7D)

M and W are in ticks, I is dimensionless. Both means lie strictly between b and a, and -1 < I < 1. WeightedMid is a static best-quote statistic, not the learned Markov micro-price of [Stoikov](https://doi.org/10.1080/14697688.2018.1489139). Changing K changes neither mean. Prefix totals independently fit uint64; combined totals may need 65 bits and weighted numerator 128. No rounding is performed. Zero imbalance is 0/1.

## Admission and ownership

```text
context -> nil sides -> empty sides -> limit -> depth
   -> validate all bids -> validate all asks -> crossing
   -> sum bid prefix -> sum ask prefix -> copy bids -> copy asks
   -> final context check -> SnapshotResult
```

Price, volume, order are checked in that order at each rank. Bid order strictly decreases; ask order strictly increases. Duplicate ticks are rejected. Errors are classified through errors.Is: ErrNilContext, ErrNilSide, ErrEmptySide, ErrLimit, ErrDepth, ErrPrice, ErrVolume, ErrOrder, ErrCrossed, ErrOverflow; context errors retain their identity. Cancellation is observed before each block of at most 256 levels and before publication. Any failure returns nil. Nil receivers return ErrNilResult; zero receivers ErrUninitialized; rank failures ErrIndex. No partial values. Typed-nil context implementations are outside the contract.

Inputs must remain unchanged until return. The snapshot retains exact-length independent arrays. Every Metrics call returns three newly owned rational pointers. Copying a Metrics struct itself shares those pointers; request another Metrics to obtain independent values. Concurrent readers may mutate their own returned rationals, not overwrite the shared snapshot object. Rank methods return value copies, including the tail outside K.

## Example

Bid levels (100,8), (99,2); ask levels (102,2), (104,18). K=1 gives B=8, A=2, I=3/5; K=2 gives B=10, A=20, I=-1/3. Both give S=2, M=101, W=508/5. Rank 1 remains readable at both depths. See `market/orderbook/example_test.go` for five executable scenarios.

## Resource limits

Each side admits at most 65536 levels. Analyze takes O(nb+na+K) time and 16*(nb+na) bytes of owned level payload (2 MiB maximum), plus result metadata and allocator overhead. Inputs are excluded; keeping maximal inputs alive adds another 2 MiB of logical payload. Cancellation discards local arrays; Go GC determines reclamation time. Rank access is O(1), allocation-free on success. Metrics uses bounded-width integer arithmetic and O(1) time/space relative to book length, with fresh rational allocations. Runtime OOM is not a recoverable domain error.

## Integration boundary

Keep sequence, source, grid, timestamps and readiness outside the package. Reject stale or unsynchronized books; do not invent depth from trades or candles. Compare L1/L2 features only on matched available observations and report coverage separately. A validated book establishes displayed liquidity, not fills, queue position, latency or causality. The full rank API supports the proposed execution consumer without importing it.
