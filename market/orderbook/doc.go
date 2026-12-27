// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook validates single-timestamp aggregated L2 books and derives
// exact rational microstructure metrics. L1 is supported at depth one.
//
// # Domain and admission
//
// Level is a value-only record of a positive int64 tick and positive uint64 lot
// count. Both sides must be present, nonempty, strictly ordered best to worst,
// on one caller-certified instrument grid and observation cut. Bid ticks decrease;
// ask ticks increase. Repeated prices, locked and crossed books are rejected.
// Depth selects the aggregation prefix, never the storage extent. No implicit
// mode, depth clamp, sorting, filtering, merging or inferred source fields exist.
// Analyze is canonical; AnalyzeL1 delegates a real scalar quote pair with K=1.
//
// # Mathematics and determinism
//
// For best prices b<a and best lots u,v, SpreadTicks=a-b, Mid=(a+b)/2 and
// WeightedMid=(a*u+b*v)/(u+v). Only Imbalance=(B-A)/(B+A) uses the independent
// checked uint64 sums B,A over the first K levels. Each combined denominator can
// need 65 bits and the weighted numerator 128 bits. Exact local big.Int and big.Rat
// arithmetic preserves all admitted values without narrowing or rounding.
// Mid and WeightedMid are strictly inside the spread; Imbalance lies in (-1,1).
// No sum beyond K is required or certified. All traversal is original rank order.
//
// # Error and cancellation laws
//
// Context admission precedes nil sides (bid then ask), empty sides (bid then ask),
// limits and depth. Full bid and ask scans check price, lots and strict ordering
// in that sequence per row. Crossing is tested before bid then ask prefix sums.
// Only then are both full sides copied. Context cancellation is checked at linear
// phase entry and before blocks of at most 256 levels, including copy, and finally
// immediately before publication. The first detected error wins; errors.Is retains
// sentinel and context identity. Failure never publishes any partial snapshot.
//
// # Ownership and concurrency
//
// Analyze borrows read-only inputs until return. Successful results own their
// full level arrays; Counts returns both extents, and rank queries return scalar
// values without allocation. Metrics constructs three fresh independent rationals
// each time. Copying a returned Metrics struct shares its pointers; call again for
// independent mutation. Concurrent reads are safe provided the result object itself
// is not overwritten. IsNil tests pointer nilability only; a non-nil zero value is
// uninitialized. Accessors distinguish ErrNilResult and ErrUninitialized before
// rank validation. Typed-nil context implementations are outside the context contract.
//
// # Resources and limitations
//
// Analyze takes O(nb+na+depth) time and 16*(nb+na) bytes of owned level payload,
// at most 2 MiB, plus metadata and allocator overhead. Existing input backing arrays
// and concurrent results are excluded. Canceled local copies become unreachable;
// Go GC determines reclamation. Runtime OOM is not a domain error. Counts and rank
// access are O(1) without allocation; Metrics uses O(1) bounded-width arithmetic
// with fresh allocations, independent of book length. There is no global numerical
// cache, background worker or external dependency.
//
// # AI-Hints
//
// WeightedMid is not Stoikov's learned Markov micro-price. Never manufacture L2
// from L1, infer source synchronization, or treat displayed liquidity as guaranteed
// execution. Grid identity, provenance, availability, sequence reconstruction and
// exact decimal conversion belong to the caller. Preserve rejected/missing scheduled
// observations rather than treating them as zero imbalance. Counts, not Depth, bounds
// execution-side rank iteration; arbitrary full-side sums require their own checks.
package orderbook
