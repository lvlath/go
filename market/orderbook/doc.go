// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook validates single-timestamp aggregated L2 books and derives
// exact rational microstructure metrics. L1 is supported at depth one.
//
// Both sides must be present, nonempty, strictly ordered best to worst, and
// contain positive ticks and lots. Locked and crossed books are rejected.
// Depth selects the aggregation prefix, never the storage extent. Full sides
// are validated before crossing and prefix overflow checks, then copied.
// Context cancellation is checked at each linear phase and block of 256 levels
// and immediately before publication. Errors never publish partial snapshots.
//
// Analyze borrows read-only inputs until return. Successful results own their
// full level arrays; rank queries return values and Metrics returns fresh rats.
// Concurrent reads are safe provided the result object itself is not overwritten.
// Nil and zero-value receivers are distinct invalid states.
//
// Mid and WeightedMid use only the best quotes; Imbalance uses the requested
// prefix. Each prefix sum fits uint64; wider intermediate arithmetic is exact.
// Analyze takes O(nb+na+depth) time and 16*(nb+na) bytes of level payload,
// at most 2 MiB. Rank access and bounded-width metrics take O(1) time.
//
// AI-Hints: WeightedMid is not Stoikov's learned Markov micro-price. Never
// manufacture L2 from L1, infer source synchronization, or treat displayed
// liquidity as guaranteed execution. Grid identity, provenance, availability,
// sequence reconstruction and decimal conversion belong to the caller.
package orderbook
