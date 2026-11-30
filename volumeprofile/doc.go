// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile computes exact fixed-range executed-volume profiles.
// It identifies a point of control and a deterministic contiguous value area
// using discrete signed price ticks and unsigned integer volume lots.
//
// # Domain scope and non-goals
//
// Trade is a recorded execution, Options fixes the uniform price grid, and
// Result carries the histogram, POC, VAL and VAH. Compute implements only
// trade-bins-v1. Compute70Percent and ComputeFullVolume select explicit BPS
// presets and delegate to Compute. Options.BinBounds safely decodes a selected
// bin into signed inclusive-low/exclusive-high ticks without a signed span.
// It does not infer executions from OHLCV bars, model order-book
// liquidity, choose a visible range, infer timestamps or sessions, deduplicate
// IDs, convert market units, or claim parity with a charting platform.
//
// # Contract laws
//
//   - Shape: Bins is in [1,65536], TicksPerBin is positive, and ValueAreaBPS
//     is in [1,10000]. Options{} is invalid. Nil/empty trades are accepted.
//     Presets select StandardValueAreaBPS or FullVolumeBPS only; the grid remains explicit.
//   - Numeric: signed prices are exact; lots and all published sums are uint64.
//     Only the mathematical exclusive upper grid tick must fit int64, not the
//     signed span. Bins are half-open, including the lower and excluding the
//     upper edge. Every price is checked, including zero-volume trades.
//   - Determinism: bins are ordered by ascending price; POC ties choose the
//     lowest index. VA grows one adjacent bin at a time, left on ties, until
//     ceil(total*BPS/10000) is covered. Empty tails need not be included.
//   - Empty state: zero total yields Valid=false, Reason="no_volume", POC,
//     VAL and VAH equal -1, and an allocated all-zero histogram.
//   - Error precedence: context, option domains, grid overflow, all trade
//     prices in input order, then volume accumulation and finalization.
//     Use errors.Is with ErrNilContext, ErrInvalidOption, ErrRange, ErrOverflow
//     and context errors. Cancellation is observed at each polling point.
//     BinBounds validates all options and the grid before rejecting an invalid index
//     with ErrRange; it returns zero endpoints on error and has no context or trade input.
//   - Ownership: no input mutation, retention or shared output storage. The
//     caller owns Result and its slice. All errors return nil, never a partial
//     result. IsNil is a nil-receiver-safe pointer test, not a validity test.
//   - Concurrency: stateless independent calls can read the same immutable
//     input concurrently. Concurrent mutation of inputs is unsupported.
//
// # Complexity and modes
//
// Compute and its presets take time O(n+B), space O(B) output and O(1) scratch.
// BinBounds and Result.IsNil take O(1) time and space. The bin payload is bounded
// by MaxBins (512 KiB of payload); result metadata and allocator overhead are
// separate. Validation
// precedes allocation. There is no sort, implicit mode, stream or snapshot.
// Cancellation is checked at entry, phase-local index zero and every 1024
// iterations of long passes, and immediately before publication.
//
// # AI-Hints
//
// Do not compute a signed price-minus-origin, reject a representable wide grid,
// bypass range checks for zero lots, or use floating point for threshold rounding. Do not reconstruct bounds using
// signed index-times-width arithmetic: use BinBounds with the original options.
// Preserve global price-error precedence, lowest-index POC, left-neighbor ties,
// and stop as soon as the target is covered. Keep tick size, lot size, source
// coverage, revisions and evaluation cutoff in the application; do not infer
// execution opportunities from a descriptive profile. No-volume is not proof
// of feed completeness. Merge compatible session histograms before recomputing
// POC and VA; never merge indices directly. Bin-lower aggregate records
// preserve this method only; they must not be used as reconstructed raw trades for VWAP or other price statistics.
package volumeprofile
