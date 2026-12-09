// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg exposes causal gap detection and explicit convenience facades.
// This file selects policies and adapts results without duplicating interval arithmetic.
package fvg

import "context"

// Detect identifies confirmed three-bar Fair Value Gaps in closed-bar history.
// It returns original interval boundaries, never a rounded width or fill state.
//
// Implementation:
//   - Stage 1: validate context, options, shape, nil inputs, finiteness and geometry.
//   - Stage 2: scan from the third bar and compare exact widths against MinimumWidth.
//   - Stage 3: check cancellation before publishing the detached result.
//
// Behavior highlights:
//   - Touching ranges never form a gap, even at zero minimum width.
//   - The middle bar is validated but does not impose an impulse filter.
//   - An exact width greater than MaxFloat64 is valid with finite boundaries.
//   - Successful extensions of valid, unchanged history preserve prior events.
//
// Inputs:
//   - ctx: non-nil context; cancellation is checked every 1024 records per pass.
//   - high, low: equally sized non-nil finite price slices, low <= high per bar.
//   - opts: value-copy policy with a finite nonnegative absolute width threshold.
//
// Returns:
//   - []Gap: caller-owned events in increasing ConfirmedAt order; empty is non-nil.
//   - error: nil on success; otherwise nil events, including on cancellation.
//
// Errors:
//   - ErrNilContext or ctx.Err(): missing or interrupted context.
//   - ErrInvalidOption: invalid minimum width, before inspecting the price slices.
//   - ErrShape, ErrNilInput: unequal lengths, then nil slices.
//   - ErrNonFinite, ErrBar: nonfinite prices, then invalid bar geometry.
//   - Cancellation encountered during a pass takes precedence at that poll.
//
// Determinism:
//   - Ascending original bar indices, with at most one event at each confirmation.
//   - Validation scans all finite prices before checking candle geometry.
//
// Complexity:
//   - Time O(n), Space O(g) for g events including amortized slice growth.
//   - Auxiliary storage excluding the result and its growth is O(1).
//
// Notes:
//   - Concurrent reads are safe; concurrent input mutation is unsupported.
//   - The caller owns time alignment, closure and segmentation at missing bars.
//
// AI-Hints:
//   - Pass only closed, consecutive bars; do not backdate events to First.
//   - Never use future fills to suppress confirmed events or recompute width by subtraction.
func Detect(ctx context.Context, high, low []float64, opts Options) ([]Gap, error) {
	// Reject the entire invalid history before allocating any event storage.
	if err := validate(ctx, high, low, opts); err != nil {
		return nil, err
	}

	// Delegate to the sole geometry and exact-width kernel.
	return scan(ctx, high, low, opts.MinimumWidth)
}

// DetectDefault detects every strictly positive three-bar gap in either direction.
// It selects the zero-value Options policy without introducing an implicit tolerance.
//
// Implementation:
//   - Stage 1: select Options{} with an absolute minimum of zero.
//   - Stage 2: delegate validation and detection to Detect.
//   - Stage 3: return its events and error unchanged.
//
// Behavior highlights:
//   - Touching ranges are excluded, while a one-subnormal positive width is eligible.
//
// Inputs:
//   - ctx: non-nil active context.
//   - high, low: aligned, closed, read-only finite price slices as in Detect.
//
// Returns:
//   - []Gap: detached ordered events, non-nil on success, nil on failure.
//   - error: the original Detect error or nil.
//
// Errors:
//   - The same categories and precedence as Detect with Options{}.
//
// Determinism:
//   - Exactly the same events and order as Detect with Options{}.
//
// Complexity:
//   - Time O(n), Space O(g), with no additional traversal or result copy.
//
// Notes:
//   - This shortcut has no price-scale normalization or direction restriction.
//
// AI-Hints:
//   - Use DetectWithMinimumWidth when an instrument requires a positive price-unit cutoff.
func DetectDefault(ctx context.Context, high, low []float64) ([]Gap, error) {
	return Detect(ctx, high, low, Options{})
}

// DetectWithMinimumWidth detects both directions using an explicit absolute threshold.
// It is the scalar-policy shortcut for Detect and retains the exact inclusive comparison.
//
// Implementation:
//   - Stage 1: place minimumWidth in Options without rounding or normalization.
//   - Stage 2: delegate validation and scanning to Detect.
//   - Stage 3: publish the canonical result and error unchanged.
//
// Behavior highlights:
//   - A width exactly equal to the threshold qualifies; equality caused only by rounding does not.
//
// Inputs:
//   - ctx: non-nil active context.
//   - high, low: aligned, closed, read-only finite price slices as in Detect.
//   - minimumWidth: finite nonnegative absolute price-unit threshold.
//
// Returns:
//   - []Gap: detached ordered events, non-nil on success, nil on failure.
//   - error: the original Detect error or nil.
//
// Errors:
//   - Same categories and precedence as Detect, including ErrInvalidOption for an invalid threshold.
//
// Determinism:
//   - Exactly the same events and order as Detect with the corresponding Options.
//
// Complexity:
//   - Time O(n), Space O(g), with no additional traversal or result copy.
//
// Notes:
//   - Convert tick counts or basis points to price units outside this package.
//
// AI-Hints:
//   - Do not pass a percentage or basis-point count directly as minimumWidth.
func DetectWithMinimumWidth(ctx context.Context, high, low []float64, minimumWidth float64) ([]Gap, error) {
	return Detect(ctx, high, low, Options{MinimumWidth: minimumWidth})
}

// DetectResult detects both directions and packages the events with input provenance.
// Use it when a completed batch must distinguish an empty successful scan from an absent result.
//
// Implementation:
//   - Stage 1: delegate the complete validation and detection to Detect.
//   - Stage 2: attach the validated bar count and a value copy of the options.
//   - Stage 3: recheck cancellation and publish the result without copying the event array.
//
// Behavior highlights:
//   - Every successful call returns a non-nil Result, even when no events exist.
//   - Result implements the reflect-free IsNil method used by core.Nilable.
//
// Inputs:
//   - ctx: non-nil active context.
//   - high, low: aligned, closed, read-only finite price slices as in Detect.
//   - opts: finite nonnegative absolute width policy.
//
// Returns:
//   - *Result: caller-owned events and scan metadata; nil on every error.
//   - error: a sentinel or context error; nil on success.
//
// Errors:
//   - All Detect error categories and precedence; ctx.Err() also at final publication.
//
// Determinism:
//   - Events exactly match Detect, with the original input count and options.
//
// Complexity:
//   - Time O(n), Space O(g+1); the wrapper adds only a fixed-size result header.
//
// Notes:
//   - No price slices, timestamps or context are retained in the result.
//   - Metadata describes this invocation, not a market identity or data version.
//
// AI-Hints:
//   - IsNil identifies absence, not the number of confirmed events.
//   - Keep external market identifiers and versioned timestamps alongside Result.
func DetectResult(ctx context.Context, high, low []float64, opts Options) (*Result, error) {
	// Reuse all validation and numerical decisions, including short-history behavior.
	gaps, err := Detect(ctx, high, low, opts)
	if err != nil {
		return nil, err
	}

	// Transfer the unpublished owning slice; no second event array is required.
	result := &Result{Gaps: gaps, BarCount: len(high), Options: opts}

	// Do not publish even the wrapper artifact if cancellation has been observed.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil
}

// DetectBullish returns only confirmed bullish three-bar gaps from valid closed history.
// It is a stable projection of Detect, not an alternative detection or validation rule.
//
// Implementation:
//   - Stage 1: validate and detect both directions through Detect.
//   - Stage 2: retain only Bullish events in the original confirmation order.
//   - Stage 3: detach a proper subset from the discarded array and check cancellation.
//
// Behavior highlights:
//   - Bearish events are discarded from the returned slice, not from input validation.
//   - No directional match is a successful non-nil empty slice.
//
// Inputs:
//   - ctx: non-nil active context.
//   - high, low: aligned, closed, read-only finite price slices as in Detect.
//   - opts: finite nonnegative absolute width policy.
//
// Returns:
//   - []Gap: caller-owned bullish events, non-nil on success, nil on failure.
//   - error: original Detect or projection cancellation error, nil on success.
//
// Errors:
//   - All Detect error categories; ctx.Err() during projection or publication.
//
// Determinism:
//   - Stable subsequence of Detect; indices and boundary bits remain unchanged.
//
// Complexity:
//   - Time O(n+g), Space O(g), where g counts all canonical events, not just bullish ones.
//   - A proper subset is copied once to avoid retaining the discarded event array.
//
// Notes:
//   - Use Detect once if both directional subsets are needed by the same consumer.
//
// AI-Hints:
//   - Bullish is a geometric classification, not a buy recommendation.
func DetectBullish(ctx context.Context, high, low []float64, opts Options) ([]Gap, error) {
	return detectDirection(ctx, high, low, opts, Bullish)
}

// DetectBearish returns only confirmed bearish three-bar gaps from valid closed history.
// It is a stable projection of Detect, preserving the same threshold and error precedence.
//
// Implementation:
//   - Stage 1: validate and detect both directions through Detect.
//   - Stage 2: retain only Bearish events in the original confirmation order.
//   - Stage 3: detach a proper subset from the discarded array and check cancellation.
//
// Behavior highlights:
//   - An invalid bar cannot be hidden by excluding its direction.
//   - No directional match is a successful non-nil empty slice.
//
// Inputs:
//   - ctx: non-nil active context.
//   - high, low: aligned, closed, read-only finite price slices as in Detect.
//   - opts: finite nonnegative absolute width policy.
//
// Returns:
//   - []Gap: caller-owned bearish events, non-nil on success, nil on failure.
//   - error: original Detect or projection cancellation error, nil on success.
//
// Errors:
//   - All Detect error categories; ctx.Err() during projection or publication.
//
// Determinism:
//   - Stable subsequence of Detect; indices and boundary bits remain unchanged.
//
// Complexity:
//   - Time O(n+g), Space O(g), where g counts all canonical events, not just bearish ones.
//   - A proper subset is copied once to avoid retaining the discarded event array.
//
// Notes:
//   - The direction restriction neither changes MinimumWidth nor tracks later fills.
//
// AI-Hints:
//   - Bearish is a geometric classification, not proof of liquidity consumption.
func DetectBearish(ctx context.Context, high, low []float64, opts Options) ([]Gap, error) {
	return detectDirection(ctx, high, low, opts, Bearish)
}

// detectDirection projects the canonical result onto one known direction.
// It owns the intermediate slice exclusively and does not duplicate detection arithmetic.
//
// Implementation:
//   - Stage 1: obtain the fully validated, unpublished result from Detect.
//   - Stage 2: compact matching events stably, polling cancellation every 1024 events.
//   - Stage 3: copy a proper subset into exact-size storage, then check cancellation.
//
// Behavior highlights:
//   - An all-matching result requires no extra allocation; an empty subset retains no array.
//
// Inputs:
//   - ctx, high, low, opts: the Detect input contract.
//   - direction: internal selector, always Bullish or Bearish from a public wrapper.
//
// Returns:
//   - []Gap: caller-owned projection, non-nil on success, nil on failure.
//   - error: Detect failure or cancellation.
//
// Determinism:
//   - Forward stable compaction preserves the exact canonical ordering.
//
// Complexity:
//   - Time O(n+g), Space O(g), including at most one extra array of retained events.
//
// Notes:
//   - Compaction is safe only because Detect has not exposed the slice to a caller.
//
// AI-Hints:
//   - Do not return a shortened view of a large discarded array for a proper subset.
func detectDirection(ctx context.Context, high, low []float64, opts Options, direction Direction) ([]Gap, error) {
	// Validate the entire history even when only one direction is requested.
	gaps, err := Detect(ctx, high, low, opts)
	if err != nil {
		return nil, err
	}

	// The write cursor never exceeds the read index, so unread events remain intact.
	kept := 0
	for i, gap := range gaps {
		if i%cancellationStride == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		if gap.Direction == direction {
			gaps[kept] = gap
			kept++
		}
	}

	// Reuse the canonical slice only when nothing was discarded.
	if kept != len(gaps) {
		// Exact-size storage avoids retaining the unused tail, including for kept == 0.
		selected := make([]Gap, kept)
		copy(selected, gaps[:kept])
		gaps = selected
	}

	// Preserve the atomic failure law after all projection work.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return gaps, nil
}
