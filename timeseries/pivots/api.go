// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots defines the canonical batch admission and convenient detector facades.
// This file selects explicit window policies and projects confirmed events without a second kernel.
package pivots

import "context"

// DetectResult finds strict local extrema with exact two-index confirmation.
// It is the canonical batch facade; the result is detached from all inputs.
//
// Implementation:
//   - Stage 1: validate context, options, mask shape and every valid value.
//   - Stage 2: run the same comparison kernel as Push, skipping impossible windows.
//   - Stage 3: publish the result only after successful completion.
//
// Behavior highlights:
//   - The first possible confirmation is at Left+Right, not at Left.
//   - Any masked observation invalidates all windows covering its original index.
//   - Exact comparisons reject tied extrema and preserve every finite nonzero value.
//
// Inputs:
//   - ctx: non-nil cancellation context; polled on entry, every 256 observations
//     in both passes, and at phase completion.
//   - x: chronological, already closed scalar observations, in one fixed unit.
//   - valid: nil (all valid) or exactly len(x) flags; false consumes an index.
//   - opts: positive explicit shoulders with a representable full window.
//
// Returns:
//   - Non-nil Result and Events on success, even when len(Events)==0.
//   - Nil result on all errors, including cancellation; no partial artifact.
//
// Errors:
//   - ErrNilContext or ctx.Err(): checked before reading any observation.
//   - ErrOption: invalid shoulders or window width; ErrShape: mask mismatch.
//   - ErrNonFinite: valid NaN or infinity, even outside a complete window.
//   - ErrRange: unrepresentable working or result payload during computation.
//   - Structural validation precedes numeric validation, which precedes computation.
//
// Determinism:
//   - Increasing KnownAt order; strict comparisons; all extrema ties excluded.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)) auxiliary plus O(e) output storage.
//   - No window allocation when n<W, including very large valid options.
//
// Notes:
//   - Inputs are read-only and not retained; do not mutate them during execution.
//   - Independent calls are safe concurrently with read-only input slices.
//   - Only an actually nil context interface is detected; callers must supply a
//     usable Context implementation, not an interface holding an invalid typed nil.
//
// AI-Hints:
//   - Do not skip finite-value validation on the oversized-window fast path.
//   - Use KnownAt to join features to closed-bar decisions, not Index.
func DetectResult(ctx context.Context, x []float64, valid []bool, opts Options) (*Result, error) {
	// Stage 1: admit structural inputs before touching values or allocating buffers.
	width, err := validateBatch(ctx, x, valid, opts)
	if err != nil {
		return nil, err // Preserve the first structural or context failure.
	}
	// Validate the full admitted numeric domain even when no pivot is possible.
	if err := validateHistory(ctx, x, valid); err != nil {
		return nil, err
	}
	// Stage 2: delegate to the shared state transition; no alternative math here.
	events, err := detect(ctx, x, valid, opts, width)
	if err != nil {
		return nil, err // Discard any unpublished prefix on failure.
	}
	// Stage 3: transfer exclusive ownership of the completed event ledger.
	return &Result{Events: events}, nil
}

// Detect projects DetectResult onto its Events slice without copying it.
// The wrapper preserves all validation, causality, cancellation and ownership laws.
//
// Implementation:
//   - Stage 1: delegate admission and execution to DetectResult.
//   - Stage 2: transfer the detached event slice, or preserve the original error.
//
// Behavior highlights:
//   - No additional filtering, sorting or window policy is applied.
//
// Inputs:
//   - ctx, x, valid, opts: identical to DetectResult.
//
// Returns:
//   - Caller-owned non-nil slice on success; nil slice on any error.
//
// Errors:
//   - Identical sentinel and context classifications to DetectResult.
//
// Determinism:
//   - Exactly the confirmation order and value bits of DetectResult.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)) working storage plus O(e) output.
//
// Notes:
//   - The caller may edit the returned slice; the package retains no alias.
//
// AI-Hints:
//   - Do not implement another detector here; DetectResult owns the facade.
func Detect(ctx context.Context, x []float64, valid []bool, opts Options) ([]Event, error) {
	result, err := DetectResult(ctx, x, valid, opts)
	if err != nil {
		return nil, err
	}
	return result.Events, nil // Transfer the existing slice; no second event array.
}

// DetectSymmetric detects both strict extrema with the same explicit shoulder on each side.
// It is equivalent to DetectResult with Options{Left: shoulder, Right: shoulder}.
//
// Implementation:
//   - Stage 1: select the caller's symmetric window policy by value.
//   - Stage 2: delegate validation, detection and publication to DetectResult.
//
// Behavior highlights:
//   - The confirmation delay is exactly shoulder observations; W=2*shoulder+1.
//   - No default, auto-tuning or tolerance is introduced.
//
// Inputs:
//   - ctx, x, valid: the DetectResult input and ownership contract.
//   - shoulder: positive observation count; the complete width must fit int.
//
// Returns:
//   - *Result: detached canonical artifact; nil on any error.
//
// Errors:
//   - All DetectResult errors in the same order, including ErrOption on width overflow.
//
// Determinism:
//   - Identical to DetectResult for the corresponding explicit Options.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)) auxiliary plus O(e) output.
//
// Notes:
//   - The wrapper does not calculate W before the canonical validator.
//
// AI-Hints:
//   - Use asymmetric Options when feature history and acceptable confirmation lag differ.
func DetectSymmetric(ctx context.Context, x []float64, valid []bool, shoulder int) (*Result, error) {
	return DetectResult(ctx, x, valid, Options{Left: shoulder, Right: shoulder})
}

// DetectPeaks returns only strict confirmed maxima from one scalar series.
// It projects the canonical two-kind ledger without changing any pivot criterion.
//
// Implementation:
//   - Stage 1: validate and detect both kinds through Detect.
//   - Stage 2: retain Peak events in increasing KnownAt order.
//   - Stage 3: detach a proper subset and check cancellation before publication.
//
// Behavior highlights:
//   - A non-finite valid observation cannot be hidden by selecting one kind.
//   - A history with no matching peak returns a non-nil empty slice.
//
// Inputs:
//   - ctx, x, valid, opts: the Detect input contract; x may be a high-price series.
//
// Returns:
//   - []Event: exclusively owned Peak events; nil on any error.
//
// Errors:
//   - The same admission and detection errors as Detect, plus ctx.Err() during projection.
//
// Determinism:
//   - A stable subsequence of Detect with unchanged indices and value bits.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e), where e counts both canonical event kinds.
//   - A proper subset occupies O(p) retained result storage for p peaks.
//
// Notes:
//   - If both kinds are needed, prefer DetectResult once instead of two projections.
//
// AI-Hints:
//   - A confirmed peak is not a resistance-zone width, execution price or trade instruction.
func DetectPeaks(ctx context.Context, x []float64, valid []bool, opts Options) ([]Event, error) {
	return detectKind(ctx, x, valid, opts, Peak)
}

// DetectTroughs returns only strict confirmed minima from one scalar series.
// It preserves the exact window, mask and confirmation laws of the canonical detector.
//
// Implementation:
//   - Stage 1: validate and detect both kinds through Detect.
//   - Stage 2: retain Trough events in increasing KnownAt order.
//   - Stage 3: detach a proper subset and check cancellation before publication.
//
// Behavior highlights:
//   - Numeric validation covers all observations, not just eventual troughs.
//   - No matching trough is a successful non-nil empty slice.
//
// Inputs:
//   - ctx, x, valid, opts: the Detect input contract; x may be a low-price series.
//
// Returns:
//   - []Event: exclusively owned Trough events; nil on any error.
//
// Errors:
//   - The same admission and detection errors as Detect, plus ctx.Err() during projection.
//
// Determinism:
//   - A stable subsequence of Detect with unchanged indices and value bits.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e), where e counts both canonical event kinds.
//   - A proper subset occupies O(q) retained result storage for q troughs.
//
// Notes:
//   - High and low inputs are separate series; this wrapper does not align them.
//
// AI-Hints:
//   - Do not pair high/low projections by slice offset; join by original grid and KnownAt.
func DetectTroughs(ctx context.Context, x []float64, valid []bool, opts Options) ([]Event, error) {
	return detectKind(ctx, x, valid, opts, Trough)
}

// detectKind filters the unpublished canonical slice using an internal valid kind selector.
// Exclusive ownership permits stable compaction without changing caller-owned input memory.
//
// Implementation:
//   - Stage 1: obtain canonical events through Detect, including complete validation.
//   - Stage 2: compact matching events forward, checking cancellation every pollInterval events.
//   - Stage 3: copy a proper subset in bounded blocks, then check cancellation and publish.
//
// Behavior highlights:
//   - All-matching results reuse the canonical slice; an empty subset retains no array.
//
// Inputs:
//   - ctx, x, valid, opts: Detect contract; kind: Peak or Trough from a public wrapper.
//
// Returns:
//   - Non-nil owning subset or nil on any error.
//
// Errors:
//   - Original Detect errors or ctx.Err() during projection.
//
// Determinism:
//   - Forward stable compaction preserves every retained event bit-for-bit.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e); at most one additional retained-event array.
//
// Notes:
//   - The internal kind selector does not introduce a user-configurable mode.
//
// AI-Hints:
//   - Never expose a shortened view retaining a large discarded event array.
func detectKind(ctx context.Context, x []float64, valid []bool, opts Options, kind Kind) ([]Event, error) {
	// Stage 1: canonical validation cannot be bypassed by the projection.
	events, err := Detect(ctx, x, valid, opts)
	if err != nil {
		return nil, err
	}

	// Stage 2: the write cursor never overtakes the read cursor.
	kept := 0
	for i, event := range events {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err // The intermediate slice has never been published.
			}
		}
		if event.Kind == kind {
			events[kept] = event // Preserve coordinates and numeric bits verbatim.
			kept++
		}
	}

	// Stage 3: reclaim discarded storage; copying a subset is also cancellable.
	if kept != len(events) {
		selected := make([]Event, kept) // Exact size, including the empty success case.
		for start := 0; start < kept; {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			// Use the remaining length to avoid overflowing start+pollInterval.
			end := start + min(pollInterval, kept-start)
			copy(selected[start:end], events[start:end])
			start = end
		}
		events = selected
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return events, nil
}

// New constructs an empty stream with validated explicit shoulders and Next=0.
// It allocates no period-sized buffer, even for extremely large admitted windows.
//
// Implementation:
//   - Stage 1: check shoulder and width representability before allocation.
//   - Stage 2: freeze the value-copy Options and derived width in an empty stream.
//
// Behavior highlights:
//   - Zero valid history, no provisional candidate and no eager rings.
//
// Inputs:
//   - opts: positive shoulders; W must fit int and int64.
//
// Returns:
//   - A configured single-owner stream, or nil on error.
//
// Errors:
//   - ErrOption for invalid shoulders or width overflow.
//
// Determinism:
//   - The same Options always produce the same empty continuation state.
//
// Complexity:
//   - Time O(1), Space O(1); rings grow only when observations arrive.
//
// Notes:
//   - Construct independent streams for different instruments, units or price fields.
//
// AI-Hints:
//   - Do not replace lazy rings with eager make(W); long-window warm-up is valid.
func New(opts Options) (*Stream, error) {
	width, err := windowWidth(opts)
	if err != nil {
		return nil, err
	}
	return &Stream{opts: opts, width: width}, nil
}

// NewSymmetric constructs a stream using identical explicit left and right shoulders.
// Its continuation state is identical to New with the corresponding Options.
//
// Implementation:
//   - Stage 1: form the symmetric Options by value, without unchecked arithmetic.
//   - Stage 2: delegate option admission and construction to New.
//
// Behavior highlights:
//   - The first possible event arrives after 2*shoulder+1 valid observations.
//
// Inputs:
//   - shoulder: positive observation count; full width must fit int and int64.
//
// Returns:
//   - *Stream: independent empty state, or nil on error.
//
// Errors:
//   - ErrOption for nonpositive or overflowing symmetric width.
//
// Determinism:
//   - Exactly the New state for Options{Left: shoulder, Right: shoulder}.
//
// Complexity:
//   - Time O(1), Space O(1); no period-sized allocation.
//
// Notes:
//   - Restore requires the identical symmetric Options in its snapshot.
//
// AI-Hints:
//   - The shoulder is not the full period; passing W here changes the detection law.
func NewSymmetric(shoulder int) (*Stream, error) {
	return New(Options{Left: shoulder, Right: shoulder})
}
