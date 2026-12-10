// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn defines the canonical public facade and its narrow slice projection.
// It delegates to a single streaming transition without alternative mathematics.
package doubleturn

import (
	"context"
	"errors"

	"github.com/lvlath/go/timeseries/pivots"
)

// New constructs an empty causal detector with explicitly supplied, frozen options.
// The nested pivot window remains lazy, even when its configured shoulders are enormous.
//
// Implementation:
//   - Stage 1: Admit the outer geometric and temporal policy.
//   - Stage 2: Construct the public pivots stream and preserve its option error on rejection.
//   - Stage 3: Publish an independent stream with Next=0 and no previous observation.
//
// Behavior highlights:
//   - No period-sized reservation and no implicit policy defaults.
//
// Inputs:
//   - o: value configuration in original observation counts and dimensionless ratios.
//
// Returns:
//   - Configured *Stream on success; nil on any failure.
//
// Errors:
//   - ErrOption for invalid policy; errors.Is also recognizes pivots.ErrOption for invalid shoulders or width.
//
// Determinism:
//   - Identical options initialize identical empty states.
//
// Complexity:
//   - Time O(1), Space O(1); nested rings grow only with actual accepted observations.
//
// Notes:
//   - Single owner; use a separate stream for each instrument, grid or price unit.
//
// AI-Hints:
//   - Never allocate a MaxWait-sized buffer. Use a fixed candidate and elapsed-index subtraction.
func New(o Options) (*Stream, error) {
	// Stage 1: reject outer policy before constructing dependency state.
	if err := validateOptions(o); err != nil {
		return nil, err
	}
	// Stage 2: dependency owns shoulder and window-width admission.
	p, err := pivots.New(o.Pivots)
	if err != nil {
		return nil, errors.Join(ErrOption, err)
	}
	// Stage 3: freeze the admitted configuration; the zero automaton is empty.
	return &Stream{opts: o, pivot: p}, nil
}

// DetectResult computes the canonical ledger of confirmed neckline crossings.
// All valid input observations are admitted before any successful result can be published.
//
// Implementation:
//   - Stage 1: Admit context, explicit options and exact mask length.
//   - Stage 2: Validate finite values globally before rejecting nonpositive finite prices.
//   - Stage 3: Run the canonical transition or mathematically empty path, then publish a detached result.
//
// Behavior highlights:
//   - No provisional events; impossible geometry does not bypass price admission.
//   - Cancellation is polled on entry, every pollInterval observations and at phase completion.
//
// Inputs:
//   - ctx: usable non-nil context; canceled contexts fail before option admission.
//   - closes: chronological completed bars in a single consistent positive price unit.
//   - valid: nil or exactly len(closes); false ignores all payload bits but consumes an index.
//   - o: explicit, immutable-by-value policy.
//
// Returns:
//   - Non-nil *Result and Events on success, including empty; nil on every error.
//
// Errors:
//   - ErrInput or ctx.Err(); ErrOption; ErrShape; ErrNonFinite before ErrPrice; ErrRange during resource admission.
//   - Wrapped dependency errors retain their identity.
//
// Determinism:
//   - Increasing BreakAt, exact inclusive geometric thresholds, strict crossing of current close.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e); W=Left+Right+1, e counts published events.
//   - Impossible histories still cost O(n) admission but allocate no nested window or event backing array.
//
// Notes:
//   - Inputs are read-only and not retained; independent calls may execute concurrently.
//   - A typed nil implementation of context.Context is outside the admitted input contract.
//
// AI-Hints:
//   - Do not align a signal to C.Index or GeometryKnownAt; use BreakAt.
//   - Do not split a history into independent batches to emulate continuous detection; use Stream.
func DetectResult(ctx context.Context, closes []float64, valid []bool, o Options) (*Result, error) {
	// Stage 1: context and options precede shape and price admission.
	if ctx == nil {
		return nil, ErrInput
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s, err := New(o)
	if err != nil {
		return nil, err
	}
	if valid != nil && len(valid) != len(closes) {
		return nil, ErrShape
	}
	// Stage 2: scan the entire admitted price domain even if no pattern can fit.
	if err = validateHistory(ctx, closes, valid); err != nil {
		return nil, err
	}
	// Delegate both readiness and computation to the canonical batch kernel.
	events, err := detect(ctx, closes, valid, s)
	if err != nil {
		return nil, err
	}
	// Stage 3: transfer the private ledger only after successful computation.
	return &Result{Events: events}, nil
}

// Detect projects the canonical Result onto its caller-owned event slice.
// The wrapper retains every numerical, cancellation and ordering rule without another kernel.
//
// Implementation:
//   - Stage 1: Delegate validation and execution to DetectResult.
//   - Stage 2: Transfer the existing Events slice or propagate the error unchanged.
//
// Behavior highlights:
//   - No extra copy, filtering, sorting or numeric computation.
//
// Inputs:
//   - ctx, closes, valid, o: exactly the DetectResult contract.
//
// Returns:
//   - Non-nil owning []Event on success; nil on any failure.
//
// Errors:
//   - Identical classes and precedence to DetectResult.
//
// Determinism:
//   - Same event bits and chronological BreakAt order as DetectResult.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e); the projection itself is O(1).
//
// Notes:
//   - Prefer DetectResult for code composing Nilable result artifacts.
//
// AI-Hints:
//   - Do not duplicate the detection loop in this convenience facade.
func Detect(ctx context.Context, closes []float64, valid []bool, o Options) ([]Event, error) {
	r, err := DetectResult(ctx, closes, valid, o)
	if err != nil {
		return nil, err
	}
	return r.Events, nil
}

// DetectTops returns only confirmed double tops from the canonical two-kind ledger.
// A competing bottom still participates in the original candidate replacement policy.
//
// Implementation:
//   - Stage 1: run Detect with the complete explicit policy and input admission.
//   - Stage 2: select Top events in original publication order.
//   - Stage 3: publish independently owned storage or discard it on cancellation.
//
// Behavior highlights:
//   - No change to pivot windows, thresholds, replacement, or breakout timing.
//
// Inputs:
//   - ctx, closes, valid, o: identical to DetectResult.
//
// Returns:
//   - Non-nil owning slice on success, including no tops; nil on error.
//
// Errors:
//   - DetectResult errors and ctx.Err() during projection.
//
// Determinism:
//   - Stable subsequence of Detect with unchanged event values and indices.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e), including the full canonical ledger.
//
// Notes:
//   - Use DetectResult once if the consumer needs both kinds.
//
// AI-Hints:
//   - Never disable bottom candidates before detection to implement this filter.
func DetectTops(ctx context.Context, closes []float64, valid []bool, o Options) ([]Event, error) {
	return detectKind(ctx, closes, valid, o, Top)
}

// DetectBottoms returns only confirmed double bottoms from the canonical ledger.
// Competing tops continue to participate in the underlying state transition.
//
// Implementation:
//   - Stage 1: admit and detect both kinds through Detect.
//   - Stage 2: select Bottom events without changing their order or fields.
//   - Stage 3: publish the detached subset after cancellation checks.
//
// Behavior highlights:
//   - Missing observations and strict crossing semantics are preserved unchanged.
//
// Inputs:
//   - ctx, closes, valid, o: identical to DetectResult.
//
// Returns:
//   - Non-nil owning slice on success, nil on any failure.
//
// Errors:
//   - DetectResult errors and ctx.Err() during projection.
//
// Determinism:
//   - Stable subsequence of Detect in increasing BreakAt order.
//
// Complexity:
//   - Time O(n+e), Space O(min(W,n)+e), including the full canonical ledger.
//
// Notes:
//   - Filtering is not a different detection mode.
//
// AI-Hints:
//   - Do not join signals at pivot Index or GeometryKnownAt instead of BreakAt.
func DetectBottoms(ctx context.Context, closes []float64, valid []bool, o Options) ([]Event, error) {
	return detectKind(ctx, closes, valid, o, Bottom)
}

// detectKind projects an unpublished ledger onto one fixed public event kind.
// Counting before allocation prevents a small subset from retaining the full array.
//
// Implementation:
//   - Stage 1: delegate to Detect; retain its error identity.
//   - Stage 2: count matches with bounded cancellation polling.
//   - Stage 3: reuse an all-matching ledger or allocate and fill an exact-size subset.
//
// Inputs: Detect inputs and a kind supplied by a public wrapper.
// Returns: detached non-nil slice or nil on failure.
// Errors: Detect errors and ctx.Err() during either scan.
// Determinism: stable forward scans; no sorting or numeric recomputation.
// Complexity: O(n+e) time and O(min(W,n)+e) peak space.
// AI-Hints: never expose a slice view retaining discarded events.
func detectKind(ctx context.Context, closes []float64, valid []bool, o Options, kind Kind) ([]Event, error) {
	events, err := Detect(ctx, closes, valid, o)
	if err != nil {
		return nil, err
	}
	// Count matches before allocating the exact subset payload.
	count := 0
	for i, event := range events {
		if i%pollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		if event.Candidate.Kind == kind {
			count++
		}
	}
	if count != len(events) {
		// The canonical ledger is still private, including its discarded events.
		selected := make([]Event, 0, count)
		for i, event := range events {
			if i%pollInterval == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			if event.Candidate.Kind == kind {
				selected = append(selected, event)
			}
		}
		events = selected
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return events, nil
}
