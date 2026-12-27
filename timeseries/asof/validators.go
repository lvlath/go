// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof admits ordered bitemporal inputs before computation.
// This file implements admission before any result-buffer allocation.
package asof

import (
	"context"
	"math"
	"math/bits"
)

// Match consists of a machine int, a uint8 plus padding, and an int64.
// On supported Go gc targets the word is four or eight bytes; int64 alignment
// is at most the word size. Two words plus eight bytes bound the complete
// layout (16 bytes on 32-bit, 24 on 64-bit) without unsafe or reflection.
const (
	machineWordBytes  = bits.UintSize / 8      // Go int width in bytes.
	matchStorageBytes = 2*machineWordBytes + 8 // Match payload, including padding.
)

// Diagnostic names are shared across admission phases without exposing values.
const (
	observationInput     = "observations"
	queryInput           = "queries"
	eventField           = "EventNS"
	availabilityField    = "AvailableNS"
	revisionField        = "Revision"
	decisionField        = "DecisionNS"
	maxAgeField          = "MaxAgeNS"
	maxObservationsField = "MaxObservations"
	maxQueriesField      = "MaxQueries"
)

// validateOptions admits only explicit count and age policies, in field order.
//
// Implementation:
//   - Reject negative event age first, then nonpositive observation and query limits.
//   - Return the first field-specific ErrOptions without exposing its value.
//
// Inputs: opts is the explicit by-value policy, not a partially defaulted configuration.
// Returns: nil after successful admission; otherwise a wrapped ErrOptions.
// Complexity: Time O(1), space O(1); no input scan or output allocation.
// AI-Hints: Zero age is legal; do not treat zero count limits as unlimited.
func validateOptions(opts Options) error {
	// Zero age is a meaningful exact-time policy, unlike a negative age.
	if opts.MaxAgeNS < 0 {
		return fieldError(maxAgeField, ErrOptions)
	}
	// Every admitted call needs a positive observation cap, even with empty input.
	if opts.MaxObservations <= 0 {
		return fieldError(maxObservationsField, ErrOptions)
	}
	// The query cap governs all output positions, including missing and repeated ones.
	if opts.MaxQueries <= 0 {
		return fieldError(maxQueriesField, ErrOptions)
	}
	return nil
}

// validateBudget checks inclusive count limits and int-representable output
// payload size. Division avoids overflowing the query count times element size.
//
// Implementation:
//   - Reject observation count overflow against its configured cap first.
//   - Reject the query count against both its cap and the int byte-size bound.
//
// Inputs: n and q are nonnegative slice lengths; opts has passed validateOptions.
// Returns: nil or a field-specific wrapped ErrBudget.
// Complexity: Time O(1), space O(1); no input traversal or allocation of Matches.
// Notes: Runtime allocator limits and physical memory are not guaranteed.
// AI-Hints: Divide MaxInt by element size before comparing; never multiply first.
func validateBudget(n, q int, opts Options) error {
	// Observation budget precedence is independent of whether any row can win.
	if n > opts.MaxObservations {
		return fieldError(observationInput, ErrBudget)
	}
	// The count and representable-byte gates are inclusive; division cannot overflow.
	if q > opts.MaxQueries || q > math.MaxInt/matchStorageBytes {
		return fieldError(queryInput, ErrBudget)
	}
	return nil
}

// validateObservations checks every row, including the future suffix.
// Row clocks precede the lexicographic comparison with the preceding row.
//
// Implementation:
//   - Stage 1: Poll cancellation on the observation-index schedule.
//   - Stage 2: Check event and availability clocks before predecessor order.
//   - Stage 3: Admit the complete slice, including rows beyond the last query.
//
// Inputs: ctx is non-nil; observations are borrowed read-only in delivery order.
// Returns: nil, context failure, wrapped ErrClock, or wrapped ErrOrder.
// Determinism: First invalid row wins; clock checks precede order within that row.
// Complexity: Time O(n), space O(1); no sorting, deduplication or output allocation.
// AI-Hints: Do not short-circuit future rows; admission is independent of eligibility.
func validateObservations(ctx context.Context, observations []Observation) error {
	for i, o := range observations {
		// Bound cancellation independently of the number of eligible decisions.
		if i%contextCheckInterval == 0 {
			if err := checkContext(ctx); err != nil {
				return err
			}
		}
		// Nonnegative event time makes the availability comparison sufficient.
		if o.EventNS < 0 {
			return rowError(observationInput, i, eventField, ErrClock)
		}
		if o.AvailableNS < o.EventNS {
			return rowError(observationInput, i, availabilityField, ErrClock)
		}
		if i == 0 {
			continue // The first clock-valid row has no predecessor to compare.
		}
		// Compare delivery keys directly; subtraction or revision casts are unnecessary.
		prev := observations[i-1]
		if o.AvailableNS < prev.AvailableNS {
			return rowError(observationInput, i, availabilityField, ErrOrder)
		}
		// A strictly later delivery time admits any event/revision key.
		if o.AvailableNS == prev.AvailableNS {
			if o.EventNS < prev.EventNS {
				return rowError(observationInput, i, eventField, ErrOrder)
			}
			// Only a strictly higher revision is legal for equal event and delivery clocks.
			if o.EventNS == prev.EventNS && o.Revision <= prev.Revision {
				return rowError(observationInput, i, revisionField, ErrOrder)
			}
		}
	}
	return nil
}

// validateQueries checks all decision clocks and nondecreasing query order.
// Equal times are permitted, and their complete matches must be identical.
//
// Implementation:
//   - Poll cancellation independently of observation admission.
//   - Check the decision clock and then compare with its predecessor.
//   - Return success only after the complete query sequence is admitted.
//
// Inputs: ctx is non-nil; queries are borrowed read-only.
// Returns: nil, context failure, wrapped ErrClock, or wrapped ErrOrder.
// Determinism: First invalid query index wins; negative clock precedes order.
// Complexity: Time O(q), space O(1); no normalization or result allocation.
// AI-Hints: Repeated decisions are legal; do not apply strict observation order here.
func validateQueries(ctx context.Context, queries []Query) error {
	for i, q := range queries {
		// Poll even for repeated decision times or an empty observation history.
		if i%contextCheckInterval == 0 {
			if err := checkContext(ctx); err != nil {
				return err
			}
		}
		// Negative time is a clock error even if it also reverses query order.
		if q.DecisionNS < 0 {
			return rowError(queryInput, i, decisionField, ErrClock)
		}
		// Equality is allowed; only a backward cutoff violates monotonic eligibility.
		if i > 0 && q.DecisionNS < queries[i-1].DecisionNS {
			return rowError(queryInput, i, decisionField, ErrOrder)
		}
	}
	return nil
}
