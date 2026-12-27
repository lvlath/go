// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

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
	machineWordBytes  = bits.UintSize / 8
	matchStorageBytes = 2*machineWordBytes + 8
)

// Diagnostic names are shared across admission phases without exposing values.
const (
	observationInput  = "observations"
	queryInput        = "queries"
	eventField        = "EventNS"
	availabilityField = "AvailableNS"
	revisionField     = "Revision"
	decisionField     = "DecisionNS"
)

// validateOptions admits only explicit count and age policies, in field order.
// It is O(1) and performs no input traversal or allocation of output storage.
func validateOptions(opts Options) error {
	if opts.MaxAgeNS < 0 {
		return fieldError("MaxAgeNS", ErrOptions)
	}
	if opts.MaxObservations <= 0 {
		return fieldError("MaxObservations", ErrOptions)
	}
	if opts.MaxQueries <= 0 {
		return fieldError("MaxQueries", ErrOptions)
	}
	return nil
}

// validateBudget checks inclusive count limits and int-representable output
// payload size. Division avoids overflowing the query count times element size.
// It is O(1); runtime allocator limits and physical memory are not guaranteed.
func validateBudget(n, q int, opts Options) error {
	if n > opts.MaxObservations {
		return fieldError(observationInput, ErrBudget)
	}
	if q > opts.MaxQueries || q > math.MaxInt/matchStorageBytes {
		return fieldError(queryInput, ErrBudget)
	}
	return nil
}

// validateObservations checks every row, including the future suffix.
// Row clocks precede the lexicographic comparison with the preceding row.
// Time O(n), space O(1); no sorting, deduplication or output allocation.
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
		if o.AvailableNS == prev.AvailableNS {
			if o.EventNS < prev.EventNS {
				return rowError(observationInput, i, eventField, ErrOrder)
			}
			if o.EventNS == prev.EventNS && o.Revision <= prev.Revision {
				return rowError(observationInput, i, revisionField, ErrOrder)
			}
		}
	}
	return nil
}

// validateQueries checks all decision clocks and nondecreasing query order.
// Equal times are permitted. Time O(q), space O(1); input is read-only.
func validateQueries(ctx context.Context, queries []Query) error {
	for i, q := range queries {
		if i%contextCheckInterval == 0 {
			if err := checkContext(ctx); err != nil {
				return err
			}
		}
		if q.DecisionNS < 0 {
			return rowError(queryInput, i, decisionField, ErrClock)
		}
		if i > 0 && q.DecisionNS < queries[i-1].DecisionNS {
			return rowError(queryInput, i, decisionField, ErrOrder)
		}
	}
	return nil
}
