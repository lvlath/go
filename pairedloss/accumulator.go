// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss defines the transactional streaming boundary.
// This file owns row admission, exact accumulation, fold merge and final rounding.
package pairedloss

import (
	"context"
	"fmt"
	"math"
)

// validateRow checks every available component in contract order, including nonpairs.
// No unavailable payload is classified. O(1) time and space; no receiver mutation.
func validateRow(r Row) error {
	if r.ActualValid && !finite(r.Actual) {
		return fmt.Errorf("actual: %w", ErrValue)
	}
	if r.ModelValid && !finite(r.Model) {
		return fmt.Errorf("model: %w", ErrValue)
	}
	if r.BaselineValid && !finite(r.Baseline) {
		return fmt.Errorf("baseline: %w", ErrValue)
	}
	return nil
}

// finite admits exactly the finite binary64 domain, including signed zeros.
// O(1) time and space; availability is a separate caller-owned flag.
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// accept commits one validated row. The caller has reserved one scheduled count.
// All subordinate counts are <= scheduled, so their increments also fit.
func (a *Accumulator) accept(r Row) (model, base wide, paired bool) {
	// All scheduled rows count; availability counters do not require a pair.
	a.counts[countScheduled]++
	if r.ActualValid {
		a.counts[countActual]++
	}
	if r.ModelValid {
		a.counts[countModel]++
	}
	if r.BaselineValid {
		a.counts[countBaseline]++
	}
	// Only the three-way intersection contributes to either loss total.
	paired = r.ActualValid && r.ModelValid && r.BaselineValid
	if paired {
		model, base = losses(r)
		a.model.add(&model)
		a.base.add(&base)
		a.counts[countPaired]++
	}
	return model, base, paired
}

// Add accepts one scheduled row into the exact streaming state.
// Individual wide losses do not require a representable row-delta output.
//
// Implementation:
//   - Stage 1: Validate receiver, finite available values and count capacity.
//   - Stage 2: Commit independent counts and paired exact losses.
//   - Stage 3: Return without any rounding or retaining the row.
//
// Behavior highlights: atomic on error, zero value ready, no heap row buffers.
// Inputs: r uses one target unit and three independent validity flags.
// Returns: nil on commit; otherwise the previous state is unchanged.
// Errors: ErrInput (nil receiver), ErrValue (available nonfinite), ErrRange (count).
// Determinism: validation actual/model/baseline; exact addition independent of order.
// Complexity: O(W) time, O(W) scratch, fixed W=34.
// Notes: one mutable owner; not safe under concurrent mutation.
// AI-Hints: do not call Summary to validate an Add; wide loss is admissible.
func (a *Accumulator) Add(r Row) error {
	if a == nil {
		return fmt.Errorf("Add: %w", ErrInput)
	}
	// Admission performs all fallible work before the receiver is modified.
	if err := a.admitRow(r); err != nil {
		return fmt.Errorf("Add: %w", err)
	}
	a.accept(r)
	return nil
}

// admitRow validates every available component and reserves one scheduled slot.
// A valid admitted state has every subordinate count <= Scheduled; one capacity
// check therefore protects all increments. O(1) time and space; no mutation.
func (a *Accumulator) admitRow(r Row) error {
	if err := validateRow(r); err != nil {
		return err
	}
	if a.counts[countScheduled] == math.MaxUint64 {
		return fmt.Errorf("Scheduled: %w", ErrRange)
	}
	return nil
}

// AddRows commits an entire aligned row chunk or leaves the accumulator unchanged.
// It supports context-aware replay without allocating a trace or rounding intermediate losses.
//
// Implementation:
//   - Stage 1: Admit context and non-nil receiver; copy the fixed-size exact state.
//   - Stage 2: Validate and accumulate each row into the private candidate in input order.
//   - Stage 3: Check cancellation and commit the complete candidate once.
//
// Behavior highlights:
//   - Zero-value accumulator is ready; empty chunks do not change numeric state.
//   - A chunk may succeed even if Summary or a row delta cannot be published.
//
// Inputs:
//   - ctx: usable non-nil context; rows: read-only aligned records, no duplicate identities.
//
// Returns:
//   - error: nil after commit; any error leaves counts and exact sums unchanged.
//
// Errors:
//   - ErrInput: nil context or nil receiver; ctx.Err(): observed cancellation.
//   - ErrValue: first nonfinite available value; ErrRange: first row exceeding count capacity.
//
// Determinism:
//   - Context admission, receiver admission, increasing row index, actual/model/baseline
//     before capacity per row; final cancellation poll before commit.
//
// Complexity:
//   - Time O((n+1)*W), Space O(W), W=34; one fixed-state copy, no retained row history.
//
// Notes:
//   - One mutable owner; this transaction does not commit external source offsets.
//
// AI-Hints:
//   - Retry the entire rejected chunk, never only the suffix after a failed row.
//   - Advance the external durable cursor only with the committed checkpoint.
func (a *Accumulator) AddRows(ctx context.Context, rows []Row) error {
	if err := admitContext(ctx, opAddRows); err != nil {
		return err
	}
	if a == nil {
		return fmt.Errorf("%s: %w", opAddRows, ErrInput)
	}
	// Value copy detaches all counters and limbs; there are no reference fields.
	next := *a
	if err := scan(ctx, opAddRows, len(rows), func(i int) Row { return rows[i] }, &next, nil); err != nil {
		return err
	}
	// No candidate state becomes visible if cancellation is observed at publication.
	if err := ctx.Err(); err != nil {
		return err
	}
	*a = next
	return nil
}

// Merge aggregates a disjoint compatible fold without changing the source.
// Exact sums and counts produce identical checkpoint bytes for every legal grouping.
//
// Implementation:
//   - Stage 1: Reject nil receivers, nil sources, self-merges and count overflow.
//   - Stage 2: Add counts and exact sums after capacity admission.
//   - Stage 3: Return only after the complete commit.
//
// Behavior highlights: commutative/associative for disjoint folds within capacity.
// Inputs: other is a distinct stable accumulator with compatible target units.
// Returns: nil on success; both states unchanged on failure.
// Errors: ErrInput for invalid pointers; ErrRange for total count overflow.
// Determinism: exact arithmetic, independent of fold order.
// Complexity: O(W) time, O(1) extra space.
// Notes: duplicate identity and overlap detection belong to the caller.
// AI-Hints: merge states, not per-fold MAEs; never merge overlapping folds.
func (a *Accumulator) Merge(other *Accumulator) error {
	if a == nil || other == nil || a == other {
		return fmt.Errorf("Merge: %w", ErrInput)
	}
	// Scheduled dominates every subordinate counter for both admitted states.
	if other.counts[countScheduled] > math.MaxUint64-a.counts[countScheduled] {
		return fmt.Errorf("Merge Scheduled: %w", ErrRange)
	}
	// All remaining operations are infallible for two admitted states.
	for i, c := range other.counts {
		a.counts[i] += c
	}
	a.model.add(&other.model)
	a.base.add(&other.base)
	return nil
}

// Summary rounds exact accumulated metrics without altering continuation state.
// Defined flags reflect denominator availability, not the numerical value.
//
// Implementation:
//   - Stage 1: Validate receiver and materialize counts.
//   - Stage 2: Publish exact coverage and both losses; subtract exact sums for Gain.
//   - Stage 3: Return all fields together or a zero Summary on error.
//
// Behavior highlights: can succeed even when Score cannot publish a row delta.
// Inputs: a stable accumulator; no context is needed for bounded work.
// Returns: detached Summary; undefined values and rounded zeros are positive zero.
// Errors: ErrInput (nil receiver), ErrRange (infinite rounded publication).
// Determinism: Coverage, ModelMAE, BaseMAE, Gain publication order; nearest-even.
// Complexity: O(W) time and scratch; fixed W=34.
// Notes: no mutation, concurrent mutation remains unsupported.
// AI-Hints: do not subtract rounded MAEs or divide by Scheduled.
func (a *Accumulator) Summary() (Summary, error) {
	if a == nil {
		return Summary{}, fmt.Errorf("Summary: %w", ErrInput)
	}
	// Materialize scalar metadata in a local report; nothing is committed here.
	s := Summary{
		Scheduled: a.counts[countScheduled], ActualCount: a.counts[countActual],
		ModelCount: a.counts[countModel], BaselineCount: a.counts[countBaseline],
		PairedCount: a.counts[countPaired],
	}
	if s.ActualCount != 0 {
		// Scale the numerator into dyadic units before exact integer division.
		num := shifted(s.PairedCount, unitShift)
		s.Coverage, _ = num.round(s.ActualCount, false) // Ratio is in [0,1].
		s.CoverageDefined = true
	}
	// Undefined losses retain canonical +0; never divide by a missing denominator.
	if s.PairedCount == 0 {
		return s, nil
	}
	// Publish both sides independently before attempting the signed difference.
	var ok bool
	s.ModelMAE, ok = a.model.round(s.PairedCount, false)
	if !ok {
		return Summary{}, fmt.Errorf("Summary ModelMAE: %w", ErrRange)
	}
	s.BaseMAE, ok = a.base.round(s.PairedCount, false)
	if !ok {
		return Summary{}, fmt.Errorf("Summary BaseMAE: %w", ErrRange)
	}
	delta, negative := difference(&a.base, &a.model)
	// If both nonnegative means round finite, their exact difference also rounds
	// finite: |b-m| <= max(b,m). This is not subtraction of published values.
	s.Gain, _ = delta.round(s.PairedCount, negative)
	s.LossDefined = true
	return s, nil
}
