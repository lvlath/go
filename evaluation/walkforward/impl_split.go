// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward implements the canonical causal admission classifier.
// This file owns the fixed reason priority and the allocation-free classification pass.
package walkforward

import "context"

// classify assigns one admission using only validated observation and window values.
// Role and issue eligibility are fixed before checking any outcome information.
// Implementation:
//   - Locate the chronological role and its original maturity cutoff.
//   - Reject unavailable or late features in precedence order.
//   - Admit issue, then check risk containment, label presence and label maturity.
//
// Behavior highlights: period starts are inclusive; issue ends are exclusive;
// risk and label endpoints may equal the original period end.
// Inputs: row, one validated Observation; w, an admitted Window, both by value.
// Returns: a complete Admission with a nonzero Reason and CanScore implying CanIssue.
// Errors: none; malformed inputs were rejected in the preceding full pass.
// Determinism: fixed comparison priority, independent of other rows and all clocks.
// Complexity: Time O(1), Space O(1); no allocation or arithmetic on timestamps.
// Notes: equal Issue values select the same role regardless of Key or horizon.
// AI-Hints: the horizon check must precede label checks; never borrow embargo time.
func classify(row Observation, w Window) Admission {
	// Zero masks are intentionally false until their corresponding gates succeed.
	var admission Admission
	// The selected role's cutoff is used for both independent maturity constraints.
	var end int64

	// With ordered intervals, ascending comparisons uniquely locate Issue.
	switch {
	case row.Issue < w.Start || row.Issue >= w.TestEnd:
		// Exterior rows never receive a decision role, even with complete evidence.
		admission.Reason = OutOfWindow
		return admission
	case row.Issue < w.TrainEnd:
		// Training uses its own end, never the later calibration start.
		admission.Role = Train
		end = w.TrainEnd
	case row.Issue < w.CalibrationStart:
		// The first embargo is outside all decision periods.
		admission.Reason = Embargo
		return admission
	case row.Issue < w.CalibrationEnd:
		// Calibration accepts only its own half-open range of issue times.
		admission.Role = Calibration
		end = w.CalibrationEnd
	case row.Issue < w.TestStart:
		// The second embargo cannot provide maturity time for calibration.
		admission.Reason = Embargo
		return admission
	default:
		// The exterior check already established Issue < TestEnd.
		admission.Role = Test
		end = w.TestEnd
	}

	// Missing mandatory inputs prevent issuance without inspecting label metadata.
	if !row.FeaturesReady {
		admission.Reason = MissingFeatures
		return admission
	}
	// The final required input may be available exactly at Issue, not after it.
	if row.FeaturesAt > row.Issue {
		admission.Reason = LateFeatures
		return admission
	}
	// The issue-time projection is settled before evaluating either maturity coordinate.
	admission.CanIssue = true

	// Predetermined risk must fit regardless of an outcome that happened early.
	if row.HorizonEnd > end {
		admission.Reason = Overlap
		return admission
	}
	// Contained risk does not imply that its required target version is available.
	if !row.LabelReady {
		admission.Reason = MissingLabel
		return admission
	}
	// Final target availability may equal the cutoff, but never borrow later time.
	if row.LabelAt > end {
		admission.Reason = LateLabel
		return admission
	}
	// All retrospective admission gates passed; the row is issuable and scorable.
	admission.Reason = Accepted
	admission.CanScore = true
	return admission
}

// splitRows fills a private result buffer in original index order.
// The facade has already validated every row and allocated exactly len(rows) slots.
// Implementation: poll at block starts, classify each row once, then return control to Split.
// Inputs: usable ctx, read-only rows, validated window, private equally sized out.
// Returns: nil after filling all slots, or a wrapped cancellation cause.
// Errors: ctx.Err only; no malformed row reaches this kernel.
// Determinism: original row order, one assignment per row, no sorting or parallel work.
// Complexity: Time O(n), Space O(1) beyond the provided output buffer.
// Notes: on interruption out may contain a prefix, but remains private and is discarded.
// AI-Hints: never compact out or return it directly before the final publication check.
func splitRows(ctx context.Context, rows []Observation, window Window, out []Admission) error {
	// Traverse exactly the validated source indices.
	for i := range rows {
		// The classification pass has its own cancellation schedule, independent of validation.
		if i%contextStride == 0 {
			if err := checkContext(ctx); err != nil {
				return err
			}
		}
		// A single bounded classifier writes the matching private output slot.
		out[i] = classify(rows[i], window)
	}
	// Publication remains the facade's responsibility.
	return nil
}
