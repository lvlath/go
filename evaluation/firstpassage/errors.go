// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage defines stable failure categories for episode admission.
// This file owns the sentinels and original-index diagnostic wrapping.
package firstpassage

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext rejects a nil context interface before any method call.
	// This is the first admission error; typed-nil implementations with unusable methods
	// are outside the accepted context contract. Use errors.Is, not error text.
	ErrNilContext = errors.New("firstpassage: nil context")

	// ErrWindow rejects malformed risk endpoints, positive spacing or knowledge cutoff.
	// Origin<End, Step>0, AsOf>=Origin and exact distance divisibility are all required.
	// This precedes row validation and never denotes a missing observation.
	ErrWindow = errors.New("firstpassage: invalid window")

	// ErrGrid identifies a row outside the post-origin lattice or misaligned with Step.
	// It is the first per-row check and is wrapped with the original slice index.
	// Missing lattice ticks are admitted; unexpected coordinates are not.
	ErrGrid = errors.New("firstpassage: off grid or out of range")

	// ErrOrder identifies a duplicate or descending observation coordinate.
	// It follows ErrGrid and precedes availability and mask checks on the same row.
	// The evaluator does not repair ordering or consolidate multiple source messages.
	ErrOrder = errors.New("firstpassage: non-increasing observation")

	// ErrTime identifies evidence available before its occurrence or after AsOf.
	// It follows grid and order checks and precedes mask validation on the same row.
	// Nonmonotone arrival times are lawful; future supplied rows are not Pending.
	ErrTime = errors.New("firstpassage: invalid availability")

	// ErrMask identifies asserted predicates on an explicitly missing observation.
	// Both flags must be false when Valid is false; this is the last per-row guard.
	// A lawful explicit loss can later establish Censored without an error.
	ErrMask = errors.New("firstpassage: asserted event on missing observation")
)

// rowError preserves the row-validation sentinel and original slice index.
// Diagnostic text identifies the failed coordinate without becoming machine protocol.
// Implementation: wrap the sentinel with %w and format the original input index.
// Behavior highlights: errors.Is continues to identify the underlying category.
// Inputs: i, zero-based source index; err, the first applicable non-nil row sentinel.
// Returns: an indexed error retaining err as its unwrap cause.
// Errors: only the supplied sentinel is classified; no new failure category is introduced.
// Determinism: same index and sentinel produce the same diagnostic.
// Complexity: O(1) on fixed-width Go architectures; bounded error-formatting allocation.
// Notes: called only on failure; the success path does not format diagnostics.
// AI-Hints: never parse this diagnostic to classify failure; use errors.Is.
func rowError(i int, err error) error {
	// Attach the original index while preserving sentinel identity.
	return fmt.Errorf("firstpassage: observation[%d]: %w", i, err)
}
