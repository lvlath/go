// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package asof classifies admission and cancellation failures.
// This file owns the sentinel identities and diagnostics for asof admission.
package asof

import (
	"context"
	"errors"
	"fmt"
)

var (
	// ErrNilContext identifies a nil context interface at admission.
	// It precedes all option, resource and input checks.
	ErrNilContext = errors.New("asof: nil context")
	// ErrOptions identifies a negative age or a nonpositive count limit.
	// All policy fields are checked before inspecting input elements.
	ErrOptions = errors.New("asof: invalid options")
	// ErrClock identifies a negative time or availability before event time.
	// Within an input row this category precedes an order violation.
	ErrClock = errors.New("asof: inconsistent clock")
	// ErrOrder identifies a duplicate delivery key or decreasing input key.
	// Equal query times are permitted; equal complete delivery keys are not.
	ErrOrder = errors.New("asof: input order")
	// ErrBudget identifies a count or output-payload size admission failure.
	// A configured count limit is inclusive, not a physical memory guarantee.
	ErrBudget = errors.New("asof: size budget")
)

// fieldError identifies the rejected option or input slice without its value.
// It is the shared diagnostic path for option and budget failures.
//
// Inputs: field is a static diagnostic name; cause is the original sentinel.
// Returns: a wrapped error with errors.Is identity; never a payload value.
// Complexity: O(1) for the bounded field names, with allocation on failure only.
// AI-Hints: Do not add actual option or slice-length values to the message.
func fieldError(field string, cause error) error {
	return fmt.Errorf("asof: %s: %w", field, cause)
}

// rowError retains the original zero-based input index and field name.
// The offending timestamp, revision or payload is deliberately not formatted.
//
// Inputs: kind/field are static names, index is the original zero-based row, cause is the sentinel.
// Returns: an error whose diagnostic locates the rejected row and preserves errors.Is.
// Complexity: O(1) on the machine-int index domain; formatting allocates on failure only.
// AI-Hints: Keep zero-based coordinates; never include the rejected observation value.
func rowError(kind string, index int, field string, cause error) error {
	return fmt.Errorf("asof: %s[%d].%s: %w", kind, index, field, cause)
}

// checkContext keeps successful polls allocation-free and retains both the
// standard context classification and a distinct caller-supplied cause.
// A plain cancellation/deadline returns the original error unchanged.
//
// Implementation:
//   - Poll Err once, returning immediately on the successful path.
//   - Retrieve Cause only on cancellation; join a distinct cause with the category.
//   - Preserve the original error if it already identifies the cause.
//
// Inputs: ctx is a non-nil usable context implementation.
// Returns: nil, the context error, or an error preserving both context identities.
// Determinism: The context owns the observed cancellation state and its cause.
// Complexity: Constant own work plus the context/error-chain lookup; no allocation
// on successful polls. Arbitrary custom context and cause costs are caller-owned.
// AI-Hints: Do not replace Err with Cause; either may be needed by errors.Is callers.
func checkContext(ctx context.Context) error {
	err := ctx.Err() // The context owns cancellation and its standard category.
	if err == nil {
		return nil // Do not retrieve a cause on the successful hot path.
	}
	if cause := context.Cause(ctx); cause != nil && !errors.Is(err, cause) {
		return errors.Join(err, cause) // Preserve both identities for errors.Is.
	}
	return err
}
