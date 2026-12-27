// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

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
func fieldError(field string, cause error) error {
	return fmt.Errorf("asof: %s: %w", field, cause)
}

// rowError retains the original zero-based input index and field name.
// The offending timestamp, revision or payload is deliberately not formatted.
func rowError(kind string, index int, field string, cause error) error {
	return fmt.Errorf("asof: %s[%d].%s: %w", kind, index, field, cause)
}

// checkContext keeps successful polls allocation-free and retains both the
// standard context classification and a distinct caller-supplied cause.
// A plain cancellation/deadline returns the original error unchanged.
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
