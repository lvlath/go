// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk classifies admission and numerical failures.
// This file owns stable errors.Is identities shared by the facade and kernel.
package competingrisk

import "errors"

var (
	// ErrNilContext identifies a nil context interface.
	// A nil interface is rejected before any other admission check.
	ErrNilContext = errors.New("competingrisk: nil context")
	// ErrBudget identifies an inadmissible count or unrepresentable payload.
	// The caller limit, subject count or conservative native-byte payload is inadmissible.
	ErrBudget = errors.New("competingrisk: size limit")
	// ErrEmpty identifies a zero-sized cohort after budget admission.
	// An otherwise valid empty input cannot define an initial risk set.
	ErrEmpty = errors.New("competingrisk: empty cohort")
	// ErrTime identifies a negative duration in original input order.
	// The first malformed row is reported by original index before sorting.
	ErrTime = errors.New("competingrisk: negative duration")
	// ErrCause identifies an unsupported terminal cause code.
	// Only the three stable codes are admitted; time validation comes first in each row.
	ErrCause = errors.New("competingrisk: unknown cause")
	// ErrNumeric identifies a violated arithmetic or conservation invariant.
	// No partial curve, clipping or residual normalization is permitted.
	ErrNumeric = errors.New("competingrisk: numerical invariant")
)
