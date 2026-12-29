// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package competingrisk

import "errors"

var (
	// ErrNilContext identifies a nil context interface.
	ErrNilContext = errors.New("competingrisk: nil context")
	// ErrBudget identifies an inadmissible count or unrepresentable payload.
	ErrBudget = errors.New("competingrisk: size limit")
	// ErrEmpty identifies a zero-sized cohort after budget admission.
	ErrEmpty = errors.New("competingrisk: empty cohort")
	// ErrTime identifies a negative duration in original input order.
	ErrTime = errors.New("competingrisk: negative duration")
	// ErrCause identifies an unsupported terminal cause code.
	ErrCause = errors.New("competingrisk: unknown cause")
	// ErrNumeric identifies a violated arithmetic or conservation invariant.
	ErrNumeric = errors.New("competingrisk: numerical invariant")
)
