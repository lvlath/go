// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import "errors"

var (
	// ErrNilContext indicates a missing context at Fit admission.
	ErrNilContext = errors.New("isotonic: nil context")
	// ErrEmpty indicates no training records.
	ErrEmpty = errors.New("isotonic: empty data")
	// ErrResource indicates an exceeded row, byte or aggregate weight budget.
	ErrResource = errors.New("isotonic: resource limit")
	// ErrNaNInf indicates a nonfinite score.
	ErrNaNInf = errors.New("isotonic: nonfinite score")
	// ErrLabel indicates a nonbinary label.
	ErrLabel = errors.New("isotonic: invalid label")
	// ErrWeight indicates an invalid individual multiplicity.
	ErrWeight = errors.New("isotonic: invalid count")
	// ErrPolicy indicates an unknown interpolation or boundary policy.
	ErrPolicy = errors.New("isotonic: invalid prediction policy")
	// ErrOutOfRange indicates a rejected score outside the fitted domain.
	ErrOutOfRange = errors.New("isotonic: outside fitted range")
	// ErrNilResult indicates an absent or uninitialized model.
	ErrNilResult = errors.New("isotonic: uninitialized result")
	// ErrInvariant indicates inconsistent internal block state.
	ErrInvariant = errors.New("isotonic: inconsistent block totals")
)
