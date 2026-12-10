// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines sentinel-first failure categories for all detector entry points.
// This file owns error identity; diagnostic messages may add row or arithmetic-stage context.
package cusum

import "errors"

var (
	// ErrInput rejects missing required inputs or an unconfigured receiver.
	// Context admission precedes options, shape, and row evaluation.
	ErrInput = errors.New("cusum: invalid input")

	// ErrOption rejects a non-finite or out-of-domain numerical configuration.
	// It never denotes a damaged continuation record; such records use ErrState.
	ErrOption = errors.New("cusum: invalid option")

	// ErrShape rejects a non-nil validity mask whose length differs from the input length.
	// This check precedes reading any observation, including masked data.
	ErrShape = errors.New("cusum: invalid shape")

	// ErrValue rejects NaN or infinity at an admitted observation's absolute index.
	// A false validity flag bypasses payload validation entirely.
	ErrValue = errors.New("cusum: non-finite observation")

	// ErrRange denotes rounded numerical overflow, absolute index exhaustion, or output size exhaustion.
	// Representable wide intermediate arithmetic and underflow to zero are not failures.
	ErrRange = errors.New("cusum: range exceeded")

	// ErrState rejects a malformed or incompatible continuation record without modifying a live stream.
	// This includes invalid saved Options, version mismatch, index and accumulator violations.
	ErrState = errors.New("cusum: invalid state")
)
