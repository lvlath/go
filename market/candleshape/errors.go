// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape defines sentinel-classified failures for morphology and result access.
// This file separates context, dimensions, numeric geometry and query errors; classify with errors.Is.
package candleshape

import "errors"

var (
	// ErrInput identifies a nil context supplied to any batch facade.
	// No bar or mask is examined in this case.
	ErrInput = errors.New("candleshape: nil context")
	// ErrShape identifies incompatible batch dimensions before any OHLC payload is read.
	// This includes a non-nil mask of the wrong length, misaligned OHLC columns,
	// or a column grid beyond the portable output-size bound.
	ErrShape = errors.New("candleshape: incompatible series dimensions")
	// ErrValue identifies a nonfinite price in an admitted bar.
	// All four prices must be finite before geometry is checked.
	ErrValue = errors.New("candleshape: nonfinite OHLC price")
	// ErrOHLC identifies a finite bar whose open or close lies outside [Low, High].
	// An inverted range also belongs to this error class.
	ErrOHLC = errors.New("candleshape: inconsistent OHLC geometry")
	// ErrNilResult identifies a query on a nil *Result, before validating the index.
	// A successful empty or all-masked result is not nil and does not produce this error.
	ErrNilResult = errors.New("candleshape: nil result")
	// ErrIndex identifies an index outside the current Result.Shapes slice.
	// A present index with a missing or undefined shape is not an index error.
	ErrIndex = errors.New("candleshape: result index out of range")
)
