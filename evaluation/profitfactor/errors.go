// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package profitfactor defines stable error categories for the closed-trade batch API.
// This file centralizes context admission and defensive output-range sentinels.
package profitfactor

import "errors"

var (
	// ErrNilContext indicates that Compute received a nil context interface.
	// Admission fails before inspecting trades, even for an empty input.
	// Result is nil; use errors.Is rather than matching diagnostic text.
	ErrNilContext = errors.New("profitfactor: nil context")

	// ErrOverflow indicates an exact required ratio above math.MaxFloat64.
	// This is a defensive range boundary; an addressable int64 slice cannot reach it.
	// It is not an error for loss-free or empty input, which returns a successful
	// undefined report. If encountered, no partially computed report is published.
	ErrOverflow = errors.New("profitfactor: ratio exceeds finite float64 range")
)
