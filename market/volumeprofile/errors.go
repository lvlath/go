// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile defines the sentinel-first failure protocol for exact volume profiles.
// This file separates context, policy, range and arithmetic failures for errors.Is classification.
package volumeprofile

import "errors"

var (
	// ErrNilContext indicates that Compute or a coverage preset received a nil context interface.
	// This is the first admission check, before reading any grid option or trade.
	// A canceled non-nil context returns its own context error instead; supply a real context.
	ErrNilContext = errors.New("volumeprofile: nil context")

	// ErrInvalidOption indicates that width, bin count or coverage BPS violates its explicit domain.
	// The shared grid validator reports this before endpoint overflow, price or index validation.
	// Correct the declared policy rather than clamping an invalid option or inventing a default.
	ErrInvalidOption = errors.New("volumeprofile: invalid option")

	// ErrRange indicates a coordinate outside the fixed half-open grid.
	// Compute rejects out-of-grid trade prices, including zero-lot records;
	// Options.BinBounds rejects indices outside [0, Bins).
	// Classify with errors.Is; the wrapped diagnostic identifies the offending coordinate.
	ErrRange = errors.New("volumeprofile: coordinate outside grid")

	// ErrOverflow indicates that the mathematical exclusive upper tick or a mandatory volume
	// sum cannot be represented in its declared integer domain. The grid error precedes data
	// access; volume arithmetic is checked only after every price has been admitted.
	// A wide intermediate signed span alone is not an error; never substitute saturation.
	ErrOverflow = errors.New("volumeprofile: integer overflow")
)
