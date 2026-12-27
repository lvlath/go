// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook defines snapshot admission and access errors.
// This file owns sentinel identity and rank-local diagnostic wrapping.
package orderbook

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext identifies a missing context interface, before any data admission.
	// Supply a non-nil context; typed-nil implementations are outside the supported domain.
	// Classify through errors.Is, not diagnostic string matching.
	ErrNilContext = errors.New("orderbook: nil context")
	// ErrNilSide identifies an omitted bid or ask slice, before any empty-side check.
	// An unknown side is not a zero-volume book; preserve absence in the source adapter.
	// Classify through errors.Is, not diagnostic string matching.
	ErrNilSide = errors.New("orderbook: omitted side")
	// ErrEmptySide identifies a present but empty side after both nil checks pass.
	// No best quote or two-sided metric can be defined from this input.
	// Classify through errors.Is, not diagnostic string matching.
	ErrEmptySide = errors.New("orderbook: empty side")
	// ErrLimit identifies a side above MaxLevels or an unrepresentable level payload size.
	// This resource refusal precedes depth and row checks; it is not a runtime OOM promise.
	// Classify through errors.Is, not diagnostic string matching.
	ErrLimit = errors.New("orderbook: level limit")
	// ErrDepth identifies a requested prefix outside [1,min(bidCount,askCount)].
	// Choose an explicit observable K; it is never reduced automatically.
	// Classify through errors.Is, not diagnostic string matching.
	ErrDepth = errors.New("orderbook: unavailable depth")
	// ErrPrice identifies a nonpositive tick at the first failing row in the ordered scans.
	// This check precedes lots and order at the same rank; the wrapper identifies side and rank.
	// Classify through errors.Is, not diagnostic string matching.
	ErrPrice = errors.New("orderbook: invalid tick")
	// ErrVolume identifies zero displayed lots at the first failing row with an admitted price.
	// Deletion deltas must be applied by the adapter before it supplies a snapshot.
	// Classify through errors.Is, not diagnostic string matching.
	ErrVolume = errors.New("orderbook: invalid lots")
	// ErrOrder identifies a repeated tick or a reversal of strict best-to-worst price order.
	// The failing rank is wrapped; sorting or merging would conceal source defects.
	// Classify through errors.Is, not diagnostic string matching.
	ErrOrder = errors.New("orderbook: invalid level order")
	// ErrCrossed identifies a best bid greater than or equal to the best ask.
	// Both complete sides have already passed row checks; no spread or prefix is published.
	// Classify through errors.Is, not diagnostic string matching.
	ErrCrossed = errors.New("orderbook: locked or crossed")
	// ErrOverflow identifies an exact prefix sum greater than MaxUint64 on either side.
	// It is detected after full validation and crossing; 65-bit combined totals are valid.
	// Classify through errors.Is, not diagnostic string matching.
	ErrOverflow = errors.New("orderbook: volume overflow")
	// ErrNilResult identifies an absent snapshot receiver on a data accessor.
	// It precedes initialization and rank checks; IsNil itself does not return errors.
	// Classify through errors.Is, not diagnostic string matching.
	ErrNilResult = errors.New("orderbook: nil result")
	// ErrUninitialized identifies a non-nil zero-value snapshot on a data accessor.
	// No public trusted constructor exists; IsNil is false for this state.
	// Classify through errors.Is, not diagnostic string matching.
	ErrUninitialized = errors.New("orderbook: uninitialized result")
	// ErrIndex identifies a negative or unavailable rank on an initialized snapshot.
	// Bounds use the selected full side, not feature depth; the returned Level is zero.
	// Classify through errors.Is, not diagnostic string matching.
	ErrIndex = errors.New("orderbook: invalid level index")
)

// levelError preserves the category and identifies the original side and rank.
// It runs only on a rejected row or overflowing prefix addition.
//
// Implementation: wrap the existing error with the original zero-based coordinate.
// Inputs: side is bidSide or askSide; rank is the failing input rank; err is the sentinel.
// Returns: one diagnostic error retaining errors.Is identity through %w.
// Determinism: the first detected failure determines the coordinate; no rescanning.
// Complexity: O(1) in book size, with formatting allocation only on failure.
// AI-Hints: never classify failures by parsing the diagnostic side/rank string.
func levelError(side string, rank int, err error) error {
	// Preserve error identity while supplying the coordinate for source diagnostics.
	return fmt.Errorf("%s[%d]: %w", side, rank, err)
}

// sideError attaches the omitted or empty side to its shape-admission sentinel.
// Unlike a row error, no rank exists for an absent or empty side.
//
// Inputs: a diagnostic side label and its existing sentinel.
// Returns: one wrapped error preserving errors.Is identity.
// Determinism: the failing side is selected by the ordered presence phases.
// Complexity: O(1) time and space relative to book size, on rejection only.
func sideError(side string, err error) error {
	// Preserve classification and provide the side without inventing a rank.
	return fmt.Errorf("%s: %w", side, err)
}
