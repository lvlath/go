// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package orderbook defines snapshot admission and access errors.
package orderbook

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext identifies nil context.
	// Classify this failure with errors.Is.
	ErrNilContext = errors.New("orderbook: nil context")
	// ErrNilSide identifies omitted side.
	// Classify this failure with errors.Is.
	ErrNilSide = errors.New("orderbook: omitted side")
	// ErrEmptySide identifies empty side.
	// Classify this failure with errors.Is.
	ErrEmptySide = errors.New("orderbook: empty side")
	// ErrLimit identifies level limit.
	// Classify this failure with errors.Is.
	ErrLimit = errors.New("orderbook: level limit")
	// ErrDepth identifies unavailable depth.
	// Classify this failure with errors.Is.
	ErrDepth = errors.New("orderbook: unavailable depth")
	// ErrPrice identifies invalid tick.
	// Classify this failure with errors.Is.
	ErrPrice = errors.New("orderbook: invalid tick")
	// ErrVolume identifies invalid lots.
	// Classify this failure with errors.Is.
	ErrVolume = errors.New("orderbook: invalid lots")
	// ErrOrder identifies invalid level order.
	// Classify this failure with errors.Is.
	ErrOrder = errors.New("orderbook: invalid level order")
	// ErrCrossed identifies locked or crossed.
	// Classify this failure with errors.Is.
	ErrCrossed = errors.New("orderbook: locked or crossed")
	// ErrOverflow identifies volume overflow.
	// Classify this failure with errors.Is.
	ErrOverflow = errors.New("orderbook: volume overflow")
	// ErrNilResult identifies nil result.
	// Classify this failure with errors.Is.
	ErrNilResult = errors.New("orderbook: nil result")
	// ErrUninitialized identifies uninitialized result.
	// Classify this failure with errors.Is.
	ErrUninitialized = errors.New("orderbook: uninitialized result")
	// ErrIndex identifies invalid level index.
	// Classify this failure with errors.Is.
	ErrIndex = errors.New("orderbook: invalid level index")
)

// levelError preserves the category and identifies the original side and rank.
func levelError(side string, rank int, err error) error {
	return fmt.Errorf("%s[%d]: %w", side, rank, err)
}
