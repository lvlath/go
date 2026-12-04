// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss defines stable error classifications for evaluation and continuation.
// This file is the single source of sentinel identity; diagnostic wrapping adds context.
package pairedloss

import "errors"

var (
	// ErrInput identifies a nil required context or accumulator, or a self-merge.
	// Inputs: context/receiver admission or Merge identity.
	// Behavior: no state or partial result is committed.
	// AI-Hints: classify with errors.Is, never compare formatted text.
	ErrInput = errors.New("pairedloss: invalid input")
	// ErrShape identifies unequal vector or non-nil mask lengths.
	// Behavior: shape admission precedes all row payload checks.
	// AI-Hints: non-nil empty masks are not universal availability.
	ErrShape = errors.New("pairedloss: invalid shape")
	// ErrValue identifies a non-finite component declared valid.
	// Behavior: actual, model, baseline order; masked components are ignored.
	// AI-Hints: a nonpair does not exempt its other available values.
	ErrValue = errors.New("pairedloss: non-finite valid value")
	// ErrRange identifies an unrepresentable publication, count, or payload size.
	// Behavior: wide exact intermediate losses are not themselves an error.
	// AI-Hints: distinguish trace range, summary range and count admission.
	ErrRange = errors.New("pairedloss: range exceeded")
	// ErrState identifies a malformed or structurally impossible PLL1 frame.
	// Behavior: a rejected frame never replaces an existing accumulator.
	// AI-Hints: structural admission is not authentication.
	ErrState = errors.New("pairedloss: invalid checkpoint")
)
