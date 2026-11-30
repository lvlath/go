// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package keltner declares the stable failure categories of the batch channel.
// This file defines sentinel identities independently of diagnostic messages.
package keltner

import "errors"

var (
	// ErrNilContext rejects a missing context interface before input inspection.
	// A nil context is an admission failure; a canceled non-nil context is not.
	//
	// Implementation:
	//   - Stage 1: Detect the nil interface at the first validation stage.
	//   - Stage 2: Return directly without invoking ctx.Err or inspecting any input.
	//
	// Behavior highlights:
	//   - No partial batch Result accompanies this error.
	//
	// Inputs:
	//   - Returned by Compute or its explicit wrappers when the condition is detected.
	//
	// Returns:
	//   - error: stable package identity, recognized through errors.Is.
	//
	// Determinism:
	//   - Classification follows the documented stage order and ascending index traversal.
	//
	// Complexity:
	//   - O(1) sentinel access; the owning operation may scan O(n) observations.
	//
	// Notes:
	//   - Cancellation of a non-nil context remains a context error.
	//   - Callers must not reassign sentinel variables.
	//
	// AI-Hints:
	//   - Use errors.Is rather than comparing wrapped errors or diagnostic strings.
	ErrNilContext = errors.New("keltner: nil context")

	// ErrNilInput rejects a missing required candle channel in a nonempty history.
	// A nil high, low or close slice is unavailable when any channel has observations.
	//
	// Implementation:
	//   - Stage 1: Inspect all three slice headers after option admission.
	//   - Stage 2: Return directly before checking length compatibility or reading prices.
	//
	// Behavior highlights:
	//   - No partial batch Result accompanies this error.
	//
	// Inputs:
	//   - Returned by Compute or its explicit wrappers when the condition is detected.
	//
	// Returns:
	//   - error: stable package identity, recognized through errors.Is.
	//
	// Determinism:
	//   - Classification follows the documented stage order and ascending index traversal.
	//
	// Complexity:
	//   - O(1) sentinel access; the owning operation may scan O(n) observations.
	//
	// Notes:
	//   - All zero-length channels instead represent an empty history.
	//   - Callers must not reassign sentinel variables.
	//
	// AI-Hints:
	//   - Use errors.Is rather than comparing wrapped errors or diagnostic strings.
	ErrNilInput = errors.New("keltner: nil input channel")

	// ErrShape rejects unequal lengths of the admitted candle channels.
	// No chronological alignment can be inferred from incompatible slice lengths.
	//
	// Implementation:
	//   - Stage 1: Compare H/L/C lengths after excluding missing required channels.
	//   - Stage 2: Return directly; do not truncate, pad or allocate any result.
	//
	// Behavior highlights:
	//   - No partial batch Result accompanies this error.
	//
	// Inputs:
	//   - Returned by Compute or its explicit wrappers when the condition is detected.
	//
	// Returns:
	//   - error: stable package identity, recognized through errors.Is.
	//
	// Determinism:
	//   - Classification follows the documented stage order and ascending index traversal.
	//
	// Complexity:
	//   - O(1) sentinel access; the owning operation may scan O(n) observations.
	//
	// Notes:
	//   - Never shorten or pad an input to reconcile mismatched lengths.
	//   - Callers must not reassign sentinel variables.
	//
	// AI-Hints:
	//   - Use errors.Is rather than comparing wrapped errors or diagnostic strings.
	ErrShape = errors.New("keltner: unequal channel lengths")

	// ErrInvalidOption rejects an unsupported numerical or initialization policy.
	// A period, multiplier or EMA seed is outside its admitted domain.
	//
	// Implementation:
	//   - Stage 1: Validate both integer periods, finite positive multiplier and the seed enum.
	//   - Stage 2: Return directly before examining shape or values, including on empty input.
	//
	// Behavior highlights:
	//   - No partial batch Result accompanies this error.
	//
	// Inputs:
	//   - Returned by Compute or its explicit wrappers when the condition is detected.
	//
	// Returns:
	//   - error: stable package identity, recognized through errors.Is.
	//
	// Determinism:
	//   - Classification follows the documented stage order and ascending index traversal.
	//
	// Complexity:
	//   - O(1) sentinel access; the owning operation may scan O(n) observations.
	//
	// Notes:
	//   - Options are validated even on empty histories; there is no implicit preset.
	//   - Callers must not reassign sentinel variables.
	//
	// AI-Hints:
	//   - Use errors.Is rather than comparing wrapped errors or diagnostic strings.
	ErrInvalidOption = errors.New("keltner: invalid option")

	// ErrNonFinite rejects any NaN or infinite price in the supplied history.
	// A single non-finite observation invalidates the batch, even during warmup.
	//
	// Implementation:
	//   - Stage 1: Scan all aligned rows for finite H/L/C values in ascending index order.
	//   - Stage 2: Wrap the sentinel with the first failing bar index before geometry validation.
	//
	// Behavior highlights:
	//   - No partial batch Result accompanies this error.
	//
	// Inputs:
	//   - Returned by Compute or its explicit wrappers when the condition is detected.
	//
	// Returns:
	//   - error: stable package identity, recognized through errors.Is.
	//
	// Determinism:
	//   - Classification follows the documented stage order and ascending index traversal.
	//
	// Complexity:
	//   - O(1) sentinel access; the owning operation may scan O(n) observations.
	//
	// Notes:
	//   - The entire finite-price pass precedes candle geometry.
	//   - Callers must not reassign sentinel variables.
	//
	// AI-Hints:
	//   - Use errors.Is rather than comparing wrapped errors or diagnostic strings.
	ErrNonFinite = errors.New("keltner: nonfinite price")

	// ErrBar rejects a finite candle outside the ordered H/L/C geometry.
	// The close must be between low and high; inverted ranges are also invalid.
	//
	// Implementation:
	//   - Stage 1: After all prices pass the finite scan, check low <= close <= high.
	//   - Stage 2: Wrap the sentinel with the first failing bar index; never repair the candle.
	//
	// Behavior highlights:
	//   - No partial batch Result accompanies this error.
	//
	// Inputs:
	//   - Returned by Compute or its explicit wrappers when the condition is detected.
	//
	// Returns:
	//   - error: stable package identity, recognized through errors.Is.
	//
	// Determinism:
	//   - Classification follows the documented stage order and ascending index traversal.
	//
	// Complexity:
	//   - O(1) sentinel access; the owning operation may scan O(n) observations.
	//
	// Notes:
	//   - Negative finite prices are allowed.
	//   - Callers must not reassign sentinel variables.
	//
	// AI-Hints:
	//   - Use errors.Is rather than comparing wrapped errors or diagnostic strings.
	ErrBar = errors.New("keltner: invalid candle")

	// ErrOverflow rejects a required arithmetic result or aggregate payload size that cannot be represented.
	// This covers dependency True Range/output overflow and either non-finite rounded band.
	//
	// Implementation:
	//   - Stage 1: Check aggregate slice payload capacity; later inspect dependency error identity and fused bands.
	//   - Stage 2: Return directly for size, preserve both identities for dependency overflow, or wrap the failing band index.
	//
	// Behavior highlights:
	//   - No partial batch Result accompanies this error.
	//
	// Inputs:
	//   - Returned by Compute or its explicit wrappers when the condition is detected.
	//
	// Returns:
	//   - error: stable package identity, recognized through errors.Is.
	//
	// Determinism:
	//   - Classification follows the documented stage order and ascending index traversal.
	//
	// Complexity:
	//   - O(1) sentinel access; the owning operation may scan O(n) observations.
	//
	// Notes:
	//   - Dependency overflow preserves its original error identity as well.
	//   - Callers must not reassign sentinel variables.
	//
	// AI-Hints:
	//   - Use errors.Is rather than comparing wrapped errors or diagnostic strings.
	ErrOverflow = errors.New("keltner: overflow")
)
