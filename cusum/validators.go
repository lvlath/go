// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cusum defines admission rules for numerical inputs and continuation records.
// This file isolates finite-domain, shape, context, and state compatibility checks.
package cusum

import (
	"context"
	"math"
)

// finite classifies an observation or option as a finite binary64 value.
// Both signed zeros and subnormals are admitted; NaN and either infinity are not.
// Complexity: Time O(1), Space O(1).
func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0) // Preserve the full finite domain.
}

// canonicalZero removes the sign bit from any zero without changing other values.
// This establishes stable snapshot and event bits across signed-zero inputs.
// Complexity: Time O(1), Space O(1).
func canonicalZero(x float64) float64 {
	if x == 0 {
		return 0 // Both signed zeros compare equal; publish positive zero.
	}
	return x // Do not perturb a nonzero subnormal or a finite magnitude.
}

// validateOptions admits and canonicalizes the caller's frozen baseline by value.
// A bad configuration returns ErrOption before any row or state is accessed.
//
// Implementation:
//   - Stage 1: Require finite Center, strictly positive finite Scale and Threshold,
//     and finite nonnegative Allowance.
//   - Stage 2: Canonicalize the two fields that allow signed zeros.
//   - Stage 3: Return the detached configuration without fitting or defaults.
//
// Complexity: Time O(1), Space O(1).
// AI-Hints: Never substitute Scale=1 for an invalid or zero Scale.
func validateOptions(o Options) (Options, error) {
	if !finite(o.Center) || !finite(o.Scale) || o.Scale <= 0 ||
		!finite(o.Allowance) || o.Allowance < 0 || !finite(o.Threshold) || o.Threshold <= 0 {
		return Options{}, ErrOption // All option failures share the configuration category.
	}
	o.Center = canonicalZero(o.Center) // Signed zero must not affect state identity.
	o.Allowance = canonicalZero(o.Allowance)
	return o, nil // The caller receives only the validated value copy.
}

// validateState admits a structurally valid continuation compatible with opts.
// It preserves every nonzero accumulator bit and cannot infer input provenance.
//
// Implementation:
//   - Stage 1: Revalidate the candidate configuration, format version, equality, and index.
//   - Stage 2: Check both strict accumulator bounds and the special zero-origin invariant.
//   - Stage 3: Canonicalize zeros in the local copy and return it for a later commit.
//
// Behavior highlights:
//   - Numeric option equality intentionally regards signed zeros as equal.
//   - Both sums may be positive; no history-dependent reachability rule is inferred.
//
// Errors: ErrState on any incompatible or malformed record, including invalid Options.
// Complexity: Time O(1), Space O(1).
// AI-Hints: Validate provenance outside this numeric boundary; never edit Next to hide a gap.
func validateState(candidate State, opts Options) (State, error) {
	o, err := validateOptions(candidate.Options) // Validate independently of the receiver.
	if err != nil || candidate.Version != stateVersion || o != opts || candidate.Next < 0 {
		return State{}, ErrState // Preserve the snapshot error class, not ErrOption.
	}
	if !validAccumulator(candidate.Positive, o.Threshold) || !validAccumulator(candidate.Negative, o.Threshold) ||
		(candidate.Next == 0 && (candidate.Positive != 0 || candidate.Negative != 0)) {
		return State{}, ErrState // Stored sums must be post-reset, never threshold-crossing candidates.
	}
	candidate.Options = o // Store the canonical configuration, not its signed-zero spelling.
	candidate.Positive = canonicalZero(candidate.Positive)
	candidate.Negative = canonicalZero(candidate.Negative)
	return candidate, nil // No mutation of the receiver occurs at this boundary.
}

// validAccumulator checks the finite post-transition interval [0,h).
// Equality to the threshold is invalid in a saved state because an alarm resets both sums.
// Complexity: Time O(1), Space O(1). h must already be finite and positive.
func validAccumulator(x, h float64) bool {
	return finite(x) && x >= 0 && x < h // Strict upper bound, not <= h.
}

// ready distinguishes configured streams from nil and zero-value receivers.
// Only admitted constructors can publish a version-1 state in the private field.
// Complexity: Time O(1), Space O(1).
func (s *Stream) ready() bool {
	return s != nil && s.state.Version == stateVersion // Short-circuit protects nil access.
}

// validateContext admits a non-nil active context before any numerical work.
// The context's error identity is preserved; time and space are O(1).
// Notes: arbitrary typed-nil Context implementations are outside the supported domain.
func validateContext(ctx context.Context) error {
	if ctx == nil {
		return ErrInput // No interface method call on a nil interface.
	}
	return ctx.Err() // Includes cancellation and deadline errors without remapping.
}

// validateShape accepts a nil mask or exactly one validity flag per observation.
// It checks only lengths, never payloads; time and space are O(1).
func validateShape(x []float64, valid []bool) error {
	if valid != nil && len(valid) != len(x) {
		return ErrShape // Non-nil empty is not a wildcard for nonempty input.
	}
	return nil // No mask indexing can fail after successful admission.
}
