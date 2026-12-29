// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman defines sentinel-first failure classification.
// This file owns phase labels and preserves dependency causes.
package kalman

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext rejects an absent context before any other validation.
	// Use context.Background for an intentionally uncancelled computation.
	ErrNilContext = errors.New("kalman: nil context")
	// ErrNilState rejects a nil or uninitialized previous state or snapshot receiver.
	// It never denotes a legitimate zero-valued mean.
	ErrNilState = errors.New("kalman: missing state")
	// ErrBadShape rejects empty dimensions and mismatched row-major slice lengths.
	// Shapes are admitted before inspecting numeric values.
	ErrBadShape = errors.New("kalman: invalid dimensions")
	// ErrResource rejects dimensions or payloads beyond the bounded profile.
	// It is not a promise to recover from runtime allocation failure.
	ErrResource = errors.New("kalman: resource limit")
	// ErrSequence rejects a repeated, skipped or overflowing model index.
	// A rejected frame cannot move the committed state.
	ErrSequence = errors.New("kalman: noncontiguous index")
	// ErrNaNInf rejects any nonfinite source value, including masked channels.
	// Computed range failures instead use ErrNumeric.
	ErrNaNInf = errors.New("kalman: nonfinite input")
	// ErrNumeric marks an unrepresentable required arithmetic boundary.
	// Exact finite intermediates are not rejected merely because products overflow.
	ErrNumeric = errors.New("kalman: numeric range")
	// ErrCovariance marks failure to admit an initial, observation or state covariance.
	// A wrapped matrix cause identifies asymmetry, nonpositive pivots or range failure.
	ErrCovariance = errors.New("kalman: invalid covariance")
	// ErrInnovation marks failure of the compressed innovation system or its solution.
	// Dependency causes remain available through errors.Is.
	ErrInnovation = errors.New("kalman: innovation system failure")
	// ErrCondition rejects a successfully measured condition strictly above MaxCondition1.
	// This is separate from covariance admission and arithmetic range.
	ErrCondition = errors.New("kalman: ill-conditioned system")
	// ErrNilResult rejects access to a nil or uninitialized result artifact.
	// A prediction-only result is initialized and valid.
	ErrNilResult = errors.New("kalman: missing result")
)

// Phase labels identify the originating numerical boundary in diagnostics only.
// They are not machine-readable protocol; errors.Is is the classification API.
const (
	phaseStart     = "start"
	phaseFrame     = "frame"
	phaseInitial   = "initial covariance"
	phaseNoise     = "observation covariance"
	phasePredict   = "prediction"
	phasePrior     = "prior covariance"
	phaseObserve   = "innovation"
	phaseCorrect   = "Joseph correction"
	phasePosterior = "posterior covariance"
	phasePublish   = "publication"
)

// phaseError attaches the failing boundary while preserving the original error.
// Callers classify with errors.Is rather than parsing the phase text.
// Complexity: O(1) wrapping, excluding formatting of the underlying error.
func phaseError(phase string, err error) error {
	return fmt.Errorf("kalman: %s: %w", phase, err)
}
