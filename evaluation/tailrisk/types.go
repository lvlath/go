// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk defines the exact confidence and detached risk report.
// This file distinguishes pointer nilability from analytical definition.
package tailrisk

const (
	// workBytes accounts for both int64 work arrays per observation.
	workBytes = 16
	// pollInterval bounds the number of elements between cancellation checks.
	pollInterval = 256
	maxInt       = int(^uint(0) >> 1)
)

// Level specifies an exact confidence fraction strictly between zero and one.
// Compute reduces the fraction before calculating any mass.
type Level struct {
	// Numerator is the positive confidence numerator, smaller than Denominator.
	// It is interpreted exactly, never as a floating-point probability.
	Numerator uint32
	// Denominator is the positive confidence denominator.
	// It also defines the unit of the published integer masses after reduction.
	Denominator uint32
}

// Result is a detached empirical tail-risk report with exact witnesses.
// Check Defined before interpreting the numerical fields.
// Implementation: Compute orders losses, counts atoms and publishes a reduced ratio.
// Determinism: all fields are invariant under permutation and equivalent levels.
// Complexity: constant storage on fixed-width Go architectures.
// Notes: an empty successful report retains Level; errors return the zero value.
// AI-Hints: never reconstruct exact loss or mass from the rounded ES.
type Result struct {
	// Level is the reduced confidence fraction used for all masses.
	// Its zero value identifies an unadmitted report.
	Level Level
	// N counts all observations, including zeros and profits.
	// It is not an effective independent sample size.
	N int
	// Defined identifies a nonempty admitted cohort.
	// False is not a measured zero risk.
	Defined bool
	// Rank is the one-based ascending quantile position.
	// It equals ceil(N*a/b) on a defined report.
	Rank int
	// VaR is the exact signed loss at Rank.
	// No binary64 conversion is applied to this field.
	VaR int64
	// StrictlyWorse counts losses strictly above VaR.
	// It excludes every boundary tie.
	StrictlyWorse int
	// Tied counts all losses equal to VaR.
	// Individual tied observations are not singled out.
	Tied int
	// TailMass is the canonical decimal integer N*(b-a).
	// Divide by the reduced denominator to obtain observation mass.
	TailMass string
	// BoundaryMass is the canonical decimal integer mass allocated at VaR.
	// It may be zero and never exceeds b*Tied.
	BoundaryMass string
	// ESNumerator is the signed reduced numerator of exact ES.
	// Zero is encoded as "0".
	ESNumerator string
	// ESDenominator is the positive reduced denominator of exact ES.
	// Zero ES has denominator "1".
	ESDenominator string
	// ES is the nearest-even binary64 rounding of the exact fraction.
	// Zero is positive; exact bounds apply before rounding.
	ES float64
}

// IsNil reports whether the receiver is absent.
// It is independent of Defined and implements structural nilability.
// Inputs: any receiver, including nil. Returns: pointer absence only.
// Complexity: Time O(1), Space O(1). No errors or mutation.
// AI-Hints: do not use IsNil as an analytical validity check.
func (r *Result) IsNil() bool { return r == nil }
