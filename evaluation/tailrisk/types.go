// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk defines the exact confidence and detached risk report.
// This file distinguishes pointer nilability from analytical definition.
package tailrisk

const (
	// workBytes is the useful payload of two int64 work-array elements.
	// Dividing maxInt by this count before allocation prevents byte overflow.
	workBytes = 16
	// pollInterval bounds the element work between context checks within each stage.
	// The copy, all merge writes (including tails), and the exact scan use this stride.
	pollInterval = 256
	// maxInt is the largest positive slice index/count representable on this architecture.
	// It is derived from the native unsigned word size, not assumed to be 64 bits.
	maxInt = int(^uint(0) >> 1)
	// confidence95Numerator is the numerator of the explicit 95% confidence.
	// It selects the upper 5% of the empirical distribution, not the lower 5%.
	confidence95Numerator uint32 = 19
	// confidence95Denominator completes the reduced 19/20 level.
	// It is also the subobservation denominator in that preset report.
	confidence95Denominator uint32 = 20
	// confidence99Numerator is the numerator of the explicit 99% confidence.
	// This is a reporting choice, not a package-wide default.
	confidence99Numerator uint32 = 99
	// confidence99Denominator completes the reduced 99/100 level.
	// The upper tail has exactly 1/100 of the admitted probability mass.
	confidence99Denominator uint32 = 100
)

// Level specifies an exact confidence fraction strictly between zero and one.
// It determines the ascending quantile rank and the total observation mass in the adverse tail.
//
// Implementation:
//   - Stage 1: admit positive Numerator strictly below Denominator.
//   - Stage 2: reduce by the greatest common divisor before arithmetic.
//   - Stage 3: publish the reduced fraction in Result.Level.
//
// Behavior highlights:
//   - Both fields are uint32; the entire valid domain is supported.
//   - Equivalent fractions, including 95/100 and 19/20, produce identical reports.
//
// Inputs:
//   - Caller-supplied integer numerator and denominator, not percentages or a floating probability.
//
// Returns:
//   - Value-copy confidence policy; Result.Level is canonical after success.
//
// Errors:
//   - ErrLevel from Compute for zero numerator or numerator >= denominator (including zero denominator).
//
// Determinism:
//   - Euclidean reduction of the integer pair; no rounding or mutable global defaults.
//
// Complexity:
//   - Reduction takes O(log b) time and O(1) space, where b is the supplied denominator.
//
// Notes:
//   - The zero value is invalid as input. A 5% tail requires confidence 19/20, not 1/20.
//
// AI-Hints:
//   - Do not convert a binary64 probability inside the package or substitute a floating quantile interpolation policy.
type Level struct {
	// Numerator is the positive confidence numerator, smaller than Denominator.
	// It is interpreted exactly, never as a floating-point probability.
	Numerator uint32
	// Denominator is the positive confidence denominator.
	// It also defines the unit of the published integer masses after reduction.
	Denominator uint32
}

// Result is a detached empirical tail-risk report with exact witnesses.
// The scalar boundary, atom counts and rational ES jointly describe the adverse tail of one admitted cohort.
//
// Implementation:
//   - Stage 1: Compute reduces the level and orders a private signed integer copy.
//   - Stage 2: derive one-based rank, VaR, strict/tied counts and integer observation subunits.
//   - Stage 3: check integer inequalities, reduce ES, round it once and publish.
//
// Behavior highlights:
//   - Defined is true exactly for a nonempty admitted cohort.
//   - Equivalent levels and loss permutations produce identical fields and ES bits.
//   - For exact zero, ESNumerator is "0", ESDenominator is "1", and ES is positive zero.
//
// Inputs:
//   - Obtain through Compute or its full-report presets; arbitrary edited fields are not revalidated.
//
// Returns:
//   - Value-owned scalars and immutable strings; no input, workspace, or mutable big-number aliases.
//
// Errors:
//   - Every failed Compute returns Result{}; a valid empty report retains only its reduced Level.
//
// Determinism:
//   - Exact integer witnesses and canonical decimal formatting; left ties are stable in the private sort.
//
// Complexity:
//   - O(1) result storage on fixed Go architectures; string lengths are bounded by the admitted integer domain.
//
// Notes:
//   - A value copy is sufficient to detach the result; synchronize concurrent writes to the caller-owned copy.
//   - IsNil tests pointer presence only, not definition, admission, or evidence validity.
//   - TailMass and BoundaryMass count subunits of size 1/Level.Denominator; neither is a percentage.
//
// AI-Hints:
//   - Never reconstruct exact ES or observation mass from rounded ES.
//   - Do not use an undefined empty result as zero risk; never mix closed cycles and complete periods.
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
	// It equals T-b*StrictlyWorse, may be zero, and never exceeds b*Tied.
	// Divide by b*Tied for the selected fraction of the boundary atom.
	BoundaryMass string
	// ESNumerator is the signed reduced numerator of exact ES.
	// The sign is carried only here; zero is encoded as "0".
	ESNumerator string
	// ESDenominator is the positive reduced denominator of exact ES.
	// It is coprime to ESNumerator; zero ES has denominator "1".
	ESDenominator string
	// ES is the nearest-even binary64 rounding of the exact fraction.
	// Zero is positive; exact bounds apply before rounding. A rounded value
	// of 2^63 is valid for an exact ES near MaxInt64.
	ES float64
}

// IsNil reports whether the receiver is absent.
// It implements structural nilability independently of analytical definition.
//
// Implementation:
//   - Stage 1: compare the pointer with nil without dereferencing any fields.
//
// Behavior highlights:
//   - A typed-nil *Result behind a compatible interface returns true; a non-nil zero value returns false.
//
// Inputs:
//   - r: any receiver including nil, an empty report, or a caller-created value.
//
// Returns:
//   - bool: true exactly when r is nil.
//
// Errors:
//   - None; nil receivers are supported.
//
// Determinism:
//   - Pure pointer-presence comparison with no shared state.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// Notes:
//   - Compatible with core.Nilable by Go structural typing; no graph dependency is required.
//
// AI-Hints:
//   - Check err and Defined independently. Do not replace IsNil with a field test or reflection.
func (r *Result) IsNil() bool {
	return r == nil // Never dereference an optional report.
}
