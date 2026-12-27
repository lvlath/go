// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore owns exact binary64 probability arithmetic.
// This file implements integer-grid decoding, squared loss, bin assignment and rounding.
package forecastscore

import (
	"math"
	"math/big"
)

const (
	// fractionBits is the stored significand width, excluding the hidden normal bit.
	// It also gives the right shift needed to expose the exponent field.
	fractionBits = 52
	// exponentBits is the width of the biased IEEE-754 binary64 exponent field.
	// An all-zero field selects the subnormal or zero representation.
	exponentBits = 11
	// fractionMask selects only the stored low significand bits.
	// It excludes the exponent and sign even for signed zero.
	fractionMask = uint64(1<<fractionBits) - 1
	// exponentMask selects the biased exponent after shifting the fraction away.
	// In particular, it discards the sign bit of negative zero.
	exponentMask = uint64(1<<exponentBits) - 1
	// implicitBit restores the leading one of a normal significand.
	// Adding this bit to a subnormal would give a different probability.
	implicitBit = uint64(1 << fractionBits)
	// probabilityShift defines the common probability denominator D=2^1074.
	// The reciprocal is the smallest positive subnormal binary64.
	probabilityShift = 1074
	// squaredShift defines the squared-loss denominator D^2=2^2148.
	// Both sides' Brier and the signed Gain use this common exponent.
	squaredShift = 2 * probabilityShift
	// maxCountBits bounds nonnegative int counts on 32- and 64-bit Go targets.
	// The largest 64-bit int is 2^63-1; the 32-bit case needs fewer bits.
	maxCountBits = 63
	// maxProbabilitySumBits bounds an exact probability sum and ECE numerator.
	// Since n < 2^63 and each P <= 2^1074, their sum is strictly below 2^1137.
	maxProbabilitySumBits = probabilityShift + maxCountBits
	// maxSquaredSumBits bounds a side's squared sum and the magnitude of signed Gain.
	// Every grid residual has magnitude <= 2^1074, so the sum is below 2^2211.
	maxSquaredSumBits = squaredShift + maxCountBits
)

// binAccumulator owns one bin's exact probability sum and membership counts.
// The integers preserve all evidence needed for ECE and independent bin publication.
//
// What:
//   - accumulate one side's exact S, C and H on the common cohort.
//
// Why:
//   - rounded means cannot recover the signed calibration residual S-H*D.
//
// Implementation:
//   - Stage 1: Allocate zero-ready bins at final length before the scan.
//   - Stage 2: Update only the exactly selected interval by pointer.
//   - Stage 3: Publish counts and ratios; read the exact sum for ECE.
//
// Behavior highlights:
//   - zero count implies zero events and sum; zero events may be defined.
//
// Inputs:
//   - admitted grid probability and known Boolean event from the common cohort.
//
// Returns:
//   - private state; no backing words escape into a public Bin.
//
// Errors:
//   - none directly; admission and cancellation belong to the enclosing call.
//
// Determinism:
//   - integer accumulation is independent of traversal permutation.
//
// Complexity:
//   - O(W) bits per bin; O(W) bounded-word addition per update.
//
// Notes:
//   - never copy a populated big.Int by value or grow the owning slice.
//
// AI-Hints:
//   - take &bins[j], not a value from a range loop over populated accumulators.
type binAccumulator struct {
	// sum holds S in units of 2^-1074, bounded by count times D.
	sum big.Int
	// count is the number of common-cohort probabilities assigned to this interval.
	count int
	// events is the number of those observations with a positive known outcome.
	events int
}

// sideAccumulator owns one report's independent exact state.
// Its total and per-bin numerators must describe the same common cohort.
//
// What:
//   - retain exact grid probability and squared-loss sums for one forecast.
//
// Why:
//   - independent reports require independent bin membership and loss numerators.
//
// Implementation:
//   - Stage 1: Allocate the final-length zero-ready bin slice.
//   - Stage 2: Add each common row to the totals and its selected bin.
//   - Stage 3: Borrow these exact sums for final ratios and paired Gain.
//
// Behavior highlights:
//   - no floating-point sums; no mutable sharing between sides.
//
// Inputs:
//   - validated probabilities for the chosen side and the shared events.
//
// Returns:
//   - call-local state, never returned or retained across calls.
//
// Errors:
//   - none directly; the enclosing kernel owns context failure handling.
//
// Determinism:
//   - exact totals depend on the multiset, not the row order.
//
// Complexity:
//   - O(b*W) bits retained, O(M(W)) work per paired row update.
//
// Notes:
//   - bins are allocated once at final length before any big.Int is populated.
//
// AI-Hints:
//   - subtract the two exact squares fields, not their published Brier ratios.
type sideAccumulator struct {
	// sum holds the exact probability numerator for the entire common cohort.
	sum big.Int
	// squares holds the exact squared-residual sum in units of 2^-2148.
	squares big.Int
	// bins owns the independent per-interval sums and occupancy for this forecast.
	bins []binAccumulator
}

// binaryWorkspace holds reusable, call-local operands and publication scratch.
// Stable distinct receivers preserve exact arithmetic without shallow wide-number copies.
//
// What:
//   - provide one set of private arithmetic destinations across both side updates.
//
// Why:
//   - avoid per-row rational construction while retaining exact numerators.
//
// Implementation:
//   - Stage 1: Initialize immutable unit and binCount for this call.
//   - Stage 2: Reuse probability, index, residual and square for each side update.
//   - Stage 3: Reuse ratio operands and reset calibration for each finalization.
//
// Behavior highlights:
//   - each operand has a dedicated role; accumulated side state is never copied into scratch.
//
// Inputs:
//   - admitted bin count and private operands bounded by the exact grid law.
//
// Returns:
//   - temporary integer or rational destinations; only scalar conversions escape.
//
// Errors:
//   - none directly under private preconditions; ScoreBinary owns admission.
//
// Determinism:
//   - each operation overwrites or resets scratch before consuming it.
//
// Complexity:
//   - O(W) bits for a fixed number of wide operands, excluding side bins.
//
// Notes:
//   - all big.Int and big.Rat fields remain at stable addresses after first use.
//
// AI-Hints:
//   - do not share a workspace between goroutines or use a shallow value copy.
type binaryWorkspace struct {
	// unit is the immutable grid coordinate D for probability one.
	unit big.Int
	// binCount is the immutable exact number of equal-width intervals per side.
	binCount big.Int
	// probability holds the current admitted grid coordinate P.
	probability big.Int
	// residual holds P or D-P for the current known outcome.
	residual big.Int
	// square is a separate destination for the current residual squared.
	square big.Int
	// index holds P*b and then its quotient floor(P*b/D).
	index big.Int
	// count is the integer numerator scratch for observed frequencies.
	count big.Int
	// denominator holds count*2^shift for a single rational publication.
	denominator big.Int
	// deviation holds H*D, then S-H*D, then its absolute value for one bin.
	deviation big.Int
	// calibration accumulates the exact absolute bin deviations for one side.
	calibration big.Int
	// gain holds the signed baseline-minus-model squared-sum difference.
	gain big.Int
	// ratio owns reusable rational storage for one correctly rounded conversion.
	ratio big.Rat
}

// init establishes the exact grid unit and integer bin count once per call.
// Both operands stay immutable during subsequent accumulation and finalization.
//
// What:
//   - Represent probability one as D=2^1074 and keep the admitted bin count as an integer.
//
// Why:
//   - Avoid repeated construction and eliminate rounded floating-point products at bin
//     boundaries.
//
// Implementation:
//   - Stage 1: Require admitted bins and exclusively owned workspace.
//   - Stage 2: Set the unit to one and shift it by probabilityShift.
//   - Stage 3: Store the bin count using its exact int64 representation.
//
// Behavior highlights:
//   - The grid unit and bin count do not depend on any row or event.
//
// Inputs:
//   - w: fresh or private workspace at a stable address; bins: integer in [1, MaxBins].
//
// Returns:
//   - Reusable private operands; no public artifact or retained input reference.
//
// Errors:
//   - None under the admitted private preconditions; validation belongs to ScoreBinary.
//
// Determinism:
//   - Integer initialization has a single representation for each admitted bin count.
//
// Complexity:
//   - Time O(W) bounded word initialization, space O(W) bits; no row-dependent storage.
//
// Notes:
//   - Do not copy a populated workspace by value; this operation does not reset all
//     accumulators.
//
// AI-Hints:
//   - Keep unit and binCount distinct from mutable residual, denominator and index scratch.
func (w *binaryWorkspace) init(bins int) {
	// D represents probability one in the minimum-subnormal grid.
	w.unit.SetInt64(1)
	// Scale the integer one to the grid without forming an overflowing float64.
	w.unit.Lsh(&w.unit, probabilityShift)
	// int always fits int64 on the supported targets; no float conversion occurs.
	w.binCount.SetInt64(int64(bins))
}

// decodeProbability sets dst to the exact nonnegative grid coordinate p*2^1074.
// It translates a validated binary64 into an integer without a floating-point multiply.
//
// What:
//   - Decode the fraction and biased exponent; ignore the sign only because negative nonzero
//     inputs were rejected.
//
// Why:
//   - Retain even the smallest subnormal probability and the exact side of a rational bin
//     boundary.
//
// Implementation:
//   - Stage 1: Read Float64bits and isolate the stored fraction and exponent.
//   - Stage 2: For exponent zero, use the fraction as the grid coordinate, including both zero
//     encodings.
//   - Stage 3: Otherwise restore the hidden significand bit and shift by biased exponent minus
//     one.
//
// Behavior highlights:
//   - For a normal p=m*2^(e-1023-52), multiplying by 2^1074 gives m*2^(e-1).
//
// Inputs:
//   - dst: private non-nil big.Int receiver; p: finite admitted binary64 in [0,1].
//
// Returns:
//   - dst in [0,2^1074] exactly; existing backing words may be reused.
//
// Errors:
//   - None under preconditions; malformed probabilities must be rejected by preflight.
//
// Determinism:
//   - Bitwise exact; the same represented probability gives the same integer, with both zeros
//     mapping to zero.
//
// Complexity:
//   - Time O(W) bounded word movement, space O(W) bits.
//
// Notes:
//   - The sign is irrelevant only after validation. Do not expose this helper as a probability
//     validator.
//
// AI-Hints:
//   - Do not subtract the IEEE bias a second time or multiply the input by an overflowing float
//     grid unit.
func decodeProbability(dst *big.Int, p float64) {
	// Extract the unsigned fraction and biased exponent; sign is irrelevant for +/-0.
	raw := math.Float64bits(p)
	// The low 52 bits contain the stored significand, with no implicit leading bit.
	fraction := raw & fractionMask
	// Shift away the fraction and mask away the sign to obtain the biased exponent.
	exponent := uint((raw >> fractionBits) & exponentMask)
	// A subnormal (or either zero) has no implicit leading significand bit.
	if exponent == 0 {
		// Subnormal coordinates already count minimum-subnormal units, including zero.
		dst.SetUint64(fraction)
		// No shift or hidden bit is valid for this exponent class.
		return
	}
	// A normal value is (2^52+fraction)*2^(exponent-1) grid units.
	dst.SetUint64(fraction | implicitBit)
	// Multiplication by D cancels the bias and fraction scale, leaving exponent-1.
	dst.Lsh(dst, exponent-1)
}

// add accumulates one admitted common-cohort probability and known outcome.
// One exact grid coordinate drives bin membership, calibration sums and squared loss.
//
// What:
//   - Update one side of a paired score without publishing any rounded intermediate.
//
// Why:
//   - Keep the loss difference and calibration residual recoverable even when individual
//     published values would round identically.
//
// Implementation:
//   - Stage 1: Decode once, multiply by the integer bin count and shift right to obtain
//     floor(b*P/D); clamp the right endpoint.
//   - Stage 2: Update the selected bin count, exact bin sum, exact side sum and positive-event
//     count; select the residual P or D-P.
//   - Stage 3: Square the nonnegative residual into independent scratch and accumulate the
//     exact squared sum.
//
// Behavior highlights:
//   - p=1 alone reaches the exclusive index b. The final bin includes that endpoint.
//   - All increments and additions are exact; filled big.Int operands remain at stable
//     addresses.
//
// Inputs:
//   - w: call-local initialized scratch; a: independently owned side with its final bin slice;
//     p: available finite probability in [0,1]; event: known binary label.
//
// Returns:
//   - Updated private accumulators; no rounded metric and no externally visible mutation.
//
// Errors:
//   - None under private admission; context is polled by the enclosing scan.
//
// Determinism:
//   - Exact integer accumulation is independent of row permutation; the side is selected by the
//     caller.
//
// Complexity:
//   - Time O(M(W)) per paired side update, space O(W) reusable scratch and O(b*W) retained bin
//     bits.
//
// Notes:
//   - Lazy backing-word growth is bounded by the admitted probability and squared-sum widths;
//     the scratch square must remain separate from residual.
//
// AI-Hints:
//   - Never copy a populated accumulator or use int(float64(b)*p). Never derive the residual
//     for y=1 from a rounded float subtraction.
func (w *binaryWorkspace) add(a *sideAccumulator, p float64, event bool) {
	// Decode once; reuse the same exact coordinate for all three aggregates.
	decodeProbability(&w.probability, p)
	// Multiplication and shift implement floor(b*P/D) without intermediate rounding.
	w.index.Mul(&w.probability, &w.binCount)
	// Right shift of a nonnegative integer implements the exact floor division.
	w.index.Rsh(&w.index, probabilityShift)
	// The integer lies in [0,len(bins)], at most MaxBins, so conversion is exact.
	j := w.index.Int64()
	// Only p=1 can reach the exclusive upper index; include it in the last bin.
	if j == int64(len(a.bins)) {
		// The final interval owns the otherwise excluded right endpoint p=1.
		j--
	}
	// Take an address: ranging over or copying this value would share big.Int words.
	bin := &a.bins[j]
	// Count one admitted pair in this interval; each side assigns it independently.
	bin.count++
	// Preserve the exact within-bin probability sum for the signed calibration deviation.
	bin.sum.Add(&bin.sum, &w.probability)
	// Add the same coordinate to the overall side sum for its independent Mean.
	a.sum.Add(&a.sum, &w.probability)
	// Start with the exact y=0 residual and overwrite it for a positive event.
	w.residual.Set(&w.probability)
	if event {
		// The target contributes to this side's bin, not to other bins or the other side.
		bin.events++
		// Subtract P from the exact integer unit, never round a floating-point complement.
		w.residual.Sub(&w.unit, &w.probability)
	}
	// Square in a separate reusable destination, then accumulate without rounding.
	w.square.Mul(&w.residual, &w.residual)
	// Add before rounding so weak advantages survive a large common loss.
	a.squares.Add(&a.squares, &w.square)
}

// rounded publishes numerator/(count*2^shift) with independent nearest-even rounding.
// The exact ratio is constructed before any binary64 conversion.
//
// What:
//   - Convert a signed integer numerator and exact positive denominator to one public scalar.
//
// Why:
//   - Avoid double rounding and preserve small signed advantages and subnormal values.
//
// Implementation:
//   - Stage 1: Require positive count and a supported grid shift.
//   - Stage 2: Build the positive denominator in integer scratch and copy the
//     numerator/denominator into the reusable rational.
//   - Stage 3: Convert once with Rat.Float64 and canonicalize either sign of zero to +0.
//
// Behavior highlights:
//   - Nonzero values retain their sign; underflow to zero is valid. Public ratios are at most
//     one in absolute value.
//
// Inputs:
//   - numerator: private integer that remains unchanged during publication and does not alias
//     denominator scratch or ratio internals; frequency may pass the dedicated count scratch.
//   - count: positive cohort or bin count; shift: 0, probabilityShift or squaredShift.
//
// Returns:
//   - A nearest-even binary64 result with positive zero; no rational storage escapes.
//
// Errors:
//   - None under the stated preconditions. A zero denominator is a caller invariant violation,
//     not an admitted input.
//
// Determinism:
//   - The exact rational determines the rounded result, independent of previous workspace
//     contents.
//
// Complexity:
//   - Time O(R(W)) for rational reduction/division and rounding, space O(W) scratch, with
//     library allocation traffic dependent on operands.
//
// Notes:
//   - SetFrac copies the integer operands. The numerator must not alias denominator scratch,
//     which is overwritten before SetFrac. The separate count scratch is a legal numerator.
//
// AI-Hints:
//   - Do not round the numerator, denominator, per-row squares or bin means before constructing
//     this ratio.
func (w *binaryWorkspace) rounded(numerator *big.Int, count int, shift uint) float64 {
	// Build the entire positive denominator exactly, including its grid scale.
	w.denominator.SetInt64(int64(count))
	// Apply the exact power-of-two scale without a float denominator.
	w.denominator.Lsh(&w.denominator, shift)
	// SetFrac copies the operands into the local rational; no filled Int value copies.
	w.ratio.SetFrac(numerator, &w.denominator)
	// Float64 performs the sole rounding for this publication.
	value, _ := w.ratio.Float64()
	// Canonicalize both exact zeros and signed zeros produced by underflow.
	// Float64 may return negative zero when a negative exact Gain underflows.
	if value == 0 {
		return 0 // Normalize exact and underflowed zeros to the public +0 contract.
	}
	// Preserve every nonzero result, including its sign and subnormal bits.
	return value
}

// frequency publishes an exact integer event count divided by a positive count.
// The same rounding law serves overall prevalence and within-bin observed frequency.
//
// What:
//   - Represent integer counts without first converting them to binary64.
//
// Why:
//   - Keep the frequency correctly rounded even when an int exceeds the exact integer range of
//     binary64.
//
// Implementation:
//   - Stage 1: Require 0 <= events <= count and count > 0.
//   - Stage 2: Load events into the dedicated numerator scratch.
//   - Stage 3: Delegate to rounded with an unscaled denominator.
//
// Behavior highlights:
//   - A genuinely observed zero is positive zero and does not imply an empty cohort.
//
// Inputs:
//   - events: integer numerator; count: positive cohort/bin denominator; w: private workspace.
//
// Returns:
//   - Independent nearest-even frequency in [0,1].
//
// Errors:
//   - None under preconditions; empty populations are handled by the caller.
//
// Determinism:
//   - Depends only on the two exact integer counts.
//
// Complexity:
//   - Time O(R(W)), space O(W) reusable scratch, fixed count width in this call.
//
// Notes:
//   - The numerator scratch is distinct from denominator scratch and may be overwritten at the
//     next frequency call.
//
// AI-Hints:
//   - Check Defined before interpreting a published zero frequency; never substitute a rounded
//     count conversion.
func (w *binaryWorkspace) frequency(events, count int) float64 {
	// Preserve the complete integer numerator even when it exceeds float64 precision.
	w.count.SetInt64(int64(events))
	// Counts are already dimensionless integers, so no dyadic scaling is needed.
	return w.rounded(&w.count, count, 0)
}
