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
	// IEEE-754 binary64 uses 52 stored fraction bits and an 11-bit biased exponent.
	fractionBits = 52
	exponentBits = 11
	// Masks isolate each field independently of the sign; normals restore the hidden bit.
	fractionMask = uint64(1<<fractionBits) - 1
	exponentMask = uint64(1<<exponentBits) - 1
	implicitBit  = uint64(1 << fractionBits)
	// A probability is an integer on the smallest positive binary64 grid.
	probabilityShift = 1074
	// Squaring an integer residual doubles the denominator exponent exactly.
	squaredShift = 2 * probabilityShift
	// A nonnegative int count is strictly below 2^63 on supported targets.
	maxCountBits = 63
	// Sum(P) < 2^(1074+63), and Sum(R^2) < 2^(2148+63).
	maxProbabilitySumBits = probabilityShift + maxCountBits
	maxSquaredSumBits     = squaredShift + maxCountBits
)

// binAccumulator owns an exact grid sum and integer membership counts.
// Filled values are addressed by pointer and never copied by value.
type binAccumulator struct {
	sum           big.Int
	count, events int
}

// sideAccumulator owns one report's independent exact state.
// Bins are allocated at their final length before any big.Int is populated.
type sideAccumulator struct {
	sum, squares big.Int
	bins         []binAccumulator
}

// binaryWorkspace holds reusable, call-local operands and publication scratch.
// All big.Int and big.Rat fields remain at stable addresses after first use.
// Distinct square and residual buffers avoid destructive operand aliasing.
type binaryWorkspace struct {
	unit, binCount                                   big.Int
	probability, residual, square, index             big.Int
	count, denominator, deviation, calibration, gain big.Int
	ratio                                            big.Rat
}

// init establishes the exact grid unit and integer bin count once per call.
// The unit represents probability one without a floating-point conversion.
// Implementation: set one, shift into grid units, then store the admitted bin count.
// Inputs: bins in [1, MaxBins]; w is fresh or exclusively owned by this call.
// Returns: initialized reusable operands, without retaining input references.
// Determinism: exact integer construction independent of probabilities and outcomes.
// Complexity: O(W) bits and bounded word initialization, no row-dependent storage.
// AI-Hints: keep the unit distinct from scratch; changing it changes every residual.
func (w *binaryWorkspace) init(bins int) {
	// D represents probability one in the minimum-subnormal grid.
	w.unit.SetInt64(1)
	w.unit.Lsh(&w.unit, probabilityShift)
	// int always fits int64 on the supported targets; no float conversion occurs.
	w.binCount.SetInt64(int64(bins))
}

// decodeProbability sets dst to the exact nonnegative grid coordinate p*2^1074.
// Inputs: a validated finite probability in [0,1], including either zero sign.
// Implementation: extract the IEEE fraction/exponent; add the normal implicit
// bit and shift by biasedExponent-1, or preserve the subnormal fraction directly.
// Returns: through dst, whose existing backing words may be reused.
// Determinism: bitwise exact, no floating-point multiplication.
// Complexity: O(W) word movement; storage O(W) bits.
// AI-Hints: the exponent field is biased; subtracting 1023 here is incorrect.
func decodeProbability(dst *big.Int, p float64) {
	// Extract the unsigned fraction and biased exponent; sign is irrelevant for +/-0.
	raw := math.Float64bits(p)
	fraction := raw & fractionMask
	exponent := uint((raw >> fractionBits) & exponentMask)
	// A subnormal (or either zero) has no implicit leading significand bit.
	if exponent == 0 {
		dst.SetUint64(fraction)
		return
	}
	// A normal value is (2^52+fraction)*2^(exponent-1) grid units.
	dst.SetUint64(fraction | implicitBit)
	dst.Lsh(dst, exponent-1)
}

// add accumulates one admitted common-cohort probability and outcome.
// Implementation: decode, classify exactly, update sums and square the grid residual.
// Inputs: p in [0,1]; event is known; a owns its bins; w belongs to this call.
// Returns: updated private accumulators; no floating-point result is published.
// Determinism: integer additions are exact independent of row order.
// Complexity: O(M(W)) time per row, O(W) reusable scratch, O(b*W) retained bits.
// Notes: lazy backing-word growth occurs only up to the bounded integer widths.
// AI-Hints: never copy a populated accumulator or compute int(float64(b)*p).
func (w *binaryWorkspace) add(a *sideAccumulator, p float64, event bool) {
	// Decode once; reuse the same exact coordinate for all three aggregates.
	decodeProbability(&w.probability, p)
	// Multiplication and shift implement floor(b*P/D) without intermediate rounding.
	w.index.Mul(&w.probability, &w.binCount)
	w.index.Rsh(&w.index, probabilityShift)
	// The integer lies in [0,len(bins)], at most MaxBins, so conversion is exact.
	j := w.index.Int64()
	// Only p=1 can reach the exclusive upper index; include it in the last bin.
	if j == int64(len(a.bins)) {
		j--
	}
	// Take an address: ranging over or copying this value would share big.Int words.
	bin := &a.bins[j]
	// Count one admitted pair on this side; each side assigns it independently.
	bin.count++
	// Preserve exact within-bin and global probability sums for separate publications.
	bin.sum.Add(&bin.sum, &w.probability)
	a.sum.Add(&a.sum, &w.probability)
	// Start with the exact y=0 residual and overwrite it for a positive event.
	w.residual.Set(&w.probability)
	if event {
		// The target contributes to this side's bin, not to other bins or the other side.
		bin.events++
		w.residual.Sub(&w.unit, &w.probability)
	}
	// Square in a separate reusable destination, then accumulate without rounding.
	w.square.Mul(&w.residual, &w.residual)
	// Add before rounding so weak advantages survive a large common loss.
	a.squares.Add(&a.squares, &w.square)
}

// rounded publishes numerator/(count*2^shift) with independent nearest-even rounding.
// Inputs: immutable numerator, positive count, grid shift (0,1074,2148).
// Returns: one binary64, with all signed/underflowed zeros canonicalized to +0.
// Determinism: big.Rat.Float64 rounds ties to even; no intermediate float operation.
// Complexity: O(W) workspace plus rational reduction and division costs.
// Notes: numerator must not alias denominator or count scratch; published scores
// are bounded by one in absolute value, so overflow is impossible.
func (w *binaryWorkspace) rounded(numerator *big.Int, count int, shift uint) float64 {
	// Build the entire positive denominator exactly, including its grid scale.
	w.denominator.SetInt64(int64(count))
	w.denominator.Lsh(&w.denominator, shift)
	// SetFrac copies the operands into the local rational; no filled Int value copies.
	w.ratio.SetFrac(numerator, &w.denominator)
	// Float64 performs the sole rounding for this publication.
	value, _ := w.ratio.Float64()
	// Canonicalize both exact zeros and signed zeros produced by underflow.
	if value == 0 {
		return 0
	}
	return value
}

// frequency rounds an integer event count divided by a positive cohort size.
// Counts remain integers until the complete ratio is rounded, including counts above 2^53.
// Implementation: copy events into count scratch, then delegate to rounded with grid shift zero.
// Inputs: 0 <= events <= count; count > 0; exclusive call-local workspace.
// Returns: an independent rounded ratio, including exact +0 for no events.
// Determinism: exact ratio with the same nearest-even policy as all other fields.
// Complexity: bounded integer conversion and one rational publication, O(W) scratch.
// AI-Hints: never divide two float64-converted counts or derive an event count from Mean.
func (w *binaryWorkspace) frequency(events, count int) float64 {
	// Preserve the complete integer numerator even when it exceeds float64 precision.
	w.count.SetInt64(int64(events))
	// Counts are already dimensionless integers, so no dyadic scaling is needed.
	return w.rounded(&w.count, count, 0)
}
