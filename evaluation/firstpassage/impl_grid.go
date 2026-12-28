// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage evaluates competing predicates on a sampled integer grid.
// This file owns exact modular coordinates, lattice membership and safe advancement.
package firstpassage

// grid stores the admitted modular origin and strictly positive spacing.
// Both values are prepared once, rather than recomputed for every observation.
type grid struct {
	origin uint64 // Origin modulo 2^64, not an absolute unsigned timestamp.
	step   uint64 // Positive spacing, represented exactly.
}

// unsignedBits maps a signed coordinate to its residue modulo 2^64.
// It preserves every bit of negative timestamps without an out-of-range conversion.
// Implementation:
//   - Stage 1: Convert a nonnegative coordinate only after an explicit sign check.
//   - Stage 2: For a negative coordinate, complement it into [0, MaxInt64].
//   - Stage 3: Complement the unsigned representation to restore the original bits.
//
// Behavior highlights:
//   - For x<0, ^x=-x-1 is representable even at MinInt64; ^uint64(^x) is x mod 2^64.
//   - The normalization branch is taken at most once, so the loop executes at most twice.
//
// Inputs: value, any int64 coordinate, including zero and both extrema.
// Returns: its exact residue in [0, MaxUint64].
// Errors: none; the mapping is total over int64.
// Determinism: exact integer operations, independent of machine int width.
// Complexity: Time O(1), Space O(1); at most two iterations and no heap allocation.
// Notes: an unsigned residue must never be used to compare chronological order.
// AI-Hints:
//   - Do not negate MinInt64 or narrow the domain to nonnegative timestamps.
//   - Do not replace the guarded conversion with an unchecked signed-to-unsigned cast.
func unsignedBits(value int64) uint64 {
	// The mask is zero for an unchanged coordinate and all ones after normalization.
	var complement uint64
	for {
		// Only convert a value whose sign proves it fits in uint64.
		if value >= 0 {
			return uint64(value) ^ complement
		}
		// The complement of a negative int64 is nonnegative; this branch runs at most once.
		value = ^value
		// Restore the original unsigned residue after the guarded conversion.
		complement = ^complement
	}
}

// contains tests exact membership in an already admitted post-origin lattice.
// Signed comparisons precede modular subtraction, making the distance unambiguous.
// Implementation:
//   - Reject coordinates outside (Origin, End].
//   - Subtract the cached origin residue and test exact divisibility by the cached step.
//
// Behavior highlights: the distance can reach MaxUint64 without signed overflow.
// Inputs: g and w, corresponding validated grid/window; at, a candidate coordinate.
// Returns: true exactly for an in-range tick on the lattice.
// Errors: none directly; validateRows classifies false as ErrGrid.
// Determinism: fixed signed range checks followed by integer remainder.
// Complexity: Time O(1), Space O(1).
// Notes: g.step is positive by construction in validateWindow.
// AI-Hints: never compare unsigned residues to decide chronological range.
func (g grid) contains(at int64, w Window) bool {
	// Range checks establish the positive mathematical distance before subtraction.
	if at <= w.Origin || at > w.End {
		return false
	}
	// Unsigned subtraction recovers the full exact distance modulo 2^64.
	return (unsignedBits(at)-g.origin)%g.step == 0
}

// nextTick advances from a proven nonfinal coordinate on the admitted lattice.
// Divisibility and signed ordering prove that the remaining distance is at least Step.
// Implementation: add the positive spacing once to the current coordinate.
// Behavior highlights: no addition beyond End, even when End equals MaxInt64.
// Inputs: at is Origin or an aligned tick strictly before w.End; w is admitted.
// Returns: the next representable tick in (at, End].
// Errors: none under the established precondition.
// Determinism: exact integer addition on an admitted range.
// Complexity: Time O(1), Space O(1).
// Notes: the caller must finish the scan at End before advancing.
// AI-Hints: never call nextTick at End or compute End+Step as a loop sentinel.
func nextTick(at int64, w Window) int64 {
	// Since End-at is a positive multiple of Step, the signed sum cannot overflow.
	return at + w.Step
}
