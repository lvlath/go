// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman validates the complete state-space boundary.
// This file owns shape, range, resource and cancellation admission.
package kalman

import (
	"context"
	"fmt"
	"math"
	"strconv"
)

const (
	// The ceiling counts owned float64 elements; matrix and exact caches are separate.
	budgetStateSquares = 24
	budgetObsSquares   = 12
	budgetCross        = 16
	budgetVectors      = 8
	floatBytes         = 8
	bitsPerByte        = 8
	// Conservative simultaneous payload coefficients, including the read-only parent.
	liveStateSquares = 6
	liveObsSquares   = 2
	liveCross        = 4
	liveStateVectors = 3
	liveObsVectors   = 2
	// Count a conservative upper bound of elementary scalar operations per dot term.
	dotWork = 24
)

// worker tracks logical scalar work across all phases of a single call.
// It has no shared state and is never retained by a published result.
type worker struct {
	ctx     context.Context
	pending int
}

// check polls cancellation at phase boundaries without changing the context cause.
// Complexity: O(1), apart from the context implementation.
func (w *worker) check() error { w.pending = 0; return w.ctx.Err() }

// tick accounts for bounded scalar work before the next context poll.
// Charge no more than CancelStride in one call. Complexity: O(1).
func (w *worker) tick(n int) error {
	if w.pending+n > CancelStride {
		if err := w.check(); err != nil {
			return err
		}
	}
	// Charge the imminent work even when a poll just reset the counter.
	w.pending += n
	return nil
}

// finite recognizes the admitted binary64 domain, including signed zero and subnormals.
// Complexity: O(1) with no arithmetic transformation.
func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// validateContext enforces context precedence before any input access.
// Complexity: O(1) apart from the context implementation.
func validateContext(ctx context.Context) error {
	if ctx == nil {
		return ErrNilContext
	}
	return ctx.Err()
}

// dimensions admits both dimensions before multiplication or allocation.
// For Start use p=0; Step separately requires at least one scheduled channel.
// Complexity: O(1).
func dimensions(d, p int) error {
	if d < 1 || p < 0 {
		return ErrBadShape
	}
	if d > MaxStateDim || p > MaxObsDim {
		return ErrResource
	}
	return nil
}

// admitBudget checks the full conservative workspace and byte count in uint64.
// Dimension admission bounds every product before int conversion, even on 32-bit Go.
// All concurrently live own float64 buffers (including previous State) are:
//   - previous, prior, posterior: 3*d² + 3*d
//   - FP, A, AP: 3*d²
//   - H_o, U, K, KR_o: 4*d*p (actual k<=p)
//   - R_o and S: 2*p²; Z_o and v: 2*p
//
// The adapter reads the transposed U directly into matrix-owned RHS storage.
// Index payload is at most p native ints. Hazard flags and rational cache pointers
// are separately bounded by the intermediate matrix dimensions; big.Rat limbs
// are not float64 payload. Caller snapshots, input arrays and matrix allocations
// are excluded. This is not an RSS bound. Complexity: O(1).
func admitBudget(d, p int) error {
	a, b := uint64(d), uint64(p)
	limit := budgetStateSquares*a*a + budgetObsSquares*b*b + budgetCross*a*b + budgetVectors*(a+b)
	live := liveStateSquares*a*a + liveObsSquares*b*b + liveCross*a*b + liveStateVectors*a + liveObsVectors*b
	indexBytes := b * uint64(strconv.IntSize/bitsPerByte)
	// Multiplication is bounded by admitted dimensions; compare before conversion.
	if live > limit || limit*floatBytes+indexBytes > uint64(math.MaxInt) {
		return ErrResource
	}
	return nil
}

// shape validates one required slice length with its field name for diagnostics.
// Complexity: O(1); no allocation on the successful path.
func shape(field string, got, want int) error {
	if got != want {
		return fmt.Errorf("%s: got %d, want %d: %w", field, got, want, ErrBadShape)
	}
	return nil
}

// scan checks finite numeric values in ascending flat order, including hidden Z.
// Complexity: O(len(values)) time, O(1) auxiliary space.
func scan(w *worker, field string, values []float64) error {
	for i, v := range values {
		if err := w.tick(2); err != nil {
			return err
		}
		if !finite(v) {
			return fmt.Errorf("%s[%d]: %w", field, i, ErrNaNInf)
		}
	}
	return nil
}

// validateInitial admits the complete initial shape and numeric domain before SPD.
// Complexity: O(d²) time, O(1) working space.
func validateInitial(w *worker, in Initial) error {
	d := len(in.Mean)
	if err := dimensions(d, 0); err != nil {
		return err
	}
	if err := shape("Covariance", len(in.Covariance), d*d); err != nil {
		return err
	}
	if err := admitBudget(d, 0); err != nil {
		return err
	}
	if err := scan(w, "Mean", in.Mean); err != nil {
		return err
	}
	return scan(w, "Covariance", in.Covariance)
}

// validateFrame enforces sequence, dimensions, all lengths and all finite values.
// The phase order deliberately precedes any covariance test or working allocation.
// Complexity: O(d²+p²+dp) time and O(1) auxiliary space.
func validateFrame(w *worker, previous *State, f Frame) error {
	if !previous.ready() {
		return ErrNilState
	}
	if previous.index == math.MaxInt64 || f.Index != previous.index+1 {
		return ErrSequence
	}
	d, p := len(previous.mean), len(f.Z)
	if p == 0 {
		return ErrBadShape
	}
	if err := dimensions(d, p); err != nil {
		return err
	}
	// Keep the field declaration order even when several lengths are wrong.
	fields := [...]struct {
		name   string
		values []float64
		want   int
	}{
		{"F", f.F, d * d}, {"Shift", f.Shift, d}, {"NoiseFactor", f.NoiseFactor, d * d},
		{"H", f.H, p * d}, {"R", f.R, p * p}, {"Z", f.Z, p},
	}
	for _, field := range fields {
		if err := shape(field.name, len(field.values), field.want); err != nil {
			return err
		}
	}
	if err := shape("Valid", len(f.Valid), p); err != nil {
		return err
	}
	if err := admitBudget(d, p); err != nil {
		return err
	}
	for _, field := range fields {
		if err := scan(w, field.name, field.values); err != nil {
			return err
		}
	}
	return nil
}
