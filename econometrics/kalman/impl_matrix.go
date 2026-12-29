// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman delegates SPD admission and linear solution to numeric/matrix.
// This file is the only production import boundary to that dependency.
package kalman

import (
	"errors"
	"fmt"

	"github.com/lvlath/go/numeric/matrix"
)

// matrixFailure attaches a phase and algorithm class while retaining the
// matrix error and any context cause. Arithmetic overflow also has ErrNumeric.
// Complexity: O(1) wrapping, apart from traversing underlying error chains.
// Behavior highlights: covariance and innovation failures keep their originating phase.
// Inputs: phase and class are fixed by the caller; cause is the actual dependency error.
// Returns: a wrapped error, never a replacement string-only classification.
// Errors: ErrNumeric is attached only to matrix.ErrOverflow; cancellation is preserved.
// Determinism: errors.Is classifications do not depend on formatting.
// AI-Hints: never map every matrix failure to ErrNotPositiveDefinite.
func matrixFailure(phase string, class, cause error) error {
	if errors.Is(cause, matrix.ErrOverflow) {
		return phaseError(phase, errors.Join(class, ErrNumeric, cause))
	}
	return phaseError(phase, errors.Join(class, cause))
}

// afterMatrix polls cancellation even when the dependency failed. A failure
// and concurrent cancellation remain independently discoverable by errors.Is.
// Complexity: O(1) work; errors.Join allocates only on an unsuccessful boundary.
// Inputs: a local worker and the error from the immediately preceding matrix call.
// Returns: nil only when both the dependency and cancellation check succeed.
// Errors: preserves both causes, even if cancellation arrives during a failed call.
// Determinism: dependency error first, context error second in the joined chain.
func afterMatrix(w *worker, cause error) error {
	return errors.Join(cause, w.check())
}

// denseCopy materializes a read-only admitted grid using the dependency API.
// Check the context before/after each call, including individual cell writes.
// Complexity: O(rows*cols) time and dependency-owned storage.
// Implementation: allocate the exact shape, copy cells row-major, poll after each Set.
// Inputs: an admitted grid with finite cells and no unresolved range hazards.
// Returns: detached matrix storage; nil on any dependency or context failure.
// Errors: matrix.NewDense/Set failures and ctx.Err() are returned to the phase owner.
// Determinism: logical row-major order also applies to a transposed RHS view.
// AI-Hints: do not average an asymmetric source here; preserve the original entries.
func denseCopy(w *worker, g grid) (*matrix.Dense, error) {
	if err := w.check(); err != nil {
		return nil, err
	}
	m, err := matrix.NewDense(g.rows, g.cols)
	if err = afterMatrix(w, err); err != nil {
		return nil, err
	}
	for i := 0; i < g.rows; i++ {
		for j := 0; j < g.cols; j++ {
			if err = w.check(); err != nil {
				return nil, err
			}
			v, _ := g.at(i, j)
			if err = afterMatrix(w, m.Set(i, j, v)); err != nil {
				return nil, err
			}
		}
	}
	return m, nil
}

// factor delegates exact-symmetry admission and SPD factorization with no jitter.
// An asymmetric source is not mirrored here: matrix must reject the original.
// Complexity: O(n³) time including the dependency's condition estimate, O(n²) space.
// Implementation: create a detached Dense, poll, delegate once with tolerances (0,0).
// Returns: the immutable dependency factor or nil; no local triangular passes.
// Errors: exact asymmetry, nonpositive pivots, range or cancellation from matrix.
// AI-Hints: tolerance zero is not a request to add an epsilon to the diagonal.
func factor(w *worker, g grid) (*matrix.CholeskyFactor, error) {
	m, err := denseCopy(w, g)
	if err != nil {
		return nil, err
	}
	if err = w.check(); err != nil {
		return nil, err
	}
	f, err := matrix.FactorCholesky(w.ctx, m, 0, 0)
	if err = afterMatrix(w, err); err != nil {
		return nil, err
	}
	return f, nil
}

// checkSPD admits an initial, full observation, prior or posterior covariance.
// It does not impose the innovation-specific condition threshold on covariance.
// Complexity: O(n³) time, O(n²) dependency storage.
// Inputs: original full covariance in its declared physical units and phase name.
// Returns: nil only after matrix admission, otherwise ErrCovariance with the root cause.
// Determinism: factor's own row-major copy and matrix's fixed traversal order.
// AI-Hints: the innovation condition threshold is not a general covariance cutoff.
func checkSPD(w *worker, g grid, phase string) error {
	_, err := factor(w, g)
	if err != nil {
		return matrixFailure(phase, ErrCovariance, err)
	}
	return nil
}

// solveGain factorizes S once and solves all columns of Uᵀ in one call.
// Condition1 is taken from the SolveResult before reading or applying K.
// No independent factorization, inverse or condition computation is performed.
// Complexity: O(k³+d*k²) time, O(k²+d*k) dependency and output storage.
// Implementation:
//   - Stage 1: factor the mirrored k-by-k S and copy the transposed d-by-k U.
//   - Stage 2: solve the k-by-d system once and reject a condition above MaxCondition1.
//   - Stage 3: transpose every solution cell into detached row-major K.
//
// Inputs: admitted published S and U; neither contains deferred intermediate cells.
// Returns: finite K, measured Condition1, or nil/zero diagnostics on failure.
// Errors: ErrInnovation with matrix or context cause; ErrNumeric for range;
// ErrCondition only after a successful solve above the allowed threshold.
// Determinism: ascending state row then observed channel during publication.
// AI-Hints: never solve separately per channel or materialize an inverse of S.
func solveGain(w *worker, s, u grid) ([]float64, float64, error) {
	f, err := factor(w, s)
	if err != nil {
		return nil, 0, matrixFailure(phaseObserve, ErrInnovation, err)
	}
	rhs, err := denseCopy(w, u.transpose())
	if err != nil {
		return nil, 0, matrixFailure(phaseObserve, ErrInnovation, err)
	}
	if err = w.check(); err != nil {
		return nil, 0, matrixFailure(phaseObserve, ErrInnovation, err)
	}
	solved, err := f.Solve(w.ctx, rhs)
	if err = afterMatrix(w, err); err != nil {
		return nil, 0, matrixFailure(phaseObserve, ErrInnovation, err)
	}
	condition := solved.ConditionEstimate
	if !finite(condition) {
		return nil, 0, phaseError(phaseObserve, errors.Join(ErrInnovation, ErrNumeric))
	}
	if condition > MaxCondition1 {
		return nil, 0, phaseError(phaseObserve, fmt.Errorf("condition %.17g exceeds %.17g: %w", condition, MaxCondition1, ErrCondition))
	}
	// Solution is k-by-d. Publish its transpose in d-by-k row-major order.
	gain := make([]float64, u.rows*u.cols)
	for i := 0; i < u.rows; i++ {
		for j := 0; j < u.cols; j++ {
			if err = w.check(); err != nil {
				return nil, 0, matrixFailure(phaseObserve, ErrInnovation, err)
			}
			v, err := solved.Solution.At(j, i)
			if err = afterMatrix(w, err); err != nil {
				return nil, 0, matrixFailure(phaseObserve, ErrInnovation, err)
			}
			if !finite(v) {
				return nil, 0, phaseError(phaseObserve, errors.Join(ErrInnovation, ErrNumeric))
			}
			gain[i*u.cols+j] = v
		}
	}
	return gain, condition, nil
}
