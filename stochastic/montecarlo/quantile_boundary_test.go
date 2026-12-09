// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package montecarlo_test verifies isolated quantile materialization boundaries.
// These tests complement public Run tests when variance or admission masks a branch.
package montecarlo_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/stochastic/montecarlo"
)

// TestInterpolatedExtremeEndpointsAndMidpoint defends the finite convex combination.
// Opposite extreme endpoints have an unrepresentable difference but a zero median.
// Implementation: compare exact endpoints and the independent symmetric midpoint.
// Behavior highlights: fraction=1 is valid here even though type-7 ranks select
// the last order statistic directly rather than producing a unit fraction.
// Inputs: finite ordered extremes and exactly representable endpoint fractions.
// Returns: no value; mismatched bits fail the test.
// Errors: none expected from interpolation of this valid domain.
// Determinism: pure scalar arithmetic; exact IEEE-754 bit comparison.
// Complexity: Time O(1), Space O(1).
// Notes: a full Run on these two extremes correctly fails sample variance overflow.
// AI-Hints: test the interpolation separately instead of weakening variance checks.
func TestInterpolatedExtremeEndpointsAndMidpoint(t *testing.T) {
	// The real difference would be twice MaxFloat64 and cannot fit binary64.
	for _, tc := range []struct {
		name           string
		fraction, want float64
	}{
		{"lower", 0, -math.MaxFloat64},
		{"midpoint", .5, 0},
		{"upper", 1, math.MaxFloat64},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := montecarlo.InterpolatedForTest(-math.MaxFloat64, math.MaxFloat64, tc.fraction)
			if math.Float64bits(got) != math.Float64bits(tc.want) {
				t.Fatalf("fraction=%g: got %g (%016x), want %g (%016x)", tc.fraction,
					got, math.Float64bits(got), tc.want, math.Float64bits(tc.want))
			}
		})
	}
}

// TestQuantileKernelExtremeFiniteMatrix verifies MC08 without a moment accumulator.
// Two columns use different input row orders to protect marginal sorting semantics.
// Implementation: read unsorted finite cells, compute three levels, verify all cells.
// Behavior highlights: the kernel must preserve finite extreme endpoints and zero median.
// Inputs: two rows, two columns, levels 0, 0.5 and 1.
// Returns: no value; incorrect shape, values, or source mutation fails the test.
// Errors: none for the supplied finite reader and admitted shape.
// Determinism: fixed row/column order and exact arithmetic expectations.
// Complexity: constant fixture; production sorting is O(d*n*log(n)).
// Notes: this is a quantile-only kernel oracle, not a new public computation mode.
// AI-Hints: verify the retained source order separately from sorted output.
func TestQuantileKernelExtremeFiniteMatrix(t *testing.T) {
	// Different feature orderings ensure the sort is marginal, not whole-row sorting.
	rows := [2][2]float64{{math.MaxFloat64, 4}, {-math.MaxFloat64, 8}}
	original := rows // Capture independent source values for the ownership check.
	got, err := montecarlo.QuantileMatrixForTest(context.Background(), len(rows), len(rows[0]),
		[]float64{0, .5, 1}, func(row, column int) (float64, error) {
			return rows[row][column], nil // The source is borrowed and read-only.
		})
	if err != nil {
		t.Fatal(err)
	}
	mustNilState(t, got, false, "quantile matrix")
	mustEqualInt(t, got.Rows(), 3, "quantile rows")
	mustEqualInt(t, got.Cols(), 2, "quantile columns")
	for row, expected := range [3][2]float64{{-math.MaxFloat64, 4}, {0, 6}, {math.MaxFloat64, 8}} {
		for column, value := range expected {
			mustMatrixBits(t, got, row, column, value)
		}
	}
	if err := got.Set(0, 0, 123); err != nil {
		t.Fatal(err)
	}
	if rows != original {
		t.Fatal("quantile sorting or mutation changed the borrowed source")
	}
}

// TestQuantileKernelCancellationCheckpoints rejects publication at every poll.
// Cancellation is triggered synchronously through a real context, not a timer.
// Implementation: cancel before allocation, before gathering, after sorting, before
// the second column, or immediately before publication; check reader call counts.
// Behavior highlights: partially initialized quantile matrices never escape.
// Inputs: small valid shapes and a single-owner context checkpoint fixture.
// Returns: no value; incorrect error, publication or traversal fails the test.
// Errors: context.Canceled must survive unchanged through errors.Is.
// Determinism: fixed Err-check ordinal and synchronous reader; no goroutines.
// Complexity: O(1) fixture memory and work for each two-row case.
// Notes: checkpoint ordinals intentionally describe the current kernel boundaries.
// AI-Hints: update the table if a new cancellation checkpoint is introduced;
// do not replace the real cancellation state with a synthetic context error.
func TestQuantileKernelCancellationCheckpoints(t *testing.T) {
	const paths = 2
	for _, tc := range []struct {
		name                           string
		dimension, cancelAt, wantReads int
	}{
		{"before-allocation", 1, 1, 0},
		{"before-first-column", 1, 2, 0},
		{"after-first-sort", 1, 3, paths},
		{"before-second-column", 2, 4, paths},
		{"after-second-sort", 2, 5, 2 * paths},
		{"before-publication", 2, 6, 2 * paths},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// A genuine cancel context supplies both the cause and a closed Done channel.
			parent, cancel := context.WithCancel(context.Background())
			defer cancel()
			ctx := &boundaryCancelContext{Context: parent, cancel: cancel, cancelAt: tc.cancelAt}
			reads := 0 // Only the synchronous quantile reader increments this counter.
			got, err := montecarlo.QuantileMatrixForTest(ctx, paths, tc.dimension, []float64{.5},
				func(row, column int) (float64, error) {
					reads++
					return float64(row + column), nil
				})
			mustErrorIs(t, err, context.Canceled)
			mustNilState(t, got, true, "canceled quantile matrix")
			mustErrorIs(t, parent.Err(), context.Canceled)
			mustEqualInt(t, ctx.checks, tc.cancelAt, "cancellation checkpoint")
			mustEqualInt(t, reads, tc.wantReads, "reader calls before cancellation")
		})
	}
}

// TestQuantileKernelConstructorFailure preserves the matrix allocation cause.
// An invalid shape is rejected before reading any cell or allocating scratch.
// Implementation: request a negative feature dimension and an overflowing product.
// Behavior highlights: the overflowing fixture cannot allocate a huge array.
// Inputs: two paths, two levels, and deliberately impossible output dimensions.
// Returns: no value; unexpected work or error classification fails the test.
// Errors: ErrOverflow joined with matrix.ErrInvalidDimensions.
// Determinism: constructor validation precedes reader invocation.
// Complexity: Time O(1), Space O(1) on the refusal path.
// Notes: Run's preflight normally prevents these internal inputs.
// AI-Hints: never request a merely large but representable shape to test OOM.
func TestQuantileKernelConstructorFailure(t *testing.T) {
	for _, dimension := range []int{-1, math.MaxInt} {
		reads := 0
		got, err := montecarlo.QuantileMatrixForTest(context.Background(), 2, dimension, []float64{0, 1},
			func(_, _ int) (float64, error) {
				reads++ // Any read would violate construction-before-gathering.
				return 0, nil
			})
		mustErrorIs(t, err, montecarlo.ErrOverflow)
		mustErrorIs(t, err, matrix.ErrInvalidDimensions)
		mustNilState(t, got, true, "invalid quantile shape")
		mustEqualInt(t, reads, 0, "reader calls on constructor failure")
	}
}

// TestQuantileKernelLateReaderFailure retains the original backend error.
// The first feature is fully materialized before the second feature fails.
// Implementation: inject a wrapped read error at the last cell in column two.
// Behavior highlights: even a valid first output column is not published on error.
// Inputs: two paths, two features, two endpoint levels and a failing reader.
// Returns: no value; missing cause or non-nil output fails the test.
// Errors: ErrDomain and the original storage cause both match errors.Is.
// Determinism: failure at the fourth read, in ascending column/row order.
// Complexity: constant fixture size; no worker or timer required.
// Notes: this exercises the existing reader seam, not a replacement matrix kernel.
// AI-Hints: compare error identity, not the diagnostic error string.
func TestQuantileKernelLateReaderFailure(t *testing.T) {
	cause := errors.New("sample storage read failed")
	reads := 0
	got, err := montecarlo.QuantileMatrixForTest(context.Background(), 2, 2, []float64{0, 1},
		func(row, column int) (float64, error) {
			reads++
			if row == 1 && column == 1 {
				return 0, errors.Join(matrix.ErrOutOfRange, cause)
			}
			return float64(row + column), nil
		})
	mustErrorIs(t, err, montecarlo.ErrDomain)
	mustErrorIs(t, err, matrix.ErrOutOfRange)
	mustErrorIs(t, err, cause)
	mustNilState(t, got, true, "failed quantile matrix")
	mustEqualInt(t, reads, 4, "ordered reader calls")
}

// TestQuantileKernelRejectsNonfiniteMaterialization defends the output guard.
// A corrupted private reader cannot publish an infinite or NaN order statistic.
// Implementation: return one nonfinite feature value and select both endpoints.
// Behavior highlights: final numeric validation is distinct from public worker admission.
// Inputs: two rows with one invalid cell, tested for all nonfinite classes.
// Returns: no value; a non-nil matrix or missing sentinel fails the test.
// Errors: ErrOverflow when the private materialization cannot publish finite output.
// Determinism: explicit invalid values and fixed endpoint levels.
// Complexity: O(1) fixture size.
// Notes: the public Run contract rejects nonfinite sampler vectors earlier with ErrNonFinite.
// AI-Hints: this is a defensive kernel test, not an assertion about public error precedence.
func TestQuantileKernelRejectsNonfiniteMaterialization(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value float64
	}{
		{"nan", math.NaN()}, {"positive-infinity", math.Inf(1)}, {"negative-infinity", math.Inf(-1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := montecarlo.QuantileMatrixForTest(context.Background(), 2, 1, []float64{0, 1},
				func(row, _ int) (float64, error) {
					if row == 1 {
						return tc.value, nil // Deliberately bypass the worker's finite-input gate.
					}
					return 1, nil
				})
			mustErrorIs(t, err, montecarlo.ErrOverflow)
			mustNilState(t, got, true, "nonfinite quantile output")
		})
	}
}
