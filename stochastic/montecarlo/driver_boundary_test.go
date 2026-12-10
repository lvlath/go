// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package montecarlo_test verifies defensive propagation through the coordinator.
// Actual matrix failures exercise initialization and commit without runtime hooks.
package montecarlo_test

import (
	"context"
	"testing"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/stochastic/montecarlo"
)

// TestDriverRetainedConstructorFailureDoesNotSample protects worker startup order.
// A failing retained-buffer constructor must prevent publication and all sampling.
// Implementation: invoke the driver with a deliberately invalid private row count
// and a small dimension; observe the sampler and both error classifications.
// Behavior highlights: the real matrix constructor refuses the shape before work.
// Inputs: a live parent context and a sampler that records accidental calls.
// Returns: no value; a non-nil result or any sampler call fails the test.
// Errors: ErrOverflow joined with matrix.ErrInvalidDimensions.
// Determinism: refusal precedes worker creation and needs no timeout.
// Complexity: O(1) fixture space and time for the rejected shape.
// Notes: normal Run preflight rejects the impossible shape even earlier.
// AI-Hints: test the negative dimension product, never physical OOM.
func TestDriverRetainedConstructorFailureDoesNotSample(t *testing.T) {
	const dimension = 2
	parent, cancel := context.WithCancel(context.Background())
	defer cancel()
	probe := &admissionProbe{dimension: dimension} // Records any unexpected model work.
	result, err := montecarlo.DriveRetainedAllocationForTest(parent, -1, dimension, probe)
	mustErrorIs(t, err, montecarlo.ErrOverflow)
	mustErrorIs(t, err, matrix.ErrInvalidDimensions)
	mustNilState(t, result, true, "driver initialization result")
	if probe.dimensionCalls.Load() != 0 || probe.sampleCalls.Load() != 0 {
		t.Fatal("failed driver initialization invoked the sampler")
	}
	if err := parent.Err(); err != nil {
		t.Fatalf("child cleanup canceled the caller's parent: %v", err)
	}
}

// TestDriverRetainedWriteFailurePreservesCommittedPrefix checks the commit boundary.
// A short real Dense accepts two rows but rejects the third at its physical bound.
// Implementation: feed valid vectors in path order, trigger the actual write failure,
// then check the returned prefix, statistical vectors and sentinel identities.
// Behavior highlights: storage failure cannot advance the committed count or moments.
// Inputs: a two-row finite owner and three ordered two-coordinate sample vectors.
// Returns: no value; leaked rows or changed prefix moments fail the test.
// Errors: ErrDomain joined with matrix.ErrOutOfRange.
// Determinism: fixed logical outcomes, synchronous reduction, no worker timing.
// Complexity: O(Completed*d) work and O(d) reducer state in this small fixture.
// Notes: correctly admitted public runs cannot have an undersized retained owner.
// AI-Hints: a successful previous row is not permission to publish the failed row.
func TestDriverRetainedWriteFailurePreservesCommittedPrefix(t *testing.T) {
	const completed, dimension, requested = 2, 2, 3
	owner, err := matrix.NewDense(completed, dimension) // Two valid slots, no third slot.
	if err != nil {
		t.Fatal(err)
	}
	rows := [][]float64{{2, 10}, {4, 14}, {1000, 2000}} // Last row must not influence moments.
	result, err := montecarlo.ReduceRetainedOutcomesForTest(context.Background(), owner, rows)
	mustErrorIs(t, err, montecarlo.ErrDomain)
	mustErrorIs(t, err, matrix.ErrOutOfRange)
	mustNilState(t, result, false, "driver write-failure result")
	if result.Completed != completed || result.Requested != requested || result.Complete {
		t.Fatalf("incorrect prefix metadata: %+v", result)
	}
	mustNilState(t, result.Quantiles, true, "failed-run quantiles")
	mustNilState(t, result.Samples, false, "retained prefix")
	mustEqualInt(t, result.Samples.Rows(), completed, "committed rows")
	mustEqualInt(t, result.Samples.Cols(), dimension, "committed columns")
	for row := 0; row < completed; row++ {
		for column := 0; column < dimension; column++ {
			mustMatrixBits(t, result.Samples, row, column, rows[row][column])
		}
	}
	for column, want := range [dimension][3]float64{{3, 2, 1}, {12, 8, 2}} {
		// The analytical means, sample variances and SEs use only the first two rows.
		mustEqualInt(t, len(result.Mean), dimension, "mean dimension")
		mustEqualInt(t, len(result.SampleVariance), dimension, "variance dimension")
		mustEqualInt(t, len(result.MeanStandardError), dimension, "SE dimension")
		closeFloat(t, result.Mean[column], want[0])
		closeFloat(t, result.SampleVariance[column], want[1])
		closeFloat(t, result.MeanStandardError[column], want[2])
	}
	_, readErr := result.Samples.At(completed, 0) // The failed logical row is not observable.
	mustErrorIs(t, readErr, matrix.ErrOutOfRange)
}
