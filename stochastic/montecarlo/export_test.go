// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package montecarlo exposes narrow kernel boundaries only in test builds.
// This file contains no tests, assertions, replacement kernels or runtime hooks.
package montecarlo

import (
	"context"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
)

// InterpolatedForTest evaluates the actual sign-aware scalar interpolation.
// Independent endpoint tests can isolate quantile arithmetic from variance overflow.
// Implementation: delegate directly to the private interpolation kernel.
// Behavior highlights: no approximation, validation or result substitution is added.
// Inputs: ordered finite endpoints a and b; fraction in [0,1].
// Returns: the kernel's binary64 interpolation result.
// Errors: none for the admitted domain.
// Determinism: identical arithmetic to quantileMatrix.
// Complexity: Time O(1), Space O(1).
// Notes: this symbol exists only in the test build.
// AI-Hints: use Run to verify public admission; use this boundary for MC08.
func InterpolatedForTest(a, b, fraction float64) float64 {
	return interpolated(a, b, fraction) // Preserve the original arithmetic and branch order.
}

// QuantileMatrixForTest materializes quantiles using the real private kernel.
// An explicit reader lets external tests reproduce storage failure and cancellation.
// Implementation: forward the context, dimensions, levels and reader unchanged.
// Behavior highlights: no global injection point or production callback is added.
// Inputs: live context, row and column counts, ordered levels, synchronous cell reader.
// Returns: detached matrix or the original nil/error outcome.
// Errors: context, ErrOverflow and ErrDomain with their original causes.
// Determinism: canonical feature and row traversal; no goroutines are started here.
// Complexity: Time O(d*n*log(n)+d*q), Space O(n+d*q) on valid shapes.
// Notes: invalid constructor shapes and failing readers are isolated test fixtures.
// AI-Hints: do not use this adapter instead of Run's validation and memory admission.
func QuantileMatrixForTest(ctx context.Context, paths, dimension int, levels []float64,
	valueAt func(row, column int) (float64, error),
) (matrix.Matrix, error) {
	return quantileMatrix(ctx, paths, dimension, levels, valueAt) // Exercise the actual materializer.
}

// NilPrefixMatrixForTest provides a typed-nil private matrix as its public interface.
// It isolates the nil-receiver behavior without reflection or a production export.
// Implementation: convert a nil pointer directly to matrix.Matrix.
// Behavior highlights: the interface itself is non-nil; its receiver is nil.
// Inputs: none.
// Returns: typed-nil matrix.Matrix implementing the optional nilability contract.
// Errors: none during construction.
// Determinism: fixed nil receiver, no shared state.
// Complexity: Time O(1), Space O(1).
// Notes: Run never publishes this fixture as a retained result.
// AI-Hints: distinguish interface equality from core.Nilable.IsNil().
func NilPrefixMatrixForTest() matrix.Matrix {
	return (*prefixMatrix)(nil) // Retain the private dynamic type inside the interface.
}

// PrefixMatrixForTest builds an isolated prefix fixture over caller-supplied storage.
// Explicit shape and numeric policy allow tests of Clone's defensive return paths.
// Implementation: retain the supplied owner and visible dimensions unchanged.
// Behavior highlights: malformed private state is not repaired by this adapter.
// Inputs: owner is a Dense; rows and cols are explicit fixture dimensions.
// Returns: matrix.Matrix exposing the real private prefix methods.
// Errors: none during construction; tested operations own error classification.
// Determinism: no copying, index remapping or arithmetic is performed here.
// Complexity: Time O(1), Space O(1), excluding the borrowed owner.
// Notes: use only with isolated test-owned storage; not a general matrix view constructor.
// AI-Hints: obtain valid production prefixes from Run; use this for fault boundaries.
func PrefixMatrixForTest(owner *matrix.Dense, rows, cols int) matrix.Matrix {
	return &prefixMatrix{owner: owner, rows: rows, cols: cols} // Preserve the fixture's exact state.
}

// AddMomentsForTest exercises one private ordered update against explicit moments.
// External tests can use real stats states at count limits without billions of paths.
// Implementation: construct an isolated reducer and delegate a single row update.
// Behavior highlights: no fake stats implementation and no replacement arithmetic.
// Inputs: borrowed accumulator pointers, prior committed count and one row.
// Returns: resulting reducer count and the original update error.
// Errors: preserves the kernel's joined stats and montecarlo error identities.
// Determinism: updates follow the original coordinate order.
// Complexity: Time O(d), Space O(1) beyond supplied accumulators.
// Notes: columns may be mutated; use separate fixtures for each call.
// AI-Hints: use a single column for invalid-state tests, not as a claim of row rollback.
func AddMomentsForTest(columns []*stats.Moments, count uint64, row []float64) (uint64, error) {
	state := reducer{columns: columns, count: count} // Keep the supplied count and dependency state.
	err := state.add(row)                            // Invoke the real reducer boundary.
	return state.count, err                          // Expose only the count and unmodified error.
}

// SummarizeMomentsForTest invokes the actual atomic summary publication boundary.
// It permits independent checks of invalid dependency state and detached publication.
// Implementation: assemble the isolated reducer and delegate to summarize.
// Behavior highlights: caller-supplied output exposes any premature publication.
// Inputs: borrowed accumulator pointers, claimed committed count and output Result.
// Returns: the exact summarize error; successful publication updates out.
// Errors: preserves joined dependency overflow or domain errors.
// Determinism: original ascending coordinate materialization order.
// Complexity: Time O(d), Space O(d) for materialized summary vectors.
// Notes: no private accumulator or reducer type becomes part of the production API.
// AI-Hints: do not pass nil out; test failed summaries with an owned Result fixture.
func SummarizeMomentsForTest(columns []*stats.Moments, count uint64, out *Result) error {
	state := reducer{columns: columns, count: count} // Preserve the supplied dependency state.
	return state.summarize(out)                      // Exercise the original atomic publication logic.
}

// DriveRetainedAllocationForTest exercises driver initialization with an explicit raw shape.
// An impossible retained shape isolates allocation rejection after private configuration admission.
// Implementation: assemble a small fixed worker configuration and invoke the real driver.
// Behavior highlights: the actual Dense constructor, not an injected allocator, must reject.
// Inputs: active context, valid small dimension, deliberately invalid row count and sampler.
// Returns: the original driver Result/error pair.
// Errors: ErrOverflow with the original matrix constructor cause on rejected shapes.
// Determinism: constructor failure occurs before any goroutine or Sample call.
// Complexity: O(d) accumulator initialization; rejected backing allocation is O(1).
// Notes: this bypasses public preflight solely to verify the downstream defensive guard.
// AI-Hints: use Run for public validation; never pass a huge admissible allocation here.
func DriveRetainedAllocationForTest(ctx context.Context, rows, dimension int, sampler Sampler) (*Result, error) {
	// Keep all initialization sizes small except the deliberately invalid matrix shape.
	config := configuration{
		plan:      Plan{Paths: minimumPaths, RetainSamples: true},
		dimension: dimension,
		workers:   defaultWorkers,
		window:    schedulerWindowFactor,
		pathRows:  rows,
		keepRaw:   true,
	}
	return drive(ctx, config, sampler) // Reuse the real initialization and error propagation.
}

// ReduceRetainedOutcomesForTest forwards ordered outcomes to the actual coordinator.
// An undersized Dense owner isolates failure to store the first unavailable row.
// Implementation: assemble a small isolated coordinator, feed ordered outcomes,
// then invoke the real finalization path.
// Behavior highlights: no worker simulation, fake storage, or custom reducer is used.
// Inputs: an active context, isolated finite owner and finite fixed-dimensional rows.
// Returns: the coordinator's actual finalized Result and error.
// Errors: preserve matrix write and dependency causes from the normal stop path.
// Determinism: ascending outcome IDs and synchronous coordinator calls.
// Complexity: O(n*d) time and O(d) reduction state plus caller-owned rows and owner.
// Notes: the owner must be non-nil; its short shape is deliberately not preflighted.
// AI-Hints: use public Run for valid experiments; this fixture isolates store failure.
func ReduceRetainedOutcomesForTest(ctx context.Context, owner *matrix.Dense, rows [][]float64) (*Result, error) {
	// Match the real child cancellation and single-owner reducer lifetime.
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	requested := uint64(len(rows)) // Slice length is nonnegative and fits uint64.
	dimension := owner.Cols()      // Keep the actual source feature dimension.
	state := driverState{
		config: configuration{
			plan:      Plan{Paths: requested, RetainSamples: true},
			dimension: dimension,
			keepRaw:   true,
		},
		child:    child,
		cancel:   cancel,
		moments:  newReducer(dimension),
		result:   &Result{Requested: requested},
		retained: owner,
		pending:  make(map[uint64]sampleOutcome),
	}
	for index, row := range rows {
		// Forward the original outcome; production commit and stop semantics remain intact.
		state.acceptOutcome(sampleOutcome{id: uint64(index), values: row})
		if state.stopped {
			break // No new outcomes are issued after terminal failure.
		}
	}
	return state.finalize() // Publish only the coordinator's actual committed prefix.
}
