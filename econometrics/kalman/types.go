// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman defines the public state, frame and result contracts.
// This file fixes ownership, nilability and the bounded numerical profile.
package kalman

import "slices"

const (
	// MaxStateDim is the inclusive maximum dimension of the latent state.
	// This bounds dense cubic work and all state covariance payloads.
	MaxStateDim = 64
	// MaxObsDim is the inclusive maximum number of scheduled observation channels.
	// The bound applies before masking, even when no measurement is available.
	MaxObsDim = 32
	// MaxCondition1 is the inclusive innovation-system condition estimate limit.
	// Only a value strictly greater than this threshold rejects a successful solve.
	MaxCondition1 = 1e12
	// CancelStride bounds the counted scalar work between context polls.
	// The matrix dependency additionally enforces its own cancellation contract.
	CancelStride = 1024
)

// Initial specifies a complete posterior at a caller-selected model index.
// It also carries the detached numeric checkpoint returned by State.Snapshot.
//
// Implementation:
//   - Start admits the shape and finite values, then checks full SPD covariance.
//   - Start copies both arrays; Snapshot creates fresh copies on every call.
//
// Behavior highlights:
//   - every int64 index is allowed at initialization.
//
// Inputs:
//   - finite mean and row-major d-by-d covariance, 1<=d<=MaxStateDim.
//
// Returns:
//   - Start produces an immutable State; Snapshot produces mutable owned data.
//
// Errors:
//   - Start rejects bad shape, resource, nonfinite values and invalid covariance.
//
// Determinism:
//   - ascending slice order; exact symmetric comparison in matrix.
//
// Complexity:
//   - O(d²) storage; Start O(d³) time including covariance admission.
//
// Notes:
//   - no model identity, source revision or time scale is encoded here.
//
// AI-Hints:
//   - persist external identity and units alongside this numeric checkpoint.
type Initial struct {
	// Index is the completed model step, not a wall-clock timestamp.
	Index int64
	// Mean is the length-d posterior vector in caller-defined physical units.
	Mean []float64
	// Covariance stores full row-major SPD P in pairwise state units.
	Covariance []float64
}

// Frame specifies one contiguous transition and its scheduled observation channels.
// It is borrowed read-only for one Step; none of its backing arrays are retained.
//
// Implementation:
//   - Validate every shape and number before admitting the full R covariance.
//   - Predict with F, Shift and G; compress H, R and Z using Valid.
//   - Correct only when at least one channel is available.
//
// Behavior highlights:
//   - an observed zero is not a missing channel.
//
// Inputs:
//   - row-major matrices, d state coordinates and p scheduled channels.
//
// Returns:
//   - Result with immutable prior/posterior and detached diagnostics.
//
// Errors:
//   - shape, resource, sequence, numeric, covariance and innovation failures.
//
// Determinism:
//   - fields, rows and columns are visited in declaration order.
//
// Complexity:
//   - O(d²+p²+dp) borrowed storage.
//
// Notes:
//   - a changing time interval requires caller-supplied matching F and G.
//
// AI-Hints:
//   - do not bypass full R or finite hidden Z validation on empty masks.
type Frame struct {
	// Index must equal the previous completed index plus one, without overflow.
	Index int64
	// F is the d-by-d state transition matrix.
	F []float64
	// Shift is the length-d deterministic displacement (including any control input).
	Shift []float64
	// NoiseFactor is the d-by-d G for Q=G*Gᵀ; deficient rank is permitted.
	NoiseFactor []float64
	// H is the p-by-d observation operator in original channel order.
	H []float64
	// R is the full p-by-p symmetric positive-definite measurement covariance.
	R []float64
	// Z contains p finite measurements or finite placeholders for unavailable slots.
	Z []float64
	// Valid marks each available channel independently; false never means numeric zero.
	Valid []bool
}

// ScalarFrame carries one explicit state transition and one scheduled measurement.
// Its values are the 1-by-1 specialization of Frame, with no implicit defaults.
//
// Implementation:
//   - StepScalar adapts each scalar to the matching one-element Frame slice.
//   - Step validates all fields and runs the same range-aware Joseph kernel.
//
// Behavior highlights:
//   - A false Valid flag omits correction but does not omit R or finite validation.
//
// Inputs:
//   - All numeric fields must be finite; R must be positive and the index contiguous.
//
// Returns:
//   - StepScalar publishes the canonical Result, including observed-channel diagnostics.
//
// Errors:
//   - Same validation and numerical classes as Frame; a multidimensional parent is incompatible.
//
// Determinism:
//   - Same binary64 expressions and matrix solver as the matching Frame.
//
// Complexity:
//   - O(1) value storage; no retained references.
//
// Notes:
//   - The zero value is not a valid model (in particular R=0 is not SPD).
//
// AI-Hints:
//   - Use G as the process-noise factor and R as variance; do not use R=0 for missing data.
type ScalarFrame struct {
	// Index is the next contiguous model step.
	Index int64
	// F multiplies the previous scalar mean during prediction.
	F float64
	// Shift is the deterministic displacement in state units.
	Shift float64
	// NoiseFactor is G, whose square is the process variance Q.
	NoiseFactor float64
	// H maps the state into observation units.
	H float64
	// R is strictly positive measurement variance, including during missing observations.
	R float64
	// Z is a finite observation or a finite placeholder when Valid is false.
	Z float64
	// Valid indicates whether the scheduled measurement is available for correction.
	Valid bool
}

// State is an immutable, fully admitted mean/covariance at a completed model step.
// Private storage permits independent concurrent continuations from one state.
//
// Implementation: Start copies input; Step builds a new state without editing its parent.
//
// Behavior highlights:
//   - the zero value is uninitialized; IsNil checks pointer nilness only.
//
// Inputs:
//   - create with Start or obtain through Prior/Posterior.
//
// Returns:
//   - Snapshot exposes detached copies rather than writable state aliases.
//
// Errors:
//   - Snapshot and Step reject nil or uninitialized states with ErrNilState.
//
// Determinism:
//   - state contains only the committed binary64 arrays and model index.
//
// Complexity:
//   - O(d²) storage, O(1) nilability, O(d²) snapshot.
//
// Notes:
//   - caller must not overwrite a State value through its pointer concurrently.
//
// AI-Hints:
//   - no hidden accumulated history or compensation is needed for restoration.
type State struct {
	index            int64
	mean, covariance []float64
}

// Result contains the two states and diagnostics of one admitted transition.
// Public diagnostics are caller-owned and cannot change either private state.
//
// Implementation: predict, compress, solve, Joseph-correct, validate, then publish.
//
// Behavior highlights:
//   - k=0 has nil diagnostic slices, zero condition and Updated=false.
//
// Inputs:
//   - obtain from Step, not by manually constructing a result.
//
// Returns:
//   - Prior and Posterior expose immutable state pointers, not writable arrays.
//
// Errors:
//   - nil or uninitialized receiver access returns ErrNilResult.
//
// Determinism:
//   - Observed is ascending original index; matrices are row-major.
//
// Complexity:
//   - O(d²+k²+dk) retained storage, without parent/history retention.
//
// Notes:
//   - shallow copies of the result share its caller-owned diagnostic arrays.
//
// AI-Hints:
//   - Updated describes observation availability, not innovation magnitude.
type Result struct {
	prior, posterior *State
	// Observed lists k original channel indices in strictly increasing order.
	Observed []int
	// Innovation is the length-k residual Z_o-H_o*x^- in observation units.
	Innovation []float64
	// InnovationCovariance is the full symmetric k-by-k S in observation-pair units.
	InnovationCovariance []float64
	// Gain is the row-major d-by-k K converting innovations to state corrections.
	Gain []float64
	// Condition1 is matrix.SolveResult.ConditionEstimate, or zero for k=0.
	Condition1 float64
	// Updated is true exactly when at least one observed channel was processed.
	Updated bool
}

// IsNil reports whether the Initial pointer itself is nil.
// A non-nil empty Initial is invalid for Start but is not a nil pointer.
// Implementation: compare the receiver without dereferencing it.
//
// Returns:
//   - true iff the receiver is nil. Errors: none.
//
// Determinism:
//   - pointer comparison only. Complexity: O(1) time and space.
//
// AI-Hints:
//   - nilability is not a substitute for numerical or shape validation.
func (i *Initial) IsNil() bool { return i == nil }

// IsNil reports whether the State pointer itself is nil.
// An allocated zero State is non-nil but cannot be used as a continuation.
// Implementation: compare the receiver without dereferencing it.
//
// Returns:
//   - true iff nil. Errors: none.
//
// Determinism:
//   - pointer comparison only. Complexity: O(1) time and space.
//
// AI-Hints:
//   - check the operation error even when a pointer is non-nil.
func (s *State) IsNil() bool { return s == nil }

// IsNil reports whether the Result pointer itself is nil.
// A manually allocated zero result is non-nil but has no admitted states.
// Implementation: compare the receiver without dereferencing it.
//
// Returns:
//   - true iff nil. Errors: none.
//
// Determinism:
//   - pointer comparison only. Complexity: O(1) time and space.
//
// AI-Hints:
//   - check Prior or Posterior errors before consuming an arbitrary result.
func (r *Result) IsNil() bool { return r == nil }

// Structural assertions avoid a direct dependency on the graph representation.
var (
	_ interface{ IsNil() bool } = (*Initial)(nil)
	_ interface{ IsNil() bool } = (*State)(nil)
	_ interface{ IsNil() bool } = (*Result)(nil)
)

// ready distinguishes admitted private storage from a nil or zero-value State.
//
// Complexity:
//   - O(1); only the package can populate these fields.
func (s *State) ready() bool { return s != nil && len(s.mean) != 0 }

// Snapshot creates a complete detached numeric checkpoint of the receiver.
// It copies the committed binary64 values without recomputing any statistic.
//
// Implementation:
//   - Stage 1: reject nil or uninitialized state.
//   - Stage 2: copy mean and covariance in storage order.
//   - Stage 3: return the index and owned arrays together.
//
// Behavior highlights:
//   - changing a snapshot cannot mutate the state or another snapshot.
//
// Inputs:
//   - admitted immutable State receiver.
//
// Returns:
//   - *Initial with independently mutable arrays; nil on failure.
//
// Errors:
//   - ErrNilState for nil or zero state.
//
// Determinism:
//   - bit-preserving copy of stored arrays.
//
// Complexity:
//   - O(d²) time and space.
//
// Notes:
//   - this does not authenticate the checkpoint or verify external model identity.
//
// AI-Hints:
//   - restore only after checking version, units, filter ID and source offset.
func (s *State) Snapshot() (*Initial, error) {
	if !s.ready() {
		return nil, ErrNilState
	}
	return &Initial{Index: s.index, Mean: slices.Clone(s.mean), Covariance: slices.Clone(s.covariance)}, nil
}

// Prior returns the immutable state after prediction and before observation correction.
// Both states refer to the new frame index, not the previous completed index.
// Implementation: verify that both private result states exist and return the prior.
//
// Behavior highlights:
//   - k=0 may share the same immutable pointer with Posterior.
//
// Inputs:
//   - initialized Result. Returns: immutable State or nil on error.
//
// Errors:
//   - ErrNilResult for a nil or uninitialized result.
//
// Determinism:
//   - fixed pointer projection. Complexity: O(1) time and space.
//
// Notes:
//   - call Snapshot for writable data.
//
// AI-Hints:
//   - Prior excludes this frame's Z; Posterior includes available Z.
func (r *Result) Prior() (*State, error) {
	if r == nil || !r.prior.ready() || !r.posterior.ready() {
		return nil, ErrNilResult
	}
	return r.prior, nil
}

// Posterior returns the immutable state after the optional observation correction.
// It is the only state normally committed by a sequential filtering consumer.
// Implementation: verify both private states and return the posterior pointer.
//
// Behavior highlights:
//   - prediction-only frames are successful posterior states.
//
// Inputs:
//   - initialized Result. Returns: immutable State or nil on error.
//
// Errors:
//   - ErrNilResult for a nil or uninitialized result.
//
// Determinism:
//   - fixed pointer projection. Complexity: O(1) time and space.
//
// Notes:
//   - call Snapshot to persist the numeric state outside the filter.
//
// AI-Hints:
//   - replace the committed pointer only after the entire Step succeeds.
func (r *Result) Posterior() (*State, error) {
	if r == nil || !r.prior.ready() || !r.posterior.ready() {
		return nil, ErrNilResult
	}
	return r.posterior, nil
}
