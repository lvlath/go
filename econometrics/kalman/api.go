// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman provides the canonical causal filtering facades.
// This file owns admission, phase ordering and atomic result publication.
package kalman

import (
	"context"
	"slices"
)

// Start validates and copies a completed posterior into an immutable State.
// It initializes the recurrence without performing a transition or reading observations.
//
// Implementation:
//   - Stage 1: validate context, dimensions, resource limits and finite payloads.
//   - Stage 2: admit the original full covariance using zero-tolerance matrix Cholesky.
//   - Stage 3: detach both arrays, check cancellation and publish the state.
//
// Behavior highlights:
//   - any int64 index is admitted, including -1 and MaxInt64.
//
// Inputs:
//   - ctx is non-nil; initial is borrowed read-only, with a full SPD covariance.
//
// Returns:
//   - independently owned immutable State; nil on every failure.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrBadShape, ErrResource, ErrNaNInf: input admission.
//   - ErrCovariance and preserved matrix causes: covariance admission; ErrNumeric for range failures.
//
// Determinism:
//   - field order, ascending row-major matrix admission and exact slice copy.
//
// Complexity:
//   - O(d³) time, O(d²) space including matrix factorization.
//
// Notes:
//   - Start does not infer model identity or reconstruct missing state from history.
//
// AI-Hints:
//   - check external checkpoint identity before calling Start on a restored Initial.
func Start(ctx context.Context, initial Initial) (*State, error) {
	// Reject a missing or cancelled context before reading the supplied slices.
	if err := validateContext(ctx); err != nil {
		return nil, phaseError(phaseStart, err)
	}
	w := worker{ctx: ctx}
	// Admit every dimension and source value before any matrix work.
	if err := validateInitial(&w, initial); err != nil {
		return nil, phaseError(phaseStart, err)
	}
	// Factorize the original full covariance; never repair a failed pivot.
	if err := checkSPD(&w, gridOf(initial.Covariance, len(initial.Mean), len(initial.Mean)), phaseInitial); err != nil {
		return nil, err
	}
	// Detach all state storage, then make cancellation the final publication gate.
	state := &State{index: initial.Index, mean: slices.Clone(initial.Mean), covariance: slices.Clone(initial.Covariance)}
	if err := w.check(); err != nil {
		return nil, phaseError(phasePublish, err)
	}
	return state, nil
}

// Step performs exactly one contiguous causal transition and optional correction.
// It admits the complete frame even when every observation channel is unavailable.
//
// Implementation:
//   - Stage 1: validate context, previous state, index, all lengths, finite inputs and full R.
//   - Stage 2: predict and admit P^-; compress available channels and solve S*Kᵀ=Uᵀ once.
//   - Stage 3: apply the Joseph update, admit P^+, check cancellation and publish atomically.
//
// Behavior highlights:
//   - Missing channels are removed, not zero-filled; k=0 is a prediction-only success.
//   - Condition1 above MaxCondition1 rejects before mean or covariance correction.
//   - No inverse, jitter, implicit time scaling, rank repair or history retention.
//
// Inputs:
//   - ctx active; previous admitted; frame contiguous, finite, row-major and read-only.
//
// Returns:
//   - detached diagnostics and immutable states at frame.Index, nil on failure.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrNilState, ErrSequence, ErrBadShape, ErrResource, ErrNaNInf: admission.
//   - ErrCovariance, ErrInnovation, ErrCondition, ErrNumeric: numerical stages; matrix causes survive.
//
// Determinism:
//   - row-major products, increasing inner indices, mirrored lower triangles.
//
// Complexity:
//   - Ordinary time O(d³+p³+d²k+dk²+k³), space O(d²+p²+dk).
//     Exceptional rational recomputation uses separately bounded caches and wider arithmetic.
//
// Notes:
//   - Concurrent read-only use of previous is supported; mutating frame arrays during
//     the call is unsupported. No partial result is published on cancellation or error.
//
// AI-Hints:
//   - Never suppress full R validation for missing data or replace Joseph with
//     a subtractive covariance update. Never use a future BTC return to update today's beta.
func Step(ctx context.Context, previous *State, frame Frame) (*Result, error) {
	// Admission order is observable through errors.Is; do not reorder these checks.
	if err := validateContext(ctx); err != nil {
		return nil, phaseError(phaseFrame, err)
	}
	w := worker{ctx: ctx}
	if err := validateFrame(&w, previous, frame); err != nil {
		return nil, phaseError(phaseFrame, err)
	}
	// Full R remains an admission requirement even if Valid contains no true flags.
	p := len(frame.Z)
	if err := checkSPD(&w, gridOf(frame.R, p, p), phaseNoise); err != nil {
		return nil, err
	}
	// The prior precedes the current observation; it cannot contain a correction.
	prior, err := predict(&w, previous, frame)
	if err != nil {
		return nil, err
	}
	// Only the admitted observed subspace may influence the posterior.
	result, err := observe(&w, prior, frame)
	if err != nil {
		return nil, err
	}
	if err := w.check(); err != nil {
		return nil, phaseError(phasePublish, err)
	}
	// Commit neither a partially corrected state nor incomplete diagnostics.
	return result, nil
}

// Advance returns only the next posterior from the canonical Step operation.
// It is useful for consumers that do not retain innovation diagnostics or the prior.
//
// Implementation:
//   - Stage 1: invoke Step with exactly the supplied context, previous and frame.
//   - Stage 2: propagate every failure without publishing a state.
//   - Stage 3: project the successful posterior; discard other result fields.
//
// Behavior highlights:
//   - no alternative numerical path, defaults or validation bypass.
//
// Inputs:
//   - identical to Step, including complete R and explicit availability mask.
//
// Returns:
//   - immutable posterior, or nil on error.
//
// Errors:
//   - identical categories and precedence to Step.
//
// Determinism:
//   - identical to Step. Complexity: identical to Step, including diagnostics.
//
// Notes:
//   - this reduces caller boilerplate, not computation or temporary allocation.
//
// AI-Hints:
//   - use Step instead when residuals, condition estimates or priors are needed.
func Advance(ctx context.Context, previous *State, frame Frame) (*State, error) {
	result, err := Step(ctx, previous, frame)
	if err != nil {
		return nil, err
	}
	return result.posterior, nil
}

// StartScalar admits a one-dimensional posterior with explicitly supplied variance.
// It is a convenience boundary for a varying regression coefficient or one physical quantity.
//
// Implementation:
//   - Stage 1: represent the mean and variance as one-element slices.
//   - Stage 2: delegate the entire admission and ownership policy to Start.
//   - Stage 3: return the same immutable state and error.
//
// Behavior highlights:
//   - No implicit variance, square root, process model or observation is introduced.
//
// Inputs:
//   - ctx: active context; index: completed model step, not a timestamp.
//   - mean: finite physical state value; variance: finite, strictly positive squared state units.
//
// Returns:
//   - *State: an admitted scalar posterior, or nil on failure.
//
// Errors:
//   - Same admission, covariance, range and cancellation classes as Start.
//
// Determinism:
//   - Identical to Start with one state coordinate, including signed-zero copying.
//
// Complexity:
//   - Time O(1), Space O(1), including the one-dimensional Cholesky admission.
//
// Notes:
//   - This facade has no separate scalar solver or relaxed covariance test.
//
// AI-Hints:
//   - Supply variance, not standard deviation; use Start for multidimensional states.
func StartScalar(ctx context.Context, index int64, mean, variance float64) (*State, error) {
	return Start(ctx, Initial{Index: index, Mean: []float64{mean}, Covariance: []float64{variance}})
}

// StepScalar performs the canonical transition for one state and one scheduled channel.
// It removes slice-construction boilerplate without introducing scalar-specific arithmetic.
//
// Implementation:
//   - Stage 1: adapt every ScalarFrame field to its one-element Frame representation.
//   - Stage 2: delegate to Step, including full R admission and Joseph correction.
//   - Stage 3: return the canonical Result, or propagate the original error.
//
// Behavior highlights:
//   - Valid=false still performs prediction and admits R and every numeric field.
//   - An incompatible multidimensional previous state fails ordinary shape admission.
//
// Inputs:
//   - ctx: active context; previous: immutable scalar State from Start or a successful step.
//   - frame: explicit scalar F, Shift, G, H, R, Z, availability and contiguous index.
//
// Returns:
//   - *Result: the same prior, posterior and diagnostics as the matching Step call.
//
// Errors:
//   - Same categories and precedence as Step; no extra validation or defaulting.
//
// Determinism:
//   - Bitwise-equivalent to the corresponding one-dimensional Frame on the same runtime.
//
// Complexity:
//   - Time O(1), Space O(1) for the fixed scalar model, including bounded exact replay.
//
// Notes:
//   - This is not a fast scalar kernel; all matrix factorization and range checks remain.
//
// AI-Hints:
//   - NoiseFactor is G (Q=G²); R is measurement variance, not a standard deviation.
//   - Use Step for multiple correlated channels; do not assimilate them separately.
func StepScalar(ctx context.Context, previous *State, frame ScalarFrame) (*Result, error) {
	return Step(ctx, previous, Frame{
		Index: frame.Index, F: []float64{frame.F}, Shift: []float64{frame.Shift},
		NoiseFactor: []float64{frame.NoiseFactor}, H: []float64{frame.H},
		R: []float64{frame.R}, Z: []float64{frame.Z}, Valid: []bool{frame.Valid},
	})
}
