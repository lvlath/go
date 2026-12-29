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
//   - ErrNilContext, ctx.Err(), ErrBadShape, ErrResource, ErrNaNInf,
//
// ErrCovariance and preserved matrix causes (including ErrNumeric for range failures).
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
	if err := validateContext(ctx); err != nil {
		return nil, phaseError(phaseStart, err)
	}
	w := worker{ctx: ctx}
	if err := validateInitial(&w, initial); err != nil {
		return nil, phaseError(phaseStart, err)
	}
	if err := checkSPD(&w, gridOf(initial.Covariance, len(initial.Mean), len(initial.Mean)), phaseInitial); err != nil {
		return nil, err
	}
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
//   - ErrNilContext, ctx.Err(), ErrNilState, ErrSequence, ErrBadShape, ErrResource,
//
// ErrNaNInf, ErrCovariance, ErrInnovation, ErrCondition, ErrNumeric; matrix causes survive.
//
// Determinism:
//   - row-major products, increasing inner indices, mirrored lower triangles.
//
// Complexity:
//   - ordinary O(d³+p³+d²k+dk²+k³) time and O(d²+p²+dk) space;
//
// exceptional rational recomputation uses separately bounded caches and wider arithmetic.
//
// Notes:
//   - concurrent read-only use of previous is supported; mutating frame arrays during
//
// the call is unsupported. No partial result is published on cancellation or error.
//
// AI-Hints:
//   - never suppress full R validation for missing data or replace Joseph with
//
// a subtractive covariance update. Never use a future BTC return to update today's beta.
func Step(ctx context.Context, previous *State, frame Frame) (*Result, error) {
	if err := validateContext(ctx); err != nil {
		return nil, phaseError(phaseFrame, err)
	}
	w := worker{ctx: ctx}
	if err := validateFrame(&w, previous, frame); err != nil {
		return nil, phaseError(phaseFrame, err)
	}
	p := len(frame.Z)
	if err := checkSPD(&w, gridOf(frame.R, p, p), phaseNoise); err != nil {
		return nil, err
	}
	prior, err := predict(&w, previous, frame)
	if err != nil {
		return nil, err
	}
	result, err := observe(&w, prior, frame)
	if err != nil {
		return nil, err
	}
	if err := w.check(); err != nil {
		return nil, phaseError(phasePublish, err)
	}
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
