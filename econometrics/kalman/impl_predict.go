// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman implements the causal prediction stage.
// This file computes and admits the new prior before any observation update.
package kalman

// predict computes x^-=F*x+Shift and P^-=(F*P)*Fᵀ+G*Gᵀ.
// The private FP may carry range hazards until the published P^- boundary.
// Full SPD admission occurs even when every observation channel is missing.
// Complexity: ordinary O(d³) time and O(d²) own float64 space.
// Implementation:
//   - Stage 1: publish the predicted mean including the explicit deterministic shift.
//   - Stage 2: retain FP provenance and publish (FP)F^T+GG^T by one mirrored triangle.
//   - Stage 3: admit the completed covariance before creating the next indexed state.
//
// Inputs: previous is an admitted immutable posterior; f passed full frame admission.
// Returns: independent prior at f.Index, or nil on a range, covariance or context failure.
// Determinism: ascending state rows and columns, with ascending inner dot indices.
// AI-Hints: G may be singular; only the completed P^- must pass SPD admission.
func predict(w *worker, previous *State, f Frame) (*State, error) {
	d := len(previous.mean)
	transition := gridOf(f.F, d, d)
	noise := gridOf(f.NoiseFactor, d, d)
	// Stage 1: compute the predicted mean in the original state units.
	x, err := publish(w, expression{first: product{left: transition, right: gridOf(previous.mean, d, 1)}, add: gridOf(f.Shift, d, 1)}, d, 1, false)
	if err != nil {
		return nil, phaseError(phasePredict, err)
	}
	// Stage 2: evaluate FP once; defer any hazardous cell to exact publication.
	fp, err := materialize(w, expression{first: product{left: transition, right: gridOf(previous.covariance, d, d)}}, d, d)
	if err != nil {
		return nil, phaseError(phasePredict, err)
	}
	covariance, err := publish(w, expression{first: product{left: fp, right: transition.transpose()}, second: product{left: noise, right: noise.transpose()}}, d, d, true)
	if err != nil {
		return nil, phaseError(phasePredict, err)
	}
	// Stage 3: reject numerical rank loss rather than silently changing G or P.
	if err = checkSPD(w, gridOf(covariance, d, d), phasePrior); err != nil {
		return nil, err
	}
	return &State{index: f.Index, mean: x, covariance: covariance}, nil
}
