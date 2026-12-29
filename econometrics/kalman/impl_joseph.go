// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman implements the Joseph-form covariance correction.
// This file preserves fixed grouping, symmetry and final SPD admission.
package kalman

// correct computes the corrected mean and full Joseph covariance using the
// already admitted gain. Private A, AP and KR retain their expression provenance
// so a range hazard can be replayed to the posterior covariance boundary.
// Complexity: ordinary O(d³+d²k+dk²) time, O(d²+dk) own workspace.
// Implementation:
//   - Stage 1: publish x^+=x^-+Kv in physical state units.
//   - Stage 2: materialize A, AP and KR with their private expression provenance.
//   - Stage 3: publish both covariance terms with fixed grouping and mirrored symmetry.
//   - Stage 4: use MATRIX to admit the completed P^+, then return the new state.
//
// Inputs: prior, observed H/R and finite published gain/innovation, all read-only.
// Returns: detached immutable posterior at the prior index, or nil on failure.
// Errors: ErrNumeric for unrepresentable outputs; ErrCovariance for failed P^+ admission;
// context and dependency causes survive the phase wrapper.
// Determinism: increasing inner indices and lower-triangle row-major publication.
// AI-Hints: do not replace either Joseph term with a subtractive covariance formula.
func correct(w *worker, prior *State, o observations, gain, v grid) (*State, error) {
	d := len(prior.mean)
	k := len(o.indices)
	// Stage 1: apply the innovation in the physical state coordinate system.
	x, err := publish(w, expression{first: product{left: gain, right: v}, add: gridOf(prior.mean, d, 1)}, d, 1, false)
	if err != nil {
		return nil, phaseError(phaseCorrect, err)
	}
	// Stage 2: preserve A=I-KH, AP and KR as independent intermediates.
	a, err := materialize(w, expression{first: product{left: gain, right: o.h, negative: true}, identity: true}, d, d)
	if err != nil {
		return nil, phaseError(phaseCorrect, err)
	}
	ap, err := materialize(w, expression{first: product{left: a, right: gridOf(prior.covariance, d, d)}}, d, d)
	if err != nil {
		return nil, phaseError(phaseCorrect, err)
	}
	kr, err := materialize(w, expression{first: product{left: gain, right: o.r}}, d, k)
	if err != nil {
		return nil, phaseError(phaseCorrect, err)
	}
	// Stage 3: evaluate both quadratic terms with fixed grouping and one triangle.
	covariance, err := publish(w, expression{first: product{left: ap, right: a.transpose()}, second: product{left: kr, right: gain.transpose()}}, d, d, true)
	if err != nil {
		return nil, phaseError(phaseCorrect, err)
	}
	// Stage 4: reject rank loss after rounding before exposing a new state.
	if err = checkSPD(w, gridOf(covariance, d, d), phasePosterior); err != nil {
		return nil, err
	}
	return &State{index: prior.index, mean: x, covariance: covariance}, nil
}
