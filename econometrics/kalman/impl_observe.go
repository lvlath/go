// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman implements the available observation subspace.
// This file owns channel compression, innovation and conditional gain.
package kalman

import "errors"

// observations owns the compressed row-major H, R and Z and original channel IDs.
// Its arrays are local to a Step and are never retained in either State.
type observations struct {
	indices []int
	h, r, z grid
}

// compress removes missing channels from both axes of R, preserving input order.
// Full-frame finite and SPD checks have already completed before this function.
// Complexity: O(p+k*d+k²) time and O(k*d+k²+k) own space.
func compress(w *worker, f Frame, d int) (observations, error) {
	p := len(f.Z)
	k := 0
	for _, valid := range f.Valid {
		if valid {
			k++
		}
	}
	if k == 0 {
		return observations{}, nil
	}
	ids := make([]int, 0, k)
	for i, valid := range f.Valid {
		if valid {
			ids = append(ids, i)
		}
	}
	h, r, z := make([]float64, k*d), make([]float64, k*k), make([]float64, k)
	for a, i := range ids {
		z[a] = f.Z[i]
		for j := 0; j < d; j++ {
			if err := w.tick(1); err != nil {
				return observations{}, err
			}
			h[a*d+j] = f.H[i*d+j]
		}
		for b, j := range ids {
			if err := w.tick(1); err != nil {
				return observations{}, err
			}
			r[a*k+b] = f.R[i*p+j]
		}
	}
	return observations{indices: ids, h: gridOf(h, k, d), r: gridOf(r, k, k), z: gridOf(z, k, 1)}, nil
}

// observe computes innovations and updates only the admitted observed subspace.
// With no observed channel it publishes the prior as the posterior without a
// solve; all diagnostics remain their nil/zero values.
// Complexity: ordinary O(d²k+dk²+k³+d³) time including the Joseph update.
func observe(w *worker, prior *State, f Frame) (*Result, error) {
	if err := w.check(); err != nil {
		return nil, phaseError(phaseObserve, err)
	}
	d := len(prior.mean)
	o, err := compress(w, f, d)
	if err != nil {
		return nil, phaseError(phaseObserve, err)
	}
	k := len(o.indices)
	if k == 0 {
		return &Result{prior: prior, posterior: prior}, nil
	}
	// Stage 1: form innovation v and publish U as the required solver RHS boundary.
	v, err := publish(w, expression{first: product{left: o.h, right: gridOf(prior.mean, d, 1), negative: true}, add: o.z}, k, 1, false)
	if err != nil {
		return nil, phaseError(phaseObserve, errors.Join(ErrInnovation, err))
	}
	uv, err := publish(w, expression{first: product{left: gridOf(prior.covariance, d, d), right: o.h.transpose()}}, d, k, false)
	if err != nil {
		return nil, phaseError(phaseObserve, errors.Join(ErrInnovation, err))
	}
	u := gridOf(uv, d, k)
	// Stage 2: form only one triangle of S and solve all gain columns together.
	s, err := publish(w, expression{first: product{left: o.h, right: u}, add: o.r}, k, k, true)
	if err != nil {
		return nil, phaseError(phaseObserve, errors.Join(ErrInnovation, err))
	}
	gain, condition, err := solveGain(w, gridOf(s, k, k), u)
	if err != nil {
		return nil, err
	}
	// Stage 3: admit the Joseph posterior before assembling detached diagnostics.
	posterior, err := correct(w, prior, o, gridOf(gain, d, k), gridOf(v, k, 1))
	if err != nil {
		return nil, err
	}
	return &Result{prior: prior, posterior: posterior, Observed: o.indices, Innovation: v, InnovationCovariance: s, Gain: gain, Condition1: condition, Updated: true}, nil
}
