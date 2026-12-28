// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs performs oriented strong Wolfe bracket and bisection zoom.
// This file owns the trial state machine, its shared budget and endpoint caches.
package lbfgs

import (
	"context"
	"math"
)

// sample records an evaluated step and all scalar data required for acceptance.
// Its gradient is a private borrowed buffer; the corresponding point is
// reproducible from the immutable search origin and direction.
// AI-Hints: transferring an endpoint must also transfer its own value and norm.
type sample struct {
	a    float64   // Positive candidate step, or zero for the committed origin.
	f    float64   // Objective at the candidate's rounded coordinates.
	norm float64   // Validated infinity norm of exactly the cached gradient.
	g    []float64 // Borrowed trial or endpoint gradient storage.
}

// search holds one step's immutable origin, direction and mutable probe storage.
// The global evaluation count belongs to the enclosing solve. The local trials
// count starts at zero and is shared by both bracket and zoom.
// Storage: existing d-vectors only, no allocation proportional to MaxTrials.
type search struct {
	ctx         context.Context // Cooperative cancellation for this solve.
	fn          Objective       // Fixed caller-supplied function and gradient.
	plan        Plan            // Already validated explicit budgets and thresholds.
	x           []float64       // Committed origin, unchanged throughout this search.
	p           []float64       // Fixed descent direction, independent of trial buffers.
	trialX      []float64       // Current candidate coordinates, overwritten on every probe.
	trialG      []float64       // Current candidate gradient, poisoned for a fresh callback.
	cacheLo     []float64       // First reusable endpoint gradient slot.
	cacheHi     []float64       // Second reusable endpoint gradient slot.
	f0          float64         // Objective at the committed origin.
	d0          float64         // Finite strictly negative origin directional derivative.
	evaluations *int            // Shared callback count, including initial evaluation.
	trials      int             // Candidate count for this step, including cache reuse.
}

// probe constructs the rounded trial and evaluates it at most once.
// Both phases pass through the same admission gate and reuse saved endpoints.
//
// Implementation:
//   - Stage 1: poll cancellation; check global evaluation budget before local trial budget.
//   - Stage 2: construct x+a*p and detect equality with origin and cached endpoints.
//   - Stage 3: reuse a matching endpoint or invoke the objective once with a poisoned gradient.
//
// Behavior highlights:
//   - Each admitted candidate spends one trial, even if rounding permits cache reuse.
//   - Only an actual callback spends an evaluation; both budget gates apply before a candidate.
//   - A rounded point identical to the origin is a line-search failure, never an evaluation.
//
// Inputs:
//   - a: positive bounded step; lo,hi: optional evaluated endpoints, in their algorithmic roles.
//
// Returns:
//   - sample: trial value, norm and gradient backed by trialG, valid until the next probe.
//
// Errors:
//   - ErrEvaluations, ErrLineSearch, ErrNumeric, ErrObjective, ErrNaNInf or observed cancellation.
//
// Determinism:
//   - Coordinates are visited in increasing order; the first matching endpoint is reused.
//
// Complexity:
//   - O(d) ordinary work plus at most one Objective call; O(1) extra vector storage.
//
// Notes:
//   - For fixed finite x and p, each rounded coordinate is monotone in a. Within a
//     narrowing bracket, a duplicate of any earlier sampled point must match a boundary
//     coordinate vector. No per-trial vector log or sorting is required.
//
// AI-Hints:
//   - Compare full rounded coordinates, not only step values. Never call Objective again
//     merely to obtain the gradient of an already evaluated endpoint.
func (s *search) probe(a float64, lo, hi *sample) (sample, error) {
	// Stage 1: one gate for bracket and zoom, with global-budget precedence.
	if err := s.ctx.Err(); err != nil {
		return sample{}, err
	}
	if *s.evaluations >= s.plan.MaxEvaluations {
		return sample{}, ErrEvaluations
	}
	if s.trials >= s.plan.MaxTrials {
		return sample{}, ErrLineSearch
	}
	s.trials++

	// Stage 2: establish coordinate representability and equality in a single scan.
	changed := false
	sameLo, sameHi := lo != nil, hi != nil
	for i, x := range s.x {
		if err := poll(s.ctx, i); err != nil {
			return sample{}, err
		}
		// Use the same arithmetic for the candidate and any reconstructed endpoint.
		v, err := affine(x, a, s.p[i])
		if err != nil {
			return sample{}, err
		}
		s.trialX[i] = v
		changed = changed || v != x
		// Once a coordinate differs, later coordinates cannot restore vector equality.
		if sameLo {
			u, e := affine(x, lo.a, s.p[i])
			if e != nil {
				return sample{}, e
			}
			sameLo = v == u
		}
		if sameHi {
			u, e := affine(x, hi.a, s.p[i])
			if e != nil {
				return sample{}, e
			}
			sameHi = v == u
		}
	}
	// No distinct finite coordinate means a representational plateau at the origin.
	if !changed {
		return sample{}, ErrLineSearch
	}

	// Stage 3: preserve cached values and transfer their full gradient to trial storage.
	var cached *sample
	if sameLo {
		cached = lo
	} else if sameHi {
		cached = hi
	}
	if cached != nil {
		if err := copyVector(s.ctx, s.trialG, cached.g); err != nil {
			return sample{}, err
		}
		// Use the new step parameter for Armijo; the rounded point's data are unchanged.
		return sample{a: a, f: cached.f, norm: cached.norm, g: s.trialG}, nil
	}
	// A genuinely new candidate invokes the callback exactly once.
	f, norm, err := evaluate(s.ctx, s.fn, s.trialX, s.trialG, s.evaluations)
	if err != nil {
		return sample{}, err
	}
	return sample{a: a, f: f, norm: norm, g: s.trialG}, nil
}

// sufficient evaluates the inclusive Armijo inequality using the actual callback value.
// It runs before the curvature test so a failed decrease never admits a trial.
// Inputs: evaluated candidate and immutable origin value/derivative.
// Returns: inclusive decrease predicate; ignore it when err is non-nil.
// Errors: ErrNumeric if the final Armijo bound is not representable.
// Determinism: the bound uses the prescribed factor order, then one comparison.
// Complexity: O(1) ordinary scalar work; range fallback is bounded rational work.
// AI-Hints: compare the actual callback value, not a quadratic prediction.
func (s *search) sufficient(t sample) (bool, error) {
	b, err := armijoBound(s.f0, s.plan.C1, t.a, s.d0)
	// The caller must inspect err before consuming the boolean.
	return t.f <= b, err
}

// curvature evaluates the inclusive strong Wolfe directional-derivative condition.
// Strict dot reduction prevents a nonzero exact derivative from masquerading as zero.
// Inputs: validated trial gradient and immutable search direction.
// Returns: trial derivative and inclusive condition flag; neither is usable on error.
// Errors: ErrNumeric or observed cancellation from the strict reduction.
// Determinism: coordinate-order dot, then comparison against the rounded threshold.
// Complexity: O(d) ordinary time and O(1) scratch, plus exact fallback if needed.
// AI-Hints: do not replace the absolute trial derivative by the gradient norm;
// the Wolfe condition is directional, not the solver stopping criterion.
func (s *search) curvature(t sample) (float64, bool, error) {
	d, err := dot(s.ctx, t.g, s.p, true)
	// A positive threshold may round to zero; this is a comparison, not a divisor.
	threshold := float64(-s.plan.C2 * s.d0)
	return d, math.Abs(d) <= threshold, err
}

// save copies an evaluated gradient into a preallocated endpoint slot.
// Its scalar value, norm and step remain attached to that exact gradient.
// Inputs: t.g and dst are disjoint admitted vectors of the same dimension.
// Returns: a sample borrowing dst; the original trial buffer may then be overwritten.
// Errors: observed ctx.Err(); partially written scratch is never published.
// Determinism: copy in coordinate order; attach scalars only after a successful copy.
// Complexity: O(d) time, O(1) extra space; no new backing array.
func (s *search) save(t sample, dst []float64) (sample, error) {
	if err := copyVector(s.ctx, dst, t.g); err != nil {
		return sample{}, err
	}
	return sample{a: t.a, f: t.f, norm: t.norm, g: dst}, nil
}

// bracket expands from a unit step until Wolfe acceptance or an oriented interval.
// The previous evaluated point is retained so the transition to zoom needs no callback.
//
// Implementation:
//   - Stage 1: save the committed origin; start at a=1.
//   - Stage 2: probe; check decrease/previous value, then strong curvature.
//   - Stage 3: accept, enter zoom with correct roles, or double up to MaxStep.
//
// Inputs: the committed gradient and its already validated infinity norm.
// Returns: the accepted trial backed by trialX/trialG; otherwise an error.
// Errors: probe errors, numerical range errors, or ErrLineSearch at the step cap.
// Determinism: doubling in increasing order until a bracket or accepted step exists.
// Complexity: O(trials*d) ordinary work plus callback cost; O(1) extra vector storage.
// AI-Hints: a positive derivative requires lo=current and hi=previous, not sorted endpoints.
func (s *search) bracket(g []float64, norm float64) (sample, error) {
	// Stage 1: the origin is already evaluated; save its gradient without a callback.
	previous, err := s.save(sample{a: 0, f: s.f0, norm: norm, g: g}, s.cacheLo)
	if err != nil {
		return sample{}, err
	}
	for a := 1.0; ; {
		// Stage 2: all candidates share the global and per-step budget gate.
		t, err := s.probe(a, &previous, nil)
		if err != nil {
			return sample{}, err
		}
		ok, err := s.sufficient(t)
		if err != nil {
			return sample{}, err
		}
		// Failed Armijo or a nondecreasing value after the first trial brackets a minimum.
		if !ok || (previous.a != 0 && t.f >= previous.f) {
			other, e := s.save(t, s.cacheHi)
			if e != nil {
				return sample{}, e
			}
			return s.zoom(previous, other)
		}
		// Only a candidate admitted by decrease can pass the strong curvature test.
		d, wolfe, err := s.curvature(t)
		if err != nil {
			return sample{}, err
		}
		if wolfe {
			return t, nil
		}
		// Stage 3: a nonnegative derivative brackets with reversed endpoint roles.
		if d >= 0 {
			other, e := s.save(t, s.cacheHi)
			if e != nil {
				return sample{}, e
			}
			return s.zoom(other, previous)
		}
		// Still descending too steeply: expand, without exceeding the explicit cap.
		next := math.Min(2*a, s.plan.MaxStep)
		if next == a {
			return sample{}, ErrLineSearch
		}
		// Retain the entire last evaluation as the next previous endpoint.
		previous, err = s.save(t, s.cacheLo)
		if err != nil {
			return sample{}, err
		}
		a = next
	}
}

// zoom bisects an oriented pair of cached endpoints until both Wolfe tests pass.
// Only endpoint roles, never their numerical ordering, govern the transitions.
//
// Implementation:
//   - Stage 1: construct a representable interior midpoint.
//   - Stage 2: probe with shared budgets and test decrease relative to origin and lo.
//   - Stage 3: accept on curvature or replace endpoints in the required role order.
//
// Inputs: distinct evaluated lo/hi parameters with separate gradient cache slots.
// Returns: accepted sample in trial storage or error; no intermediate publication.
// Errors: probe/arithmetical errors or ErrLineSearch when midpoint cannot advance.
// Determinism: oriented bisection with inclusive Wolfe tests and >= lo value comparison.
// Complexity: O(trials*d) ordinary time plus callback work, O(1) extra vector storage.
// AI-Hints: do not sort lo and hi. Compare derivative/span signs without multiplication;
// preserve old lo as hi before writing new lo when their signs agree.
func (s *search) zoom(lo, hi sample) (sample, error) {
	for {
		// Stage 1: midpoint formula retains orientation and avoids a sum of endpoints.
		a := float64(lo.a + float64((hi.a-lo.a)/2))
		if a == lo.a || a == hi.a {
			return sample{}, ErrLineSearch // No representable interior step remains.
		}
		// Stage 2: reuse stored coordinates when rounding identifies an endpoint.
		t, err := s.probe(a, &lo, &hi)
		if err != nil {
			return sample{}, err
		}
		ok, err := s.sufficient(t)
		if err != nil {
			return sample{}, err
		}
		// A failed decrease or no improvement over lo replaces only hi.
		if !ok || t.f >= lo.f {
			hi, err = s.save(t, hi.g)
			if err != nil {
				return sample{}, err
			}
			continue
		}
		// Stage 3: acceptance requires the second Wolfe inequality as well.
		d, wolfe, err := s.curvature(t)
		if err != nil {
			return sample{}, err
		}
		if wolfe {
			return t, nil
		}
		// If signs agree, retain old lo as hi, and reuse the old hi storage
		// for the replacement lo. This is a role swap, not numerical sorting.
		// Avoid d*(hi.a-lo.a): that multiplication may overflow or underflow.
		if d == 0 || (d > 0) == (hi.a > lo.a) {
			lo, hi = hi, lo
		}
		// After any swap, lo.g is the free cache slot; hi still owns its gradient.
		lo, err = s.save(t, lo.g)
		if err != nil {
			return sample{}, err
		}
	}
}
