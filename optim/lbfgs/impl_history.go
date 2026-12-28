// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs owns the bounded curvature ring and two-loop recursion.
// This file owns logical pair ordering, inverse scaling and direction construction.
package lbfgs

import "context"

// history stores correction pairs in fixed physical slots and exposes logical order.
// The cached gamma belongs to the newest retained pair, including after skips.
// Storage: two flat m-by-d arrays, two length-m scalar arrays and O(1) metadata.
// Ownership: private to one solve; no continuation or cross-run state is retained.
// AI-Hints: alpha must use the same physical slot in both passes, even after eviction.
type history struct {
	d     int       // Dimension of every correction vector.
	m     int       // Ring capacity; always positive after plan admission.
	head  int       // Physical index of the oldest retained pair.
	count int       // Number of occupied slots, bounded by m.
	s     []float64 // Actual accepted displacements, packed by physical slot.
	y     []float64 // Gradient differences in the same physical layout as s.
	rho   []float64 // Positive reciprocal curvature per occupied slot.
	alpha []float64 // First-pass coefficient scratch, indexed by physical slot.
	gamma float64   // Positive initial inverse scale of the newest retained pair.
}

// newHistory allocates exactly the admitted ring payload once per nonstationary solve.
// The empty ring represents the identity inverse approximation, with gamma=1.
//
// Implementation:
//   - Stage 1: allocate two flat d*m vectors and two length-m scalar arrays.
//   - Stage 2: initialize count/head to zero and the inverse scale to one.
//
// Inputs:
//   - d,m: dimension and capacity admitted by validate, including native-int offsets.
//
// Returns:
//   - Empty private history owning four independent backing arrays.
//
// Determinism:
//   - Physical slots start zeroed; no pair is occupied until a successful insertion.
//
// Complexity:
//   - Time O(md), Space O(md), including zero initialization.
//
// Notes:
//   - No allocation is performed for an initially stationary point.
//   - Allocation failure outside the admitted mathematical domain is a runtime concern.
//
// AI-Hints:
//   - Do not allocate an additional d-by-d matrix or grow the arrays in insert.
func newHistory(d, m int) history {
	// Allocate fixed capacity; no pair insertion may grow these backing arrays.
	return history{
		d: d, m: m,
		s: make([]float64, d*m), y: make([]float64, d*m),
		rho: make([]float64, m), alpha: make([]float64, m),
		gamma: 1,
	}
}

// slot translates a logical oldest-first position to its physical pair slot.
// At count==m, slot(count) is the oldest occupied slot, ready for eviction.
//
// Implementation:
//   - Add the oldest physical slot to the logical index and reduce modulo capacity.
//
// Inputs:
//   - i in [0,count], with an admitted positive capacity and valid head.
//
// Returns:
//   - Physical index in [0,m); i<count addresses an occupied slot.
//
// Determinism:
//   - The head remains unchanged until a full-ring insertion succeeds.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - Never increment head when a nonpositive-curvature pair is skipped.
//   - Index alpha by the returned physical slot, not by i.
func (h *history) slot(i int) int {
	return (h.head + i) % h.m
}

// pair returns the two internal d-coordinate views for one physical slot.
// These views are borrowed by the recursion or insertion; they never escape the solve.
//
// Implementation:
//   - Compute the row-major slot offset and select exactly d coordinates from each ring.
//
// Inputs:
//   - slot: admitted physical index in [0,m); occupancy is managed by the caller.
//
// Returns:
//   - Two length-d views into disjoint S and Y backing arrays.
//
// Complexity:
//   - Time O(1), Space O(1); no copy or allocation.
//
// Notes:
//   - Views alias private ring storage; callers may write only during insertion.
//   - Never append to a view: adjacent slots occupy the same backing array.
func (h *history) pair(slot int) ([]float64, []float64) {
	// Validation proves the flat-array offsets and endpoints fit int.
	off := slot * h.d
	return h.s[off : off+h.d], h.y[off : off+h.d]
}

// direction overwrites p with the negative limited-memory inverse-Hessian action.
// The two-loop recurrence avoids constructing or storing a dense d-by-d matrix.
//
// Implementation:
//   - Stage 1: copy g to q in p and traverse corrections newest to oldest.
//   - Stage 2: scale q by gamma of the newest retained pair (identity if empty).
//   - Stage 3: traverse oldest to newest using matching alpha, then negate.
//
// Behavior highlights:
//   - Logical ring order is independent of physical wrap; no new vector is allocated.
//
// Inputs:
//   - ctx: active context; g: finite committed gradient; p: independent writable scratch.
//
// Returns:
//   - nil after filling p, or an error; no public artifact is emitted here.
//
// Errors:
//   - ErrNumeric for unrepresentable recursion arithmetic; ctx.Err() on cancellation.
//
// Determinism:
//   - First pass descending logical age index, second pass ascending; each dot scans coordinates upward.
//
// Complexity:
//   - Time O((count+1)*d), Space O(1) extra on the ordinary path, excluding rational fallback.
//
// Notes:
//   - The caller separately checks the final directional derivative; no automatic reset is permitted.
//
// AI-Hints:
//   - Never iterate raw physical slots as though slot zero were always the oldest.
//   - Reusing p as q and r is safe only because g remains in independent committed storage.
func (h *history) direction(ctx context.Context, g, p []float64) error {
	// Stage 1: initialize q=g without modifying the accepted gradient.
	if err := copyVector(ctx, p, g); err != nil {
		return err
	}
	// First pass: newest to oldest. Alpha is addressed by physical slot.
	for j := h.count - 1; j >= 0; j-- {
		k := h.slot(j)
		s, y := h.pair(k)
		// alpha_j = rho_j * s_j^T q, using the shared compensated reduction.
		v, err := dot(ctx, s, p, false)
		if err != nil {
			return err
		}
		h.alpha[k], err = checkedProduct(h.rho[k], v)
		if err != nil {
			return err
		}
		// q <- q - alpha_j*y_j; update checks each coordinate's representability.
		if err = update(ctx, p, -h.alpha[k], y); err != nil {
			return err
		}
	}
	// Stage 2: r <- gamma*q. With no accepted correction gamma remains one.
	for i, v := range p {
		if err := poll(ctx, i); err != nil {
			return err
		}
		a, err := checkedProduct(h.gamma, v)
		if err != nil {
			return err
		}
		p[i] = a
	}
	// Stage 3: oldest to newest, the exact opposite traversal of Stage 1.
	for j := 0; j < h.count; j++ {
		k := h.slot(j)
		s, y := h.pair(k)
		// beta_j = rho_j * y_j^T r.
		v, err := dot(ctx, y, p, false)
		if err != nil {
			return err
		}
		beta, err := checkedProduct(h.rho[k], v)
		if err != nil {
			return err
		}
		// Recover the corresponding first-pass alpha, not the preceding slot's coefficient.
		delta, err := checkedDifference(h.alpha[k], beta)
		if err != nil {
			return err
		}
		// r <- r + s_j*(alpha_j-beta_j).
		if err = update(ctx, p, delta, s); err != nil {
			return err
		}
	}
	// Convert the inverse-Hessian action to a candidate descent direction.
	for i := range p {
		if err := poll(ctx, i); err != nil {
			return err
		}
		p[i] = -p[i] // Negation of a finite binary64 value is always representable.
	}
	return nil
}

// update applies dst <- dst+a*src using the common checked affine arithmetic.
// It reuses private scratch and stops at the first cancellation or numeric failure.
//
// Implementation:
//   - Stage 1: poll at coordinate block boundaries.
//   - Stage 2: evaluate the complete checked affine expression for each coordinate.
//   - Stage 3: store only the finite computed coordinate in private scratch.
//
// Inputs:
//   - ctx: active context; dst,src: admitted disjoint equal-length vectors; a: finite scale.
//
// Returns:
//   - nil after filling dst; discard private partially updated storage on any error.
//
// Errors:
//   - ErrNumeric or ctx.Err().
//
// Determinism:
//   - Increasing index; each affine expression is evaluated independently.
//
// Complexity:
//   - Ordinary Time O(d), Space O(1) extra, plus any scalar range fallback.
//
// AI-Hints:
//   - Keep the addend with its product in affine; rejecting a wide product alone
//     can discard a representable final coordinate.
func update(ctx context.Context, dst []float64, a float64, src []float64) error {
	for i, v := range src {
		if err := poll(ctx, i); err != nil {
			return err
		}
		// Keep the entire affine expression available to the wide-range fallback.
		next, err := affine(dst[i], a, v)
		if err != nil {
			return err
		}
		dst[i] = next
	}
	return nil
}

// insert validates rounded curvature and scale before changing the ring.
// A skipped pair neither evicts an older one nor changes gamma or head.
//
// Implementation:
//   - Stage 1: compute s^T y; skip nonpositive rounded curvature.
//   - Stage 2: compute y^T y, rho and gamma; reject nonrepresentable positive scales.
//   - Stage 3: copy the pair to its physical slot and advance only the required metadata.
//
// Behavior highlights:
//   - Positive curvature alone is not enough: the reciprocal and inverse scale must fit.
//
// Inputs:
//   - ctx: active context; s,y: finite accepted differences in independent scratch.
//
// Returns:
//   - true if retained; false,nil if skipped; false,error if the entire solve fails.
//
// Errors:
//   - ErrNumeric or ctx.Err().
//
// Determinism:
//   - Oldest-slot eviction only at capacity, no sorting or history restart.
//
// Complexity:
//   - Ordinary Time O(d), Space O(1) extra; rational fallback separately.
//
// Notes:
//   - Interruption during the private copy may change scratch/ring bytes, but the
//     entire run is discarded; history is never externally observable after failure.
//
// AI-Hints:
//   - Validate rho and gamma even when the accepted point meets GradInfTol.
//   - Do not replace a prior valid scale with one from a skipped correction.
func (h *history) insert(ctx context.Context, s, y []float64) (bool, error) {
	// Stage 1: the rounded curvature decides whether to retain this correction.
	sy, err := dot(ctx, s, y, false)
	if err != nil {
		return false, err
	}
	if sy <= 0 {
		return false, nil // Skip without touching any existing pair or metadata.
	}
	// Stage 2: the denominator and both positive scales must be representable.
	yy, err := dot(ctx, y, y, true)
	if err != nil {
		return false, err
	}
	rho, err := positiveQuotient(1, sy)
	if err != nil {
		return false, err
	}
	gamma, err := positiveQuotient(sy, yy)
	if err != nil {
		return false, err
	}
	// Stage 3: below capacity, select the next unused slot; at capacity, select head.
	k := h.slot(h.count)
	ds, dy := h.pair(k)
	// Copy before publishing the new scalar metadata; scratch can now be recycled.
	if err = copyVector(ctx, ds, s); err != nil {
		return false, err
	}
	if err = copyVector(ctx, dy, y); err != nil {
		return false, err
	}
	h.rho[k] = rho
	h.gamma = gamma
	// A full ring advances its oldest index exactly once; otherwise count grows.
	if h.count == h.m {
		h.head = (h.head + 1) % h.m
	} else {
		h.count++
	}
	return true, nil
}
