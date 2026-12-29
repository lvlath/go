// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman implements bounded, range-aware dense scalar expressions.
// This file owns the ordinary Neumaier path and exact replay of exceptional cells.
package kalman

import (
	"math"
	"math/big"
)

// grid is a read-only rectangular view, optionally backed by an intermediate
// expression. Transposition only exchanges strides; it never allocates.
type grid struct {
	data               []float64
	rows, cols, rs, cs int
	origin             *intermediate
}

// gridOf creates a contiguous row-major view of a previously admitted slice.
// Complexity: O(1) time and space; no copying or ownership transfer.
// Inputs: admitted data length rows*cols; callers retain ownership for the call.
// Returns: borrowed read-only view; errors are handled at the outer shape boundary.
func gridOf(data []float64, rows, cols int) grid {
	return grid{data: data, rows: rows, cols: cols, rs: cols, cs: 1}
}

// transpose exchanges row and column interpretation without changing the data.
// Complexity: O(1); a transposed intermediate retains the original cache index.
func (g grid) transpose() grid {
	// Swap the logical axes, then swap the corresponding address strides.
	g.rows, g.cols = g.cols, g.rows
	g.rs, g.cs = g.cs, g.rs
	return g
}

// at returns an ordinary cell and whether its ordinary evaluation lost range.
// A hazardous placeholder must never participate in ordinary arithmetic.
// Complexity: O(1).
// Inputs: admitted logical row and column. Returns: value plus range-hazard flag.
// AI-Hints: a flagged value is only a placeholder; even zero is not a valid operand.
func (g grid) at(i, j int) (float64, bool) {
	index := i*g.rs + j*g.cs
	return g.data[index], g.origin != nil && g.origin.hazards != nil && g.origin.hazards[index]
}

// exact returns the rational value at the original expression boundary.
// For a nested intermediate, recompute even its ordinary cells from the source
// operands; otherwise replay would mix exact and previously rounded products.
// Complexity: O(1) for a leaf or cached cell, otherwise the source expression.
// Inputs: admitted coordinate and local cancellation worker.
// Returns: read-only rational operand; caller must not mutate the returned cache cell.
// Errors: context cancellation from evaluating a nested source expression.
func (g grid) exact(w *worker, i, j int) (*big.Rat, error) {
	index := i*g.rs + j*g.cs
	if g.origin != nil {
		return g.origin.exact(w, index)
	}
	return new(big.Rat).SetFloat64(g.data[index]), nil
}

// product describes one matrix multiplication with an optional negative sign.
// All inner dimensions are established by the phase constructors.
type product struct {
	left, right grid
	negative    bool
}

// expression describes a fixed grouping: one product, optionally a second
// product, then an additive leaf or diagonal identity. It is never recursive
// through published matrices: only private intermediate views carry origins.
type expression struct {
	first, second product
	add           grid
	identity      bool
}

// intermediate keeps ordinary values and lazy range hazards for a private matrix.
// Exact cells are memoized only on exceptional paths and never published.
type intermediate struct {
	source  expression
	values  []float64
	hazards []bool
	cache   []*big.Rat
	cols    int
}

// accumulate adds a term using Neumaier compensation, with explicit binary64
// rounding and range checks for the sum, correction and compensation.
// Complexity: O(1); false requests exact expression replay.
// Inputs: finite running sum, correction and next term in fixed dot order.
// Returns: updated pair and representability flag; no state is published on false.
// AI-Hints: compensation cannot reconstruct an already overflowed or vanished product.
func accumulate(sum, correction, term float64) (float64, float64, bool) {
	// Preserve the intermediate binary64 sum before measuring the lost low part.
	next := float64(sum + term)
	if !finite(next) {
		return 0, 0, false
	}
	var delta float64
	// Subtract the rounded sum from the larger-magnitude operand first.
	// Unlike basic Kahan, this handles a new term larger than the running sum.
	if math.Abs(sum) >= math.Abs(term) {
		delta = float64(float64(sum-next) + term)
	} else {
		delta = float64(float64(term-next) + sum)
	}
	// Compensation itself must be representable; otherwise replay the whole dot.
	compensation := float64(correction + delta)
	return next, compensation, finite(delta) && finite(compensation)
}

// ordinaryDot evaluates one ascending-index compensated dot product.
// It detects overflow and nonzero products rounded to zero before accumulation.
// Complexity: O(inner) time, O(1) workspace.
// Implementation: inspect operand provenance, round each product, then accumulate
// with Neumaier; finalize the compensated dot before the containing expression adds.
// Returns: finite value and true, false for exact replay, or cancellation error.
// Determinism: ascending inner coordinate, explicit binary64 product and sum rounding.
func (p product) ordinaryDot(w *worker, i, j int) (float64, bool, error) {
	var sum, comp float64
	for n := 0; n < p.left.cols; n++ {
		if err := w.tick(dotWork); err != nil {
			return 0, false, err
		}
		// Inspect provenance before touching a placeholder that lost range.
		a, aw := p.left.at(i, n)
		b, bw := p.right.at(n, j)
		if aw || bw {
			return 0, false, nil
		}
		// Explicit conversion forbids contraction with the later addition.
		term := float64(a * b)
		if !finite(term) || (term == 0 && a != 0 && b != 0) {
			return 0, false, nil
		}
		var ok bool
		sum, comp, ok = accumulate(sum, comp, term)
		if !ok {
			return 0, false, nil
		}
	}
	// Round the compensated dot before its containing expression combines terms.
	value := float64(sum + comp)
	if p.negative {
		value = -value
	}
	return value, finite(value), nil
}

// ordinary evaluates the declared grouping, not an algebraically rearranged sum.
// Each dot is finalized before the two products or additive term are combined.
// Complexity: O(first inner + second inner) time, O(1) workspace.
// Returns: finite ordinary cell, replay flag, or cancellation cause.
// AI-Hints: preserve the product grouping; do not move additive leaves into the dot.
func (e expression) ordinary(w *worker, i, j int) (float64, bool, error) {
	a, ok, err := e.first.ordinaryDot(w, i, j)
	if err != nil || !ok {
		return 0, ok, err
	}
	if err = w.tick(dotWork); err != nil {
		return 0, false, err
	}
	if e.second.left.cols != 0 {
		b, good, problem := e.second.ordinaryDot(w, i, j)
		if problem != nil || !good {
			return 0, good, problem
		}
		a = float64(a + b)
	}
	if e.add.data != nil {
		b, _ := e.add.at(i, j)
		a = float64(a + b)
	}
	if e.identity && i == j {
		a = float64(a + 1)
	}
	return a, finite(a), nil
}

// exactDot evaluates the same product over rational values of the source cells.
// Cache operands are read-only; only local Rat receivers are mutated.
// Complexity: O(inner) rational operations plus uncached dependency cells.
// Returns: exact signed rational product sum, or nil on cancellation.
// Determinism: the same ascending inner order, with no floating-point rounding.
func (p product) exactDot(w *worker, i, j int) (*big.Rat, error) {
	var sum, term big.Rat
	for n := 0; n < p.left.cols; n++ {
		if err := w.tick(dotWork); err != nil {
			return nil, err
		}
		a, err := p.left.exact(w, i, n)
		if err != nil {
			return nil, err
		}
		b, err := p.right.exact(w, n, j)
		if err != nil {
			return nil, err
		}
		// Both operands may be cached; only the reusable local term is mutable.
		term.Mul(a, b)
		sum.Add(&sum, &term)
	}
	if p.negative {
		sum.Neg(&sum)
	}
	return &sum, nil
}

// exactCell replays the entire affected compound element from its boundary
// operands. This avoids trying to reconstruct a vanished FP or AP from zero.
// Complexity: O(inner) rational operations plus memoized nested expressions.
// Returns: a fresh exact cell; intermediate rational operands remain read-only.
// Errors: cancellation, propagated from nested expression evaluation.
// AI-Hints: replay the original source cells, not already rounded intermediate values.
func (e expression) exactCell(w *worker, i, j int) (*big.Rat, error) {
	a, err := e.first.exactDot(w, i, j)
	if err != nil {
		return nil, err
	}
	if e.second.left.cols != 0 {
		b, err := e.second.exactDot(w, i, j)
		if err != nil {
			return nil, err
		}
		a.Add(a, b)
	}
	if e.add.data != nil {
		b, err := e.add.exact(w, i, j)
		if err != nil {
			return nil, err
		}
		a.Add(a, b)
	}
	if e.identity && i == j {
		a.Add(a, big.NewRat(1, 1))
	}
	return a, nil
}

// exact lazily caches a rational intermediate cell in its original row-major
// coordinate. Each source cell is evaluated at most once in the exact path.
// Complexity: O(1) lookup; uncached evaluation costs its source expression.
func (m *intermediate) exact(w *worker, index int) (*big.Rat, error) {
	// Allocate cache slots only if a published expression needs exact replay.
	if m.cache == nil {
		m.cache = make([]*big.Rat, len(m.values))
	}
	if m.cache[index] == nil {
		value, err := m.source.exactCell(w, index/m.cols, index%m.cols)
		if err != nil {
			return nil, err
		}
		m.cache[index] = value
	}
	return m.cache[index], nil
}

// materialize computes a private intermediate in row-major order. Failed
// ordinary cells are marked rather than rounded or rejected: the consuming
// published expression may still be finite after multiplication/cancellation.
// Complexity: O(rows*cols*inner) ordinary time, O(rows*cols) working space.
// Inputs: an expression whose dimensions were established by the phase constructor.
// Returns: an internal grid retaining provenance; a flagged cell must be replayed.
// Errors: cancellation only; a private range hazard is deliberately not an error here.
// Determinism: row-major evaluation and lazy cache allocation only on demand.
func materialize(w *worker, e expression, rows, cols int) (grid, error) {
	m := &intermediate{source: e, values: make([]float64, rows*cols), cols: cols}
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			v, ok, err := e.ordinary(w, i, j)
			if err != nil {
				return grid{}, err
			}
			index := i*cols + j
			if !ok {
				// Do not round or publish an exceptional private intermediate.
				if m.hazards == nil {
					m.hazards = make([]bool, len(m.values))
				}
				m.hazards[index] = true
			} else {
				m.values[index] = v
			}
		}
	}
	g := gridOf(m.values, rows, cols)
	g.origin = m
	return g, nil
}

// publish computes the required binary64 boundary. Symmetric outputs evaluate
// only the lower triangle, then copy those exact bit patterns to the upper one.
// Exceptional cells are rounded once using Rat.Float64; finite subnormals and
// correctly rounded zero are legal here, but nonfinite output is ErrNumeric.
// Complexity: O(rows*cols*inner) ordinary time; exact cache cost is separate.
// Implementation: evaluate each ordinary cell, replay a flagged expression exactly,
// round once, then mirror symmetric output only after its lower triangle is complete.
// Returns: detached binary64 array, or nil for cancellation or ErrNumeric.
// Determinism: ascending row/column traversal; the upper triangle copies stored bits.
// AI-Hints: published U, v, S and state arrays are required finite boundaries.
func publish(w *worker, e expression, rows, cols int, symmetric bool) ([]float64, error) {
	out := make([]float64, rows*cols)
	for i := 0; i < rows; i++ {
		end := cols
		if symmetric {
			end = i + 1
		}
		for j := 0; j < end; j++ {
			v, ok, err := e.ordinary(w, i, j)
			if err != nil {
				return nil, err
			}
			if !ok {
				// Re-evaluate from the original finite leaves, not rounded placeholders.
				exact, err := e.exactCell(w, i, j)
				if err != nil {
					return nil, err
				}
				// Rat.Float64 applies nearest-even rounding at this mandatory boundary.
				v, _ = exact.Float64()
				if !finite(v) {
					return nil, ErrNumeric
				}
			}
			out[i*cols+j] = v
		}
	}
	// Only after completing the lower triangle, mirror its exact stored values.
	if symmetric {
		for i := 0; i < rows; i++ {
			for j := 0; j < i; j++ {
				if err := w.tick(1); err != nil {
					return nil, err
				}
				out[j*cols+i] = out[i*cols+j]
			}
		}
	}
	return out, nil
}
