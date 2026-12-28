// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt builds shallow deterministic Newton trees.
// This file owns compensated histograms, split selection, and stable preorder partitioning.
package gbdt

import (
	"context"
	"fmt"
	"math"
)

// compensated implements Neumaier summation with a separate correction.
// The caller supplies an explicit, deterministic addition order.
type compensated struct{ sum, correction float64 }

// add incorporates one term using Neumaier's magnitude-aware correction.
// Time/space O(1); the caller fixes the sequence, not merely its multiset.
func (s *compensated) add(v float64) {
	// Recover the rounding residual relative to the larger-magnitude operand.
	t := s.sum + v
	if math.Abs(s.sum) >= math.Abs(v) {
		s.correction += (s.sum - t) + v
	} else {
		s.correction += (v - t) + s.sum
	}
	s.sum = t
}

// value rounds the corrected total once without mutating the accumulator.
// It must be called at the declared parent, histogram, or prefix/suffix boundary.
func (s compensated) value() float64 { return s.sum + s.correction }

// stats tracks compensated derivative sums and an exact row count for one group.
// Counts are bounded by the admitted node population.
type stats struct {
	g, h  compensated
	count int
}

// totals is the scalar snapshot of a completed compensated group.
// Merging totals deliberately uses the rounded group sums, not its private correction.
type totals struct {
	g, h  float64
	count int
}

// add accumulates gradient and curvature independently and preserves exact row count.
// Time/space O(1); count is nonnegative and bounded by the node size.
func (s *stats) add(g, h float64, count int) {
	s.g.add(g)
	s.h.add(h)
	s.count += count
}

// totals publishes the compensated group sums in O(1) time and space.
func (s stats) totals() totals { return totals{s.g.value(), s.h.value(), s.count} }

// merge adds a completed bucket to an independently accumulated prefix or suffix.
// It must not be replaced by subtraction from the separately summed parent.
func (s *stats) merge(t totals) { s.add(t.g, t.h, t.count) }

// score computes G^2/(H+lambda) using the prescribed binary64 operation order.
// Time/space O(1); the caller rejects nonfinite candidate arithmetic.
// G is bounded by the admitted row count, and H is nonnegative.
func score(t totals, lambda float64) float64 { return (t.g * t.g) / (t.h + lambda) }

// treeBuilder owns reusable per-fit derivative, histogram, and partition scratch.
// It is private to one serial Fit; a completed tree no longer references this state.
type treeBuilder struct {
	ctx     context.Context
	p       Plan
	n       int
	bins    encoded
	g, h    []float64
	hist    []stats
	suffix  []totals
	scratch []int
	tree    []node
}

// candidate records the best strictly admitted cut and its left population.
// The bin offset drives training partitioning; the observed threshold drives inference.
type candidate struct {
	feature, bin, left int
	threshold, gain    float64
}

// bestSplit scans columns then thresholds in strictly increasing order.
// Histogram and prefix/suffix storage is reused serially across every node.
// Implementation:
//   - Stage 1: score the independently accumulated parent.
//   - Stage 2: accumulate one column histogram in source row order.
//   - Stage 3: build descending suffixes, ascending prefixes, and select strict improvement.
//
// Complexity: Time O(d*(len(rows)+K)), Space O(K) preallocated scratch.
// AI-Hints: never derive right sums from parent minus left or use an epsilon tie.
func (b *treeBuilder) bestSplit(rows []int, parent totals) (candidate, error) {
	// A leaf sentinel remains selected unless an eligible gain strictly exceeds MinGain.
	best := candidate{feature: leafFeature, gain: b.p.MinGain}
	parentScore := score(parent, b.p.Lambda)
	if !finite(parentScore) {
		return candidate{}, ErrNumeric
	}
	for col, cuts := range b.bins.cuts {
		if err := b.ctx.Err(); err != nil {
			return candidate{}, err
		}
		// Constant columns cannot contribute any candidates.
		if len(cuts) == 0 {
			continue
		}
		hist := b.hist[:len(cuts)+1]
		// Clear only the active range; inactive stale buckets are never scanned.
		clear(hist)
		codes := b.bins.codes[col*b.n : (col+1)*b.n]
		// Rows remain in ascending original index order even deep in the tree.
		for i, row := range rows {
			if err := poll(b.ctx, i); err != nil {
				return candidate{}, err
			}
			hist[codes[row]].add(b.g[row], b.h[row], 1)
		}
		// Right sums are independent, never parent minus left.
		var right stats
		for i := len(hist) - 1; i > 0; i-- {
			right.merge(hist[i].totals())
			b.suffix[i] = right.totals()
		}
		var left stats
		for i, threshold := range cuts {
			left.merge(hist[i].totals())
			l, r := left.totals(), b.suffix[i+1]
			// Both children must meet the count floor; empty buckets may still form valid cuts.
			if l.count < b.p.MinLeaf || r.count < b.p.MinLeaf {
				continue
			}
			// Evaluate the exact declared second-order expression; never rank NaN or Inf.
			gain := 0.5 * (score(l, b.p.Lambda) + score(r, b.p.Lambda) - parentScore)
			if !finite(gain) {
				return candidate{}, fmt.Errorf("feature column %d: %w", col, ErrNumeric)
			}
			// Strict improvement preserves the first (lowest feature, lowest threshold) exact tie.
			if gain > best.gain {
				best = candidate{col, i, l.count, threshold, gain}
			}
		}
	}
	return best, nil
}

// grow appends one preorder subtree. The caller reserves worst-case node capacity.
// Stable partition copies into a shared scratch prefix before recursively reusing it.
// Implementation:
//   - Stage 1: poll, reserve the preorder index, and sum the parent independently.
//   - Stage 2: search admissible splits or emit the unshrunk Newton leaf.
//   - Stage 3: partition stably and append left then right, recording the right offset.
//
// Complexity: one node O(d*(m+K)) time for m rows, or O(m) for a terminal node;
// recursion O(D) plus preallocated row scratch and node capacity.
// AI-Hints: copy both partitions before reusing scratch in either descendant.
func (b *treeBuilder) grow(rows []int, depth int) error {
	if err := b.ctx.Err(); err != nil {
		return err
	}
	// The parent index is fixed before either child can append nodes.
	index := len(b.tree)
	var sum stats
	for i, row := range rows {
		if err := poll(b.ctx, i); err != nil {
			return err
		}
		sum.add(b.g[row], b.h[row], 1)
	}
	// Parent arithmetic is independent of feature traversal or histogram grouping.
	parent := sum.totals()
	best := candidate{feature: leafFeature}
	// Avoid overflow from 2*MinLeaf by comparing against half the node size.
	if depth < b.p.Depth && b.p.MinLeaf <= len(rows)/2 {
		var err error
		best, err = b.bestSplit(rows, parent)
		if err != nil {
			return fmt.Errorf("node %d: %w", index, err)
		}
	}
	if best.feature == leafFeature {
		// The leaf weight is deliberately unshrunk; traversal applies LearnRate once.
		w := -parent.g / (parent.h + b.p.Lambda)
		if !finite(w) {
			return fmt.Errorf("node %d: %w", index, ErrNumeric)
		}
		b.tree = append(b.tree, node{cut: Cut{Feature: leafFeature, Rows: len(rows), Leaf: true, Weight: w}})
		return nil
	}
	// Publish the internal scalar locally, with zero Weight and an unset right offset.
	b.tree = append(b.tree, node{cut: Cut{Feature: best.feature, Threshold: best.threshold, Gain: best.gain, Rows: len(rows)}})
	codes := b.bins.codes[best.feature*b.n : (best.feature+1)*b.n]
	// Two forward cursors preserve original relative row order in both children.
	left, right := 0, best.left
	for i, row := range rows {
		if err := poll(b.ctx, i); err != nil {
			return err
		}
		if int(codes[row]) <= best.bin {
			b.scratch[left] = row
			left++
		} else {
			b.scratch[right] = row
			right++
		}
	}
	// Poll during copying as well; child calls cannot overwrite another child's rows.
	for i := range rows {
		if err := poll(b.ctx, i); err != nil {
			return err
		}
		rows[i] = b.scratch[i]
	}
	if err := b.grow(rows[:best.left], depth+1); err != nil {
		return err
	}
	// The first index after the complete left subtree starts the right subtree.
	b.tree[index].right = len(b.tree)
	return b.grow(rows[best.left:], depth+1)
}
