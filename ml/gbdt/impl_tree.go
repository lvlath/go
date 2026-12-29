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
// It preserves the low-order residual separately from the running rounded sum.
// Implementation: add the term, recover the residual using the larger operand,
// then replace the running sum. Inputs: one finite derivative or subtotal.
// Returns: no value; both private accumulator fields are updated.
// Determinism: the caller fixes the sequence, not merely its multiset.
// Complexity: Time O(1), Space O(1).
// AI-Hints: do not replace this with a naive sum or reorder additions by magnitude.
func (s *compensated) add(v float64) {
	// Recover the rounding residual relative to the larger-magnitude operand.
	t := s.sum + v
	if math.Abs(s.sum) >= math.Abs(v) {
		// The previous sum has greater magnitude; reconstruct its lost low part first.
		s.correction += (s.sum - t) + v
	} else {
		// The incoming term dominates; reverse the residual expression, not the scan order.
		s.correction += (v - t) + s.sum
	}
	// Commit the rounded main sum only after its residual has been captured.
	s.sum = t
}

// value rounds the corrected total once without mutating the accumulator.
// It must be called at the declared parent, histogram, or prefix/suffix boundary.
// Returns: the binary64 corrected subtotal; its consumer checks numerical admission.
// Complexity: Time O(1), Space O(1); no mutation or extra reordering.
func (s compensated) value() float64 {
	// Keep the correction private until the caller's prescribed publication boundary.
	return s.sum + s.correction
}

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
// Inputs: g/h from one original row or rounded group; count is nonnegative and
// the combined count is bounded by the admitted node population.
// Determinism: independent compensated addition in the supplied sequence.
// Complexity: Time O(1), Space O(1).
func (s *stats) add(g, h float64, count int) {
	// Gradient may have either sign; curvature is nonnegative and summed independently.
	s.g.add(g)
	s.h.add(h)
	// The node population bounds the exact integer count without saturation.
	s.count += count
}

// totals publishes the compensated group sums in O(1) time and space.
// Its scalar result is independent of the reusable histogram accumulator.
func (s stats) totals() totals {
	// Round both compensated sums independently while keeping the exact population.
	return totals{s.g.value(), s.h.value(), s.count}
}

// merge adds a completed bucket to an independently accumulated prefix or suffix.
// It must not be replaced by subtraction from the separately summed parent.
// Complexity: Time O(1), Space O(1) per completed bucket.
func (s *stats) merge(t totals) {
	// Merge the published scalar bucket sums in the prefix or suffix scan order.
	s.add(t.g, t.h, t.count)
}

// score computes G^2/(H+lambda) using the prescribed binary64 operation order.
// It is the positive contribution in the second-order split objective.
// Inputs: completed t; strictly positive finite lambda in summed derivative units.
// Returns: the binary64 score; the caller rejects nonfinite candidate arithmetic.
// Determinism: square G, add regularization to H, divide; no epsilon or rescaling.
// Complexity: Time O(1), Space O(1). G is bounded by the admitted row count.
func score(t totals, lambda float64) float64 {
	// Lambda keeps the denominator positive even when H underflows to zero.
	return (t.g * t.g) / (t.h + lambda)
}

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
// Behavior highlights: each node's parent is already summed independently; a
// constant column contributes no candidate; MinLeaf is checked before gain arithmetic.
// Inputs: rows, stable original row indices; parent, independently rounded derivative totals.
// Returns: a strict winning candidate, or a leaf marker when none qualifies.
// Errors: ctx.Err() or ErrNumeric for a nonfinite parent/candidate score.
// Determinism: original-row bucket additions; descending suffix, ascending prefix;
// ascending column and threshold order with strict improvement only.
// Complexity: Time O(d*(len(rows)+K)), Space O(K) preallocated scratch.
// Notes: no candidate or scratch is retained in the finished tree.
// AI-Hints: never derive right sums from parent minus left or use an epsilon tie.
func (b *treeBuilder) bestSplit(rows []int, parent totals) (candidate, error) {
	// A leaf sentinel remains selected unless an eligible gain strictly exceeds MinGain.
	best := candidate{feature: leafFeature, gain: b.p.MinGain}
	parentScore := score(parent, b.p.Lambda)
	if !finite(parentScore) {
		return candidate{}, ErrNumeric
	}
	// Stage 2: each feature is independent; reuse the same histogram storage.
	for col, cuts := range b.bins.cuts {
		// Observe cancellation before resetting/scanning the next feature.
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
			// The byte code selects a bucket; derivatives remain indexed by original row.
			hist[codes[row]].add(b.g[row], b.h[row], 1)
		}
		// Stage 3: build an independent decreasing suffix and increasing prefix.
		// Right sums are independent, never parent minus left.
		var right stats
		for i := len(hist) - 1; i > 0; i-- {
			// suffix[i] represents all rows in buckets i through the last bucket.
			right.merge(hist[i].totals())
			b.suffix[i] = right.totals()
		}
		var left stats
		for i, threshold := range cuts {
			// Equality to this threshold belongs to bucket i, hence to the prefix.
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
// Behavior highlights: no post-build pruning; count and depth admission determine
// whether a split search is needed, not the remaining allocation capacity.
// Inputs: nonempty stable rows within the training sample; depth in edges from root.
// Returns: nil when a complete preorder subtree is appended; otherwise private partial work.
// Errors: ctx.Err() or ErrNumeric, wrapped by node/round context where applicable.
// Determinism: independent parent sum, stable two-way partition, left recursion before right.
// Complexity: one node O(d*(m+K)) time for m rows, or O(m) for a terminal node;
// recursion O(D) plus preallocated row scratch and node capacity.
// Notes: any failure discards the entire private fit; no partially grown tree is exposed.
// AI-Hints: copy both partitions before reusing scratch in either descendant.
func (b *treeBuilder) grow(rows []int, depth int) error {
	// Stage 1: stop at the node boundary before accumulating its derivative totals.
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
	// Stage 2: only nodes with remaining depth and enough rows can search for splits.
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
	// Stage 3: append the internal scalar locally, with zero Weight and an unset right offset.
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
	// Left recursion consumes only its own partition, so the right partition remains intact.
	if err := b.grow(rows[:best.left], depth+1); err != nil {
		return err
	}
	// The first index after the complete left subtree starts the right subtree.
	b.tree[index].right = len(b.tree)
	return b.grow(rows[best.left:], depth+1)
}
