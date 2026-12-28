// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt admits inputs and resource payloads before work allocation.
// This file fixes validation precedence and checked integer arithmetic.
package gbdt

import (
	"context"
	"fmt"
	"math"
)

// layout records only quantities proven safe before any work allocation.
type layout struct{ cells, bins, nodes, ones int }

// finite classifies the admitted binary64 domain without changing signed zeros.
// Time and space are O(1); subnormal values remain legal.
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// checkContext preserves context-first error precedence without a nil dereference.
// Time and space are O(1) for standard contexts.
func checkContext(ctx context.Context) error {
	if ctx == nil {
		return ErrNilContext
	}
	return ctx.Err()
}

// poll observes cancellation at the first item and every pollStride items thereafter.
// It assumes an already admitted context and a nonnegative logical index.
func poll(ctx context.Context, i int) error {
	if i%pollStride == 0 {
		return ctx.Err()
	}
	return nil
}

// validPlan admits the complete explicit configuration in O(1) time and space.
// Do not supply defaults here: a zero plan or nonfinite numeric field is invalid.
func validPlan(p Plan) bool {
	return p.Rounds >= 1 && p.Depth >= minDepth && p.Depth <= maxDepth &&
		p.Bins >= minBins && p.Bins <= maxBins && p.MinLeaf >= 1 &&
		finite(p.LearnRate) && p.LearnRate > 0 && p.LearnRate <= unitRate &&
		finite(p.Lambda) && p.Lambda > 0 && finite(p.MinGain) && p.MinGain >= 0 &&
		p.MaxCells > 0 && p.MaxNodes > 0
}

// product admits a nonnegative multiplication against an explicit signed limit.
// Every caller supplies nonnegative operands and a nonnegative limit.
func product(a, b, limit int) (int, bool) {
	if a != 0 && b > limit/a {
		return 0, false
	}
	return a * b, true
}

// Payload sizes are conservative upper bounds on standard Go 32/64-bit targets.
// No unsafe.Sizeof, runtime layout reflection or allocation is required for admission.
const (
	floatBytes      = 8  // One binary64 feature, derivative, margin, or loss.
	intBytes        = 8  // Conservative native row index or count width.
	pairBytes       = 16 // Detached float64 plus native row index.
	sliceBytes      = 24 // Three native words, used by cuts and tree descriptors.
	nodeBytes       = 56 // Cut fields with padding plus a native right-child offset.
	statsBytes      = 40 // Two compensated sums and one native count.
	totalBytes      = 24 // Rounded gradient, Hessian and native count.
	ensembleBytes   = 56 // Immutable ensemble descriptor and scalar parameters.
	fitResultBytes  = 56 // Model handle and two independent diagnostic descriptors.
	predictionBytes = 48 // Two independent output slice descriptors.
	// maxPayloadBytes is a conservative portable ceiling below Go 1.23's
	// smallest 64-bit native heap-address bound (40 bits); 32-bit int wins.
	// It bounds aggregate logical bytes as well as every individual allocation.
	maxPayloadBytes = int(min(int64(maxInt), (int64(1)<<40)-1))
)

type payload struct{ count, width int }

// fitsBytes bounds individual products and their aggregate before any allocation.
// The portable ceiling also prevents makeslice length failures on supported targets.
// It describes logical payload, not allocator size classes or available RAM.
func fitsBytes(items ...payload) bool {
	left := maxPayloadBytes
	for _, item := range items {
		bytes, ok := product(item.count, item.width, left)
		if !ok {
			return false
		}
		left -= bytes
	}
	return true
}

// fitLayout reserves worst-case counts independently of actual split opportunities.
// It runs in O(1) time and space before any variable-sized workspace is allocated.
// Shape and plan must already be validated; no count may be silently truncated.
func fitLayout(d Data, p Plan, cells int) (layout, error) {
	// Depth is admitted before the bounded shift: maximum exponent is five.
	perTree := (1 << (p.Depth + 1)) - 1
	if cells > p.MaxCells {
		return layout{}, ErrBudget
	}
	buckets := min(p.Bins, d.Rows)
	cuts, ok := product(d.Cols, buckets, p.MaxCells)
	if !ok {
		return layout{}, ErrBudget
	}
	nodes, ok := product(p.Rounds, perTree, p.MaxNodes)
	if !ok {
		return layout{}, ErrBudget
	}
	// Rounds+1 is representable because each admitted round reserves >=3 nodes.
	// Include the input byte domain and every variable-size workspace/output payload.
	if !fitsBytes(payload{cells, floatBytes}, payload{d.Rows, 1},
		payload{cells, 1}, payload{d.Rows, pairBytes}, payload{cuts, floatBytes},
		payload{d.Cols, sliceBytes}, payload{d.Rows, 3*floatBytes + 2*intBytes},
		payload{buckets, statsBytes + totalBytes}, payload{nodes, nodeBytes},
		payload{p.Rounds, sliceBytes + intBytes}, payload{p.Rounds + 1, floatBytes},
		payload{1, ensembleBytes + fitResultBytes}) {
		return layout{}, ErrBudget
	}
	return layout{cells: cells, bins: buckets, nodes: perTree}, nil
}

// validateFit checks the training admission phases in their observable order.
// Time O(Rows*Cols), Space O(1); both classes are counted only after finite X.
func validateFit(ctx context.Context, d Data, p Plan) (layout, error) {
	if err := checkContext(ctx); err != nil {
		return layout{}, err
	}
	// Reject invalid configuration before inspecting dimensions or data.
	if !validPlan(p) {
		return layout{}, ErrPlan
	}
	if d.Rows < 1 || d.Cols < 1 || p.MinLeaf > d.Rows {
		return layout{}, ErrShape
	}
	// Guard the shape product before computing it or comparing lengths.
	cells, ok := product(d.Rows, d.Cols, maxInt)
	if !ok || len(d.X) != cells || len(d.Y) != d.Rows {
		return layout{}, ErrShape
	}
	// Admit worst-case tree capacity and all payload bytes before scanning values.
	l, err := fitLayout(d, p, cells)
	if err != nil {
		return layout{}, err
	}
	if err = validateX(ctx, d.X, d.Cols); err != nil {
		return layout{}, err
	}
	// Scan labels only after every feature has passed; count exact class frequency.
	for i, y := range d.Y {
		if err = poll(ctx, i); err != nil {
			return layout{}, err
		}
		if y != negativeLabel && y != positiveLabel {
			return layout{}, fmt.Errorf("label: %w", ErrValue)
		}
		l.ones += int(y)
	}
	if l.ones == 0 || l.ones == d.Rows {
		return layout{}, ErrClass
	}
	if err = ctx.Err(); err != nil {
		return layout{}, err
	}
	return l, nil
}

// validateX scans all finite features in flat row-major order without allocation.
// Time O(len(x)), Space O(1); diagnostics expose only the feature column.
func validateX(ctx context.Context, x []float64, cols int) error {
	// Flat polling is at least as frequent as polling every 256 observations.
	for i, v := range x {
		if err := poll(ctx, i); err != nil {
			return err
		}
		if !finite(v) {
			return fmt.Errorf("feature column %d: %w", i%cols, ErrValue)
		}
	}
	return nil
}

// validatePredict preserves context/model/shape/budget/value precedence.
// Time O(len(x)), Space O(1); the fitted budget also applies to empty or unused columns.
func validatePredict(ctx context.Context, m Model, x []float64, rows int) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	// Only a successful Fit can construct non-nil private state.
	if m.state == nil {
		return ErrModel
	}
	if rows < 0 {
		return ErrShape
	}
	// Use the frozen feature count, never infer it from a holdout batch.
	cells, ok := product(rows, m.state.cols, maxInt)
	if !ok || len(x) != cells {
		return ErrShape
	}
	// Enforce admission before inspecting even the first feature.
	if cells > m.state.maxCells || !fitsBytes(payload{cells, floatBytes}, payload{rows, 2 * floatBytes}, payload{1, predictionBytes}) {
		return ErrBudget
	}
	if err := validateX(ctx, x, m.state.cols); err != nil {
		return err
	}
	return ctx.Err()
}
