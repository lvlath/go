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
// The validator also fills the exact positive-label count before entering Fit's kernel.
type layout struct {
	cells int // Exact input/code element count after checked shape multiplication.
	bins  int // Maximum active buckets per column, bounded by min(Bins, Rows).
	nodes int // Worst-case nodes in one tree, not the actual fitted count.
	ones  int // Exact positive-label population; both classes must occur.
}

// finite classifies the admitted binary64 domain without changing signed zeros.
// Inputs: any represented float64; returns true precisely for finite values.
// Time and space are O(1); subnormal values remain legal.
func finite(v float64) bool {
	// Neither a NaN nor either infinity can enter numerical kernels.
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// checkContext preserves context-first error precedence without a nil dereference.
// Inputs: a nil interface or a usable context; unusable typed-nil implementations
// are outside the supported caller contract.
// Returns: ErrNilContext, the original ctx.Err(), or nil for an active context.
// Determinism: one Err call after the nil-interface check.
// Time and space are O(1) for standard contexts.
func checkContext(ctx context.Context) error {
	// A nil interface has no cancellation method to invoke.
	if ctx == nil {
		return ErrNilContext
	}
	// Preserve the cause (cancellation or deadline), never a replacement sentinel.
	return ctx.Err()
}

// poll observes cancellation at the first item and every pollStride items thereafter.
// It assumes an already admitted context and a nonnegative logical index.
// Returns: original ctx.Err() on block starts, nil between checkpoints.
// Complexity: Time O(1), Space O(1); context work is caller-dependent.
// AI-Hints: preserve phase and block-start checkpoints when reorganizing loops.
func poll(ctx context.Context, i int) error {
	// Use a logical index so progress is independent of wall-clock timing.
	if i%pollStride == 0 {
		return ctx.Err()
	}
	// No context call is required inside the admitted block.
	return nil
}

// validPlan admits the complete explicit configuration in O(1) time and space.
// It checks structural bounds, then finite numerical domains and positive budgets.
// Inputs: caller's explicit Plan by value; returns true iff every field is admitted.
// Errors: the facade translates false to ErrPlan before any shape/data access.
// AI-Hints: do not supply defaults here: a zero plan or nonfinite numeric field is invalid.
func validPlan(p Plan) bool {
	// Depth must be admitted before the later shift; bins before byte encoding.
	// Positive Lambda keeps all leaf denominators strictly positive.
	return p.Rounds >= 1 && p.Depth >= minDepth && p.Depth <= maxDepth &&
		p.Bins >= minBins && p.Bins <= maxBins && p.MinLeaf >= 1 &&
		finite(p.LearnRate) && p.LearnRate > 0 && p.LearnRate <= unitRate &&
		finite(p.Lambda) && p.Lambda > 0 && finite(p.MinGain) && p.MinGain >= 0 &&
		p.MaxCells > 0 && p.MaxNodes > 0
}

// product admits a nonnegative multiplication against an explicit signed limit.
// Every caller supplies nonnegative operands and a nonnegative limit.
// Returns: product and true on admission, zero and false on overflow/limit excess.
// Complexity: Time O(1), Space O(1); divide before multiplying.
func product(a, b, limit int) (int, bool) {
	// The zero factor needs no division; all other cases are admitted by quotient.
	if a != 0 && b > limit/a {
		return 0, false
	}
	// This multiplication is now bounded by limit and therefore by signed int.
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
// Inputs: nonnegative element counts and conservative byte widths.
// Returns: whether all products fit and their aggregate stays within the portable ceiling.
// Complexity: Time O(len(items)), Space O(1); current callers use a fixed item count.
// AI-Hints: check the remaining aggregate, not each allocation against a fresh ceiling.
func fitsBytes(items ...payload) bool {
	// Charge each payload against the remaining representable byte capacity.
	left := maxPayloadBytes
	for _, item := range items {
		bytes, ok := product(item.count, item.width, left)
		if !ok {
			return false
		}
		// The checked product cannot exceed left, so subtraction stays nonnegative.
		left -= bytes
	}
	return true
}

// fitLayout reserves worst-case counts independently of actual split opportunities.
// It runs in O(1) time and space before any variable-sized workspace is allocated.
// Shape and plan must already be validated; no count may be silently truncated.
// Implementation: admit the input-cell budget, planned bucket grid and requested
// full-tree node count; account for all logical input/work/output backing storage.
// Returns: checked cell, bucket and per-tree capacities, or zero layout with ErrBudget.
// Determinism: these worst-case checks are independent of feature values and labels.
// AI-Hints: a constant dataset does not waive the requested full-tree reservation.
func fitLayout(d Data, p Plan, cells int) (layout, error) {
	// Depth is admitted before the bounded shift: maximum exponent is five.
	perTree := (1 << (p.Depth + 1)) - 1
	if cells > p.MaxCells {
		return layout{}, ErrBudget
	}
	// Each observed nonmaximum distinct value can contribute at most one threshold.
	// The planned grid bounds even constant columns without inspecting their values.
	buckets := min(p.Bins, d.Rows)
	cuts, ok := product(d.Cols, buckets, p.MaxCells)
	if !ok {
		return layout{}, ErrBudget
	}
	// Reserve all requested trees at their full depth, even if the fit will stop splitting.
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
// Implementation: context, Plan, shape, budgets, finite X, binary Y, both classes.
// Inputs: borrowed data and explicit Plan; no working buffer is created here.
// Returns: fully admitted layout, or zero layout with the first applicable error.
// Errors: ErrNilContext, ctx.Err(), ErrPlan, ErrShape, ErrBudget, ErrValue, ErrClass.
// Determinism: all X values are checked before any Y value, not row-interleaved.
// Complexity: Time O(Rows*Cols), Space O(1); both classes are counted only after finite X.
// AI-Hints: do not copy logistic's different row-interleaved admission precedence.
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
		// Reject nonbinary labels without leaking the label or its row contents.
		if y != negativeLabel && y != positiveLabel {
			return layout{}, fmt.Errorf("label: %w", ErrValue)
		}
		// Each admitted label is zero or one, so the count cannot exceed Rows.
		l.ones += int(y)
	}
	// Both class counts must be positive before constructing the initial log odds.
	if l.ones == 0 || l.ones == d.Rows {
		return layout{}, ErrClass
	}
	if err = ctx.Err(); err != nil {
		return layout{}, err
	}
	return l, nil
}

// validateX scans all finite features in flat row-major order without allocation.
// Inputs: x, an already shape-admitted flat feature buffer; cols, its positive width.
// Returns: nil or the first invalid feature's column-wrapped ErrValue, or ctx.Err().
// Determinism: original flat index order, with block-start context checks.
// Complexity: Time O(len(x)), Space O(1); diagnostics expose only the feature column.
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
// Inputs: usable ctx, a fitted/zero handle, borrowed x and explicit rows.
// Returns: nil after complete admission and final preallocation cancellation check.
// Errors: ErrNilContext, ctx.Err(), ErrModel, ErrShape, ErrBudget, ErrValue in that order.
// Determinism: finite validation scans all cells in row-major order, including unused features.
// Complexity: Time O(1+len(x)), Space O(1); the fitted budget also applies to empty or unused columns.
// AI-Hints: never infer the schema from test data or skip checks on features absent from trees.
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
