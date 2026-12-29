// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt defines the public data, plan, model, and result contracts.
// This file also fixes the private immutable node representation.
package gbdt

const (
	// minDepth requires at least one allowed edge; actual trees may remain leaves.
	minDepth = 1
	// maxDepth limits a complete binary tree to 31 preorder nodes.
	maxDepth = 4
	// minBins permits at least one candidate quantile rank before deduplication.
	minBins = 2
	// maxBins guarantees a maximum code of 255 after excluding the column maximum.
	maxBins = 256
	// leafFeature is outside the zero-based feature domain and marks terminal nodes.
	leafFeature = -1
	// pollStride bounds work between block-start context checks on long linear scans.
	pollStride = 256
	// maxInt is the signed count/index ceiling on the active architecture.
	maxInt = int(^uint(0) >> 1)
	// unitRate is the inclusive maximum shrinkage; larger Newton steps are not admitted.
	unitRate = 1.0
	// positiveLabel represents the observed target event, not an estimated probability.
	positiveLabel uint8 = 1
	// negativeLabel requires an observed target window without the event; unknown is not zero.
	negativeLabel uint8 = 0
)

// Data describes a finite row-major binary classification sample.
// Its columns and targets are aligned on the caller's original observation grid.
// Implementation:
//   - Stage 1: admit dimensions and exact lengths through Fit.
//   - Stage 2: scan all features, then all labels; count both classes.
//   - Stage 3: borrow the payload during training and retain only fitted scalar nodes.
//
// Behavior highlights:
//   - Both classes are mandatory; a zero descriptor or unknown label is invalid.
//
// Inputs:
//   - Rows and Cols: positive dimensions; X: finite cells; Y: mature binary targets.
//
// Returns:
//   - A value descriptor; constructing it does not allocate, copy, or validate slices.
//
// Errors:
//   - Fit classifies bad shape, values, or single class as ErrShape, ErrValue, ErrClass.
//
// Determinism:
//   - Original row order is authoritative for every compensated derivative sum.
//
// Complexity:
//   - O(1) descriptor storage; O(Rows*Cols+Rows) borrowed payload.
//
// Notes:
//   - Concurrent mutation during Fit is unsupported; mutation after return is safe.
//
// AI-Hints:
//   - Exclude immature/unknown outcomes upstream; an unknown target is not class zero.
//   - Keep feature order and units frozen between training and prediction.
type Data struct {
	// Rows is the positive observation count.
	// It is also the denominator of the reported mean loss.
	Rows int
	// Cols is the positive feature count.
	// Feature order must remain identical at inference.
	Cols int
	// X stores Rows*Cols finite features in row-major order.
	// Fit borrows it read-only and never retains it.
	X []float64
	// Y holds Rows labels, each exactly zero or one.
	// Both classes must occur; the model retains no label buffer.
	Y []uint8
}

// Plan fixes the entire numerical, structural, and resource policy for training.
// No omitted field selects a hidden default, an early stop, or a different solver.
// Implementation:
//   - Stage 1: validate all fields before inspecting sample shape.
//   - Stage 2: admit cells, worst-case node count, and all logical payload bytes.
//   - Stage 3: use the value copy without modifying a field during boosting.
//
// Behavior highlights:
//   - Depth counts edges; Lambda penalizes unshrunk leaf weights in summed derivative units.
//
// Inputs:
//   - Rounds, Depth, Bins, MinLeaf: structural limits; LearnRate, Lambda, MinGain: finite policy.
//   - MaxCells and MaxNodes: positive caller-supplied resource limits.
//
// Returns:
//   - A value policy; Fit returns diagnostics for exactly Rounds completed trees or nil.
//
// Errors:
//   - ErrPlan for invalid fields; ErrShape for MinLeaf exceeding Rows; ErrBudget for payload limits.
//
// Determinism:
//   - No hidden seed, tolerance, subsampling, or data-dependent plan adjustment.
//
// Complexity:
//   - Time O(1) admission excluding sample validation, Space O(1) policy storage.
//
// Notes:
//   - Zero Plan is invalid; logical budgets are not a guarantee of physical heap availability.
//
// AI-Hints:
//   - Choose hyperparameters within chronological training windows, never on test outcomes.
//   - Budget the full tree even if the observed sample would only yield leaves.
type Plan struct {
	// Rounds is the positive number of boosting stages.
	// All stages run even when no split qualifies.
	Rounds int
	// Depth is the maximum number of edges from root to leaf.
	// Its inclusive range is one through four.
	Depth int
	// Bins is the requested quantile resolution, from two through 256.
	// Duplicate thresholds and the column maximum are excluded.
	Bins int
	// MinLeaf is the minimum row count in either child.
	// It lies in [1, Rows].
	MinLeaf int
	// LearnRate is the finite shrinkage factor in (0, 1].
	// It multiplies each stored leaf weight only during traversal.
	LearnRate float64
	// Lambda is the finite strictly positive L2 leaf penalty.
	// It is in summed derivative units, not mean-loss units.
	Lambda float64
	// MinGain is the finite nonnegative strict split threshold.
	// Equal gain is rejected, without a tolerance.
	MinGain float64
	// MaxCells is the positive feature-cell admission limit.
	// Predict uses this same training policy.
	MaxCells int
	// MaxNodes is the positive total worst-case node limit.
	// It applies even when every tree would be a stump.
	MaxNodes int
}

// Model is a value handle to a private immutable fitted ensemble.
// Copying a handle shares read-only state; the zero value is not a fitted classifier.
// Implementation:
//   - Stage 1: Fit constructs independent scalar nodes and frozen prediction parameters.
//   - Stage 2: the canonical inference path traverses these nodes without mutation.
//   - Stage 3: Node copies individual Cut values; metadata queries read immutable counts.
//
// Behavior highlights:
//   - No training features, labels, bin workspace, or mutable caches survive through Model.
//
// Inputs:
//   - Use only a successfully fitted handle for prediction; retain the original feature schema.
//
// Returns:
//   - O(1) handle copies and scalar metadata; detached nodes and prediction slices.
//
// Errors:
//   - Predict rejects the zero Model with ErrModel after context admission.
//
// Determinism:
//   - Tree order and preorder node indices are immutable after Fit.
//
// Complexity:
//   - O(1) handle copy; O(Rounds*2^Depth) retained worst-case node capacity.
//
// Notes:
//   - Concurrent reads are safe; concurrent reassignment of a caller's handle is not.
//
// AI-Hints:
//   - Record schema, training cutoff, and model provenance externally; serialization is not provided.
type Model struct{ state *ensemble }

// ensemble owns all inference state; no training buffers or diagnostic slices are retained.
// Its fields are initialized once by Fit before publication and never mutated afterwards.
type ensemble struct {
	// Each backing array owns one complete preorder tree in boosting order.
	trees [][]node
	// The trained width and caller's feature-cell limit govern all future batches.
	cols, maxCells int
	// The class-frequency logit and explicit shrinkage are fixed during every replay.
	baseMargin, learnRate float64
}

// node stores a public scalar Cut and the preorder index of the right child.
// An internal node's left child is adjacent; leaves never consult the offset.
type node struct {
	cut   Cut
	right int // Left child is the next preorder index.
}

// FitResult holds one fully trained model and its per-round diagnostics.
// Diagnostics are caller-owned and do not alias immutable inference state.
// Implementation:
//   - Stage 1: record the intercept-only unpenalized mean loss.
//   - Stage 2: record one node count and one loss after each completed tree.
//   - Stage 3: publish the whole result only after final cancellation admission.
//
// Behavior highlights:
//   - Loss has Rounds+1 points, TreeNodes has Rounds; no early stopping or best-round selection.
//
// Returns:
//   - Model plus independently owned diagnostic slices; nil on any Fit failure.
//
// Errors:
//   - Fit returns no partial diagnostics or model when validation, arithmetic, or cancellation fails.
//
// Determinism:
//   - Loss[0] is the prior; Loss[k+1] and TreeNodes[k] describe zero-based round k.
//
// Complexity:
//   - O(Rounds) diagnostic storage plus retained model node capacity.
//
// Notes:
//   - Loss can rise; IsNil tests pointer identity, not validity of caller-modified fields.
//
// AI-Hints:
//   - Do not use the training trace as held-out evidence or tune the round after observing test labels.
type FitResult struct {
	// Model is the immutable fitted ensemble handle.
	// Its state is independent of both diagnostic slices.
	Model Model
	// Loss contains Rounds+1 mean binary log losses in natural-log units.
	// The first entry describes the intercept-only prediction.
	Loss []float64
	// TreeNodes contains Rounds actual preorder node counts.
	// Changing it cannot alter the ensemble.
	TreeNodes []int
}

// IsNil reports whether r is a nil FitResult pointer.
// It implements the shared structural nilability contract without dereferencing r.
// Implementation:
//   - Compare the receiver directly with nil; no field inspection or allocation.
//
// Behavior highlights:
//   - A typed nil behind an interface is recognized, but a non-nil zero result is not nil.
//
// Inputs:
//   - r: possibly nil receiver.
//
// Returns:
//   - true exactly when r is nil.
//
// Errors:
//   - None; a nil receiver is supported.
//
// Determinism:
//   - Pointer identity only, independent of caller-owned field contents.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - It does not validate model state or result shape.
//
// AI-Hints:
//   - Use the operation's error before consuming fields; IsNil is not a validity certificate.
func (r *FitResult) IsNil() bool {
	// Pointer identity is independent of caller-owned diagnostics.
	return r == nil
}

// PredictionResult holds detached raw margins and independently stored probabilities.
// Both slices preserve original input order and the exact requested row count.
// Implementation:
//   - Stage 1: allocate separate outputs after admission.
//   - Stage 2: accumulate unshrunk leaf weights scaled by LearnRate in round order.
//   - Stage 3: evaluate the stable sigmoid and publish after final cancellation admission.
//
// Behavior highlights:
//   - An empty successful batch has two non-nil empty slices; rounded 0 and 1 are valid probabilities.
//
// Returns:
//   - Two caller-owned slices with equal lengths and no input/model aliasing.
//
// Errors:
//   - Predict returns a nil pointer on every failure, never a partially scored batch.
//
// Determinism:
//   - Original row order; each row starts independently from the same frozen prior.
//
// Complexity:
//   - O(rows) output storage; no retained scratch.
//
// Notes:
//   - IsNil tests only pointer identity, even for a zero-value non-nil result.
//
// AI-Hints:
//   - Use Margin for stable log loss; do not reconstruct logits from saturated probabilities.
type PredictionResult struct {
	// Margin contains finite logits in original row order.
	// The caller owns this slice.
	Margin []float64
	// Probability contains sigmoid(Margin) rounded to binary64 in [0,1].
	// It is independent of Margin storage.
	Probability []float64
}

// IsNil reports whether r is a nil PredictionResult pointer.
// It implements the shared structural nilability contract without dereferencing r.
// Implementation:
//   - Compare the receiver directly with nil; no field inspection or allocation.
//
// Behavior highlights:
//   - A typed nil behind an interface is recognized, but a non-nil zero result is not nil.
//
// Inputs:
//   - r: possibly nil receiver.
//
// Returns:
//   - true exactly when r is nil.
//
// Errors:
//   - None; a nil receiver is supported.
//
// Determinism:
//   - Pointer identity only, independent of caller-owned field contents.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - It does not validate model state or result shape.
//
// AI-Hints:
//   - Use the operation's error before consuming fields; IsNil is not a validity certificate.
func (r *PredictionResult) IsNil() bool {
	// A non-nil empty batch is a successful result, not absence.
	return r == nil
}

// Cut describes one detached fitted node in root-left-right preorder.
// It carries either an observed training split or an unshrunk Newton leaf weight.
// Implementation:
//   - Stage 1: Node validates round and preorder indices.
//   - Stage 2: copy the public scalar fields, excluding private child offsets.
//   - Stage 3: return the copy and presence flag without touching model state.
//
// Behavior highlights:
//   - Leaf: Feature=-1 and positive-zero Threshold/Gain; internal node: positive-zero Weight.
//
// Inputs:
//   - The fields are returned for an existing node, not accepted as model construction inputs.
//
// Returns:
//   - A detached value from Node; Cut{}, false for any absent node.
//
// Errors:
//   - None from Node; the presence flag distinguishes absence from a valid zero-valued field.
//
// Determinism:
//   - Exact observed threshold; equality left; exact gain comparison chooses lower feature then cut.
//
// Complexity:
//   - Time O(1), Space O(1) per lookup and copy.
//
// Notes:
//   - A caller can edit the copy without modifying any fitted tree.
//
// AI-Hints:
//   - Apply LearnRate exactly once per tree, not once per visited internal node.
type Cut struct {
	// Feature is the zero-based feature index, or -1 for a leaf.
	// No feature lookup is performed for leaves.
	Feature int
	// Threshold is an observed training value, with canonical positive zero.
	// Values less than or equal to it take the left branch.
	Threshold float64
	// Gain is the accepted regularized second-order split improvement.
	// It is positive zero for a leaf.
	Gain float64
	// Rows is the number of training rows reaching this node.
	// It is positive and equals the sum of child counts at an internal node.
	Rows int
	// Leaf marks a terminal node.
	// Its Weight is used without another split.
	Leaf bool
	// Weight is the unshrunk Newton step for a leaf.
	// It is positive zero for an internal node.
	Weight float64
}

// Structural assertions enforce the core.Nilable method contract without importing graph storage.
var (
	_ interface{ IsNil() bool } = (*FitResult)(nil)
	_ interface{ IsNil() bool } = (*PredictionResult)(nil)
)
