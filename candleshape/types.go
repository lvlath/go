// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package candleshape defines closed OHLC observations and detached morphology artifacts.
// This file owns value semantics, direction constants and nil-safe result queries.
package candleshape

// Bar represents one completed OHLC observation in a common price unit.
// Completion and source availability are caller assertions, not inferred here.
//
// Implementation:
//   - Stage 1: admit four finite prices.
//   - Stage 2: require Low <= min(Open, Close) <= max(Open, Close) <= High.
//   - Stage 3: derive one Shape without retaining the observation.
//
// Behavior highlights:
//   - Negative prices and signed zeros are accepted; the zero value is a flat bar.
//
// Inputs:
//   - All four fields use the same unit and instrument; no tick-size assumption.
//
// Returns:
//   - Describe consumes a value copy; Series reads caller-owned values.
//
// Errors:
//   - ErrValue for nonfinite components; ErrOHLC for invalid geometry.
//
// Determinism:
//   - Open and Close retain their temporal roles; no field sorting changes them.
//
// Complexity:
//   - O(1) storage per observation.
//
// Notes:
//   - Concurrent mutation of a Series input is unsupported.
//
// AI-Hints:
//   - A still-forming candle is not a closed observation; availability is external.
type Bar struct {
	Open  float64 // First observed price in the completed interval; same units as High, Low and Close.
	High  float64 // Inclusive maximum of the completed interval; finite, at least Open and Close.
	Low   float64 // Inclusive minimum of the completed interval; finite, at most Open and Close.
	Close float64 // Last observed price in the completed interval; establishes direction relative to Open.
}

// Shape records three independently rounded proportions and movement direction.
// Valid distinguishes missing rows from checked flat bars; Defined indicates a positive range.
//
// Implementation:
//   - Stage 1: classify missing, flat, or measurable geometry.
//   - Stage 2: derive direction from the original price comparison.
//   - Stage 3: round each exact proportion independently to nearest-even binary64.
//
// Behavior highlights:
//   - All proportions belong to [0,1]; zeros are positive.
//   - A rounded zero Body does not imply Direction == 0.
//
// Inputs:
//   - Produced from one admitted Bar, or the zero value for a masked row.
//
// Returns:
//   - Value-only artifact, with no borrowed buffers or hidden state.
//
// Errors:
//   - A scalar error returns Shape{}; Series errors return a nil slice.
//
// Determinism:
//   - No residual normalization or dependence on adjacent rows.
//
// Complexity:
//   - O(1) storage per shape.
//
// Notes:
//   - Valid=true, Defined=false denotes a checked flat bar.
//   - Valid=false, Defined=false denotes a missing row on a successful Series.
//
// AI-Hints:
//   - Gate morphology filters on Defined, never treat a missing row as a doji.
type Shape struct {
	Body      float64 // RN-even(|Close-Open|/(High-Low)); +0 for missing, flat or underflow.
	Upper     float64 // RN-even((High-max(Open,Close))/(High-Low)); not a residual of other ratios.
	Lower     float64 // RN-even((min(Open,Close)-Low)/(High-Low)); not inferred from a pattern rule.
	Direction int8    // DirectionDown, DirectionUnchanged or DirectionUp; independent of Body rounding.
	Valid     bool    // True for an admitted observation, including a flat bar; false only for a missing row on success.
	Defined   bool    // True exactly for admitted bars with High>Low; false for missing and flat bars.
}

// Direction constants encode the exact comparison of Close with Open.
// They intentionally do not classify candles by the rounded Body proportion.
const (
	// DirectionDown denotes Close < Open, even when Body rounds to positive zero.
	DirectionDown int8 = -1
	// DirectionUnchanged denotes exact numeric equality of Open and Close, including signed zero.
	// It does not assert a positive range or an available observation; inspect the flags first.
	DirectionUnchanged int8 = 0
	// DirectionUp denotes Close > Open, even when Body rounds to positive zero.
	DirectionUp int8 = 1
)

// Result carries a complete detached batch of index-aligned morphology values.
// It implements the structural core.Nilable interface without depending on graph storage.
//
// Implementation:
//   - Stage 1: Analyze or AnalyzeOHLC delegates validation and computation to the slice facade.
//   - Stage 2: on success, transfer ownership of the existing output slice to Shapes.
//   - Stage 3: expose nil-safe indexed queries and independent copies without recomputation.
//
// Behavior highlights:
//   - One row per input index, including missing and flat rows; no compaction.
//   - A successful empty result is non-nil, with non-nil empty Shapes.
//   - The zero Result value is a non-nil empty object with nil Shapes when addressed.
//
// Inputs:
//   - Created by Analyze or AnalyzeOHLC; callers may also construct or edit their own values.
//
// Returns:
//   - Shapes is caller-owned; no retained source buffers or hidden metadata.
//
// Errors:
//   - Analyze and AnalyzeOHLC return a nil *Result on any error.
//   - At returns ErrNilResult or ErrIndex; it does not reinterpret a masked row as an error.
//
// Determinism:
//   - Rows preserve the original input order and the three independently rounded ratios.
//
// Complexity:
//   - O(n) storage for n shapes plus a constant-size slice header.
//
// Notes:
//   - Read-only concurrent queries are safe; concurrent mutation of Shapes is unsupported.
//   - Direct caller modifications are not revalidated or certified by the query methods.
//
// Nilability:
//   - IsNil, Len, At and Clone are defined for a nil *Result.
//
// AI-Hints:
//   - Never use IsNil to infer coverage, or Len to count measurable observations.
//   - Preserve missing rows for joins; use Clone rather than copying only the slice header.
type Result struct {
	// Shapes contains the detached result rows in original index order.
	// Mutating these values changes only the caller's artifact, not any input price or other call.
	Shapes []Shape
}

// IsNil reports whether the receiver pointer is nil.
// It satisfies core.Nilable, including typed-nil values stored in an interface.
//
// Implementation:
//   - Compare the pointer without dereferencing it or inspecting Shapes.
//
// Returns:
//   - true iff r == nil; false for a non-nil empty or all-masked result.
//
// Determinism:
//   - Pure pointer comparison, no state or side effects.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// AI-Hints:
//   - A non-nil empty artifact is a successful result, not a typed-nil receiver.
func (r *Result) IsNil() bool {
	return r == nil
}

// Len returns the number of index slots in the artifact, not the number of defined shapes.
// It is safe for a nil receiver and includes missing and flat observations.
//
// Implementation:
//   - Return zero for nil; otherwise read the current slice length.
//
// Returns:
//   - int: len(Shapes), or zero for nil.
//
// Determinism:
//   - No traversal or cached count; the current caller-owned slice determines the answer.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Use IsNil to distinguish a nil receiver from a successful empty result.
//
// AI-Hints:
//   - Do not use Len as a count of eligible morphology features.
func (r *Result) Len() int {
	if r == nil {
		return 0
	}
	return len(r.Shapes)
}

// At returns one shape by its original zero-based slot index.
// It preserves the distinction between a valid query of a missing row and a query failure.
//
// Implementation:
//   - Stage 1: reject a nil receiver.
//   - Stage 2: check both index bounds against the current slice length.
//   - Stage 3: return a value copy, including any presence/readiness flags.
//
// Inputs:
//   - index: original zero-based slot; negative indices are not supported.
//
// Returns:
//   - Shape: copied row, or Shape{} on error; no alias or new buffer.
//
// Errors:
//   - ErrNilResult: nil receiver, before checking index.
//   - ErrIndex: index outside [0,len(Shapes)).
//
// Determinism:
//   - Direct slice indexing; a masked row is successful and returns Shape{}.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Caller-modified rows are returned as-is; this is not a validation API.
//
// AI-Hints:
//   - Check the error before interpreting Valid=false as a feed gap.
func (r *Result) At(index int) (Shape, error) {
	if r == nil {
		return Shape{}, ErrNilResult // Pointer admission precedes the index domain.
	}
	if index < 0 || index >= len(r.Shapes) {
		return Shape{}, ErrIndex // Protect both ends, even for empty or caller-edited slices.
	}
	return r.Shapes[index], nil // Copy the value; no reference to a row is exposed.
}

// Clone returns an independent copy of the current result artifact.
// It preserves the nil-versus-empty slice distinction and all stored value bits.
//
// Implementation:
//   - Stage 1: return nil for a nil receiver.
//   - Stage 2: preserve a nil Shapes slice; otherwise allocate exactly its length.
//   - Stage 3: copy values in original order and publish the independent result.
//
// Returns:
//   - *Result: detached copy, or nil for a nil receiver.
//
// Determinism:
//   - Copies current stored values without arithmetic, validation, or sorting.
//
// Complexity:
//   - Time O(n), Space O(n) for n rows; O(1) for nil or empty results.
//
// Notes:
//   - The cloned slice never retains the original backing array, even when empty.
//   - Caller mutation during Clone is unsupported.
//
// AI-Hints:
//   - A shallow struct copy aliases Shapes; use Clone for independent mutable artifacts.
func (r *Result) Clone() *Result {
	if r == nil {
		return nil // Preserve a typed-nil result.
	}
	clone := &Result{} // Keep nil Shapes for a caller-created zero Result.
	if r.Shapes != nil {
		clone.Shapes = make([]Shape, len(r.Shapes)) // Detach even a non-nil zero-length view.
		copy(clone.Shapes, r.Shapes)                // Shape has only value fields, so this is a deep row copy.
	}
	return clone
}
