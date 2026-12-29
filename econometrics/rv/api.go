// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package rv defines the canonical scheduled-grid variation boundary.
// This file exposes one computation and result projections with identical admission.
package rv

import "context"

// Compute measures exact trailing realized and bipower variation on a regular grid.
// Every scheduled interval retains its original coordinate, including gaps and warmup.
//
// Implementation:
//   - Stage 1: admit the context, explicit options, input size and entire grid/payload.
//   - Stage 2: allocate detached points and advance the two exact rolling sums.
//   - Stage 3: round ready outputs independently and check context before publication.
//
// Behavior highlights:
//   - Window counts returns, not prices, and may exceed len(rows) up to MaxInt.
//   - A gap or reset clears history; Reset applies before the current return.
//   - Exact A and C use units of 2^-2148; B uses c=0x1.921fb54442d18p+0 once.
//   - A gap or warmup publishes four positive zeros; a ready zero is also valid.
//
// Inputs:
//   - ctx: active non-nil context; typed-nil custom implementations are unsupported.
//   - rows: borrowed read-only scheduled intervals with finite observed log returns in fractions.
//   - opts: explicit positive nanosecond cadence and trailing count Window>=2.
//
// Returns:
//   - *VariationResult: caller-owned points, same length and EndNS values as rows.
//   - error: nil on success; every failure returns nil without a successful prefix.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrOptions, ErrNilInput, ErrEmptyInput, ErrLimit in that order.
//   - ErrGrid then ErrNonFinite at each ascending input index during the full pre-scan.
//   - ErrOverflow if a ready publication rounds to infinity, in A, root, B, J order.
//   - ctx.Err() at subsequent documented checkpoints.
//
// Determinism:
//   - Ascending input index; integer updates and nearest-even output rounding.
//   - A valid unchanged prefix has identical points when a valid suffix is appended.
//
// Complexity:
//   - Time O(n) at fixed binary64/MaxRows bounds; up to 52 exact root bisections per ready row.
//   - Space O(n) for detached output plus bounded arithmetic scratch; no Window-sized storage.
//
// Notes:
//   - Independent calls on stable inputs are concurrent-safe; input mutation during a call is not.
//   - No annualization, finite-sample correction, interpolation or forecast fitting is performed.
//
// AI-Hints:
//   - Do not substitute math.Sqrt(Variance); rounded Variance may be zero despite a positive root.
//   - Normalize percent log returns to fractions before admission; never divide by 100 twice.
func Compute(ctx context.Context, rows []Observation, opts Options) (*VariationResult, error) {
	// All input errors must be discovered before allocating any points or rounding windows.
	if err := validate(ctx, rows, opts); err != nil {
		return nil, err
	}
	// Cancellation at the phase boundary must prevent output allocation.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// The kernel receives only admitted rows and returns private points.
	points, err := computeWindows(ctx, rows, opts)
	if err != nil {
		return nil, err
	}
	// Commit the entire artifact only after the last cancellation checkpoint.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &VariationResult{Options: opts, Points: points}, nil
}

// ComputeAt computes the complete grid and returns a detached point at original index i.
// It is a convenience for callers that need one scheduled coordinate without keeping the result.
//
// Implementation:
//   - Stage 1: delegate the entire input and arithmetic contract to Compute.
//   - Stage 2: after successful computation, delegate index checking to At.
//   - Stage 3: return the scalar copy and discard the temporary result reference.
//
// Behavior highlights:
//   - An invalid index never masks a malformed grid, cancellation or publication overflow.
//   - Gap and Warmup are successful points, not lookup errors.
//
// Inputs:
//   - ctx, rows, opts: identical to Compute; i: zero-based original input index.
//
// Returns:
//   - Point: detached scheduled point, or Point{} on error.
//
// Errors:
//   - All Compute errors with unchanged precedence; ErrIndex after successful Compute.
//
// Determinism:
//   - Identical to Compute followed by At(i), including binary64 bits.
//
// Complexity:
//   - Time O(n), Space O(n) temporary output plus bounded scratch; not a point-only kernel.
//
// Notes:
//   - Use Compute once and At repeatedly when several coordinates are required.
//
// AI-Hints:
//   - Do not truncate the input at i: that would hide later grid and publication errors.
func ComputeAt(ctx context.Context, rows []Observation, opts Options, i int) (Point, error) {
	// Full computation must precede index validation to preserve error precedence.
	result, err := Compute(ctx, rows, opts)
	if err != nil {
		return Point{}, err
	}
	return result.At(i)
}

// ComputeLast computes the full grid and projects its final scheduled point.
// It simplifies a one-coordinate research snapshot without silently finding an older ready row.
//
// Implementation:
//   - Stage 1: delegate full validation and calculation to Compute.
//   - Stage 2: use VariationResult.Last only after successful computation.
//   - Stage 3: return the scalar point or propagate the canonical error unchanged.
//
// Behavior highlights:
//   - The final point may be Gap or Warmup; no stale-value fallback is allowed.
//
// Inputs:
//   - ctx, rows, opts: the same explicit context, grid and window as Compute.
//
// Returns:
//   - Point: copy of the final scheduled point; Point{} on error.
//
// Errors:
//   - All Compute errors; nil/empty rows retain their distinct admission classes.
//
// Determinism:
//   - Same bits as the last point of a successful Compute result.
//
// Complexity:
//   - Time O(n), Space O(n) temporary output plus bounded scratch.
//
// Notes:
//   - This is a projection, not a streaming or reduced-memory implementation.
//   - If a result is already available, use its O(1) Last method instead.
//
// AI-Hints:
//   - Check Status==Ready before using the numerical fields as observed variation.
func ComputeLast(ctx context.Context, rows []Observation, opts Options) (Point, error) {
	// Preserve the full admission and publication error order, even for empty input.
	result, err := Compute(ctx, rows, opts)
	if err != nil {
		return Point{}, err
	}
	return result.Last()
}
