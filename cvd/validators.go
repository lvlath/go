// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File validators.go defines the allocation-free admission boundary for CVD.
// It fixes argument precedence before any record or output buffer is processed.

package cvd

import (
	"context"
	"fmt"
	"math"
)

// outputBytesPerRecord counts three 64-bit channels and two boolean masks.
// It is the output payload only, excluding slice headers and allocator overhead.
const outputBytesPerRecord = 3*8 + 2

// validate checks public arguments before allocating any output buffers.
// Nil slices have length zero; shape takes precedence over anchor.
// Implementation:
//   - Stage 1: reject absent or already canceled contexts.
//   - Stage 2: validate Method before UnknownPolicy, including empty batches.
//   - Stage 3: check equal lengths, initial anchor and output payload admission.
//
// Behavior highlights:
//   - No record content is read; side and arithmetic checks belong to the ordered kernel.
//
// Inputs:
//   - ctx: context interface; typed-nil custom implementations are not supported.
//   - trades, reset: caller-owned input slices, read only.
//   - opts: caller-selected classification method and unknown policy.
//
// Returns:
//   - error: nil when the batch is structurally admissible.
//
// Errors:
//   - ErrNilContext, ctx.Err(), ErrInvalidOption, ErrShape, ErrAnchor, ErrOverflow,
//     in that order when multiple structural failures coexist.
//
// Determinism:
//   - Fixed argument precedence; no iteration or inference.
//
// Complexity:
//   - Time O(1), Space O(1) on success.
//
// Notes:
//   - The size guard checks integer representability, not available physical memory.
//
// AI-Hints:
//   - Never reject nil slices independently of length or index reset[0] before shape admission.
func validate(ctx context.Context, trades []Trade, reset []bool, opts Options) error {
	if ctx == nil { // A missing interface cannot provide cancellation state.
		return ErrNilContext
	}
	if err := ctx.Err(); err != nil { // Context failures precede every other argument error.
		return err
	}
	if opts.Method < ExchangeAggressor || opts.Method > IntrabarProxy { // No implicit provenance.
		return fmt.Errorf("method %d: %w", opts.Method, ErrInvalidOption)
	}
	if opts.UnknownPolicy > TrackUnknown { // Reject unsupported policy codes.
		return fmt.Errorf("unknown policy %d: %w", opts.UnknownPolicy, ErrInvalidOption)
	}
	if len(trades) != len(reset) { // Nil and non-nil empty slices share length semantics.
		return ErrShape
	}
	if len(trades) > 0 && !reset[0] { // Short circuit makes the empty batch safe.
		return ErrAnchor
	}
	if len(trades) > math.MaxInt/outputBytesPerRecord { // Divide before multiplying to avoid overflow.
		return ErrOverflow
	}
	return nil // The kernel may allocate detached channels and scan input records.
}
