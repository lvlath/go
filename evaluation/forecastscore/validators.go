// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package forecastscore admits configuration and every available probability.
// This file separates resource checks and error precedence from accumulation.
package forecastscore

import (
	"context"
	"math"
)

const (
	// rowPollInterval bounds logical rows between cancellation observations in both passes.
	rowPollInterval = 256
	// binPollInterval bounds logical bins between cancellation observations on each side.
	binPollInterval = 64
	// minBins admits one global reliability interval, including both endpoints.
	minBins = 1
	// These fixed payload envelopes include both sides, slice element padding,
	// wide integer headers and word payload, not runtime allocator overhead.
	// On 32/64-bit gc, one published Bin is at most 40 bytes and one private
	// bin accumulator at most 48 bytes; 1137 bits require at most 144 word bytes.
	// The per-side allowance also covers word growth slack.
	// Round the logical bit bound upward to full 64-bit words, which also bounds
	// 32-bit word storage. Include eight words for arithmetic growth slack and ample headers.
	maxWordBits         = 64
	maxWordBytes        = maxWordBits / 8
	wordGrowthSlack     = 8
	maxProbabilityWords = (maxProbabilitySumBits + maxWordBits - 1) / maxWordBits
	maxSquaredWords     = (maxSquaredSumBits + maxWordBits - 1) / maxWordBits
	binDescriptors      = 128
	binSidePayload      = binDescriptors + (maxProbabilityWords+wordGrowthSlack)*maxWordBytes
	// Fixed workspace includes the two wide totals per side, integer scratch,
	// rational operands/reduction temporaries and scalar/result descriptors.
	// This is conservative payload admission, not a cap on math/big internals.
	// Allow wide word payload for integer/rational temporaries, including division
	// scratch, and an independent descriptor envelope. This bounds logical admission
	// conservatively; cumulative allocation traffic is not a live-byte promise.
	workspaceWideSlots   = 128
	workspaceDescriptors = 16 * 1024
	fixedPayload         = workspaceDescriptors + workspaceWideSlots*(maxSquaredWords+wordGrowthSlack)*maxWordBytes
	// A bool occupies one byte on the supported gc targets.
	includedBytes = 1
	maxInt        = int(^uint(0) >> 1)
)

// validateShape admits the explicit histogram size and combined payload range.
// Its ordering ensures malformed configuration wins over any later row error.
// Implementation: bound bins first, then reserve the fixed/per-bin envelope
// and compare the row count against remaining representable bytes.
// Inputs: bins, requested interval count; n, actual nonnegative slice length.
// Returns: nil for admitted sizes, without allocating.
// Errors: ErrBins first, ErrSize if the combined payload cannot fit int.
// Determinism: independent of values, masks and heap availability.
// Complexity: O(1) time and space.
// Notes: MaxBins bounds the fixed arithmetic below even on 32-bit int;
// the multiplication/addition stays below 1 MiB, well below MaxInt32.
// AI-Hints: do not fabricate oversized slices to exercise resource guards.
func validateShape(bins, n int) error {
	// Check the explicit histogram count before using it in any arithmetic.
	if bins < minBins || bins > MaxBins {
		return ErrBins
	}
	// Account for both independent histograms and bounded wide workspace.
	reserved := fixedPayload + 2*bins*binSidePayload
	// Subtract the admitted fixed cost before comparing n, avoiding overflow.
	if n > (maxInt-reserved)/includedBytes {
		return ErrSize
	}
	return nil
}

// validateProbability checks one available probability in sentinel order.
// It is never called on a masked payload.
// Inputs: p, one binary64 probability; index and field, diagnostic coordinates.
// Returns: nil for finite p in [0,1], including signed zero.
// Errors: ErrNaNInf before ErrProbability, wrapped with row and field identity.
// Determinism: exact binary64 classification, no tolerance or clipping.
// Complexity: O(1) time and space on valid input.
func validateProbability(p float64, index int, field string) error {
	// A NaN cannot be reliably classified by ordered interval comparisons.
	if math.IsNaN(p) || math.IsInf(p, 0) {
		return fieldError(index, field, ErrNaNInf)
	}
	// Only finite represented values inside the closed unit interval are legal.
	if p < 0 || p > 1 {
		return fieldError(index, field, ErrProbability)
	}
	return nil
}

// validateRows performs complete preflight in original index order.
// Availability flags are consulted before reading their probability payloads.
// Implementation: poll every row block, then check Model followed by Baseline.
// Inputs: usable context and read-only rows; all shape checks have passed.
// Returns: nil only when all available forecasts are admitted.
// Errors: first observed cancellation or first malformed available probability.
// Determinism: ascending row index, then Model, then Baseline.
// Complexity: O(n) time, O(1) auxiliary space; no result allocation.
// AI-Hints: EventValid must not suppress validation of either forecast.
func validateRows(ctx context.Context, rows []BinaryRow) error {
	for i := range rows {
		// Poll before row zero and every subsequent logical block.
		if i%rowPollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		// Borrow the row by address rather than copying masked numeric payloads.
		row := &rows[i]
		// Check the candidate first, even if the target or reference is absent.
		if row.ModelValid {
			if err := validateProbability(row.Model, i, "Model"); err != nil {
				return err
			}
		}
		// Check the reference independently; a missing candidate is not an exemption.
		if row.BaselineValid {
			if err := validateProbability(row.Baseline, i, "Baseline"); err != nil {
				return err
			}
		}
	}
	return nil
}
