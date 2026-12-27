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
	// rowPollInterval bounds the number of logical rows between cancellation polls.
	// Each pass checks index zero and then every 256th source index.
	rowPollInterval = 256
	// binPollInterval bounds the number of logical bins between cancellation polls.
	// The rule applies independently to both histograms, including empty intervals.
	binPollInterval = 64
	// minBins is the smallest admitted explicit partition.
	// A single interval includes both endpoints and measures global mean calibration.
	minBins = 1
	// maxWordBits chooses the conservative 64-bit storage word for size accounting.
	// These fixed payload envelopes include both sides, slice element padding,
	// wide integer headers and word payload, not runtime allocator overhead.
	// On 32/64-bit gc, one published Bin is at most 40 bytes and one private
	// bin accumulator at most 48 bytes; 1137 bits require at most 144 word bytes.
	// The per-side allowance also covers word growth slack.
	// Round the logical bit bound upward to full 64-bit words, which also bounds
	// 32-bit word storage. Include eight words for arithmetic growth slack and ample headers.
	maxWordBits = 64
	// maxWordBytes converts the chosen worst-case word width to byte units.
	maxWordBytes = maxWordBits / 8
	// wordGrowthSlack reserves extra backing words in the logical payload envelope.
	// This is not an allocator-specific promise about math/big capacity.
	wordGrowthSlack = 8
	// maxProbabilityWords rounds the probability-sum bit bound up to whole words.
	maxProbabilityWords = (maxProbabilitySumBits + maxWordBits - 1) / maxWordBits
	// maxSquaredWords rounds the larger squared-sum bit bound up to whole words.
	maxSquaredWords = (maxSquaredSumBits + maxWordBits - 1) / maxWordBits
	// binDescriptors reserves published Bin and private binAccumulator descriptors and padding.
	binDescriptors = 128
	// binSidePayload reserves one interval on one side, including wide backing words.
	binSidePayload = binDescriptors + (maxProbabilityWords+wordGrowthSlack)*maxWordBytes
	// workspaceWideSlots reserves a fixed number of wide arithmetic word payloads.
	// Fixed workspace includes the two wide totals per side, integer scratch,
	// rational operands/reduction temporaries and scalar/result descriptors.
	// This is conservative payload admission, not a cap on math/big internals.
	// Allow wide word payload for integer/rational temporaries, including division
	// scratch, and an independent descriptor envelope. This bounds logical admission
	// conservatively; cumulative allocation traffic is not a live-byte promise.
	workspaceWideSlots = 128
	// workspaceDescriptors reserves fixed slice, result and arithmetic descriptors in bytes.
	workspaceDescriptors = 16 * 1024
	// fixedPayload is the conservative non-row, non-bin-dependent logical byte envelope.
	fixedPayload = workspaceDescriptors + workspaceWideSlots*(maxSquaredWords+wordGrowthSlack)*maxWordBytes
	// includedBytes is the logical byte contribution of each original-index mask entry.
	// A bool occupies one byte on the supported gc targets.
	includedBytes = 1
	// maxInt is the largest representable signed int on the current architecture.
	// Use unsigned complement and shift rather than an architecture-specific literal.
	maxInt = int(^uint(0) >> 1)
)

// validateShape admits the explicit histogram size and combined representable payload.
// It rejects invalid dimensions before row inspection or result allocation.
//
// What:
//   - Check the bin ceiling and conservatively reserve both histograms and private workspace.
//
// Why:
//   - Prevent overflow in size arithmetic without allocating a potentially huge result just to
//     validate it.
//
// Implementation:
//   - Stage 1: Reject bins outside the inclusive domain.
//   - Stage 2: Compute the bounded reservation for two sides and the fixed workspace.
//   - Stage 3: Compare the row count with the remaining int-representable byte budget using
//     subtraction before division.
//
// Behavior highlights:
//   - No row payload is examined and no allocation is required.
//   - The reservation is a logical envelope, not a bound on runtime heap traffic or a promise
//     against OOM.
//
// Inputs:
//   - bins: requested positive interval count; n: actual nonnegative length of the input slice.
//
// Returns:
//   - nil if the admitted sizes fit; otherwise a sentinel before any output exists.
//
// Errors:
//   - ErrBins has priority; ErrSize if combined logical payload cannot fit int.
//
// Determinism:
//   - Independent of row values, masks, and machine heap availability.
//
// Complexity:
//   - Time O(1), space O(1); the bin limit bounds every intermediate reservation below 1 MiB
//     even on 32-bit int.
//
// Notes:
//   - The guard uses worst-case widths for Go int at most 64 bits. Allocator rounding and
//     math/big implementation internals are not accounted as an exact live-byte cap.
//
// AI-Hints:
//   - Do not manufacture an invalid slice to reach the defensive overflow branch; do not remove
//     the branch to inflate coverage.
func validateShape(bins, n int) error {
	// Check the explicit histogram count before using it in any arithmetic.
	if bins < minBins || bins > MaxBins {
		return ErrBins // Configuration wins before any payload arithmetic or row access.
	}
	// Account for both independent histograms and bounded wide workspace.
	reserved := fixedPayload + 2*bins*binSidePayload
	// Subtract the admitted fixed cost before comparing n, avoiding overflow.
	if n > (maxInt-reserved)/includedBytes {
		return ErrSize // The combined logical size cannot be represented by int.
	}
	return nil // All dimensions are admitted; no allocation has taken place.
}

// validateProbability checks one available probability in sentinel order.
// The represented binary64 value is admitted without clipping or a tolerance.
//
// What:
//   - Separate nonfinite inputs from finite values outside the closed unit interval.
//
// Why:
//   - A malformed available prediction must be reported even when it cannot contribute to a
//     paired score.
//
// Implementation:
//   - Stage 1: Assume the caller has checked the owning validity flag.
//   - Stage 2: Classify NaN and both infinities before ordered interval comparisons.
//   - Stage 3: Reject a finite out-of-range value or return nil for a legal probability.
//
// Behavior highlights:
//   - Both signs of zero and positive subnormals are valid; NaN cannot pass by unordered
//     comparisons.
//
// Inputs:
//   - p: available binary64 probability; index: original row index; field: owning probability
//     field name.
//
// Returns:
//   - nil on success, otherwise a wrapped sentinel identifying that field.
//
// Errors:
//   - ErrNaNInf before ErrProbability, both wrapped with the original coordinates.
//
// Determinism:
//   - Exact binary64 classification; no epsilon or decimal rounding.
//
// Complexity:
//   - Time O(1), space O(1); error construction occurs only on failure.
//
// Notes:
//   - Callers must never evaluate a masked payload to pass it here.
//
// AI-Hints:
//   - EventValid and the other forecast mask are not permission to skip an available
//     probability.
func validateProbability(p float64, index int, field string) error {
	// A NaN cannot be reliably classified by ordered interval comparisons.
	if math.IsNaN(p) || math.IsInf(p, 0) {
		return fieldError(index, field, ErrNaNInf) // Keep the nonfinite sentinel and coordinates.
	}
	// Only finite represented values inside the closed unit interval are legal.
	if p < 0 || p > 1 {
		return fieldError(index, field, ErrProbability) // Preserve the finite-domain failure.
	}
	return nil // The represented probability is legal, including either sign of zero.
}

// validateRows performs full preflight in the original row order.
// The validation population deliberately exceeds the common scoring population.
//
// What:
//   - Validate every available probability before allocating result buffers.
//
// Why:
//   - Reject corrupt available evidence even on rows later excluded from paired statistics.
//
// Implementation:
//   - Stage 1: Poll context before the first row and each subsequent block of rowPollInterval.
//   - Stage 2: Borrow each row by pointer, gate Model access by ModelValid and check it first.
//   - Stage 3: Gate Baseline access independently and return the first observed error, or nil
//     after the full scan.
//
// Behavior highlights:
//   - No Event payload or masked probability is inspected; no numerical accumulators or output
//     slices are created.
//
// Inputs:
//   - ctx: usable context that passed entry admission; rows: stable read-only slice; shape
//     already admitted.
//
// Returns:
//   - nil when every available probability is admitted; otherwise original context error or
//     wrapped field error.
//
// Errors:
//   - ctx.Err() at block boundaries; ErrNaNInf or ErrProbability in row/field order.
//
// Determinism:
//   - Ascending row indices, Model then Baseline, nonfinite classification before interval
//     classification.
//
// Complexity:
//   - Time O(n), space O(1) auxiliary on successful preflight.
//
// Notes:
//   - A failure terminates preflight, before any result is allocated; concurrent input writes
//     are unsupported.
//
// AI-Hints:
//   - Do not compact to paired rows before validation or copy entire rows simply to inspect
//     flags.
func validateRows(ctx context.Context, rows []BinaryRow) error {
	// Inspect source indices in ascending order; ranging over values would copy payloads.
	for i := range rows {
		// Poll before row zero and every subsequent logical block.
		if i%rowPollInterval == 0 {
			if err := ctx.Err(); err != nil {
				return err // Do not inspect this block after observing cancellation.
			}
		}
		// Borrow the row by address rather than copying masked numeric payloads.
		row := &rows[i]
		// Check the candidate first, even if the target or reference is absent.
		if row.ModelValid {
			if err := validateProbability(row.Model, i, "Model"); err != nil {
				return err // Model failure precedes Baseline at this row.
			}
		}
		// Check the reference independently; a missing candidate is not an exemption.
		if row.BaselineValid {
			if err := validateProbability(row.Baseline, i, "Baseline"); err != nil {
				return err // Preserve the first invalid available field.
			}
		}
	}
	return nil // Preflight succeeded for every available probability.
}
