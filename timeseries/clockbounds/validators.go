// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds validates original-order, causally available probe evidence.
// This file owns admission, cancellation and the shared rejection policy.
package clockbounds

import (
	"context"
	"errors"
	"fmt"
)

// probeClass is the mutually exclusive disposition of a structurally admitted row.
// It is not a validation state or a public result status.
type probeClass uint8

const (
	probeUsed    probeClass = iota // Both inclusive filters admitted this row.
	probeTooOld                    // Receipt age failed, regardless of RTT.
	probeTooSlow                   // RTT failed after receipt age passed.
)

// probeErrorFormat retains the original row coordinate while wrapping its sentinel.
// Its text is diagnostic only; errors.Is remains the classification protocol.
const probeErrorFormat = "probe[%d]: %w"

// checkContext polls the caller's cancellation without consulting system time.
// It retains the standard context error and any distinct cancellation cause.
// Implementation:
//   - Stage 1: read Err once on the active path and return immediately when nil.
//   - Stage 2: inspect Cause only after observing cancellation; preserve distinct causes.
//
// Behavior highlights:
//   - No wrapper allocation on the active path or when Err already identifies the cause.
//
// Inputs:
//   - ctx: previously admitted non-nil context.
//
// Returns:
//   - error: nil while active, otherwise the context error, joined with a distinct cause.
//
// Errors:
//   - The original context error and distinct caller cause remain classifiable via errors.Is.
//
// Determinism:
//   - The caller controls when a poll observes cancellation; the kernel never sets a deadline.
//
// Complexity:
//   - O(1) per standard active-context poll; canceled paths additionally inspect the error chain.
//
// Notes:
//   - Arbitrary custom context and error implementations may have their own execution costs.
//
// AI-Hints:
//   - Do not use Cause in place of Err; custom causes can obscure context.Canceled.
func checkContext(ctx context.Context) error {
	// The active path never queries the cause or constructs an error wrapper.
	err := ctx.Err()
	if err == nil {
		return nil
	}
	// Preserve both identities when the caller attached a distinct reason.
	// Cause may invoke Err again for custom contexts; this is not a new scan checkpoint.
	if cause := context.Cause(ctx); cause != nil && !errors.Is(err, cause) {
		return errors.Join(err, cause)
	}
	return err
}

// validateAdmission admits the call before either linear scan.
// The first failure follows context, policy, then complete input count.
// Implementation:
//   - Stage 1: reject nil context and observe initial cancellation.
//   - Stage 2: validate all explicit policy bounds before reading the input count.
//   - Stage 3: enforce the complete-slice resource ceiling.
//
// Behavior highlights:
//   - Nil and empty slices are legal; no normalization or defaulting is performed.
//
// Inputs:
//   - ctx: context interface; probes: borrowed slice; opts: explicit value-copy policy.
//
// Returns:
//   - error: nil if call-level admission succeeds.
//
// Errors:
//   - ErrNilContext, context errors, ErrOptions or ErrResource in that order.
//
// Determinism:
//   - Fixed gate sequence; no element is inspected here.
//
// Complexity:
//   - Time O(1), Space O(1) on valid admission.
//
// AI-Hints:
//   - Do not allocate a filtered slice or arithmetic workspace before complete admission.
func validateAdmission(ctx context.Context, probes []Probe, opts Options) error {
	// Guard the interface before invoking any context methods.
	if ctx == nil {
		return ErrNilContext
	}
	// Cancellation takes precedence over every policy and shape error.
	if err := checkContext(ctx); err != nil {
		return err
	}
	// Validate each explicit limit without introducing a fallback policy.
	if opts.AtNS < 0 || opts.MaxAgeNS < 0 || opts.MaxRTTNS <= 0 ||
		opts.DriftPPB >= ppbScale || opts.MinProbes < 1 || opts.MinProbes > MaxProbes {
		return ErrOptions
	}
	// The complete length includes every eventual filter rejection.
	if len(probes) > MaxProbes {
		return ErrResource
	}
	return nil
}

// validateProbe admits one row against its immediate predecessor and cutoff.
// Shape is checked before future availability, which precedes delivery order.
// Implementation:
//   - Stage 1: check local clock inequalities, remote stamp and positive aligned quantum.
//   - Stage 2: compare actual availability with the explicit cutoff.
//   - Stage 3: verify positive sequence and order relative to the preceding row.
//
// Behavior highlights:
//   - Equal availability and skipped sequence IDs are legal; duplicate IDs are not.
//
// Inputs:
//   - p, previous: scalar current and predecessor rows; predecessor is ignored at index zero.
//   - i: original zero-based coordinate; atNS: admitted nonnegative cutoff in ns.
//
// Returns:
//   - error: nil for an admitted row, otherwise a wrapped sentinel with original index.
//
// Errors:
//   - ErrProbe, ErrFuture, ErrOrder, in that fixed order within a row.
//
// Determinism:
//   - Only the current row and original predecessor determine the classification.
//
// Complexity:
//   - Time O(1), Space O(1) on valid rows.
//
// AI-Hints:
//   - A filtered row must still satisfy all three gates; never sort by send time.
func validateProbe(p, previous Probe, i int, atNS int64) error {
	// The chained local inequalities prove nonnegativity of every local coordinate.
	// Short-circuit before modulo so a nonpositive quantum cannot cause division by zero.
	if p.SentNS < 0 || p.ReceivedNS < p.SentNS || p.AvailableNS < p.ReceivedNS ||
		p.StampNS < 0 || p.QuantumNS <= 0 || p.StampNS%p.QuantumNS != 0 {
		return fmt.Errorf(probeErrorFormat, i, ErrProbe)
	}
	// Reject future evidence even when it would later fail age or RTT admission.
	// This gate also completes the proof that both filter subtractions fit int64.
	if p.AvailableNS > atNS {
		return fmt.Errorf(probeErrorFormat, i, ErrFuture)
	}
	// First-row sequence must be positive; subsequent delivery keys must increase.
	// Send order is intentionally unconstrained for concurrent requests.
	if p.Sequence == 0 || (i > 0 &&
		(p.Sequence <= previous.Sequence || p.AvailableNS < previous.AvailableNS)) {
		return fmt.Errorf(probeErrorFormat, i, ErrOrder)
	}
	return nil
}

// classifyProbe assigns exactly one disposition to a fully admitted row.
// The same policy is reused during counting and interval reduction.
// Implementation:
//   - Stage 1: test receipt age against MaxAgeNS.
//   - Stage 2: only for nonstale rows, test round-trip duration against MaxRTTNS.
//   - Stage 3: admit a row satisfying both inclusive bounds.
//
// Inputs:
//   - p, opts: fully validated probe and policy; no independent admission is performed.
//
// Returns:
//   - probeClass: probeTooOld, probeTooSlow or probeUsed.
//
// Errors:
//   - None; clock shape and subtraction safety are established by admission.
//
// Determinism:
//   - Age always wins a double rejection; equality always passes the corresponding filter.
//
// Complexity:
//   - Time O(1), Space O(1), no allocations.
//
// AI-Hints:
//   - Do not change age to AtNS-AvailableNS or evaluate RTT before age.
func classifyProbe(p Probe, opts Options) probeClass {
	// Admission proves 0 <= ReceivedNS <= AtNS, so this subtraction fits int64.
	if opts.AtNS-p.ReceivedNS > opts.MaxAgeNS {
		return probeTooOld
	}
	// Admission proves 0 <= SentNS <= ReceivedNS, so RTT also fits int64.
	if p.ReceivedNS-p.SentNS > opts.MaxRTTNS {
		return probeTooSlow
	}
	return probeUsed
}

// scanProbes validates the entire original slice and counts dispositions.
// It prepares only scalar metadata and never computes an interval.
// Implementation:
//   - Stage 1: poll at each original block boundary and validate the current row.
//   - Stage 2: count exactly one disposition under the fixed filter policy.
//   - Stage 3: advance the predecessor even for rejected rows.
//
// Behavior highlights:
//   - No interval arithmetic or wide allocation occurs during admission.
//
// Inputs:
//   - ctx, opts: admitted context and policy; probes: read-only original slice.
//   - result: private scalar accumulator, with zero counters on entry.
//
// Returns:
//   - error: nil after complete admission; result counts then partition the entire slice.
//
// Errors:
//   - Observed cancellation or the first detected original-index validation failure.
//
// Determinism:
//   - Original-index scan; neither rejected rows nor sequence gaps change coordinates.
//
// Complexity:
//   - Time O(n), Space O(1); no masks or copies of the source are allocated.
//
// Notes:
//   - Counters may be partially populated internally on error; the facade discards them.
//
// AI-Hints:
//   - A later invalid row must outrank any possible arithmetic failure in an earlier row.
func scanProbes(ctx context.Context, probes []Probe, opts Options, result *Result) error {
	var previous Probe // No predecessor is used at index zero.
	for i, p := range probes {
		// Poll before each block of original rows, not only accepted observations.
		if i%pollInterval == 0 {
			if err := checkContext(ctx); err != nil {
				return err
			}
		}
		// Reject the first invalid row before computing any wide endpoint.
		if err := validateProbe(p, previous, i, opts.AtNS); err != nil {
			return err
		}
		// Count one and only one disposition; total count is bounded by MaxProbes.
		switch classifyProbe(p, opts) {
		case probeTooOld:
			result.TooOld++
		case probeTooSlow:
			result.TooSlow++
		case probeUsed:
			result.Used++
		}
		// Even rejected evidence participates in the next row's order check.
		previous = p
	}
	return nil
}
