//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Clock evidence replay: a causal diagnostic audit of two displayed market books.
// Profile: Focused (clockbounds, asof, orderbook, forecastscore); owner: W01.
// The engineered observations represent two independently identified clock epochs;
// they are not exchange captures, trading recommendations or evidence of forecast skill.
// Run from the module root: go run ./examples/clock_evidence.go
// AI-Hints: preserve the availability cutoff and epoch; never reissue history after recalibration.
package main

import (
	"context"
	"errors"
	"fmt"
	"math/big"
	"os"
	"slices"

	"github.com/lvlath/go/evaluation/forecastscore"
	"github.com/lvlath/go/market/orderbook"
	"github.com/lvlath/go/timeseries/asof"
	"github.com/lvlath/go/timeseries/clockbounds"
)

const (
	labelHorizonNS = 10 * nsPerMS   // Fixed issue-to-outcome horizon.
	labelDelayNS   = 5 * nsPerMS    // Additional fixed label delivery lag.
	nsPerMS        = 1_000_000      // Exact unit conversion for the engineered replay.
	probeQuantum   = 10 * nsPerMS   // Remote probe stamps are rounded down to 10 ms.
	bookQuantum    = nsPerMS        // Book event stamps are rounded down to 1 ms.
	freshnessNS    = 60 * nsPerMS   // Entire possible local event interval must satisfy this window.
	maxProbeAgeNS  = 1000 * nsPerMS // Probe age policy is separate from book freshness.
	maxProbeRTTNS  = 40 * nsPerMS   // Inclusive transport admission for timing probes.
	minProbes      = 2              // Require at least two accepted observations per epoch.
	fixedDriftPPB  = 0              // Explicit constant-offset assumption for this synthetic experiment.
	bookDepth      = 3              // Full displayed three-level snapshots; no queue inference.
	scoreBins      = 4              // Fixed probability histogram before observing labels.
	baselineP      = 0.5            // Frozen reference prediction independent of timing evidence.
	positiveP      = 0.75           // Frozen illustrative rule for positive displayed imbalance.
	negativeP      = 0.25           // Frozen illustrative rule for negative displayed imbalance.
	noBook         = 0              // Book IDs are positive; zero is an absent selection, not a price.
	noProbe        = -1             // No available receipt in the original probe prefix.
	epochA         = "A"            // Independently certified continuous source epoch.
	epochB         = "B"            // Reboot/reset: local coordinates cannot be compared with epoch A.
)

// bookDelivery carries source timing and a validated displayed-depth payload.
// Raw remote time is never passed to a local as-of query as an exact event coordinate.
type bookDelivery struct {
	id                           int
	epoch                        string
	stampNS, recvNS, availableNS int64
	metrics                      orderbook.Metrics
}

// decision identifies one scheduled issue on a specific local clock epoch.
// The string epoch is part of identity because a reboot resets the local axis.
type decision struct {
	epoch string
	atNS  int64
}

// decisionEvidence retains the immutable information set for an issued opportunity.
// A missing book is represented by an explicit mask; the unused probability is not consumed.
type decisionEvidence struct {
	cut                 decision
	clock               clockbounds.Result
	latestProbe, bookID int
	localLow, localHigh int64
	valid               bool
	probability         float64
}

// outcome identifies a matured binary label on the same epoch and decision.
// Horizon and availability remain independent of the model's readiness.
type outcome struct {
	cut                    decision
	horizonNS, availableNS int64
	event                  bool
}

// newProbe converts the small, exact millisecond fixture into admitted nanosecond fields.
// The caller retains source sequence and actual decoder availability separately.
func newProbe(sequence uint64, sent, received, available, stamp int64) clockbounds.Probe {
	return clockbounds.Probe{Sequence: sequence, SentNS: sent * nsPerMS,
		ReceivedNS: received * nsPerMS, AvailableNS: available * nsPerMS,
		StampNS: stamp * nsPerMS, QuantumNS: probeQuantum}
}

// buildBooks admits complete displayed snapshots and verifies their exact imbalance.
// Stage 1: build explicit ranked levels; stage 2: Analyze; stage 3: retain the exact features.
// The fixture provides independent event-source identity and actual delivery coordinates.
func buildBooks(ctx context.Context) ([]bookDelivery, error) {
	bidsA := []orderbook.Level{{PriceTick: 10000, VolumeLots: 12}, {PriceTick: 9999, VolumeLots: 8}, {PriceTick: 9998, VolumeLots: 4}}
	asksA := []orderbook.Level{{PriceTick: 10002, VolumeLots: 4}, {PriceTick: 10003, VolumeLots: 5}, {PriceTick: 10004, VolumeLots: 3}}
	bidsB := []orderbook.Level{{PriceTick: 10001, VolumeLots: 4}, {PriceTick: 10000, VolumeLots: 5}, {PriceTick: 9999, VolumeLots: 3}}
	asksB := []orderbook.Level{{PriceTick: 10003, VolumeLots: 12}, {PriceTick: 10004, VolumeLots: 8}, {PriceTick: 10005, VolumeLots: 4}}
	// Availability is supplied by the adapter after complete book assembly and receipt;
	// inspecting a stored fixture is not an issue-time read.
	rows := []bookDelivery{
		{id: 1, epoch: epochA, stampNS: 200 * nsPerMS, recvNS: 185 * nsPerMS, availableNS: 190 * nsPerMS},
		{id: 2, epoch: epochA, stampNS: 245 * nsPerMS, recvNS: 227 * nsPerMS, availableNS: 228 * nsPerMS},
	}
	for i, sides := range []struct{ bids, asks []orderbook.Level }{{bidsA, asksA}, {bidsB, asksB}} {
		snapshot, err := orderbook.Analyze(ctx, sides.bids, sides.asks, bookDepth)
		if err != nil {
			return nil, fmt.Errorf("book %d: %w", rows[i].id, err)
		}
		metrics, err := snapshot.Metrics()
		if err != nil {
			return nil, err
		}
		// Both exact signed ratios are independently known from the fixture totals 24/12 and 12/24.
		expected := big.NewRat(1, 3)
		if i == 1 {
			expected.Neg(expected)
		}
		if metrics.Imbalance == nil || metrics.Imbalance.Cmp(expected) != 0 || metrics.Depth != bookDepth {
			return nil, fmt.Errorf("book %d: unexpected exact imbalance", rows[i].id)
		}
		rows[i].metrics = metrics
	}
	return rows, nil
}

// estimateAt consumes only the certified append-ordered available prefix of one epoch.
// asof selects the latest receipt on the local axis; its winner is diagnostic evidence,
// not permission to use a future suffix or to discard other accepted probes.
// Time O(n), including the caller-owned observation conversion, space O(n) for asof input.
func estimateAt(ctx context.Context, probes []clockbounds.Probe, cut decision) (clockbounds.Result, int, error) {
	// Stop at the first unavailable delivery. The adapter certifies append-order before replay.
	end := 0
	for end < len(probes) && probes[end].AvailableNS <= cut.atNS {
		end++
	}
	prefix := probes[:end]
	opts := clockbounds.Options{AtNS: cut.atNS, MaxAgeNS: maxProbeAgeNS, MaxRTTNS: maxProbeRTTNS,
		DriftPPB: fixedDriftPPB, MinProbes: minProbes}
	clock, err := clockbounds.Estimate(ctx, prefix, opts)
	if err != nil {
		return clockbounds.Result{}, noProbe, err
	}
	// The observation event coordinate is physical receipt, not a remote stamp or decoder time.
	// This fixture has distinct availability keys. For general equal-availability batches,
	// asof requires its own stricter (availability, receipt, revision) order; never sort or
	// change delivery identities to repair an incompatible batch.
	observations := make([]asof.Observation, len(prefix))
	for i, p := range prefix {
		observations[i] = asof.Observation{EventNS: p.ReceivedNS, AvailableNS: p.AvailableNS,
			Revision: p.Sequence, Valid: true}
	}
	joined, err := asof.JoinAt(ctx, observations, cut.atNS, asof.Options{MaxAgeNS: maxProbeAgeNS,
		MaxObservations: clockbounds.MaxProbes, MaxQueries: 1})
	if err != nil {
		return clockbounds.Result{}, noProbe, err
	}
	match, exists := joined.At(0)
	if !exists {
		return clockbounds.Result{}, noProbe, errors.New("missing asof query cell")
	}
	if match.Status == asof.Missing || match.Status == asof.Stale {
		return *clock, noProbe, nil
	}
	if match.Status != asof.Ready || match.Index < 0 || match.Index >= len(prefix) ||
		prefix[match.Index].AvailableNS > cut.atNS {
		return clockbounds.Result{}, noProbe, errors.New("invalid receipt witness")
	}
	return *clock, match.Index, nil
}

// translateBucket projects the whole remote event bucket to local time with wide arithmetic.
// This replay has a separately assumed constant offset throughout an epoch, hence the
// additional event-to-receipt and receipt-to-decision drift allowance is exactly zero.
// Nonzero or unknown drift requires a separately proved bound, never this zero shortcut.
func translateBucket(book bookDelivery, bounds clockbounds.Result) (int64, int64, error) {
	// Widen before adding the quantum or subtracting signed offset endpoints.
	lo := new(big.Int).Sub(big.NewInt(book.stampNS), big.NewInt(bounds.UpperNS))
	hi := new(big.Int).Add(big.NewInt(book.stampNS), big.NewInt(bookQuantum-1))
	hi.Sub(hi, big.NewInt(bounds.LowerNS))
	if !lo.IsInt64() || !hi.IsInt64() {
		return 0, 0, clockbounds.ErrRange
	}
	return lo.Int64(), hi.Int64(), nil
}

// issue replays a scheduled decision without reading its eventual outcome.
// Stage 1: estimate clock evidence; stage 2: admit only complete fresh book intervals;
// stage 3: publish the frozen diagnostic rule using the last eligible delivery in source order.
// Time O(p+b), space O(p) for the explicit asof adapter, where p probes and b books are inspected.
func issue(ctx context.Context, probes []clockbounds.Probe, books []bookDelivery, cut decision) (decisionEvidence, error) {
	bounds, latest, err := estimateAt(ctx, probes, cut)
	if err != nil {
		return decisionEvidence{}, err
	}
	out := decisionEvidence{cut: cut, clock: bounds, latestProbe: latest, bookID: noBook}
	if bounds.Status != clockbounds.Bounded {
		return out, nil // Preserve timing diagnostics; withhold the dependent feature.
	}
	for _, book := range books {
		// Different epochs and not-yet-delivered books must not contribute any payload.
		if book.epoch != cut.epoch || book.availableNS > cut.atNS {
			continue
		}
		lo, hi, err := translateBucket(book, bounds)
		if err != nil {
			return decisionEvidence{}, err
		}
		// Admit only a full interval within freshness and known receipt, never mere overlap.
		// The small nonnegative fixture cut and fixed freshness allow safe subtraction.
		if lo < max(int64(0), cut.atNS-freshnessNS) || hi > book.recvNS || book.recvNS > book.availableNS || lo > hi {
			continue
		}
		out.bookID, out.localLow, out.localHigh, out.valid = book.id, lo, hi, true
		// The latest admitted delivery wins; the probabilities are a fixed demonstration rule.
		out.probability = baselineP
		if book.metrics.Imbalance.Sign() > 0 {
			out.probability = positiveP
		} else if book.metrics.Imbalance.Sign() < 0 {
			out.probability = negativeP
		}
	}
	return out, nil
}

// scoreReplay pairs frozen issue artifacts with separately matured outcomes.
// It reports independent availability and shared paired rows, never imputing missing forecasts.
// The fixture's per-epoch cutoffs are explicit; its five labels are engineered, not trained.
func scoreReplay(ctx context.Context, decisions []decisionEvidence, outcomes []outcome) (forecastscore.Result, error) {
	if len(decisions) != len(outcomes) {
		return forecastscore.Result{}, errors.New("decision/target count mismatch")
	}
	rows := make([]forecastscore.BinaryRow, len(decisions))
	for i, issued := range decisions {
		target := outcomes[i]
		if issued.cut != target.cut || target.horizonNS != issued.cut.atNS+labelHorizonNS || target.availableNS < target.horizonNS {
			return forecastscore.Result{}, fmt.Errorf("row %d: target identity or maturation mismatch", i)
		}
		// Epoch-local evaluation cutoffs are intentionally independent of the issue cut.
		cutoff := int64(300 * nsPerMS)
		if issued.cut.epoch == epochB {
			cutoff = 100 * nsPerMS
		}
		rows[i] = forecastscore.BinaryRow{Model: issued.probability, ModelValid: issued.valid,
			Baseline: baselineP, BaselineValid: true, Event: target.event,
			EventValid: target.horizonNS <= cutoff && target.availableNS <= cutoff}
	}
	return forecastscore.ScoreBinary(ctx, rows, scoreBins)
}

// verifyIssued checks the independently derived timing and book-selection witnesses.
// It reports original decision coordinates only after validating each complete artifact.
func verifyIssued(issued []decisionEvidence) error {
	// Golden results are derived from raw stamps and the independently specified freshness limits.
	wantBounds := [][2]int64{{0, 0}, {20 * nsPerMS, 50*nsPerMS - 1}, {20 * nsPerMS, 50*nsPerMS - 1},
		{20 * nsPerMS, 40*nsPerMS - 1}, {80 * nsPerMS, 100*nsPerMS - 1}}
	wantProbe := []int{noProbe, 1, 1, 2, 1}
	wantBook := []int{noBook, 1, noBook, 2, noBook}
	wantLocal := [][2]int64{{0, 0}, {150*nsPerMS + 1, 181*nsPerMS - 1}, {0, 0}, {205*nsPerMS + 1, 226*nsPerMS - 1}, {0, 0}}
	if len(issued) != len(wantBounds) {
		return errors.New("unexpected scheduled decision count")
	}
	for i, row := range issued {
		wantStatus := clockbounds.Bounded
		if i == 0 {
			wantStatus = clockbounds.Insufficient
		}
		if row.clock.Status != wantStatus || row.clock.LowerNS != wantBounds[i][0] || row.clock.UpperNS != wantBounds[i][1] ||
			row.latestProbe != wantProbe[i] || row.bookID != wantBook[i] || row.valid != (wantBook[i] != noBook) ||
			row.localLow != wantLocal[i][0] || row.localHigh != wantLocal[i][1] {
			return fmt.Errorf("issue %d: unexpected evidence %+v", i, row)
		}
		fmt.Printf("epoch=%s at_ns=%d probe_index=%d clock=%d offset_ns=[%d,%d] book=%d local_ns=[%d,%d] ready=%t\n",
			row.cut.epoch, row.cut.atNS, row.latestProbe, row.clock.Status, row.clock.LowerNS, row.clock.UpperNS,
			row.bookID, row.localLow, row.localHigh, row.valid)
	}
	return nil
}

// checkCausalReplay changes only a future suffix and tests both illegal full-input paths.
// A previously issued result must remain identical, and no cross-epoch merge is admitted.
func checkCausalReplay(ctx context.Context, probesA, probesB []clockbounds.Probe, books []bookDelivery, first decisionEvidence, late decision) error {
	// Mutate the future suffix's stamp and delivery time; neither may affect the first ready decision.
	changed := slices.Clone(probesA)
	changed[2].StampNS += 100 * nsPerMS
	changed[2].AvailableNS += 40 * nsPerMS
	replayed, err := issue(ctx, changed, books, first.cut)
	if err != nil {
		return fmt.Errorf("replay first issue: %w", err)
	}
	if replayed != first {
		return errors.New("future suffix changed the frozen issue")
	}
	// Supplying the entire suffix to the kernel is an error, not an implicit trim.
	full, err := clockbounds.Estimate(ctx, changed, clockbounds.Options{AtNS: first.cut.atNS, MaxAgeNS: maxProbeAgeNS,
		MaxRTTNS: maxProbeRTTNS, DriftPPB: fixedDriftPPB, MinProbes: minProbes})
	if !full.IsNil() || !errors.Is(err, clockbounds.ErrFuture) {
		return errors.New("future evidence was not rejected atomically")
	}
	// A concatenated reset must fail order at the original boundary even with a large enough cutoff.
	crossEpoch := append(slices.Clone(probesA), probesB...)
	full, err = clockbounds.Estimate(ctx, crossEpoch, clockbounds.Options{AtNS: late.atNS, MaxAgeNS: maxProbeAgeNS,
		MaxRTTNS: maxProbeRTTNS, DriftPPB: fixedDriftPPB, MinProbes: minProbes})
	if !full.IsNil() || !errors.Is(err, clockbounds.ErrOrder) {
		return errors.New("cross-epoch concatenation was not rejected")
	}
	fmt.Println("prefix_unchanged=true future_rejected=true epoch_reset_rejected=true")
	return nil
}

// verifyScore checks coverage and both losses on the independently known common cohort.
// A favorable score is reported as a fixture check, not a claim of statistical skill.
func verifyScore(score forecastscore.Result, opportunities int) error {
	// For paired rows only: errors are 1/4 and 1/4 versus 1/2 and 1/2.
	// Squared means and gain are exactly representable dyadic fractions.
	if score.Rows != opportunities || score.Models != 2 || score.Baselines != 5 || score.Targets != 5 ||
		score.ModelTargets != 2 || score.BaselineTargets != 5 || score.Paired != 2 || !score.Defined ||
		score.Model.Brier != 0.0625 || score.Baseline.Brier != 0.25 || score.Gain != 0.1875 ||
		!slices.Equal(score.Included, []bool{false, true, false, true, false}) {
		return fmt.Errorf("unexpected paired score: %+v", score)
	}
	fmt.Printf("coverage model=%d/%d baseline=%d/%d matured=%d paired=%d mask=%v\n",
		score.Models, score.Rows, score.Baselines, score.Rows, score.Targets, score.Paired, score.Included)
	fmt.Printf("paired_brier model=%.4f baseline=%.4f gain=%.4f\n", score.Model.Brier, score.Baseline.Brier, score.Gain)
	return nil
}

// run executes the complete deterministic audit and checks independent numerical witnesses.
// It fails before PASS if timing, book readiness, prefix invariance or paired scores disagree.
func run() error {
	ctx := context.Background()
	// Epoch A: two available observations at 200 ms, then a physically received but late-decoded probe.
	probesA := []clockbounds.Probe{newProbe(1, 100, 140, 140, 160), newProbe(2, 160, 180, 180, 200), newProbe(3, 190, 200, 220, 220)}
	// Epoch B: independent clock restart and sequence reset; do not concatenate these coordinates.
	probesB := []clockbounds.Probe{newProbe(1, 10, 20, 20, 100), newProbe(2, 30, 40, 40, 120)}
	books, err := buildBooks(ctx)
	if err != nil {
		return err
	}
	cuts := []decision{{epochA, 130 * nsPerMS}, {epochA, 200 * nsPerMS}, {epochA, 215 * nsPerMS},
		{epochA, 230 * nsPerMS}, {epochB, 50 * nsPerMS}}
	issued := make([]decisionEvidence, len(cuts))
	for i, cut := range cuts {
		probes := probesA
		if cut.epoch == epochB {
			probes = probesB
		}
		issued[i], err = issue(ctx, probes, books, cut)
		if err != nil {
			return err
		}
	}
	if err := verifyIssued(issued); err != nil {
		return err
	}
	if err := checkCausalReplay(ctx, probesA, probesB, books, issued[1], cuts[3]); err != nil {
		return err
	}

	// Labels are introduced only after issuing all five frozen predictions.
	// Their fixed 10 ms horizon and later 5 ms delivery are kept even when the feature is absent.
	outcomes := make([]outcome, len(cuts))
	for i, event := range []bool{false, true, true, false, false} {
		outcomes[i] = outcome{cut: cuts[i], horizonNS: cuts[i].atNS + labelHorizonNS,
			availableNS: cuts[i].atNS + labelHorizonNS + labelDelayNS, event: event}
	}
	score, err := scoreReplay(ctx, issued, outcomes)
	if err != nil {
		return err
	}
	if err := verifyScore(score, len(cuts)); err != nil {
		return err
	}

	fmt.Println("PASS clock_evidence")
	return nil
}

// main reports operational failure with a nonzero process exit, after run returns.
// The success marker is emitted by run only after all independent checks pass.
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// Output:
// epoch=A at_ns=130000000 probe_index=-1 clock=1 offset_ns=[0,0] book=0 local_ns=[0,0] ready=false
// epoch=A at_ns=200000000 probe_index=1 clock=3 offset_ns=[20000000,49999999] book=1 local_ns=[150000001,180999999] ready=true
// epoch=A at_ns=215000000 probe_index=1 clock=3 offset_ns=[20000000,49999999] book=0 local_ns=[0,0] ready=false
// epoch=A at_ns=230000000 probe_index=2 clock=3 offset_ns=[20000000,39999999] book=2 local_ns=[205000001,225999999] ready=true
// epoch=B at_ns=50000000 probe_index=1 clock=3 offset_ns=[80000000,99999999] book=0 local_ns=[0,0] ready=false
// prefix_unchanged=true future_rejected=true epoch_reset_rejected=true
// coverage model=2/5 baseline=5/5 matured=5 paired=2 mask=[false true false true false]
// paired_brier model=0.0625 baseline=0.2500 gain=0.1875
// PASS clock_evidence
