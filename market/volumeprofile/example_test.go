// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile_test demonstrates operational execution-volume workflows.
// The tapes are deterministic, market-unit-realistic synthetic fixtures, not historical exchange records.
// AI-Hints: freeze the source window, grid and market-unit provenance before computing a reference.
package volumeprofile_test

import (
	"context"
	"errors"
	"fmt"
	"math/bits"
	"slices"

	"github.com/lvlath/go/market/volumeprofile"
)

// ExampleCompute_esIntraday uses a completed E-mini S&P 500-like session to build an auction reference.
// It decodes exact intervals, reports actual coverage, and monitors later fills without look-ahead.
//
// Scenario:
//   - A desk freezes a 16-point grid before a completed regular trading session, using 0.25-point ticks
//     and indivisible contracts. The synthetic tape contains 100,000 fills across three activity regimes.
//   - An as-of report is released only after external ingestion certifies the completed session.
//     Six later executions are classified against the frozen reference, never added to it.
//
// Implementation:
//   - Stage 1: generate the admitted offline tape, explicitly select 70 percent and compute full coverage.
//   - Stage 2: translate the POC and VA indices into exact half-open price intervals.
//   - Stage 3: report actual covered lots and classify post-cutoff executions by their price location.
//
// Operational value: comparable auction concentration reports and post-session execution review.
// Complexity: O(n+B) per profile, O(B) result memory; holdout classification is O(m).
// AI-Hints: Valid is not a source-coverage certificate; price location is not an entry or exit rule.
func ExampleCompute_esIntraday() {
	ctx := context.Background()
	// The origin is 5500.00 index points; each two-tick bin spans 0.50 points.
	opts := volumeprofile.Options{MinTick: 22000, TicksPerBin: 2, Bins: 32, ValueAreaBPS: volumeprofile.StandardValueAreaBPS}
	trades := esOpeningTape(opts) // Three regimes, fixed seed, 100,000 generated executions.

	// Select the 70-percent policy explicitly; it does not choose the price grid.
	r, err := volumeprofile.Compute70Percent(ctx, trades, opts.MinTick, opts.TicksPerBin, opts.Bins)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Compare with full executed-volume coverage without changing the histogram or POC.
	full, err := volumeprofile.ComputeFullVolume(ctx, trades, opts.MinTick, opts.TicksPerBin, opts.Bins)
	if err != nil {
		fmt.Println(err)
		return
	}
	if !r.Valid || !full.Valid {
		fmt.Println("reference unavailable")
		return
	}
	// Decode the original geometry; never multiply signed bin offsets independently.
	area, err := profileIntervals(opts, r)
	if err != nil {
		fmt.Println(err)
		return
	}
	fullOpts := opts
	fullOpts.ValueAreaBPS = volumeprofile.FullVolumeBPS
	all, err := profileIntervals(fullOpts, full)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Float conversion is display-only: these small integer ticks divide exactly by four.
	const ticksPerPoint = 4
	fmt.Printf("ES-like completed session: fills=%d contracts=%d method=%s\n", len(trades), r.TotalVolume, r.MethodID)
	fmt.Printf("POC=[%.2f,%.2f) VA70=[%.2f,%.2f) covered=%d/%d\n", float64(area.pocLower)/ticksPerPoint, float64(area.pocUpper)/ticksPerPoint, float64(area.vaLower)/ticksPerPoint, float64(area.vaUpper)/ticksPerPoint, coveredLots(r), r.TotalVolume)
	fmt.Printf("VA100=[%.2f,%.2f) covered=%d same POC=%t\n", float64(all.vaLower)/ticksPerPoint, float64(all.vaUpper)/ticksPerPoint, coveredLots(full), r.POC == full.POC)

	// These separate next-window fills were not available at the earlier report cutoff.
	// A price equal to the upper boundary is above the half-open reference area.
	holdout := []volumeprofile.Trade{
		{PriceTick: 22002, VolumeLots: 4}, {PriceTick: 22017, VolumeLots: 8},
		{PriceTick: 22025, VolumeLots: 12}, {PriceTick: 22033, VolumeLots: 20},
		{PriceTick: 22043, VolumeLots: 6}, {PriceTick: 22061, VolumeLots: 10},
	}
	var below, inside, above uint64
	for _, fill := range holdout {
		switch {
		case fill.PriceTick < area.vaLower:
			below += fill.VolumeLots // Below the completed reference, not a trading signal.
		case fill.PriceTick >= area.vaUpper:
			above += fill.VolumeLots // The upper endpoint is deliberately excluded.
		default:
			inside += fill.VolumeLots
		}
	}
	fmt.Printf("later execution review: below=%d inside=%d above=%d contracts\n", below, inside, above)
	// Output:
	// ES-like completed session: fills=100000 contracts=429456 method=trade-bins-v1
	// POC=[5509.00,5509.50) VA70=[5505.00,5511.00) covered=305145/429456
	// VA100=[5500.00,5516.00) covered=429456 same POC=true
	// later execution review: below=12 inside=38 above=10 contracts
}

// ExampleCompute_negativeYieldSpread profiles executed bond volume in signed spread coordinates.
// It compares two explicit coverage mandates without clipping negative yield spreads at zero.
//
// Scenario:
//   - A fixed-income desk receives matched-reference spread observations in whole basis points.
//     One lot represents 100,000 units of face amount; the 18 synthetic execution records cover
//     negative and positive spreads with unequal nominal amounts.
//   - The analyst compares a 70-percent concentration report with a more inclusive 90-percent report.
//     The coordinate is a signed spread, not bond price or a floating-point yield quote.
//
// Implementation: admit the frozen grid, compute two independent profiles, decode intervals and
// reconcile the covered nominal volume. The target changes the area, not the POC or histogram.
// Complexity: O(n+B) time and O(B) output per report.
// AI-Hints: reference curve, currency, settlement units and spread normalization belong to ingestion.
func ExampleCompute_negativeYieldSpread() {
	ctx := context.Background()
	opts := volumeprofile.Options{MinTick: -50, TicksPerBin: 10, Bins: 10, ValueAreaBPS: volumeprofile.StandardValueAreaBPS}
	const faceAmountPerLot = 100000 // Fixed nominal unit supplied by the execution ledger.
	trades := []volumeprofile.Trade{
		{PriceTick: -49, VolumeLots: 2}, {PriceTick: -35, VolumeLots: 3}, {PriceTick: -31, VolumeLots: 1},
		{PriceTick: -24, VolumeLots: 6}, {PriceTick: -21, VolumeLots: 3}, {PriceTick: -18, VolumeLots: 9},
		{PriceTick: -13, VolumeLots: 11}, {PriceTick: -11, VolumeLots: 2}, {PriceTick: -9, VolumeLots: 12},
		{PriceTick: -6, VolumeLots: 14}, {PriceTick: -1, VolumeLots: 4}, {PriceTick: 0, VolumeLots: 5},
		{PriceTick: 3, VolumeLots: 7}, {PriceTick: 9, VolumeLots: 4}, {PriceTick: 12, VolumeLots: 3},
		{PriceTick: 21, VolumeLots: 2}, {PriceTick: 39, VolumeLots: 1}, {PriceTick: 49, VolumeLots: 1},
	}
	// Every signed coordinate remains in the original spread grid, including zero.
	r, err := volumeprofile.Compute(ctx, trades, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	area, err := profileIntervals(opts, r)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Explicitly change only the coverage policy; preserve the signed geometry.
	widerOpts := opts
	widerOpts.ValueAreaBPS = 9000
	wider, err := volumeprofile.Compute(ctx, trades, widerOpts)
	if err != nil {
		fmt.Println(err)
		return
	}
	widerArea, err := profileIntervals(widerOpts, wider)
	if err != nil {
		fmt.Println(err)
		return
	}
	// The illustrative nominal conversion is bounded by these small fixture totals.
	fmt.Printf("bond spread executions=%d lots=%d face=%d\n", len(trades), r.TotalVolume, r.TotalVolume*faceAmountPerLot)
	fmt.Printf("POC=[%d,%d) bp VA70=[%d,%d) bp face=%d\n", area.pocLower, area.pocUpper, area.vaLower, area.vaUpper, coveredLots(r)*faceAmountPerLot)
	fmt.Printf("VA90=[%d,%d) bp face=%d histogram unchanged=%t\n", widerArea.vaLower, widerArea.vaUpper, coveredLots(wider)*faceAmountPerLot, slices.Equal(r.BinVolumes, wider.BinVolumes))
	// Output:
	// bond spread executions=18 lots=90 face=9000000
	// POC=[-10,0) bp VA70=[-20,10) bp face=6800000
	// VA90=[-40,10) bp face=8100000 histogram unchanged=true
}

// ExampleCompute_mergeSessions reconciles morning and afternoon execution profiles on one frozen grid.
// It proves that compatible session histograms can be pooled without retaining individual fills.
//
// Scenario:
//   - Two disjoint, completed execution windows contain 60,000 and 40,000 synthetic records of
//     the same instrument, venue, tick unit and lot unit. Their activity concentrates at different prices.
//   - A report store retains each exact histogram and its external grid and window provenance.
//     Composite POC/VA must be recomputed from pooled volume, not averaged session indices.
//
// Implementation:
//   - Compute each complete profile using the common geometry.
//   - Add matching bin volumes using checked carry and encode aggregates at exact lower bin bounds.
//   - Recompute the composite and verify all result fields against the original pooled executions.
//
// Complexity: O(n+B) for the raw audit and O(B) for a composite using two archived histograms.
// AI-Hints: the aggregate records preserve this profile only, not the individual trade tape or VWAP.
func ExampleCompute_mergeSessions() {
	ctx := context.Background()
	opts := volumeprofile.Options{MinTick: 10000, TicksPerBin: 2, Bins: 24, ValueAreaBPS: volumeprofile.StandardValueAreaBPS}
	// The application has checked identical grid/units and non-overlapping source windows.
	morning := makeAuctionTape(opts, 1701, auctionPhase{records: 60000, center: 6, radius: 3, maxLots: 7, blockEvery: 43, blockLots: 40})
	afternoon := makeAuctionTape(opts, 1702, auctionPhase{records: 40000, center: 17, radius: 2, maxLots: 9, blockEvery: 29, blockLots: 55})
	a, err := volumeprofile.Compute(ctx, morning, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	b, err := volumeprofile.Compute(ctx, afternoon, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Per-bin addition is the lossless compositional object, not the selected POC index.
	merged := make([]volumeprofile.Trade, opts.Bins)
	for i, v := range a.BinVolumes {
		sum, carry := bits.Add64(v, b.BinVolumes[i], 0)
		if carry != 0 {
			fmt.Println(volumeprofile.ErrOverflow)
			return
		}
		// Decode even a potentially very wide grid with the canonical coordinate helper.
		lower, _, err := opts.BinBounds(i)
		if err != nil {
			fmt.Println(err)
			return
		}
		merged[i] = volumeprofile.Trade{PriceTick: lower, VolumeLots: sum}
	}
	// Compute also checks aggregate total overflow across different bins.
	composite, err := volumeprofile.Compute(ctx, merged, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	// A raw replay is an independent reconciliation route, available in this audit fixture.
	pooled, err := volumeprofile.Compute(ctx, append(slices.Clone(morning), afternoon...), opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	if !a.Valid || !b.Valid || !composite.Valid {
		fmt.Println("no defined auction reference")
		return
	}
	fmt.Printf("morning: fills=%d lots=%d POC=%d\n", len(morning), a.TotalVolume, a.POC)
	fmt.Printf("afternoon: fills=%d lots=%d POC=%d\n", len(afternoon), b.TotalVolume, b.POC)
	fmt.Printf("composite: lots=%d POC=%d VA=%d..%d covered=%d\n", composite.TotalVolume, composite.POC, composite.VAL, composite.VAH, coveredLots(composite))
	fmt.Printf("pooled replay exact parity=%t retained histogram bins=%d\n", sameProfile(composite, pooled), len(composite.BinVolumes))
	// Output:
	// morning: fills=60000 lots=295440 POC=4
	// afternoon: fills=40000 lots=275731 POC=18
	// composite: lots=571171 POC=18 VA=7..23 covered=403308
	// pooled replay exact parity=true retained histogram bins=24
}

// ExampleCompute_sourceReadiness separates source completeness from mathematical profile readiness.
// A risk report must not publish a positive-volume profile from an incomplete execution window.
//
// Scenario:
//   - A reconciliation service receives three synthetic auction windows on a fixed signed grid:
//     a sequence-gap window, a certified quiet window and a certified active window.
//   - Source certification is an application decision based on a manifest and venue evidence,
//     not a fact inferred from the number of records or Result.Valid alone.
//
// Implementation: gate computation on the external certification, preserve the no-volume reason,
// and publish indices only when both source eligibility and positive volume hold.
// Complexity: O(n+B) for each admitted window; the manifest gate needs O(1) local metadata.
// AI-Hints: do not fabricate zero-valued POC/VA for an empty auction or treat a feed gap as zero activity.
func ExampleCompute_sourceReadiness() {
	ctx := context.Background()
	opts := volumeprofile.Options{MinTick: -6, TicksPerBin: 1, Bins: 12, ValueAreaBPS: volumeprofile.StandardValueAreaBPS}
	// The first tape has positive lots, but one expected sequence record is absent.
	gap := denseTrades(23, opts.Bins, opts.MinTick, opts.TicksPerBin)
	quiet := makeTrades(opts.MinTick, opts.TicksPerBin, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
	active := makeTrades(opts.MinTick, opts.TicksPerBin, 0, 1, 1, 3, 7, 12, 15, 6, 3, 1, 0, 0)
	for _, window := range []struct {
		name      string
		expected  int
		certified bool // Externally admitted source coverage and revision state.
		trades    []volumeprofile.Trade
	}{
		{"sequence_gap", 24, false, gap},
		{"certified_quiet", 12, true, quiet},
		{"certified_active", 12, true, active},
	} {
		// Withhold incomplete windows before the mathematical calculation, even with positive lots.
		if !window.certified || len(window.trades) != window.expected {
			fmt.Printf("%s: received=%d expected=%d release=false source_gap\n", window.name, len(window.trades), window.expected)
			continue
		}
		r, err := volumeprofile.Compute(ctx, window.trades, opts)
		if err != nil {
			fmt.Println(err)
			return
		}
		// The successfully allocated all-zero histogram must not publish a price reference.
		if !r.Valid {
			fmt.Printf("%s: bins=%d lots=%d release=false reason=%s\n", window.name, len(r.BinVolumes), r.TotalVolume, r.Reason)
			continue
		}
		area, err := profileIntervals(opts, r)
		if err != nil {
			fmt.Println(err)
			return
		}
		fmt.Printf("%s: lots=%d release=true POC=[%d,%d) VA=[%d,%d)\n", window.name, r.TotalVolume, area.pocLower, area.pocUpper, area.vaLower, area.vaUpper)
	}
	// Output:
	// sequence_gap: received=23 expected=24 release=false source_gap
	// certified_quiet: bins=12 lots=0 release=false reason=no_volume
	// certified_active: lots=49 release=true POC=[0,1) VA=[-2,2)
}

// ExampleCompute_gridAdmission quarantines a coordinate-incompatible feed even when the bad row carries zero lots.
// A replay system must preserve errors.Is classification and refuse partial publication.
//
// Scenario:
//   - A synthetic execution adapter receives a batch encoded against a predetermined 12-bin price grid.
//     An unexpected zero-lot record at the exclusive upper endpoint indicates a grid/version mismatch.
//   - An independently reconciled authoritative tape is then evaluated with the original grid; the
//     failed record is never silently dropped and the grid is never widened to make the report pass.
//
// Implementation: obtain the last interval through BinBounds, classify the rejected batch, then compute
// a separately admitted replacement tape. Complexity O(n+B) per complete evaluation.
// AI-Hints: zero lots do not authorize coordinates outside the grid; preserve the original rejected evidence.
func ExampleCompute_gridAdmission() {
	ctx := context.Background()
	opts := volumeprofile.Options{MinTick: 5000, TicksPerBin: 5, Bins: 12, ValueAreaBPS: volumeprofile.StandardValueAreaBPS}
	// Decode the upper endpoint from the validated geometry rather than recomputing a signed span.
	_, upper, err := opts.BinBounds(opts.Bins - 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	// The clean tape represents a separately certified source revision in this fixture.
	trades := denseTrades(24, opts.Bins, opts.MinTick, opts.TicksPerBin)
	bad := append(slices.Clone(trades), volumeprofile.Trade{PriceTick: upper, VolumeLots: 0})
	r, err := volumeprofile.Compute(ctx, bad, opts)
	fmt.Printf("grid=[%d,%d) zero-lot price=%d quarantine=%t partial=%t\n", opts.MinTick, upper, upper, errors.Is(err, volumeprofile.ErrRange), r != nil)
	// Do not attempt automatic repair by modifying the original batch or its declared grid.
	r, err = volumeprofile.Compute(ctx, trades, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	area, err := profileIntervals(opts, r)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("certified revision: records=%d lots=%d POC=[%d,%d) VA=[%d,%d)\n", len(trades), r.TotalVolume, area.pocLower, area.pocUpper, area.vaLower, area.vaUpper)
	// Output:
	// grid=[5000,5060) zero-lot price=5060 quarantine=true partial=false
	// certified revision: records=24 lots=224 POC=[5020,5025) VA=[5020,5045)
}
