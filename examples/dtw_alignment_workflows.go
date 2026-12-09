//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/dtw_alignment_workflows.go. Absolute-cost alignment and certified squared search are distinct.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/timeseries/dtw"
	"github.com/lvlath/go/timeseries/series"
)

func verifyAlignment(a, b []float64, p dtw.Path, window int, penalty, want float64) error {
	if len(p) == 0 || p[0].I != 0 || p[0].J != 0 || p[len(p)-1].I != len(a)-1 || p[len(p)-1].J != len(b)-1 {
		return fmt.Errorf("invalid alignment endpoints")
	}
	sum := 0.0
	for k, q := range p {
		if q.I < 0 || q.I >= len(a) || q.J < 0 || q.J >= len(b) || math.Abs(float64(q.I-q.J)) > float64(window) {
			return fmt.Errorf("out-of-domain path cell")
		}
		if k > 0 {
			di, dj := q.I-p[k-1].I, q.J-p[k-1].J
			if di < 0 || di > 1 || dj < 0 || dj > 1 || di+dj == 0 {
				return fmt.Errorf("nonmonotone path")
			}
			if di == 0 || dj == 0 {
				sum += penalty
			}
		}
		sum += math.Abs(a[q.I] - b[q.J])
	}
	if math.Abs(sum-want) > 1e-10*math.Max(1, math.Abs(want)) {
		return fmt.Errorf("alignment witness cost %g != %g", sum, want)
	}
	return nil
}

// ExampleDTW_audioAlignment aligns a clean voice-command envelope with a noisy stretched recording.
//
// Scenario:
//
//	A voice-control system stores a clean amplitude envelope for a short command.
//	The observed recording contains the same command, but the speaker holds one
//	vowel slightly longer and the microphone adds mild envelope noise. A strict
//	index-by-index comparison would over-penalize the stretched frames.
//
//	The example uses scalar DTW on amplitude-envelope samples. In production, the
//	same structure can be applied to MFCC-derived scores, neural embedding distances,
//	or a precomputed acoustic cost matrix through dtw.AlignCostMatrix.
//
// Playground: copy this revised standalone file; old shared links may use another revision.
//
// Implementation:
//   - Stage 1: Define a clean 13-frame command envelope.
//   - Stage 2: Define a 16-frame observed envelope with stretched attack/vowel/release phases.
//   - Stage 3: Run canonical dtw.Align with a bounded Sakoe-Chiba window.
//   - Stage 4: Request path tracking to inspect the temporal explanation.
//   - Stage 5: Count stretch steps and print semantic path anchors.
//   - Stage 6: Classify the recording as accepted or manual-review from distance and stretch count.
//
// Behavior highlights:
//   - Uses current public dtw API: Align, Result, PathOrError, Coord.I, Coord.J.
//   - Uses WithWindow(4) to permit realistic speech-speed drift.
//   - Uses WithSlopePenalty(0.05) so held frames are not completely free.
//   - Keeps the dataset fixed and deterministic for executable documentation.
//   - Demonstrates result consumption instead of panicking on ordinary errors.
//
// Inputs:
//   - None. The clean and observed envelopes are fixed in the example.
//
// Returns:
//   - None.
//
// Errors:
//   - Prints unexpected DTW or path-surface errors and returns early.
//
// Determinism:
//   - Stable for the same samples, option policy, row-major DP traversal, and
//     deterministic backtracking tie-break law.
//
// Complexity:
//   - Time O(N*M), where N=len(clean) and M=len(observed).
//   - Memory O(N*M), because WithReturnPath(true) requires accumulated matrix storage.
//
// Notes:
//   - This example uses amplitude envelopes for readability.
//   - For production acoustic systems, use AlignCostMatrix when another model has
//     already produced frame-to-frame costs.
//
// AI-Hints:
//   - Do not use dtw.DTWOptions; the current API uses Options for legacy DTW and
//     functional options for canonical Align.
//   - Do not index dtw.Coord as p[0] or p[1]; use p.I and p.J.
//   - Do not treat stretch as a failure by itself; controlled stretch is the reason
//     DTW is useful for speech alignment.
func runAudio() error {
	clean := []float64{
		0.02,  // room tone before the command
		0.10,  // breath / onset
		0.28,  // consonant attack starts
		0.62,  // attack grows
		0.95,  // vowel peak
		0.72,  // vowel decay
		0.34,  // transition
		-0.10, // phase inversion / microphone envelope dip
		-0.55, // release valley
		-0.82, // deepest release
		-0.40, // recovery
		0.05,  // return toward silence
		0.12,  // trailing room tone
	}

	noisy := []float64{
		0.03,  // room tone
		0.08,  // softer onset
		0.18,  // extra onset frame
		0.31,  // attack begins later
		0.60,  // attack matches clean frame 3
		0.90,  // near vowel peak
		0.76,  // held vowel
		0.50,  // additional vowel decay frame
		0.22,  // transition stretch
		-0.12, // envelope dip
		-0.50, // release valley starts
		-0.78, // deepest release
		-0.58, // held release
		-0.28, // recovery stretch
		0.02,  // near silence
		0.10,  // trailing room tone
	}

	res, err := dtw.Align(
		clean,
		noisy,
		dtw.WithWindow(4),
		dtw.WithSlopePenalty(0.05),
		dtw.WithReturnPath(true),
	)
	if err != nil {
		return fmt.Errorf("align:"+" %w", err)
	}

	path, err := res.PathOrError()
	if err != nil {
		return fmt.Errorf("path:"+" %w", err)
	}

	if res == nil || !res.Reachable || len(path) < 13 {
		return fmt.Errorf("audio path missing required anchors")
	}
	if err = verifyAlignment(clean, noisy, path, 4, 0.05, res.Distance); err != nil {
		return err
	}
	// stretchSteps counts vertical or horizontal DTW path moves.
	//   - A stretch step means one side advanced while the other side was held.
	//   - In a market-pattern scenario, stretch steps reveal delayed or prolonged phases.
	stretchSteps := 0
	for i := 1; i < len(path); i++ {
		if path[i].I == path[i-1].I || path[i].J == path[i-1].J {
			stretchSteps++
		}
	}

	detailf("voice distance=%.2f\n", res.Distance)
	detailf("path-steps=%d stretch-steps=%d\n", len(path), stretchSteps)
	detailf("anchors onset=%v attack=%v vowel=%v release=%v\n", path[0], path[4], path[8], path[len(path)-1])

	for _, anchor := range []dtw.Coord{path[4], path[8], path[12]} {
		detailf("  clean[%02d]=%+.2f -> noisy[%02d]=%+.2f\n", anchor.I, clean[anchor.I], anchor.J, noisy[anchor.J])
	}

	if res.Distance <= 1.25 && stretchSteps <= 4 {
		detailln("decision=same command with stretched pronunciation")
	} else {
		return fmt.Errorf("engineered audio fixture failed its declared match rule")
	}

	return nil
}

// Candle represents one exchange candle.
//
// Fields:
//   - OpenTime and CloseTime identify the candle interval.
//   - OpenPrice, HighPrice, LowPrice, and ClosePrice store OHLC market data.
//
// Notes:
//   - The DTW example below intentionally aligns normalized close-to-close returns,
//     not raw prices. Raw price levels often hide the temporal shape that DTW is
//     supposed to compare.
type Candle struct {
	OpenTime   string  // timestamp of candle start (ISO 8601)
	CloseTime  string  // timestamp of candle close (ISO 8601)
	OpenPrice  float64 // opening price
	HighPrice  float64 // highest price
	LowPrice   float64 // lowest price
	ClosePrice float64 // closing price
}

// ExampleDTW_signalAlignment scans a crypto candle stream for a known breakout pattern.
//
// Scenario:
//
//	A market-monitoring service keeps a reference breakout pattern learned from a
//	prior ETH/USDT move. The live history is longer than the pattern and contains
//	quiet accumulation, ignition, expansion, cooling, and pullback phases. Direct
//	index-by-index comparison is too brittle because the same structure may form
//	one or two candles faster or slower.
//
//	The example converts OHLC candles into close-to-close return basis points.
//	This makes the comparison price-level invariant: a 0.04% impulse at 1918 and
//	a 0.04% impulse at 2100 describe the same directional shape.
//
// Playground: copy this revised standalone file; old shared links may use another revision.
//
// Implementation:
//   - Stage 1: Define a deterministic 26-candle reference market window.
//   - Stage 2: Define an 11-candle breakout pattern with a different nominal price level.
//   - Stage 3: Convert both datasets to close-return basis points.
//   - Stage 4: Slide the pattern length across the reference history.
//   - Stage 5: Run canonical dtw.Align with path tracking for each candidate segment.
//   - Stage 6: Keep the lowest reachable DTW distance and inspect the selected path.
//   - Stage 7: Print deterministic anchors that explain where the pattern was found.
//
// Behavior highlights:
//   - Uses canonical dtw.Align, not the legacy tuple-only wrapper.
//   - Uses WithWindow(2) to allow small timing drift without arbitrary warping.
//   - Uses WithSlopePenalty(0.05) to make repeated return frames measurable.
//   - Treats ErrNoPath as a candidate-window rejection, not as a process crash.
//   - Uses caller-defined loop order, so the first minimum is selected deterministically.
//
// Inputs:
//   - None. The candle datasets are fixed in the example.
//
// Returns:
//   - None. The function prints the selected match and path summary.
//
// Errors:
//   - Prints unexpected option, numeric, or path-surface errors and returns early.
//   - Skips candidate segments that are unreachable under the active window policy.
//
// Determinism:
//   - Stable for the same candle data, window radius, slope penalty, and dtw tie-break law.
//
// Complexity:
//   - Let R be reference candle count and P be pattern candle count.
//   - The sliding scan evaluates R-P+1 candidate windows.
//   - Each DTW run compares P-1 return samples against P-1 return samples.
//   - Total time is O((R-P+1) * P²), and each path-tracked run uses O(P²) memory.
//
// Notes:
//   - The path coordinates refer to return-signal indexes, not raw candle indexes.
//   - A path with no repeated coordinates means this matched segment has the same
//     phase count as the pattern; repeated coordinates would reveal stretched phases.
//
// AI-Hints:
//   - Do not compare raw market prices when the goal is shape matching.
//   - Do not treat +Inf as a magic number; use math.IsInf or ErrNoPath classification.
//   - Do not index dtw.Coord like an array; use Coord.I and Coord.J.
func runSignal() error {
	refCandles := []Candle{
		{OpenTime: "2023-07-01 12:01:00.000000", CloseTime: "2023-07-01 12:01:59.999000", OpenPrice: 1916.31, HighPrice: 1916.70, LowPrice: 1916.20, ClosePrice: 1916.60},
		{OpenTime: "2023-07-01 12:02:00.000000", CloseTime: "2023-07-01 12:02:59.999000", OpenPrice: 1916.60, HighPrice: 1916.90, LowPrice: 1916.50, ClosePrice: 1916.80},
		{OpenTime: "2023-07-01 12:03:00.000000", CloseTime: "2023-07-01 12:03:59.999000", OpenPrice: 1916.80, HighPrice: 1916.85, LowPrice: 1916.10, ClosePrice: 1916.24},
		{OpenTime: "2023-07-01 12:04:00.000000", CloseTime: "2023-07-01 12:04:59.999000", OpenPrice: 1916.24, HighPrice: 1916.42, LowPrice: 1916.18, ClosePrice: 1916.33},
		{OpenTime: "2023-07-01 12:05:00.000000", CloseTime: "2023-07-01 12:05:59.999000", OpenPrice: 1916.33, HighPrice: 1916.60, LowPrice: 1916.20, ClosePrice: 1916.53},
		{OpenTime: "2023-07-01 12:06:00.000000", CloseTime: "2023-07-01 12:06:59.999000", OpenPrice: 1916.53, HighPrice: 1916.56, LowPrice: 1916.20, ClosePrice: 1916.34},
		{OpenTime: "2023-07-01 12:07:00.000000", CloseTime: "2023-07-01 12:07:59.999000", OpenPrice: 1916.34, HighPrice: 1917.12, LowPrice: 1916.29, ClosePrice: 1917.06},
		{OpenTime: "2023-07-01 12:08:00.000000", CloseTime: "2023-07-01 12:08:59.999000", OpenPrice: 1917.06, HighPrice: 1917.25, LowPrice: 1916.81, ClosePrice: 1917.20},
		{OpenTime: "2023-07-01 12:09:00.000000", CloseTime: "2023-07-01 12:09:59.999000", OpenPrice: 1917.20, HighPrice: 1917.22, LowPrice: 1916.18, ClosePrice: 1916.82},
		{OpenTime: "2023-07-01 12:10:00.000000", CloseTime: "2023-07-01 12:10:59.999000", OpenPrice: 1916.82, HighPrice: 1917.70, LowPrice: 1916.51, ClosePrice: 1917.63},
		{OpenTime: "2023-07-01 12:11:00.000000", CloseTime: "2023-07-01 12:11:59.999000", OpenPrice: 1917.63, HighPrice: 1917.70, LowPrice: 1917.00, ClosePrice: 1917.56},
		{OpenTime: "2023-07-01 12:12:00.000000", CloseTime: "2023-07-01 12:12:59.999000", OpenPrice: 1917.56, HighPrice: 1917.62, LowPrice: 1916.87, ClosePrice: 1917.39},
		{OpenTime: "2023-07-01 12:13:00.000000", CloseTime: "2023-07-01 12:13:59.999000", OpenPrice: 1917.39, HighPrice: 1917.70, LowPrice: 1917.30, ClosePrice: 1917.58},
		{OpenTime: "2023-07-01 12:14:00.000000", CloseTime: "2023-07-01 12:14:59.999000", OpenPrice: 1917.58, HighPrice: 1918.50, LowPrice: 1917.50, ClosePrice: 1918.40},
		{OpenTime: "2023-07-01 12:15:00.000000", CloseTime: "2023-07-01 12:15:59.999000", OpenPrice: 1918.40, HighPrice: 1918.75, LowPrice: 1918.10, ClosePrice: 1918.60},
		{OpenTime: "2023-07-01 12:16:00.000000", CloseTime: "2023-07-01 12:16:59.999000", OpenPrice: 1918.60, HighPrice: 1918.70, LowPrice: 1917.70, ClosePrice: 1917.81},
		{OpenTime: "2023-07-01 12:17:00.000000", CloseTime: "2023-07-01 12:17:59.999000", OpenPrice: 1917.81, HighPrice: 1917.90, LowPrice: 1916.30, ClosePrice: 1916.39},
		{OpenTime: "2023-07-01 12:18:00.000000", CloseTime: "2023-07-01 12:18:59.999000", OpenPrice: 1916.39, HighPrice: 1916.45, LowPrice: 1916.00, ClosePrice: 1916.32},
		{OpenTime: "2023-07-01 12:19:00.000000", CloseTime: "2023-07-01 12:19:59.999000", OpenPrice: 1916.32, HighPrice: 1917.05, LowPrice: 1915.84, ClosePrice: 1917.00},
		{OpenTime: "2023-07-01 12:20:00.000000", CloseTime: "2023-07-01 12:20:59.999000", OpenPrice: 1917.00, HighPrice: 1918.28, LowPrice: 1916.90, ClosePrice: 1918.20},
		{OpenTime: "2023-07-01 12:21:00.000000", CloseTime: "2023-07-01 12:21:59.999000", OpenPrice: 1918.20, HighPrice: 1919.85, LowPrice: 1918.10, ClosePrice: 1919.76},
		{OpenTime: "2023-07-01 12:22:00.000000", CloseTime: "2023-07-01 12:22:59.999000", OpenPrice: 1919.76, HighPrice: 1921.70, LowPrice: 1919.60, ClosePrice: 1921.62},
		{OpenTime: "2023-07-01 12:23:00.000000", CloseTime: "2023-07-01 12:23:59.999000", OpenPrice: 1921.62, HighPrice: 1923.10, LowPrice: 1920.90, ClosePrice: 1922.94},
		{OpenTime: "2023-07-01 12:24:00.000000", CloseTime: "2023-07-01 12:24:59.999000", OpenPrice: 1922.94, HighPrice: 1923.50, LowPrice: 1922.70, ClosePrice: 1923.30},
		{OpenTime: "2023-07-01 12:25:00.000000", CloseTime: "2023-07-01 12:25:59.999000", OpenPrice: 1923.30, HighPrice: 1923.35, LowPrice: 1922.80, ClosePrice: 1923.10},
		{OpenTime: "2023-07-01 12:26:00.000000", CloseTime: "2023-07-01 12:26:59.999000", OpenPrice: 1923.10, HighPrice: 1924.20, LowPrice: 1923.00, ClosePrice: 1924.00},
	}

	pattern := []Candle{
		{OpenTime: "template T+00", CloseTime: "template T+00 close", OpenPrice: 2100.00, HighPrice: 2100.20, LowPrice: 2099.80, ClosePrice: 2100.00},
		{OpenTime: "template T+01", CloseTime: "template T+01 close", OpenPrice: 2100.00, HighPrice: 2101.00, LowPrice: 2099.90, ClosePrice: 2100.90},
		{OpenTime: "template T+02", CloseTime: "template T+02 close", OpenPrice: 2100.90, HighPrice: 2101.30, LowPrice: 2100.70, ClosePrice: 2101.10},
		{OpenTime: "template T+03", CloseTime: "template T+03 close", OpenPrice: 2101.10, HighPrice: 2101.20, LowPrice: 2100.10, ClosePrice: 2100.25},
		{OpenTime: "template T+04", CloseTime: "template T+04 close", OpenPrice: 2100.25, HighPrice: 2100.30, LowPrice: 2098.60, ClosePrice: 2098.70},
		{OpenTime: "template T+05", CloseTime: "template T+05 close", OpenPrice: 2098.70, HighPrice: 2099.00, LowPrice: 2098.50, ClosePrice: 2098.65},
		{OpenTime: "template T+06", CloseTime: "template T+06 close", OpenPrice: 2098.65, HighPrice: 2099.55, LowPrice: 2098.50, ClosePrice: 2099.40},
		{OpenTime: "template T+07", CloseTime: "template T+07 close", OpenPrice: 2099.40, HighPrice: 2100.85, LowPrice: 2099.20, ClosePrice: 2100.70},
		{OpenTime: "template T+08", CloseTime: "template T+08 close", OpenPrice: 2100.70, HighPrice: 2102.60, LowPrice: 2100.50, ClosePrice: 2102.45},
		{OpenTime: "template T+09", CloseTime: "template T+09 close", OpenPrice: 2102.45, HighPrice: 2104.70, LowPrice: 2102.30, ClosePrice: 2104.50},
		{OpenTime: "template T+10", CloseTime: "template T+10 close", OpenPrice: 2104.50, HighPrice: 2106.00, LowPrice: 2104.20, ClosePrice: 2105.90},
	}

	const (
		windowRadius = 2
		slopePenalty = 0.05
		matchCutoff  = 1.50
	)

	patternSignal, err := closeReturnBPS(pattern)
	if err != nil {
		return fmt.Errorf("pattern returns: %w", err)
	}
	referenceSignal, err := closeReturnBPS(refCandles)
	if err != nil {
		return fmt.Errorf("reference returns: %w", err)
	}
	patternCandleCount := len(pattern)

	bestDistance := math.Inf(1)
	bestIndex := -1
	var bestPath dtw.Path

	for start := 0; start+patternCandleCount <= len(refCandles); start++ {
		candidateSignal := referenceSignal[start : start+patternCandleCount-1]

		res, err := dtw.Align(
			candidateSignal,
			patternSignal,
			dtw.WithWindow(windowRadius),
			dtw.WithSlopePenalty(slopePenalty),
			dtw.WithReturnPath(true),
		)
		if errors.Is(err, dtw.ErrNoPath) {
			continue
		}
		if err != nil {
			return fmt.Errorf("align candidate %d: %w", start, err)
		}
		if res == nil || !res.Reachable {
			continue
		}

		path, err := res.PathOrError()
		if err != nil {
			return fmt.Errorf("candidate path %d: %w", start, err)
		}

		if err = verifyAlignment(candidateSignal, patternSignal, path, windowRadius, slopePenalty, res.Distance); err != nil {
			return err
		}
		if res.Distance < bestDistance {
			bestDistance = res.Distance
			bestIndex = start
			bestPath = path
		}
	}

	if bestIndex < 0 {
		return fmt.Errorf("no reachable candidate")
	}

	if bestIndex != 12 || len(bestPath) < 8 {
		return fmt.Errorf("engineered planted-window witness changed: %d", bestIndex)
	}
	// stretchSteps counts vertical or horizontal DTW path moves.
	//   - A stretch step means one side advanced while the other side was held.
	//   - In a market-pattern scenario, stretch steps reveal delayed or prolonged phases.
	stretchSteps := 0
	for i := 1; i < len(bestPath); i++ {
		if bestPath[i].I == bestPath[i-1].I || bestPath[i].J == bestPath[i-1].J {
			stretchSteps++
		}
	}

	bestEnd := bestIndex + patternCandleCount - 1

	detailf("best-window=index=%d start=%s end=%s\n", bestIndex, refCandles[bestIndex].OpenTime, refCandles[bestEnd].CloseTime)
	detailf("distance=%.2f path-steps=%d stretch-steps=%d\n", bestDistance, len(bestPath), stretchSteps)
	detailf("anchors first=%v ignition=%v expansion=%v final=%v\n", bestPath[0], bestPath[3], bestPath[7], bestPath[len(bestPath)-1])

	if bestDistance <= matchCutoff {
		detailln("decision=pattern match")
	} else {
		return fmt.Errorf("engineered planted-window failed its declared match rule")
	}

	return nil
}

// closeReturnBPS uses the public causal return transform and preserves the
// candle-to-return mapping: output j is the move from candle j to j+1.
// The independent arithmetic check is appropriate for these modest positive
// fixture prices; it is not a replacement for the library numeric contract.
func closeReturnBPS(candles []Candle) ([]float64, error) {
	if len(candles) < 2 {
		return nil, fmt.Errorf("need at least two candles")
	}
	closes := make([]float64, len(candles))
	for i, c := range candles {
		if math.IsNaN(c.ClosePrice) || math.IsInf(c.ClosePrice, 0) || c.ClosePrice <= 0 {
			return nil, fmt.Errorf("invalid close at %d", i)
		}
		closes[i] = c.ClosePrice
	}
	result, err := series.SimpleReturns(closes)
	if err != nil {
		return nil, err
	}
	if len(result.Values) != len(closes) || len(result.Valid) != len(closes) || result.Valid[0] {
		return nil, fmt.Errorf("invalid causal return shape")
	}
	signal := make([]float64, len(closes)-1)
	for i := 1; i < len(closes); i++ {
		want := (closes[i] - closes[i-1]) / closes[i-1]
		if !result.Valid[i] || math.Abs(result.Values[i]-want) > 1e-14 {
			return nil, fmt.Errorf("return reconciliation at candle %d", i)
		}
		signal[i-1] = 10000 * result.Values[i]
	}
	return signal, nil
}

// main compares an ordinary multivariate telemetry signal, a finite alignment
// with overflowing discarded transitions, and a genuinely unrepresentable optimum.
// The scenario uses only public DTW and Matrix APIs; no production internals leak.
//
// Implementation:
//   - Stage 1: compare close telemetry coordinates with a large shared baseline,
//     proving that coordinate differences are squared before summation.
//   - Stage 2: examine a finite optimal diagonal path despite extreme alternate costs.
//   - Stage 3: distinguish a genuine terminal overflow from structural no-path.
//
// Behavior highlights:
//   - Equal 1e200 coordinates contribute zero without norm overflow.
//   - +Inf intermediate artifact cells do not invalidate a finite optimum.
//
// Inputs:
//   - Deterministic inline telemetry matrices and finite local costs.
//
// Returns:
//   - Printed distance, witness, and two package-owned error classifications.
//
// Errors:
//   - Unexpected fixture, matrix, or alignment failures panic in this standalone demo.
//
// Determinism:
//   - Fixed data, row-major DP traversal, and strict predecessor ties.
//
// Complexity:
//   - Time O(nx*ny*d) for feature costs, then O(nx*ny) for DP.
//   - Explicit path/accumulated artifacts use O(nx*ny) memory.
//
// Notes:
//   - Failures return through the command boundary; expected errors use errors.Is.
//
// AI-Hints:
//   - Do not compare scalar absolute defaults to matrix squared defaults as backend parity.
//   - Do not interpret +Inf accumulated cells as proof of structural unreachability.
func runNumeric() error {
	reference, err := matrix.NewPreparedDense(4, 2)
	if err != nil {
		return err
	}
	if err = reference.Fill([]float64{
		1e9, 1e200,
		1e9 + 1, 1e200,
		1e9 + 2, 1e200,
		1e9 + 3, 1e200,
	}); err != nil {
		return err
	}

	observed, err := matrix.NewPreparedDense(4, 2)
	if err != nil {
		return err
	}
	if err = observed.Fill([]float64{
		1e9, 1e200,
		1e9 + 2, 1e200,
		1e9 + 2, 1e200,
		1e9 + 3, 1e200,
	}); err != nil {
		return err
	}
	aligned, err := dtw.AlignMatrix(reference, observed, dtw.WithReturnPath(true))
	if err != nil {
		return err
	}
	if aligned == nil || !aligned.Reachable || aligned.Distance != 1 {
		return fmt.Errorf("stable multivariate cost mismatch")
	}
	detailf("sensor-distance=%g path-steps=%d\n", aligned.Distance, len(aligned.Path))

	local, err := matrix.NewPreparedDense(2, 2)
	if err != nil {
		return err
	}
	if err = local.Fill([]float64{1, 1e308, 1e308, 1}); err != nil {
		return err
	}
	finite, err := dtw.AlignCostMatrix(local, dtw.WithSlopePenalty(1e308), dtw.WithReturnAccumulated(true))
	if err != nil {
		return err
	}
	alternate, err := finite.Accumulated.At(1, 2)
	if err != nil {
		return err
	}
	if finite.Distance != 2 || !math.IsInf(alternate, 1) {
		return fmt.Errorf("finite optimum or overflowed alternative changed")
	}
	detailf("finite-optimum=%g overflowed-alternative=%t\n", finite.Distance, math.IsInf(alternate, 1))

	overflowed, err := dtw.Align([]float64{0, 0}, []float64{0},
		dtw.WithCostFunc(func(_, _ float64) (float64, error) { return 1e308, nil }))
	if !errors.Is(err, dtw.ErrOverflow) || !errors.Is(err, dtw.ErrNaNInf) || overflowed != nil {
		return fmt.Errorf("overflow classification mismatch: %v", err)
	}
	detailf("terminal-overflow=%t numeric-family=%t nil-result=%t\n",
		errors.Is(err, dtw.ErrOverflow), errors.Is(err, dtw.ErrNaNInf), overflowed == nil)
	return nil
}

// main aligns a short sensor signature against a larger stream.
// It reports a deterministic global top-K only when all admitted candidates complete.
//
// Implementation:
//   - Stage 1: define a three-sample reference signature and observed data stream.
//   - Stage 2: enable strict diagonal matching, top two, and an explicit exclusion.
//   - Stage 3: execute exact search, verify completeness, and publish ranked windows.
//
// Behavior highlights:
//   - The excluded start removes only one start index, not overlapping sample windows.
//
// Inputs:
//   - None; the fixture is a reproducible built-in sensor sequence.
//
// Returns:
//   - None; standard output records exact window indices and squared distances.
//
// Errors:
//   - Any search failure is classified with errors.Is and terminates without false ranking.
//
// Determinism:
//   - Candidate starts and final scores are printed in canonical tuple order.
//
// Complexity:
//   - Time O(C*L) for Radius=0 plus candidate validation/ranking; memory O(L+K).
//
// Notes:
//   - This scenario is standalone and does not alter package-level examples.
//
// AI-Hints:
//   - Do not present partial Hits as globally certified anomaly matches.
//   - With Radius=0, each completed candidate compares corresponding time steps only.
func runExactSearch() error {
	query := []float64{0, 1, 0}
	observed := []float64{5, 0, 1, 0, 5, 0, 1, 0, 3}
	options := dtw.DefaultSearchOptions()
	options.Radius = 0
	options.TopK = 2
	options.Workers = 2
	options.ExcludedStarts = []dtw.IndexRange{{Start: 0, End: 1}}

	result, err := dtw.Search(context.Background(), query, observed, options)
	if err != nil {
		return fmt.Errorf("exact retrieval: %w", err)
	}
	if !result.Complete {
		return fmt.Errorf("incomplete global ranking")
	}

	if len(result.Hits) != 2 || result.Hits[0].Window.Start != 1 || result.Hits[1].Window.Start != 5 || result.Hits[0].SquaredDistance != 0 || result.Hits[1].SquaredDistance != 0 {
		return fmt.Errorf("exhaustive diagonal fixture disagrees with top-K result")
	}
	detailf("complete=%t total=%d evaluated=%d pruned=%d cells=%d\n",
		result.Complete, result.CandidatesTotal, result.CandidatesCompleted,
		result.CandidatesPruned, result.CellsVisited)
	for rank, hit := range result.Hits {
		detailf("rank=%d start=%d end=%d squared=%g\n",
			rank+1, hit.Window.Start, hit.Window.End, hit.SquaredDistance)
	}
	return nil
}

// Diagnostic helpers always publish computed evidence.
func detailf(format string, args ...any) {
	fmt.Printf(format, args...)
}
func detailln(args ...any) {
	fmt.Println(args...)
}

func main() {
	flag.Bool("v", true, "deprecated: full report is always printed")
	flag.Parse()
	if err := runAudio(); err != nil {
		fmt.Fprintln(os.Stderr, "runAudio:", err)
		os.Exit(1)
	}
	if err := runSignal(); err != nil {
		fmt.Fprintln(os.Stderr, "runSignal:", err)
		os.Exit(1)
	}
	if err := runNumeric(); err != nil {
		fmt.Fprintln(os.Stderr, "runNumeric:", err)
		os.Exit(1)
	}
	if err := runExactSearch(); err != nil {
		fmt.Fprintln(os.Stderr, "runExactSearch:", err)
		os.Exit(1)
	}
	// Expected output lines:
	// best-window=index=12 start=2023-07-01 12:13:00.000000 end=2023-07-01 12:23:59.999000
	// finite-optimum=2 overflowed-alternative=true
	// rank=1 start=1 end=4 squared=0
	// rank=2 start=5 end=8 squared=0
}
