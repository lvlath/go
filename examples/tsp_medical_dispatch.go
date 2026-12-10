//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/tsp_medical_dispatch.go. Engineered planar distances, not flight authorization.
package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/lvlath/go/graph/match"
	"github.com/lvlath/go/graph/tsp"
	"github.com/lvlath/go/numeric/matrix"
)

// ExampleTSP_ApproxDrones plans one closed medical-drone dispatch route over an
// emergency urban waypoint set.
//
// Scenario:
//
//	A medical drone starts at a hospital logistics roof and must visit multiple
//	time-sensitive drop points: trauma kits, blood-bank samples, dialysis supplies,
//	pharmacy payloads, and rooftop emergency landing zones. The drone must return
//	to the same base so the operator can swap battery packs, reload payload racks,
//	and keep the route auditable as one closed mission cycle.
//
//	The coordinates below are simplified city-grid kilometers from the base.
//	They are not random: each waypoint is named, fixed, and domain-relevant.
//	The resulting Euclidean matrix is symmetric and metric-compatible, which makes
//	Christofides a suitable fast approximation strategy.
//
// Playground: use the revised source; old share links may refer to a different version.
//
// Algorithm choice:
//
//	We select tsp.Christofides with tsp.BlossomMatch. Christofides is appropriate
//	for symmetric complete metric TSP. BlossomMatch is selected explicitly because
//	the published 1.5 approximation guarantee depends on exact minimum-weight
//	perfect matching over odd MST vertices.
//
// Implementation:
//   - Stage 1: Define a fixed operational waypoint catalog with stable names.
//   - Stage 2: Build a complete symmetric Euclidean distance matrix in kilometers.
//   - Stage 3: Configure Christofides with exact Blossom matching.
//   - Stage 4: Execute tsp.SolveMatrix through the canonical public matrix facade.
//   - Stage 5: Project vertex indices back to waypoint names with Result.VertexTour.
//   - Stage 6: Interpret the route against a validated one-sortie distance envelope.
//
// Behavior highlights:
//   - Uses current public tsp APIs instead of legacy tsp.TSPApprox.
//   - Uses matrix.NewDense and matrix.Fill as the matrix construction boundary.
//   - Keeps route labels aligned with matrix row/column order.
//   - Demonstrates a real approximation certificate: ratio is meaningful only
//     because MatchingAlgo is BlossomMatch.
//   - Prints operational interpretation, not only raw indices.
//
// Inputs:
//   - None. The waypoint catalog and coordinates are embedded as deterministic
//     scenario data.
//
// Returns:
//   - None. The function prints a route summary and mission interpretation.
//
// Errors:
//   - Fails fast on matrix construction errors.
//   - Fails fast on matrix filling errors.
//   - Fails fast on tsp.SolveMatrix errors.
//   - Fails fast if result.VertexTour cannot project route indices to names.
//
// Determinism:
//   - Stable for the same waypoint order, coordinates, tsp.Options, and lvlath/tsp
//     deterministic tie-breaking policy.
//
// Complexity:
//   - Matrix construction is O(n²) time and O(n²) space.
//   - Christofides dense matrix preparation is O(n²) for MST-style matrix scans,
//     plus exact Blossom MWPM over the odd-degree MST set.
//   - Eulerian traversal and shortcut publication are O(V+E) over the Christofides
//     multigraph.
//   - Result printing is O(n).
//
// Notes:
//   - The distance unit is kilometers because coordinates are kilometers.
//   - The 1.5 ratio is a worst-case approximation guarantee, not the measured
//     result.Cost divided by the unknown optimum of this concrete scenario.
//   - For airspace with wind, no-fly zones, or asymmetric corridors, this symmetric
//     Euclidean model is not sufficient; use an asymmetric cost model and a solver
//     mode that supports directed costs.
//
// AI-Hints:
//   - Do not replace BlossomMatch with GreedyMatch if you want the Christofides
//     1.5 guarantee to remain publishable.
//   - Do not reorder waypointNames without applying the same order to waypoints.
//   - Do not compare route feasibility only by stop count; compare result.Cost
//     against the physical drone range or battery envelope.
//   - Do not treat local-search ATSP examples as equivalent to this symmetric
//     Christofides example.
func runMedicalTour() error {
	const (
		startVertex                    = 0
		validatedOneSortieKilometers   = 42.0
		emergencyReserveKilometers     = 4.0
		minOperationalMarginKilometers = emergencyReserveKilometers
	)

	waypointNames := []string{
		"Central Hospital Drone Roof",
		"Trauma Center North",
		"Blood Bank Lab",
		"Children's Clinic",
		"Dialysis Unit East",
		"Emergency Pharmacy",
		"Firehouse Relay Pad",
		"Stadium Triage Zone",
		"Harbor Rescue Pier",
		"University Medical Lab",
		"Westside Nursing Home",
		"South Mobile Clinic",
	}

	waypoints := [][2]float64{
		{0.0, 0.0},   // Central Hospital Drone Roof.
		{2.2, 3.4},   // Trauma Center North.
		{4.8, 1.2},   // Blood Bank Lab.
		{6.5, 4.7},   // Children's Clinic.
		{8.2, 2.0},   // Dialysis Unit East.
		{7.4, -1.3},  // Emergency Pharmacy.
		{4.9, -3.0},  // Firehouse Relay Pad.
		{1.8, -4.2},  // Stadium Triage Zone.
		{-1.6, -3.5}, // Harbor Rescue Pier.
		{-3.8, -0.9}, // University Medical Lab.
		{-2.7, 2.6},  // Westside Nursing Home.
		{0.8, 4.9},   // South Mobile Clinic.
	}

	if len(waypointNames) != len(waypoints) {
		return fmt.Errorf("scenario data mismatch: names=%d coordinates=%d", len(waypointNames), len(waypoints))
	}

	dist, err := matrix.NewDense(len(waypoints), len(waypoints))
	if err != nil {
		return fmt.Errorf("build drone distance matrix: %w", err)
	}

	distances := make([]float64, len(waypoints)*len(waypoints))
	for from := range waypoints {
		for to := range waypoints {
			if from == to {
				continue
			}

			dx := waypoints[from][0] - waypoints[to][0]
			dy := waypoints[from][1] - waypoints[to][1]
			distances[from*len(waypoints)+to] = math.Hypot(dx, dy)
		}
	}

	if err = dist.Fill(distances); err != nil {
		return fmt.Errorf("fill drone distance matrix: %w", err)
	}

	opts := tsp.DefaultOptions()
	opts.Algo = tsp.Christofides
	opts.Symmetric = true
	opts.StartVertex = startVertex
	opts.MatchingAlgo = tsp.BlossomMatch
	opts.EnableLocalSearch = false

	result, err := tsp.SolveMatrix(dist, waypointNames, opts)
	if err != nil {
		return fmt.Errorf("solve medical drone route: %w", err)
	}

	vertexTour, err := result.VertexTour()
	if err != nil {
		return fmt.Errorf("project route waypoint names: %w", err)
	}

	if len(result.Tour) != len(waypoints)+1 || result.Tour[0] != startVertex || result.Tour[len(waypoints)] != startVertex {
		return fmt.Errorf("not a closed tour")
	}
	seen := make(map[int]bool, len(waypoints))
	sum := 0.0
	for i, u := range result.Tour[:len(waypoints)] {
		if u < 0 || u >= len(waypoints) || seen[u] {
			return fmt.Errorf("invalid tour vertex %d", u)
		}
		seen[u] = true
		v := result.Tour[i+1]
		if v < 0 || v >= len(waypoints) {
			return fmt.Errorf("invalid next vertex")
		}
		c, err := dist.At(u, v)
		if err != nil {
			return err
		}
		sum += c
	}
	if math.Abs(sum-result.Cost) > 1e-8 {
		return fmt.Errorf("tour witness cost %g != %g", sum, result.Cost)
	}
	exact, err := tsp.HeldKarp(dist, opts)
	if err != nil {
		return err
	}
	if !exact.Optimal || exact.Cost > result.Cost+1e-8 || result.Cost > 1.5*exact.Cost+1e-8 {
		return fmt.Errorf("metric approximation fixture bound failed")
	}
	// Independent even-subset matching for pairing six urgent delivery sites.
	// This is not the odd-vertex set of the internal Christofides MST.
	matched, err := match.Perfect(dist, []int{1, 2, 3, 4, 5, 6})
	if err != nil {
		return err
	}
	if matched == nil || !matched.Optimal || len(matched.Pairs) != 3 {
		return fmt.Errorf("missing exact pairing artifact")
	}
	used := make(map[int]bool, 6)
	pairCost := 0.0
	for _, p := range matched.Pairs {
		if p.U < 1 || p.V > 6 || p.U >= p.V || used[p.U] || used[p.V] {
			return fmt.Errorf("invalid matching endpoints")
		}
		used[p.U], used[p.V] = true, true
		c, err := dist.At(p.U, p.V)
		if err != nil {
			return err
		}
		pairCost += c
	}
	if math.Abs(pairCost-matched.Cost) > 1e-10 {
		return fmt.Errorf("matching witness cost mismatch")
	}
	detailf("six-site pairing cost=%.2f pairs=%v\n", matched.Cost, matched.Pairs)
	detailf("exact distance=%.2f; approximation=%.6f\n", exact.Cost, result.Cost/exact.Cost)
	margin := validatedOneSortieKilometers - result.Cost
	status := "one-sortie-approved"
	if margin < minOperationalMarginKilometers {
		status = "split-route-or-battery-swap-required"
	}

	detailln("Medical drone dispatch route")
	detailf("closed=%v\n", len(result.Tour) == len(waypoints)+1 &&
		result.Tour[0] == startVertex &&
		result.Tour[len(waypoints)] == startVertex)
	detailf("waypoints=%d\n", len(waypoints))
	detailf("distance-km=%.2f\n", result.Cost)
	detailf("range-margin-km=%.2f\n", margin)
	detailf("status=%s\n", status)
	detailf("ratio=%.1f\n", result.ApproximationRatio)
	detailf("exact=%v optimal=%v\n", result.Exact, result.Optimal)
	detailf("route=%s\n", strings.Join(vertexTour, " -> "))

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
	if err := runMedicalTour(); err != nil {
		fmt.Fprintln(os.Stderr, "runMedicalTour:", err)
		os.Exit(1)
	}
	// Expected output lines:
	// waypoints=12
}
