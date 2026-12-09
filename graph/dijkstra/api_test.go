// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dijkstra_test checks the legacy convenience wrappers against their canonical result contracts.
// Tests preserve the distinction between distance lookup, tracked witnesses and target-directed search.
package dijkstra_test

import (
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
)

// TestDistances_DetachedPolicyAndErrors verifies the copied full-source distance domain.
// The wrapper must retain cutoff and wall semantics, not substitute a point query.
//
// Implementation:
//   - Stage 1: Build a weighted network with a blocked link and an isolated vertex.
//   - Stage 2: Compare the complete distance domain with an independent expected map.
//   - Stage 3: Mutate the returned map, rerun the wrapper and verify failure propagation.
//
// Behavior highlights:
//   - Known unreachable vertices remain present with +Inf.
//   - On error the entire map is nil, including when an option callback fails.
//
// Inputs:
//   - t: Go test scope; fixtures use integer costs and an inclusive cutoff.
//
// Returns:
//   - None; a mismatch fails the test.
//
// Errors:
//   - Checks ErrNilGraph, ErrSourceNotFound, ErrBadMaxDistance and a caller error.
//
// Determinism:
//   - The expected map is checked through a fixed vertex order.
//
// Complexity:
//   - Time O(V+E) for fixture setup plus a constant number of SSSP calls; Space O(V+E).
//
// Notes:
//   - Fresh calls, rather than a comparison of map addresses, establish ownership.
//
// AI-Hints:
//   - Do not assert a nil map for successful unreachability.
func TestDistances_DetachedPolicyAndErrors(t *testing.T) {
	graph := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, graph, "S", "A", "start", 2)
	searchTestEdge(t, graph, "A", "T", "finish", 3)
	searchTestEdge(t, graph, "S", "W", "wall", 8)
	if err := graph.AddVertex("Z"); err != nil {
		t.Fatal(err)
	}
	options := []dijkstra.Option{dijkstra.WithMaxDistance(5), dijkstra.WithInfEdgeThreshold(8)}
	// Exact integer costs at the inclusive cutoff must remain reachable.
	got, err := dijkstra.Distances(graph, "S", options...)
	if err != nil || len(got) != 5 {
		t.Fatalf("distance domain: got=%v err=%v", got, err)
	}
	for _, expected := range []struct {
		id   string
		cost float64
	}{{"S", 0}, {"A", 2}, {"T", 5}, {"W", math.Inf(1)}, {"Z", math.Inf(1)}} {
		cost, known := got[expected.id]
		if !known || cost != expected.cost {
			t.Fatalf("vertex %q: known=%t cost=%g want=%g", expected.id, known, cost, expected.cost)
		}
	}
	// Corrupt the caller's copy without changing the graph or a later result.
	got["T"] = -1
	delete(got, "A")
	again, err := dijkstra.Distances(graph, "S", options...)
	if err != nil || len(again) != 5 || again["T"] != 5 || again["A"] != 2 {
		t.Fatalf("detached map: got=%v err=%v", again, err)
	}
	cause := errors.New("distance option rejected")
	for _, tc := range []struct {
		name    string
		graph   *core.Graph
		source  string
		options []dijkstra.Option
		want    error
	}{
		{"nil graph", nil, "S", nil, dijkstra.ErrNilGraph},
		{"unknown source", graph, "missing", nil, dijkstra.ErrSourceNotFound},
		{"invalid cutoff", graph, "S", []dijkstra.Option{dijkstra.WithMaxDistance(-1)}, dijkstra.ErrBadMaxDistance},
		{"caller failure", graph, "S", []dijkstra.Option{func(*dijkstra.Options) error { return cause }}, cause},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, callErr := dijkstra.Distances(tc.graph, tc.source, tc.options...)
			mustErrorIs(t, callErr, tc.want)
			if result != nil {
				t.Fatalf("partial distances on error: %v", result)
			}
		})
	}
}

// TestDistanceTo_ReachabilityAndErrorPrecedence distinguishes all target-domain states.
// The convenience function still executes canonical full-source Dijkstra.
//
// Implementation:
//   - Stage 1: Build one reachable target and one isolated vertex.
//   - Stage 2: Check finite, self, unreachable and missing-target outcomes.
//   - Stage 3: Verify public validation precedence and delegated failure suppression.
//
// Behavior highlights:
//   - An empty target is rejected before graph validation; known unreachable is +Inf.
//
// Inputs:
//   - t: Go test scope.
//
// Returns:
//   - None; failures are reported through t.
//
// Errors:
//   - Checks ErrEmptyTargetID, ErrNilGraph, ErrTargetNotFound and option errors.
//
// Determinism:
//   - Each case uses the same stable topology and explicit policy.
//
// Complexity:
//   - Constant number of SSSP calls over a fixed fixture, with O(V+E) setup and storage.
//
// Notes:
//   - Error returns contain numeric zero, not the unreachable sentinel.
//
// AI-Hints:
//   - Do not collapse a missing vertex into successful +Inf.
func TestDistanceTo_ReachabilityAndErrorPrecedence(t *testing.T) {
	graph := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, graph, "S", "T", "direct", 3)
	if err := graph.AddVertex("Z"); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name    string
		graph   *core.Graph
		target  string
		options []dijkstra.Option
		cost    float64
		want    error
	}{
		{"finite", graph, "T", nil, 3, nil},
		{"self", graph, "S", nil, 0, nil},
		{"isolated", graph, "Z", nil, math.Inf(1), nil},
		{"cutoff", graph, "T", []dijkstra.Option{dijkstra.WithMaxDistance(2)}, math.Inf(1), nil},
		{"unknown", graph, "missing", nil, 0, dijkstra.ErrTargetNotFound},
		{"empty precedes nil graph", nil, "", nil, 0, dijkstra.ErrEmptyTargetID},
		{"nil graph", nil, "T", nil, 0, dijkstra.ErrNilGraph},
		{"invalid option", graph, "T", []dijkstra.Option{nil}, 0, dijkstra.ErrNilOption},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cost, err := dijkstra.DistanceTo(tc.graph, "S", tc.target, tc.options...)
			if tc.want != nil {
				mustErrorIs(t, err, tc.want)
			} else if err != nil {
				t.Fatal(err)
			}
			mustEqualFloat64(t, cost, tc.cost, "distance: got=%g want=%g", cost, tc.cost)
		})
	}
}

// TestShortestPathTo_ForcedTrackingAndOwnership verifies that the wrapper owns its option copy.
// It must force tracking even after a custom option disables it, while preserving all other policy.
//
// Implementation:
//   - Stage 1: Construct a two-edge route and an isolated vertex.
//   - Stage 2: Supply a tracking-disabled option with spare caller-owned capacity.
//   - Stage 3: Verify route, cost, self path, backing storage and every public failure class.
//
// Behavior highlights:
//   - No error may return a partial path or nonzero cost.
//   - The wrapper must not write its appended option into caller storage.
//
// Inputs:
//   - t: Go test scope.
//
// Returns:
//   - None; assertions validate the canonical Result.PathTo contract.
//
// Errors:
//   - Checks ErrEmptyTargetID, ErrNilGraph, ErrTargetNotFound, ErrNoPath and ErrNilOption.
//
// Determinism:
//   - The fixture has exactly one optimal path; the option sentinel is explicit.
//
// Complexity:
//   - Constant number of SSSP runs and O(V+E+n) fixture/option storage.
//
// Notes:
//   - A failure after a successful PathTo followed by DistanceTo is unreachable on
//     the wrapper's private, unmodified Result; it is not fabricated here.
//
// AI-Hints:
//   - Check both path and cost when testing wrapper delegation.
func TestShortestPathTo_ForcedTrackingAndOwnership(t *testing.T) {
	graph := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, graph, "S", "A", "start", 2)
	searchTestEdge(t, graph, "A", "T", "finish", 3)
	if err := graph.AddVertex("Z"); err != nil {
		t.Fatal(err)
	}
	const suppliedOptions, spareCapacity = 1, 2
	options := make([]dijkstra.Option, suppliedOptions, spareCapacity)
	options[0] = func(config *dijkstra.Options) error {
		config.TrackPaths = false
		config.MaxDistance = 5
		return nil
	}
	// Reserve a marker in unused slice capacity to detect append aliasing.
	marker := errors.New("caller-owned spare option")
	backing := options[:cap(options)]
	backing[suppliedOptions] = func(*dijkstra.Options) error { return marker }
	path, cost, err := dijkstra.ShortestPathTo(graph, "S", "T", options...)
	if err != nil {
		t.Fatal(err)
	}
	assertPathEqual(t, path, []string{"S", "A", "T"})
	mustEqualFloat64(t, cost, 5, "original route cost: %g != %g", cost, 5.0)
	mustErrorIs(t, backing[suppliedOptions](&dijkstra.Options{}), marker)
	// A zero-length route is a valid tracked witness, not ErrNoPath.
	self, selfCost, err := dijkstra.ShortestPathTo(graph, "S", "S")
	if err != nil || selfCost != 0 {
		t.Fatalf("self route: %v cost=%g err=%v", self, selfCost, err)
	}
	assertPathEqual(t, self, []string{"S"})
	for _, tc := range []struct {
		name    string
		graph   *core.Graph
		target  string
		options []dijkstra.Option
		want    error
	}{
		{"empty precedes nil graph", nil, "", nil, dijkstra.ErrEmptyTargetID},
		{"nil graph", nil, "T", nil, dijkstra.ErrNilGraph},
		{"unknown", graph, "missing", nil, dijkstra.ErrTargetNotFound},
		{"isolated", graph, "Z", nil, dijkstra.ErrNoPath},
		{"out of budget", graph, "T", []dijkstra.Option{dijkstra.WithMaxDistance(4)}, dijkstra.ErrNoPath},
		{"nil option", graph, "T", []dijkstra.Option{nil}, dijkstra.ErrNilOption},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, distance, callErr := dijkstra.ShortestPathTo(tc.graph, "S", tc.target, tc.options...)
			mustErrorIs(t, callErr, tc.want)
			if result != nil || distance != 0 {
				t.Fatalf("partial path on error: %v cost=%g", result, distance)
			}
		})
	}
}
