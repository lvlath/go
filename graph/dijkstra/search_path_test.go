// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dijkstra_test protects detached path results and private witness verification.
// Malformed internal certificates are supplied only through test-binary bridges.
package dijkstra_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
)

// TestPathResult_PathRejectsCallerCorruption exercises each independent structural guard.
// Path must validate caller-owned fields without claiming to reprove original optimality.
//
// Implementation:
//   - Stage 1: Obtain a valid detached two-edge result through public Search.
//   - Stage 2: Clone the result and independently corrupt one structural property per case.
//   - Stage 3: Require ErrNoPath and nil slices; verify a valid self path preserves nil EdgeIDs.
//
// Behavior highlights:
//   - Missing IDs, invalid numeric domains, cycles and duplicate edge identities are rejected.
//   - Each test uses an independent clone so earlier failures cannot mask a later guard.
//
// Inputs:
//   - t: test scope for an exact directed chain with cost three.
//
// Returns:
//   - None; a partial or inconsistent witness fails the test.
//
// Errors:
//   - ErrNoPath for malformed data, not an unknown-target lookup error.
//
// Determinism:
//   - Fixed source, middle and target IDs; independent mutation per subtest.
//
// Complexity:
//   - Time O(k) and Space O(k) per result clone and Path call.
//
// Notes:
//   - Structural validation is intentionally separate from graph-backed certification.
//
// AI-Hints:
//   - Preserve all unrelated invariants in a mutation so the intended guard is reached.
func TestPathResult_PathRejectsCallerCorruption(t *testing.T) {
	graph := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, graph, "S", "A", "start", 1)
	searchTestEdge(t, graph, "A", "T", "finish", 2)
	original, err := dijkstra.Search(graph, "S", "T")
	if err != nil {
		t.Fatal(err)
	}
	searchTestWitness(t, graph, original)
	for _, tc := range []struct {
		name   string
		mutate func(*dijkstra.PathResult)
	}{
		{"empty source", func(r *dijkstra.PathResult) { r.SourceID = "" }},
		{"empty target", func(r *dijkstra.PathResult) { r.TargetID = "" }},
		{"negative distance", func(r *dijkstra.PathResult) { r.Distance = -1 }},
		{"NaN distance", func(r *dijkstra.PathResult) { r.Distance = math.NaN() }},
		{"positive infinity distance", func(r *dijkstra.PathResult) { r.Distance = math.Inf(1) }},
		{"negative infinity distance", func(r *dijkstra.PathResult) { r.Distance = math.Inf(-1) }},
		{"invalid cutoff", func(r *dijkstra.PathResult) { r.MaxDistance = math.NaN() }},
		{"invalid wall", func(r *dijkstra.PathResult) { r.InfEdgeThreshold = 0 }},
		{"distance outside cutoff", func(r *dijkstra.PathResult) { r.MaxDistance = 2 }},
		{"empty vertex sequence", func(r *dijkstra.PathResult) { r.Vertices = nil }},
		{"wrong cardinality", func(r *dijkstra.PathResult) { r.EdgeIDs = r.EdgeIDs[:1] }},
		{"wrong first vertex", func(r *dijkstra.PathResult) { r.Vertices[0] = "B" }},
		{"wrong last vertex", func(r *dijkstra.PathResult) { r.Vertices[2] = "B" }},
		{"empty intermediate ID", func(r *dijkstra.PathResult) { r.Vertices[1] = "" }},
		{"repeated vertex", func(r *dijkstra.PathResult) { r.Vertices[1] = r.SourceID }},
		{"empty edge ID", func(r *dijkstra.PathResult) { r.EdgeIDs[0] = "" }},
		{"repeated edge ID", func(r *dijkstra.PathResult) { r.EdgeIDs[1] = r.EdgeIDs[0] }},
		{"nonempty self walk", func(r *dijkstra.PathResult) { r.TargetID = r.SourceID; r.Vertices[2] = r.SourceID; r.Distance = 0 }},
		{"positive self distance", func(r *dijkstra.PathResult) {
			r.TargetID = r.SourceID
			r.Vertices = []string{r.SourceID}
			r.EdgeIDs = nil
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Clone first so all other fields still describe the original route.
			candidate := original.Clone()
			tc.mutate(candidate)
			vertices, edgeIDs, pathErr := candidate.Path()
			mustErrorIs(t, pathErr, dijkstra.ErrNoPath)
			if vertices != nil || edgeIDs != nil {
				t.Fatalf("malformed result leaked path: vertices=%v edges=%v", vertices, edgeIDs)
			}
		})
	}
	// Valid self-path publication must preserve the nil-versus-empty edge distinction.
	self, err := dijkstra.Search(graph, "S", "S")
	if err != nil {
		t.Fatal(err)
	}
	vertices, edgeIDs, err := self.Path()
	if err != nil || !slices.Equal(vertices, []string{"S"}) || edgeIDs != nil {
		t.Fatalf("self path: vertices=%v edges=%v err=%v", vertices, edgeIDs, err)
	}
	vertices[0] = "changed"
	if self.Vertices[0] != "S" {
		t.Fatal("Path returned caller-aliased vertices")
	}
}

// TestReconstructSearchPath_RejectsInvalidPredecessors checks the private chain boundary.
// Each supplied state exercises a real predecessor invariant without changing production traversal.
//
// Implementation:
//   - Stage 1: Construct a valid indexed two-edge path and a reverse cycle arc.
//   - Stage 2: Supply unfinalized, missing, foreign, cyclic and misoriented chains.
//   - Stage 3: Require ErrNoPath and no partial arc output; check the valid control.
//
// Behavior highlights:
//   - Invalid arc indexes are rejected before indexing; a cycle terminates safely.
//
// Inputs:
//   - t: external test scope; test-only chain data is explicit and detached.
//
// Returns:
//   - None; failed contracts are reported by t.
//
// Errors:
//   - ErrNoPath for all invalid predecessor states.
//
// Determinism:
//   - Exact stored arc indices and fixed vertex domain.
//
// Complexity:
//   - Time and Space O(V+E+A+k) per test-only materialization and reconstruction.
//
// Notes:
//   - Public Search cannot normally supply these corrupted private states.
//
// AI-Hints:
//   - Keep the target index valid; the private function requires valid terminal indices.
func TestReconstructSearchPath_RejectsInvalidPredecessors(t *testing.T) {
	fixture := searchWitnessFixture()
	const source, middle, target = 0, 1, 2
	const missingArc = -1
	for _, tc := range []struct {
		name          string
		chain         dijkstra.SearchTestChain
		foreignOrigin bool
	}{
		{"unsettled target", dijkstra.SearchTestChain{Settled: []int{source, middle}, Links: []int{missingArc, 0, 1}}, false},
		{"missing predecessor", dijkstra.SearchTestChain{Settled: []int{target}, Links: []int{missingArc, missingArc, missingArc}}, false},
		{"arc index outside domain", dijkstra.SearchTestChain{Settled: []int{target}, Links: []int{missingArc, 0, len(fixture.Arcs)}}, false},
		{"wrong arc orientation", dijkstra.SearchTestChain{Settled: []int{target}, Links: []int{missingArc, 0, 0}}, false},
		{"cyclic predecessor chain", dijkstra.SearchTestChain{Settled: []int{middle, target}, Links: []int{missingArc, 2, 1}}, false},
		{"foreign predecessor vertex", dijkstra.SearchTestChain{Settled: []int{target}, Links: []int{missingArc, 0, 1}}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			candidate := searchWitnessFixture()
			if tc.foreignOrigin {
				// The first predecessor arc still ends at target; its origin is invalid.
				candidate.Arcs[1].From = len(candidate.IDs)
			}
			arcs, err := dijkstra.SearchTestReconstructPath(candidate, source, target, tc.chain)
			mustErrorIs(t, err, dijkstra.ErrNoPath)
			if arcs != nil {
				t.Fatalf("partial predecessor chain: %v", arcs)
			}
		})
	}
	valid := dijkstra.SearchTestChain{Settled: []int{source, middle, target}, Links: []int{missingArc, 0, 1}}
	arcs, err := dijkstra.SearchTestReconstructPath(fixture, source, target, valid)
	if err != nil || !slices.Equal(arcs, []int{0, 1}) {
		t.Fatalf("valid predecessor control: %v err=%v", arcs, err)
	}
}

// TestPublishSearchPath_RejectsMalformedCertificates covers original-cost publication failures.
// The verifier must reject invalid orientation, edge identity, cycle and arithmetic certificates.
//
// Implementation:
//   - Stage 1: Establish a valid three-vertex certificate with exact original cost three.
//   - Stage 2: Vary one arc, original edge, distance or policy invariant per subtest.
//   - Stage 3: Assert precise errors.Is classification and nil publication, then validate control.
//
// Behavior highlights:
//   - Numeric errors are distinct from structural ErrNoPath; finite cutoff pruning is not overflow.
//   - Invalid original IDs cannot be hidden behind an otherwise legal dense arc.
//
// Inputs:
//   - t: external test scope; each row supplies fresh test-only topology data.
//
// Returns:
//   - None; a malformed certificate must never escape as PathResult.
//
// Errors:
//   - ErrNoPath, ErrInexactArithmetic or ErrDistanceOverflow as appropriate.
//
// Determinism:
//   - Fixed arc sequence, no reliance on map ordering or scheduler timing.
//
// Complexity:
//   - Time and Space O(V+E+A+k) per test-only verification.
//
// Notes:
//   - The topology builder is not used for these deliberately impossible solver outputs.
//
// AI-Hints:
//   - Test a direction mismatch in the original edge separately from a wrong arc origin.
func TestPublishSearchPath_RejectsMalformedCertificates(t *testing.T) {
	const source, target = 0, 2
	for _, tc := range []struct {
		name     string
		arcs     []int
		distance float64
		mutate   func(*dijkstra.SearchTestWitnessFixture, *dijkstra.SearchOptions)
		want     error
	}{
		{"unreachable with arcs", []int{0, 1}, math.Inf(1), nil, dijkstra.ErrNoPath},
		{"NaN cost", []int{0, 1}, math.NaN(), nil, dijkstra.ErrNoPath},
		{"negative infinity cost", []int{0, 1}, math.Inf(-1), nil, dijkstra.ErrNoPath},
		{"negative cost", []int{0, 1}, -1, nil, dijkstra.ErrNoPath},
		{"negative arc index", []int{-1}, 3, nil, dijkstra.ErrNoPath},
		{"large arc index", []int{3}, 3, nil, dijkstra.ErrNoPath},
		{"wrong arc origin", []int{1}, 3, nil, dijkstra.ErrNoPath},
		{"negative destination", []int{0, 1}, 3, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) { f.Arcs[0].To = -1 }, dijkstra.ErrNoPath},
		{"foreign destination", []int{0, 1}, 3, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) { f.Arcs[0].To = len(f.IDs) }, dijkstra.ErrNoPath},
		{"negative edge index", []int{0, 1}, 3, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) { f.Arcs[0].Edge = -1 }, dijkstra.ErrNoPath},
		{"foreign edge index", []int{0, 1}, 3, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) { f.Arcs[0].Edge = len(f.Edges) }, dijkstra.ErrNoPath},
		{"cycle", []int{0, 1, 2}, 3, nil, dijkstra.ErrNoPath},
		{"empty original ID", []int{0, 1}, 3, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) { f.Edges[0].ID = "" }, dijkstra.ErrNoPath},
		{"reversed directed edge", []int{0, 1}, 3, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) {
			f.Edges[0].From, f.Edges[0].To = f.Edges[0].To, f.Edges[0].From
		}, dijkstra.ErrNoPath},
		{"nonincident undirected edge", []int{0, 1}, 3, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) {
			f.Edges[0].Directed = false
			f.Edges[0].To = "T"
		}, dijkstra.ErrNoPath},
		{"wall violation", []int{0, 1}, 3, func(_ *dijkstra.SearchTestWitnessFixture, c *dijkstra.SearchOptions) { c.InfEdgeThreshold = 2 }, dijkstra.ErrNoPath},
		{"inexact original prefix", []int{0, 1}, 1, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) {
			f.Edges[0].Weight = 0.9
			f.Edges[1].Weight = 0.1
		}, dijkstra.ErrInexactArithmetic},
		{"original cost overflow", []int{0, 1}, math.MaxFloat64, func(f *dijkstra.SearchTestWitnessFixture, _ *dijkstra.SearchOptions) {
			f.Edges[0].Weight = math.MaxFloat64
			f.Edges[1].Weight = math.MaxFloat64
		}, dijkstra.ErrDistanceOverflow},
		{"outside exact cutoff", []int{0, 1}, 3, func(_ *dijkstra.SearchTestWitnessFixture, c *dijkstra.SearchOptions) { c.MaxDistance = 2 }, dijkstra.ErrNoPath},
		{"wrong terminal", []int{0}, 1, nil, dijkstra.ErrNoPath},
		{"wrong claimed original cost", []int{0, 1}, 4, nil, dijkstra.ErrNoPath},
		{"empty route between distinct terminals", nil, 0, nil, dijkstra.ErrNoPath},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fixture := searchWitnessFixture()
			config := dijkstra.DefaultSearchOptions()
			if tc.mutate != nil {
				tc.mutate(&fixture, &config)
			}
			result, err := dijkstra.SearchTestPublishPath(context.Background(), fixture, source, target, config, tc.arcs, tc.distance)
			mustErrorIs(t, err, tc.want)
			if result != nil {
				t.Fatalf("invalid certificate published: %+v", result)
			}
		})
	}
	// A self query cannot be classified as unreachable even with an empty witness.
	result, err := dijkstra.SearchTestPublishPath(context.Background(), searchWitnessFixture(), source, source, dijkstra.DefaultSearchOptions(), nil, math.Inf(1))
	mustBalancedError(t, result, err, dijkstra.ErrNoPath)
	// Positive control: the verifier preserves original IDs in their traversal order.
	result, err = dijkstra.SearchTestPublishPath(context.Background(), searchWitnessFixture(), source, target, dijkstra.DefaultSearchOptions(), []int{0, 1}, 3)
	if err != nil || result == nil || !result.Reachable || result.Distance != 3 || !slices.Equal(result.EdgeIDs, []string{"start", "finish"}) {
		t.Fatalf("valid certificate: %+v err=%v", result, err)
	}
}

// TestPublishSearchPath_CancellationAtPublication proves all completion paths observe cancellation.
// An already valid route or an unreachable classification cannot bypass the final context check.
//
// Implementation:
//   - Stage 1: Supply the same valid two-edge witness for each reachable case.
//   - Stage 2: Cancel during its first or second arc, or after successful verification.
//   - Stage 3: Separately cancel before publishing known unreachability.
//
// Behavior highlights:
//   - Both the standard cancellation sentinel and custom cause are preserved.
//
// Inputs:
//   - t: test scope with synchronous cancellation instrumentation.
//
// Returns:
//   - None; any partial result or lost error identity fails the test.
//
// Errors:
//   - context.Canceled and the independent caller cause.
//
// Determinism:
//   - Exact checkpoints, no sleep or goroutine scheduling.
//
// Complexity:
//   - Time and Space O(V+E+A+k) per verification.
//
// Notes:
//   - This directly exercises the verifier, not an earlier facade checkpoint.
//
// AI-Hints:
//   - Do not use a pre-canceled public Search to claim coverage of final publication.
func TestPublishSearchPath_CancellationAtPublication(t *testing.T) {
	const firstArc, secondArc, finalCheck = 1, 2, 3
	cause := errors.New("publication permission revoked")
	for _, tc := range []struct {
		name     string
		stop     int
		arcs     []int
		distance float64
	}{
		{"first arc", firstArc, []int{0, 1}, 3},
		{"second arc", secondArc, []int{0, 1}, 3},
		{"final certificate", finalCheck, []int{0, 1}, 3},
		{"unreachable completion", firstArc, nil, math.Inf(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newSearchCheckpointContext(t, tc.stop, cause)
			result, err := dijkstra.SearchTestPublishPath(ctx, searchWitnessFixture(), 0, 2, dijkstra.DefaultSearchOptions(), tc.arcs, tc.distance)
			mustSearchCanceled(t, result, err, ctx)
		})
	}
}
