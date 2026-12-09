// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dijkstra_test validates snapshot admission, context checkpoints and topology integrity.
// Tests distinguish caller-input failures from defensive checks on corrupted edge records.
package dijkstra_test

import (
	"context"
	"errors"
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
)

// TestSearch_RejectsInvalidSnapshotDomain checks the cloned graph's admission contract.
// Neither a self query nor a heuristic method can hide an invalid vertex domain.
//
// Implementation:
//   - Stage 1: Create weighted and unweighted graph fixtures with known terminals.
//   - Stage 2: Query each invalid domain through the public Search facade.
//   - Stage 3: Verify the specific sentinel and absence of a partial result.
//
// Behavior highlights:
//   - Weighted capability and source validation precede target lookup.
//
// Inputs:
//   - t: Go test scope; graphs have a single directed relation or two vertices.
//
// Returns:
//   - None; test assertions enforce exact error classifications.
//
// Errors:
//   - ErrUnweightedGraph, ErrSourceNotFound and ErrTargetNotFound.
//
// Determinism:
//   - Independent fixed fixtures, no concurrent mutation.
//
// Complexity:
//   - Constant fixture size; each call includes normal snapshot preparation.
//
// Notes:
//   - Public graph-domain checks are not duplicated in a test-only adapter.
//
// AI-Hints:
//   - Missing source is not a missing target, even if both are absent.
func TestSearch_RejectsInvalidSnapshotDomain(t *testing.T) {
	weighted := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, weighted, "S", "T", "direct", 1)
	unweighted, err := core.NewGraph(core.WithDirected(true))
	if err != nil {
		t.Fatal(err)
	}
	searchTestEdge(t, unweighted, "S", "T", "direct", 0)
	for _, tc := range []struct {
		name           string
		graph          *core.Graph
		source, target string
		want           error
	}{
		{"unweighted", unweighted, "S", "T", dijkstra.ErrUnweightedGraph},
		{"missing source", weighted, "absent", "T", dijkstra.ErrSourceNotFound},
		{"both absent", weighted, "absent", "missing", dijkstra.ErrSourceNotFound},
		{"missing target", weighted, "S", "absent", dijkstra.ErrTargetNotFound},
		{"missing self", weighted, "absent", "absent", dijkstra.ErrSourceNotFound},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, callErr := dijkstra.Search(tc.graph, tc.source, tc.target)
			mustBalancedError(t, result, callErr, tc.want)
		})
	}
}

// TestSearch_CorruptDirectedDestinationRejectsSnapshot exercises the missing-endpoint guard.
// A directed edge with a foreign To survives Clone but must not become an effective arc.
//
// Implementation:
//   - Stage 1: Build a valid directed edge and retain its original destination.
//   - Stage 2: Deliberately corrupt only the destination through a live edge alias.
//   - Stage 3: Search between the original known terminals and require the core sentinel.
//
// Behavior highlights:
//   - A corrupt destination is not equivalent to an unreachable known target.
//
// Inputs:
//   - t: test scope; mutation is synchronous and confined to a private graph.
//
// Returns:
//   - None; a successful or partial PathResult fails the test.
//
// Errors:
//   - core.ErrVertexNotFound from the prepared edge-endpoint check.
//
// Determinism:
//   - Exactly one directed record is corrupted and restored on cleanup.
//
// Complexity:
//   - O(V+E) snapshot work plus sorted enumeration; constant fixture size.
//
// Notes:
//   - The normal core contract treats live edge records as read-only. This is a
//     deliberate defensive fault injection, not supported graph mutation.
//   - Keep From valid and Directed true: Clone indexes the origin's adjacency map.
//
// AI-Hints:
//   - Never corrupt a source endpoint or an undirected endpoint in this fixture;
//     doing so could fail inside core.Clone before the adapter is reached.
func TestSearch_CorruptDirectedDestinationRejectsSnapshot(t *testing.T) {
	graph := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, graph, "S", "T", "direct", 1)
	edge, err := graph.GetEdge("direct")
	if err != nil {
		t.Fatal(err)
	}
	original := edge.To
	t.Cleanup(func() { edge.To = original })
	// Both requested vertices still exist; only the stored edge destination is foreign.
	edge.To = "foreign"
	result, err := dijkstra.Search(graph, "S", "T")
	mustBalancedError(t, result, err, core.ErrVertexNotFound)
}

// TestSearch_CancellationAcrossSnapshotAndForwardStages checks each synchronous guard.
// A real cancel-cause context is canceled at named checkpoints in a tiny fixed topology.
//
// Implementation:
//   - Stage 1: Build one directed edge so every preparation stage has one predictable scan.
//   - Stage 2: Cancel independently before clone, after clone, during both scans and at completion.
//   - Stage 3: Repeat for forward loop, arc processing and final settlement; check both error identities.
//
// Behavior highlights:
//   - No timeout, sleep or scheduler dependency is used to target an internal phase.
//   - Ordinary cancellation without a distinct cause preserves context.Canceled.
//
// Inputs:
//   - t: test scope; one-edge graph and synchronous checkpoint instrument.
//
// Returns:
//   - None; missed checkpoints or partial publication are failures.
//
// Errors:
//   - context.Canceled and the independently supplied cause.
//
// Determinism:
//   - Fixed one-based Err observation order for this graph shape.
//
// Complexity:
//   - O(1) fixture size and number of cases; actual clone and kernel calls remain in use.
//
// Notes:
//   - These checkpoint counts describe this exact graph and method. If cooperative
//     cancellation checks are added, update the stage mapping rather than the contract.
//
// AI-Hints:
//   - A context canceled before Search only covers facade validation, not snapshot cancellation.
func TestSearch_CancellationAcrossSnapshotAndForwardStages(t *testing.T) {
	graph := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, graph, "S", "T", "direct", 1)
	const (
		facadeCheck = iota + 1
		beforeClone
		afterClone
		weightScan
		arcScan
		preparedGraph
		firstForwardPop
		forwardArc
		targetPop
		forwardCompletion
		publicationArc
		publicationCompletion
	)
	cause := errors.New("route request revoked")
	for _, tc := range []struct {
		name string
		stop int
	}{
		{"facade", facadeCheck}, {"before clone", beforeClone}, {"after clone", afterClone},
		{"weight scan", weightScan}, {"effective arc scan", arcScan}, {"prepared graph", preparedGraph},
		{"forward pop", firstForwardPop}, {"forward arc", forwardArc}, {"target pop", targetPop},
		{"forward completion", forwardCompletion}, {"publication arc", publicationArc}, {"publication completion", publicationCompletion},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newSearchCheckpointContext(t, tc.stop, cause)
			result, err := dijkstra.Search(graph, "S", "T", dijkstra.WithSearchContext(ctx))
			mustSearchCanceled(t, result, err, ctx)
		})
	}
	// Without a distinct cause, checkSearchContext must return the standard sentinel itself.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	result, err := dijkstra.Search(graph, "S", "T", dijkstra.WithSearchContext(ctx))
	mustBalancedError(t, result, err, context.Canceled)
}

// TestSearch_CustomOptionIntegrityAndProjection protects scalar validation after custom setters.
// Invalid local fields must fail immediately, even when a later built-in option could repair them.
//
// Implementation:
//   - Stage 1: Supply invalid projected legacy limits and custom method/context values.
//   - Stage 2: Append a valid repair option after every invalid mutation.
//   - Stage 3: Require the first scalar error and nil result.
//
// Behavior highlights:
//   - Legacy TrackPaths is not a target-search policy field.
//
// Inputs:
//   - t: test scope, valid one-edge graph, malformed option values.
//
// Returns:
//   - None; any accepted invalid intermediate configuration fails the test.
//
// Errors:
//   - ErrBadMaxDistance, ErrBadInfEdgeThreshold, ErrInvalidSearchMethod and ErrNilContext.
//
// Determinism:
//   - Options run in explicit caller order with immediate local validation.
//
// Complexity:
//   - O(n) option work per case, no graph clone on invalid input.
//
// Notes:
//   - No private option assembler is exported for this test.
//
// AI-Hints:
//   - Returning nil from a custom callback does not authorize invalid scalar state.
func TestSearch_CustomOptionIntegrityAndProjection(t *testing.T) {
	graph := searchTestGraph(t, core.WithDirected(true))
	searchTestEdge(t, graph, "S", "T", "direct", 1)
	badDistance, badWall := dijkstra.DefaultOptions(), dijkstra.DefaultOptions()
	badDistance.MaxDistance = -1
	badWall.InfEdgeThreshold = 0
	for _, tc := range []struct {
		name        string
		bad, repair dijkstra.SearchOption
		want        error
	}{
		{"projected cutoff", dijkstra.WithTraversalPolicy(badDistance), dijkstra.WithSearchMaxDistance(1), dijkstra.ErrBadMaxDistance},
		{"projected wall", dijkstra.WithTraversalPolicy(badWall), dijkstra.WithSearchInfEdgeThreshold(2), dijkstra.ErrBadInfEdgeThreshold},
		{"custom method", func(c *dijkstra.SearchOptions) error { c.Method = dijkstra.SearchMethod(255); return nil }, dijkstra.WithSearchMethod(dijkstra.SearchDijkstra), dijkstra.ErrInvalidSearchMethod},
		{"custom context", func(c *dijkstra.SearchOptions) error { c.Context = nil; return nil }, dijkstra.WithSearchContext(context.Background()), dijkstra.ErrNilContext},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, err := dijkstra.Search(graph, "S", "T", tc.bad, tc.repair)
			mustBalancedError(t, result, err, tc.want)
		})
	}
}

// TestOtherEndpoint_RejectsAbsentAndNonincidentRelations defends the shared endpoint law.
// A nil edge, reverse directed edge or unrelated undirected edge cannot identify a neighbor.
//
// Implementation:
//   - Stage 1: Define directed and undirected records independently of live graph storage.
//   - Stage 2: Exercise invalid and valid incidence through the test-only bridge.
//   - Stage 3: Verify the returned endpoint and validity flag exactly.
//
// Behavior highlights:
//   - Reverse traversal is legal only for undirected edges.
//
// Inputs:
//   - t: Go test scope; one original edge per case.
//
// Returns:
//   - None; a mismatched endpoint or acceptance flag fails the test.
//
// Errors:
//   - None; invalid relations return an empty ID and false.
//
// Determinism:
//   - Exact endpoint comparison, independent of graph ordering.
//
// Complexity:
//   - O(1) per constant-size record; no graph allocation.
//
// Notes:
//   - This is a direct unit test of a private shared helper, not a fake graph traversal.
//
// AI-Hints:
//   - Do not mutate live graph aliases simply to reach this helper's invalid cases.
func TestOtherEndpoint_RejectsAbsentAndNonincidentRelations(t *testing.T) {
	directed := &core.Edge{From: "S", To: "T", Directed: true}
	undirected := &core.Edge{From: "S", To: "T"}
	for _, tc := range []struct {
		name          string
		edge          *core.Edge
		current, want string
		valid         bool
	}{
		{"nil edge", nil, "S", "", false},
		{"incoming directed", directed, "T", "", false},
		{"unrelated undirected", undirected, "Z", "", false},
		{"outgoing directed", directed, "S", "T", true},
		{"reverse undirected", undirected, "T", "S", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			endpoint, valid := dijkstra.SearchTestOtherEndpoint(tc.edge, tc.current)
			if endpoint != tc.want || valid != tc.valid {
				t.Fatalf("endpoint=%q valid=%t want=%q valid=%t", endpoint, valid, tc.want, tc.valid)
			}
		})
	}
}
