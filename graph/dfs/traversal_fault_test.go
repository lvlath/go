// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs_test exercises defensive traversal error transport and relation guards.
// This file contains isolated fault-injection tests, not supported graph usage examples.
package dfs_test

import (
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// AI-HINTS (file):
//   - Deliberate malformed-edge fixtures test defensive paths only; they are not supported usage.
//   - Never mutate a published edge in production or concurrently with traversal.
//   - Preserve both the DFS error classification and the originating core sentinel.
//   - Keep every fault local to its owning test and restore the edge at cleanup.

// TestTraversal_DefensiveNeighborFailurePreservesBothCauses verifies error transport.
// An isolated malformed-edge fixture forces core.Neighbors to fail during recursive traversal.
//
// Implementation:
//   - Stage 1: Inject a missing or empty destination into an otherwise valid local graph.
//   - Stage 2: Exercise DetectCycles, HasCycle, DFS, and TopologicalSort sequentially.
//   - Stage 3: Verify both error identities and each API's result-publication policy.
//
// Behavior highlights:
//   - Cycle detection and topological sorting do not publish incomplete success artifacts.
//   - DFS returns a partial result with no authoritative finish order.
//   - The lower-level core error remains available through errors.Is.
//
// Inputs:
//   - t: test context; each subtest owns an isolated fault-injection graph.
//
// Returns:
//   - None.
//
// Errors:
//   - ErrNeighborFetch plus core.ErrVertexNotFound or core.ErrEmptyVertexID.
//
// Determinism:
//   - Fault injection completes before traversal; there are no concurrent mutations.
//
// Complexity:
//   - Time O(1), Space O(1) for the bounded defensive fixtures.
//
// Notes:
//   - This intentionally violates edge immutability inside a test fixture only.
//   - It verifies existing defensive error transport, not a supported malformed-graph contract.
//
// AI-Hints:
//   - Never create this input by racing RemoveVertex against traversal.
//   - Do not assert a mathematically valid traversal of a deliberately malformed graph.
func TestTraversal_DefensiveNeighborFailurePreservesBothCauses(t *testing.T) {
	// The two targets exercise distinct errors emitted by the actual core.Neighbors implementation.
	cases := []struct {
		name   string
		target string
		cause  error
	}{
		{"missing_destination", coverageFaultMissingVertex, core.ErrVertexNotFound},
		{"empty_destination", "", core.ErrEmptyVertexID},
	}

	// Each graph is local to its subtest and is restored by the fixture cleanup.
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			graph := mustBuildCoverageFaultGraph(t, true, coverageFaultSource, tc.target)

			// The cycle detector must propagate the recursive error to its public boundary.
			cycles, err := dfs.DetectCycles(graph)
			mustErrorIs(t, err, dfs.ErrNeighborFetch)
			mustErrorIs(t, err, tc.cause)
			mustNilState(t, cycles, true, "failed DetectCycles result")

			// The boolean facade must retain the error, not silently report an acyclic success.
			hasCycle, err := dfs.HasCycle(graph)
			mustErrorIs(t, err, dfs.ErrNeighborFetch)
			mustErrorIs(t, err, tc.cause)
			mustEqualBool(t, hasCycle, false, "failed HasCycle summary")

			// DFS exposes diagnostic progress but must clear its finish-order artifact.
			result, err := dfs.DFS(graph, coverageFaultSource)
			mustErrorIs(t, err, dfs.ErrNeighborFetch)
			mustErrorIs(t, err, tc.cause)
			mustNilState(t, result, false, "partial DFS result after neighbor failure")
			mustNilState(t, result.Order, true, "failed DFS finish order")

			// Topological sorting must not publish an order of an invalid dependency graph.
			order, err := dfs.TopologicalSort(graph)
			mustErrorIs(t, err, dfs.ErrNeighborFetch)
			mustErrorIs(t, err, tc.cause)
			mustNilState(t, order, true, "failed topological order")
		})
	}
}

// TestTraversal_DefensiveNonincidentUndirectedEdge verifies relation rejection.
// An invalid adjacency record must not be interpreted as a valid edge from either catalog vertex.
//
// Implementation:
//   - Stage 1: Inject nonincident endpoints into a local undirected edge record.
//   - Stage 2: Run cycle detection and single-source DFS.
//   - Stage 3: Check that no phantom witness or traversal vertex is published.
//
// Behavior highlights:
//   - A failed endpoint-resolution flag is honored by both consumers.
//
// Inputs:
//   - t: test context; the fixture intentionally contains a malformed edge record.
//
// Returns:
//   - None.
//
// Errors:
//   - No error is expected from the current defensive skip branches.
//
// Determinism:
//   - No concurrency, randomness, or external mutation is involved.
//
// Complexity:
//   - Time O(1), Space O(1) for the bounded fixture.
//
// Notes:
//   - This verifies defensive skip behavior, not a general guarantee for invalid core graphs.
//
// AI-Hints:
//   - Never ignore the validity flag returned by neighborFromEdge.
func TestTraversal_DefensiveNonincidentUndirectedEdge(t *testing.T) {
	// Neither catalog endpoint is incident to the injected edge record.
	graph := mustBuildCoverageFaultGraph(t, false, coverageFaultMissingVertex, coverageFaultOtherMissingVertex)

	// The detector must skip the invalid relation rather than invent a cycle.
	cycles, err := dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, cycles, false, nil)
	mustNilState(t, cycles.Cycles, true, "nonincident edge witness list")

	// The DFS consumer must also skip the malformed relation and finish only its root.
	result, err := dfs.DFS(graph, coverageFaultSource)
	mustNoError(t, err)
	mustNilState(t, result, false, "DFS defensive relation result")
	mustEqualSlice(t, result.Order, []string{coverageFaultSource})
	mustEqualBoolMap(t, result.Visited, map[string]bool{coverageFaultSource: true})
	mustEqualIntMap(t, result.Depth, map[string]int{coverageFaultSource: 0})
	mustEqualStringMap(t, result.Parent, nil)
	mustEqualInt(t, result.SkippedNeighbors, 0, "invalid relation is not a filter rejection")
}

// TestTraversal_DefensiveForbiddenLoopIsNotPublished verifies the loop-policy guard.
// A malformed self-loop in a loop-disabled graph must not become a cycle witness or filter event.
//
// Implementation:
//   - Stage 1: Inject a self-loop into a local directed graph with loops disabled.
//   - Stage 2: Invoke DetectCycles and DFS with an observable neighbor filter.
//   - Stage 3: Require no witness, no filter invocation, and an unchanged root-only result.
//
// Behavior highlights:
//   - Loop admission precedes neighbor filtering and cycle recording.
//
// Inputs:
//   - t: test context; deliberately malformed loop-disabled fixture.
//
// Returns:
//   - None.
//
// Errors:
//   - No error is expected from the current defensive skip branches.
//
// Determinism:
//   - The injected fault is fixed before traversal starts.
//
// Complexity:
//   - Time O(1), Space O(1) for the bounded fixture.
//
// Notes:
//   - Normal graph construction rejects such a loop; this is defensive testing only.
//
// AI-Hints:
//   - Do not enable WithLoops in a fixture intended to exercise loop-policy rejection.
func TestTraversal_DefensiveForbiddenLoopIsNotPublished(t *testing.T) {
	// Preserve the loop-disabled graph policy while injecting the malformed relation.
	graph := mustBuildCoverageFaultGraph(t, true, coverageFaultSource, coverageFaultSource)
	mustEqualBool(t, graph.Looped(), false, "defensive fixture must disable loops")

	// A forbidden loop must not be published as a cycle witness.
	cycles, err := dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, cycles, false, nil)
	mustNilState(t, cycles.Cycles, true, "forbidden loop witness list")

	// Observe the filter boundary: disallowed relations must not reach caller policy hooks.
	filterCalls := 0
	result, err := dfs.DFS(graph, coverageFaultSource, dfs.WithFilterNeighbor(func(string) bool {
		filterCalls++
		return false
	}))

	// Verify that rejection occurred before filtering and before any additional vertex entry.
	mustNoError(t, err)
	mustNilState(t, result, false, "DFS forbidden-loop result")
	mustEqualSlice(t, result.Order, []string{coverageFaultSource})
	mustEqualBoolMap(t, result.Visited, map[string]bool{coverageFaultSource: true})
	mustEqualIntMap(t, result.Depth, map[string]int{coverageFaultSource: 0})
	mustEqualStringMap(t, result.Parent, nil)
	mustEqualInt(t, filterCalls, 0, "forbidden loop must be rejected before FilterNeighbor")
	mustEqualInt(t, result.SkippedNeighbors, 0, "forbidden loop is not a filter rejection")
}
