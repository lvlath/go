// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs_test exercises cycle witness publication.
// This file protects canonical identity, parallel-edge deduplication, and witness ownership.
package dfs_test

import (
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// AI-HINTS (file):
//   - Parallel directed back-edges may produce the same vertex-cycle witness.
//   - Test exact canonical witness order, not an unordered set of joined signatures.
//   - Verify both the reverse and forward representatives using supported graph fixtures.

// TestDetectCycles_ParallelBackEdgesDeduplicateWitness verifies vertex-cycle identity.
// Multiple distinct directed back-edges must not produce duplicate canonical vertex witnesses.
//
// Implementation:
//   - Stage 1: Build a directed multigraph with repeated back-edges and a second cycle.
//   - Stage 2: Invoke DetectCycles once and compare the complete witness artifact.
//   - Stage 3: Mutate one caller-owned witness and verify the other remains independent.
//
// Behavior highlights:
//   - Three parallel edges closing the same vertex path produce one witness.
//   - A distinct cycle reached from the first one must still be published.
//
// Inputs:
//   - t: test context; topology has nine explicitly validated edge insertions.
//
// Returns:
//   - None.
//
// Errors:
//   - No construction or traversal error is expected.
//
// Determinism:
//   - Core edge-ID order determines the DFS path; canonical witness order is exact.
//
// Complexity:
//   - Time O(V+E) plus witness reconstruction, canonicalization, and sorting.
//   - Space O(V+E+W) including the fixture and stored witness elements W.
//
// Notes:
//   - Vertex witnesses do not enumerate the identities of parallel edges.
//
// AI-Hints:
//   - Do not disable multigraph capability or ignore failed insertions in this fixture.
//   - A duplicate back-edge must not suppress a distinct later witness.
func TestDetectCycles_ParallelBackEdgesDeduplicateWitness(t *testing.T) {
	// Three distinct C->A edges close exactly the same active path A->B->C.
	graph := mustBuildCoverageGraph(t, [][2]string{
		{"A", "B"}, {"B", "C"},
		{"C", "A"}, {"C", "A"}, {"C", "A"},
		{"C", "D"}, {"D", "E"}, {"E", "D"},
		{"F", "G"},
	}, core.WithDirected(true), core.WithMultiEdges())

	// Exact edge count is already enforced by the shared fixture builder.
	// Verify both cycles; neither repeated witnesses nor unrelated acyclic edges are valid output.
	result, err := dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, result, true, [][]string{
		{"A", "B", "C", "A"},
		{"D", "E", "D"},
	})

	// Both witnesses have independent writable storage owned by the caller.
	// Mutating the first witness must not corrupt any element of the second one.
	for index := range result.Cycles[0] {
		result.Cycles[0][index] = coverageMutationMarker
	}
	mustEqualSlice(t, result.Cycles[1], []string{"D", "E", "D"})
}

// TestDetectCycles_UndirectedReverseCanonicalRepresentative verifies reversal equivalence.
// The first cycle is traversed in reverse lexical order, while the second prefers forward order.
//
// Implementation:
//   - Stage 1: Build two undirected cycles sharing one articulation vertex and an acyclic region.
//   - Stage 2: Detect cycles in the stable edge-ID order.
//   - Stage 3: Require the exact closed canonical witnesses.
//
// Behavior highlights:
//   - Reverse canonicalization is required for A->C->B->A.
//   - Forward canonicalization remains correct for C->D->E->C.
//
// Inputs:
//   - t: test context; graph is undirected and has seven edges.
//
// Returns:
//   - None.
//
// Errors:
//   - No error is expected.
//
// Determinism:
//   - Insertion order gives the fixed edge-ID ordering for both active paths.
//
// Complexity:
//   - Time O(V+E) plus witness processing and core ordering; Space O(V+E+W).
//
// Notes:
//   - Shared vertices do not make distinct witnesses equivalent.
//
// AI-Hints:
//   - Start the first cycle through C, not B, to force the reverse representative to win.
func TestDetectCycles_UndirectedReverseCanonicalRepresentative(t *testing.T) {
	// A is the first root and its first edge leads to C; the raw witness is A,C,B,A.
	graph := mustBuildCoverageGraph(t, [][2]string{
		{"A", "C"}, {"C", "B"}, {"B", "A"},
		{"C", "D"}, {"D", "E"}, {"E", "C"},
		{"F", "G"},
	}, core.WithDirected(false))

	// An isolated vertex must not alter the canonical witness set.
	mustNoError(t, graph.AddVertex("H"))

	// Require the reverse winner in the first witness and the forward winner in the second.
	result, err := dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, result, true, [][]string{
		{"A", "B", "C", "A"},
		{"C", "D", "E", "C"},
	})
}
