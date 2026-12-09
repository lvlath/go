// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs_test protects cycle identity and mixed-graph cyclicity against independent mathematics.
// Regression tests call the public facade and keep every actual test outside package dfs.
package dfs_test

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// Compile-time checks preserve the shared typed-nil protocol without reflection.
var (
	_ core.Nilable = (*dfs.Result)(nil)
	_ core.Nilable = (*dfs.CycleDetectionResult)(nil)
)

// TestDetectCycles_SignatureCollisionAndTokenOrder protects distinct canonical witnesses.
// Composite IDs containing delimiters must not merge separate discovered cycles.
//
// Implementation:
//   - Stage 1: Build cycles that collide under comma joining, plus a binary/colon-bearing cycle.
//   - Stage 2: Assert the full ordered witness list and unchanged repeated-call results.
//   - Stage 3: Mutate one result and verify that another result retains independent storage.
//
// Behavior highlights:
//   - Identity and publication order are independent of length framing.
//
// Inputs:
//   - t: test context; valid fixed directed graph.
//
// Returns:
//   - None.
//
// Errors:
//   - No setup or traversal error is expected.
//
// Determinism:
//   - Exact element-wise lexical order, including IDs with common prefixes.
//
// Complexity:
//   - Bounded fixture; graph traversal and witness processing follow the public kernel cost.
//
// Notes:
//   - A comma-bearing ID is one vertex, not two.
//
// AI-Hints:
//   - Compare nested slices exactly, never using delimiter-joined signatures.
func TestDetectCycles_SignatureCollisionAndTokenOrder(t *testing.T) {
	const compositeID = "B,C"
	const binaryID = "B:\x00C"
	graph := mustBuildCoverageGraph(t, [][2]string{
		{"A", compositeID}, {compositeID, "A"},
		{"A", "B"}, {"B", "C"}, {"C", "A"},
		{"A", binaryID}, {binaryID, "A"},
	}, core.WithDirected(true))
	want := [][]string{{"A", "B", "C", "A"}, {"A", compositeID, "A"}, {"A", binaryID, "A"}}
	first, err := dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, first, true, want)
	second, err := dfs.DetectCyclesContext(context.Background(), graph)
	mustNoError(t, err)
	mustCycleResult(t, second, true, want)
	// Independently published artifacts must not alias one another.
	first.Cycles[0][0] = coverageMutationMarker
	first.Cycles[1] = nil
	mustCycleResult(t, second, true, want)
}

// TestCycleSignature_InjectiveBoundedByteDomain checks identity without assuming its private format.
// All short sequences over ambiguous textual and binary tokens must encode injectively.
//
// Implementation:
//   - Stage 1: Enumerate sequences of zero through three tokens from a fixed alphabet.
//   - Stage 2: Record encoded keys together with independent sequence values.
//   - Stage 3: Reject every collision between distinct sequences and verify repeatability.
//
// Behavior highlights:
//   - Includes empty tokens, punctuation, shared prefixes, Unicode bytes, and invalid UTF-8.
//
// Inputs:
//   - t: owning test context.
//
// Returns:
//   - None.
//
// Errors:
//   - Any collision is fatal.
//
// Determinism:
//   - Fixed alphabet and sequence lengths; no random generator.
//
// Complexity:
//   - O(sum(A^n * n)) token work for bounded alphabet A and maximum length three.
//
// Notes:
//   - Empty tokens are useful encoder tests even though core disallows empty vertex IDs.
//
// AI-Hints:
//   - Do not compare encoded keys for witness sort order.
func TestCycleSignature_InjectiveBoundedByteDomain(t *testing.T) {
	const maxTokens = 3
	const alphabetSize = 10
	const expectedSequences = 1 + alphabetSize + alphabetSize*alphabetSize + alphabetSize*alphabetSize*alphabetSize
	alphabet := [alphabetSize]string{"", "a", "a,b", "b", ",", ":", "1:a", "\x00", "\xff", "\u00e9"}
	seen := make(map[string][]string)
	var enumerate func([]string)
	enumerate = func(sequence []string) {
		key := dfs.CycleSignatureForTest(sequence)
		if earlier, exists := seen[key]; exists && !slices.Equal(earlier, sequence) {
			t.Fatalf("identity collision: %q and %q", earlier, sequence)
		}
		seen[key] = slices.Clone(sequence)
		mustEqualString(t, dfs.CycleSignatureForTest(slices.Clone(sequence)), key, "stable sequence key")
		if len(sequence) == maxTokens {
			return
		}
		for _, token := range alphabet {
			enumerate(append(sequence, token))
		}
	}
	enumerate(nil)
	mustEqualInt(t, len(seen), expectedSequences, "all bounded sequences have distinct identities")
}

// TestDetectCycles_MixedOrientationAndQuotientWitnesses checks exact orientation and expansion.
// A graph default must not influence the meaning of a particular edge or witness.
//
// Implementation:
//   - Stage 1: Build each topology under both default orientations.
//   - Stage 2: Assert independently derived canonical witnesses and exact cyclicity.
//   - Stage 3: Check every published witness against the original edge occurrences.
//
// Behavior highlights:
//   - Covers directed reversal, all-undirected reversal, Black-branch loss, internal arcs, and quotient expansion.
//
// Inputs:
//   - t: test context; each case defines its actual edge orientations.
//
// Returns:
//   - None.
//
// Errors:
//   - No construction or traversal error is expected.
//
// Determinism:
//   - Same fixture and explicit edge order imply the same witnesses for either graph default.
//
// Complexity:
//   - Small bounded fixtures plus the independent exhaustive cycle oracle.
//
// Notes:
//   - A quotient cycle must expand to original endpoints, not representative-only placeholders.
//
// AI-Hints:
//   - A Gray-only scan of the original mixed relation misses the Black-branch regression.
func TestDetectCycles_MixedOrientationAndQuotientWitnesses(t *testing.T) {
	cases := []struct {
		name     string
		vertices []string
		edges    []mixedFixtureEdge
		want     [][]string
	}{
		{"directed_orientation", []string{"A", "B", "C"}, []mixedFixtureEdge{{"A", "C", true}, {"C", "B", true}, {"B", "A", true}}, [][]string{{"A", "C", "B", "A"}}},
		{"undirected_reversal", []string{"A", "B", "C"}, []mixedFixtureEdge{{"A", "C", false}, {"C", "B", false}, {"B", "A", false}}, [][]string{{"A", "B", "C", "A"}}},
		// Raw mixed DFS first finishes B via A--B, then incorrectly ignores C->B as Black.
		{"black_branch_cycle", []string{"A", "B", "C"}, []mixedFixtureEdge{{"A", "B", false}, {"A", "C", true}, {"C", "B", true}}, [][]string{{"A", "C", "B", "A"}}},
		// The directed arc lies inside one component; the tree path joins sibling branches.
		{"internal_arc_lca", []string{"A", "B", "C", "D"}, []mixedFixtureEdge{{"A", "B", false}, {"A", "C", false}, {"C", "D", false}, {"D", "B", true}}, [][]string{{"A", "C", "D", "B", "A"}}},
		// Three quotient components require original endpoints on both sides of every arc.
		{"three_component_expansion", []string{"A", "B", "C", "D", "E", "F", "G"}, []mixedFixtureEdge{{"A", "B", false}, {"C", "D", false}, {"E", "F", false}, {"G", "F", false}, {"B", "D", true}, {"C", "G", true}, {"E", "A", true}}, [][]string{{"A", "B", "D", "C", "G", "F", "E", "A"}}},
		{"directed_and_undirected_parallel", []string{"A", "B"}, []mixedFixtureEdge{{"A", "B", false}, {"B", "A", true}}, [][]string{{"A", "B", "A"}}},
		{"two_distinct_undirected_edges", []string{"A", "B"}, []mixedFixtureEdge{{"A", "B", false}, {"B", "A", false}}, [][]string{{"A", "B", "A"}}},
		{"one_undirected_edge", []string{"A", "B"}, []mixedFixtureEdge{{"A", "B", false}}, nil},
		{"quotient_dag", []string{"A", "B", "C", "D", "E"}, []mixedFixtureEdge{{"A", "B", false}, {"C", "D", false}, {"A", "C", true}, {"B", "D", true}, {"D", "E", true}}, nil},
		{"mixed_loops", []string{"A", "B"}, []mixedFixtureEdge{{"A", "A", false}, {"A", "A", true}, {"B", "B", true}}, [][]string{{"A", "A"}, {"B", "B"}}},
	}
	for _, tc := range cases {
		for _, defaultDirected := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/default=%t", tc.name, defaultDirected), func(t *testing.T) {
				graph := mustBuildMixedCycleGraph(t, tc.vertices, tc.edges, defaultDirected)
				result, err := dfs.DetectCyclesContext(context.Background(), graph)
				mustNoError(t, err)
				mustCycleResult(t, result, len(tc.want) != 0, tc.want)
				mustValidateMixedWitnesses(t, result, tc.vertices, tc.edges)
				hasCycle, err := dfs.HasCycleContext(context.Background(), graph)
				mustNoError(t, err)
				mustEqualBool(t, hasCycle, len(tc.want) != 0, "mixed summary")
			})
		}
	}
}

// TestDetectCycles_UndirectedParallelEdgeIdentity distinguishes a real multigraph cycle from backtracking.
// A tree edge and its reverse incidence are one edge; a distinct parallel edge is another.
//
// Implementation:
//   - Stage 1: Build one undirected edge and establish acyclicity.
//   - Stage 2: Add another edge with a different ID and require a two-edge witness.
//   - Stage 3: Remove only the second edge and verify that the cycle disappears.
//
// Behavior highlights:
//   - Edge identity, not parent vertex equality, determines the suppressed backtrack.
//
// Inputs:
//   - t: owning test context.
//
// Returns:
//   - None.
//
// Errors:
//   - No construction, mutation between calls, or traversal error is expected.
//
// Determinism:
//   - Two canonical vertex IDs and a fixed edge insertion sequence.
//
// Complexity:
//   - O(1) for the bounded two-vertex fixture.
//
// Notes:
//   - Mutations occur only between completed calls.
//
// AI-Hints:
//   - Do not suppress every undirected edge whose endpoint equals the parent.
func TestDetectCycles_UndirectedParallelEdgeIdentity(t *testing.T) {
	graph := mustBuildCoverageGraph(t, [][2]string{{"A", "B"}}, core.WithMultiEdges())
	result, err := dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, result, false, nil)
	second, err := graph.AddEdge("B", "A", coverageUnweightedEdgeWeight)
	mustNoError(t, err)
	result, err = dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, result, true, [][]string{{"A", "B", "A"}})
	mustNoError(t, graph.RemoveEdge(second))
	result, err = dfs.DetectCycles(graph)
	mustNoError(t, err)
	mustCycleResult(t, result, false, nil)
}

// TestDetectCycles_MixedFiniteDomainOracle proves soundness and cyclicity over a finite topology domain.
// Every subset of nine independent mixed relations on three vertices is checked under both defaults.
//
// Implementation:
//   - Stage 1: Enumerate each subset of undirected and both directed relations for each pair.
//   - Stage 2: Build each graph with verified edge and vertex counts.
//   - Stage 3: Check exact cyclicity, witness realizability, canonical order, and default invariance.
//
// Behavior highlights:
//   - The oracle enumerates distinct-edge paths rather than reproducing quotient DFS.
//
// Inputs:
//   - t: owning test context.
//
// Returns:
//   - None.
//
// Errors:
//   - Any oracle mismatch or construction failure is fatal.
//
// Determinism:
//   - 512 topology subsets times two default policies, no randomness.
//
// Complexity:
//   - Fixed finite search over three vertices and at most nine edges.
//
// Notes:
//   - Exhaustive for this bounded domain only, not a claim about exhaustive witness listing.
//
// AI-Hints:
//   - Verify the original edge occurrences, not only the quotient or the boolean facade.
func TestDetectCycles_MixedFiniteDomainOracle(t *testing.T) {
	vertices := []string{"A", "B", "C"}
	candidates := []mixedFixtureEdge{
		{"A", "B", false}, {"A", "B", true}, {"B", "A", true},
		{"A", "C", false}, {"A", "C", true}, {"C", "A", true},
		{"B", "C", false}, {"B", "C", true}, {"C", "B", true},
	}
	for mask := 0; mask < 1<<len(candidates); mask++ {
		edges := make([]mixedFixtureEdge, 0, len(candidates))
		for bit, edge := range candidates {
			if mask&(1<<bit) != 0 {
				edges = append(edges, edge)
			}
		}
		var reference [][]string
		for _, directed := range []bool{false, true} {
			graph := mustBuildMixedCycleGraph(t, vertices, edges, directed)
			result, err := dfs.DetectCycles(graph)
			if err != nil {
				t.Fatalf("mask=%d default=%t: %v", mask, directed, err)
			}
			mustValidateMixedWitnesses(t, result, vertices, edges)
			if directed {
				mustEqualNestedSlice(t, result.Cycles, reference)
			} else {
				reference = result.Cycles
			}
		}
	}
}

// TestDetectCyclesContext_ValidationAndCancellation checks the all-or-nothing publication boundary.
// The context-aware witness and boolean facades share validation and preserve context sentinels.
//
// Implementation:
//   - Stage 1: Verify graph-first validation and explicit nil-context rejection.
//   - Stage 2: Check pre-cancellation and an already expired deadline.
//   - Stage 3: Cancel at every observed logical checkpoint in a mixed cyclic graph.
//
// Behavior highlights:
//   - No canceled invocation publishes partial witnesses or a successful false summary.
//
// Inputs:
//   - t: owning test context.
//
// Returns:
//   - None.
//
// Errors:
//   - ErrGraphNil, ErrOptionViolation, context.Canceled, context.DeadlineExceeded.
//
// Determinism:
//   - An expired absolute deadline and logical cancellation checkpoints avoid timing races.
//
// Complexity:
//   - O(Q) bounded invocations, with Q the number of cooperative checkpoints exercised.
//
// Notes:
//   - This tests cancellation observation, not immediate interruptibility of sorting or core calls.
//
// AI-Hints:
//   - Never use short sleeps or tight live deadlines for golden tests.
func TestDetectCyclesContext_ValidationAndCancellation(t *testing.T) {
	result, err := dfs.DetectCyclesContext(nil, nil)
	mustErrorIs(t, err, dfs.ErrGraphNil)
	mustNilState(t, result, true, "graph-first validation")
	graph := mustBuildMixedCycleGraph(t, []string{"A", "B", "C", "D", "E"}, []mixedFixtureEdge{
		{"A", "B", false}, {"A", "C", true}, {"C", "B", true}, {"D", "E", false}, {"E", "D", true},
	}, false)
	result, err = dfs.DetectCyclesContext(nil, graph)
	mustErrorIs(t, err, dfs.ErrOptionViolation)
	mustNilState(t, result, true, "nil context")
	hasCycle, err := dfs.HasCycleContext(nil, graph)
	mustErrorIs(t, err, dfs.ErrOptionViolation)
	mustEqualBool(t, hasCycle, false, "failed summary")
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	result, err = dfs.DetectCyclesContext(canceled, graph)
	mustErrorIs(t, err, context.Canceled)
	mustNilState(t, result, true, "pre-canceled result")
	hasCycle, err = dfs.HasCycleContext(canceled, graph)
	mustErrorIs(t, err, context.Canceled)
	mustEqualBool(t, hasCycle, false, "pre-canceled summary")
	expired, release := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer release()
	result, err = dfs.DetectCyclesContext(expired, graph)
	mustErrorIs(t, err, context.DeadlineExceeded)
	mustNilState(t, result, true, "expired result")
	// Exhaust the logical checkpoint sequence, including traversal and final publication.
	const maxCheckpointBudget = 128
	completed := false
	for budget := 1; budget <= maxCheckpointBudget; budget++ {
		ctx, stop := context.WithCancel(context.Background())
		checkpoint := &cycleCheckpointContext{Context: ctx, cancel: stop, remaining: budget}
		result, err = dfs.DetectCyclesContext(checkpoint, graph)
		stop()
		if err == nil {
			mustCycleResult(t, result, true, [][]string{{"A", "C", "B", "A"}, {"D", "E", "D"}})
			completed = true
			break
		}
		mustErrorIs(t, err, context.Canceled)
		mustNilState(t, result, true, "checkpoint cancellation must discard witnesses")
	}
	mustEqualBool(t, completed, true, "bounded checkpoint sweep reaches successful completion")
}

// TestDetectCycles_MixedDefensiveMissingEndpoint preserves core error identity across quotient traversal.
// This intentionally malformed fixture is isolated and never models supported graph mutation.
//
// Implementation:
//   - Stage 1: Inject an absent destination into a mixed-enabled directed relation.
//   - Stage 2: Run both cycle facades and check both sentinel identities and failure results.
//
// Behavior highlights:
//   - Deferred directed arcs cannot turn malformed input into false acyclic success.
//
// Inputs:
//   - t: owning test context; edge alias restored by the fixture cleanup.
//
// Returns:
//   - None.
//
// Errors:
//   - ErrNeighborFetch and core.ErrVertexNotFound or core.ErrEmptyVertexID.
//
// Determinism:
//   - The fault is injected before traversal; there are no concurrent mutations.
//
// Complexity:
//   - O(1) for each bounded fixture.
//
// Notes:
//   - Normal core construction forbids this invalid topology.
//
// AI-Hints:
//   - Do not change production traversal to manufacture otherwise unreachable faults.
func TestDetectCycles_MixedDefensiveMissingEndpoint(t *testing.T) {
	for _, tc := range []struct {
		target string
		cause  error
	}{
		{coverageFaultMissingVertex, core.ErrVertexNotFound}, {"", core.ErrEmptyVertexID},
	} {
		graph := mustBuildCoverageFaultGraph(t, true, coverageFaultSource, tc.target, core.WithMixedEdges())
		result, err := dfs.DetectCycles(graph)
		mustErrorIs(t, err, dfs.ErrNeighborFetch)
		mustErrorIs(t, err, tc.cause)
		mustNilState(t, result, true, "mixed failure result")
		hasCycle, err := dfs.HasCycle(graph)
		mustErrorIs(t, err, tc.cause)
		mustEqualBool(t, hasCycle, false, "mixed failure summary")
	}
}
