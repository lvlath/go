// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs_test exercises the caller-visible DFS API.
// This file verifies facade delegation, forest structure, and failure publication.
package dfs_test

import (
	"context"
	"errors"
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// AI-HINTS (file):
//   - Test Forest through its own facade, not only through DFS(WithFullTraversal()).
//   - Verify the complete result against an independent fixture, not another wrapper.
//   - Forest depth is local to each tree; rejected neighbors may become later roots.
//   - After a runtime failure, Order must be nil even if an earlier tree finished.
//   - HasCycle delegates to witness detection and must preserve its error protocol.

const (
	// coverageRootOnlyDepth selects an inclusive horizon containing only the root.
	coverageRootOnlyDepth = 0

	// coverageReservedOptionSlots reserves one unused slot for an ownership check.
	coverageReservedOptionSlots = 1

	// coverageOptionTraceCapacity holds the two supplied options and the reserved slot.
	coverageOptionTraceCapacity = 3
)

// TestForest_ExactStructureAcrossDisconnectedTrees verifies the public forest facade.
// The fixture includes converging dependencies, separate trees, and an isolated vertex.
//
// Implementation:
//   - Stage 1: Construct two directed regions and an isolated vertex.
//   - Stage 2: Invoke Forest without caller-supplied options.
//   - Stage 3: Compare the full post-order, visited, depth, parent, and diagnostics.
//
// Behavior highlights:
//   - The shared descendant belongs to its first DFS-tree predecessor.
//   - Every unvisited root starts with depth zero and no parent.
//
// Inputs:
//   - t: test context; graph topology is fixed by the fixture.
//
// Returns:
//   - None; fails on any structural mismatch.
//
// Errors:
//   - All graph-construction and traversal errors are unexpected.
//
// Determinism:
//   - Root IDs and edge IDs follow the core enumeration contract.
//
// Complexity:
//   - Time O(V+E) traversal plus core ordering; Space O(V+E) including the fixture.
//
// Notes:
//   - Exact maps reject both missing and unexpected entries.
//
// AI-Hints:
//   - Do not compare this forest only against DFS: both facades share the kernel.
func TestForest_ExactStructureAcrossDisconnectedTrees(t *testing.T) {
	// Build a converging dependency graph and a separate linear service region.
	graph := mustBuildCoverageGraph(t, [][2]string{
		{"A", "B"}, {"B", "D"}, {"A", "C"}, {"C", "D"},
		{"E", "F"}, {"F", "G"},
	}, core.WithDirected(true))

	// Keep an isolated vertex in the graph to verify complete forest coverage.
	mustNoError(t, graph.AddVertex("H"))

	// Exercise the actual public wrapper, including its implicit full-traversal option.
	result, err := dfs.Forest(graph)
	mustNoError(t, err)
	mustNilState(t, result, false, "Forest result")

	// The first tree owns D through B; C must not reparent the shared descendant.
	mustEqualSlice(t, result.Order, []string{"D", "B", "C", "A", "G", "F", "E", "H"})
	mustEqualBoolMap(t, result.Visited, map[string]bool{
		"A": true, "B": true, "C": true, "D": true,
		"E": true, "F": true, "G": true, "H": true,
	})
	mustEqualIntMap(t, result.Depth, map[string]int{
		"A": 0, "B": 1, "C": 1, "D": 2,
		"E": 0, "F": 1, "G": 2, "H": 0,
	})
	mustEqualStringMap(t, result.Parent, map[string]string{
		"B": "A", "C": "A", "D": "B", "F": "E", "G": "F",
	})
	mustEqualInt(t, result.SkippedNeighbors, 0, "unfiltered forest must not report filter rejections")
}

// TestForest_EmptyGraph verifies the successful zero-vertex boundary.
// Empty coverage is a valid forest, not a missing-start failure.
//
// Implementation:
//   - Stage 1: Construct an empty directed graph.
//   - Stage 2: Invoke Forest and inspect the entire result shape.
//
// Behavior highlights:
//   - A concrete result is returned even when no tree is created.
//
// Inputs:
//   - t: test context.
//
// Returns:
//   - None.
//
// Errors:
//   - No error is expected.
//
// Determinism:
//   - Empty order and maps are independent of graph enumeration.
//
// Complexity:
//   - Time O(1), Space O(1) for the empty fixture.
//
// Notes:
//   - Empty and nil containers are equivalent here unless the public contract says otherwise.
//
// AI-Hints:
//   - Do not reuse single-source missing-start expectations for Forest.
func TestForest_EmptyGraph(t *testing.T) {
	// Construct the empty domain without inventing an artificial root.
	graph := mustBuildCoverageGraph(t, nil, core.WithDirected(true))

	// Verify all published artifacts, not just the absence of an error.
	result, err := dfs.Forest(graph)
	mustNoError(t, err)
	mustNilState(t, result, false, "empty Forest result")
	mustEqualSlice(t, result.Order, nil)
	mustEqualBoolMap(t, result.Visited, nil)
	mustEqualIntMap(t, result.Depth, nil)
	mustEqualStringMap(t, result.Parent, nil)
	mustEqualInt(t, result.SkippedNeighbors, 0, "empty forest filter diagnostics")
}

// TestForest_ValidationPriority verifies failure before any vertex entry.
// The facade must preserve graph and option error classification from the canonical kernel.
//
// Implementation:
//   - Stage 1: Prepare a valid graph and invalid option combinations.
//   - Stage 2: Invoke Forest with a harmless entry observer.
//   - Stage 3: Require the exact sentinel, nil result, and no observer events.
//
// Behavior highlights:
//   - Nil graph takes priority over invalid options.
//   - Nil options, nil callbacks, nil context, and invalid depth fail before traversal.
//
// Inputs:
//   - t: test context; cases carry explicit graph and option failures.
//
// Returns:
//   - None.
//
// Errors:
//   - ErrGraphNil or ErrOptionViolation according to the validation stage.
//
// Determinism:
//   - Validation uses ordered options; no timing or graph mutation is involved.
//
// Complexity:
//   - Time O(K) and Space O(K) for option assembly, K = option count per case.
//
// Notes:
//   - These are facade tests, not direct tests of private option assembly.
//
// AI-Hints:
//   - Never replace errors.Is-compatible checks with error-string matching.
func TestForest_ValidationPriority(t *testing.T) {
	// A valid topology isolates option failures from missing graph failures.
	graph := mustBuildCoverageGraph(t, [][2]string{{"A", "B"}}, core.WithDirected(true))

	// Each invalid option corresponds to a distinct validation branch.
	cases := []struct {
		name   string
		graph  *core.Graph
		option dfs.Option
		want   error
	}{
		{"nil_graph_precedes_invalid_option", nil, nil, dfs.ErrGraphNil},
		{"nil_option", graph, nil, dfs.ErrOptionViolation},
		{"nil_context", graph, dfs.WithContext(nil), dfs.ErrOptionViolation},
		{"nil_entry_hook", graph, dfs.WithOnVisit(nil), dfs.ErrOptionViolation},
		{"nil_exit_hook", graph, dfs.WithOnExit(nil), dfs.ErrOptionViolation},
		{"nil_filter", graph, dfs.WithFilterNeighbor(nil), dfs.ErrOptionViolation},
		{"invalid_depth", graph, dfs.WithMaxDepth(dfs.NoDepthLimit - 1), dfs.ErrOptionViolation},
	}

	// Every case must fail before the first possible traversal event.
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			entered := false
			observer := dfs.WithOnVisit(func(string) error {
				entered = true
				return nil
			})

			result, err := dfs.Forest(tc.graph, observer, tc.option)
			mustErrorIs(t, err, tc.want)
			mustNilState(t, result, true, "invalid Forest result")
			mustEqualBool(t, entered, false, "validation must precede vertex entry")
		})
	}
}

// TestForest_OptionOrderAndCallerSliceOwnership verifies explicit option composition.
// Caller-provided options run after forest mode is enabled, without modifying their backing slice.
//
// Implementation:
//   - Stage 1: Prepare a chain and observable option functions with a reserved tail slot.
//   - Stage 2: Apply a root-only limit, followed by the unlimited override.
//   - Stage 3: Verify traversal, application order, and caller-owned option storage.
//
// Behavior highlights:
//   - FullTraversal is enabled before caller options are applied.
//   - The final depth option wins; unused backing-array slots are not consumed.
//
// Inputs:
//   - t: test context; fixed ordered options and a directed chain.
//
// Returns:
//   - None.
//
// Errors:
//   - All option and traversal errors are unexpected.
//
// Determinism:
//   - Option callbacks record application order synchronously.
//
// Complexity:
//   - Time O(K+V+E) plus core ordering, Space O(K+V+E) including fixtures.
//
// Notes:
//   - Function values cannot be compared directly; observer effects verify their identity.
//
// AI-Hints:
//   - Do not prepend a default option by overwriting the caller's variadic backing array.
func TestForest_OptionOrderAndCallerSliceOwnership(t *testing.T) {
	// A chain distinguishes an unlimited tree from independent root-only entries.
	graph := mustBuildCoverageGraph(t, [][2]string{{"A", "B"}, {"B", "C"}}, core.WithDirected(true))

	// Record the caller's option application order independently of traversal events.
	applied := make([]string, 0, coverageOptionTraceCapacity)
	first := func(options *dfs.Options) error {
		mustEqualBool(t, options.FullTraversal, true, "Forest must enable full traversal before caller options")
		applied = append(applied, "first")
		return dfs.WithMaxDepth(coverageRootOnlyDepth)(options)
	}
	last := func(options *dfs.Options) error {
		applied = append(applied, "last")
		return dfs.WithMaxDepth(dfs.NoDepthLimit)(options)
	}
	reserved := func(*dfs.Options) error {
		applied = append(applied, "reserved")
		return nil
	}

	// Pass only the first two options while retaining an observable unused slot.
	storage := []dfs.Option{first, last, reserved}
	provided := storage[:len(storage)-coverageReservedOptionSlots]

	// The later unlimited option must win and preserve the chain's tree structure.
	result, err := dfs.Forest(graph, provided...)
	mustNoError(t, err)
	mustNilState(t, result, false, "Forest option composition result")
	mustEqualSlice(t, applied, []string{"first", "last"})
	mustEqualSlice(t, result.Order, []string{"C", "B", "A"})
	mustEqualIntMap(t, result.Depth, map[string]int{"A": 0, "B": 1, "C": 2})
	mustEqualStringMap(t, result.Parent, map[string]string{"B": "A", "C": "B"})

	// Apply the original backing slice independently to prove that no slot was overwritten.
	applied = applied[:0]
	options := dfs.DefaultOptions()
	mustNoError(t, dfs.WithFullTraversal()(&options))
	for index, option := range storage {
		if option == nil {
			t.Fatalf("caller option storage contains nil at index %d", index)
		}
		mustNoError(t, option(&options))
	}
	mustEqualSlice(t, applied, []string{"first", "last", "reserved"})
	mustEqualInt(t, options.MaxDepth, dfs.NoDepthLimit, "caller-owned options retain their original ordering")
}

// TestForest_RootOnlyHorizonDoesNotLeakParents verifies the depth-boundary regression.
// Every vertex becomes its own root when the inclusive maximum depth is zero.
//
// Implementation:
//   - Stage 1: Build several connected vertices and an isolated vertex.
//   - Stage 2: Invoke Forest with the root-only depth limit.
//   - Stage 3: Compare all result maps and the exact root finish order.
//
// Behavior highlights:
//   - Vertices rejected by a previous tree's depth bound do not retain a phantom parent.
//   - Later root selection still covers every vertex.
//
// Inputs:
//   - t: test context; fixed topology and zero depth limit.
//
// Returns:
//   - None.
//
// Errors:
//   - No error is expected.
//
// Determinism:
//   - Every finish event follows the deterministic vertex catalog order.
//
// Complexity:
//   - Time O(V+E) plus core ordering; Space O(V+E) including setup.
//
// Notes:
//   - Depth pruning is not a neighbor-filter rejection.
//
// AI-Hints:
//   - Parent entries are committed only after successful vertex entry.
func TestForest_RootOnlyHorizonDoesNotLeakParents(t *testing.T) {
	// Use disconnected and converging branches to detect stale parent entries.
	graph := mustBuildCoverageGraph(t, [][2]string{
		{"A", "B"}, {"B", "C"}, {"A", "C"}, {"X", "Y"},
	}, core.WithDirected(true))
	mustNoError(t, graph.AddVertex("Z"))

	// Depth zero applies independently at every forest root.
	result, err := dfs.Forest(graph, dfs.WithMaxDepth(coverageRootOnlyDepth))
	mustNoError(t, err)
	mustNilState(t, result, false, "root-only Forest result")

	// All entries are roots; no unentered neighbor may receive a parent.
	mustEqualSlice(t, result.Order, []string{"A", "B", "C", "X", "Y", "Z"})
	mustEqualBoolMap(t, result.Visited, map[string]bool{
		"A": true, "B": true, "C": true, "X": true, "Y": true, "Z": true,
	})
	mustEqualIntMap(t, result.Depth, map[string]int{
		"A": 0, "B": 0, "C": 0, "X": 0, "Y": 0, "Z": 0,
	})
	mustEqualStringMap(t, result.Parent, nil)
	mustEqualInt(t, result.SkippedNeighbors, 0, "depth pruning is not filter rejection")
}

// TestForest_HookFailureAfterCompletedTree verifies interruption across forest roots.
// A completed tree must not make an interrupted forest's partial post-order authoritative.
//
// Implementation:
//   - Stage 1: Build separate trees and one filtered branch.
//   - Stage 2: Abort from OnVisit in the second tree using a caller-owned error.
//   - Stage 3: Verify exact hook traces, partial structure, and error preservation.
//
// Behavior highlights:
//   - Earlier finished vertices remain in structural maps, but Order is cleared.
//   - Filter diagnostics accumulated before failure remain available.
//
// Inputs:
//   - t: test context; deterministic topology and callback trigger.
//
// Returns:
//   - None.
//
// Errors:
//   - The original hook error must be discoverable with errors.Is.
//
// Determinism:
//   - Abort is driven by vertex identity, not elapsed time.
//
// Complexity:
//   - Time O(V+E) plus core ordering; Space O(V+E) including setup.
//
// Notes:
//   - The filtered vertex may be selected as a later root in a successful forest.
//
// AI-Hints:
//   - Check nil Order, not merely its length, on runtime interruption.
func TestForest_HookFailureAfterCompletedTree(t *testing.T) {
	const (
		// blockedVertex identifies the relation rejected in the first tree.
		blockedVertex = "Q"
		// abortVertex identifies a child entered during the second tree.
		abortVertex = "N"
	)

	// A and M are selected before the filtered Q and the untouched X tree.
	graph := mustBuildCoverageGraph(t, [][2]string{
		{"A", "B"}, {"A", blockedVertex}, {"M", abortVertex}, {"X", "Y"},
	}, core.WithDirected(true))

	// Capture observable hooks and use a stable caller-owned error identity.
	cause := errors.New("inventory observer stopped")
	entered := make([]string, 0, graph.VertexCount())
	finished := make([]string, 0, graph.VertexCount())

	// Reject one neighbor and stop on entry into the second tree's child.
	result, err := dfs.Forest(graph,
		dfs.WithFilterNeighbor(func(id string) bool { return id != blockedVertex }),
		dfs.WithOnVisit(func(id string) error {
			entered = append(entered, id)
			if id == abortVertex {
				return cause
			}
			return nil
		}),
		dfs.WithOnExit(func(id string) error {
			finished = append(finished, id)
			return nil
		}),
	)

	// The first tree finished, the second tree was entered, and no later root ran.
	mustErrorIs(t, err, cause)
	mustNilState(t, result, false, "partial Forest result")
	mustNilState(t, result.Order, true, "aborted Forest order")
	mustEqualSlice(t, entered, []string{"A", "B", "M", abortVertex})
	mustEqualSlice(t, finished, []string{"B", "A"})
	mustEqualBoolMap(t, result.Visited, map[string]bool{"A": true, "B": true, "M": true, abortVertex: true})
	mustEqualIntMap(t, result.Depth, map[string]int{"A": 0, "B": 1, "M": 0, abortVertex: 1})
	mustEqualStringMap(t, result.Parent, map[string]string{"B": "A", abortVertex: "M"})
	mustEqualInt(t, result.SkippedNeighbors, 1, "partial forest must retain filter rejection count")
}

// TestForest_CancellationBetweenTrees verifies deterministic cancellation at a root boundary.
// The first tree may finish, but the next root must not be entered after cancellation.
//
// Implementation:
//   - Stage 1: Build two independent directed trees and a cancellable context.
//   - Stage 2: Cancel from the exit hook of the first root.
//   - Stage 3: Verify context classification and exact retained structural state.
//
// Behavior highlights:
//   - Cancellation is observed at the next attempted vertex entry.
//
// Inputs:
//   - t: test context.
//
// Returns:
//   - None.
//
// Errors:
//   - context.Canceled is expected; graph-construction errors are not.
//
// Determinism:
//   - A specific exit event triggers cancellation synchronously.
//
// Complexity:
//   - Time O(V+E) upper bound plus core ordering; Space O(V+E) including setup.
//
// Notes:
//   - This checks cancellation between trees, not wall-clock deadline latency.
//
// AI-Hints:
//   - Never use sleeps or timeouts to force a particular traversal interleaving.
func TestForest_CancellationBetweenTrees(t *testing.T) {
	const completedRoot = "A" // The root whose exit triggers the interruption.

	// Both roots exist before traversal, so cancellation is the only failure cause.
	graph := mustBuildCoverageGraph(t, [][2]string{{completedRoot, "B"}, {"M", "N"}}, core.WithDirected(true))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Finish the first tree, then cancel before the next tree begins.
	result, err := dfs.Forest(graph, dfs.WithContext(ctx), dfs.WithOnExit(func(id string) error {
		if id == completedRoot {
			cancel()
		}
		return nil
	}))

	// A and B are entered; M and N are not. The partial finish order is not published.
	mustErrorIs(t, err, context.Canceled)
	mustNilState(t, result, false, "canceled Forest result")
	mustNilState(t, result.Order, true, "canceled Forest order")
	mustEqualBoolMap(t, result.Visited, map[string]bool{completedRoot: true, "B": true})
	mustEqualIntMap(t, result.Depth, map[string]int{completedRoot: 0, "B": 1})
	mustEqualStringMap(t, result.Parent, map[string]string{"B": completedRoot})
}

// TestHasCycle_ValidationAndWitnessSummary verifies the boolean facade independently.
// The expected cyclicity and exact witnesses are specified from the input topology.
//
// Implementation:
//   - Stage 1: Check nil-graph error classification.
//   - Stage 2: Construct empty, acyclic, cyclic, and loop-enabled graphs.
//   - Stage 3: Compare HasCycle and DetectCycles against independent expectations.
//
// Behavior highlights:
//   - False on valid acyclic input is distinct from false accompanied by an error.
//   - A directed cross-edge to a completed descendant is not a cycle.
//
// Inputs:
//   - t: test context; deterministic graph fixtures.
//
// Returns:
//   - None.
//
// Errors:
//   - ErrGraphNil is required for nil; all valid fixtures must succeed.
//
// Determinism:
//   - Witness comparisons enforce exact canonical ordering.
//
// Complexity:
//   - Time O(V+E) plus witness reconstruction, canonicalization, and core ordering.
//   - Space O(V+E+W) including the fixture, where W is stored witness size.
//
// Notes:
//   - HasCycle uses the full witness kernel; no early-exit performance is asserted.
//
// AI-Hints:
//   - Do not use one facade as the only oracle for the other facade.
func TestHasCycle_ValidationAndWitnessSummary(t *testing.T) {
	// Invalid input must not masquerade as an acyclic success.
	hasCycle, err := dfs.HasCycle(nil)
	mustErrorIs(t, err, dfs.ErrGraphNil)
	mustEqualBool(t, hasCycle, false, "HasCycle(nil) summary")

	// Fix cyclicity independently using elementary directed and undirected structures.
	cases := []struct {
		name   string
		opts   []core.GraphOption
		edges  [][2]string
		cycles [][]string
	}{
		{name: "empty", opts: []core.GraphOption{core.WithDirected(true)}},
		{
			name: "converging_dag", opts: []core.GraphOption{core.WithDirected(true)},
			edges: [][2]string{{"A", "B"}, {"A", "C"}, {"B", "D"}, {"C", "D"}, {"D", "E"}, {"F", "E"}},
		},
		{
			name: "directed_cycle_after_acyclic_root", opts: []core.GraphOption{core.WithDirected(true)},
			edges:  [][2]string{{"A", "B"}, {"M", "N"}, {"N", "P"}, {"P", "M"}},
			cycles: [][]string{{"M", "N", "P", "M"}},
		},
		{
			name: "undirected_tree", opts: []core.GraphOption{core.WithDirected(false)},
			edges: [][2]string{{"A", "B"}, {"A", "C"}, {"B", "D"}, {"C", "E"}},
		},
		{
			name: "undirected_cycle", opts: []core.GraphOption{core.WithDirected(false)},
			edges:  [][2]string{{"A", "B"}, {"B", "C"}, {"C", "A"}, {"C", "D"}},
			cycles: [][]string{{"A", "B", "C", "A"}},
		},
		{
			name: "directed_loop", opts: []core.GraphOption{core.WithDirected(true), core.WithLoops()},
			edges: [][2]string{{"A", "A"}}, cycles: [][]string{{"A", "A"}},
		},
		{
			name: "undirected_loop", opts: []core.GraphOption{core.WithDirected(false), core.WithLoops()},
			edges: [][2]string{{"A", "A"}}, cycles: [][]string{{"A", "A"}},
		},
	}

	// Compare both API surfaces with the topology-derived expectations.
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			graph := mustBuildCoverageGraph(t, tc.edges, tc.opts...)
			wantCycle := len(tc.cycles) != 0

			gotCycle, err := dfs.HasCycle(graph)
			mustNoError(t, err)
			mustEqualBool(t, gotCycle, wantCycle, "HasCycle summary differs from topology")

			result, err := dfs.DetectCycles(graph)
			mustNoError(t, err)
			mustCycleResult(t, result, wantCycle, tc.cycles)
			if !wantCycle {
				mustNilState(t, result.Cycles, true, "acyclic witness list")
			}
		})
	}
}

// TestTopologicalSort_NilOptionPreservesValidationError checks the remaining option guard.
// The public sorter must reject a nil option without returning an ordering.
//
// Implementation:
//   - Stage 1: Build a valid directed graph.
//   - Stage 2: Pass a nil TopoOption to the public facade.
//   - Stage 3: Check the sentinel and nil output.
//
// Behavior highlights:
//   - Option errors precede topological traversal.
//
// Inputs:
//   - t: test context.
//
// Returns:
//   - None.
//
// Errors:
//   - ErrOptionViolation is required.
//
// Determinism:
//   - Fixed graph and option list.
//
// Complexity:
//   - Time O(1), Space O(1) for the rejected option.
//
// Notes:
//   - TopoOption has its own validation surface.
//
// AI-Hints:
//   - Never expose the private option assembler merely to test rejection.
func TestTopologicalSort_NilOptionPreservesValidationError(t *testing.T) {
	// A valid DAG prevents graph validation from masking the option failure.
	graph := mustBuildCoverageGraph(t, [][2]string{{"A", "B"}}, core.WithDirected(true))
	order, err := dfs.TopologicalSort(graph, nil)
	mustErrorIs(t, err, dfs.ErrOptionViolation)
	mustNilState(t, order, true, "invalid topological order")
}
