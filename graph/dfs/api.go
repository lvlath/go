// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs exposes deterministic graph algorithms over core.Graph.
// This file owns the canonical public facades and explicit convenience wrappers.
// Policy:
//   - No algorithmic loops or traversal kernels live here.
//   - Public functions delegate to canonical internal implementations.
//   - Convenience wrappers may improve discoverability, but must not silently change
//     algorithmic semantics beyond their explicitly documented policy.
//
// AI-Hints:
//   - Use Forest when the intent is component coverage rather than single-root traversal.
//   - Use HasCycle when only cyclicity matters and witness-cycle details are not needed.
//   - Use DetectCyclesContext or HasCycleContext to preserve request cancellation.
//   - TopologicalSort is valid only for directed graphs.
//   - TopologicalSortContext is a convenience wrapper over WithCancelContext(ctx), not a distinct algorithm.
package dfs

import (
	"context"

	"github.com/lvlath/go/graph/core"
)

// DFS performs deterministic depth-first traversal over g from startID.
// It records entered vertices, tree coordinates, and finish order under explicit traversal policy.
//
// Implementation:
//   - Stage 1: Validate the public call shape by delegating to the canonical DFS kernel.
//   - Stage 2: Return the kernel result unchanged so all traversal semantics remain centralized.
//
// Behavior highlights:
//   - Order is DFS finish order (post-order), not discovery order.
//   - FullTraversal remains opt-in through WithFullTraversal.
//   - Mixed-edge traversal semantics are interpreted per edge by the kernel.
//
// Inputs:
//   - g: graph to traverse.
//   - startID: starting vertex ID for single-source traversal.
//   - opts: ordered DFS option builders; last-writer-wins by construction order.
//
// Returns:
//   - *Result: traversal result, including visited flags, parent links, depths, finish order,
//     and diagnostics.
//   - error: nil on success, or a traversal/configuration failure.
//
// Errors:
//   - ErrGraphNil: if g is nil.
//   - ErrStartVertexNotFound: if startID does not exist in single-source mode.
//   - ErrOptionViolation: if option assembly rejects explicit input.
//   - ErrNeighborFetch: if graph neighbor enumeration fails.
//   - context.Canceled / context.DeadlineExceeded: if the traversal context is canceled.
//   - Any user callback error returned by OnVisit or OnExit.
//
// Determinism:
//   - Deterministic under deterministic graph root order, neighbor order, and deterministic callbacks.
//
// Complexity:
//   - Time O(V+E+I) including core enumeration/ordering work I, plus callback and filter costs.
//   - Space O(V) for result maps, recursion stack, and post-order output; active neighbor
//     slices may additionally retain O(E) edge pointers in the worst case.
//
// Notes:
//   - On error, Visited, Depth, and Parent may contain partial traversal state.
//   - Order is cleared when traversal aborts because partial finish order is not exposed as
//     authoritative output.
//
// AI-Hints:
//   - Order is post-order finish order, not shortest-path layering.
//   - Prefer Forest when the goal is to cover every disconnected component.
//   - Do not assume undirected or mixed-edge traversal can be reduced to edge.To semantics.
func DFS(g *core.Graph, startID string, opts ...Option) (*Result, error) {
	return runDFS(g, startID, opts...)
}

// Forest performs deterministic DFS-forest traversal in graph vertex order.
// It restarts at each unvisited vertex and records depth relative to its own tree root.
//
// Implementation:
//   - Stage 1: Prepend WithFullTraversal() to the caller-provided options.
//   - Stage 2: Delegate to the canonical DFS kernel without introducing new traversal logic.
//
// Behavior highlights:
//   - The traversal covers every unvisited component root in graph vertex order.
//   - Depth values reset at each DFS-tree root in the forest.
//
// Inputs:
//   - g: graph to traverse.
//   - opts: DFS option builders applied after enabling full traversal.
//
// Returns:
//   - *Result: DFS-forest traversal result.
//   - error: nil on success, or a traversal/configuration failure.
//
// Errors:
//   - Same as DFS.
//
// Determinism:
//   - Root order follows g.Vertices() through the canonical DFS kernel.
//
// Complexity:
//   - Same as DFS, plus O(len(opts)) for composed option assembly.
//
// Notes:
//   - startID is intentionally omitted because forest traversal is root-driven by graph order.
//
// AI-Hints:
//   - Prefer Forest when the intent is full component coverage rather than single-root reachability.
//   - In forest mode, Depth is measured from each DFS-tree root, not from a single global origin.
func Forest(g *core.Graph, opts ...Option) (*Result, error) {
	fullTraversalOptions := make([]Option, 0, len(opts)+1)
	fullTraversalOptions = append(fullTraversalOptions, WithFullTraversal())
	fullTraversalOptions = append(fullTraversalOptions, opts...)

	return runDFS(g, "", fullTraversalOptions...)
}

// DetectCycles reports exact cyclicity and a deterministic set of canonical vertex witnesses.
// It accepts directed, undirected, and mixed graphs, including admitted loops and parallel edges.
//
// Implementation:
//   - Stage 1: Supply a non-canceling background context.
//   - Stage 2: Delegate to DetectCyclesContext and publish its result unchanged.
//
// Behavior highlights:
//   - The result is a witness set, not exhaustive simple-cycle enumeration.
//   - Reversal is allowed only for a witness constructed exclusively from undirected edges.
//   - Distinct parallel edges may close a two-edge cycle; one undirected edge cannot.
//
// Inputs:
//   - g: non-nil graph; caller must keep its topology and published edge records stable.
//
// Returns:
//   - *CycleDetectionResult: caller-owned result; HasCycle is true iff Cycles is non-empty.
//   - error: nil on success; otherwise the result is nil.
//
// Errors:
//   - ErrGraphNil: nil graph.
//   - ErrNeighborFetch: neighbor access failure, preserving the core cause.
//
// Determinism:
//   - Core root and edge enumeration determine discovery; canonical vertex sequences determine publication.
//
// Complexity:
//   - Same as DetectCyclesContext, with O(1) wrapper overhead.
//
// Notes:
//   - Weights do not affect cyclicity; this is not a negative-weight-cycle algorithm.
//   - A vertex witness identifies a cycle realization, not every combination of edge IDs.
//
// AI-Hints:
//   - Use DetectCyclesContext for cancellable audits.
//   - Use TopologicalSort only for the directed dependency projection, not general mixed cyclicity.
func DetectCycles(g *core.Graph) (*CycleDetectionResult, error) {
	return DetectCyclesContext(context.Background(), g)
}

// DetectCyclesContext performs deterministic cycle detection with cooperative cancellation.
// The canonical kernel detects cycles in the original graph or its undirected projection
// and directed component quotient, then expands every witness into original vertex IDs.
//
// Implementation:
//   - Stage 1: Delegate graph-first validation and context validation to the cycle kernel.
//   - Stage 2: Discover, normalize, and deduplicate valid cycles.
//   - Stage 3: Publish the complete sorted witness artifact only after success.
//
// Behavior highlights:
//   - Directed edges preserve orientation, regardless of the graph's default directedness.
//   - Mixed cyclicity is exact even when ordinary raw mixed DFS would encounter Black vertices.
//   - Cancellation never publishes a partial cycle set or a false acyclic success.
//
// Inputs:
//   - ctx: non-nil context; checked at entry, traversal checkpoints, and publication.
//   - g: non-nil graph; immutable topology and edge records for the duration of the call.
//
// Returns:
//   - *CycleDetectionResult: detached closed vertex witnesses; Cycles is nil on acyclic success.
//   - error: nil on success, otherwise result is nil.
//
// Errors:
//   - ErrGraphNil: nil graph, before checking ctx.
//   - ErrOptionViolation: nil context.
//   - ErrNeighborFetch: failed neighbor access, preserving its core error.
//   - context.Canceled / context.DeadlineExceeded: cooperative cancellation.
//
// Determinism:
//   - Homogeneous graph traversal follows Vertices and Neighbors order.
//   - Mixed traversal follows undirected roots and directed arc encounter order.
//   - Witnesses are published in element-wise lexicographic vertex order.
//
// Complexity:
//   - Time O(V+E+I+P+C+B+W log(W+1)*Lmax), under unit-cost vertex comparisons.
//     I is core enumeration/sorting work, P is active-path scan work, C counts all candidate
//     vertices including duplicates, B counts candidate ID bytes, W counts unique witnesses,
//     and Lmax is the maximum candidate length. String comparisons depend on ID byte lengths.
//   - Space O(V+E+U+K+Lmax), with U stored witness vertices and K retained key bytes.
//
// Notes:
//   - Core reads and sorting are not preemptible; cancellation is observed at checkpoints.
//   - This is not snapshot isolation and does not enumerate all simple cycles.
//
// AI-Hints:
//   - Do not equate HasCycle with the cyclicity of only the directed projection.
//   - Never infer reversal permission from g.Directed() in mixed mode.
func DetectCyclesContext(ctx context.Context, g *core.Graph) (*CycleDetectionResult, error) {
	return runDetectCycles(ctx, g)
}

// HasCycle reports whether g contains at least one valid cycle.
// It exposes the canonical detector's exact cyclicity without returning witness details.
//
// Implementation:
//   - Stage 1: Supply a background context.
//   - Stage 2: Delegate to HasCycleContext.
//
// Behavior highlights:
//   - Reuses the full witness detector; it does not stop early after the first cycle.
//
// Inputs:
//   - g: graph whose topology remains stable during the call.
//
// Returns:
//   - bool: exact cyclicity on success, false on failure.
//   - error: same protocol as DetectCycles.
//
// Errors:
//   - ErrGraphNil or ErrNeighborFetch with its cause.
//
// Determinism:
//   - Same as DetectCycles.
//
// Complexity:
//   - Same as DetectCycles; no boolean-only fast path is promised.
//
// Notes:
//   - Always check err before interpreting false as acyclic.
//
// AI-Hints:
//   - Use this wrapper for intent clarity, not for a lower asymptotic cost.
func HasCycle(g *core.Graph) (bool, error) {
	return HasCycleContext(context.Background(), g)
}

// HasCycleContext reports exact cyclicity under an explicit context.
// It preserves the canonical cycle detector's validation, cancellation, and failure semantics.
//
// Implementation:
//   - Stage 1: Invoke DetectCyclesContext.
//   - Stage 2: Return false plus the original error on failure, or the successful summary flag.
//
// Behavior highlights:
//   - No alternative cycle algorithm or early-success policy is introduced.
//
// Inputs:
//   - ctx: non-nil context.
//   - g: non-nil read-only graph.
//
// Returns:
//   - bool: exact cyclicity on success; false on error.
//   - error: the canonical detector's original error.
//
// Errors:
//   - Same as DetectCyclesContext, including cancellation and graph-first validation.
//
// Determinism:
//   - Same as DetectCyclesContext for a stable graph and active context.
//
// Complexity:
//   - Same as DetectCyclesContext, plus O(1) result projection.
//
// Notes:
//   - Witness construction still occurs; this wrapper merely discards its details.
//
// AI-Hints:
//   - Do not consume the boolean when err is non-nil.
func HasCycleContext(ctx context.Context, g *core.Graph) (bool, error) {
	result, err := DetectCyclesContext(ctx, g)
	if err != nil {
		return false, err
	}
	return result.HasCycle, nil
}

// TopologicalSort computes a deterministic topological ordering of a directed graph.
// It orders the directed dependency projection and rejects directed cycles.
//
// Implementation:
//   - Stage 1: Delegate to the canonical topological-sort kernel.
//   - Stage 2: Return the kernel result unchanged so directed-graph policy remains centralized.
//
// Behavior highlights:
//   - Only globally directed graphs are accepted.
//   - Cycle detection is performed through DFS coloring.
//   - In mixed-edge contexts, undirected edges are ignored once the graph itself is accepted as directed.
//
// Inputs:
//   - g: graph to topologically sort.
//   - options: ordered topological option builders.
//
// Returns:
//   - []string: deterministic topological vertex order.
//   - error: nil on success, or a graph/configuration/traversal failure.
//
// Errors:
//   - ErrGraphNil: if g is nil.
//   - ErrGraphNotDirected: if g is not globally directed.
//   - ErrOptionViolation: if option assembly rejects explicit input.
//   - ErrCycleDetected: if a directed cycle is discovered.
//   - ErrNeighborFetch: if graph neighbor enumeration fails.
//   - context.Canceled / context.DeadlineExceeded: if traversal context is canceled.
//
// Determinism:
//   - Root order follows g.Vertices().
//   - Neighbor order follows g.Neighbors(id) after filtering to directed outgoing edges.
//   - Final output is deterministic under deterministic graph iteration order.
//
// Complexity:
//   - Time O(V+E+I), where E counts candidate edges examined, including ignored undirected
//     edges, and I is core enumeration/ordering work.
//   - Space O(V) for visitation and post-order storage, plus active neighbor slices up to O(E).
//
// Notes:
//   - Undirected edges are ignored rather than treated as an error once the graph itself is accepted
//     as directed by graph-level policy.
//
// AI-Hints:
//   - This algorithm is only valid for directed graphs.
//   - Never test the non-directed path via string matching; use errors.Is with ErrGraphNotDirected.
//   - Preserve wrapped causes for neighbor-fetch failures.
func TopologicalSort(g *core.Graph, options ...TopoOption) ([]string, error) {
	return runTopologicalSort(g, options...)
}

// TopologicalSortContext computes a deterministic topological ordering with explicit cancellation context.
// It delegates to the existing directed ordering kernel without changing its graph policy.
//
// Implementation:
//   - Stage 1: Wrap ctx through WithCancelContext.
//   - Stage 2: Delegate to the canonical topological-sort kernel.
//
// Behavior highlights:
//   - The wrapper does not introduce new traversal semantics.
//   - It is a convenience entry point for the common single-context use case.
//
// Inputs:
//   - ctx: traversal context used for cancellation and timeout.
//   - g: graph to topologically sort.
//
// Returns:
//   - []string: deterministic topological vertex order.
//   - error: nil on success, or a graph/configuration/traversal failure.
//
// Errors:
//   - Same as TopologicalSort.
//   - ErrOptionViolation: if ctx is nil through WithCancelContext.
//
// Determinism:
//   - Same as TopologicalSort, assuming deterministic graph iteration order.
//
// Complexity:
//   - Same as TopologicalSort, plus O(1) wrapper composition cost.
//
// Notes:
//   - This wrapper is equivalent to calling TopologicalSort(g, WithCancelContext(ctx)).
//
// AI-Hints:
//   - Prefer this wrapper when a single context is all you need.
//   - Pass a non-nil context explicitly; nil remains invalid explicit input.
func TopologicalSortContext(ctx context.Context, g *core.Graph) ([]string, error) {
	return runTopologicalSort(g, WithCancelContext(ctx))
}
