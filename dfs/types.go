// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs defines public traversal types, and result structures
// for depth-first search workflows over core.Graph.
//
// The file contains configuration and result contracts only.
package dfs

// VertexState describes the traversal state of a vertex in DFS-based algorithms.
// Gray identifies active-path membership; Black means the current traversal phase is complete.
//
// Implementation:
//   - Stage 1: A vertex starts in White.
//   - Stage 2: It becomes Gray when entered and placed in the active DFS path.
//   - Stage 3: It becomes Black after all outgoing traversal work is complete.
//
// Behavior highlights:
//   - White means undiscovered.
//   - Gray means currently active in the DFS recursion path.
//   - Black means fully explored.
//
// Inputs:
//   - N/A.
//
// Returns:
//   - N/A.
//
// Errors:
//   - N/A.
//
// Determinism:
//   - State transitions are deterministic under deterministic traversal order.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - The type is intentionally small and strictly typed to prevent accidental mixing
//     with unrelated integer values.
//
// AI-Hints:
//   - Use VertexState instead of raw integers in DFS, topological sort, and cycle detection.
//   - Gray is the active-path state used for back-edge detection.
//   - Black must mean fully explored, not merely visited once.
type VertexState uint8

const (
	// White marks a vertex that has not been entered yet.
	White VertexState = iota

	// Gray marks a vertex that is currently active in the DFS recursion path.
	Gray

	// Black marks a vertex whose traversal work has been fully completed.
	Black
)

// Result captures the observable outcome of DFS traversal.
// Its fields describe one policy-constrained DFS tree or forest, not a shortest-path index.
//
// Implementation:
//   - Stage 1: Visited is recorded at vertex entry.
//   - Stage 2: Parent and Depth are assigned as DFS-tree state is formed.
//   - Stage 3: Order is appended on vertex finish.
//
// Behavior highlights:
//   - Order is post-order, not pre-order.
//   - Parent and Depth describe the DFS forest produced by traversal policy.
//
// Inputs:
//   - N/A.
//
// Returns:
//   - N/A.
//
// Errors:
//   - N/A.
//
// Determinism:
//   - Deterministic under deterministic graph root order, neighbor order, hooks, and filters.
//
// Complexity:
//   - Storage is O(V) for visited vertices, plus O(V) post-order output.
//
// Notes:
//   - The maps and slice belong to the caller after DFS returns.
//   - On runtime abort Order is nil; the entered-vertex metadata remains diagnostic.
//   - Validation failure returns a nil Result; IsNil distinguishes nil from an empty result.
//
// AI-Hints:
//   - Order is finish order.
//   - Depth is DFS-tree depth, not general shortest-path distance.
//   - Parent is assigned only when a vertex is actually entered.
type Result struct {
	// Order records vertices in DFS finish order (post-order).
	// It is nil when an initialized traversal aborts; it is authoritative only on success.
	Order []string

	// Depth maps each visited vertex ID to its DFS-tree depth.
	// In single-source mode, depth is measured from startID.
	// In full-traversal mode, depth is measured from the root of the
	// corresponding DFS tree in the traversal forest.
	Depth map[string]int

	// Parent maps each visited non-root vertex ID to the vertex from which it was first entered.
	// Root vertices of DFS trees do not appear in this map.
	Parent map[string]string

	// Visited reports which vertices were entered by the traversal.
	Visited map[string]bool

	// SkippedNeighbors counts candidate neighbors rejected by FilterNeighbor.
	SkippedNeighbors int
}

// CycleDetectionResult captures exact graph cyclicity and canonical vertex witnesses.
// Its non-nil successful value describes a stable directed, undirected, or mixed topology.
//
// Implementation:
//   - Stage 1: Discover edge-distinct simple cycle realizations in the admitted topology.
//   - Stage 2: Canonicalize, deduplicate, and sort the vertex-sequence representatives.
//   - Stage 3: Publish the detached result only after successful completion.
//
// Behavior highlights:
//   - HasCycle is true exactly when the stable valid input contains a cycle.
//   - Cycles contains witnesses, not every simple cycle or every parallel-edge realization.
//   - Reversal is allowed only for an all-undirected realization.
//   - Vertex IDs are compared as complete tokens, including embedded punctuation or bytes.
//
// Inputs:
//   - N/A; the canonical detector constructs this artifact.
//
// Returns:
//   - N/A; a successful detector returns a non-nil pointer, including for an empty graph.
//
// Errors:
//   - N/A; a failed or canceled cycle detection returns no result object.
//
// Determinism:
//   - Witnesses are strictly ordered by element-wise lexicographic comparison of vertex IDs.
//   - Canonicalization and discovery depend on documented graph iteration and edge policies.
//
// Complexity:
//   - Storage O(W+U), where W is the number of witnesses and U is their total vertex count.
//   - Identifier strings are immutable values; no graph-owned Edge or Vertex pointers are retained.
//
// Notes:
//   - A witness is closed and has distinct interior vertices; a self-loop is [v,v].
//   - [u,v,u] requires two distinct edges, not two incidences of one undirected edge.
//   - The caller owns the outer slice and every inner witness slice after return.
//   - IsNil distinguishes a typed-nil result from a successful acyclic result.
//
// AI-Hints:
//   - Check err before interpreting HasCycle as an acyclicity certificate.
//   - A vertex witness does not identify which parallel Edge.ID must be removed.
//   - Do not infer shortest paths, exhaustive enumeration, or a live operational deadlock.
type CycleDetectionResult struct {
	// HasCycle reports exact cyclicity for a successful invocation on a valid stable graph.
	// It is equivalent to len(Cycles) != 0 in every detector-produced result.
	HasCycle bool

	// Cycles holds unique canonical closed vertex sequences in element-wise lexical order.
	// It is nil on acyclic success; every returned sequence admits distinct traversable edges.
	Cycles [][]string
}

// IsNil reports whether the receiver should be treated as nil when stored inside interfaces.
// It implements the shared core.Nilable contract without dereferencing the receiver.
//
// Implementation:
//   - Stage 1: Compare the receiver pointer to nil.
//   - Stage 2: Return the result without dereferencing.
//
// Behavior highlights:
//   - Safe for typed-nil stored inside interfaces.
//   - Reflect-free nil detection for callers and tests using core.Nilable.
//
// Inputs:
//   - N/A.
//
// Returns:
//   - bool: true iff receiver == nil.
//
// Errors:
//   - N/A.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Keep this method trivial and side-effect free.
//
// AI-Hints:
//   - Use Nilable-aware test helpers to detect typed nil correctly behind interfaces.
func (r *Result) IsNil() bool {
	return r == nil
}

// IsNil reports whether the receiver should be treated as nil when stored inside interfaces.
// It implements the shared core.Nilable contract without dereferencing the receiver.
//
// Implementation:
//   - Stage 1: Compare the receiver pointer to nil.
//   - Stage 2: Return the result without dereferencing.
//
// Behavior highlights:
//   - Safe for typed-nil stored inside interfaces.
//   - Reflect-free nil detection for callers and tests using core.Nilable.
//
// Inputs:
//   - N/A.
//
// Returns:
//   - bool: true iff receiver == nil.
//
// Errors:
//   - N/A.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Keep this method trivial and side-effect free.
//
// AI-Hints:
//   - Use Nilable-aware test helpers to detect typed nil correctly behind interfaces.
func (r *CycleDetectionResult) IsNil() bool {
	return r == nil
}
