// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs implements deterministic graph algorithms over core.Graph.
// This file owns the undirected-component quotient and mixed-cycle expansion.
package dfs

import (
	"fmt"
	"slices"
)

// cycleTreeNode describes a vertex in an undirected spanning forest.
// The root and depth support path reconstruction without searching the graph again.
//
// Behavior highlights:
//   - A root has depth zero and no parent; other nodes have exactly one tree parent.
//   - Every parent link represents an actual undirected tree edge.
//
// Complexity:
//   - Space O(1) per vertex, excluding immutable ID string bytes.
//
// AI-Hints:
//   - These links are not shortest paths and must not contain directed edges.
type cycleTreeNode struct {
	root   string // Deterministic representative of the undirected component.
	parent string // Parent vertex in the undirected spanning forest, empty at a root.
	depth  int    // Number of tree edges from the component root.
}

// cycleArc retains the original endpoints of a deferred directed edge.
// Endpoints, rather than just component IDs, are needed to lift quotient witnesses.
//
// Behavior highlights:
//   - Direction is from -> to; parallel arcs may share endpoints.
//   - No graph-owned edge pointer is retained.
//
// Complexity:
//   - Space O(1) per arc, excluding immutable ID string bytes.
//
// AI-Hints:
//   - Never substitute a component representative for an original arc endpoint.
type cycleArc struct {
	from string // Actual directed source vertex.
	to   string // Actual directed destination vertex.
}

// mixedCycleState stores the undirected spanning forest and directed quotient arcs.
// It exists only for mixed-enabled graphs and belongs to one cycle-detector invocation.
//
// Implementation:
//   - Stage 1: Register each vertex when entered in the undirected projection.
//   - Stage 2: Collect directed arcs under the source component in DFS encounter order.
//   - Stage 3: Track directed tree arcs during quotient traversal for cycle expansion.
//
// Behavior highlights:
//   - Components are connected through undirected edges only.
//   - Quotient roots and arc slices preserve encounter order; maps are lookup-only.
//
// Complexity:
//   - Space O(V+E_d), where E_d counts directed edges.
//
// AI-Hints:
//   - Do not contract weak components formed by directed edges; doing so creates false cycles.
//   - Keep the endpoint-bearing arcs until all witnesses have been expanded.
type mixedCycleState struct {
	tree       map[string]cycleTreeNode // Original vertex -> undirected tree coordinates.
	roots      []string                 // Component representatives in core vertex order.
	outgoing   map[string][]cycleArc    // Component -> directed arcs in first-pass encounter order.
	activeArcs []cycleArc               // Quotient DFS tree arcs between consecutive active roots.
}

// newMixedCycleState allocates the structures needed to contract undirected components.
// It does not read the graph or execute either traversal phase.
//
// Implementation:
//   - Stage 1: Reserve bounded vertex-indexed maps and root/path buffers.
//   - Stage 2: Leave arc slices empty until directed edges are encountered.
//
// Behavior highlights:
//   - No dense V-by-V matrix or eager per-component edge array is allocated.
//
// Inputs:
//   - vertexCount: nonnegative size of the deterministic vertex catalog.
//
// Returns:
//   - *mixedCycleState: fresh invocation-owned state.
//
// Errors:
//   - N/A; vertexCount originates from a slice length.
//
// Determinism:
//   - Allocation has no effect on traversal ordering.
//
// Complexity:
//   - Time O(V), Space O(V) for reserved working storage.
//
// Notes:
//   - Directed arc storage grows only as needed.
//
// AI-Hints:
//   - Allocate this state only for mixed-enabled graphs.
func newMixedCycleState(vertexCount int) *mixedCycleState {
	return &mixedCycleState{
		tree:       make(map[string]cycleTreeNode, vertexCount),
		roots:      make([]string, 0, vertexCount),
		outgoing:   make(map[string][]cycleArc),
		activeArcs: make([]cycleArc, 0, vertexCount),
	}
}

// enter records the undirected tree coordinates of the newest active vertex.
// The active path encodes its unique forest parent and component root.
//
// Implementation:
//   - Stage 1: Read the last active vertex and its depth.
//   - Stage 2: Register a new root or link the vertex to its immediate parent.
//   - Stage 3: Store immutable tree coordinates for later expansion.
//
// Behavior highlights:
//   - Root order follows the outer first-pass traversal.
//
// Inputs:
//   - path: non-empty active undirected DFS path, borrowed read-only.
//
// Returns:
//   - N/A.
//
// Errors:
//   - N/A; the caller supplies a valid non-empty active path.
//
// Determinism:
//   - Derived exclusively from the deterministic active path.
//
// Complexity:
//   - Time O(1) amortized, Space O(1) per entered vertex.
//
// Notes:
//   - Only immutable vertex IDs are retained, not the path slice.
//
// AI-Hints:
//   - Call only on first entry; never rewrite a vertex's tree coordinates on a back-edge.
func (m *mixedCycleState) enter(path []string) {
	// The last active element is the vertex just entered.
	depth := len(path) - 1
	node := cycleTreeNode{root: path[0], depth: depth}
	if depth == 0 {
		// Every undirected component contributes exactly one representative.
		m.roots = append(m.roots, node.root)
	} else {
		// The preceding active vertex is the unique spanning-tree parent.
		node.parent = path[depth-1]
	}
	m.tree[path[depth]] = node
}

// collect appends one directed relation to its source component's outgoing arc list.
// Actual endpoint IDs preserve the information needed to expand a quotient cycle.
//
// Implementation:
//   - Stage 1: Form an immutable endpoint pair.
//   - Stage 2: Append it to the encounter-ordered source component slice.
//
// Behavior highlights:
//   - Parallel arcs are retained until vertex-witness deduplication.
//
// Inputs:
//   - root: representative of the source's undirected component.
//   - from, to: actual directed edge endpoints.
//
// Returns:
//   - N/A.
//
// Errors:
//   - N/A.
//
// Determinism:
//   - Appends in the exact encounter order of the first DFS pass.
//
// Complexity:
//   - Time and Space O(1) amortized per arc.
//
// Notes:
//   - The destination's component is resolved only after the first pass completes.
//
// AI-Hints:
//   - Do not discard arcs merely because the destination is already Black in phase one.
func (m *mixedCycleState) collect(root, from, to string) {
	m.outgoing[root] = append(m.outgoing[root], cycleArc{from: from, to: to})
}

// treePath reconstructs the unique simple undirected tree path from one endpoint to another.
// Both endpoints must belong to the same registered undirected component.
//
// Implementation:
//   - Stage 1: Ascend the deeper endpoint until both sides meet at their common ancestor.
//   - Stage 2: Reverse the destination-side chain and concatenate it after the ancestor.
//   - Stage 3: Return the detached sequence including both endpoints exactly once.
//
// Behavior highlights:
//   - Work is proportional to the returned path, not to the entire component.
//   - Equal endpoints return one vertex, which also supports directed self-loops.
//
// Inputs:
//   - from, to: registered vertices in the same undirected spanning tree.
//
// Returns:
//   - []string: an oriented path from from to to, with no repeated vertex.
//
// Errors:
//   - N/A; component membership is established by the quotient kernel.
//
// Determinism:
//   - The selected undirected tree uniquely determines the path.
//
// Complexity:
//   - Time O(L), Space O(L) for L returned vertices, with amortized slice growth.
//
// Notes:
//   - This is a tree path, not a shortest path in the original graph.
//
// AI-Hints:
//   - Stop at the common ancestor; walking both sides to the root would repeat vertices.
func (m *mixedCycleState) treePath(from, to string) []string {
	// Equal endpoints need no intervening tree edge.
	if from == to {
		return []string{from}
	}
	var left, right []string
	// Each iteration moves one endpoint towards the common ancestor.
	for from != to {
		fromNode, toNode := m.tree[from], m.tree[to]
		if fromNode.depth >= toNode.depth {
			// Keep the source side in its forward traversal order.
			left = append(left, from)
			from = fromNode.parent
		} else {
			// The destination side is collected backwards and reversed after the meeting.
			right = append(right, to)
			to = toNode.parent
		}
	}
	// Include the common ancestor once; both temporary slices are caller-independent.
	left = append(left, from)
	slices.Reverse(right)
	return append(left, right...)
}

// detectMixedCycles completes exact cyclicity detection on the directed component quotient.
// The first pass has already recorded all undirected DFS back-edge witnesses.
//
// Implementation:
//   - Stage 1: Reset the three-color state without changing the forest or collected arcs.
//   - Stage 2: Visit each undirected component in deterministic representative order.
//   - Stage 3: Propagate errors before the shared publication boundary.
//
// Behavior highlights:
//   - A directed arc within one component becomes a quotient self-loop.
//   - No quotient component ID is published as a substitute for an original path.
//
// Inputs:
//   - d: detector with a completed non-nil mixed first-pass state.
//
// Returns:
//   - error: nil on success, otherwise the originating traversal or context error.
//
// Errors:
//   - ErrNeighborFetch or ctx.Err() from quotient traversal.
//
// Determinism:
//   - Component order is the first-pass root order; maps are lookup-only.
//
// Complexity:
//   - Time O(V+E_d+P+C+B) plus canonical comparisons; see runDetectCycles.
//   - Space O(V) active quotient state, excluding retained arcs and witnesses.
//
// Notes:
//   - An undirected component can be cyclic independently of the quotient.
//
// AI-Hints:
//   - Do not return early after an undirected witness; later arcs may produce other witnesses or errors.
func (d *cycleDetector) detectMixedCycles() error {
	// Original vertex colors do not describe the directed quotient's visitation state.
	clear(d.state)
	for _, root := range d.mixed.roots {
		if d.state[root] != White {
			continue
		}
		if err := d.visitQuotient(root); err != nil {
			return err
		}
	}
	return nil
}

// visitQuotient performs directed DFS over the contracted undirected components.
// Each back-edge yields a simple quotient cycle that is expanded through actual tree paths.
//
// Implementation:
//   - Stage 1: Check context and mark the component active.
//   - Stage 2: Resolve each arc's destination component after the first pass.
//   - Stage 3: Handle internal arcs, recurse on White components, or expand Gray back-edges.
//   - Stage 4: Pop the active component and mark it Black.
//
// Behavior highlights:
//   - Quotient arcs retain their forward direction irrespective of graph.Directed().
//   - activeArcs[i] connects path[i] to path[i+1].
//
// Inputs:
//   - root: component representative being entered.
//
// Returns:
//   - error: nil on completion or a traversal/context failure.
//
// Errors:
//   - ErrNeighborFetch with the actual core cause when an endpoint is missing.
//   - ctx.Err(): cooperative cancellation.
//
// Determinism:
//   - Visits the component's collected arcs in first-pass encounter order.
//
// Complexity:
//   - O(outgoing arcs) local scan plus recursive and candidate reconstruction work.
//   - O(V) recursion/path storage across the quotient traversal.
//
// Notes:
//   - A directed loop on a component expands to a directed arc and a tree path (possibly length zero).
//
// AI-Hints:
//   - Do not use original vertex colors for quotient decisions.
//   - Expand each candidate before canonicalization; component IDs alone are not witnesses.
func (d *cycleDetector) visitQuotient(root string) error {
	// A canceled invocation cannot enter a new component.
	if err := d.ctx.Err(); err != nil {
		return err
	}
	d.state[root] = Gray
	d.path = append(d.path, root)
	for _, arc := range d.mixed.outgoing[root] {
		if err := d.ctx.Err(); err != nil {
			return err
		}
		// The full undirected forest must contain every legal directed destination.
		target, ok := d.mixed.tree[arc.to]
		if !ok {
			return d.missingComponent(arc.to)
		}
		if target.root == root {
			// Return from the arc's target to its source along the undirected tree.
			// Closing this path with the original directed arc preserves its direction.
			d.recordCycle(d.mixed.treePath(arc.to, arc.from), false)
			continue
		}
		switch d.state[target.root] {
		case White:
			// Maintain the one-to-one correspondence between consecutive roots and tree arcs.
			d.mixed.activeArcs = append(d.mixed.activeArcs, arc)
			if err := d.visitQuotient(target.root); err != nil {
				return err
			}
			d.mixed.activeArcs = d.mixed.activeArcs[:len(d.mixed.activeArcs)-1]
		case Gray:
			// The suffix of directed tree arcs plus this back-edge closes a quotient cycle.
			startIndex := indexOfString(d.path, target.root)
			if startIndex == indexNotFound {
				continue
			}
			base := d.mixed.expand(d.mixed.activeArcs[startIndex:], arc)
			d.recordCycle(base, false)
		}
	}
	// Complete the component only after all its directed relations have been inspected.
	d.path = d.path[:len(d.path)-1]
	d.state[root] = Black
	return nil
}

// missingComponent reports an inconsistent directed endpoint without fabricating a core error.
// It preserves the actual neighbor-access cause if the endpoint cannot be read.
//
// Implementation:
//   - Stage 1: Ask core to classify the missing endpoint.
//   - Stage 2: Wrap the actual failure or report the inconsistent catalog under ErrNeighborFetch.
//
// Behavior highlights:
//   - The normal stable-graph path never calls this method.
//
// Inputs:
//   - vertexID: directed destination absent from the completed component catalog.
//
// Returns:
//   - error: non-nil ErrNeighborFetch-classified failure.
//
// Errors:
//   - ErrNeighborFetch; underlying core sentinel when core.Neighbors fails.
//
// Determinism:
//   - Deterministic for the same inconsistent topology and core response.
//
// Complexity:
//   - Time follows core.Neighbors; Space follows its returned adjacency slice.
//
// Notes:
//   - This is defensive handling, not a concurrent-mutation guarantee.
//
// AI-Hints:
//   - Do not synthesize core.ErrVertexNotFound if core did not report it.
func (d *cycleDetector) missingComponent(vertexID string) error {
	if _, err := d.graph.Neighbors(vertexID); err != nil {
		return fmt.Errorf("%w: neighbors(%q): %w", ErrNeighborFetch, vertexID, err)
	}
	return fmt.Errorf("%w: vertex %q absent from undirected component catalog", ErrNeighborFetch, vertexID)
}

// expand lifts a simple directed quotient cycle into an open original-vertex cycle.
// Within each component the incoming arc's target is joined to the outgoing arc's source.
//
// Implementation:
//   - Stage 1: Start at the closing arc's actual target in the first component.
//   - Stage 2: Append one unique tree path for each visited component in arc order.
//   - Stage 3: Append the final component path ending at the closing arc's actual source.
//
// Behavior highlights:
//   - Each quotient component appears once, so distinct tree paths cannot share vertices.
//   - All inter-component transitions are actual directed arcs.
//
// Inputs:
//   - arcs: non-empty active quotient-tree arc suffix, read-only.
//   - closing: directed back-edge from the last component to the first.
//
// Returns:
//   - []string: independent non-empty open simple vertex sequence.
//
// Errors:
//   - N/A; the quotient DFS certifies component continuity.
//
// Determinism:
//   - Preserves quotient arc order and the first-pass undirected tree paths.
//
// Complexity:
//   - Time O(L), Space O(L), where L is the expanded candidate's vertex count.
//
// Notes:
//   - The closing directed edge is represented by the implicit last-to-first step.
//
// AI-Hints:
//   - Never reverse the returned path merely because the graph default is undirected.
func (m *mixedCycleState) expand(arcs []cycleArc, closing cycleArc) []string {
	// The initial target and final source belong to the first and last components respectively.
	entry := closing.to
	base := make([]string, 0, len(arcs)+1)
	for _, arc := range arcs {
		// Join the entry point to the next directed departure inside this component.
		base = append(base, m.treePath(entry, arc.from)...)
		// The directed arc crosses into the following component.
		entry = arc.to
	}
	// Complete the last component's path; the closing arc is implicit.
	return append(base, m.treePath(entry, closing.from)...)
}
