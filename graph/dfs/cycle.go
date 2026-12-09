// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs implements deterministic graph algorithms over core.Graph.
// This file owns cycle detection, witness identity, and result publication.
package dfs

import (
	"context"
	"fmt"
	"slices"

	"github.com/lvlath/go/graph/core"
)

// cycleDetector owns invocation-local DFS state and canonical witness storage.
// Mixed graphs additionally retain an undirected spanning forest and directed arcs.
//
// Implementation:
//   - Stage 1: Freeze the loop policy and initialize the invocation-local state.
//   - Stage 2: Traverse homogeneous graphs directly or build the undirected projection.
//   - Stage 3: For mixed graphs, inspect the directed component quotient.
//   - Stage 4: Publish independent, deduplicated, ordered vertex witnesses.
//
// Behavior highlights:
//   - The homogeneous path does not allocate mixed-graph indexing structures.
//   - An undirected arrival edge is identified by its unique Edge.ID.
//   - No graph records are mutated or retained in the public result.
//
// Inputs:
//   - graph: caller-owned graph whose topology stays stable during execution.
//   - ctx: non-nil context for cooperative cancellation.
//
// Returns:
//   - N/A; the state belongs to one kernel invocation.
//
// Errors:
//   - Neighbor failures and context errors abort publication.
//
// Determinism:
//   - Root and incident edge order are inherited from core; no map is enumerated for output.
//
// Complexity:
//   - Space O(V) plus active neighbor slices, witness storage, and O(V+E) mixed-only state.
//
// Notes:
//   - Failed traversals discard this entire state; no partial cycle set is published.
//
// AI-Hints:
//   - Do not infer reversal permission from graph.Directed in a mixed graph.
//   - Never suppress all edges to the parent: parallel edges have distinct identities.
type cycleDetector struct {
	graph      *core.Graph            // Read-only topology provider for this invocation.
	ctx        context.Context        // Cooperative cancellation at traversal boundaries.
	allowLoops bool                   // Immutable loop admission policy captured once.
	state      map[string]VertexState // Three-color state; reused for the component quotient.
	path       []string               // Active vertex path, or active component-root path in phase two.
	mixed      *mixedCycleState       // Non-nil only for graphs configured to allow mixed edges.
	seen       map[string]struct{}    // Collision-free identities of canonical open sequences.
	cycles     [][]string             // Detached closed witnesses, sorted only at publication.
}

// runDetectCycles is the single publication boundary for all cycle-detection facades.
// It computes exact cyclicity on valid directed, undirected, and mixed multigraphs.
//
// Implementation:
//   - Stage 1: Validate graph and context, then read the deterministic root catalog.
//   - Stage 2: Traverse the original graph or its undirected projection.
//   - Stage 3: Complete mixed detection through the directed component quotient.
//   - Stage 4: Sort unique vertex witnesses and check cancellation before publication.
//
// Behavior highlights:
//   - A single undirected edge is not a cycle; two distinct parallel edges are.
//   - A directed witness preserves orientation; only all-undirected paths may reverse.
//   - Weights do not participate in cycle identity or reachability.
//
// Inputs:
//   - g: non-nil read-only graph; all supported topology policies are admitted.
//   - ctx: non-nil context; cancellation is cooperative, not an interrupt of core calls or sorting.
//
// Returns:
//   - *CycleDetectionResult: non-nil on success; Cycles is nil when no cycle exists.
//   - error: non-nil on failure, with no partial witness artifact.
//
// Errors:
//   - ErrGraphNil: nil graph, before context validation.
//   - ErrOptionViolation: nil context.
//   - ErrNeighborFetch: neighbor access failure, preserving the originating core error.
//   - ctx.Err(): cancellation or deadline expiration at a supported checkpoint.
//
// Determinism:
//   - Homogeneous roots and neighbors follow Vertices and Neighbors, respectively.
//   - Mixed roots follow Vertices; quotient arcs follow their collection order in the first DFS.
//   - Publication compares canonical vertex sequences element by element, not encoded keys.
//
// Complexity:
//   - Time O(V+E+I+P+C+B+W log(W+1)*Lmax) in unit-cost vertex comparisons.
//     I is core enumeration/sorting work, P is total active-path search work,
//     C counts vertices in all reconstructed candidates (including duplicates),
//     B counts candidate identifier bytes for key encoding, W is unique witnesses,
//     and Lmax is the longest witness. String comparison costs depend on ID byte lengths.
//   - Space O(V+E+U+K+Lmax), including active neighbor slices and mixed arcs;
//     U is stored witness vertices and K is the bytes of retained identity keys.
//
// Notes:
//   - The set is not exhaustive; each witness is a simple closed vertex sequence.
//   - A mixed graph is cyclic iff its undirected projection or directed component quotient is cyclic.
//   - Graph reads are progressive; concurrent topology changes are unsupported.
//
// AI-Hints:
//   - A back-edge search on the raw mixed relation alone is not a complete cyclicity test.
//   - Do not report a component-root sequence as a cycle in the original graph.
func runDetectCycles(ctx context.Context, g *core.Graph) (*CycleDetectionResult, error) {
	// Preserve the package's graph-first validation priority.
	if g == nil {
		return nil, ErrGraphNil
	}
	// Reject an absent context before any topology access or working-set allocation.
	if ctx == nil {
		return nil, ErrOptionViolation
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Obtain the sorted vertex catalog once; the count agrees with it on a stable graph.
	vertices := g.Vertices()
	detector := &cycleDetector{
		graph:      g,
		ctx:        ctx,
		allowLoops: g.Looped(),
		state:      make(map[string]VertexState, len(vertices)),
		path:       make([]string, 0, len(vertices)),
		seen:       make(map[string]struct{}),
	}
	// Only mixed-mode graphs require the component forest and projected arc catalog.
	if g.MixedEdges() {
		detector.mixed = newMixedCycleState(len(vertices))
	}

	// Process each still-White root in the deterministic core vertex order.
	for _, vertexID := range vertices {
		if detector.state[vertexID] != White {
			continue
		}
		if err := detector.visit(vertexID, ""); err != nil {
			return nil, err
		}
	}

	// For mixed topology, directed arcs must be evaluated after undirected components are known.
	if detector.mixed != nil {
		if err := detector.detectMixedCycles(); err != nil {
			return nil, err
		}
	}

	// Cancellation invalidates the entire artifact, including already discovered witnesses.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Identity keys are encodings, not order keys. Compare the vertex tokens directly.
	slices.SortFunc(detector.cycles, compareStringSlicesLex)
	// A context canceled during sorting must not receive a successful result.
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// The zero value of cycles remains nil for an acyclic graph.
	return &CycleDetectionResult{
		HasCycle: len(detector.cycles) != 0,
		Cycles:   detector.cycles,
	}, nil
}

// visit walks a homogeneous graph directly or the undirected projection of a mixed graph.
// Every Gray vertex belongs to the current active path and every tree edge is recorded by identity.
//
// Implementation:
//   - Stage 1: Check cancellation, enter the vertex, and register mixed component membership.
//   - Stage 2: Read neighbors once, resolve each per-edge relation, and apply loop policy.
//   - Stage 3: Collect deferred directed arcs in mixed mode or traverse the eligible relation.
//   - Stage 4: Recurse into White neighbors and close genuine Gray back-edge witnesses.
//   - Stage 5: Pop the active vertex and mark it Black.
//
// Behavior highlights:
//   - Only the same undirected arrival edge is suppressed; a parallel edge is not.
//   - In mixed mode all edges visited recursively here are undirected.
//
// Inputs:
//   - currentID: vertex being entered.
//   - parentEdgeID: unique incoming tree-edge ID, or empty for a root.
//
// Returns:
//   - error: nil on completion; non-nil aborts the invocation.
//
// Errors:
//   - ErrNeighborFetch and underlying core sentinel; context cancellation.
//
// Determinism:
//   - Preserves the exact order of core.Graph.Neighbors.
//
// Complexity:
//   - Local O(d) scan plus core ordering, recursive descendants, and candidate work.
//   - Active recursion and path use O(V); retained neighbor slices may total O(E).
//
// Notes:
//   - On failure the entire detector is discarded, so no partial stack cleanup is required.
//
// AI-Hints:
//   - A directed edge in mixed mode is deferred, not discarded.
//   - Black destinations do not yield new DFS back-edge witnesses.
func (d *cycleDetector) visit(currentID, parentEdgeID string) error {
	// Observe cancellation before reading or entering another vertex.
	if err := d.ctx.Err(); err != nil {
		return err
	}
	// Gray and active-path membership are established together.
	d.state[currentID] = Gray
	d.path = append(d.path, currentID)
	if d.mixed != nil {
		d.mixed.enter(d.path)
	}

	// Preserve both the algorithm classification and the core failure cause.
	neighbors, err := d.graph.Neighbors(currentID)
	if err != nil {
		return fmt.Errorf("%w: neighbors(%q): %w", ErrNeighborFetch, currentID, err)
	}
	for _, edge := range neighbors {
		// Poll per edge so high-degree vertices remain cancellable.
		if err := d.ctx.Err(); err != nil {
			return err
		}
		// Resolve the actual traversable endpoint rather than blindly using edge.To.
		neighborID, ok := neighborFromEdge(edge, currentID)
		if !ok {
			continue
		}
		// A forbidden loop is never a candidate, even in a malformed fixture.
		if neighborID == currentID && !d.allowLoops {
			continue
		}
		// Collect each directed relation at its source; undirected connectivity is independent of it.
		if d.mixed != nil && edge.Directed {
			d.mixed.collect(d.path[0], currentID, neighborID)
			continue
		}
		// Skip only the exact undirected tree edge used to enter the current vertex.
		if !edge.Directed && edge.ID == parentEdgeID {
			continue
		}
		switch d.state[neighborID] {
		case White:
			// A new tree edge extends the active path.
			if err = d.visit(neighborID, edge.ID); err != nil {
				return err
			}
		case Gray:
			// Gray implies an ancestor or the current vertex. Preserve the defensive path check.
			startIndex := indexOfString(d.path, neighborID)
			if startIndex == indexNotFound {
				continue
			}
			// All edges on this phase's active path have the same direction policy.
			// A parallel undirected back-edge legitimately closes a two-vertex witness.
			d.recordCycle(d.path[startIndex:], !edge.Directed)
		}
	}

	// Return to the caller with the active path and color state in agreement.
	d.path = d.path[:len(d.path)-1]
	d.state[currentID] = Black
	return nil
}

// recordCycle owns the identity and publication preparation for every discovered cycle.
// It receives a non-empty open vertex sequence whose final edge closes the sequence.
//
// Implementation:
//   - Stage 1: Canonicalize rotation and, only if permitted, reversal.
//   - Stage 2: Encode a collision-free identity for the open representative.
//   - Stage 3: Skip duplicates or close the detached representative exactly once.
//
// Behavior highlights:
//   - Input path storage is read-only and never retained.
//   - Parallel realizations of the same canonical vertex sequence collapse to one witness.
//
// Inputs:
//   - base: non-empty open simple cycle certified by the traversal kernel.
//   - allowReverse: true only for an all-undirected realization.
//
// Returns:
//   - N/A; appends a witness only when its canonical identity is new.
//
// Errors:
//   - N/A; callers establish the non-empty valid-path invariant.
//
// Determinism:
//   - Canonicalization is lexicographic by vertex token; identity is byte-exact.
//
// Complexity:
//   - Time O(L+B) under unit-cost string comparisons; Space O(L+B) for normalization and key.
//     L is the base length and B is the encoded identifier byte count.
//
// Notes:
//   - The canonical key is private and is not an output sort key or a serialized public format.
//
// AI-Hints:
//   - Never derive allowReverse from the default directedness of a mixed graph.
//   - Do not join arbitrary vertex IDs using a bare delimiter for identity.
func (d *cycleDetector) recordCycle(base []string, allowReverse bool) {
	// Normalize the open path using the single canonicalization helper.
	canonicalBase := canonicalCycle(base, allowReverse)
	// An open sequence suffices for identity because the closing vertex is implied.
	signature := joinCycleSignature(canonicalBase)
	if _, exists := d.seen[signature]; exists {
		return
	}
	// Allocate the exact published length; never retain or extend a borrowed path buffer.
	closed := make([]string, len(canonicalBase)+1)
	copy(closed, canonicalBase)
	closed[len(canonicalBase)] = canonicalBase[0]
	d.seen[signature] = struct{}{}
	d.cycles = append(d.cycles, closed)
}
