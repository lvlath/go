// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bfs_test protects public BFS contracts through external regression tests.
package bfs_test

import (
	"context"
	"testing"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
)

// AI-Hints:
//   - Weak connectivity ignores direction and weight, but not vertex identity.
//   - Use real cancellation at deterministic checkpoints, not elapsed time.

// TestComponents_ValidationPriority verifies facade validation without entering the kernel.
// A nil graph takes precedence when both inputs are invalid.
func TestComponents_ValidationPriority(t *testing.T) {
	for _, tc := range []struct {
		name string
		ctx  context.Context
		g    *core.Graph
		want error
	}{
		{"nil_graph", context.Background(), nil, bfs.ErrGraphNil},
		{"nil_context", nil, mustCoverageGraph(t), bfs.ErrOptionViolation},
		{"both_nil", nil, nil, bfs.ErrGraphNil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := bfs.Components(tc.ctx, tc.g)
			mustErrorIs(t, err, tc.want)
			mustEqualBool(t, res == nil, true, "validation published a component result")
		})
	}
}

// TestComponents_Regression_CancellationCheckpoints checks all three cancellation checkpoints.
// An isolated A precedes the directed chain B -> C -> D, so the completed
// component and the in-flight component can be distinguished precisely.
// AI-Hints:
//   - Checkpoint counts belong to this fixture, not the public API.
//   - Never treat a partial component as a complete partition of the graph.
func TestComponents_Regression_CancellationCheckpoints(t *testing.T) {
	const (
		isolated            = "A"
		root                = "B"
		middle              = "C"
		target              = "D"
		beforeRoot          = 1 // First outer-loop cancellation check.
		beforeSecondDequeue = 4 // A is complete; B has not been dequeued.
		duringNeighbor      = 5 // B has been dequeued; its first relation is pending.
		afterDiscovery      = 6 // C is queued but has not been dequeued.
	)
	g := mustCoverageGraph(t, core.WithDirected(true))
	mustNoError(t, g.AddVertex(isolated))
	for _, edge := range [][2]string{{root, middle}, {middle, target}} {
		_, err := g.AddEdge(edge[0], edge[1], coverageEdgeWeight)
		mustNoError(t, err)
	}
	for _, tc := range []struct {
		name string
		at   int
		want [][]string
	}{
		{"before_root", beforeRoot, nil},
		{"before_dequeue", beforeSecondDequeue, [][]string{{isolated}}},
		{"during_neighbor", duringNeighbor, [][]string{{isolated}, {root}}},
		{"after_discovery", afterDiscovery, [][]string{{isolated}, {root}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newCoverageCancelContext(tc.at)
			defer ctx.cancel()
			res, err := bfs.Components(ctx, g)
			mustErrorIs(t, err, context.Canceled)
			mustEqualBool(t, res != nil, true, "missing partial result")
			mustEqualBool(t, res.UndirectedView, true, "missing undirected relation flag")
			mustEqualBool(t, res.Count == len(tc.want), true, "Count=%d want=%d", res.Count, len(tc.want))
			mustEqualBool(t, len(res.Components) == len(tc.want), true, "components=%v want=%v", res.Components, tc.want)
			for i, want := range tc.want {
				mustEqualSlice(t, res.Components[i], want)
			}
		})
	}
	// The same topology must produce a complete weak partition without cancellation.
	want := [][]string{{isolated}, {root, middle, target}}
	res, err := bfs.Components(context.Background(), g)
	mustNoError(t, err)
	mustEqualBool(t, res != nil, true, "missing result")
	mustEqualBool(t, res.Count == len(want) && len(res.Components) == len(want), true, "unexpected partition: %v", res)
	mustEqualSlice(t, res.Components[0], []string{isolated})
	mustEqualSlice(t, res.Components[1], []string{root, middle, target})
}

// TestComponents_WeightedMixedTopology verifies a complete weak partition with
// mixed orientation, a loop, parallel edges, and an isolated vertex.
// AI-Hints:
//   - Components uses undirected incidence, not weighted shortest-path semantics.
//   - Reverse-only connections must still merge the endpoint components.
func TestComponents_WeightedMixedTopology(t *testing.T) {
	const (
		a        = "A"
		b        = "B"
		c        = "C"
		d        = "D"
		e        = "E"
		x        = "X"
		y        = "Y"
		z        = "Z"
		isolated = "I"
		cost     = 2.5 // Arbitrary finite stored weight; connectivity ignores its magnitude.
	)
	g := mustCoverageGraph(t, core.WithMixedEdges(), core.WithWeighted(), core.WithMultiEdges(), core.WithLoops())
	edges := []struct {
		from, to string
		directed bool
	}{
		{d, e, true}, {c, d, false}, {b, c, true}, {b, a, true},
		{b, a, true}, {a, a, false}, {z, y, true}, {y, x, true},
	}
	for _, edge := range edges {
		_, err := g.AddEdge(edge.from, edge.to, cost, core.WithEdgeDirected(edge.directed)) // Preserve input orientation.
		mustNoError(t, err)                                                                 // Reject any accidental topology loss.
	}
	mustNoError(t, g.AddVertex(isolated))
	want := [][]string{{a, b, c, d, e}, {isolated}, {x, y, z}} // Sorted weak partition.
	res, err := bfs.Components(context.Background(), g)
	mustNoError(t, err)
	mustEqualBool(t, res != nil, true, "missing weak partition")
	mustEqualBool(t, res.UndirectedView, true, "weak partition must use undirected relation")
	mustEqualBool(t, res.Count == len(want), true, "Count=%d want=%d", res.Count, len(want))
	mustEqualBool(t, len(res.Components) == len(want), true, "components=%v want=%v", res.Components, want)
	for i, members := range want {
		mustEqualSlice(t, res.Components[i], members)
	}
	// Ensure the algorithm did not transform or remove edges in the input graph.
	mustEqualBool(t, g.EdgeCount() == len(edges), true, "input edge count changed: %d", g.EdgeCount())
	mustEqualBool(t, g.Weighted(), true, "input weight policy changed")
}

// TestComponents_EmptyGraph protects the mathematical empty partition.
// An empty graph has zero components, not one empty component.
func TestComponents_EmptyGraph(t *testing.T) {
	g := mustCoverageGraph(t)
	res, err := bfs.Components(context.Background(), g)
	mustNoError(t, err)
	mustEqualBool(t, res != nil, true, "missing empty partition result")
	mustEqualBool(t, res.UndirectedView, true, "missing undirected relation flag")
	mustEqualBool(t, res.Count == 0 && len(res.Components) == 0, true, "invalid empty partition: %v", res)
}
