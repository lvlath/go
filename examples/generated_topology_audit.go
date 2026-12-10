//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Deterministic signage/circuit fixture generator for a regression harness.
// A letter-shaped topology is built once, independently checked as graph and
// matrix, then traversed and cost-projected. This is a reproducible geometry
// fixture, not a claim about production pathfinding performance.
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/builder"
	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/numeric/matrix"
)

func run() error {
	g, err := core.NewGraph(core.WithDirected(false))
	if err != nil {
		return err
	}
	if err = builder.BuildWord(g, "LVLATH", "sign"); err != nil {
		return err
	}
	vertices := g.Vertices()
	if len(vertices) == 0 || g.EdgeCount() == 0 {
		return fmt.Errorf("empty generated geometry")
	}
	c, err := bfs.Components(context.Background(), g)
	if err != nil {
		return err
	}
	opts, err := matrix.NewMatrixOptions(matrix.WithUndirected(), matrix.WithUnweighted(), matrix.WithBinaryWeights())
	if err != nil {
		return err
	}
	a, err := matrix.NewAdjacencyMatrix(g, opts)
	if err != nil {
		return err
	}
	count := 0
	for _, component := range c.Components {
		count += len(component)
	}
	if count != g.VertexCount() || a.Mat.Rows() != count || a.Mat.Cols() != count || count != 27 || g.EdgeCount() != 22 || c.Count != 6 {
		return fmt.Errorf("geometry coverage mismatch")
	}
	for _, e := range g.Edges() {
		v, err := a.Mat.At(a.VertexIndex[e.From], a.VertexIndex[e.To])
		if err != nil {
			return err
		}
		reverse, err := a.Mat.At(a.VertexIndex[e.To], a.VertexIndex[e.From])
		if err != nil {
			return err
		}
		if v != 1 || reverse != 1 {
			return fmt.Errorf("missing binary edge %s", e.ID)
		}
	}
	fmt.Printf("LVLATH geometry: vertices=%d edges=%d components=%d adjacency=%dx%d\n", g.VertexCount(), g.EdgeCount(), c.Count, a.Mat.Rows(), a.Mat.Cols())
	for i, component := range c.Components {
		fmt.Printf("component %d (%d vertices): %v\n", i+1, len(component), component)
	}
	start := vertices[0]
	traversal, err := bfs.BFS(g, start)
	if err != nil {
		return err
	}
	farthest := start
	for _, id := range vertices {
		if traversal.Depth[id] > traversal.Depth[farthest] {
			farthest = id
		}
	}
	path, err := traversal.PathTo(farthest)
	if err != nil {
		return err
	}
	fmt.Printf("root=%s reachable=%d farthest=%s hops=%d path=%v\n", start, len(traversal.Visited), farthest, traversal.Depth[farthest], path)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	// Expected output lines:
	// LVLATH geometry: vertices=27 edges=22 components=6 adjacency=27x27
}
