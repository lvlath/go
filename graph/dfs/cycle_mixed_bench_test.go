// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs_test measures the mixed component-quotient regime.
// This benchmark isolates detection and expansion from graph construction.
package dfs_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// BenchmarkDetectCycles_MixedQuotient measures a sparse ring of undirected zones.
// Each quotient arc connects actual endpoints, and the expanded witness visits every vertex.
//
// Implementation:
//   - Stage 1: Build the exact zone forest and directed ring outside the timer.
//   - Stage 2: Validate topology counts, cyclicity, and full witness length.
//   - Stage 3: Measure only the canonical context-aware detector and error checking.
//
// Behavior highlights:
//   - Includes component indexing, quotient traversal, tree-path expansion and canonicalization.
//
// Inputs:
//   - b: benchmark context; fixed zone and vertex counts.
//
// Returns:
//   - Go benchmark timing and allocation measurements.
//
// Errors:
//   - Fatal on any setup failure or unexpected detector error.
//
// Determinism:
//   - Fixed topology, no random input or timed cancellation.
//
// Complexity:
//   - Sparse V=E topology, one O(V)-length witness; no exponential enumeration.
//
// Notes:
//   - This is not a comparison to a homogeneous graph or a boolean-only kernel.
//
// AI-Hints:
//   - Keep all formatting and topology construction outside the timed region.
func BenchmarkDetectCycles_MixedQuotient(b *testing.B) {
	const zoneCount = 128
	const verticesPerZone = 16
	const vertexCount = zoneCount * verticesPerZone
	graph, err := core.NewGraph(core.WithMixedEdges())
	if err != nil {
		b.Fatal(err)
	}
	// Materialize stable endpoint IDs before building the topology.
	vertices := make([]string, vertexCount)
	for i := range vertices {
		vertices[i] = fmt.Sprintf("zone-vertex-%04d", i)
	}
	for zone := 0; zone < zoneCount; zone++ {
		start := zone * verticesPerZone
		end := start + verticesPerZone - 1
		// Each zone is a tree, not an undirected cycle.
		for i := start; i < end; i++ {
			if _, err := graph.AddEdge(vertices[i], vertices[i+1], 0); err != nil {
				b.Fatal(err)
			}
		}
		// The final directed arc closes the component-level ring.
		nextStart := ((zone + 1) % zoneCount) * verticesPerZone
		if _, err := graph.AddEdge(vertices[end], vertices[nextStart], 0, core.WithEdgeDirected(true)); err != nil {
			b.Fatal(err)
		}
	}
	if graph.VertexCount() != vertexCount || graph.EdgeCount() != vertexCount {
		b.Fatalf("invalid benchmark topology: vertices=%d edges=%d", graph.VertexCount(), graph.EdgeCount())
	}
	ctx := context.Background()
	result, err := dfs.DetectCyclesContext(ctx, graph)
	if err != nil {
		b.Fatal(err)
	}
	if result.IsNil() || !result.HasCycle || len(result.Cycles) != 1 || len(result.Cycles[0]) != vertexCount+1 {
		b.Fatal("invalid benchmark witness")
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := dfs.DetectCyclesContext(ctx, graph); err != nil {
			b.Fatal(err)
		}
	}
}
