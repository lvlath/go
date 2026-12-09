// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bfs_test protects public BFS contracts through external regression tests.
package bfs_test

import (
	"context"
	"errors"
	"testing"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
)

// AI-Hints:
//   - Forest membership does not prove reachability from the original source.
//   - Use callbacks only as observers and deterministic cancellation triggers.

// TestBFS_Forest_SourceAnchoring verifies that forest coverage does not create
// fictitious paths between roots. Directed incoming edges do not imply reachability.
func TestBFS_Forest_SourceAnchoring(t *testing.T) {
	const (
		source     = "B"
		incoming   = "A"
		child      = "C"
		isolated   = "D"
		rootDepth  = 0
		childDepth = 1
	)
	g := mustCoverageGraph(t, core.WithDirected(true))
	for _, edge := range [][2]string{{incoming, source}, {source, child}} {
		_, err := g.AddEdge(edge[0], edge[1], coverageEdgeWeight)
		mustNoError(t, err)
	}
	mustNoError(t, g.AddVertex(isolated))
	res, err := bfs.BFS(g, source, bfs.WithFullTraversal())
	mustNoError(t, err)
	mustEqualBool(t, res != nil, true, "missing forest result")
	mustEqualSlice(t, res.Order, []string{source, child, incoming, isolated})
	mustEqualIntMap(t, res.Depth, map[string]int{source: rootDepth, child: childDepth, incoming: rootDepth, isolated: rootDepth})
	mustEqualStringMap(t, res.Parent, map[string]string{child: source})
	mustEqualBoolMap(t, res.Visited, map[string]bool{source: true, child: true, incoming: true, isolated: true})
	for _, dst := range []string{incoming, isolated} {
		path, err := res.PathTo(dst)
		mustErrorIs(t, err, bfs.ErrNoPath)
		mustEqualBool(t, path == nil, true, "unexpected cross-root path %v", path)
	}
	path, err := res.PathTo(child)
	mustNoError(t, err)
	mustEqualSlice(t, path, []string{source, child})
}

// TestBFS_Forest_Interruption verifies cancellation before a secondary root
// and a hook failure during a secondary tree, without mutating the source graph.
func TestBFS_Forest_Interruption(t *testing.T) {
	const (
		source    = "A"
		secondary = "B"
		child     = "C"
	)
	g := mustCoverageGraph(t, core.WithDirected(true))
	mustNoError(t, g.AddVertex(source))
	_, err := g.AddEdge(secondary, child, coverageEdgeWeight)
	mustNoError(t, err)
	t.Run("before_secondary_root", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		res, err := bfs.BFS(g, source, bfs.WithFullTraversal(), bfs.WithContext(ctx), bfs.WithOnVisit(func(string) error { cancel(); return nil }))
		mustErrorIs(t, err, context.Canceled)
		mustEqualBool(t, res != nil, true, "missing partial forest")
		mustEqualSlice(t, res.Order, []string{source})
		mustEqualBoolMap(t, res.Visited, map[string]bool{source: true})
	})
	t.Run("secondary_hook_failure", func(t *testing.T) {
		cause := errors.New("secondary root rejected")
		res, err := bfs.BFS(g, source, bfs.WithFullTraversal(), bfs.WithOnVisit(func(id string) error {
			if id == secondary {
				return cause
			}
			return nil
		}))
		mustErrorIs(t, err, cause)
		mustEqualBool(t, res != nil, true, "missing partial forest")
		mustEqualSlice(t, res.Order, []string{source, secondary})
		mustEqualBoolMap(t, res.Visited, map[string]bool{source: true, secondary: true})
	})
}

// TestBFS_Cancellation_NeighborScan proves that a discovered but unprocessed
// vertex retains a usable shortest-hop witness when cancellation stops scanning.
func TestBFS_Cancellation_NeighborScan(t *testing.T) {
	const (
		source = "A"
		first  = "B"
		second = "C"
	)
	g := mustCoverageGraph(t, core.WithDirected(true))
	for _, dst := range []string{second, first} {
		_, err := g.AddEdge(source, dst, coverageEdgeWeight)
		mustNoError(t, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	res, err := bfs.BFS(g, source, bfs.WithContext(ctx), bfs.WithOnEnqueue(func(id string, _ int) {
		if id == first {
			cancel()
		}
	}))
	mustErrorIs(t, err, context.Canceled)
	mustEqualBool(t, res != nil, true, "missing partial result")
	mustEqualSlice(t, res.Order, []string{source})
	mustEqualBoolMap(t, res.Visited, map[string]bool{source: true, first: true})
	path, err := res.PathTo(first)
	mustNoError(t, err)
	mustEqualSlice(t, path, []string{source, first})
	path, err = res.PathTo(second)
	mustErrorIs(t, err, bfs.ErrNoPath)
	mustEqualBool(t, path == nil, true, "undiscovered destination returned a path")
}
