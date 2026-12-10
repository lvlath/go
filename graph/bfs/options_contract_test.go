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
//   - Exercise public Option values through BFS; do not export private option assembly.
//   - A failed option must prevent traversal and preserve the original error cause.

// TestBFS_Options_InvalidValuesAndCause verifies fail-fast classification and option precedence.
// Invalid options must not reach callbacks or allocate a traversal result.
func TestBFS_Options_InvalidValuesAndCause(t *testing.T) {
	const source = "A" // Existing source for every validation case.
	g := mustCoverageGraph(t)
	mustNoError(t, g.AddVertex(source))
	cause := errors.New("test option rejected")
	tests := []struct {
		name  string
		opts  []bfs.Option
		cause error
	}{
		{name: "nil_option", opts: []bfs.Option{nil}},
		{name: "nil_context", opts: []bfs.Option{bfs.WithContext(nil)}},
		{name: "nil_filter", opts: []bfs.Option{bfs.WithFilterNeighbor(nil)}},
		{name: "nil_enqueue", opts: []bfs.Option{bfs.WithOnEnqueue(nil)}},
		{name: "nil_dequeue", opts: []bfs.Option{bfs.WithOnDequeue(nil)}},
		{name: "nil_visit", opts: []bfs.Option{bfs.WithOnVisit(nil)}},
		{name: "invalid_depth", opts: []bfs.Option{bfs.WithMaxDepth(bfs.MaxDepthUnlimited - 1)}},
		{name: "custom_cause", opts: []bfs.Option{func(*bfs.Options) error { return cause }}, cause: cause},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// A later option must never execute after the first failure.
			called := false
			opts := append(append([]bfs.Option(nil), tc.opts...), func(*bfs.Options) error { called = true; return nil })
			res, err := bfs.BFS(g, source, opts...)
			mustErrorIs(t, err, bfs.ErrOptionViolation)
			mustEqualBool(t, res == nil, true, "validation published a result")
			mustEqualBool(t, called, false, "option application did not fail fast")
			if tc.cause != nil {
				mustErrorIs(t, err, tc.cause)
			}
		})
	}
}

// TestBFS_Options_CarrierPostconditions exercises the exported Option carrier boundary.
// A custom option can replace the whole Options value despite its private fields.
func TestBFS_Options_CarrierPostconditions(t *testing.T) {
	const source = "A" // Valid root isolates option validation.
	g := mustCoverageGraph(t)
	mustNoError(t, g.AddVertex(source))
	reset := bfs.Option(func(o *bfs.Options) error { *o = bfs.Options{}; return nil })
	// Restore fields in validation order, leaving the next required field absent.
	restore := []bfs.Option{
		bfs.WithContext(context.Background()),
		bfs.WithOnEnqueue(func(string, int) {}),
		bfs.WithOnDequeue(func(string, int) {}),
		bfs.WithOnVisit(func(string) error { return nil }),
		bfs.WithFilterNeighbor(func(string, string) bool { return true }),
	}
	names := []string{"context", "enqueue", "dequeue", "visit", "filter"}
	for i, name := range names {
		t.Run(name, func(t *testing.T) {
			opts := append([]bfs.Option{reset}, restore[:i]...)
			res, err := bfs.BFS(g, source, opts...)
			mustErrorIs(t, err, bfs.ErrOptionViolation)
			mustEqualBool(t, res == nil, true, "invalid carrier published a result")
		})
	}
	// Restoring the complete configuration must remain supported.
	res, err := bfs.BFS(g, source, append([]bfs.Option{reset}, restore...)...)
	mustNoError(t, err)
	mustEqualBool(t, res != nil, true, "missing result after restoring options")
	mustEqualSlice(t, res.Order, []string{source})
}

// TestBFS_Options_HookReplacement protects callback timing and last-writer-wins.
// A directed diamond provides competing shortest paths and a shared destination.
func TestBFS_Options_HookReplacement(t *testing.T) {
	const (
		source       = "A"
		left         = "B"
		right        = "C"
		target       = "D"
		rootDepth    = 0
		childDepth   = 1
		targetDepth  = 2
		enqueueEvent = "enqueue:" // Discovery event prefix.
		dequeueEvent = "dequeue:" // FIFO removal event prefix.
		visitEvent   = "visit:"   // Processing event prefix.
	)
	g := mustCoverageGraph(t, core.WithDirected(true))
	for _, edge := range [][2]string{{source, right}, {source, left}, {right, target}, {left, target}} {
		_, err := g.AddEdge(edge[0], edge[1], coverageEdgeWeight)
		mustNoError(t, err)
	}
	var enqueued, dequeued, visited, events []string
	enqDepth, deqDepth := map[string]int{}, map[string]int{}
	replaced := false
	old := func(string, int) { replaced = true }
	res, err := bfs.BFS(g, source,
		bfs.WithOnEnqueue(old), bfs.WithOnDequeue(old),
		bfs.WithOnVisit(func(string) error { replaced = true; return nil }),
		bfs.WithOnEnqueue(func(id string, d int) {
			enqueued = append(enqueued, id) // Capture first discovery order.
			enqDepth[id] = d                // Preserve the depth supplied to the enqueue hook.
			events = append(events, enqueueEvent+id)
		}),
		bfs.WithOnDequeue(func(id string, d int) {
			dequeued = append(dequeued, id) // Capture FIFO removal order.
			deqDepth[id] = d                // Compare callback depth with the mathematical distance.
			events = append(events, dequeueEvent+id)
		}),
		bfs.WithOnVisit(func(id string) error {
			visited = append(visited, id) // Record the visit event independently.
			events = append(events, visitEvent+id)
			return nil // Continue traversal without modifying topology.
		}),
	)
	mustNoError(t, err)
	mustEqualBool(t, res != nil, true, "missing traversal result")
	want := []string{source, left, right, target}
	depths := map[string]int{source: rootDepth, left: childDepth, right: childDepth, target: targetDepth}
	mustEqualBool(t, replaced, false, "replaced callback was invoked")
	mustEqualSlice(t, enqueued, want)
	mustEqualSlice(t, dequeued, want)
	mustEqualSlice(t, visited, want)
	// Check the cross-hook event sequence, including discovery before processing.
	mustEqualSlice(t, events, []string{
		enqueueEvent + source, dequeueEvent + source, visitEvent + source,
		enqueueEvent + left, enqueueEvent + right,
		dequeueEvent + left, visitEvent + left, enqueueEvent + target,
		dequeueEvent + right, visitEvent + right,
		dequeueEvent + target, visitEvent + target,
	})
	mustEqualSlice(t, res.Order, want)
	mustEqualIntMap(t, enqDepth, depths)
	mustEqualIntMap(t, deqDepth, depths)
	mustEqualIntMap(t, res.Depth, depths)
	mustEqualStringMap(t, res.Parent, map[string]string{left: source, right: source, target: left})
}

// TestBFS_Options_LastWriterWins verifies the final context, depth and filter.
// Earlier valid options may be replaced; an earlier invalid option still fails fast.
// AI-Hints:
//   - An already-canceled context is a valid option value, not an option error.
func TestBFS_Options_LastWriterWins(t *testing.T) {
	const (
		source   = "A"
		left     = "B"
		right    = "C"
		target   = "D"
		rootOnly = 0 // Visit each root without expanding its neighbors.
	)
	// Stage 1: Build a deterministic graph with two competing shortest routes.
	g := mustCoverageGraph(t, core.WithDirected(true))
	for _, edge := range [][2]string{{source, right}, {source, left}, {left, target}, {right, target}} {
		_, err := g.AddEdge(edge[0], edge[1], coverageEdgeWeight)
		mustNoError(t, err)
	}
	canceled, cancel := context.WithCancel(context.Background())
	cancel() // A closed Done channel cannot produce scheduler-dependent behavior.
	// Stage 2: Replace three policies in their respective option order.
	res, err := bfs.BFS(g, source,
		bfs.WithContext(canceled), bfs.WithContext(context.Background()),
		bfs.WithMaxDepth(rootOnly), bfs.WithMaxDepth(bfs.MaxDepthUnlimited),
		bfs.WithFilterNeighbor(func(string, string) bool { return false }),
		bfs.WithFilterNeighbor(func(string, string) bool { return true }),
	)
	// Stage 3: Check the final policies, not the intermediate configuration.
	mustNoError(t, err)
	mustEqualBool(t, res != nil, true, "missing traversal result")
	mustEqualSlice(t, res.Order, []string{source, left, right, target})
	mustEqualBool(t, res.Skipped == 0, true, "replaced filter rejected %d relations", res.Skipped)
	mustEqualStringMap(t, res.Parent, map[string]string{left: source, right: source, target: left})
	// An invalid option is not repaired by a later valid one.
	failed, err := bfs.BFS(g, source, bfs.WithContext(nil), bfs.WithContext(context.Background()))
	mustErrorIs(t, err, bfs.ErrOptionViolation)
	mustEqualBool(t, failed == nil, true, "invalid option was silently repaired")
}
