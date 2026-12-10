// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bfs_test protects public BFS contracts through external regression tests.
package bfs_test

import (
	"math"
	"testing"

	"github.com/lvlath/go/graph/bfs"
)

// AI-Hints:
//   - Construct explicit public Result fixtures to test legacy and malformed states.
//   - A failed reconstruction must return no path, never a partial witness.

// TestResult_PathTo_CompatibilityAndMalformedChains protects legacy result reconstruction and cycle rejection.
// Each fixture describes a public Result independently of the traversal kernel.
func TestResult_PathTo_CompatibilityAndMalformedChains(t *testing.T) {
	const (
		source      = "A" // Original source.
		middle      = "B" // Intermediate predecessor.
		target      = "C" // Requested destination.
		missing     = "X" // Vertex outside the source tree.
		rootDepth   = 0   // Distance from a root to itself.
		childDepth  = 1   // Distance after one edge.
		targetDepth = 2   // Distance after two edges.
	)
	tests := []struct {
		name   string
		result *bfs.Result
		dst    string
		want   []string
	}{
		{name: "nil_receiver", dst: target},
		{name: "zero_value", result: &bfs.Result{}, dst: target},
		{name: "legacy_missing_depth", result: &bfs.Result{Depth: map[string]int{source: rootDepth}}, dst: target},
		{name: "explicit_false_overrides_depth", result: &bfs.Result{Visited: map[string]bool{target: false}, Depth: map[string]int{target: targetDepth}}, dst: target},
		{name: "legacy_depth_only", result: &bfs.Result{Depth: map[string]int{source: rootDepth, middle: childDepth, target: targetDepth}, Parent: map[string]string{middle: source, target: middle}}, dst: target, want: []string{source, middle, target}},
		{name: "visited_without_depth", result: &bfs.Result{StartID: source, Visited: map[string]bool{source: true, middle: true, target: true}, Parent: map[string]string{middle: source, target: middle}}, dst: target, want: []string{source, middle, target}},
		{name: "self_cycle", result: &bfs.Result{StartID: source, Visited: map[string]bool{target: true}, Parent: map[string]string{target: target}}, dst: target},
		{name: "multi_vertex_cycle", result: &bfs.Result{StartID: source, Visited: map[string]bool{target: true, middle: true}, Parent: map[string]string{target: middle, middle: target}}, dst: target},
		{name: "foreign_root", result: &bfs.Result{StartID: source, Visited: map[string]bool{missing: true, target: true}, Parent: map[string]string{target: missing}}, dst: target},
		{name: "source_path", result: &bfs.Result{StartID: source, Visited: map[string]bool{source: true}, Depth: map[string]int{source: rootDepth}}, dst: source, want: []string{source}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// Reconstruct using only the public result API.
			got, err := tc.result.PathTo(tc.dst)
			if tc.want == nil {
				mustErrorIs(t, err, bfs.ErrNoPath)
				mustEqualBool(t, got == nil, true, "failed reconstruction returned %v", got)
				return
			}
			mustNoError(t, err)
			mustEqualSlice(t, got, tc.want)
			// Returned paths must not alias subsequent reconstructions.
			got[0] = missing
			again, err := tc.result.PathTo(tc.dst)
			mustNoError(t, err)
			mustEqualSlice(t, again, tc.want)
		})
	}
}

// TestResult_PathTo_Regression_UntrustedDepthCapacity protects path reconstruction
// from integer overflow and excessive allocation caused by caller-owned metadata.
// The parent chain is valid; an unusable capacity hint must not change its path.
// AI-Hints:
//   - Do not allocate a slice using an unchecked depth from a public Result.
func TestResult_PathTo_Regression_UntrustedDepthCapacity(t *testing.T) {
	const (
		source        = "root" // Original path anchor.
		target        = "leaf" // One-edge destination.
		validDepth    = 1      // Exact hop distance for the fixture.
		negativeDepth = -1     // Invalid metadata, not a traversal depth limit.
	)
	for _, tc := range []struct {
		name  string
		depth map[string]int
	}{
		{"absent_hint", nil},
		{"missing_destination_hint", map[string]int{source: 0}},
		{"negative_hint", map[string]int{target: negativeDepth}},
		{"valid_hint", map[string]int{target: validDepth}},
		{"hint_exceeds_parent_count", map[string]int{target: validDepth + 1}},
		{"integer_overflow_hint", map[string]int{target: math.MaxInt}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Keep the same valid predecessor witness for every capacity hint.
			res := &bfs.Result{StartID: source, Visited: map[string]bool{source: true, target: true}, Parent: map[string]string{target: source}, Depth: tc.depth}
			path, err := res.PathTo(target) // Any panic is a regression and fails the test naturally.
			mustNoError(t, err)
			mustEqualSlice(t, path, []string{source, target}) // Capacity is not part of path semantics.
		})
	}
}
