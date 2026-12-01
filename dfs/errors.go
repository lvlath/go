// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs exposes deterministic depth-first graph algorithms.
// This file owns stable error classifications shared by the public facades.
package dfs

import "errors"

// Package-level sentinel errors classify stable DFS failure categories.
//
// AI-Hints:
//   - Use errors.Is to classify package errors.
//   - Preserve underlying causes with %w; never flatten them into strings.
//   - Package sentinels describe failure categories, while wrapped causes preserve source detail.
var (
	// ErrGraphNil reports that a nil graph pointer was passed to a package algorithm.
	ErrGraphNil = errors.New("dfs: graph is nil")

	// ErrStartVertexNotFound reports that the requested DFS start vertex does not exist.
	ErrStartVertexNotFound = errors.New("dfs: start vertex not found")

	// ErrNeighborFetch reports failed neighbor access or an inconsistent traversal endpoint.
	// When core supplies an underlying error, the kernel preserves both error identities.
	ErrNeighborFetch = errors.New("dfs: neighbor iteration error")

	// ErrCycleDetected reports a directed cycle in topological ordering.
	// DetectCycles and HasCycle report valid cyclicity as successful data, not this sentinel.
	ErrCycleDetected = errors.New("dfs: cycle detected")

	// ErrGraphNotDirected reports that a directed-only algorithm was applied to a non-directed graph.
	ErrGraphNotDirected = errors.New("dfs: operation requires directed graph")

	// ErrOptionViolation reports invalid explicit option input, including a nil explicit context.
	// Graph-first validation retains ErrGraphNil priority in cycle facades.
	ErrOptionViolation = errors.New("dfs: invalid option")
)
