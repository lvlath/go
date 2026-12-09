// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs exposes narrow test-build access to internal mathematical helpers.
// This file contains no tests or production API additions; assertions live in dfs_test.
package dfs

import "github.com/lvlath/go/graph/core"

// AI-HINTS (file):
//   - These symbols exist only during go test; never move them into production API files.
//   - Each bridge must delegate directly to the canonical helper without adapting its result.
//   - Keep private runtime state and option assembly outside this access boundary.
//   - External tests must qualify calls with dfs. and verify independent expectations.

// NeighborFromEdgeForTest exposes per-edge neighbor resolution to external tests.
// It preserves the helper's exact valid/invalid relation result without adding policy.
//
// Implementation:
//   - Stage 1: Delegate to neighborFromEdge.
//
// Behavior highlights:
//   - Directed edges are outgoing-only; undirected edges resolve the opposite endpoint.
//
// Inputs:
//   - edge: read-only edge pointer, including nil for the negative contract.
//   - currentID: candidate traversal endpoint.
//
// Returns:
//   - string: resolved neighbor ID, or empty on rejection.
//   - bool: whether the relation is valid from currentID.
//
// Errors:
//   - None; invalid relations return false.
//
// Determinism:
//   - Depends only on the provided edge and vertex ID.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Loop admission belongs to the traversal policy, not neighbor resolution.
//
// AI-Hints:
//   - Do not replace endpoint resolution with edge.To for mixed or undirected input.
func NeighborFromEdgeForTest(edge *core.Edge, currentID string) (string, bool) {
	// Return the canonical helper's complete result unchanged.
	return neighborFromEdge(edge, currentID)
}

// IndexOfStringForTest exposes the first-match positional search to external tests.
// The bridge preserves the negative index used when the target is absent.
//
// Implementation:
//   - Stage 1: Delegate to indexOfString.
//
// Behavior highlights:
//   - Duplicate values retain first-match semantics.
//
// Inputs:
//   - values: read-only ordered string sequence.
//   - target: string to locate.
//
// Returns:
//   - int: first matching index, or the internal not-found sentinel.
//
// Errors:
//   - None.
//
// Determinism:
//   - Scans the sequence in its existing order.
//
// Complexity:
//   - Time O(n), Space O(1), excluding string comparison byte costs.
//
// Notes:
//   - This is test-build access, not a general public search utility.
//
// AI-Hints:
//   - Preserve the not-found distinction from a valid zero index.
func IndexOfStringForTest(values []string, target string) int {
	// Return the original positional result without translating its sentinel.
	return indexOfString(values, target)
}

// CompareStringSlicesLexForTest exposes the cycle ordering primitive to external tests.
// The bridge preserves trichotomy and proper-prefix ordering for unequal lengths.
//
// Implementation:
//   - Stage 1: Delegate to compareStringSlicesLex.
//
// Behavior highlights:
//   - The first unequal string decides the order; otherwise the shorter prefix wins.
//
// Inputs:
//   - left: first read-only ordered sequence.
//   - right: second read-only ordered sequence.
//
// Returns:
//   - int: -1, 0, or +1 for less, equal, or greater, respectively.
//
// Errors:
//   - None.
//
// Determinism:
//   - Lexicographic comparison of string values in slice order.
//
// Complexity:
//   - Time O(min(len(left), len(right))) string comparisons, Space O(1).
//
// Notes:
//   - No sorting, concatenation, or allocation is added by the bridge.
//
// AI-Hints:
//   - Verify unequal lengths and both comparison directions, not equality alone.
func CompareStringSlicesLexForTest(left, right []string) int {
	// Return the canonical comparison sign unchanged.
	return compareStringSlicesLex(left, right)
}

// CanonicalCycleForTest exposes open-cycle canonicalization to external tests.
// It allows an independent oracle to verify rotation, orientation, and ownership.
//
// Implementation:
//   - Stage 1: Delegate to canonicalCycle with the explicit reversal policy.
//
// Behavior highlights:
//   - Directed orientation can be retained; reversal is considered only when enabled.
//
// Inputs:
//   - cycle: read-only open vertex sequence (no repeated closing endpoint required).
//   - allowReverse: whether the reverse orientation is equivalent.
//
// Returns:
//   - []string: the canonical open sequence, with independent storage when non-empty.
//
// Errors:
//   - None.
//
// Determinism:
//   - The lexicographically smallest permitted rotation is selected.
//
// Complexity:
//   - Time O(n) string comparisons, Space O(n), including the canonical helper's buffers.
//
// Notes:
//   - Do not close the cycle here; witness publication owns that stage.
//
// AI-Hints:
//   - Never allow reversal merely to obtain a smaller directed-cycle signature.
func CanonicalCycleForTest(cycle []string, allowReverse bool) []string {
	// Preserve the requested orientation policy and the canonical result exactly.
	return canonicalCycle(cycle, allowReverse)
}

// CycleSignatureForTest exposes the private sequence-identity encoder to external tests.
// It does not establish a public wire format or a production API.
//
// Implementation:
//   - Stage 1: Delegate directly to joinCycleSignature.
//
// Behavior highlights:
//   - Preserves the exact encoded key without interpretation.
//
// Inputs:
//   - values: read-only vertex sequence.
//
// Returns:
//   - string: internal equality key.
//
// Errors:
//   - None.
//
// Determinism:
//   - Byte-exact sequence identity.
//
// Complexity:
//   - Same as joinCycleSignature.
//
// Notes:
//   - Available in test builds only.
//
// AI-Hints:
//   - Tests must prove injectivity independently, not assert a particular private wire format.
func CycleSignatureForTest(values []string) string {
	return joinCycleSignature(values)
}
