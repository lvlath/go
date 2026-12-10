// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package dfs_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// AI-HINTS (file):
//   - Tests protect the contract, not accidental implementation details.
//   - Use exact comparisons when the package guarantees deterministic order.
//   - Use invariant helpers only when the contract itself is invariant-based.
//   - Use errors.Is for error protocol checks; never compare error strings.
//   - Keep helpers small, explicit, and mathematically honest.
//   - Do not weaken deterministic contracts with unordered comparisons.
//   - Add regression anchors for every real bug fixed in the package.

// mustNoError fails the test if err is non-nil.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Abort immediately when an unexpected error is present.
//
// Behavior highlights:
//   - The helper is strict and does not reinterpret the error.
//
// Inputs:
//   - err: error expected to be nil.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure if err is non-nil.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Use only for success paths.
//
// AI-Hints:
//   - Prefer mustErrorIs for sentinel-based failure paths.
func mustNoError(t *testing.T, err error) {
	t.Helper()

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

// mustErrorIs fails the test unless err matches target via errors.Is.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Require a non-nil error.
//   - Stage 3: Check sentinel compatibility via errors.Is.
//
// Behavior highlights:
//   - The helper validates error protocol, not message text.
//
// Inputs:
//   - err: actual error value.
//   - target: expected sentinel or wrapped target.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure if the protocol check fails.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(chain length), Space O(1).
//
// Notes:
//   - This helper replaces string-based error checks.
//
// AI-Hints:
//   - Never replace errors.Is with substring matching in dfs tests.
func mustErrorIs(t *testing.T, err error, target error) {
	t.Helper()

	if err == nil {
		t.Fatalf("expected error matching %v, got nil", target)
	}

	if !errors.Is(err, target) {
		t.Fatalf("expected errors.Is(err, %v)=true, got err=%v", target, err)
	}
}

// mustNilState validates whether value is nil-like or non-nil-like according to wantNil.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Evaluate nil-ness through isNilLike.
//   - Stage 3: Abort if the observed nil-state differs from the expected one.
//
// Behavior highlights:
//   - Reflect-free.
//   - Correctly handles typed nil when the value implements core.Nilable.
//   - Also supports a small explicit set of nilable containers used in dfs tests.
//
// Inputs:
//   - value: tested value.
//   - wantNil: expected nil-state.
//   - op: short failure label.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure if the nil-state does not match expectation.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - This helper intentionally replaces a duplicated mustNil/mustNotNil pair.
//
// AI-Hints:
//   - Prefer Nilable-aware checks over reflection for typed nil detection.
func mustNilState(t *testing.T, value any, wantNil bool, op string) {
	t.Helper()

	gotNil := isNilLike(value)
	if gotNil == wantNil {
		return
	}

	if wantNil {
		t.Fatalf("FAILED [%s]: expected nil-like value; dynamic_type=%T value=%#v", op, value, value)
	}

	if value == nil {
		t.Fatalf("FAILED [%s]: expected non-nil value, got <nil>", op)
	}

	t.Fatalf("FAILED [%s]: expected non-nil value; dynamic_type=%T value=%#v", op, value, value)
}

// isNilLike reports whether value should be treated as nil in tests.
//
// Implementation:
//   - Stage 1: Detect plain nil.
//   - Stage 2: If value implements core.Nilable, delegate to IsNil.
//   - Stage 3: Handle a small explicit set of nilable container types used in dfs tests.
//   - Stage 4: Treat all other values as non-nil-like.
//
// Behavior highlights:
//   - Reflect-free and deterministic.
//   - Uses core.Nilable as the primary typed-nil mechanism.
//
// Inputs:
//   - value: value to inspect.
//
// Returns:
//   - bool: true if value should be treated as nil.
//
// Errors:
//   - N/A.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - This helper is intentionally conservative and explicit.
//   - If a future test introduces a new nilable container, extend the switch deliberately.
//
// AI-Hints:
//   - Reuse core.Nilable instead of duplicating ad-hoc typed-nil logic across tests.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}

	if nilable, ok := value.(core.Nilable); ok && nilable.IsNil() {
		return true
	}

	switch typed := value.(type) {
	case error:
		return typed == nil
	case []string:
		return typed == nil
	case [][]string:
		return typed == nil
	case map[string]bool:
		return typed == nil
	case map[string]int:
		return typed == nil
	case map[string]string:
		return typed == nil
	case *core.Graph:
		return typed == nil
	}

	return false
}

// mustEqualBool fails the test if got != want.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare booleans directly.
//   - Stage 3: Emit either a custom message or a default mismatch message.
//
// Behavior highlights:
//   - Supports optional custom failure context.
//
// Inputs:
//   - got: actual boolean value.
//   - want: expected boolean value.
//   - format/args: optional custom failure message.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Keep boolean assertions explicit.
//
// AI-Hints:
//   - Use boolean assertions for summary flags such as HasCycle.
func mustEqualBool(t *testing.T, got, want bool, format string, args ...any) {
	t.Helper()

	if got == want {
		return
	}

	if format != "" {
		t.Fatalf(format, args...)
	}

	t.Fatalf("bool mismatch: got=%t want=%t", got, want)
}

// mustEqualInt fails the test if got != want.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare integers directly.
//   - Stage 3: Emit either a custom message or a default mismatch message.
//
// Behavior highlights:
//   - Supports optional custom failure context.
//
// Inputs:
//   - got: actual integer value.
//   - want: expected integer value.
//   - format/args: optional custom failure message.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Use for lengths, depths, and positions.
//
// AI-Hints:
//   - Keep integer checks local and explicit in traversal tests.
func mustEqualInt(t *testing.T, got, want int, format string, args ...any) {
	t.Helper()

	if got == want {
		return
	}

	if format != "" {
		t.Fatalf(format, args...)
	}

	t.Fatalf("int mismatch: got=%d want=%d", got, want)
}

// mustEqualString fails the test if got != want.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare strings directly.
//   - Stage 3: Emit either a custom message or a default mismatch message.
//
// Behavior highlights:
//   - Supports optional custom failure context.
//
// Inputs:
//   - got: actual string.
//   - want: expected string.
//   - format/args: optional custom failure message.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(len(string)), Space O(1).
//
// Notes:
//   - Use for exact IDs, parents, or stable signatures.
//
// AI-Hints:
//   - Prefer exact string checks when the contract fixes the value.
func mustEqualString(t *testing.T, got, want string, format string, args ...any) {
	t.Helper()

	if got == want {
		return
	}

	if format != "" {
		t.Fatalf(format, args...)
	}

	t.Fatalf("string mismatch: got=%q want=%q", got, want)
}

// mustEqualSlice fails the test unless got and want match exactly element-by-element.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare lengths.
//   - Stage 3: Compare each element in deterministic order.
//
// Behavior highlights:
//   - This helper checks exact order.
//
// Inputs:
//   - got: actual string slice.
//   - want: expected string slice.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(n), Space O(1).
//
// Notes:
//   - Use only when the public contract guarantees deterministic order.
//
// AI-Hints:
//   - Never weaken deterministic contracts with unordered comparisons.
func mustEqualSlice(t *testing.T, got, want []string) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf(
			"slice length mismatch: got=%d want=%d got=%v want=%v",
			len(got), len(want), got, want,
		)
	}

	for index := range want {
		if got[index] != want[index] {
			t.Fatalf(
				"slice mismatch at index %d: got=%q want=%q got=%v want=%v",
				index, got[index], want[index], got, want,
			)
		}
	}
}

// mustEqualStringSet fails the test unless got and want contain the same string multiset.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Count occurrences in both slices.
//   - Stage 3: Compare the frequency maps exactly.
//
// Behavior highlights:
//   - Order is ignored deliberately.
//
// Inputs:
//   - got: actual string slice.
//   - want: expected string slice.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(n+m), Space O(k).
//
// Notes:
//   - Use only for invariant-based checks.
//
// AI-Hints:
//   - Do not use this helper to mask deterministic-order contracts.
func mustEqualStringSet(t *testing.T, got, want []string) {
	t.Helper()

	gotCounts := make(map[string]int, len(got))
	wantCounts := make(map[string]int, len(want))

	for _, value := range got {
		gotCounts[value]++
	}
	for _, value := range want {
		wantCounts[value]++
	}

	mustEqualIntMap(t, gotCounts, wantCounts)
}

// mustEqualNestedSlice fails the test unless got and want match exactly row-by-row.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare outer lengths.
//   - Stage 3: Compare each inner slice exactly.
//
// Behavior highlights:
//   - Exact outer order and exact inner order are both enforced.
//
// Inputs:
//   - got: actual nested string slices.
//   - want: expected nested string slices.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(total elements), Space O(1).
//
// Notes:
//   - Use only when the contract fixes both outer and inner order.
//
// AI-Hints:
//   - For witness cycles with fixed deterministic ordering, use exact comparison instead of set comparison.
func mustEqualNestedSlice(t *testing.T, got, want [][]string) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf(
			"nested slice length mismatch: got=%d want=%d got=%v want=%v",
			len(got), len(want), got, want,
		)
	}

	for index := range want {
		mustEqualSlice(t, got[index], want[index])
	}
}

// mustEqualIntMap fails the test unless got and want have the same keys and integer values.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare lengths.
//   - Stage 3: Compare expected keys and values.
//   - Stage 4: Reject unexpected extra keys.
//
// Behavior highlights:
//   - Full equality, not partial containment.
//
// Inputs:
//   - got: actual integer map.
//   - want: expected integer map.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic modulo Go map formatting in failure output.
//
// Complexity:
//   - Time O(len(got)+len(want)), Space O(1).
//
// Notes:
//   - Use complete expected maps.
//
// AI-Hints:
//   - Exact depth-map checks are stronger than ad-hoc spot checks.
func mustEqualIntMap(t *testing.T, got, want map[string]int) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("map length mismatch: got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}

	for key, wantValue := range want {
		gotValue, ok := got[key]
		if !ok {
			t.Fatalf("map missing key %q: got=%v want=%v", key, got, want)
		}
		if gotValue != wantValue {
			t.Fatalf(
				"map value mismatch for key %q: got=%d want=%d got=%v want=%v",
				key, gotValue, wantValue, got, want,
			)
		}
	}

	for key := range got {
		if _, ok := want[key]; !ok {
			t.Fatalf("map has unexpected key %q: got=%v want=%v", key, got, want)
		}
	}
}

// mustEqualBoolMap fails the test unless got and want have the same keys and boolean values.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare lengths.
//   - Stage 3: Compare expected keys and values.
//   - Stage 4: Reject unexpected extra keys.
//
// Behavior highlights:
//   - Full equality, not partial containment.
//
// Inputs:
//   - got: actual boolean map.
//   - want: expected boolean map.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic modulo Go map formatting in failure output.
//
// Complexity:
//   - Time O(len(got)+len(want)), Space O(1).
//
// Notes:
//   - Use for exact visited-set expectations.
//
// AI-Hints:
//   - Exact visited-map checks prevent silent weakening of traversal coverage.
func mustEqualBoolMap(t *testing.T, got, want map[string]bool) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("map length mismatch: got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}

	for key, wantValue := range want {
		gotValue, ok := got[key]
		if !ok {
			t.Fatalf("map missing key %q: got=%v want=%v", key, got, want)
		}
		if gotValue != wantValue {
			t.Fatalf(
				"map value mismatch for key %q: got=%t want=%t got=%v want=%v",
				key, gotValue, wantValue, got, want,
			)
		}
	}

	for key := range got {
		if _, ok := want[key]; !ok {
			t.Fatalf("map has unexpected key %q: got=%v want=%v", key, got, want)
		}
	}
}

// mustEqualStringMap fails the test unless got and want have the same keys and string values.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Compare lengths.
//   - Stage 3: Compare expected keys and values.
//   - Stage 4: Reject unexpected extra keys.
//
// Behavior highlights:
//   - Full equality, not partial containment.
//
// Inputs:
//   - got: actual string map.
//   - want: expected string map.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic modulo Go map formatting in failure output.
//
// Complexity:
//   - Time O(len(got)+len(want)), Space O(1).
//
// Notes:
//   - Use for exact DFS parent-map expectations.
//
// AI-Hints:
//   - Exact parent-map checks are appropriate when the DFS-tree shape is deterministic.
func mustEqualStringMap(t *testing.T, got, want map[string]string) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("map length mismatch: got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}

	for key, wantValue := range want {
		gotValue, ok := got[key]
		if !ok {
			t.Fatalf("map missing key %q: got=%v want=%v", key, got, want)
		}
		if gotValue != wantValue {
			t.Fatalf(
				"map value mismatch for key %q: got=%q want=%q got=%v want=%v",
				key, gotValue, wantValue, got, want,
			)
		}
	}

	for key := range got {
		if _, ok := want[key]; !ok {
			t.Fatalf("map has unexpected key %q: got=%v want=%v", key, got, want)
		}
	}
}

// mustHaveNoKey fails the test if key is present in m.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Abort if key exists.
//
// Behavior highlights:
//   - Narrow helper for root-parent absence checks.
//
// Inputs:
//   - m: map to inspect.
//   - key: key expected to be absent.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure if key is present.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Use for contracts such as “DFS-tree roots have no parent entry”.
//
// AI-Hints:
//   - Keep negative-key checks explicit for root semantics.
func mustHaveNoKey[T any](t *testing.T, m map[string]T, key string) {
	t.Helper()

	if _, ok := m[key]; ok {
		t.Fatalf("expected key %q to be absent, got map=%v", key, m)
	}
}

// mustTopoOrderRespectsEdges fails the test unless every dependency u->v is respected.
//
// Implementation:
//   - Stage 1: Build a vertex-to-index position map.
//   - Stage 2: Verify that every source appears before its destination.
//
// Behavior highlights:
//   - Validates the mathematical invariant of topological sorting.
//
// Inputs:
//   - order: topological order under test.
//   - edges: dependency edges represented as {from, to} pairs.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure if any dependency is violated.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(|order| + |edges|), Space O(|order|).
//
// Notes:
//   - Use when multiple valid total orders exist.
//
// AI-Hints:
//   - Prefer exact order checks only when the contract truly fixes one exact order.
func mustTopoOrderRespectsEdges(t *testing.T, order []string, edges [][2]string) {
	t.Helper()

	positions := make(map[string]int, len(order))
	for index, vertexID := range order {
		positions[vertexID] = index
	}

	for _, edge := range edges {
		fromIndex, fromOK := positions[edge[0]]
		toIndex, toOK := positions[edge[1]]

		if !fromOK {
			t.Fatalf("topological order is missing source vertex %q: order=%v", edge[0], order)
		}
		if !toOK {
			t.Fatalf("topological order is missing destination vertex %q: order=%v", edge[1], order)
		}
		if fromIndex >= toIndex {
			t.Fatalf(
				"topological invariant violated for edge %q->%q: order=%v positions=%v",
				edge[0], edge[1], order, positions,
			)
		}
	}
}

// mustCycleResult fails the test unless result matches the exact expected summary and exact cycle order.
//
// Implementation:
//   - Stage 1: Mark the helper frame.
//   - Stage 2: Require a non-nil result.
//   - Stage 3: Check the summary flag exactly.
//   - Stage 4: Check witness cycles exactly.
//
// Behavior highlights:
//   - Exact outer order and exact inner order are both enforced.
//
// Inputs:
//   - result: actual cycle-detection result.
//   - wantHasCycle: expected summary flag.
//   - wantCycles: expected exact witness cycles.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal test failure on mismatch.
//
// Determinism:
//   - Deterministic.
//
// Complexity:
//   - Time O(total cycle elements), Space O(1).
//
// Notes:
//   - Use this helper only when deterministic witness ordering is part of the contract.
//
// AI-Hints:
//   - Exact cycle-result comparison is stronger than unordered comparison when canonical output is sorted.
func mustCycleResult(t *testing.T, result *dfs.CycleDetectionResult, wantHasCycle bool, wantCycles [][]string) {
	t.Helper()

	mustNilState(t, result, false, "cycle result")
	mustEqualBool(t, result.HasCycle, wantHasCycle, "")
	mustEqualNestedSlice(t, result.Cycles, wantCycles)
}

// mustFmt formats a string for test-data construction.
//
// Implementation:
//   - Stage 1: Delegate to fmt.Sprintf.
//
// Behavior highlights:
//   - Thin readability helper only.
//
// Inputs:
//   - format: format string.
//   - args: format arguments.
//
// Returns:
//   - string: formatted result.
//
// Errors:
//   - N/A.
//
// Determinism:
//   - Deterministic for deterministic inputs.
//
// Complexity:
//   - Time depends on fmt formatting cost, Space depends on output size.
//
// Notes:
//   - Keep use limited to test-data assembly.
//
// AI-Hints:
//   - Prefer direct literals when short enough to remain readable.
func mustFmt(t *testing.T, format string, args ...any) string {
	t.Helper()
	return fmt.Sprintf(format, args...)
}

const (
	// coverageUnweightedEdgeWeight is the only admitted weight for these unweighted fixtures.
	coverageUnweightedEdgeWeight = 0

	// coverageMutationMarker is outside the rotation alphabet and all witness fixtures.
	coverageMutationMarker = "<mutated-result>"

	// coverageSpareMarker makes writes beyond the logical input length observable.
	coverageSpareMarker = "<spare-input>"

	// coverageExtraSpareSlot guarantees nonzero spare capacity even for an empty word.
	coverageExtraSpareSlot = 1

	// The fault fixture starts with exactly one valid edge from source to target.
	coverageFaultSource    = "A"
	coverageFaultTarget    = "B"
	coverageFaultEdgeCount = 1

	// These identifiers are deliberately absent from the fault fixture's vertex catalog.
	coverageFaultMissingVertex      = "missing-vertex"
	coverageFaultOtherMissingVertex = "other-missing-vertex"
)

// mustBuildCoverageGraph constructs an exact, validated graph fixture.
// It prevents silent edge rejection from changing the mathematical input of a test.
//
// Implementation:
//   - Stage 1: Construct a graph with the explicitly provided graph capabilities.
//   - Stage 2: Insert every edge in fixture order and fail immediately on rejection.
//   - Stage 3: Check the actual edge count against the requested shape.
//
// Behavior highlights:
//   - Supports repeated edges only when the caller enables the appropriate capability.
//   - No graph-construction or insertion error is ignored.
//
// Inputs:
//   - t: owning test context.
//   - edges: ordered list of endpoint pairs; AddEdge creates the required vertices.
//   - opts: explicit core graph-construction options.
//
// Returns:
//   - *core.Graph: a new, caller-owned graph with the exact requested edge count.
//
// Errors:
//   - Fatal test failure on construction, insertion, or shape mismatch.
//
// Determinism:
//   - Edge insertion order is identical to the input sequence.
//
// Complexity:
//   - Time O(E) expected for graph insertions, Space O(V+E) for graph storage.
//
// Notes:
//   - Add isolated vertices explicitly in the test when they are part of the fixture.
//
// AI-Hints:
//   - Never hide a rejected duplicate or loop by silently reducing the fixture's edge count.
func mustBuildCoverageGraph(t *testing.T, edges [][2]string, opts ...core.GraphOption) *core.Graph {
	// Attribute failures to the calling test instead of the shared fixture builder.
	t.Helper()

	// Validate graph construction before performing any topology mutation.
	graph, err := core.NewGraph(opts...)
	mustNoError(t, err)
	mustNilState(t, graph, false, "coverage graph")

	// Insert each edge exactly once, preserving the deterministic fixture order.
	for index, endpoints := range edges {
		if _, edgeErr := graph.AddEdge(endpoints[0], endpoints[1], coverageUnweightedEdgeWeight); edgeErr != nil {
			t.Fatalf("fixture edge %d (%q -> %q) rejected: %v", index, endpoints[0], endpoints[1], edgeErr)
		}
	}

	// Verify that graph capability handling has not silently changed the input shape.
	mustEqualInt(t, graph.EdgeCount(), len(edges), "fixture edge count: got=%d want=%d", graph.EdgeCount(), len(edges))
	return graph
}

// mustBuildCoverageFaultGraph injects an isolated malformed edge for defensive-path tests.
// It deliberately violates the read-only edge-alias contract only within the owning test.
//
// Implementation:
//   - Stage 1: Build a valid two-vertex graph with exactly one edge.
//   - Stage 2: Obtain its read-only edge alias and register endpoint restoration.
//   - Stage 3: Inject the requested endpoints before any traversal begins.
//   - Stage 4: Verify that the actual neighbor query exposes the injected fault.
//
// Behavior highlights:
//   - The fixture is never shared with another test or goroutine.
//   - Cleanup restores the edge even when the test fails.
//
// Inputs:
//   - t: owning test context; must not share the fixture with concurrent operations.
//   - directed: graph and edge orientation for the original valid fixture.
//   - faultFrom: intentionally substituted source endpoint.
//   - faultTo: intentionally substituted destination endpoint.
//   - extra: explicit graph options for the isolated defensive fixture.
//
// Returns:
//   - *core.Graph: an isolated malformed graph exclusively for defensive fault testing.
//
// Errors:
//   - Fatal test failure if fixture setup or fault verification fails.
//
// Determinism:
//   - Exactly one edge is modified before synchronous traversal; no timing assumptions.
//
// Complexity:
//   - Time O(1), Space O(1) for the bounded fixture.
//
// Notes:
//   - Published core edge endpoints are immutable by contract in normal application code.
//   - No graph mutator may be called while the injected fault is active.
//   - If core changes to copy-on-read, fault verification must fail rather than silently test a healthy graph.
//
// AI-Hints:
//   - Never reproduce this fixture pattern in production code.
//   - Do not use concurrent topology mutation to manufacture a neighbor-read failure.
//   - Treat the expected behavior as a defensive implementation check, not a public malformed-input guarantee.
func mustBuildCoverageFaultGraph(t *testing.T, directed bool, faultFrom, faultTo string, extra ...core.GraphOption) *core.Graph {
	// The owning test receives any setup failure directly.
	t.Helper()

	// Establish a valid graph before injecting a controlled invariant violation.
	options := append([]core.GraphOption{core.WithDirected(directed)}, extra...)
	graph := mustBuildCoverageGraph(t, [][2]string{{coverageFaultSource, coverageFaultTarget}}, options...)

	// Retrieve the only edge through the real core adjacency API.
	neighbors, err := graph.Neighbors(coverageFaultSource)
	mustNoError(t, err)
	mustEqualInt(t, len(neighbors), coverageFaultEdgeCount, "fault fixture must contain exactly one neighbor edge")
	edge := neighbors[0]
	mustNilState(t, edge, false, "fault fixture edge")
	mustEqualString(t, edge.From, coverageFaultSource, "original edge source")
	mustEqualString(t, edge.To, coverageFaultTarget, "original edge destination")

	// Restore the real catalog record regardless of later assertion failures.
	originalFrom, originalTo := edge.From, edge.To
	t.Cleanup(func() {
		edge.From, edge.To = originalFrom, originalTo
	})

	// Fault injection is intentionally outside traversal and outside normal graph usage.
	edge.From, edge.To = faultFrom, faultTo

	// Confirm that the injected endpoints are observable through core.Neighbors.
	// A future copy-on-read implementation must not silently invalidate this test fixture.
	observed, err := graph.Neighbors(coverageFaultSource)
	mustNoError(t, err)
	mustEqualInt(t, len(observed), coverageFaultEdgeCount, "injected edge must remain observable in adjacency")
	mustNilState(t, observed[0], false, "observed fault edge")
	mustEqualString(t, observed[0].From, faultFrom, "fault source was not injected into the observed graph")
	mustEqualString(t, observed[0].To, faultTo, "fault destination was not injected into the observed graph")

	return graph
}

// coverageRotationOracle enumerates every permitted rotation of a string sequence.
// It is an intentionally independent quadratic reference for the linear Booth kernel.
//
// Implementation:
//   - Stage 1: Return an empty result for the empty sequence and copy a nonempty baseline.
//   - Stage 2: Enumerate every start position and compare its forward rotation.
//   - Stage 3: If allowed, enumerate the corresponding reverse rotations.
//   - Stage 4: Publish the smallest candidate in independent storage.
//
// Behavior highlights:
//   - Uses standard-library sequence comparison rather than the production comparator.
//   - Does not use failure links, doubling, or any production cycle helper.
//
// Inputs:
//   - values: read-only sequence of bounded test tokens.
//   - allowReverse: whether reversal belongs to the mathematical equivalence class.
//
// Returns:
//   - []string: lexicographically minimal permitted rotation.
//
// Errors:
//   - None for the bounded test domain.
//
// Determinism:
//   - All candidate positions are enumerated in increasing index order.
//
// Complexity:
//   - Time O(n^2) string comparisons, Space O(n), where n is sequence length.
//
// Notes:
//   - This reference is deliberately slow but simple; it is never used in production.
//   - Modulo arithmetic is applied only after excluding the empty input.
//
// AI-Hints:
//   - Do not replace this independent oracle with the algorithm being tested.
func coverageRotationOracle(values []string, allowReverse bool) []string {
	// Avoid modulo by zero and preserve the empty-domain result.
	length := len(values)
	if length == 0 {
		return nil
	}

	// Keep independent buffers for the current minimum and each candidate rotation.
	best := append([]string(nil), values...)
	candidate := make([]string, length)

	// Every rotation is determined by the source index of its first element.
	for start := range values {
		// Enumerate the forward orientation without using the production rotation routine.
		for offset := range candidate {
			candidate[offset] = values[(start+offset)%length]
		}
		if slices.Compare(candidate, best) < 0 {
			copy(best, candidate)
		}

		// Reversal is a distinct equivalence operation, not an unconditional optimization.
		if allowReverse {
			for offset := range candidate {
				// Adding length keeps the modulo operand nonnegative for every bounded offset.
				candidate[offset] = values[(start+length-offset)%length]
			}
			if slices.Compare(candidate, best) < 0 {
				copy(best, candidate)
			}
		}
	}

	return best
}

// mustMatchCoverageRotation compares a rotation kernel with an independent reference.
// It also detects writes into the complete input backing array and result-to-input aliasing.
//
// Implementation:
//   - Stage 1: Compute an independent expected sequence and prepare marked spare capacity.
//   - Stage 2: Invoke the supplied kernel on a limited-length view of the backing array.
//   - Stage 3: Compare the complete result and the entire unchanged backing array.
//   - Stage 4: Mutate every returned element and recheck the complete input storage.
//
// Behavior highlights:
//   - Detects hidden append-based writes even when the logical input remains unchanged.
//   - Detects aliasing at any returned index, not only the first one.
//
// Inputs:
//   - t: owning test context.
//   - label: diagnostic identity of the tested mathematical policy.
//   - values: read-only finite-domain word.
//   - allowReverse: equivalence policy for the independent reference.
//   - rotate: actual kernel under test, exposed through dfs.
//
// Returns:
//   - None.
//
// Errors:
//   - Fatal test failure on incorrect sequence or ownership violation.
//
// Determinism:
//   - Fixed input, spare markers, expected sequence, and result mutation marker.
//
// Complexity:
//   - Time O(n^2) including the independent oracle; Space O(n).
//
// Notes:
//   - Empty and nil results compare equally for this sequence-only mathematical contract.
//
// AI-Hints:
//   - Preserve the complete backing array, including capacity outside len(input).
//   - Never allow the tested kernel to determine its own expected result.
func mustMatchCoverageRotation(t *testing.T, label string, values []string, allowReverse bool, rotate func([]string) []string) {
	// Attribute all failures to the finite-domain test invocation.
	t.Helper()

	// Compute the expected answer before the tested kernel can touch its input.
	want := coverageRotationOracle(values, allowReverse)

	// Allocate spare capacity sufficient for an unsafe append(input, input...) to overwrite markers.
	storage := make([]string, len(values)*2+coverageExtraSpareSlot)
	copy(storage, values)
	for index := len(values); index < len(storage); index++ {
		storage[index] = coverageSpareMarker
	}
	before := append([]string(nil), storage...)

	// Limit the logical input while retaining its entire observable backing capacity.
	input := storage[:len(values)]
	got := rotate(input)

	// Verify the mathematical result and preserve the original input in failure diagnostics.
	if !slices.Equal(got, want) {
		t.Fatalf("%s rotation(%q): got=%q want=%q", label, values, got, want)
	}
	if !slices.Equal(storage, before) {
		t.Fatalf("%s rotation(%q) modified input backing: got=%q want=%q", label, values, storage, before)
	}

	// Every output element must be safe for caller mutation without affecting the source storage.
	for index := range got {
		got[index] = coverageMutationMarker
	}
	if !slices.Equal(storage, before) {
		t.Fatalf("%s rotation(%q) shares writable input backing: got=%q want=%q", label, values, storage, before)
	}
}

// mixedFixtureEdge describes one distinct edge in an independent test fixture.
// Repeated endpoint pairs remain separate edges, regardless of direction.
type mixedFixtureEdge struct {
	from, to string // Original vertex endpoints.
	directed bool   // True for a forward-only relation.
}

// mustBuildMixedCycleGraph builds the exact topology supplied by a cycle regression.
// It preserves edge multiplicity, including directed/undirected parallels and loops.
//
// Implementation:
//   - Stage 1: Construct a mixed-enabled graph with explicit default orientation.
//   - Stage 2: Insert the catalog, including isolated vertices, and all fixture edges.
//   - Stage 3: Verify the final topology counts before any algorithm is invoked.
//
// Behavior highlights:
//   - All construction failures are fatal; no rejected edge is silently ignored.
//
// Inputs:
//   - t: owning test; vertices and edges: immutable fixture values; directed: default policy.
//
// Returns:
//   - *core.Graph: isolated graph with the requested exact topology.
//
// Errors:
//   - Fatal on a constructor, insertion, or shape failure.
//
// Determinism:
//   - Explicit zero-padded edge IDs preserve the declared fixture order.
//
// Complexity:
//   - Time O(V+E) expected, Space O(V+E), excluding ID formatting costs.
//
// Notes:
//   - Graph-level default is intentionally independent of per-edge direction.
//
// AI-Hints:
//   - Do not use this fixture as the mathematical oracle; use the independent edge list.
func mustBuildMixedCycleGraph(t *testing.T, vertices []string, edges []mixedFixtureEdge, directed bool) *core.Graph {
	t.Helper()
	graph, err := core.NewGraph(core.WithDirected(directed), core.WithMixedEdges(), core.WithMultiEdges(), core.WithLoops())
	mustNoError(t, err)
	for _, vertex := range vertices {
		mustNoError(t, graph.AddVertex(vertex))
	}
	for i, edge := range edges {
		_, err := graph.AddEdge(edge.from, edge.to, coverageUnweightedEdgeWeight,
			core.WithEdgeDirected(edge.directed), core.WithID(fmt.Sprintf("fixture-%04d", i)))
		if err != nil {
			t.Fatalf("fixture edge %d (%q -> %q, directed=%t): %v", i, edge.from, edge.to, edge.directed, err)
		}
	}
	mustEqualInt(t, graph.VertexCount(), len(vertices), "mixed fixture vertex count")
	mustEqualInt(t, graph.EdgeCount(), len(edges), "mixed fixture edge count")
	return graph
}

// fixtureNeighbor implements the mathematical edge relation independently of dfs.
// It is used only by finite-domain exhaustive tests over explicit edge values.
//
// Implementation:
//   - Stage 1: Match the forward endpoint; allow the opposite endpoint only for undirected edges.
//
// Behavior highlights:
//   - No production neighbor helper is called.
//
// Inputs:
//   - edge: immutable fixture edge; vertex: current path endpoint.
//
// Returns:
//   - string, bool: reachable endpoint and relation validity.
//
// Errors:
//   - None.
//
// Determinism:
//   - Pure endpoint comparison.
//
// Complexity:
//   - Time O(1), Space O(1), excluding ID comparison bytes.
//
// Notes:
//   - Edge occurrence identity is tracked by the caller, not by endpoint pairs.
//
// AI-Hints:
//   - Never replace the independent oracle's relation with the production implementation.
func fixtureNeighbor(edge mixedFixtureEdge, vertex string) (string, bool) {
	if edge.from == vertex {
		return edge.to, true
	}
	if !edge.directed && edge.to == vertex {
		return edge.from, true
	}
	return "", false
}

// fixtureHasCycle enumerates simple edge-distinct closed paths independently of DFS coloring.
// Its exponential worst case is intentional and restricted to tiny test graphs.
//
// Implementation:
//   - Stage 1: Start a fresh path at every fixture vertex.
//   - Stage 2: Enumerate unused traversable edge occurrences without revisiting interior vertices.
//   - Stage 3: Return true only when a distinct unused edge closes the path.
//
// Behavior highlights:
//   - An undirected edge cannot be used twice; parallel edge occurrences are independent.
//
// Inputs:
//   - vertices, edges: small immutable explicit fixtures.
//
// Returns:
//   - bool: exact existence of a simple edge-distinct cycle in the bounded fixture.
//
// Errors:
//   - None.
//
// Determinism:
//   - Exhaustive search follows fixture order; the boolean is order-independent.
//
// Complexity:
//   - Exponential worst-case time; O(V+E) temporary recursion and membership storage.
//
// Notes:
//   - This intentionally does not contract components or use three-color DFS.
//
// AI-Hints:
//   - Do not use this oracle for performance benchmarks or production traversal.
func fixtureHasCycle(vertices []string, edges []mixedFixtureEdge) bool {
	usedEdges := make([]bool, len(edges))
	visited := make(map[string]bool, len(vertices))
	var search func(string, string) bool
	search = func(start, current string) bool {
		for i, edge := range edges {
			if usedEdges[i] {
				continue
			}
			next, ok := fixtureNeighbor(edge, current)
			if !ok {
				continue
			}
			// A return to the start is valid only through an unused edge occurrence.
			if next == start {
				return true
			}
			if visited[next] {
				continue
			}
			usedEdges[i], visited[next] = true, true
			if search(start, next) {
				return true
			}
			// Restore the branch state before exploring another path.
			usedEdges[i], visited[next] = false, false
		}
		return false
	}
	for _, start := range vertices {
		visited[start] = true
		if search(start, start) {
			return true
		}
		delete(visited, start)
	}
	return false
}

// fixtureWitnessRealizable checks whether a closed vertex witness admits distinct actual edges.
// This is stronger than checking HasEdge for each adjacent pair, which would accept false U-V-U loops.
//
// Implementation:
//   - Stage 1: Match each consecutive witness step against an unused fixture edge.
//   - Stage 2: Backtrack when the remaining steps cannot use distinct edges.
//
// Behavior highlights:
//   - Enforces direction and physical edge occurrence identity independently.
//
// Inputs:
//   - witness: already shape-validated closed vertex sequence; edges: explicit fixture edges.
//
// Returns:
//   - bool: whether a complete injective step-to-edge assignment exists.
//
// Errors:
//   - None.
//
// Determinism:
//   - Enumeration follows fixture edge order.
//
// Complexity:
//   - Exponential worst-case time on arbitrary input; O(E+L) bounded test memory.
//
// Notes:
//   - Only small deterministic fixtures are passed to this oracle.
//
// AI-Hints:
//   - Do not treat an undirected edge and its reverse incidence as different physical edges.
func fixtureWitnessRealizable(witness []string, edges []mixedFixtureEdge) bool {
	used := make([]bool, len(edges))
	var match func(int) bool
	match = func(step int) bool {
		if step == len(witness)-1 {
			return true
		}
		for i, edge := range edges {
			if used[i] {
				continue
			}
			neighbor, ok := fixtureNeighbor(edge, witness[step])
			if !ok || neighbor != witness[step+1] {
				continue
			}
			used[i] = true
			if match(step + 1) {
				return true
			}
			used[i] = false
		}
		return false
	}
	return match(0)
}

// mustValidateMixedWitnesses checks soundness, cyclicity, ordering, and uniqueness independently.
// It compares the boolean against exhaustive edge-distinct search and checks each witness itself.
//
// Implementation:
//   - Stage 1: Verify exact cyclicity and nil/empty publication against the independent oracle.
//   - Stage 2: Check closure, simple interior vertices, rotation, and actual distinct edges.
//   - Stage 3: Check strict sequence order, which also rejects duplicate published witnesses.
//
// Behavior highlights:
//   - Does not require exhaustive witness enumeration or production-specific witness choices.
//
// Inputs:
//   - t: owning test; result: public artifact; vertices and edges: original fixture.
//
// Returns:
//   - N/A.
//
// Errors:
//   - Fatal on an invalid summary, witness, or deterministic ordering.
//
// Determinism:
//   - Uses standard-library element-wise sequence comparison.
//
// Complexity:
//   - Bounded by the intentionally exponential independent oracle and witness checks.
//
// Notes:
//   - Reversal permission is verified by explicit policy fixtures, not inferred from vertex-only output.
//
// AI-Hints:
//   - Never compare witness identities with comma-joined strings.
func mustValidateMixedWitnesses(t *testing.T, result *dfs.CycleDetectionResult, vertices []string, edges []mixedFixtureEdge) {
	t.Helper()
	mustNilState(t, result, false, "mixed cycle result")
	want := fixtureHasCycle(vertices, edges)
	if result.HasCycle != want || (len(result.Cycles) != 0) != want {
		t.Fatalf("mixed cyclicity mismatch: got=%v witnesses=%q want=%v edges=%+v", result.HasCycle, result.Cycles, want, edges)
	}
	if !want {
		mustNilState(t, result.Cycles, true, "acyclic result has nil witnesses")
	}
	for i, witness := range result.Cycles {
		if len(witness) < 2 || witness[0] != witness[len(witness)-1] {
			t.Fatalf("invalid closed witness %q, edges=%+v", witness, edges)
		}
		open := witness[:len(witness)-1]
		seen := make(map[string]bool, len(open))
		for _, vertex := range open {
			if seen[vertex] {
				t.Fatalf("repeated interior vertex in %q", witness)
			}
			seen[vertex] = true
		}
		if !fixtureWitnessRealizable(witness, edges) {
			t.Fatalf("witness %q has no directed edge-distinct realization, edges=%+v", witness, edges)
		}
		mustEqualSlice(t, open, coverageRotationOracle(open, false))
		if i > 0 && slices.Compare(result.Cycles[i-1], witness) >= 0 {
			t.Fatalf("witness order is not strictly increasing: %q then %q", result.Cycles[i-1], witness)
		}
	}
}

// cycleCheckpointContext cancels a real context at a deterministic Err checkpoint.
// It is local to a synchronous test and never uses timers or background goroutines.
type cycleCheckpointContext struct {
	context.Context
	cancel    context.CancelFunc // Closes the underlying context at the selected checkpoint.
	remaining int                // Number of Err checks left before cancellation.
}

// Err observes a selected cooperative checkpoint and then reports the real context error.
// It changes only test-owned state; the underlying context supplies Done and cancellation identity.
//
// Implementation:
//   - Stage 1: Consume one remaining checkpoint until it reaches zero.
//   - Stage 2: Cancel the underlying context and delegate to its Err method.
//
// Behavior highlights:
//   - Once canceled, Err remains canceled.
//
// Inputs:
//   - receiver: local synchronous test context with a positive initial budget.
//
// Returns:
//   - error: underlying context error, or nil before the checkpoint.
//
// Errors:
//   - context.Canceled at and after the selected checkpoint.
//
// Determinism:
//   - Logical checkpoint count, not wall-clock time.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - Not a general-purpose concurrent context implementation.
//
// AI-Hints:
//   - Use only to test cooperative cancellation without racing graph mutation.
func (c *cycleCheckpointContext) Err() error {
	if c.remaining > 0 {
		c.remaining--
		if c.remaining == 0 {
			c.cancel()
		}
	}
	return c.Context.Err()
}
