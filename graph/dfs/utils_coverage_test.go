// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs_test exercises DFS mathematics through the public and test-build APIs.
// This file protects endpoint semantics, ordering, minimal rotation, and ownership.
package dfs_test

import (
	"testing"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// AI-HINTS (file):
//   - Test every edge relation, including invalid endpoint and nil-edge rejection.
//   - Compare lexicographic order as sequences, never as delimiter-joined strings.
//   - An independent exhaustive oracle must not reuse the production rotation kernel.
//   - Check the complete backing array, including spare capacity, for aliasing regressions.

const (
	// coverageIndexAbsent is the negative first-match result required by the search helper.
	coverageIndexAbsent = -1

	// coverageLexLess, coverageLexEqual, and coverageLexGreater define exact trichotomy.
	coverageLexLess    = -1
	coverageLexEqual   = 0
	coverageLexGreater = 1

	// coverageRotationMaxLength bounds exhaustive enumeration to 3280 words over three symbols.
	coverageRotationMaxLength = 7

	// coverageRotationAlphabetSize defines the finite, ordered alphabet used by the oracle.
	coverageRotationAlphabetSize = 3
)

// TestNeighborFromEdge_RelationMatrix protects the canonical endpoint interpretation.
// Edge direction, endpoint incidence, self-loops, and nil values are independent cases.
//
// Implementation:
//   - Stage 1: Prepare immutable edge records for each relation category.
//   - Stage 2: Resolve the neighbor through the test-build bridge.
//   - Stage 3: Verify both the endpoint and validity flag exactly.
//
// Behavior highlights:
//   - Directed incoming and nonincident undirected edges are rejected.
//   - A self-loop is a valid relation; graph policy is evaluated by the caller.
//
// Inputs:
//   - t: test context; fixed edge records and candidate endpoints.
//
// Returns:
//   - None.
//
// Errors:
//   - None; the helper represents invalid relations with false.
//
// Determinism:
//   - Every case is independent of graph enumeration and runtime timing.
//
// Complexity:
//   - Time O(K), Space O(1) per case, K = number of relation cases.
//
// Notes:
//   - Standalone edge records intentionally do not require a graph builder.
//
// AI-Hints:
//   - Do not infer neighbor identity from To without checking incidence and direction.
func TestNeighborFromEdge_RelationMatrix(t *testing.T) {
	// Use independent read-only edge records so graph capabilities cannot mask helper behavior.
	directed := &core.Edge{From: "A", To: "B", Directed: true}
	undirected := &core.Edge{From: "A", To: "B", Directed: false}
	directedLoop := &core.Edge{From: "A", To: "A", Directed: true}
	undirectedLoop := &core.Edge{From: "A", To: "A", Directed: false}

	// Each expected pair specifies the complete return contract, including rejected IDs.
	cases := []struct {
		name     string
		edge     *core.Edge
		current  string
		neighbor string
		valid    bool
	}{
		{"nil_edge", nil, "A", "", false},
		{"directed_outgoing", directed, "A", "B", true},
		{"directed_incoming", directed, "B", "", false},
		{"directed_nonincident", directed, "X", "", false},
		{"undirected_from", undirected, "A", "B", true},
		{"undirected_to", undirected, "B", "A", true},
		{"undirected_nonincident", undirected, "X", "", false},
		{"directed_loop", directedLoop, "A", "A", true},
		{"undirected_loop", undirectedLoop, "A", "A", true},
		{"nonincident_loop", undirectedLoop, "B", "", false},
	}

	// A true flag with the wrong endpoint is just as incorrect as a false rejection.
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			neighbor, valid := dfs.NeighborFromEdgeForTest(tc.edge, tc.current)
			mustEqualString(t, neighbor, tc.neighbor, "resolved neighbor: got=%q want=%q", neighbor, tc.neighbor)
			mustEqualBool(t, valid, tc.valid, "relation validity: got=%t want=%t", valid, tc.valid)
		})
	}
}

// TestIndexOfString_FirstMatchAndAbsence protects positional membership semantics.
// The detector must distinguish a missing vertex from a vertex at the start of its path.
//
// Implementation:
//   - Stage 1: Prepare nil, empty, duplicate, present, and missing sequences.
//   - Stage 2: Execute the canonical search through the test-build bridge.
//   - Stage 3: Compare exact indices and preserve the input sequence.
//
// Behavior highlights:
//   - The first duplicate occurrence wins; absence never resolves to index zero.
//
// Inputs:
//   - t: test context; fixed sequences and targets.
//
// Returns:
//   - None.
//
// Errors:
//   - None; absence is expressed as a negative index.
//
// Determinism:
//   - Scans in input order.
//
// Complexity:
//   - Time O(n), Space O(n) in the test for the ownership snapshot per case.
//
// Notes:
//   - An empty string is a valid search token even though graph vertex IDs cannot be empty.
//
// AI-Hints:
//   - Never conflate membership failure with the zero-value integer index.
func TestIndexOfString_FirstMatchAndAbsence(t *testing.T) {
	// Separate search semantics from graph-specific vertex-ID validation.
	cases := []struct {
		name   string
		values []string
		target string
		want   int
	}{
		{"nil", nil, "A", coverageIndexAbsent},
		{"empty", []string{}, "A", coverageIndexAbsent},
		{"absent", []string{"A", "B", "C"}, "X", coverageIndexAbsent},
		{"first", []string{"A", "B", "C"}, "A", 0},
		{"middle", []string{"A", "B", "C"}, "B", 1},
		{"last", []string{"A", "B", "C"}, "C", 2},
		{"repeated", []string{"A", "B", "C", "B"}, "B", 1},
		{"empty_token", []string{"A", "", "B"}, "", 1},
	}

	// Keep an independent snapshot to detect an accidental in-place search optimization.
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			original := append([]string(nil), tc.values...)
			got := dfs.IndexOfStringForTest(tc.values, tc.target)
			mustEqualInt(t, got, tc.want, "index of %q: got=%d want=%d", tc.target, got, tc.want)
			mustEqualSlice(t, tc.values, original)
		})
	}
}

// TestCompareStringSlicesLex_TrichotomyAndPrefixLaw verifies sequence ordering.
// It distinguishes unequal strings, equal sequences, and strict prefix relationships.
//
// Implementation:
//   - Stage 1: Define comparison cases with independently determined signs.
//   - Stage 2: Compare each ordered pair and its reversed argument order.
//   - Stage 3: Verify exact trichotomy and antisymmetry.
//
// Behavior highlights:
//   - Length is relevant only after all shared-prefix elements compare equal.
//   - Delimiter-containing tokens are compared as strings, not serialized cycles.
//
// Inputs:
//   - t: test context; fixed string sequences.
//
// Returns:
//   - None.
//
// Errors:
//   - None.
//
// Determinism:
//   - Native string lexicographic ordering followed by proper-prefix ordering.
//
// Complexity:
//   - Time O(min(n,m)) string comparisons per direction; Space O(n+m) for snapshots.
//
// Notes:
//   - Nil and empty sequences have equal ordering semantics.
//
// AI-Hints:
//   - Compare entire sequences, not their first token or a comma-joined representation.
func TestCompareStringSlicesLex_TrichotomyAndPrefixLaw(t *testing.T) {
	// Specify the exact sign rather than merely testing less-than behavior.
	cases := []struct {
		name        string
		left, right []string
		want        int
	}{
		{"nil_equal", nil, nil, coverageLexEqual},
		{"nil_empty_equal", nil, []string{}, coverageLexEqual},
		{"empty_less", []string{}, []string{"A"}, coverageLexLess},
		{"equal", []string{"A", "B"}, []string{"A", "B"}, coverageLexEqual},
		{"first_less", []string{"A", "Z"}, []string{"B", "A"}, coverageLexLess},
		{"first_greater", []string{"Z"}, []string{"A", "B"}, coverageLexGreater},
		{"later_less", []string{"A", "B", "Z"}, []string{"A", "C"}, coverageLexLess},
		{"later_greater", []string{"A", "D"}, []string{"A", "C", "Z"}, coverageLexGreater},
		{"left_prefix", []string{"A", "B"}, []string{"A", "B", "C"}, coverageLexLess},
		{"right_prefix", []string{"A", "B", "C"}, []string{"A", "B"}, coverageLexGreater},
		{"token_prefix", []string{"a"}, []string{"aa"}, coverageLexLess},
		{"delimiter_is_token_data", []string{"A", "B,C"}, []string{"A", "B", "C"}, coverageLexGreater},
	}

	// Verify both directions and the read-only input contract for every pair.
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			leftBefore := append([]string(nil), tc.left...)
			rightBefore := append([]string(nil), tc.right...)

			got := dfs.CompareStringSlicesLexForTest(tc.left, tc.right)
			mustEqualInt(t, got, tc.want, "lexical sign: got=%d want=%d", got, tc.want)
			reverse := dfs.CompareStringSlicesLexForTest(tc.right, tc.left)
			mustEqualInt(t, reverse, -tc.want, "antisymmetry: got=%d want=%d", reverse, -tc.want)

			mustEqualSlice(t, tc.left, leftBefore)
			mustEqualSlice(t, tc.right, rightBefore)
		})
	}
}

// TestCanonicalCycle_ExplicitOrientationPolicy verifies the directed/undirected distinction.
// Rotation preserves cyclic orientation; reversal is legal only under explicit symmetry.
//
// Implementation:
//   - Stage 1: Define known forward and reverse canonical representatives.
//   - Stage 2: Execute canonicalization with both policy values.
//   - Stage 3: Compare exact open sequences and verify input preservation.
//
// Behavior highlights:
//   - A lexicographically smaller reverse cannot override a directed cycle.
//   - Equal forward/reverse representatives remain valid and stable.
//
// Inputs:
//   - t: test context; explicitly selected open cycle sequences.
//
// Returns:
//   - None.
//
// Errors:
//   - None.
//
// Determinism:
//   - The expected representatives are fixed independently of the kernel.
//
// Complexity:
//   - Time O(n) for canonicalization plus O(n) for fixture snapshots; Space O(n).
//
// Notes:
//   - Closing the witness is the detector's responsibility, not this helper's.
//
// AI-Hints:
//   - Never normalize both orientations unconditionally for directed cycles.
func TestCanonicalCycle_ExplicitOrientationPolicy(t *testing.T) {
	// Each row distinguishes forward rotation from reversal equivalence explicitly.
	cases := []struct {
		name      string
		input     []string
		forward   []string
		symmetric []string
	}{
		{"nil", nil, nil, nil},
		{"empty", []string{}, nil, nil},
		{"singleton", []string{"A"}, []string{"A"}, []string{"A"}},
		{"two_vertices", []string{"B", "A"}, []string{"A", "B"}, []string{"A", "B"}},
		{"forward_wins", []string{"C", "A", "B"}, []string{"A", "B", "C"}, []string{"A", "B", "C"}},
		{"reverse_wins_only_when_allowed", []string{"C", "B", "A"}, []string{"A", "C", "B"}, []string{"A", "B", "C"}},
		{"periodic", []string{"B", "A", "B", "A"}, []string{"A", "B", "A", "B"}, []string{"A", "B", "A", "B"}},
		{"shared_prefix", []string{"a", "aa", "a"}, []string{"a", "a", "aa"}, []string{"a", "a", "aa"}},
	}

	// A reversal-policy regression must fail even if the returned sequence is still a valid rotation.
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			original := append([]string(nil), tc.input...)
			mustEqualSlice(t, dfs.CanonicalCycleForTest(tc.input, false), tc.forward)
			mustEqualSlice(t, dfs.CanonicalCycleForTest(tc.input, true), tc.symmetric)
			mustEqualSlice(t, tc.input, original)
		})
	}
}

// TestMinimalRotation_ExhaustiveOracleAndBackingOwnership verifies the full finite domain.
// Repeated symbols and shared prefixes exercise Booth failure links that unique-ID cycles rarely reach.
//
// Implementation:
//   - Stage 1: Enumerate every word of length zero through coverageRotationMaxLength.
//   - Stage 2: Derive expected rotations by independent quadratic enumeration.
//   - Stage 3: Compare minimal and canonical rotations and verify full backing ownership.
//
// Behavior highlights:
//   - All-equal, periodic, repeated-prefix, and late-minimum cases are included.
//   - The result may not overwrite spare input capacity or share writable slice storage.
//
// Inputs:
//   - t: test context; finite alphabet with lexical prefix relationships.
//
// Returns:
//   - None.
//
// Errors:
//   - None; any incorrect result or input mutation is a test failure.
//
// Determinism:
//   - Exhaustive base-three enumeration; no random seed or timing dependence.
//
// Complexity:
//   - Time O(sum(A^n * n^2)), Space O(n) per invocation, A = alphabet size.
//   - The quadratic reference is test-only and intentionally independent of Booth's algorithm.
//
// Notes:
//   - Three policy checks per word cover rotation, directed normalization, and symmetric normalization.
//
// AI-Hints:
//   - Do not replace the independent oracle with a call to a production helper.
//   - A first-element-only aliasing check does not protect the full backing array.
func TestMinimalRotation_ExhaustiveOracleAndBackingOwnership(t *testing.T) {
	// The alphabet includes a string-prefix pair as well as a distinct larger token.
	alphabet := [coverageRotationAlphabetSize]string{"a", "aa", "b"}

	// Count each finite word length independently, including the empty sequence.
	wordCount := 1
	for length := 0; length <= coverageRotationMaxLength; length++ {
		t.Run(mustFmt(t, "length_%d", length), func(t *testing.T) {
			// Decode every ordinal into an exact base-A word of the current length.
			for ordinal := 0; ordinal < wordCount; ordinal++ {
				word := make([]string, length)
				code := ordinal
				for index := len(word) - 1; index >= 0; index-- {
					word[index] = alphabet[code%len(alphabet)]
					code /= len(alphabet)
				}

				// Reuse the existing production bridge for minimal rotation; no duplicate export is needed.
				mustMatchCoverageRotation(t, "minimal", word, false, dfs.TestOnlyMinimalRotation)

				// Verify the same mathematical sequence under both explicit canonicalization policies.
				mustMatchCoverageRotation(t, "directed", word, false, func(values []string) []string {
					return dfs.CanonicalCycleForTest(values, false)
				})
				mustMatchCoverageRotation(t, "symmetric", word, true, func(values []string) []string {
					return dfs.CanonicalCycleForTest(values, true)
				})
			}
		})

		// The next length has one additional independent alphabet position.
		wordCount *= len(alphabet)
	}
}
