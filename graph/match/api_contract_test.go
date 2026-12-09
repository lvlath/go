// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package match_test checks public failure publication and the original greedy kernel.
// Numeric engine refusal is distinguished from mathematical infeasibility.
package match_test

import (
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/graph/match"
)

// TestBlossomPublicationRejectsMismatchedLocalDimensions checks safe mapping before indexing.
// A reciprocal relation of the wrong size is not a valid result for the local problem.
// Implementation:
//   - Stage 1: Build a valid four-vertex local problem with nonidentity original IDs.
//   - Stage 2: Exercise short, long, malformed and mismatched-map mate relations.
//   - Stage 3: Verify refusal, then publish a known valid relation and check its exact mapping.
//
// Behavior highlights:
//   - No malformed relation is allowed to index outside the original vertex map.
//
// Inputs:
//   - t: owning external test; all slices are independent of engine state.
//
// Returns:
//   - No value; checks nil error results and exact successful original-index pairs.
//
// Errors:
//   - ErrInvalidMatching for malformed dimensions, reciprocity or original coverage.
//
// Determinism:
//   - Fixed relation and mapping; no solver, random input or tolerance is needed.
//
// Complexity:
//   - Constant-size tests; publication is O(k log k) with O(k) storage.
//
// Notes:
//   - The actual engine exports correctly sized mates. These tests protect the
//     independent publication boundary against internal invariant violations.
//
// AI-Hints:
//   - A valid two-vertex mate relation is still invalid for a four-vertex problem.
func TestBlossomPublicationRejectsMismatchedLocalDimensions(t *testing.T) {
	vertices := []int{7, 2, 5, 0} // Original IDs are deliberately not local positions or sorted.
	// The two selected physical pairs form the unique minimum of this local matrix.
	const firstWeight = 10.0000000001
	const secondWeight = 7.0
	weights := []float64{
		0, 50, firstWeight, 50,
		50, 0, 50, secondWeight,
		firstWeight, 50, 0, 50,
		50, secondWeight, 50, 0,
	}
	problem := match.NewMatchingProblemForTest(len(vertices), vertices, weights)
	validMates := []int{2, 3, 0, 1}
	for _, tc := range []struct {
		name    string
		problem match.MatchingProblemForTest
		mates   []int
	}{
		{"short-reciprocal", problem, []int{1, 0}},
		{"long-reciprocal", problem, []int{1, 0, 3, 2, 5, 4}},
		{"short-original-map", match.NewMatchingProblemForTest(4, vertices[:2], weights), validMates},
		{"nonreciprocal", problem, []int{1, 2, 3, 0}},
		{"foreign-local-index", problem, []int{4, 3, 0, 1}},
		{"duplicate-original-map", match.NewMatchingProblemForTest(4, []int{7, 2, 7, 0}, weights), validMates},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := slices.Clone(tc.mates)
			result, err := match.PublishBlossomMatchingForTest(tc.problem, tc.mates, vertices, 17)
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if result != nil || !slices.Equal(tc.mates, before) {
				t.Fatalf("malformed relation published result=%+v or changed mates=%v", result, tc.mates)
			}
		})
	}
	const rawCost = firstWeight + secondWeight // Retain the real selected-edge sum without display rounding.
	result, err := match.PublishBlossomMatchingForTest(problem, validMates, vertices, rawCost)
	requireInvariantOK(t, err)
	if result == nil || result.Algorithm != match.Blossom || !result.Optimal || result.Cost != rawCost {
		t.Fatalf("valid publication=%+v", result)
	}
	mustPairsEqual(t, result.Pairs, []match.Pair{{U: 0, V: 2}, {U: 5, V: 7}})
	result.Pairs[0].U = 99 // The published original pairs do not alias the mate relation or original map.
	if !slices.Equal(vertices, []int{7, 2, 5, 0}) || !slices.Equal(validMates, []int{2, 3, 0, 1}) {
		t.Fatal("result mutation changed publication inputs")
	}
}

// TestMatchingPublicationRefusesMalformedPairsAndCost checks the shared result gate.
// A complete pair set is necessary but insufficient when the cost is not finite and nonnegative.
// Implementation:
//   - Stage 1-3: Submit malformed pair sets and nonfinite objectives to the shared publication gate, then check valid canonical output.
//
// Behavior highlights:
//   - Structural rejection precedes numeric rejection; neither failure publishes a result.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching or ErrNumericOverflow according to the first failed gate.
//
// Determinism:
//   - Fixed ordered original IDs for both algorithm metadata values.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - The supplied pair buffer is private and may be normalized before refusal.
//
// AI-Hints:
//   - Do not change the raw objective or infer optimality from canonical pair ordering.
func TestMatchingPublicationRefusesMalformedPairsAndCost(t *testing.T) {
	vertices := []int{7, 2, 5, 0}
	for _, algorithm := range []match.Algorithm{match.Blossom, match.Greedy} {
		for _, tc := range []struct {
			name  string
			pairs []match.Pair
			cost  float64
			want  error
		}{
			{"missing-pair", []match.Pair{{U: 7, V: 5}}, 1, match.ErrInvalidMatching},
			{"duplicate-endpoint", []match.Pair{{U: 7, V: 5}, {U: 7, V: 0}}, 1, match.ErrInvalidMatching},
			{"foreign-endpoint", []match.Pair{{U: 7, V: 5}, {U: 2, V: 9}}, 1, match.ErrInvalidMatching},
			{"nan", []match.Pair{{U: 7, V: 5}, {U: 2, V: 0}}, math.NaN(), match.ErrNumericOverflow},
			{"positive-infinity", []match.Pair{{U: 7, V: 5}, {U: 2, V: 0}}, math.Inf(1), match.ErrNumericOverflow},
			{"negative-infinity", []match.Pair{{U: 7, V: 5}, {U: 2, V: 0}}, math.Inf(-1), match.ErrNumericOverflow},
			{"negative", []match.Pair{{U: 7, V: 5}, {U: 2, V: 0}}, -1, match.ErrNumericOverflow},
			{"structure-precedes-cost", []match.Pair{{U: 7, V: 7}, {U: 2, V: 0}}, math.NaN(), match.ErrInvalidMatching},
		} {
			t.Run(tc.name, func(t *testing.T) {
				result, err := match.PublishMatchingResultForTest(tc.pairs, vertices, tc.cost, algorithm)
				mustErrorIs(t, err, tc.want)
				if result != nil {
					t.Fatalf("invalid publication: %+v", result)
				}
			})
		}
		// A valid shared gate publishes canonical original IDs and the selected algorithm metadata.
		result, err := match.PublishMatchingResultForTest([]match.Pair{{U: 7, V: 5}, {U: 2, V: 0}}, vertices, 9, algorithm)
		requireInvariantOK(t, err)
		if result == nil || result.Algorithm != algorithm || result.Optimal != (algorithm == match.Blossom) || result.Cost != 9 {
			t.Fatalf("valid publication: %+v", result)
		}
		mustPairsEqual(t, result.Pairs, []match.Pair{{U: 0, V: 2}, {U: 5, V: 7}})
	}
}

// TestPerfectRejectsInvalidGreedySubset checks subset admission on the explicit Greedy route.
// A valid complete matrix does not legalize duplicate or out-of-range selected vertices.
// Implementation:
//   - Stage 1: Construct a finite symmetric four-vertex matrix.
//   - Stage 2: Submit each invalid even subset through the public Greedy facade.
//   - Stage 3: Verify the exact error, nil result and unchanged source data.
//
// Behavior highlights:
//   - The test reaches subset validation after successful whole-matrix admission.
//
// Inputs:
//   - t: external test owner.
//
// Returns:
//   - No value; validates failure publication and caller ownership.
//
// Errors:
//   - ErrInvalidVertices for duplicate, negative or upper-bound endpoint IDs.
//
// Determinism:
//   - Fixed matrix and explicit invalid selections.
//
// Complexity:
//   - Constant-size test; public validation is O(n^2).
//
// Notes:
//   - Do not confuse original-index validity with matrix shape validity.
//
// AI-Hints:
//   - Use an even subset so the earlier cardinality gate cannot mask this error.
func TestPerfectRejectsInvalidGreedySubset(t *testing.T) {
	rows := [][]float64{{0, 2, 3, 4}, {2, 0, 5, 6}, {3, 5, 0, 7}, {4, 6, 7, 0}}
	m := newFixtureMatrix(t, rows)
	for _, tc := range []struct {
		name     string
		vertices []int
	}{
		{"duplicate", []int{1, 1}},
		{"negative", []int{0, -1}},
		{"upper-bound", []int{0, 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := slices.Clone(tc.vertices) // The selected indices remain caller-owned.
			result, err := match.GreedyPerfect(m, tc.vertices)
			mustErrorIs(t, err, match.ErrInvalidVertices)
			if result != nil || !slices.Equal(tc.vertices, before) {
				t.Fatalf("invalid subset published result=%+v or changed vertices=%v", result, tc.vertices)
			}
			for i, row := range rows {
				for j, want := range row {
					got, readErr := m.At(i, j)
					requireInvariantOK(t, readErr)
					if got != want {
						t.Fatalf("matrix[%d,%d]=%g want %g", i, j, got, want)
					}
				}
			}
		})
	}
}

// TestPerfectFiniteInputCanRefuseBlossomDualRange checks the explicit no-fallback contract.
// With one finite MaxFloat64 edge, the current doubled dual slack is unrepresentable.
// Implementation:
//   - Stage 1: Use a two-vertex graph whose unique mathematical optimum is MaxFloat64.
//   - Stage 2: Verify that the existing Blossom engine reports incomplete computation.
//   - Stage 3: Request Greedy separately and verify its finite successful objective.
//
// Behavior highlights:
//   - No hidden fallback is permitted when Blossom cannot expose a finite dual movement.
//
// Inputs:
//   - t: external test owner.
//
// Returns:
//   - No value; distinguishes the solver's numerical refusal from graph infeasibility.
//
// Errors:
//   - ErrNoMatching and ErrIncompleteGraph preserve the current engine failure classification.
//
// Determinism:
//   - Exactly one possible pair; no tie, random seed, timeout or backend mutation.
//
// Complexity:
//   - Constant time and space for the fixed two-vertex input.
//
// Notes:
//   - This is a characterization of the current finite-float dual range, not a proof
//     that a perfect matching is absent. A future wider-range solver should update
//     this test together with its explicitly documented numeric contract.
//
// AI-Hints:
//   - Never interpret ErrNoMatching as proof of mathematical infeasibility.
func TestPerfectFiniteInputCanRefuseBlossomDualRange(t *testing.T) {
	m := newFixtureMatrix(t, [][]float64{{0, math.MaxFloat64}, {math.MaxFloat64, 0}})
	vertices := []int{1, 0} // Preserve caller ordering even at the numeric boundary.
	result, err := match.Perfect(m, vertices)
	mustErrorIs(t, err, match.ErrNoMatching)
	mustErrorIs(t, err, match.ErrIncompleteGraph)
	if result != nil {
		t.Fatalf("Blossom published a result after numeric refusal: %+v", result)
	}
	greedy, err := match.GreedyPerfect(m, vertices) // Explicit algorithm choice, not an implicit recovery path.
	requireInvariantOK(t, err)
	if greedy == nil || greedy.Algorithm != match.Greedy || greedy.Optimal || greedy.Cost != math.MaxFloat64 {
		t.Fatalf("finite single-pair greedy result=%+v", greedy)
	}
	mustPairsEqual(t, greedy.Pairs, []match.Pair{{U: 0, V: 1}})
	if !slices.Equal(vertices, []int{1, 0}) {
		t.Fatalf("input order changed: %v", vertices)
	}
}

// TestGreedyKernelRefusesInvalidLocalEndpoints verifies the defensive local selection boundary.
// The public facade normally prevents these inputs, so the original kernel is called through its test binding.
// Implementation:
//   - Stage 1-3: Prepare a correctly sized local buffer, submit an invalid pivot, invalid partner or nonfinite candidate.
//
// Behavior highlights:
//   - No partial pairs, cost or mutation of the selected indices on refusal.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching for endpoint errors; ErrNoMatching for a nonfinite best partner.
//
// Determinism:
//   - Fixed two-vertex problems, last-remaining pivot.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - Nonfinite weights are deliberately supplied only through the test-build kernel boundary.
//
// AI-Hints:
//   - Do not change public finite-matrix admission to reach this private guard.
func TestGreedyKernelRefusesInvalidLocalEndpoints(t *testing.T) {
	valid := invariantProblem([][]float64{{0, 1}, {1, 0}})
	for _, tc := range []struct {
		name     string
		vertices []int
		problem  match.MatchingProblemForTest
		want     error
	}{
		{"pivot-outside", []int{0, 2}, valid, match.ErrInvalidMatching},
		{"partner-outside", []int{-1, 1}, valid, match.ErrInvalidMatching},
		// This nonfinite local buffer bypasses public matrix admission deliberately.
		{"no-finite-partner", []int{0, 1}, invariantProblem([][]float64{{0, math.Inf(1)}, {math.Inf(1), 0}}), match.ErrNoMatching},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := slices.Clone(tc.vertices)
			pairs, cost, err := match.GreedySelectProblemForTest(tc.vertices, tc.problem)
			mustErrorIs(t, err, tc.want)
			if pairs != nil || cost != 0 || !slices.Equal(tc.vertices, before) {
				t.Fatalf("kernel published partial pairs=%v cost=%g or changed input=%v", pairs, cost, tc.vertices)
			}
		})
	}
}
