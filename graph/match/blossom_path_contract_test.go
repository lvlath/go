// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package match_test verifies the physical paths represented by contracted forest nodes.
// These tests use the original test-build bindings, never an alternate lifting kernel.
package match_test

import (
	"slices"
	"testing"

	"github.com/lvlath/go/graph/match"
)

// TestBlossomNestedRootLiftingBothOrientations checks recursive lifting through two real contractions.
// The expected original-edge route is derived from the five-vertex cycle, not from the lifter.
// Implementation:
//   - Stage 1: Construct a triangle nested in an outer contracted triangle.
//   - Stage 2: Lift the same bridge with the contracted root at each end.
//   - Stage 3: Commit the forward augmentation and check reciprocal mates and both bases.
//
// Behavior highlights:
//   - The shorter direct boundary is rejected when it would join two unmatched edges.
//
// Inputs:
//   - t: test owner; no shared mutable fixture.
//
// Returns:
//   - No value; assertions establish exact edge order and post-augmentation ownership.
//
// Errors:
//   - Any unexpected error or incorrect lift fails the test immediately.
//
// Determinism:
//   - Explicit grow/shrink events; one physically valid alternating path in each orientation.
//
// Complexity:
//   - Constant-size fixture; recursive lifting is the original production operation.
//
// Notes:
//   - Structural events are selected explicitly, so this is not a dual-optimality certificate.
//
// AI-Hints:
//   - Never compare only the number of lifted edges; original endpoints and order matter.
func TestBlossomNestedRootLiftingBothOrientations(t *testing.T) {
	e, s, inner, outer := coverageNestedRoot(t)
	match.AssignOuterRootForTest(e, 5) // Expose the second root outside both blossoms.
	bridge := invariantEdgeID(t, e, 3, 5)
	forward, err := match.MakePathStepForTest(e, bridge, outer, 5)
	requireInvariantOK(t, err)
	reverse, err := match.MakePathStepForTest(e, bridge, 5, outer)
	requireInvariantOK(t, err)

	// The only augmenting path is 0-2-1-4-3-5: U,M,U,M,U.
	want := []int{invariantEdgeID(t, e, 0, 2), invariantEdgeID(t, e, 1, 2), invariantEdgeID(t, e, 1, 4), invariantEdgeID(t, e, 3, 4), bridge}
	beforeMate := slices.Clone(s.Mate) // Path enumeration is a read-only operation.
	beforeBase := slices.Clone(s.Base)
	choices, err := match.LiftAugmentingPathChoicesForTest(e, []match.BlossomPathStepForTest{forward})
	requireInvariantOK(t, err)
	if len(choices) != 1 || !slices.Equal(choices[0], want) {
		t.Fatalf("forward nested lift=%v, want exactly %v", choices, want)
	}
	backward, err := match.LiftAugmentingPathChoicesForTest(e, []match.BlossomPathStepForTest{reverse})
	requireInvariantOK(t, err)
	wantReverse := slices.Clone(want)
	slices.Reverse(wantReverse)
	if len(backward) != 1 || !slices.Equal(backward[0], wantReverse) {
		t.Fatalf("reverse nested lift=%v, want exactly %v", backward, wantReverse)
	}
	if !slices.Equal(s.Mate, beforeMate) || !slices.Equal(s.Base, beforeBase) {
		t.Fatal("lifting changed committed matching or blossom bases")
	}
	// Use the real transaction, including refresh of inactive nested bases.
	event := match.NewBlossomEventForTest(match.EventAugmentForTest, bridge, outer, 5, 3, 5)
	requireInvariantOK(t, match.TryLiftedAugmentingCandidatesForTest(e, event, []match.BlossomPathStepForTest{forward}, choices))
	if !slices.Equal(s.Mate, []int{2, 4, 0, 5, 1, 3, match.NoVertexForTest, match.NoVertexForTest}) {
		t.Fatalf("committed nested mates=%v", s.Mate)
	}
	if s.Base[inner] != 1 || s.Base[outer] != 3 {
		t.Fatalf("bases after augmentation: inner=%d outer=%d", s.Base[inner], s.Base[outer])
	}
	for _, pair := range [][2]int{{0, 2}, {1, 4}, {3, 5}} {
		id := invariantEdgeID(t, e, pair[0], pair[1])
		if s.MateEdge[pair[0]] != id || s.MateEdge[pair[1]] != id {
			t.Fatalf("reciprocal edge IDs disagree for %v", pair)
		}
	}
}

// TestBlossomPathDescriptorRefusal distinguishes bad forest edges from bad path joins.
// Each malformed descriptor is independent and must return nil rather than a partial path.
// Implementation:
//   - Stage 1-3: Prepare a valid forest or a pair of physical edges; change a parent witness, bridge ID or singleton join.
//
// Behavior highlights:
//   - Reject bad descriptors before returning a partial route.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching from orientation, bridge admission or continuity.
//
// Determinism:
//   - Three independent fixed cases.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - A valid top-level node sequence is insufficient if singleton endpoint continuity fails.
//
// AI-Hints:
//   - Use a physically unrelated edge rather than only an out-of-range index to exercise orientation.
func TestBlossomPathDescriptorRefusal(t *testing.T) {
	t.Run("parent-edge-does-not-connect", func(t *testing.T) {
		e, s, _ := coverageTriangleArms(t, false)
		s.LabelEdge[2] = invariantEdgeID(t, e, 3, 4) // The outer child still points to inner node one.
		steps, err := match.PathToRootForTest(e, 2)
		mustErrorIs(t, err, match.ErrInvalidMatching)
		if steps != nil {
			t.Fatalf("partial root path: %v", steps)
		}
	})
	t.Run("bridge-out-of-range", func(t *testing.T) {
		e, _ := newInvariantEngine(t, 6)
		bridge := match.NewBlossomPathStepForTest(match.NoEdgeForTest, 0, 1, 0, 1)
		steps, err := match.ComposeAugmentingPathForTest(e, nil, bridge, nil)
		mustErrorIs(t, err, match.ErrInvalidMatching)
		if steps != nil {
			t.Fatalf("invalid bridge published path: %v", steps)
		}
	})
	t.Run("singleton-physical-join", func(t *testing.T) {
		e, _ := newInvariantEngine(t, 6)
		first := match.NewBlossomPathStepForTest(invariantEdgeID(t, e, 0, 1), 0, 1, 0, 1)
		// The node IDs agree, but the second physical edge leaves vertex two.
		second := match.NewBlossomPathStepForTest(invariantEdgeID(t, e, 2, 3), 1, 3, 2, 3)
		mustErrorIs(t, match.VerifyPathStepContinuityForTest(e, []match.BlossomPathStepForTest{first, second}), match.ErrInvalidMatching)
	})
}

// TestBlossomLiftRejectsInvalidJoins checks the distinct stages of path lifting.
// Each case starts with a real contracted triangle and changes only the path or one invariant.
// Read-only rejection must not commit a partial matching or refresh a base.
// Implementation:
//   - Stage 1-3: Build a real triangle, submit a malformed path or remove its internal mate, then inspect returned choices and state.
//
// Behavior highlights:
//   - No rejected lift commits mate, mateEdge or base changes.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching from endpoint ownership, alternation or full augmentation admission.
//
// Determinism:
//   - One fresh engine per named path case.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - Malformed internal state is isolated; no solver fallback or topology repair is expected.
//
// AI-Hints:
//   - Distinguish alternating prefixes from complete odd augmenting paths.
func TestBlossomLiftRejectsInvalidJoins(t *testing.T) {
	for _, name := range []string{
		"root-entry-outside", "invalid-edge", "disjoint-top-nodes", "singleton-mismatch",
		"interior-entry-outside", "interior-parity", "consecutive-unmatched", "terminal-exit-outside",
		"terminal-parity", "even-edge-count",
	} {
		t.Run(name, func(t *testing.T) {
			e, s, node := contractedTriangle(t)
			edge := func(u, v int) int { return invariantEdgeID(t, e, u, v) }
			step := match.NewBlossomPathStepForTest
			var steps []match.BlossomPathStepForTest
			switch name {
			case "root-entry-outside":
				steps = []match.BlossomPathStepForTest{step(edge(3, 4), node, 4, 3, 4)}
			case "invalid-edge":
				steps = []match.BlossomPathStepForTest{step(match.NoEdgeForTest, 3, 4, 3, 4)}
			case "disjoint-top-nodes":
				steps = []match.BlossomPathStepForTest{step(edge(3, 4), 3, 4, 3, 4), step(edge(0, 5), node, 5, 0, 5)}
			case "singleton-mismatch":
				steps = []match.BlossomPathStepForTest{step(edge(3, 4), 3, 4, 3, 4), step(edge(0, 5), 4, 5, 0, 5)}
			case "interior-entry-outside":
				steps = []match.BlossomPathStepForTest{step(edge(3, 4), 3, node, 3, 4), step(edge(0, 5), node, 5, 0, 5)}
			case "interior-parity":
				// Every path leaving the exposed base starts unmatched, like the incoming edge.
				steps = []match.BlossomPathStepForTest{step(edge(0, 3), 3, node, 3, 0), step(edge(2, 5), node, 5, 2, 5)}
			case "consecutive-unmatched":
				steps = []match.BlossomPathStepForTest{step(edge(3, 4), 3, 4, 3, 4), step(edge(4, 5), 4, 5, 4, 5)}
			case "terminal-exit-outside":
				steps = []match.BlossomPathStepForTest{step(edge(3, 4), 3, node, 3, 4)}
			case "terminal-parity":
				// Remove the internal mate deliberately: no matched edge can follow entry.
				requireInvariantOK(t, match.ClearMatchedEdgeForTest(e, edge(1, 2)))
				steps = []match.BlossomPathStepForTest{step(edge(2, 3), 3, node, 3, 2)}
			case "even-edge-count":
				// A valid alternating prefix U,M is not an augmenting path (both ends must be U).
				requireInvariantOK(t, match.SetMatchedEdgeForTest(e, edge(4, 5)))
				steps = []match.BlossomPathStepForTest{step(edge(3, 4), 3, 4, 3, 4), step(edge(4, 5), 4, 5, 4, 5)}
			}
			beforeMate, beforeEdge, beforeBase := slices.Clone(s.Mate), slices.Clone(s.MateEdge), slices.Clone(s.Base)
			choices, err := match.LiftAugmentingPathChoicesForTest(e, steps)
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if choices != nil {
				t.Fatalf("malformed lift published alternatives: %v", choices)
			}
			if !slices.Equal(s.Mate, beforeMate) || !slices.Equal(s.MateEdge, beforeEdge) || !slices.Equal(s.Base, beforeBase) {
				t.Fatal("rejected lift changed committed matching/base state")
			}
		})
	}
}

// TestBlossomCycleLiftingAdmission checks cycle length, child domain and original ownership.
// Calls target the recursive operation itself rather than fabricating impossible public matrices.
// Implementation:
//   - Stage 1-3: Prepare a contracted triangle; isolate child bounds, cycle length, ownership and singleton endpoint defects.
//
// Behavior highlights:
//   - Neutral singleton traversal cannot invent an edge between distinct vertices.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching with no lifted choices; invalid cycle lookup returns index -1.
//
// Determinism:
//   - Fixed cycle metadata and a single corruption per case.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - Direct internal calls deliberately bypass public matrix admission.
//
// AI-Hints:
//   - Preserve real cycle metadata in all cases except the one being tested.
func TestBlossomCycleLiftingAdmission(t *testing.T) {
	for _, name := range []string{"singleton-cycle", "missing-cycle", "entry-not-member", "child-index", "short-cycle", "foreign-forward-entry", "foreign-backward-entry", "unknown-child", "foreign-child-endpoint", "singleton-endpoint-mismatch"} {
		t.Run(name, func(t *testing.T) {
			e, s, node := contractedTriangle(t)
			var choices [][]int
			var err error
			switch name {
			case "singleton-cycle":
				choices, err = match.CyclePathBetweenDirectionForTest(e, 0, 0, 1, true, 0, 1)
			case "missing-cycle":
				s.Cycles[node] = nil
				choices, err = match.LiftThroughBlossomChoicesForTest(e, node, 0, 1)
			case "entry-not-member":
				choices, err = match.LiftThroughBlossomChoicesForTest(e, node, 5, 0)
			case "child-index":
				choices, err = match.CyclePathBetweenDirectionForTest(e, node, -1, 1, true, 0, 1)
			case "short-cycle":
				s.Cycles[node] = s.Cycles[node][:2]
				choices, err = match.CyclePathBetweenDirectionForTest(e, node, 0, 1, true, 0, 1)
			case "foreign-forward-entry":
				choices, err = match.CyclePathBetweenDirectionForTest(e, node, 0, 1, true, 5, 1)
			case "foreign-backward-entry":
				choices, err = match.CyclePathBetweenDirectionForTest(e, node, 0, 1, false, 5, 1)
			case "unknown-child":
				choices, err = match.LiftInsideChildChoicesForTest(e, -1, 0, 0)
			case "foreign-child-endpoint":
				choices, err = match.LiftInsideChildChoicesForTest(e, 0, 0, 1)
			case "singleton-endpoint-mismatch":
				// Corrupted singleton membership must not turn it into a virtual edge.
				s.Members[0] = []int{0, 1}
				choices, err = match.LiftInsideChildChoicesForTest(e, 0, 0, 1)
			}
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if choices != nil {
				t.Fatalf("invalid cycle lift returned %v", choices)
			}
		})
	}
	e, _ := newInvariantEngine(t, 6)
	index, err := match.CycleChildIndexContainingVertexForTest(e, 0, 0)
	mustErrorIs(t, err, match.ErrInvalidMatching)
	if index != -1 {
		t.Fatalf("singleton returned a cycle-child index: %d", index)
	}
}

// TestBlossomNestedCycleRejectsNonalternatingInternalJoin checks both recursive directions.
// A valid nested path must disappear when the only internal matched edge is removed.
// Implementation:
//   - Stage 1-3: Lift the long route through a nested triangle in both directions; remove its only internal mate; lift again.
//
// Behavior highlights:
//   - The same physical route is refused when its alternating parity no longer holds.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching after the internal matched edge is removed.
//
// Determinism:
//   - Expected physical sequence 4-1-2-3 and its reverse.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - The first successful traversal is a control for both cycle direction and endpoint ownership.
//
// AI-Hints:
//   - Do not accept a nonalternating internal route just because it connects the requested endpoints.
func TestBlossomNestedCycleRejectsNonalternatingInternalJoin(t *testing.T) {
	for _, forward := range []bool{true, false} {
		name := "backward"
		if forward {
			name = "forward"
		}
		t.Run(name, func(t *testing.T) {
			e, _, _, outer := coverageNestedRoot(t)
			fromVertex, toVertex := 3, 4
			if forward {
				fromVertex, toVertex = 4, 3
			}
			from, err := match.CycleChildIndexContainingVertexForTest(e, outer, fromVertex)
			requireInvariantOK(t, err)
			to, err := match.CycleChildIndexContainingVertexForTest(e, outer, toVertex)
			requireInvariantOK(t, err)
			// Travel around the long direction through the nested triangle, not the direct matched boundary.
			before, err := match.CyclePathBetweenDirectionForTest(e, outer, from, to, forward, fromVertex, toVertex)
			requireInvariantOK(t, err)
			want := []int{invariantEdgeID(t, e, 4, 1), invariantEdgeID(t, e, 1, 2), invariantEdgeID(t, e, 2, 3)}
			if !forward {
				slices.Reverse(want)
			}
			if len(before) != 1 || !slices.Equal(before[0], want) {
				t.Fatalf("nested cycle direction=%v paths=%v want=%v", forward, before, want)
			}
			requireInvariantOK(t, match.ClearMatchedEdgeForTest(e, invariantEdgeID(t, e, 1, 2)))
			after, err := match.CyclePathBetweenDirectionForTest(e, outer, from, to, forward, fromVertex, toVertex)
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if after != nil {
				t.Fatalf("nonalternating recursive join returned %v", after)
			}
		})
	}
}
