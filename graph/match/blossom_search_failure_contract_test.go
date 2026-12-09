// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package match_test checks propagation of malformed forest and dual state.
// It verifies defensive exits without replacing any event-selection function.
package match_test

import (
	"math"
	"slices"
	"testing"

	"github.com/lvlath/go/graph/match"
)

// TestBlossomDualSelectionRejectsBrokenOwnership checks both physical endpoints.
// A candidate scan may not accept an edge whose vertex has no active top-level owner.
// Implementation:
//   - Stage 1: Construct a valid dense engine with a fixed exposed root.
//   - Stage 2: Corrupt one endpoint's ownership and call the grow/join scan.
//   - Stage 3: Verify nextDelta propagates the same sentinel without changing duals.
//
// Behavior highlights:
//   - Grow and join use independent scans; one failure must not hide the other.
//
// Inputs:
//   - t: external test owner; each scan has its own engine and delta candidate.
//
// Returns:
//   - No value; exact refusal and read-only invariants.
//
// Errors:
//   - ErrInvalidMatching from active-node lookup.
//
// Determinism:
//   - The first dense edge is 0-1, with only its selected endpoint corrupted.
//
// Complexity:
//   - Constant fixture; the underlying dense candidate scan remains unchanged.
//
// Notes:
//   - This is a malformed internal-state test, not a public sparse graph test.
//
// AI-Hints:
//   - Test join directly because nextDelta returns immediately after a failed grow scan.
func TestBlossomDualSelectionRejectsBrokenOwnership(t *testing.T) {
	for _, vertex := range []int{0, 1} {
		name := "first-endpoint"
		if vertex == 1 {
			name = "second-endpoint"
		}
		t.Run(name, func(t *testing.T) {
			e, s := newInvariantEngine(t, 6)
			match.AssignOuterRootForTest(e, 0)
			s.InBlossom[vertex] = match.NoNodeForTest
			before := slices.Clone(s.Dual)
			best := match.NewBlossomDeltaForTest(match.DeltaNoneForTest, math.Inf(1), match.NoEdgeForTest, match.NoNodeForTest)
			mustErrorIs(t, match.ConsiderGrowDeltasForTest(e, &best), match.ErrInvalidMatching)
			if best.KindForTest() != match.DeltaNoneForTest {
				t.Fatal("grow selected an invalid candidate before the first edge")
			}
			mustErrorIs(t, match.ConsiderJoinDeltasForTest(e, &best), match.ErrInvalidMatching)
			selected, err := match.NextDeltaForTest(e)
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if selected.KindForTest() != match.DeltaNoneForTest || !slices.Equal(s.Dual, before) {
				t.Fatal("invalid ownership produced a dual movement or mutated dual state")
			}
		})
	}
}

// TestBlossomDualMovementRefusal checks numerical and structural update boundaries.
// Tiny negative drift is neutral, whereas a malformed member or excessive inner movement is refused.
// Implementation:
//   - Stage 1-3: Check a tiny negative drift against the current tolerance, then exercise member and inner-dual failures.
//
// Behavior highlights:
//   - Negative roundoff is neutral; corrupted dual state cannot change committed mates.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching for malformed members, unknown labels or negative blossom dual.
//
// Determinism:
//   - Fixed inner triangle and one explicit delta.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - The engine may have shifted duals before detecting a late invalid state.
//
// AI-Hints:
//   - Do not assert dual rollback when only matching immutability is guaranteed.
func TestBlossomDualMovementRefusal(t *testing.T) {
	t.Run("negative-roundoff-is-neutral", func(t *testing.T) {
		e, s := newInvariantEngine(t, 6)
		match.AssignOuterRootForTest(e, 0)
		before := slices.Clone(s.Dual)
		delta := match.NewBlossomDeltaForTest(match.DeltaJoinForTest, -match.DualToleranceForTest(e)/2, match.NoEdgeForTest, match.NoNodeForTest)
		requireInvariantOK(t, match.ApplyDeltaForTest(e, delta))
		if !slices.Equal(s.Dual, before) {
			t.Fatalf("negative roundoff changed duals: before=%v after=%v", before, s.Dual)
		}
	})
	for _, name := range []string{"outer-member", "inner-member", "unknown-label", "negative-inner-blossom"} {
		t.Run(name, func(t *testing.T) {
			e, s, node, _, _ := coverageInnerTriangle(t)
			switch name {
			case "outer-member":
				s.Members[3] = nil // An active outer root cannot have no original members.
			case "inner-member":
				s.Members[node] = nil
			case "unknown-label":
				const invalidLabel = 255 // Outside the three defined forest labels.
				s.Label[3] = invalidLabel
			case "negative-inner-blossom":
				// Zero-dual inner blossoms must be expanded, not shifted below zero.
				s.Dual[node] = 0
			}
			before := slices.Clone(s.Mate)
			delta := match.NewBlossomDeltaForTest(match.DeltaExpandForTest, 1, match.NoEdgeForTest, node)
			mustErrorIs(t, match.ApplyDeltaForTest(e, delta), match.ErrInvalidMatching)
			if !slices.Equal(s.Mate, before) {
				t.Fatal("dual update changed committed matching")
			}
			// applyDelta is not a transactional dual update on corrupted internal state.
		})
	}
}

// TestBlossomForestScanPropagatesInvalidBoundary checks ownership, orientation and labels.
// An exposed root must not publish a structural event for a malformed incident edge.
// Implementation:
//   - Stage 1-3: Isolate one tight incident edge, corrupt its opposite owner or label, and request an event.
//
// Behavior highlights:
//   - An invalid incident boundary never reports a found event.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching from ownership, orientation or label admission.
//
// Determinism:
//   - Fixed first edge 0-1 and exact zero endpoint duals.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - No numerical tightness is inferred from a random fixture.
//
// AI-Hints:
//   - Make the edge tight so the scan cannot skip the intended structural check.
func TestBlossomForestScanPropagatesInvalidBoundary(t *testing.T) {
	for _, name := range []string{"missing-owner", "wrong-owner-members", "unknown-label"} {
		t.Run(name, func(t *testing.T) {
			e, s := newInvariantEngine(t, 6)
			match.AssignOuterRootForTest(e, 0)
			edge := invariantEdgeID(t, e, 0, 1)
			s.Incident[0] = []int{edge} // Isolate the first real incident edge.
			s.Dual[0], s.Dual[1] = 0, 0 // Its reduced slack is nonpositive, so scanning reaches ownership checks.
			switch name {
			case "missing-owner":
				s.InBlossom[1] = match.NoNodeForTest
			case "wrong-owner-members":
				s.Members[1] = []int{2}
			case "unknown-label":
				const invalidLabel = 255
				s.Label[1] = invalidLabel
			}
			before := slices.Clone(s.Mate)
			_, found, err := match.ScanOuterNodeTightEdgesForTest(e, 0)
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if found || !slices.Equal(s.Mate, before) {
				t.Fatal("malformed boundary produced an event or changed mates")
			}
		})
	}
}

// TestBlossomSolvePropagatesIncidentFailure checks the search-level error boundary.
// A bad incident ID cannot be converted into a successful augmentation.
// Implementation:
//   - Stage 1-3: Construct the engine, replace the first incident ID by NoEdge, then run solve.
//
// Behavior highlights:
//   - Search failure cannot commit an augmentation.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching propagated through the search and solve boundaries.
//
// Determinism:
//   - First exposed vertex is zero; no wall-clock or random rejection.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - The corrupted incident list is not an admissible public matrix.
//
// AI-Hints:
//   - Keep initial mates intact to verify the solver refusal rather than a separate validator.
func TestBlossomSolvePropagatesIncidentFailure(t *testing.T) {
	e, s := newInvariantEngine(t, 6)
	s.Incident[0] = []int{match.NoEdgeForTest} // The first exposed root will encounter this invalid ID.
	before := slices.Clone(s.Mate)
	mustErrorIs(t, match.SolveForTest(e), match.ErrInvalidMatching)
	if !slices.Equal(s.Mate, before) {
		t.Fatalf("failed search committed mates: %v", s.Mate)
	}
}

// TestBlossomEventDispatchAndGrowBaseRefusal distinguishes no-op expansion from errors.
// Unknown event kinds and an invalid contracted base cannot grow the alternating forest.
// Implementation:
//   - Stage 1-3: Dispatch a legitimate outer expansion, an unknown event, and a grow into a contracted node with an invalid base.
//
// Behavior highlights:
//   - A no-op expansion is not a successful augmentation; invalid grow cannot attach the forest.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching for unknown event kind or missing valid base.
//
// Determinism:
//   - Three independent fixed fixtures.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - Direct event dispatch intentionally tests private error handling.
//
// AI-Hints:
//   - Keep the grow endpoints valid to isolate the base lookup error.
func TestBlossomEventDispatchAndGrowBaseRefusal(t *testing.T) {
	t.Run("outer-expansion-is-noop", func(t *testing.T) {
		e, s, node := contractedTriangle(t)
		event := match.NewBlossomEventForTest(match.EventExpandForTest, match.NoEdgeForTest, node, match.NoNodeForTest, match.NoVertexForTest, match.NoVertexForTest)
		done, err := match.ApplyBlossomEventForTest(e, event)
		requireInvariantOK(t, err)
		if done || !s.Active[node] {
			t.Fatal("outer expansion completed augmentation or released the blossom")
		}
	})
	t.Run("unknown-event", func(t *testing.T) {
		e, _ := newInvariantEngine(t, 6)
		const invalidEvent = 255
		event := match.NewBlossomEventForTest(invalidEvent, match.NoEdgeForTest, match.NoNodeForTest, match.NoNodeForTest, match.NoVertexForTest, match.NoVertexForTest)
		done, err := match.ApplyBlossomEventForTest(e, event)
		mustErrorIs(t, err, match.ErrInvalidMatching)
		if done {
			t.Fatal("unknown event reported an augmentation")
		}
		mustErrorIs(t, match.GrowForTest(e, event), match.ErrInvalidMatching)
	})
	t.Run("invalid-contracted-base", func(t *testing.T) {
		e, s, node := contractedTriangle(t)
		match.ResetForestForTest(e)
		match.AssignOuterRootForTest(e, 3)
		s.Base[node] = match.NoVertexForTest
		parentBefore := slices.Clone(s.Parent)
		event := match.NewBlossomEventForTest(match.EventGrowForTest, invariantEdgeID(t, e, 2, 3), 3, node, 3, 2)
		mustErrorIs(t, match.GrowForTest(e, event), match.ErrInvalidMatching)
		if !slices.Equal(s.Parent, parentBefore) {
			t.Fatal("grow attached an invalid contracted base to the forest")
		}
	})
}
