// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package match_test validates odd-cycle contraction and forest-aware expansion.
// It isolates malformed structural metadata without altering numerical selection.
package match_test

import (
	"slices"
	"testing"

	"github.com/lvlath/go/graph/match"
)

// TestBlossomCycleDiscoveryRejectsBrokenForestArms checks both paths to the common base.
// A failed discovery must not return a base vertex, base node or partial arm.
// Implementation:
//   - Stage 1: Prepare a real exposed alternating triangle.
//   - Stage 2: Introduce one invalid node, root, parent link or base.
//   - Stage 3: Check the sentinel and refusal of all result surfaces.
//
// Behavior highlights:
//   - A broken right arm must be rejected as strictly as a broken left arm.
//
// Inputs:
//   - t: external test owner; each subtest owns a fresh engine.
//
// Returns:
//   - No value; exact sentinel and absent output assertions.
//
// Errors:
//   - ErrInvalidMatching for invalid active-node or forest metadata.
//
// Determinism:
//   - Fixed triangle and explicit one-field perturbations.
//
// Complexity:
//   - Constant fixture; root discovery scans the actual forest arms.
//
// Notes:
//   - Parent links deliberately terminate or leave the valid domain; no cyclic parent chain is injected.
//
// AI-Hints:
//   - Do not infer that a common treeRoot value proves a valid common ancestor.
func TestBlossomCycleDiscoveryRejectsBrokenForestArms(t *testing.T) {
	for _, name := range []string{"foreign-endpoint", "inactive-endpoint", "different-tree", "left-parent", "right-parent", "missing-base"} {
		t.Run(name, func(t *testing.T) {
			e, s, _ := coverageTriangleArms(t, false)
			a, b := 0, 2
			switch name {
			case "foreign-endpoint":
				a = len(s.Active)
			case "inactive-endpoint":
				s.Active[2] = false
			case "different-tree":
				s.TreeRoot[2] = 2
			case "left-parent":
				a, b = b, a
				s.Parent[2] = len(s.Active)
			case "right-parent":
				s.Parent[2] = len(s.Active)
				path, err := match.NodePathToRootForTest(e, 2)
				mustErrorIs(t, err, match.ErrInvalidMatching)
				if path != nil {
					t.Fatalf("broken parent chain returned %v", path)
				}
			case "missing-base":
				s.Base[0] = match.NoVertexForTest
			}
			base, baseNode, left, right, err := match.FindBlossomBaseAndCycleForTest(e, a, b)
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if base != match.NoVertexForTest || baseNode != match.NoNodeForTest || left != nil || right != nil {
				t.Fatalf("invalid cycle published base=%d node=%d left=%v right=%v", base, baseNode, left, right)
			}
		})
	}
}

// TestBlossomShrinkPropagatesStageFailures checks the actual shrink orchestration.
// Every failure preserves the committed matching; late forest mutations are not claimed atomic.
// Implementation:
//   - Stage 1-3: Construct root and non-root triangles; corrupt one event or forest invariant; call shrink and compare committed mates.
//
// Behavior highlights:
//   - Tests allocation, activation, inherited parent and descendant rewiring as separate failure stages.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching; no committed pair changes.
//
// Determinism:
//   - Fresh fixed triangle per corruption.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - A late failure may mutate forest state; the failed engine is discarded.
//
// AI-Hints:
//   - Do not infer forest rollback from preservation of the committed matching.
func TestBlossomShrinkPropagatesStageFailures(t *testing.T) {
	for _, name := range []string{"wrong-event", "different-tree", "closing-edge", "invalid-member", "root-label-edge", "inactive-base-parent", "missing-base-parent-edge", "invalid-descendant-edge"} {
		t.Run(name, func(t *testing.T) {
			nonRoot := name == "inactive-base-parent" || name == "missing-base-parent-edge"
			e, s, event := coverageTriangleArms(t, nonRoot)
			switch name {
			case "wrong-event":
				event = match.NewBlossomEventForTest(match.EventGrowForTest, invariantEdgeID(t, e, 0, 2), 0, 2, 0, 2)
			case "different-tree":
				s.TreeRoot[2] = 2
			case "closing-edge":
				event = match.NewBlossomEventForTest(match.EventShrinkForTest, match.NoEdgeForTest, 0, 2, 0, 2)
			case "invalid-member":
				// Preserve real endpoints for cycle construction but corrupt the ownership list.
				s.Members[1] = append(s.Members[1], len(s.Mate))
			case "root-label-edge":
				s.LabelEdge[0] = invariantEdgeID(t, e, 0, 1)
			case "inactive-base-parent":
				s.Active[1] = false
			case "missing-base-parent-edge":
				s.LabelEdge[2] = match.NoEdgeForTest
			case "invalid-descendant-edge":
				// The descendant's parent will be contracted, but its edge cannot enter the blossom.
				s.Parent[5] = 1
				s.LabelEdge[5] = invariantEdgeID(t, e, 5, 6)
				s.TreeRoot[5] = 0
			}
			beforeMate, beforeEdge := slices.Clone(s.Mate), slices.Clone(s.MateEdge)
			mustErrorIs(t, match.ShrinkForTest(e, event), match.ErrInvalidMatching)
			if !slices.Equal(s.Mate, beforeMate) || !slices.Equal(s.MateEdge, beforeEdge) {
				t.Fatal("rejected contraction changed committed pairs")
			}
			// Discard the failed engine: shrink does not promise a forest rollback.
		})
	}
}

// TestBlossomContractionStorageAdmission isolates allocation from activation.
// Allocated cycle metadata is produced by the real allocator before each corruption.
// Implementation:
//   - Stage 1-3: Allocate valid odd-cycle storage using the engine, mutate one metadata field, then attempt activation.
//
// Behavior highlights:
//   - An invalid contracted node must not become an active top-level blossom.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching from node shape, members or child admission.
//
// Determinism:
//   - Fixed three-child allocation and one mutation per subtest.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - Children can already be deactivated on a late failure; the test only requires the documented active-node and mate boundary.
//
// AI-Hints:
//   - Do not treat node allocation as successful top-level activation.
func TestBlossomContractionStorageAdmission(t *testing.T) {
	for _, name := range []string{"singleton", "missing-cycle", "missing-members", "inactive-child", "foreign-member"} {
		t.Run(name, func(t *testing.T) {
			e, s, _ := coverageTriangleArms(t, false)
			node, err := match.AllocateBlossomNodeForTest(e, 0, []int{0, 1, 2}, nil, invariantEdgeID(t, e, 0, 2))
			requireInvariantOK(t, err)
			if s.Active[node] {
				t.Fatal("allocation published an active blossom before contraction")
			}
			target := node
			switch name {
			case "singleton":
				target = 0
			case "missing-cycle":
				s.Cycles[node] = nil
			case "missing-members":
				s.Members[node] = nil
			case "inactive-child":
				s.Active[1] = false
			case "foreign-member":
				s.Members[node] = append(s.Members[node], -1)
			}
			beforeMate := slices.Clone(s.Mate)
			mustErrorIs(t, match.ContractCycleIntoBlossomForTest(e, target), match.ErrInvalidMatching)
			if s.Active[node] || !slices.Equal(s.Mate, beforeMate) {
				t.Fatal("invalid storage was activated or changed matching")
			}
		})
	}
}

// TestBlossomCycleConstructionWitnesses checks forest label edges in both orientations.
// Invalid cycle shape, hidden child or foreign closing edge must not create cycle metadata.
// Implementation:
//   - Stage 1-3: Build the alternating tree; remove each directional label witness or invalidate the cycle or closing edge.
//
// Behavior highlights:
//   - Both orientations of a missing parent witness must return the same error.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching and NoEdge or nil cycle metadata.
//
// Determinism:
//   - Fixed three-node cycle and exact physical edge IDs.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - A cycle of the right length can still fail physical endpoint orientation.
//
// AI-Hints:
//   - Use an existing but unrelated closing edge to reach the orientation guard.
func TestBlossomCycleConstructionWitnesses(t *testing.T) {
	for _, name := range []string{"invalid-node", "missing-left-label", "missing-right-label", "short-cycle", "inactive-cycle-child", "foreign-closing-edge"} {
		t.Run(name, func(t *testing.T) {
			e, s, _ := coverageTriangleArms(t, false)
			closing := invariantEdgeID(t, e, 0, 2)
			switch name {
			case "invalid-node":
				id, err := match.EdgeBetweenAdjacentTreeNodesForTest(e, -1, 0)
				mustErrorIs(t, err, match.ErrInvalidMatching)
				if id != match.NoEdgeForTest {
					t.Fatalf("invalid node returned edge %d", id)
				}
			case "missing-left-label", "missing-right-label":
				s.LabelEdge[1] = match.NoEdgeForTest
				left, right := 1, 0
				if name == "missing-right-label" {
					left, right = right, left
				}
				id, err := match.EdgeBetweenAdjacentTreeNodesForTest(e, left, right)
				mustErrorIs(t, err, match.ErrInvalidMatching)
				if id != match.NoEdgeForTest {
					t.Fatalf("missing label returned edge %d", id)
				}
			case "short-cycle", "inactive-cycle-child", "foreign-closing-edge":
				cycle := []int{0, 1, 2}
				if name == "short-cycle" {
					cycle = cycle[:2]
				} else if name == "inactive-cycle-child" {
					s.Active[0] = false
				} else {
					closing = invariantEdgeID(t, e, 0, 5)
				}
				steps, err := match.BuildBlossomCycleStepsForTest(e, cycle, closing)
				mustErrorIs(t, err, match.ErrInvalidMatching)
				if steps != nil {
					t.Fatalf("malformed cycle produced steps: %v", steps)
				}
			}
		})
	}
}

// TestBlossomExpansionRestoresEntryAndContinuation verifies a non-base entry path.
// The physical 3->2->1->0->4 forest path must be restored with alternating labels.
// Implementation:
//   - Stage 1-3: Grow into a contracted triangle through vertex two, expand it and inspect every restored forest node.
//
// Behavior highlights:
//   - Restores path 3-2-1-0-4 with alternating labels and unchanged mates.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - Unexpected expansion or ownership failure terminates the test.
//
// Determinism:
//   - Fixed entry, base and continuation IDs.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - This verifies forest topology, not a weighted dual certificate.
//
// AI-Hints:
//   - Entry child and base child must not be conflated.
func TestBlossomExpansionRestoresEntryAndContinuation(t *testing.T) {
	e, s, node, parent, continuation := coverageInnerTriangle(t)
	beforeMate, beforeEdge := slices.Clone(s.Mate), slices.Clone(s.MateEdge)
	requireInvariantOK(t, match.ExpandForTest(e, node))
	if s.Active[node] || s.Cycles[node] != nil || s.Members[node] != nil || s.Base[node] != match.NoVertexForTest {
		t.Fatal("released blossom retained active storage")
	}
	for _, vertex := range []int{0, 1, 2} {
		if !s.Active[vertex] || s.InBlossom[vertex] != vertex || s.TreeRoot[vertex] != 3 {
			t.Fatalf("restored child %d lost ownership or root", vertex)
		}
	}
	if s.Label[2] != match.InnerForTest || s.Parent[2] != 3 || s.LabelEdge[2] != parent ||
		s.Label[1] != match.OuterForTest || s.Parent[1] != 2 || s.LabelEdge[1] != invariantEdgeID(t, e, 1, 2) ||
		s.Label[0] != match.InnerForTest || s.Parent[0] != 1 || s.LabelEdge[0] != invariantEdgeID(t, e, 0, 1) ||
		s.Label[4] != match.OuterForTest || s.Parent[4] != 0 || s.LabelEdge[4] != continuation || s.TreeRoot[4] != 3 {
		t.Fatalf("restored forest parents=%v labels=%v edges=%v roots=%v", s.Parent, s.Label, s.LabelEdge, s.TreeRoot)
	}
	if !slices.Equal(s.Mate, beforeMate) || !slices.Equal(s.MateEdge, beforeEdge) {
		t.Fatal("forest expansion changed committed matching")
	}
}

// TestBlossomExpansionPropagatesStructuralFailures checks entry, continuation and restoration.
// A failed inner expansion must not modify committed pairs, even if topology is partially restored.
// Implementation:
//   - Stage 1-3: Prepare a genuine inner triangle, corrupt entry lookup, continuation multiplicity, parity or member storage, then expand.
//
// Behavior highlights:
//   - No failed structural restoration changes committed mates.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching from the original expansion stage.
//
// Determinism:
//   - Fresh engine for each corruption; fixed outer root and continuation.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - Do not reuse the engine after a late failure: expansion is not a transactional forest operation.
//
// AI-Hints:
//   - Keep the old parent edge valid when testing a deeper entry-child or parity failure.
func TestBlossomExpansionPropagatesStructuralFailures(t *testing.T) {
	for _, name := range []string{"expand-wrapper", "singleton", "entry-child-absent", "second-continuation", "no-alternating-path", "foreign-member"} {
		t.Run(name, func(t *testing.T) {
			e, s, node, _, _ := coverageInnerTriangle(t)
			target := node
			switch name {
			case "expand-wrapper":
				s.Parent[node] = match.NoNodeForTest
			case "singleton":
				target = 0
			case "entry-child-absent":
				// The contracted node still owns vertex two, but no cycle child represents it.
				index, err := match.CycleChildIndexContainingVertexForTest(e, node, 2)
				requireInvariantOK(t, err)
				old := s.Cycles[node][index]
				s.Cycles[node][index] = match.NewBlossomCycleStepForTest(5, old.EdgeToNextForTest(), old.VertexToNextForTest(), old.NextVertexForTest())
			case "second-continuation":
				s.Parent[5] = node
				s.Label[5] = match.OuterForTest
				s.LabelEdge[5] = invariantEdgeID(t, e, 0, 5)
				s.TreeRoot[5] = 3
			case "no-alternating-path":
				requireInvariantOK(t, match.ClearMatchedEdgeForTest(e, invariantEdgeID(t, e, 1, 2)))
			case "foreign-member":
				s.Members[1] = append(s.Members[1], len(s.Mate))
			}
			beforeMate, beforeEdge := slices.Clone(s.Mate), slices.Clone(s.MateEdge)
			var err error
			if name == "expand-wrapper" {
				err = match.ExpandForTest(e, target)
			} else {
				err = match.ExpandInnerBlossomInForestForTest(e, target)
			}
			mustErrorIs(t, err, match.ErrInvalidMatching)
			if !slices.Equal(s.Mate, beforeMate) || !slices.Equal(s.MateEdge, beforeEdge) {
				t.Fatal("failed expansion changed committed matching")
			}
		})
	}
}

// TestBlossomInnerExpansionParityPredicate checks the exact forest parity law.
// The entry and base are inner; internal offsets alternate matched then unmatched.
// Implementation:
//   - Stage 1-3: Compute the exact valid entry-to-base indices, exercise parity alternatives and then check direction selection.
//
// Behavior highlights:
//   - The incoming edge is unmatched, the first internal edge matched, and the continuation matched.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - False for invalid predicates; ErrInvalidMatching for absent valid direction or malformed index path.
//
// Determinism:
//   - Fixed three-child triangle; forward-before-backward selection.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - This checks inner-forest parity, not full augmenting path parity.
//
// AI-Hints:
//   - An odd count of internal edges cannot finish at an inner base child.
func TestBlossomInnerExpansionParityPredicate(t *testing.T) {
	e, s, node, parent, continuation := coverageInnerTriangle(t)
	entry, err := match.CycleChildIndexContainingVertexForTest(e, node, 2)
	requireInvariantOK(t, err)
	base, err := match.BaseChildIndexForTest(e, node)
	requireInvariantOK(t, err)
	middle, err := match.CycleChildIndexContainingVertexForTest(e, node, 1)
	requireInvariantOK(t, err)
	valid := []int{entry, middle, base} // U(parent), M(2-1), U(1-0), M(continuation).
	if !match.InnerExpansionPathValidForTest(e, node, valid, parent, continuation, true) {
		t.Fatal("valid alternating expansion path rejected")
	}
	for _, tc := range []struct {
		name                 string
		path                 []int
		parent, continuation int
	}{
		{"empty", nil, parent, continuation},
		{"odd-internal-edge-count", []int{entry, base}, parent, continuation},
		{"matched-parent", valid, continuation, continuation},
		{"invalid-index", []int{entry, -1, base}, parent, continuation},
		{"wrong-parity", []int{base, middle, entry}, parent, continuation},
		{"missing-continuation", valid, parent, match.NoEdgeForTest},
		{"unmatched-continuation", valid, parent, parent},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if match.InnerExpansionPathValidForTest(e, node, tc.path, tc.parent, tc.continuation, true) {
				t.Fatalf("invalid inner path admitted: %v", tc.path)
			}
		})
	}
	chosen, err := match.ChooseInnerExpansionPathForTest(e, node, entry, base, parent, continuation, true)
	requireInvariantOK(t, err)
	if !slices.Equal(chosen, valid) {
		t.Fatalf("selected path=%v want=%v", chosen, valid)
	}
	chosen, err = match.ChooseInnerExpansionPathForTest(e, node, entry, base, continuation, continuation, true)
	mustErrorIs(t, err, match.ErrInvalidMatching)
	if chosen != nil {
		t.Fatalf("matched parent returned expansion path: %v", chosen)
	}
	chosen, err = match.ChooseInnerExpansionPathForTest(e, node, -1, base, parent, continuation, true)
	mustErrorIs(t, err, match.ErrInvalidMatching)
	if chosen != nil {
		t.Fatalf("invalid entry returned expansion path: %v", chosen)
	}
	// A valid node ID without its odd-cycle metadata is not a traversable cycle.
	s.Cycles[node] = nil
	chosen, err = match.CycleIndexPathForTest(e, node, entry, base, true)
	mustErrorIs(t, err, match.ErrInvalidMatching)
	if chosen != nil {
		t.Fatalf("missing cycle returned index path: %v", chosen)
	}
}

// TestBlossomRedirectRejectsMissingBoundaryOwnership checks descendant rewiring.
// A forest descendant may only be redirected through an edge entering the new blossom.
// Implementation:
//   - Stage 1-3: Contract a real triangle, test an invalid target, then attach a descendant with a foreign physical edge.
//
// Behavior highlights:
//   - A failed boundary orientation does not publish the descendant parent rewrite.
//
// Inputs:
//   - t: owning external test; fixtures are local to the test or subtest.
//
// Returns:
//   - No value; assertions enforce the stated invariant.
//
// Errors:
//   - ErrInvalidMatching from target admission or edge orientation.
//
// Determinism:
//   - Fixed descendant three and contracted triangle.
//
// Complexity:
//   - Constant-size fixtures; the called production operation retains its original complexity.
//
// Notes:
//   - The assertion is limited to the descendant whose boundary fails.
//
// AI-Hints:
//   - Do not redirect using parent IDs alone; the physical edge must enter the blossom.
func TestBlossomRedirectRejectsMissingBoundaryOwnership(t *testing.T) {
	e, s, node := contractedTriangle(t)
	mustErrorIs(t, match.RedirectForestThroughContractedBlossomForTest(e, 0), match.ErrInvalidMatching)
	s.Parent[3] = 1
	s.LabelEdge[3] = invariantEdgeID(t, e, 3, 4) // Neither endpoint belongs to the contracted triangle.
	s.TreeRoot[3] = 0
	mustErrorIs(t, match.RedirectForestThroughContractedBlossomForTest(e, node), match.ErrInvalidMatching)
	if s.Parent[3] != 1 {
		t.Fatalf("invalid boundary published parent=%d", s.Parent[3])
	}
}

// TestBlossomExpansionChecksOffPathChildren protects the restoration phase.
// Entering the base needs no internal edges, but every hidden child must still be restored safely.
// Implementation:
//   - Stage 1: Grow into the base of a real contracted triangle with one matched continuation.
//   - Stage 2: Corrupt a single off-path child descriptor.
//   - Stage 3: Require expansion failure without changing the committed mate relation.
//
// Behavior highlights:
//   - A neutral entry-to-base path does not waive validation of the other cycle children.
//
// Inputs:
//   - t: external test owner; fresh six-vertex state per subtest.
//
// Returns:
//   - No value; verifies the original ErrInvalidMatching and preserved pairs.
//
// Errors:
//   - ErrInvalidMatching for an out-of-range restored child or a continuation hidden in the cycle.
//
// Determinism:
//   - Fixed base zero, parent three and matched outer continuation four.
//
// Complexity:
//   - Constant fixture; production expansion scans all cycle children.
//
// Notes:
//   - A failed expansion may already have changed forest metadata; discard that engine.
//
// AI-Hints:
//   - Test an off-path child, otherwise entry/base discovery may reject the state earlier.
func TestBlossomExpansionChecksOffPathChildren(t *testing.T) {
	for _, name := range []string{"out-of-range-child", "continuation-as-child"} {
		t.Run(name, func(t *testing.T) {
			e, s, node := contractedTriangle(t)
			continuation := invariantEdgeID(t, e, 0, 4)
			requireInvariantOK(t, match.SetMatchedEdgeForTest(e, continuation))
			match.ResetForestForTest(e)
			match.AssignOuterRootForTest(e, 3)
			parent := invariantEdgeID(t, e, 0, 3)
			grow := match.NewBlossomEventForTest(match.EventGrowForTest, parent, 3, node, 3, 0)
			requireInvariantOK(t, match.GrowForTest(e, grow))
			index, err := match.CycleChildIndexContainingVertexForTest(e, node, 2)
			requireInvariantOK(t, err)
			old := s.Cycles[node][index]
			child := len(s.Active)
			if name == "continuation-as-child" {
				child = 4 // The outer continuation must not be reactivated as an unlabeled cycle child.
			}
			s.Cycles[node][index] = match.NewBlossomCycleStepForTest(child, old.EdgeToNextForTest(), old.VertexToNextForTest(), old.NextVertexForTest())
			beforeMate, beforeEdge := slices.Clone(s.Mate), slices.Clone(s.MateEdge)
			mustErrorIs(t, match.ExpandForTest(e, node), match.ErrInvalidMatching)
			if !slices.Equal(s.Mate, beforeMate) || !slices.Equal(s.MateEdge, beforeEdge) {
				t.Fatal("failed restoration changed committed matching")
			}
		})
	}
}
