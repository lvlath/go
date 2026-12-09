// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package montecarlo_test verifies the private prefix's defensive matrix contract.
// Valid prefix ownership and shape remain covered through the public Run facade.
package montecarlo_test

import (
	"math"
	"testing"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/stochastic/montecarlo"
)

// TestPrefixTypedNilMatrixContract exercises every nil-receiver matrix operation.
// The interface is present, but its private pointer must report absence safely.
// Implementation: obtain a test-build typed nil and invoke its public interfaces.
// Behavior highlights: nil dimensions are zero; no read, write or clone may panic.
// Inputs: typed-nil prefixMatrix as matrix.Matrix.
// Returns: no value; each nilability or sentinel violation fails the test.
// Errors: At and Set classify the absent receiver as ErrOutOfRange.
// Determinism: fixed nil state, no worker or storage operation.
// Complexity: Time O(1), Space O(1).
// Notes: a normal Run with Completed=0 publishes a genuinely nil Samples field.
// AI-Hints: interface equality is not a typed-nil detector; consult IsNil.
func TestPrefixTypedNilMatrixContract(t *testing.T) {
	prefix := montecarlo.NilPrefixMatrixForTest()
	if prefix == nil {
		t.Fatal("fixture must preserve a typed nil inside matrix.Matrix")
	}
	mustNilState(t, prefix, true, "typed-nil prefix")
	mustEqualInt(t, prefix.Rows(), 0, "nil rows")
	mustEqualInt(t, prefix.Cols(), 0, "nil columns")
	value, err := prefix.At(0, 0)
	mustErrorIs(t, err, matrix.ErrOutOfRange)
	if value != 0 {
		t.Fatalf("nil read returned %g instead of zero", value)
	}
	mustErrorIs(t, prefix.Set(0, 0, 1), matrix.ErrOutOfRange)
	if clone := prefix.Clone(); clone != nil {
		t.Fatal("nil receiver Clone must return a genuinely nil interface")
	}
}

// TestPrefixCloneInvalidShapeAndOwner rejects incomplete private clone artifacts.
// Invalid dimensions and insufficient owner extent exercise distinct failure stages.
// Implementation: construct small isolated fixtures with a bad shape or read error.
// Behavior highlights: Clone cannot return an error, so nil is its failure marker.
// Inputs: negative/overflowing shapes, nil owner, and owner smaller than its prefix.
// Returns: no value; any clone of a malformed fixture fails the test.
// Errors: constructor or Dense read failures are represented by nil Clone output.
// Determinism: explicit dimensions and row-major copying; no scheduling dependency.
// Complexity: O(1) fixture storage, including the rejected oversized product.
// Notes: valid public prefixes cannot have these states after preflight and reduction.
// AI-Hints: use rejected products, not huge valid allocations, to test constructor failure.
func TestPrefixCloneInvalidShapeAndOwner(t *testing.T) {
	owner, err := matrix.NewDense(1, 1) // Small, finite, owning matrix.
	if err != nil {
		t.Fatal(err)
	}
	if err := owner.Set(0, 0, 17); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name       string
		owner      *matrix.Dense
		rows, cols int
	}{
		{"negative-shape", owner, -1, 1},
		{"overflowing-shape", owner, math.MaxInt, 2},
		{"nil-owner", nil, 1, 1},
		{"short-owner", owner, 2, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prefix := montecarlo.PrefixMatrixForTest(tc.owner, tc.rows, tc.cols)
			if clone := prefix.Clone(); clone != nil {
				t.Fatal("Clone published a matrix after an invalid shape or failed owner read")
			}
			mustMatrixBits(t, owner, 0, 0, 17) // The valid backing cell must remain unchanged.
		})
	}
}

// TestPrefixCloneRejectsNonfiniteOwnerPolicy tests the real Dense write rejection.
// A distance-policy owner can hold positive infinity, unlike the finite clone target.
// Implementation: copy a valid first cell and then encounter a permitted owner +Inf.
// Behavior highlights: the target's default finite policy rejects the second cell.
// Inputs: one row with two columns in a permissive, test-owned Dense.
// Returns: no value; a partially initialized clone must never be returned.
// Errors: the failed target write is represented by nil Clone output.
// Determinism: the nonfinite cell follows a valid cell in row-major order.
// Complexity: Time O(1), Space O(1) for this small fixture.
// Notes: Run creates strict finite owners; this fixture tests the defensive copy boundary.
// AI-Hints: use the actual matrix numeric option, not unsafe storage mutation or a fake backend.
func TestPrefixCloneRejectsNonfiniteOwnerPolicy(t *testing.T) {
	// A distance matrix intentionally admits positive infinity as an absence value.
	owner, err := matrix.NewPreparedDense(1, 2, matrix.WithAllowInfDistances())
	if err != nil {
		t.Fatal(err)
	}
	if err := owner.Set(0, 0, 9); err != nil {
		t.Fatal(err)
	}
	if err := owner.Set(0, 1, math.Inf(1)); err != nil {
		t.Fatalf("distance-policy fixture must admit positive infinity: %v", err)
	}
	prefix := montecarlo.PrefixMatrixForTest(owner, 1, 2)
	mustMatrixBits(t, prefix, 0, 0, 9)
	mustMatrixBits(t, prefix, 0, 1, math.Inf(1))
	if clone := prefix.Clone(); clone != nil {
		t.Fatal("strict clone accepted an infinite cell or published a partial matrix")
	}
	mustMatrixBits(t, owner, 0, 0, 9)
	mustMatrixBits(t, owner, 0, 1, math.Inf(1))
}
