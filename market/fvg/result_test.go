// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package fvg_test anchors the nilable and independent-ownership result contract.
// A missing result and an empty successful history are different protocol states.
package fvg_test

import (
	"context"
	"math"
	"testing"

	"github.com/lvlath/go/market/fvg"
)

// TestFVG_ResultNilable verifies the exact pointer semantics of core.Nilable.
// The structural interface matches core.Nilable without importing graph infrastructure.
func TestFVG_ResultNilable(t *testing.T) {
	var absent *fvg.Result
	var nilable interface{ IsNil() bool } = absent
	if nilable == nil || !nilable.IsNil() || absent.Clone() != nil {
		t.Fatal("typed-nil result must be safe and remain absent when cloned")
	}
	// A user-created zero value is a non-nil pointer, not proof of a completed scan.
	zero := &fvg.Result{}
	if zero.IsNil() || zero.Clone().IsNil() || zero.Clone().Gaps != nil {
		t.Fatal("zero result clone must preserve nil Gaps without changing pointer nilability")
	}
	for n := 0; n < 3; n++ {
		p := make([]float64, n)
		result, err := fvg.DetectResult(context.Background(), p, p, fvg.Options{})
		mustSucceed(t, err)
		nilable = result
		if nilable.IsNil() || result.BarCount != n || result.Gaps == nil || len(result.Gaps) != 0 {
			t.Fatalf("successful short history is not absent: %+v", result)
		}
		cloned := result.Clone()
		if cloned == result || cloned.IsNil() || cloned.BarCount != n {
			t.Fatal("empty result clone must be a distinct value")
		}
		equal(t, cloned.Gaps, result.Gaps)
	}
}

// TestFVG_ResultClone verifies bit-preserving copies and independent mutation in both directions.
// It also guards against retaining a large source array through an empty clone.
func TestFVG_ResultClone(t *testing.T) {
	p := []float64{math.Copysign(0, -1), 0, 1, 2, -1, -2}
	opts := fvg.Options{MinimumWidth: math.Copysign(0, -1)}
	original, err := fvg.DetectResult(context.Background(), p, p, opts)
	mustSucceed(t, err)
	want := oracle(p, p, opts.MinimumWidth)
	clone := original.Clone()
	if clone == original || clone.BarCount != len(p) || math.Float64bits(clone.Options.MinimumWidth) != math.Float64bits(opts.MinimumWidth) {
		t.Fatalf("cloned provenance differs: %+v", clone)
	}
	equal(t, clone.Gaps, want)
	// Mutate caller data after publication: neither result may retain input storage.
	p[0] = 500
	equal(t, original.Gaps, want)
	equal(t, clone.Gaps, want)
	// Mutate the copy and the source independently; neither may affect the other.
	clone.Gaps[0].Lower = -100
	clone.Options.MinimumWidth = 10
	equal(t, original.Gaps, want)
	original.Gaps[1].Upper = 200
	if clone.Gaps[1] != want[1] || math.Float64bits(original.Options.MinimumWidth) != math.Float64bits(opts.MinimumWidth) {
		t.Fatal("clone and original share mutable state")
	}
	// The zero-length copy must not pin a caller-provided backing array.
	empty := &fvg.Result{Gaps: make([]fvg.Gap, 0, 1024)}
	copied := empty.Clone()
	if copied.Gaps == nil || cap(copied.Gaps) != 0 {
		t.Fatal("empty clone must be non-nil without retaining source capacity")
	}
}
