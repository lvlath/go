// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package shortfall_test

import (
	"context"
	"math/big"
	"testing"

	"github.com/lvlath/go/market/impact"
)

// TestImpactIdentity compares the filled-only cohort, not residual or fee cost.
func TestImpactIdentity(t *testing.T) {
	for _, side := range []impact.Side{impact.Buy, impact.Sell} {
		o, f, x := ledger(256, true)
		o.Side = side
		rows := make([]impact.Fill, len(f))
		for i, v := range f {
			rows[i] = impact.Fill{Sequence: v.Sequence, EventNS: v.EventNS, AvailableNS: v.AvailableNS, PriceTick: v.PriceTick, Lots: v.Lots}
		}
		r := measure(t, o, f, x)
		a, e := impact.Measure(context.Background(), o, rows, impact.Options{HorizonNS: 10, MaxAgeNS: x.MaxAgeNS, CutNS: x.CutNS})
		if e != nil || a == nil || a.CostAll == nil {
			t.Fatalf("impact: %v", e)
		}
		den := new(big.Rat).Mul(uRat(x.AtomsPerTickLot), uRat(r.KnownLots))
		cost := new(big.Rat).Quo(r.PriceAtoms, den)
		if cost.Cmp(a.CostAll) != 0 {
			t.Fatalf("cost %s != %s", cost, a.CostAll)
		}
	}
}
