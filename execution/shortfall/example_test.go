// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package shortfall_test

import (
	"context"
	"fmt"

	"github.com/lvlath/go/execution/shortfall"
	"github.com/lvlath/go/market/impact"
)

// report prints cost readiness without substituting zeros for absent evidence.
func report(o impact.Order, f []shortfall.Fill, x shortfall.Options) {
	r, e := shortfall.Measure(context.Background(), o, f, x)
	if e != nil {
		fmt.Println(e)
		return
	}
	fmt.Printf("known=%d residual=%d residualKnown=%t missingFees=%d pending=%t incomplete=%t\n", r.KnownLots, r.ResidualLots, r.ResidualKnown, r.MissingFeeLots, r.Pending, r.Incomplete)
	fmt.Printf("price=%s fees=%s opportunity=%s total=%s\n", ratText(r.PriceAtoms), ratText(r.FeeAtoms), ratText(r.OpportunityAtoms), ratText(r.TotalAtoms))
}

// ExampleMeasure_complete shows a completed twelve-fill inventory rebalance without a terminal quote.
func ExampleMeasure_complete() {
	o, f, x := ledger(12, false)
	o.Lots = 12
	x.HasEndQuote = false
	x.EndQuote = impact.Quote{}
	report(o, f, x)
	// Output:
	// known=12 residual=0 residualKnown=true missingFees=0 pending=false incomplete=false
	// price=66 fees=0 opportunity=0 total=66
}

// ExampleMeasure_partial shows a partial buy with signed venue charges and an independently confirmed residual.
func ExampleMeasure_partial() {
	o, f, x := ledger(12, false)
	f[0].FeeAtoms = -3
	report(o, f, x)
	// Output:
	// known=12 residual=3 residualKnown=true missingFees=0 pending=false incomplete=false
	// price=66 fees=-2 opportunity=24 total=88
}

// ExampleMeasure_rejected values a certified zero-fill intention, not a missing journal.
func ExampleMeasure_rejected() {
	o, _, x := ledger(12, false)
	report(o, nil, x)
	// Output:
	// known=0 residual=15 residualKnown=true missingFees=0 pending=false incomplete=false
	// price=0 fees=0 opportunity=120 total=120
}

// ExampleMeasure_delayed separates known executions from a still-open horizon.
func ExampleMeasure_delayed() {
	o, f, x := ledger(12, false)
	f[11].AvailableNS = 24
	x.CutNS = 19
	x.Complete = false
	x.HasEndQuote = false
	x.EndQuote = impact.Quote{}
	report(o, f[:11], x)
	// Output:
	// known=11 residual=0 residualKnown=false missingFees=0 pending=true incomplete=true
	// price=62 fees=-1 opportunity=unknown total=unknown
}

// ExampleMeasure_unknownFee retains known price and residual cost while a fee is unavailable.
func ExampleMeasure_unknownFee() {
	o, f, x := ledger(12, false)
	f[2].FeeKnown = false
	f[2].FeeAtoms = 0
	report(o, f, x)
	// Output:
	// known=12 residual=3 residualKnown=true missingFees=1 pending=false incomplete=false
	// price=66 fees=unknown opportunity=24 total=unknown
}
