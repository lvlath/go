//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Causal volatility and momentum monitor for a finalized, fixed-cadence market feed.
// The synthetic history includes a quiet regime, shock, and recovery. Compare a
// close only with the preceding Donchian band; EMA/ATR/Keltner/Bollinger/RSI/MACD
// features are current-inclusive and only available when their masks are ready.
// A signal is a descriptive feature, never a fill or claim of future profit.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/indicators/atr"
	"github.com/lvlath/go/indicators/bbands"
	"github.com/lvlath/go/indicators/donchian"
	"github.com/lvlath/go/indicators/ema"
	"github.com/lvlath/go/indicators/keltner"
	"github.com/lvlath/go/indicators/macd"
	"github.com/lvlath/go/indicators/rsi"
)

func run() error {
	ctx := context.Background()
	const n = 48
	h, l, c := make([]float64, n), make([]float64, n), make([]float64, n)
	for i := range c {
		c[i] = 100 + float64(i%4)*0.25
		if i >= 24 {
			c[i] += 8
		}
		if i >= 36 {
			c[i] -= 3
		}
		h[i] = c[i] + 0.5
		l[i] = c[i] - 0.5
	}
	e, err := ema.ComputeSMA(ctx, c, 5)
	if err != nil {
		return err
	}
	a, err := atr.ComputePeriod(ctx, h, l, c, 3)
	if err != nil {
		return err
	}
	k, err := keltner.ComputeSMA(ctx, h, l, c, 5, 3, 2)
	if err != nil {
		return err
	}
	b, err := bbands.ComputePopulation(ctx, c, 5, 2)
	if err != nil {
		return err
	}
	d, err := donchian.ComputeExcludeCurrent(ctx, h, l, 5)
	if err != nil {
		return err
	}
	r, err := rsi.ComputePeriod(c, 7)
	if err != nil {
		return err
	}
	m, err := macd.ComputeDefault(c)
	if err != nil {
		return err
	}
	joint, breakouts := 0, 0
	for i := range c {
		if k.Valid[i] != (e.Valid[i] && a.Valid[i]) {
			return fmt.Errorf("Keltner mask at %d", i)
		}
		if k.Valid[i] && (k.Middle[i] != e.Values[i] || k.Upper[i] != math.FMA(2, a.ATR[i], e.Values[i]) || k.Lower[i] != math.FMA(-2, a.ATR[i], e.Values[i])) {
			return fmt.Errorf("Keltner component parity at %d", i)
		}
		if d.Valid[i] && c[i] > d.Upper[i] {
			breakouts++
		}
		if b.Valid[i] && k.Valid[i] && d.Valid[i] && r.Valid[i] && m.Line.Valid[i] && m.Signal.Valid[i] {
			joint++
			if r.Values[i] < 0 || r.Values[i] > 100 {
				return fmt.Errorf("RSI domain")
			}
		}
	}
	if !d.Valid[24] || c[24] <= d.Upper[24] || breakouts != 1 || joint != 15 {
		return fmt.Errorf("unexpected readiness/breakouts %d/%d", joint, breakouts)
	}
	fmt.Printf("closed observations=%d prior-range breakouts=%d jointly ready=%d\n", n, breakouts, joint)
	fmt.Println("bar  close    prior high  EMA      ATR      BB upper KC upper RSI      MACD histogram")
	for i := range c {
		if !d.Valid[i] || !b.Valid[i] || !k.Valid[i] || !r.Valid[i] {
			continue
		}
		histogram := "NA"
		if m.Histogram.Valid[i] {
			histogram = fmt.Sprintf("%.4f", m.Histogram.Values[i])
		}
		fmt.Printf("%3d %7.2f %11.2f %8.3f %8.3f %8.3f %8.3f %8.3f %s\n", i, c[i], d.Upper[i], e.Values[i], a.ATR[i], b.Upper[i], k.Upper[i], r.Values[i], histogram)
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Expected output lines:
	// closed observations=48 prior-range breakouts=1 jointly ready=15
}
