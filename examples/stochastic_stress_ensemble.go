//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Reproducible collateral stress comparison: model endpoint scenarios under
// GBM versus compensated Merton jumps, with separately sampled historical
// blocks. Monte Carlo returns paired scenario observables by logical path ID;
// worker count must not change moments. Model parameters are illustrative and
// not fitted to live markets; empirical resampling is not the parametric model.
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/numeric/stats"
	"github.com/lvlath/go/stochastic/bootstrap"
	"github.com/lvlath/go/stochastic/gbm"
	"github.com/lvlath/go/stochastic/jumpdiffusion"
	"github.com/lvlath/go/stochastic/montecarlo"
	"github.com/lvlath/go/stochastic/rng"
)

type stressSampler struct {
	base gbm.Parameters
	jump jumpdiffusion.Parameters
	grid gbm.TimeGrid
	seed uint64
}

// Dimension declares the two loss channels before the driver admits the job.
func (stressSampler) Dimension() int { return 2 }

var _ montecarlo.Sampler = stressSampler{}

func (s stressSampler) Sample(ctx context.Context, id uint64, random rng.RNG) ([]float64, error) {
	// Independent logical streams for the distinct model arms. The driver
	// supplies the GBM stream; the jump arm uses a fixed separate seed domain.
	g, err := gbm.Simulate(ctx, s.base, s.grid, random)
	if err != nil {
		return nil, err
	}
	j, err := jumpdiffusion.SimulateSeeded(ctx, s.jump, s.grid, s.seed, id)
	if err != nil {
		return nil, err
	}
	if !g.Complete || !j.Complete {
		return nil, fmt.Errorf("partial maturity")
	}
	return []float64{math.Max(0, s.base.Initial-g.Values[len(g.Values)-1]), math.Max(0, s.base.Initial-j.Values[len(j.Values)-1])}, nil
}
func run() error {
	ctx := context.Background()
	base := gbm.Parameters{Initial: 100, Drift: .03, Volatility: .22, Unit: gbm.TimeYears}
	grid := gbm.TimeGrid{Values: []float64{0, .05, .25, .5, 1}, Unit: gbm.TimeYears}
	model := jumpdiffusion.Parameters{Diffusion: base, Intensity: 2, LogJumpMean: -.2, LogJumpStdDev: .1, Convention: jumpdiffusion.Compensated}
	sample := stressSampler{base: base, jump: model, grid: grid, seed: 2027}
	a, err := montecarlo.RunWithQuantiles(ctx, montecarlo.Plan{Paths: 256, Seed: 2026, Workers: 1}, []float64{0.95}, sample)
	if err != nil {
		return err
	}
	b, err := montecarlo.RunWithQuantiles(ctx, montecarlo.Plan{Paths: 256, Seed: 2026, Workers: 4}, []float64{0.95}, sample)
	if err != nil {
		return err
	}
	if !a.Complete || !b.Complete || len(a.Mean) != 2 || len(b.Mean) != 2 || a.Completed != a.Requested || b.Completed != b.Requested || a.Completed != 256 {
		return fmt.Errorf("incomplete ensemble")
	}
	for i := range a.Mean {
		if math.Float64bits(a.Mean[i]) != math.Float64bits(b.Mean[i]) || math.Float64bits(a.MeanStandardError[i]) != math.Float64bits(b.MeanStandardError[i]) || math.Float64bits(a.SampleVariance[i]) != math.Float64bits(b.SampleVariance[i]) || a.Mean[i] < 0 {
			return fmt.Errorf("worker-count drift")
		}
	}
	// A zero-intensity replay must be exactly GBM for identical logical draws.
	model.Intensity = 0
	f := rng.NewFactory()
	g, err := gbm.Simulate(ctx, base, grid, f.Stream(8, 17))
	if err != nil {
		return err
	}
	j, err := jumpdiffusion.Simulate(ctx, model, grid, f.Stream(8, 17))
	if err != nil {
		return err
	}
	if !g.Complete || !j.Complete || len(g.Values) != len(j.Values) {
		return fmt.Errorf("zero jump incomplete")
	}
	for i, x := range g.Values {
		if math.Float64bits(x) != math.Float64bits(j.Values[i]) {
			return fmt.Errorf("zero jump drift")
		}
	}
	history := []float64{.01, .02, -.01, -.04, -.03, .01, .02, .03, -.01, .01, .02, -.02}
	r, err := bootstrap.SampleIndices(ctx, len(history), bootstrap.Plan{Kind: bootstrap.MovingBlocks, Length: len(history), BlockLength: 3, Replicates: 64, Seed: 123})
	if err != nil {
		return err
	}
	peaks := make([]float64, r.Completed)
	for i, row := range r.Indices {
		for _, index := range row {
			if index < 0 || index >= len(history) {
				return fmt.Errorf("invalid source index")
			}
			peaks[i] = math.Max(peaks[i], -history[index])
		}
	}
	report, err := stats.SummarizePopulation(peaks)
	if err != nil {
		return err
	}
	if len(peaks) != 64 || report.Min < 0 || report.Max > .04 {
		return fmt.Errorf("bootstrap stress bounds")
	}
	fmt.Printf("parametric paths=%d arms=%d seed=%d\n", b.Completed, sample.Dimension(), b.Seed)
	fmt.Printf("model assumptions: S0=%.2f horizon=%.2f years drift=%.3f volatility=%.3f jump intensity=%.1f\n", base.Initial, grid.Values[len(grid.Values)-1], base.Drift, base.Volatility, sample.jump.Intensity)
	fmt.Println("model           mean loss    mean SE    p95 loss")
	for i, name := range []string{"GBM", "Merton"} {
		qa, err := a.Quantiles.At(0, i)
		if err != nil {
			return err
		}
		qb, err := b.Quantiles.At(0, i)
		if err != nil {
			return err
		}
		if math.Float64bits(qa) != math.Float64bits(qb) || qb < 0 {
			return fmt.Errorf("quantile replay mismatch")
		}
		fmt.Printf("%-12s %12.4f %10.4f %11.4f\n", name, b.Mean[i], b.MeanStandardError[i], qb)
	}
	fmt.Printf("zero-intensity replay: GBM=%v Merton=%v\n", g.Values, j.Values)
	fmt.Printf("historical block stress: replicates=%d mean peak loss=%.4f%% min=%.4f%% max=%.4f%%\n", r.Completed, 100*report.Mean, 100*report.Min, 100*report.Max)
	fmt.Printf("first resampled positions=%v peak loss=%.4f%%\n", r.Indices[0], 100*peaks[0])
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	// Expected output lines:
	// parametric paths=256 arms=2 seed=2026
}
