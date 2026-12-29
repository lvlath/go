// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package kalman_test demonstrates causal filtering in reproducible workflows.
// All observations below are engineered in physical units, not claimed market
// or telemetry history. The examples deliberately keep source clocks external.
package kalman_test

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/econometrics/kalman"
)

// examplePosterior reads a successful public result without exposing state arrays.
// Every example handles errors explicitly and commits only an admitted posterior.
func examplePosterior(r *kalman.Result) (*kalman.State, *kalman.Initial, error) {
	s, err := r.Posterior()
	if err != nil {
		return nil, nil, err
	}
	cp, err := s.Snapshot()
	return s, cp, err
}

// ExampleStep_dynamicBeta demonstrates a changing zero-intercept XRP/BTC exposure.
//
// Scenario:
//   - Sixteen synchronized hourly log-return pairs, expressed in basis points,
//     contain a transition from high to lower XRP sensitivity.
//   - A missing interval retains its model index and only propagates uncertainty.
//   - The process standard deviation is 0.08 beta units per step; measurement
//     standard deviation is 4 basis points. Parameters are fixed before replay.
//
// Process:
//   - Convert basis points to decimal returns at the boundary.
//   - Assimilate BTC and XRP only when both are available for the same interval.
//   - Consume beta(t) and its uncertainty; the next pair is used later to score
//     the already stored beta, not to revise the earlier decision.
//
// Use case: exposure surveillance and research on hedge stability, not order
// permission. The complete fixture is deterministic and intentionally synthetic.
// Both residual series use identical matured pairs; turnover excludes missing decisions.
// The cost proxy is not a realized execution ledger.
func ExampleStep_dynamicBeta() {
	ctx := context.Background()
	btc := []float64{18, -24, 31, -16, 9, 27, -35, 22, 14, -30, 25, -19, 33, -11, 21, -26}
	xrp := []float64{24, -31, 39, -20, 14, 35, -43, 28, 11, -22, 20, -14, 26, -9, 15, -18}
	s, err := kalman.StartScalar(ctx, -1, 1.1, .25)
	if err != nil {
		fmt.Println(err)
		return
	}
	// The baseline is frozen before the replay; it uses the same zero-intercept convention.
	const fixedBeta = 1.1
	const costPerUnitBP = 2.0 // Illustrative cost per unit change of hedge exposure.
	beta, lastHedge := fixedBeta, fixedBeta
	var ss, baselineSS, turnover float64
	count, missing := 0, 0
	for i := range btc {
		available := i != 7
		// The previous beta is frozen before this observation becomes available.
		if i > 0 && available && i-1 != 7 {
			residual := xrp[i] - beta*btc[i]
			ss += residual * residual
			fixedResidual := xrp[i] - fixedBeta*btc[i]
			baselineSS += fixedResidual * fixedResidual
			count++
		}
		h, z := btc[i]*1e-4, xrp[i]*1e-4
		if !available {
			h, z = 0, 0
			missing++
		}
		f := kalman.ScalarFrame{Index: int64(i), F: 1, Shift: 0, NoiseFactor: .08, H: h, R: .0004 * .0004, Z: z, Valid: available}
		r, e := kalman.StepScalar(ctx, s, f)
		if e != nil {
			fmt.Println(e)
			return
		}
		next, cp, e := examplePosterior(r)
		if e != nil {
			fmt.Println(e)
			return
		}
		s = next
		beta = cp.Mean[0]
		// A gap may move uncertainty, but cannot authorize an exposure change.
		if available {
			turnover += math.Abs(beta - lastHedge)
			lastHedge = beta
		}
		if i == 0 || i == 6 || i == 7 || i == 15 {
			fmt.Printf("hour=%02d updated=%t beta=%.4f sd=%.4f\n", i, r.Updated, beta, math.Sqrt(cp.Covariance[0]))
		}
	}
	fmt.Printf("pairs=%d gaps=%d next-interval RMS=%.3f bp\n", count, missing, math.Sqrt(ss/float64(count)))
	fmt.Printf("fixed-beta RMS=%.3f bp turnover=%.4f cost-proxy=%.3f bp\n", math.Sqrt(baselineSS/float64(count)), turnover, turnover*costPerUnitBP)
	// Output:
	// hour=00 updated=true beta=1.2957 sd=0.2035
	// hour=06 updated=true beta=1.2566 sd=0.0869
	// hour=07 updated=false beta=1.2566 sd=0.1181
	// hour=15 updated=true beta=0.7392 sd=0.1028
	// pairs=13 gaps=1 next-interval RMS=3.991 bp
	// fixed-beta RMS=6.987 bp turnover=0.8080 cost-proxy=1.616 bp
}

// ExampleStep_navigationDropout demonstrates a two-state constant-velocity
// localization filter during a tunnel/GNSS blackout.
//
// Scenario: a maintenance vehicle sends one position in meters each second;
// four consecutive receiver outages must not be interpreted as position zero.
// A non-diagonal process factor permits correlated position/velocity disturbances.
//
// Process: propagate [position, velocity] with a one-second transition, inspect
// the prior and the posterior, and report uncertainty during and after dropout.
// The application owns the GNSS timestamps and the independent safety gate.
func ExampleStep_navigationDropout() {
	ctx := context.Background()
	positions := []float64{2.1, 4.3, 6.0, 8.4, 10.1, 12.2, 0, 0, 0, 0, 21.9, 24.3, 26.5, 28.4, 30.0, 32.3}
	s, err := kalman.Start(ctx, kalman.Initial{Index: -1, Mean: []float64{0, 2}, Covariance: []float64{4, 0, 0, 1}})
	if err != nil {
		fmt.Println(err)
		return
	}
	// This engineering dashboard threshold is illustrative, not a safety certification.
	const maxPositionVariance = 1.0 // m²
	withheld, uncertain := 0, 0
	for i, z := range positions {
		available := i < 6 || i >= 10
		f := kalman.Frame{Index: int64(i), F: []float64{1, 1, 0, 1}, Shift: []float64{0, 0}, NoiseFactor: []float64{.10, 0, .05, .15}, H: []float64{1, 0}, R: []float64{.36}, Z: []float64{z}, Valid: []bool{available}}
		r, e := kalman.Step(ctx, s, f)
		if e != nil {
			fmt.Println(e)
			return
		}
		before, e := r.Prior()
		if e != nil {
			fmt.Println(e)
			return
		}
		a, e := before.Snapshot()
		if e != nil {
			fmt.Println(e)
			return
		}
		next, b, e := examplePosterior(r)
		if e != nil {
			fmt.Println(e)
			return
		}
		s = next
		// A predicted coordinate is useful for monitoring but is not a fresh fix.
		if !r.Updated || b.Covariance[0] > maxPositionVariance {
			withheld++
		}
		if b.Covariance[0] > maxPositionVariance {
			uncertain++
		}
		if i == 5 || i == 6 || i == 9 || i == 10 || i == 15 {
			fmt.Printf("second=%02d fix=%t prior=%.2fm position=%.2fm speed=%.2fm/s variance=%.3f\n", i, r.Updated, a.Mean[0], b.Mean[0], b.Mean[1], b.Covariance[0])
		}
	}
	fmt.Printf("withheld=%d high-variance=%d threshold=%.1fm²\n", withheld, uncertain, maxPositionVariance)
	// Output:
	// second=05 fix=true prior=12.21m position=12.20m speed=2.01m/s variance=0.204
	// second=06 fix=false prior=14.21m position=14.21m speed=2.01m/s variance=0.425
	// second=09 fix=false prior=20.22m position=20.22m speed=2.01m/s variance=2.338
	// second=10 fix=true prior=22.23m position=21.93m speed=1.95m/s variance=0.327
	// second=15 fix=true prior=32.21m position=32.26m speed=2.00m/s variance=0.192
	// withheld=4 high-variance=2 threshold=1.0m²
}

// ExampleStep_correlatedTemperature demonstrates shared-noise fusion of two
// calibrated temperature probes on a critical industrial cooling loop.
//
// Scenario: both probes share environmental disturbance, with variances
// 0.16 and 0.25 degree² and covariance 0.10 degree². Sixteen readings span
// gradual heating and intermittent single-probe maintenance.
//
// Process: keep the full covariance in every frame, remove unavailable rows
// and columns together, and consume gain and uncertainty in original units.
// The posterior is an estimate, not a replacement for a certified shutdown limit.
// A separate diagonal-R counterfactual demonstrates the uncertainty lost when
// shared sensor disturbance is ignored; the full model never uses that shortcut.
func ExampleStep_correlatedTemperature() {
	ctx := context.Background()
	a := []float64{71.8, 72.1, 72.3, 72.4, 72.7, 73.0, 73.2, 73.4, 73.5, 73.7, 74.1, 74.0, 74.3, 74.6, 74.9, 75.1}
	b := []float64{72.2, 72.3, 72.1, 72.8, 73.0, 73.2, 73.0, 73.7, 73.9, 74.0, 74.2, 74.5, 74.7, 74.8, 75.0, 75.4}
	s, err := kalman.Start(ctx, kalman.Initial{Index: -1, Mean: []float64{72}, Covariance: []float64{.5}})
	if err != nil {
		fmt.Println(err)
		return
	}
	// Run an independent counterfactual that incorrectly assumes sensor independence.
	// It is a diagnostic comparator only, never a fallback for the full model.
	diagonalModel, err := kalman.StartScalar(ctx, -1, 72, .5)
	if err != nil {
		fmt.Println(err)
		return
	}
	var fullSD, diagonalSD float64
	for i := range a {
		f := kalman.Frame{Index: int64(i), F: []float64{1}, Shift: []float64{.18}, NoiseFactor: []float64{.12}, H: []float64{1, 1}, R: []float64{.16, .10, .10, .25}, Z: []float64{a[i], b[i]}, Valid: []bool{i != 5 && i != 6, i != 10}}
		r, e := kalman.Step(ctx, s, f)
		if e != nil {
			fmt.Println(e)
			return
		}
		next, cp, e := examplePosterior(r)
		if e != nil {
			fmt.Println(e)
			return
		}
		s = next
		// Both candidates use identical measurements and masks; only R differs.
		f.R = []float64{.16, 0, 0, .25}
		diagonalModel, e = kalman.Advance(ctx, diagonalModel, f)
		if e != nil {
			fmt.Println(e)
			return
		}
		diagonalSnapshot, e := diagonalModel.Snapshot()
		if e != nil {
			fmt.Println(e)
			return
		}
		fullSD, diagonalSD = math.Sqrt(cp.Covariance[0]), math.Sqrt(diagonalSnapshot.Covariance[0])
		if i == 0 || i == 5 || i == 10 || i == 15 {
			fmt.Printf("sample=%02d channels=%v temp=%.3fC sd=%.3f gain=", i, r.Observed, cp.Mean[0], math.Sqrt(cp.Covariance[0]))
			for _, g := range r.Gain {
				fmt.Printf(" %.3f", g)
			}
			fmt.Println()
		}
	}
	fmt.Printf("final uncertainty full-R=%.3fC diagonal-R=%.3fC\n", fullSD, diagonalSD)
	// Output:
	// sample=00 channels=[0 1] temp=71.972C sd=0.334 gain= 0.559 0.224
	// sample=05 channels=[1] temp=72.943C sd=0.215 gain= 0.184
	// sample=10 channels=[0] temp=73.969C sd=0.202 gain= 0.254
	// sample=15 channels=[0 1] temp=75.033C sd=0.197 gain= 0.194 0.078
	// final uncertainty full-R=0.197C diagonal-R=0.176C
}

// exampleCheckpoint is an application-owned durable envelope, not a new library
// serialization format. The digest binds the fixed sensor parameter profile.
type exampleCheckpoint struct {
	Version, Filter, Units, SourceRevision string
	SourceOffset                           int64
	Parameters                             [32]byte
	State                                  *kalman.Initial
}

// ExampleStep_checkpointRecovery demonstrates a deterministic restart of a
// remote water-level monitor from an external checkpoint rather than history.
//
// Scenario: sixteen hourly level readings in meters, with two missing packets;
// the service restarts after hour seven. Persist the numeric state and identity,
// check the restored envelope, then continue from the next contiguous index.
//
// Process: compare both binary64 arrays and the index with an uninterrupted
// independent run. The temporary file is created by this example and removed.
// A real service must also authenticate its durable envelope and source offset.
func ExampleStep_checkpointRecovery() {
	ctx := context.Background()
	const version = "kalman-joseph-v1"
	const filter = "reservoir-7"
	const units = "meter; clock=hour"
	const sourceRevision = "engineered-reservoir-hourly-v1"
	profile := sha256.Sum256([]byte("F=1;Shift=0;G=0.04;H=1;R=0.01;clock=hour"))
	data := []float64{4.01, 4.03, 4.02, 4.08, 4.10, 4.14, 0, 4.19, 4.20, 4.23, 4.21, 0, 4.30, 4.32, 4.35, 4.39}
	in := kalman.Initial{Index: -1, Mean: []float64{4}, Covariance: []float64{.09}}
	live, err := kalman.Start(ctx, in)
	if err != nil {
		fmt.Println(err)
		return
	}
	reference, err := kalman.Start(ctx, in)
	if err != nil {
		fmt.Println(err)
		return
	}
	for i, z := range data {
		f := kalman.Frame{Index: int64(i), F: []float64{1}, Shift: []float64{0}, NoiseFactor: []float64{.04}, H: []float64{1}, R: []float64{.01}, Z: []float64{z}, Valid: []bool{i != 6 && i != 11}}
		live, err = kalman.Advance(ctx, live, f)
		if err != nil {
			fmt.Println(err)
			return
		}
		reference, err = kalman.Advance(ctx, reference, f)
		if err != nil {
			fmt.Println(err)
			return
		}
		if i == 7 {
			cp, e := live.Snapshot()
			if e != nil {
				fmt.Println(e)
				return
			}
			blob, e := json.Marshal(exampleCheckpoint{Version: version, Filter: filter, Units: units, Parameters: profile, SourceRevision: sourceRevision, SourceOffset: cp.Index, State: cp})
			if e != nil {
				fmt.Println(e)
				return
			}
			file, e := os.CreateTemp("", "lvlath-kalman-*.json")
			if e != nil {
				fmt.Println(e)
				return
			}
			name := file.Name()
			_, writeErr := file.Write(blob)
			closeErr := file.Close()
			if writeErr != nil || closeErr != nil {
				fmt.Println(errors.Join(writeErr, closeErr, os.Remove(name)))
				return
			}
			restored, e := os.ReadFile(name)
			removeErr := os.Remove(name)
			if e != nil || removeErr != nil {
				fmt.Println(errors.Join(e, removeErr))
				return
			}
			var envelope exampleCheckpoint
			if e = json.Unmarshal(restored, &envelope); e != nil {
				fmt.Println(e)
				return
			}
			if envelope.Version != version || envelope.Filter != filter || envelope.Units != units || envelope.Parameters != profile || envelope.SourceRevision != sourceRevision || envelope.SourceOffset != int64(i) || envelope.State == nil || envelope.State.Index != envelope.SourceOffset {
				fmt.Println("checkpoint identity mismatch")
				return
			}
			live, e = kalman.Start(ctx, *envelope.State)
			if e != nil {
				fmt.Println(e)
				return
			}
			fmt.Printf("restored=%d next=%d source=%s\n", envelope.State.Index, envelope.State.Index+1, envelope.SourceRevision)
		}
	}
	a, err := live.Snapshot()
	if err != nil {
		fmt.Println(err)
		return
	}
	b, err := reference.Snapshot()
	if err != nil {
		fmt.Println(err)
		return
	}
	identical := a.Index == b.Index && math.Float64bits(a.Mean[0]) == math.Float64bits(b.Mean[0]) && math.Float64bits(a.Covariance[0]) == math.Float64bits(b.Covariance[0])
	fmt.Printf("index=%d level=%.4fm variance=%.5f bitwise=%t\n", a.Index, a.Mean[0], a.Covariance[0], identical)
	// Output:
	// restored=7 next=8 source=engineered-reservoir-hourly-v1
	// index=15 level=4.3257m variance=0.00334 bitwise=true
}

// ExampleStep_covarianceQuarantine demonstrates transactional rejection of a
// corrupted two-channel measurement covariance in a battery voltage monitor.
//
// Scenario: the acquisition layer supplies sixteen pairs in volts. During one
// outage an invalid covariance is received even though both readings are absent.
// The previous state must survive unchanged and the same index must be retried
// only after the configuration has been corrected externally.
//
// Process: inspect the sentinel, verify the saved index and retry the corrected
// frame without inventing observations or silently adding diagonal noise.
func ExampleStep_covarianceQuarantine() {
	ctx := context.Background()
	primary := []float64{3.71, 3.70, 3.70, 3.69, 3.67, 3.66, 3.65, 3.64, 0, 3.63, 3.61, 3.60, 3.59, 3.58, 3.57, 3.56}
	backup := []float64{3.72, 3.71, 3.69, 3.69, 3.68, 3.65, 3.65, 3.63, 0, 3.64, 3.62, 3.60, 3.58, 3.57, 3.58, 3.55}
	s, err := kalman.Start(ctx, kalman.Initial{Index: -1, Mean: []float64{3.72}, Covariance: []float64{.01}})
	if err != nil {
		fmt.Println(err)
		return
	}
	rejected := 0
	for i := range primary {
		f := kalman.Frame{Index: int64(i), F: []float64{1}, Shift: []float64{-.01}, NoiseFactor: []float64{.005}, H: []float64{1, 1}, R: []float64{.0001, .00002, .00002, .0004}, Z: []float64{primary[i], backup[i]}, Valid: []bool{i != 8, i != 8}}
		if i == 8 {
			before, e := s.Snapshot()
			if e != nil {
				fmt.Println(e)
				return
			}
			good := f.R
			f.R = []float64{.0001, .001, .001, .0004}
			bad, e := kalman.Step(ctx, s, f)
			if !errors.Is(e, kalman.ErrCovariance) || bad != nil {
				fmt.Println("corrupt covariance was not quarantined")
				return
			}
			rejected++
			cp, e := s.Snapshot()
			if e != nil {
				fmt.Println(e)
				return
			}
			unchanged := before.Index == cp.Index && math.Float64bits(before.Mean[0]) == math.Float64bits(cp.Mean[0]) && math.Float64bits(before.Covariance[0]) == math.Float64bits(cp.Covariance[0])
			if !unchanged {
				fmt.Println("rejected frame changed committed state")
				return
			}
			fmt.Printf("rejected frame=%d retained=%d unchanged=%t\n", i, cp.Index, unchanged)
			f.R = good // Correct external configuration; keep the measurement mask false.
		}
		r, e := kalman.Step(ctx, s, f)
		if e != nil {
			fmt.Println(e)
			return
		}
		next, cp, e := examplePosterior(r)
		if e != nil {
			fmt.Println(e)
			return
		}
		s = next
		if i == 8 || i == 15 {
			fmt.Printf("frame=%02d updated=%t voltage=%.4fV\n", i, r.Updated, cp.Mean[0])
		}
	}
	fmt.Printf("rejected=%d committed=%d\n", rejected, len(primary))
	// Output:
	// rejected frame=8 retained=7 unchanged=true
	// frame=08 updated=false voltage=3.6300V
	// frame=15 updated=true voltage=3.5596V
	// rejected=1 committed=16
}
