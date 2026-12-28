// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package lbfgs_test verifies public admission, objective ownership, strong Wolfe
// transitions and numerical range behavior through observed callbacks only.
package lbfgs_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"testing"

	"github.com/lvlath/go/optim/lbfgs"
)

func TestIdentityOneStep(t *testing.T) {
	start := []float64{0, 0}
	var log []observation
	p := profile()
	p.MaxIterations, p.MaxEvaluations, p.MaxTrials = 1, 2, 1
	r, err := lbfgs.Minimize(context.Background(), start, record(identity([]float64{2, -1}), &log), p)
	x, g := point(t, r, err)
	vector(t, x, []float64{2, -1}, 0)
	vector(t, g, []float64{0, 0}, 0)
	vector(t, start, []float64{0, 0}, 0)
	near(t, r.Value, 0, 0)
	near(t, r.GradientInf, 0, 0)
	near(t, r.LastStep, 1, 0)
	mustEqualInt(t, r.Iterations, 1, "iterations")
	mustEqualInt(t, r.Evaluations, 2, "evaluations")
	mustEqualInt(t, r.SkippedPairs, 0, "skips")
	mustEqualInt(t, len(log), 2, "actual callbacks")
	// Mutations of returned slices and the original input cannot alter publication.
	x[0], g[1], start[0] = 999, 999, 999
	x, g = point(t, r, nil)
	vector(t, x, []float64{2, -1}, 0)
	vector(t, g, []float64{0, 0}, 0)
}

func TestZoom(t *testing.T) {
	var log []observation
	p := profile()
	p.C2 = .1
	fn := diagonal([]float64{4}, []float64{0})
	r, err := lbfgs.Minimize(context.Background(), []float64{1}, record(fn, &log), p)
	x, _ := point(t, r, err)
	vector(t, x, []float64{0}, 0)
	near(t, r.LastStep, .25, 0)
	mustEqualInt(t, r.Iterations, 1, "iterations")
	mustEqualInt(t, r.Evaluations, 4, "evaluations")
	mustEqualInt(t, len(log), 4, "observations")
	for i, want := range []float64{1, -3, -1, 0} {
		near(t, log[i].x[0], want, 0)
	}
	// Verify both inequalities independently from the actual journal.
	d0 := -16.0
	if log[3].f > log[0].f+p.C1*r.LastStep*d0 || math.Abs(-4*log[3].g[0]) > -p.C2*d0 {
		t.Fatal("accepted point violates strong Wolfe")
	}
}

func TestReverseZoomAndExpansion(t *testing.T) {
	// A curvature of 1.5 gives a positive trial derivative while Armijo passes.
	// Reversed endpoint roles produce the exact trace 1, 1/2, 3/4, 5/8, ... .
	for _, tc := range []struct {
		name   string
		weight float64
		want   []float64
	}{
		{"reverse", 1.5, []float64{1, -.5, .25, -.125, .0625}},
		{"expand", .125, []float64{1, .875, .75, .5, 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var log []observation
			p := profile()
			p.C2 = .1
			r, err := lbfgs.Minimize(context.Background(), []float64{1}, record(diagonal([]float64{tc.weight}, []float64{0}), &log), p)
			x, _ := point(t, r, err)
			near(t, x[0], 0, 1e-8)
			if len(log) < len(tc.want) {
				t.Fatalf("short trace %v", log)
			}
			for i, want := range tc.want {
				near(t, log[i].x[0], want, 0)
			}
		})
	}
}

func TestCap(t *testing.T) {
	var calls int
	p := profile()
	p.MaxStep = 4
	r, err := lbfgs.Minimize(context.Background(), []float64{0}, func(_ context.Context, x, g []float64) (float64, error) {
		calls++
		g[0] = -1
		return -x[0], nil
	}, p)
	failure(t, r, err, lbfgs.ErrLineSearch)
	mustEqualInt(t, calls, 4, "start and steps 1,2,4")
}

func TestCancellation(t *testing.T) {
	for _, tc := range []struct {
		name  string
		at    int
		cause error
	}{
		{"initial", 1, nil}, {"bracket", 2, nil}, {"zoom", 3, nil},
		{"joined", 2, errors.New("sensor unavailable")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			calls := 0
			start := []float64{1}
			fn := func(_ context.Context, x, g []float64) (float64, error) {
				calls++
				g[0] = 4 * x[0]
				if calls == tc.at {
					cancel()
					return math.NaN(), tc.cause
				}
				return 2 * x[0] * x[0], nil
			}
			r, err := lbfgs.Minimize(ctx, start, fn, profile())
			failure(t, r, err, context.Canceled)
			if tc.cause != nil {
				failure(t, r, err, lbfgs.ErrObjective, tc.cause)
			} else if errors.Is(err, lbfgs.ErrObjective) {
				t.Fatalf("cancellation lost precedence: %v", err)
			}
			mustEqualInt(t, calls, tc.at, "no retry after cancellation")
			vector(t, start, []float64{1}, 0)
		})
	}
}

func TestPartialWrite(t *testing.T) {
	for _, at := range []int{1, 2, 3} {
		t.Run(fmt.Sprint(at), func(t *testing.T) {
			calls := 0
			start := []float64{1, 2}
			r, err := lbfgs.Minimize(context.Background(), start, func(_ context.Context, x, g []float64) (float64, error) {
				calls++
				// Every callback must receive poisoned entries, not stale gradients.
				for i := range g {
					if !math.IsNaN(g[i]) {
						t.Fatalf("call %d coordinate %d was not poisoned", calls, i)
					}
				}
				g[0] = 4 * x[0]
				if calls != at {
					g[1] = 4 * x[1]
				}
				return 2 * (x[0]*x[0] + x[1]*x[1]), nil
			}, profile())
			failure(t, r, err, lbfgs.ErrObjective, lbfgs.ErrNaNInf)
			mustEqualInt(t, calls, at, "no retry after incomplete write")
			vector(t, start, []float64{1, 2}, 0)
		})
	}
}

func TestZeroGradientAtBudget(t *testing.T) {
	p := profile()
	p.MaxEvaluations = 1
	start := []float64{math.SmallestNonzeroFloat64, math.Copysign(0, -1)}
	calls := 0
	r, err := lbfgs.Minimize(context.Background(), start, func(_ context.Context, x, g []float64) (float64, error) {
		calls++
		if math.Float64bits(x[0]) != math.Float64bits(start[0]) || math.Float64bits(x[1]) != math.Float64bits(start[1]) {
			t.Fatal("start not copied bit-for-bit")
		}
		g[0], g[1] = 0, 0
		return 7, nil
	}, p)
	x, g := point(t, r, err)
	if math.Float64bits(x[0]) != math.Float64bits(start[0]) || math.Float64bits(x[1]) != math.Float64bits(start[1]) {
		t.Fatal("publication altered start bits")
	}
	vector(t, g, []float64{0, 0}, 0)
	mustEqualInt(t, r.Iterations, 0, "iterations")
	mustEqualInt(t, r.Evaluations, 1, "evaluations")
	mustEqualInt(t, calls, 1, "callbacks")
	near(t, r.LastStep, 0, 0)
	near(t, r.Value, 7, 0)
}

func TestValidation(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	calls := 0
	fn := func(_ context.Context, _, g []float64) (float64, error) { calls++; clear(g); return 0, nil }
	for _, tc := range []struct {
		name string
		ctx  context.Context
		x    []float64
		fn   lbfgs.Objective
		p    lbfgs.Plan
		want error
	}{
		{"nil context", nil, nil, nil, lbfgs.Plan{}, lbfgs.ErrNilContext},
		{"canceled context", canceled, nil, nil, lbfgs.Plan{}, context.Canceled},
		{"nil objective", ctx, nil, nil, lbfgs.Plan{}, lbfgs.ErrNilObjective},
		{"shape", ctx, nil, fn, lbfgs.Plan{}, lbfgs.ErrBadShape},
		{"resource", ctx, make([]float64, 65537), fn, lbfgs.Plan{}, lbfgs.ErrResource},
		{"plan before NaN", ctx, []float64{math.NaN()}, fn, lbfgs.Plan{}, lbfgs.ErrInvalidPlan},
		{"NaN", ctx, []float64{0, math.NaN()}, fn, profile(), lbfgs.ErrNaNInf},
		{"positive infinity", ctx, []float64{math.Inf(1)}, fn, profile(), lbfgs.ErrNaNInf},
		{"negative infinity", ctx, []float64{math.Inf(-1)}, fn, profile(), lbfgs.ErrNaNInf},
	} {
		t.Run(tc.name, func(t *testing.T) { r, err := lbfgs.Minimize(tc.ctx, tc.x, tc.fn, tc.p); failure(t, r, err, tc.want) })
	}
	for _, tc := range []struct {
		name   string
		change func(*lbfgs.Plan)
	}{
		{"history low", func(p *lbfgs.Plan) { p.History = 0 }}, {"history high", func(p *lbfgs.Plan) { p.History = 65 }},
		{"iterations low", func(p *lbfgs.Plan) { p.MaxIterations = 0 }}, {"iterations high", func(p *lbfgs.Plan) { p.MaxIterations = 1_000_001 }},
		{"evaluations low", func(p *lbfgs.Plan) { p.MaxEvaluations = 0 }}, {"evaluations high", func(p *lbfgs.Plan) { p.MaxEvaluations = 10_000_001 }},
		{"trials low", func(p *lbfgs.Plan) { p.MaxTrials = 0 }}, {"trials high", func(p *lbfgs.Plan) { p.MaxTrials = 257 }},
		{"tol zero", func(p *lbfgs.Plan) { p.GradInfTol = 0 }}, {"tol inf", func(p *lbfgs.Plan) { p.GradInfTol = math.Inf(1) }},
		{"C1 zero", func(p *lbfgs.Plan) { p.C1 = 0 }}, {"C1 NaN", func(p *lbfgs.Plan) { p.C1 = math.NaN() }},
		{"C2 equal", func(p *lbfgs.Plan) { p.C2 = p.C1 }}, {"C2 one", func(p *lbfgs.Plan) { p.C2 = 1 }}, {"C2 inf", func(p *lbfgs.Plan) { p.C2 = math.Inf(1) }},
		{"step low", func(p *lbfgs.Plan) { p.MaxStep = .5 }}, {"step high", func(p *lbfgs.Plan) { p.MaxStep = 1<<30 + 1 }}, {"step NaN", func(p *lbfgs.Plan) { p.MaxStep = math.NaN() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := profile()
			tc.change(&p)
			r, err := lbfgs.Minimize(ctx, []float64{1}, fn, p)
			failure(t, r, err, lbfgs.ErrInvalidPlan)
		})
	}
	mustEqualInt(t, calls, 0, "callbacks for invalid admission")
	// All upper bounds are inclusive. Stationarity avoids allocating the ring.
	p := lbfgs.Plan{History: 64, MaxIterations: 1_000_000, MaxEvaluations: 10_000_000, MaxTrials: 256, GradInfTol: 1e-8, C1: 1e-4, C2: .9, MaxStep: 1 << 30}
	r, err := lbfgs.Minimize(ctx, make([]float64, 65536), fn, p)
	point(t, r, err)
}

func TestResultNilability(t *testing.T) {
	for _, r := range []*lbfgs.Result{nil, {}} {
		mustEqualBool(t, r.IsNil(), r == nil, "pointer presence")
		mustNilState(t, r, r == nil, "typed nil")
		x, err := r.Point()
		mustErrorIs(t, err, lbfgs.ErrNilResult)
		if x != nil {
			t.Fatal("point published")
		}
		g, err := r.Gradient()
		mustErrorIs(t, err, lbfgs.ErrNilResult)
		if g != nil {
			t.Fatal("gradient published")
		}
	}
	mustNilState(t, nil, true, "nil interface")
	mustNilState(t, 42, false, "non-nil ordinary value")
}

func TestObjectiveErrors(t *testing.T) {
	cause := errors.New("instrument disconnected")
	for _, tc := range []struct {
		name            string
		at              int
		value, gradient float64
		err             error
		targets         []error
	}{
		{"value NaN", 1, math.NaN(), 0, nil, []error{lbfgs.ErrObjective, lbfgs.ErrNaNInf}},
		{"value infinity", 2, math.Inf(1), 0, nil, []error{lbfgs.ErrObjective, lbfgs.ErrNaNInf}},
		{"gradient infinity", 2, 0, math.Inf(-1), nil, []error{lbfgs.ErrObjective, lbfgs.ErrNaNInf}},
		{"source failure", 3, math.NaN(), math.NaN(), cause, []error{lbfgs.ErrObjective, cause}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			r, err := lbfgs.Minimize(context.Background(), []float64{1}, func(_ context.Context, x, g []float64) (float64, error) {
				calls++
				if calls == tc.at {
					g[0] = tc.gradient
					return tc.value, tc.err
				}
				g[0] = 4 * x[0]
				return 2 * x[0] * x[0], nil
			}, profile())
			failure(t, r, err, tc.targets...)
			mustEqualInt(t, calls, tc.at, "source failure calls")
			if tc.err != nil && errors.Is(err, lbfgs.ErrNaNInf) {
				t.Fatal("validated invalid output after callback failure")
			}
		})
	}
}

func TestBudgets(t *testing.T) {
	for _, tc := range []struct {
		name                            string
		iterations, evaluations, trials int
		want                            error
		calls                           int
	}{
		{"initial only", 1, 1, 1, lbfgs.ErrEvaluations, 1},
		{"global before local", 1, 2, 1, lbfgs.ErrEvaluations, 2},
		{"zoom local", 1, 20, 2, lbfgs.ErrLineSearch, 3},
		{"zoom global", 1, 3, 20, lbfgs.ErrEvaluations, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := profile()
			p.MaxIterations, p.MaxEvaluations, p.MaxTrials = tc.iterations, tc.evaluations, tc.trials
			var log []observation
			r, err := lbfgs.Minimize(context.Background(), []float64{1}, record(diagonal([]float64{4}, []float64{0}), &log), p)
			failure(t, r, err, tc.want)
			mustEqualInt(t, len(log), tc.calls, "callbacks")
		})
	}
	p := profile()
	p.MaxIterations = 1
	r, err := lbfgs.Minimize(context.Background(), []float64{1}, diagonal([]float64{.5}, []float64{0}), p)
	failure(t, r, err, lbfgs.ErrIterations)
}

func TestWideDot(t *testing.T) {
	// The first search direction is exactly [2,-2,1]. The candidate gradient
	// [1e308,1e308,1] has exact directional derivative 1, despite two infinities
	// on an ordinary product path. Use the two closest curvature thresholds
	// around 1 to witness the rounded result through the public state machine.
	gradient := []float64{1e308, 1e308, 1}
	direction := []float64{2, -2, 1}
	var exact, left, right, term big.Rat
	for i, v := range gradient {
		left.SetFloat64(v)
		right.SetFloat64(direction[i])
		term.Mul(&left, &right)
		exact.Add(&exact, &term)
	}
	if exact.Cmp(big.NewRat(1, 1)) != 0 {
		t.Fatalf("independent exact witness = %s", &exact)
	}
	for _, inclusive := range []bool{false, true} {
		t.Run(fmt.Sprint(inclusive), func(t *testing.T) {
			p := profile()
			p.C2 = 1.0 / 9.0
			if !inclusive {
				p.C2 = math.Nextafter(p.C2, 0)
			}
			threshold := p.C2 * 9
			if inclusive && threshold != 1 || !inclusive && !(threshold < 1) {
				t.Fatalf("invalid curvature fixture %.17g", threshold)
			}
			var log []observation
			fn := func(_ context.Context, x, g []float64) (float64, error) {
				switch x[0] {
				case 0:
					copy(g, []float64{-2, 2, -1})
					return 10, nil
				case 2:
					copy(g, gradient)
					return 8, nil
				case 1:
					clear(g)
					return 0, nil
				default:
					return 0, fmt.Errorf("unexpected coordinate %v", x)
				}
			}
			r, err := lbfgs.Minimize(context.Background(), make([]float64, 3), record(fn, &log), p)
			if inclusive {
				// Equality accepts the unit trial, then its enormous y^T y must
				// fail range admission. A value greater than one would zoom instead.
				failure(t, r, err, lbfgs.ErrNumeric)
				mustEqualInt(t, len(log), 2, "inclusive derivative accepted before pair failure")
				return
			}
			// A value smaller than one would incorrectly accept the first trial.
			x, _ := point(t, r, err)
			vector(t, x, []float64{1, -1, .5}, 0)
			near(t, r.LastStep, .5, 0)
			mustEqualInt(t, r.Evaluations, 3, "wide dot callbacks")
			for i, w := range [][]float64{{0, 0, 0}, {2, -2, 1}, {1, -1, .5}} {
				vector(t, log[i].x, w, 0)
			}
		})
	}
}

func TestNumericRangeAndPlateau(t *testing.T) {
	for _, tc := range []struct {
		name     string
		start, g []float64
		want     error
	}{
		{"square overflow", []float64{0}, []float64{1e308}, lbfgs.ErrNumeric},
		{"sum overflow", []float64{0, 0}, []float64{1e154, 1e154}, lbfgs.ErrNumeric},
		{"derivative underflow", []float64{0}, []float64{1e-200}, lbfgs.ErrNumeric},
		{"coordinate plateau", []float64{1e300}, []float64{1}, lbfgs.ErrLineSearch},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := profile()
			p.GradInfTol = math.SmallestNonzeroFloat64
			r, err := lbfgs.Minimize(context.Background(), tc.start, func(_ context.Context, _, g []float64) (float64, error) { copy(g, tc.g); return 1, nil }, p)
			failure(t, r, err, tc.want)
		})
	}
}

// TestRoundedEndpointReuse exercises both endpoint caches and the midpoint
// exhaustion gate without asking the objective for the same rounded point twice.
func TestRoundedEndpointReuse(t *testing.T) {
	const origin = float64(1 << 52)
	for _, reverse := range []bool{false, true} {
		t.Run(fmt.Sprint(reverse), func(t *testing.T) {
			p := profile()
			p.C2 = .1
			p.MaxTrials = 256
			var log []observation
			fn := func(_ context.Context, x, g []float64) (float64, error) {
				if x[0] == origin {
					g[0] = -1.4
					return 10, nil
				}
				if x[0] != origin+1 {
					return 0, fmt.Errorf("unexpected rounded coordinate %g", x[0])
				}
				g[0] = 1
				if reverse {
					return 9, nil
				}
				return 11, nil
			}
			r, err := lbfgs.Minimize(context.Background(), []float64{origin}, record(fn, &log), p)
			failure(t, r, err, lbfgs.ErrLineSearch)
			mustEqualInt(t, len(log), 2, "unique rounded coordinates")
		})
	}
}

// TestAffineAndArmijoUnderflow forces rational fallback in both expressions.
// The second coordinate remains subnormal; a positive C1 must not be defaulted.
func TestAffineAndArmijoUnderflow(t *testing.T) {
	p := profile()
	p.C1 = math.SmallestNonzeroFloat64
	p.C2 = .1
	var log []observation
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		g[0] = 4*x[0] + math.SmallestNonzeroFloat64*x[1]
		g[1] = math.SmallestNonzeroFloat64 * x[0]
		return 2*x[0]*x[0] + math.SmallestNonzeroFloat64*x[0]*x[1], nil
	}
	r, err := lbfgs.Minimize(context.Background(), []float64{1, 0}, record(fn, &log), p)
	x, g := point(t, r, err)
	vector(t, x, []float64{0, 0}, 0)
	vector(t, g, []float64{0, 0}, 0)
	near(t, r.LastStep, .25, 0)
	mustEqualInt(t, r.Evaluations, 4, "fallback trace")
}

// TestCompensatedCancellation uses a small surviving middle term and also an
// exactly zero nontrivial derivative. A plain sum would lose the first witness.
func TestCompensatedCancellation(t *testing.T) {
	for _, tc := range []struct {
		name      string
		gradient  []float64
		threshold float64
		dimension int
	}{
		{"middle term", []float64{-1e16, -1, 1e16}, .1, 3},
		{"zero derivative", []float64{1, -1}, .1, 2},
		{"wide sum", []float64{-1e308, -1e308, 1e308, 1e308, -1}, .1, 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := profile()
			p.C2 = tc.threshold
			var log []observation
			fn := func(_ context.Context, x, g []float64) (float64, error) {
				switch x[0] {
				case 0:
					for i := range g {
						g[i] = 1
					}
					return 10, nil
				case -1:
					copy(g, tc.gradient)
					return 8, nil
				case -.5:
					clear(g)
					return 0, nil
				default:
					clear(g)
					return 0, nil
				}
			}
			r, err := lbfgs.Minimize(context.Background(), make([]float64, tc.dimension), record(fn, &log), p)
			if tc.name == "zero derivative" {
				if len(log) < 2 {
					t.Fatal("missing nontrivial zero dot")
				}
				if err != nil {
					t.Fatalf("zero derivative rejected: %v", err)
				}
				return
			}
			x, _ := point(t, r, err)
			near(t, x[0], -.5, 0)
			mustEqualInt(t, len(log), 3, "compensated trial count")
		})
	}
}

// TestCurvatureRange separates representable descent from unrepresentable pair
// scaling. The accepted trial is never exposed when its history update fails.
func TestCurvatureRange(t *testing.T) {
	p := profile()
	p.GradInfTol = math.SmallestNonzeroFloat64
	r, err := lbfgs.Minimize(context.Background(), []float64{0}, identity([]float64{1e-155}), p)
	failure(t, r, err, lbfgs.ErrNumeric) // rho=1/(1e-310) overflows.
	p.C2 = .9
	r, err = lbfgs.Minimize(context.Background(), []float64{0, 0, 0}, func(_ context.Context, x, g []float64) (float64, error) {
		if x[0] == 0 {
			copy(g, []float64{2, -2, 1})
			return 10, nil
		}
		copy(g, []float64{-1e308, -1e308, -1})
		return 8, nil
	}, p)
	failure(t, r, err, lbfgs.ErrNumeric) // The derivative survives, but y^T y does not.
}

// pollContext implements deterministic logical cancellation. Err triggers a
// real cancel function at a selected poll, preserving Done/Err consistency.
// It is a valid context wrapper, not a hook into the private solver.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	at, calls int
}

func (c *pollContext) Err() error {
	c.calls++
	if c.at > 0 && c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// TestCancellationAcrossPolls verifies every observed cooperative poll in a
// successful solve, a long vector scan, an exact fallback, bracket expansion,
// reversed zoom with role changes, and cached zoom.
// The sweep is deterministic and does not depend on timers or goroutine races.
func TestCancellationAcrossPolls(t *testing.T) {
	const large = 2049
	xlong := make([]float64, large)
	target := make([]float64, large)
	for i := range target {
		target[i] = float64(i%5) - 2
	}
	p := profile()
	for _, tc := range []struct {
		name  string
		start []float64
		fn    lbfgs.Objective
		plan  lbfgs.Plan
	}{
		{"history", []float64{6, -4, 3}, spd3, p},
		{"expansion", []float64{1}, diagonal([]float64{.125}, []float64{0}), func() lbfgs.Plan { q := p; q.C2 = .1; return q }()},
		{"oriented zoom", []float64{1}, diagonal([]float64{1.5}, []float64{0}), func() lbfgs.Plan { q := p; q.C2 = .1; return q }()},
		{"long scan", xlong, identity(target), p},
		{"exact range", []float64{0, 0}, func(_ context.Context, _, g []float64) (float64, error) { g[0], g[1] = 1e154, 1e154; return 0, nil }, p},
		{"cached reverse", []float64{1 << 52}, func(_ context.Context, x, g []float64) (float64, error) {
			if x[0] == 1<<52 {
				g[0] = -1.4
				return 10, nil
			}
			g[0] = 1
			return 9, nil
		}, func() lbfgs.Plan { q := p; q.C2 = .1; q.MaxTrials = 256; return q }()},
		{"cached forward", []float64{1 << 52}, func(_ context.Context, x, g []float64) (float64, error) {
			if x[0] == 1<<52 {
				g[0] = -1.4
				return 10, nil
			}
			g[0] = 1
			return 11, nil
		}, p},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base, cancel := context.WithCancel(context.Background())
			c := &pollContext{Context: base, cancel: cancel}
			_, _ = lbfgs.Minimize(c, tc.start, tc.fn, tc.plan)
			cancel()
			n := c.calls
			for k := 1; k <= n; k++ {
				base, cancel := context.WithCancel(context.Background())
				c := &pollContext{Context: base, cancel: cancel, at: k}
				r, err := lbfgs.Minimize(c, tc.start, tc.fn, tc.plan)
				cancel()
				if !errors.Is(err, context.Canceled) || r != nil {
					t.Fatalf("poll %d/%d: result=%v err=%v", k, n, r, err)
				}
			}
			t.Logf("verified cancellation at %d observed polls", n)
		})
	}
}

// TestDescentUnderflow distinguishes a truly zero computed direction from an
// unrepresentable nonzero directional derivative. The quadratic's tiny linear
// coefficient survives at x=0, but the retained inverse scale rounds p to zero.
func TestDescentUnderflow(t *testing.T) {
	p := profile()
	p.GradInfTol = math.SmallestNonzeroFloat64
	p.C2 = .1
	var log []observation
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		const tiny = 2 * math.SmallestNonzeroFloat64
		g[0] = 8*x[0] + tiny
		return 4*x[0]*x[0] + tiny*x[0], nil
	}
	r, err := lbfgs.Minimize(context.Background(), []float64{1}, record(fn, &log), p)
	failure(t, r, err, lbfgs.ErrDescent)
	// The accepted step has gamma=rho=1/8; all later direction entries round
	// to zero, so no additional callback may be issued.
	mustEqualInt(t, len(log), 5, "initial,1,1/2,1/4,1/8")
	near(t, log[4].x[0], 0, 0)
	near(t, log[4].g[0], 2*math.SmallestNonzeroFloat64, 0)
}

// TestInclusiveWolfe constructs a quadratic whose unit probe lies exactly on
// both Wolfe boundaries. Convergence wins over the exhausted budgets.
func TestInclusiveWolfe(t *testing.T) {
	p := profile()
	p.C1 = .25
	p.C2 = .5
	p.GradInfTol = .5
	p.MaxIterations = 1
	p.MaxTrials = 1
	p.MaxEvaluations = 2
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		g[0] = 1.5*x[0] + 1
		return .75*x[0]*x[0] + x[0], nil
	}
	r, err := lbfgs.Minimize(context.Background(), []float64{0}, fn, p)
	x, g := point(t, r, err)
	vector(t, x, []float64{-1}, 0)
	vector(t, g, []float64{-.5}, 0)
	near(t, r.Value, -.25, 0)
	near(t, r.LastStep, 1, 0)
	mustEqualInt(t, r.Evaluations, 2, "inclusive budget")
}

// TestIndependentSolves shares only immutable input and objective data.
// Worker goroutines publish errors/results to the owning test without Fatal.
func TestIndependentSolves(t *testing.T) {
	const workers = 8
	start := []float64{6, -4, 3}
	plan := profile()
	want, err := lbfgs.Minimize(context.Background(), start, spd3, plan)
	wx, wg := point(t, want, err)
	type outcome struct {
		r   *lbfgs.Result
		err error
	}
	ch := make(chan outcome, workers)
	for i := 0; i < workers; i++ {
		go func() { r, e := lbfgs.Minimize(context.Background(), start, spd3, plan); ch <- outcome{r, e} }()
	}
	for i := 0; i < workers; i++ {
		v := <-ch
		x, g := point(t, v.r, v.err)
		vector(t, x, wx, 0)
		vector(t, g, wg, 0)
		near(t, v.r.Value, want.Value, 0)
		mustEqualInt(t, v.r.Evaluations, want.Evaluations, "parallel evaluations")
		x[0] = 999
		g[0] = 999
	}
	vector(t, start, []float64{6, -4, 3}, 0)
}

// FuzzMinimizeIdentity exercises shape, signed coordinates, policy rejection,
// disjoint gradient buffers and exact one-step convergence on bounded data.
// All input-derived arithmetic is finite and exactly representable.
func FuzzMinimizeIdentity(f *testing.F) {
	f.Add([]byte{1, 2, 255}, true)
	f.Add([]byte{}, true)
	f.Add([]byte{0, 127, 128}, false)
	f.Fuzz(func(t *testing.T, data []byte, valid bool) {
		if len(data) > 64 {
			data = data[:64]
		}
		start := make([]float64, len(data))
		target := make([]float64, len(data))
		for i, v := range data {
			start[i] = float64(int(v) - 128)
			target[i] = float64(i%7 - 3)
		}
		original := append([]float64(nil), start...)
		plan := profile()
		if !valid {
			plan.History = 0
		}
		fn := func(ctx context.Context, x, g []float64) (float64, error) {
			before := append([]float64(nil), x...)
			for _, v := range g {
				if !math.IsNaN(v) {
					t.Fatal("unpoisoned buffer")
				}
			}
			value, err := identity(target)(ctx, x, g)
			vector(t, x, before, 0)
			return value, err
		}
		r, err := lbfgs.Minimize(context.Background(), start, fn, plan)
		if len(start) == 0 {
			failure(t, r, err, lbfgs.ErrBadShape)
		} else if !valid {
			failure(t, r, err, lbfgs.ErrInvalidPlan)
		} else {
			x, g := point(t, r, err)
			vector(t, x, target, 0)
			vector(t, g, make([]float64, len(g)), 0)
			if r.Iterations > 1 {
				t.Fatal("identity exceeded one iteration")
			}
		}
		vector(t, start, original, 0)
	})
}

// TestAffineHalfSubnormalTie proves that a lost nonzero product can change the
// rounded coordinate even though the ordinary addition would remain finite.
// base=tiny, a=1/2, p=-tiny gives exactly tiny/2, which rounds to even zero.
func TestAffineHalfSubnormalTie(t *testing.T) {
	const tiny = math.SmallestNonzeroFloat64
	p := profile()
	p.C2 = .1
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		g[0] = 2*x[0] + tiny*x[1]
		g[1] = tiny * x[0]
		return x[0]*x[0] + tiny*x[0]*x[1], nil
	}
	var log []observation
	r, err := lbfgs.Minimize(context.Background(), []float64{1, tiny}, record(fn, &log), p)
	x, _ := point(t, r, err)
	vector(t, x, []float64{0, 0}, 0)
	mustEqualInt(t, len(log), 3, "unit then half step")
	near(t, r.LastStep, .5, 0)
}

// TestArmijoLostFactor forces the intermediate C1*a to round to zero while
// its exact product with d0 remains large enough to change the Wolfe decision.
// Without the full-expression fallback the half step would be incorrectly accepted.
func TestArmijoLostFactor(t *testing.T) {
	p := profile()
	p.C1 = math.SmallestNonzeroFloat64
	p.C2 = .1
	const slope = 1e154
	var log []observation
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		switch x[0] {
		case 0:
			g[0] = slope
			return 1e-15, nil
		case -slope:
			g[0] = 0
			return 1e-15, nil
		case -slope / 2:
			g[0] = 0
			return 9e-16, nil
		case -slope / 4:
			g[0] = 0
			return 0, nil
		default:
			return 0, fmt.Errorf("unexpected coordinate %g", x[0])
		}
	}
	r, err := lbfgs.Minimize(context.Background(), []float64{0}, record(fn, &log), p)
	x, _ := point(t, r, err)
	near(t, x[0], -slope/4, 0)
	near(t, r.LastStep, .25, 0)
	mustEqualInt(t, len(log), 4, "half-step Armijo rejection")
}

// TestArmijoWideCancellation verifies that a wide product may cancel into a
// representable bound. Expansion reaches a=16 only if a=8 was admitted.
// The final a=16 bound is genuinely outside binary64 and must fail numerically.
func TestArmijoWideCancellation(t *testing.T) {
	p := profile()
	p.C1 = .25
	p.C2 = .5
	p.MaxStep = 16
	const slope = 1e154
	var log []observation
	fn := func(_ context.Context, x, g []float64) (float64, error) {
		g[0] = -slope
		switch x[0] {
		case 0:
			return 1e308, nil
		case slope:
			return 5e307, nil
		case 2 * slope:
			return 0, nil
		case 4 * slope:
			return -5e307, nil
		case 8 * slope:
			return -1.1e308, nil
		case 16 * slope:
			return -1.2e308, nil
		default:
			return 0, fmt.Errorf("unexpected coordinate %g", x[0])
		}
	}
	r, err := lbfgs.Minimize(context.Background(), []float64{0}, record(fn, &log), p)
	failure(t, r, err, lbfgs.ErrNumeric)
	mustEqualInt(t, len(log), 6, "expansion through finite wide Armijo bound")
	near(t, log[5].x[0], 16*slope, 0)
}
