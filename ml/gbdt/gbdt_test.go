// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt_test audits the public GBDT contract and atomic failure boundaries.
// Tests do not depend on private nodes, bin codes, or production-only helpers.
package gbdt_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/lvlath/go/ml/gbdt"
)

// TestGolden checks the analytical four-observation Newton split and leaf weights.
// It also anchors preorder shape, signed-zero fields and nil-result behavior.
func TestGolden(t *testing.T) {
	d, p := golden()
	r := fitOK(t, d, p)
	if !slices.Equal(r.TreeNodes, []int{3}) || len(r.Loss) != 2 {
		t.Fatal(r.TreeNodes, r.Loss)
	}
	root, left, right := nodeOK(t, r.Model, 0, 0), nodeOK(t, r.Model, 0, 1), nodeOK(t, r.Model, 0, 2)
	if root.Feature != 0 || root.Threshold != 1 || root.Rows != 4 || root.Leaf || math.Float64bits(root.Weight) != 0 {
		t.Fatal(root)
	}
	for _, c := range []gbdt.Cut{left, right} {
		if !c.Leaf || c.Feature != -1 || c.Rows != 2 || math.Float64bits(c.Threshold) != 0 || math.Float64bits(c.Gain) != 0 {
			t.Fatal(c)
		}
	}
	closeTo(t, root.Gain, 2.0/3)
	closeTo(t, left.Weight, -2.0/3)
	closeTo(t, right.Weight, 2.0/3)
	closeTo(t, r.Loss[0], math.Log(2))
	closeTo(t, r.Loss[1], math.Log1p(math.Exp(-2.0/3)))
	for _, index := range [][2]int{{-1, 0}, {1, 0}, {0, -1}, {0, 3}} {
		if c, ok := r.Model.Node(index[0], index[1]); ok || c != (gbdt.Cut{}) {
			t.Fatal(c, ok)
		}
	}
	if c, ok := (gbdt.Model{}).Node(0, 0); ok || c != (gbdt.Cut{}) {
		t.Fatal(c, ok)
	}
	mustNilState(t, (*gbdt.FitResult)(nil), true, "nil fit")
	mustNilState(t, r, false, "fit")
	mustNilState(t, (*gbdt.PredictionResult)(nil), true, "nil prediction")
	mustNilState(t, predictOK(t, r.Model, nil, 0), false, "empty prediction")
}

// TestNextafter checks the exact floating-point boundary around an observed cut.
// Equality belongs left; the immediately greater represented value belongs right.
func TestNextafter(t *testing.T) {
	d, p := golden()
	r := fitOK(t, d, p)
	q := predictOK(t, r.Model, []float64{math.Nextafter(1, math.Inf(-1)), 1, math.Nextafter(1, math.Inf(1))}, 3)
	closeTo(t, q.Probability[0], 1/(1+math.Exp(2.0/3)))
	if q.Margin[0] != q.Margin[1] || q.Margin[1] >= 0 || q.Margin[2] <= 0 {
		t.Fatal(q)
	}
	closeTo(t, q.Probability[2], 1/(1+math.Exp(-2.0/3)))
}

// TestTieByColumn checks that identical candidate columns choose the lower index.
// The expected structure is exact rather than approximately equal.
func TestTieByColumn(t *testing.T) {
	d, p := golden()
	d.Cols = 2
	d.X = []float64{0, 0, 1, 1, 2, 2, 3, 3}
	r := fitOK(t, d, p)
	mustEqualInt(t, nodeOK(t, r.Model, 0, 0).Feature, 0, "tie")
}

// TestTieByThreshold checks the lower threshold preference on an exact gain tie.
// It detects order changes independently of the feature-index tie rule.
func TestTieByThreshold(t *testing.T) {
	d, p := golden()
	d.X = []float64{0, 1, 2, 3}
	d.Y = []uint8{0, 1, 0, 1}
	p.Bins = 4
	p.MinLeaf = 1
	r := fitOK(t, d, p)
	if got := nodeOK(t, r.Model, 0, 0).Threshold; got != 0 {
		t.Fatalf("exact lower-threshold tie: %g", got)
	}
}

// TestConstant checks that constant features cannot produce any internal node.
// Every requested round still exists and reports a diagnostic loss.
func TestConstant(t *testing.T) {
	d, p := golden()
	d.X = []float64{4, 4, 4, 4}
	p.Rounds = 4
	p.Bins = 256
	r := fitOK(t, d, p)
	for i, n := range r.TreeNodes {
		if n != 1 || nodeOK(t, r.Model, i, 0).Weight != 0 {
			t.Fatal(r.TreeNodes)
		}
	}
	for _, loss := range r.Loss {
		closeTo(t, loss, math.Log(2))
	}
}

// TestXORStop protects strict gain admission for a symmetric XOR sample.
// Depth alone must not authorize an unprofitable first split.
func TestXORStop(t *testing.T) {
	d, p := golden()
	d.Cols = 2
	d.X = []float64{0, 0, 0, 1, 1, 0, 1, 1}
	d.Y = []uint8{0, 1, 1, 0}
	p.Depth = 4
	p.Rounds = 3
	r := fitOK(t, d, p)
	if !slices.Equal(r.TreeNodes, []int{1, 1, 1}) {
		t.Fatal(r.TreeNodes)
	}
}

// TestNoFutureBins checks prefix invariance when finite extremes are appended to holdout.
// The entire original model and training loss remain unchanged.
func TestNoFutureBins(t *testing.T) {
	d, p := golden()
	p.Rounds = 5
	r := fitOK(t, d, p)
	baseline := fitOK(t, d, p)
	first := predictOK(t, r.Model, []float64{1, 2}, 2)
	second := predictOK(t, r.Model, []float64{1, 2, -math.MaxFloat64, math.MaxFloat64}, 4)
	if !slices.Equal(first.Margin, second.Margin[:2]) {
		t.Fatal("future suffix changed prefix")
	}
	sameModel(t, r, baseline)
}

// TestDetached mutates caller-owned inputs and diagnostics after successful Fit.
// A copied model handle and independent predictions must remain unchanged.
func TestDetached(t *testing.T) {
	d, p := golden()
	p.Rounds = 3
	r := fitOK(t, d, p)
	copyModel := r.Model
	first := predictOK(t, copyModel, []float64{1, 2}, 2)
	cut := nodeOK(t, r.Model, 0, 0)
	for i := range d.X {
		d.X[i] = math.NaN()
		d.Y[i] = 255
	}
	r.TreeNodes[0] = -1
	r.Loss[0] = math.NaN()
	r.Model = gbdt.Model{}
	q := predictOK(t, copyModel, []float64{1, 2}, 2)
	if !slices.Equal(q.Margin, first.Margin) || !slices.Equal(q.Probability, first.Probability) || nodeOK(t, copyModel, 0, 0) != cut {
		t.Fatal("alias")
	}
	q.Margin[0] = 99
	q.Probability[0] = 99
	again := predictOK(t, copyModel, []float64{1, 2}, 2)
	if !slices.Equal(first.Margin, again.Margin) || !slices.Equal(first.Probability, again.Probability) {
		t.Fatal("prediction aliases")
	}
}

// TestSignedZeroAndBins combines canonical zero thresholds with deduplicated ranks.
// It also checks strict MinGain admission at adjacent represented values.
func TestSignedZeroAndBins(t *testing.T) {
	d, p := golden()
	d.X = []float64{math.Copysign(0, -1), 0, 1, 2}
	p.Bins = 256
	r := fitOK(t, d, p)
	if math.Float64bits(nodeOK(t, r.Model, 0, 0).Threshold) != 0 {
		t.Fatal("zero threshold")
	}
	p.MinGain = 2.0 / 3
	r = fitOK(t, d, p)
	if r.TreeNodes[0] != 1 {
		t.Fatal("equal gain admitted")
	}
	p.MinGain = math.Nextafter(2.0/3, 0)
	r = fitOK(t, d, p)
	if r.TreeNodes[0] != 3 {
		t.Fatal("strict gain rejected")
	}
}

// TestValidation checks configuration, shape, values, classes and context precedence.
// Every failure must publish a nil result and the declared sentinel chain.
func TestValidation(t *testing.T) {
	d, p := golden()
	ctx := context.Background()
	r, e := gbdt.Fit(nil, gbdt.Data{}, gbdt.Plan{})
	mustErrorIs(t, e, gbdt.ErrNilContext)
	mustNilState(t, r, true, "nil")
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	r, e = gbdt.Fit(canceled, gbdt.Data{}, gbdt.Plan{})
	mustErrorIs(t, e, context.Canceled)
	mustNilState(t, r, true, "canceled")
	deadline, done := context.WithDeadline(ctx, time.Unix(0, 0))
	defer done()
	r, e = gbdt.Fit(deadline, d, p)
	mustErrorIs(t, e, context.DeadlineExceeded)
	mustNilState(t, r, true, "deadline")
	for _, tc := range []struct {
		name   string
		change func(*gbdt.Plan)
	}{
		{"rounds", func(p *gbdt.Plan) { p.Rounds = 0 }}, {"depthLow", func(p *gbdt.Plan) { p.Depth = 0 }}, {"depthHigh", func(p *gbdt.Plan) { p.Depth = 5 }}, {"binsLow", func(p *gbdt.Plan) { p.Bins = 1 }}, {"binsHigh", func(p *gbdt.Plan) { p.Bins = 257 }}, {"leaf", func(p *gbdt.Plan) { p.MinLeaf = 0 }}, {"rateNaN", func(p *gbdt.Plan) { p.LearnRate = math.NaN() }}, {"rateZero", func(p *gbdt.Plan) { p.LearnRate = 0 }}, {"rateHigh", func(p *gbdt.Plan) { p.LearnRate = 1.1 }}, {"lambdaInf", func(p *gbdt.Plan) { p.Lambda = math.Inf(1) }}, {"lambdaZero", func(p *gbdt.Plan) { p.Lambda = 0 }}, {"gainNaN", func(p *gbdt.Plan) { p.MinGain = math.NaN() }}, {"gainNegative", func(p *gbdt.Plan) { p.MinGain = -1 }}, {"cells", func(p *gbdt.Plan) { p.MaxCells = 0 }}, {"nodes", func(p *gbdt.Plan) { p.MaxNodes = 0 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := p
			tc.change(&bad)
			r, e := gbdt.Fit(ctx, gbdt.Data{}, bad)
			mustErrorIs(t, e, gbdt.ErrPlan)
			mustNilState(t, r, true, "plan")
		})
	}
	for _, tc := range []struct {
		name string
		data gbdt.Data
		want error
	}{
		{"negativeRows", gbdt.Data{Rows: -1, Cols: 1}, gbdt.ErrShape}, {"negativeCols", gbdt.Data{Rows: 4, Cols: -1}, gbdt.ErrShape}, {"zeroCols", gbdt.Data{Rows: 4}, gbdt.ErrShape}, {"shortX", gbdt.Data{Rows: 4, Cols: 1, X: d.X[:3], Y: d.Y}, gbdt.ErrShape}, {"shortY", gbdt.Data{Rows: 4, Cols: 1, X: d.X, Y: d.Y[:3]}, gbdt.ErrShape}, {"nan", gbdt.Data{Rows: 4, Cols: 1, X: []float64{0, math.NaN(), 2, 3}, Y: []uint8{2, 0, 1, 1}}, gbdt.ErrValue}, {"inf", gbdt.Data{Rows: 4, Cols: 1, X: []float64{0, math.Inf(-1), 2, 3}, Y: d.Y}, gbdt.ErrValue}, {"label", gbdt.Data{Rows: 4, Cols: 1, X: d.X, Y: []uint8{0, 0, 1, 2}}, gbdt.ErrValue}, {"allZero", gbdt.Data{Rows: 4, Cols: 1, X: d.X, Y: []uint8{0, 0, 0, 0}}, gbdt.ErrClass}, {"allOne", gbdt.Data{Rows: 4, Cols: 1, X: d.X, Y: []uint8{1, 1, 1, 1}}, gbdt.ErrClass},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, e := gbdt.Fit(ctx, tc.data, p)
			mustErrorIs(t, e, tc.want)
			mustNilState(t, r, true, "fit")
		})
	}
	p.MinLeaf = 5
	r, e = gbdt.Fit(ctx, d, p)
	mustErrorIs(t, e, gbdt.ErrShape)
	mustNilState(t, r, true, "leaf shape")
}

// TestBudgetOverflow probes both count-product and byte-admission failures.
// Even a constant dataset reserves the requested full-depth node budget.
func TestBudgetOverflow(t *testing.T) {
	d, p := golden()
	ctx := context.Background()
	maxInt := int(^uint(0) >> 1)
	for _, tc := range []struct {
		data gbdt.Data
		plan gbdt.Plan
		want error
	}{
		{gbdt.Data{Rows: maxInt, Cols: 2}, p, gbdt.ErrShape},
		{d, func() gbdt.Plan { v := p; v.MaxCells = 3; return v }(), gbdt.ErrBudget},
		{d, func() gbdt.Plan { v := p; v.Rounds = maxInt; v.MaxNodes = maxInt; return v }(), gbdt.ErrBudget},
		{d, func() gbdt.Plan { v := p; v.Rounds = maxInt / 3; v.MaxNodes = maxInt; return v }(), gbdt.ErrBudget},
		{gbdt.Data{Rows: 4, Cols: 1, X: []float64{1, 1, 1, 1}, Y: d.Y}, func() gbdt.Plan { v := p; v.Depth = 4; v.MaxNodes = 30; return v }(), gbdt.ErrBudget},
	} {
		r, e := gbdt.Fit(ctx, tc.data, tc.plan)
		mustErrorIs(t, e, tc.want)
		mustNilState(t, r, true, "budget")
	}
	p.MaxCells = 4
	r := fitOK(t, d, p)
	q, e := gbdt.Predict(ctx, r.Model, []float64{0, 0, 0, 0, math.NaN()}, 5)
	mustErrorIs(t, e, gbdt.ErrBudget)
	mustNilState(t, q, true, "prediction budget")
	d.Cols = 2
	d.X = []float64{0, 0, 1, 1, 2, 2, 3, 3}
	p.MaxCells = 8
	r = fitOK(t, d, p)
	q, e = gbdt.Predict(ctx, r.Model, nil, maxInt)
	mustErrorIs(t, e, gbdt.ErrShape)
	mustNilState(t, q, true, "predict overflow")
}

// TestPredictValidation checks the independent prediction admission boundary.
// Zero rows are valid only with a fitted model and exact empty input shape.
func TestPredictValidation(t *testing.T) {
	d, p := golden()
	r := fitOK(t, d, p)
	ctx := context.Background()
	c, cancel := context.WithCancel(ctx)
	cancel()
	for _, tc := range []struct {
		ctx  context.Context
		m    gbdt.Model
		x    []float64
		n    int
		want error
	}{
		{nil, gbdt.Model{}, nil, -1, gbdt.ErrNilContext}, {c, gbdt.Model{}, nil, -1, context.Canceled}, {ctx, gbdt.Model{}, nil, -1, gbdt.ErrModel}, {ctx, r.Model, nil, -1, gbdt.ErrShape}, {ctx, r.Model, nil, 1, gbdt.ErrShape}, {ctx, r.Model, []float64{1}, 0, gbdt.ErrShape}, {ctx, r.Model, []float64{math.Inf(1)}, 1, gbdt.ErrValue},
	} {
		q, e := gbdt.Predict(tc.ctx, tc.m, tc.x, tc.n)
		mustErrorIs(t, e, tc.want)
		mustNilState(t, q, true, "predict")
	}
	q := predictOK(t, r.Model, nil, 0)
	if q.Margin == nil || q.Probability == nil || len(q.Margin) != 0 || len(q.Probability) != 0 {
		t.Fatal(q)
	}
}

// TestCancelBeforePublish sweeps every observed cancellation checkpoint.
// The caller must never receive a partially trained model or prediction.
func TestCancelBeforePublish(t *testing.T) {
	_, p := golden()
	p.Rounds = 2
	p.Depth = 2
	d := fixture(257, 3)
	p.MinLeaf = 1
	p.Bins = 8
	probe := newCountContext(0)
	r, e := gbdt.Fit(probe, d, p)
	probe.cancel()
	if e != nil {
		t.Fatal(e)
	}
	// Sweep every actual checkpoint, including the last one immediately before publication.
	for at := 1; at <= probe.calls; at++ {
		c := newCountContext(at)
		out, e := gbdt.Fit(c, d, p)
		c.cancel()
		if out != nil {
			t.Fatalf("fit checkpoint %d published", at)
		}
		mustErrorIs(t, e, context.Canceled)
	}
	probe = newCountContext(0)
	q, e := gbdt.Predict(probe, r.Model, d.X, d.Rows)
	probe.cancel()
	if q == nil || e != nil {
		t.Fatal(e)
	}
	for at := 1; at <= probe.calls; at++ {
		c := newCountContext(at)
		out, e := gbdt.Predict(c, r.Model, d.X, d.Rows)
		c.cancel()
		if out != nil {
			t.Fatalf("predict checkpoint %d published", at)
		}
		mustErrorIs(t, e, context.Canceled)
	}
}

// TestConcurrent reads immutable nodes and predictions from several workers.
// Workers report errors through a channel; only the owner goroutine fails the test.
func TestConcurrent(t *testing.T) {
	d, p := golden()
	p.Rounds = 4
	r := fitOK(t, d, p)
	want := predictOK(t, r.Model, d.X, d.Rows)
	cut := nodeOK(t, r.Model, 0, 0)
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 64; i++ {
				q, e := gbdt.Predict(context.Background(), r.Model, d.X, d.Rows)
				c, ok := r.Model.Node(0, 0)
				// Report a real error chain separately from a successful-but-invalid artifact.
				if e != nil {
					errs <- fmt.Errorf("concurrent prediction: %w", e)
					return
				}
				if q == nil || !ok || c != cut || !slices.Equal(q.Margin, want.Margin) || !slices.Equal(q.Probability, want.Probability) {
					errs <- errors.New("concurrent prediction or node differs from the reference")
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Fatal(e)
	}
}

// TestSaturatedTails drives positive margins past probability rounding to one.
// Nonzero leaf steps and positive loss demonstrate retained gradient and curvature.
func TestSaturatedTails(t *testing.T) {
	d, p := golden()
	p.Rounds = 50
	p.Lambda = math.SmallestNonzeroFloat64
	p.MaxNodes = 1024
	r := fitOK(t, d, p)
	q := predictOK(t, r.Model, d.X, d.Rows)
	if q.Margin[2] < 40 || q.Probability[2] != 1 || r.Loss[40] <= 0 {
		t.Fatal(q, r.Loss[40])
	}
	leaf := nodeOK(t, r.Model, 39, 2)
	if leaf.Weight <= 0 || leaf.Weight < 0.99 {
		t.Fatal("lost positive-class tail", leaf)
	}
	for i := 1; i < len(r.Loss); i++ {
		if r.Loss[i] >= r.Loss[i-1] {
			t.Fatal("loss stalled", i)
		}
	}
}

// TestRepeatLarge repeats a nontrivial deep multi-column fit and prediction.
// It also checks the final training loss against an independent softplus replay.
func TestRepeatLarge(t *testing.T) {
	d := fixture(257, 5)
	p := gbdt.Plan{Rounds: 7, Depth: 4, Bins: 128, MinLeaf: 3, LearnRate: 0.4, Lambda: 0.2, MaxCells: 4096, MaxNodes: 1024}
	a, b := fitOK(t, d, p), fitOK(t, d, p)
	sameModel(t, a, b)
	q := predictOK(t, a.Model, d.X, d.Rows)
	loss := 0.0
	for i, z := range q.Margin {
		if d.Y[i] == 1 {
			z = -z
		}
		loss += max(z, 0) + math.Log1p(math.Exp(-math.Abs(z)))
	}
	closeTo(t, a.Loss[len(a.Loss)-1], loss/float64(d.Rows))
}

// TestNumericFailure drives a mixed rare-event leaf through an undamped Newton
// overshoot. The next candidate has nonzero gradient and underflowed curvature.
func TestNumericFailure(t *testing.T) {
	const n = 1024
	d := gbdt.Data{Rows: n, Cols: 1, X: make([]float64, n), Y: make([]uint8, n)}
	for i := 1; i < n; i++ {
		d.Y[i] = 1
		if i >= 4 {
			d.X[i] = 1
		}
	}
	p := gbdt.Plan{Rounds: 3, Depth: 1, Bins: 256, MinLeaf: 1, LearnRate: 1, Lambda: math.SmallestNonzeroFloat64, MaxCells: n, MaxNodes: 9}
	r, e := gbdt.Fit(context.Background(), d, p)
	mustErrorIs(t, e, gbdt.ErrNumeric)
	mustNilState(t, r, true, "numeric failure")
	// A shorter independent fit publishes the actual unpenalized loss even when it grows.
	p.Rounds = 2
	r = fitOK(t, d, p)
	if r.Loss[1] <= r.Loss[0] || r.Loss[2] <= r.Loss[1] {
		t.Fatal("expected Newton overshoot", r.Loss)
	}
}

// TestFacadeParity protects the single-kernel contract and every wrapper's error path.
func TestFacadeParity(t *testing.T) {
	ctx := context.Background()
	d, p := golden()
	p.Rounds = 4
	r := fitOK(t, d, p)
	flat, err := gbdt.FitRows(ctx, d.X, d.Y, d.Cols, p)
	if err != nil || flat == nil {
		t.Fatalf("FitRows: %v", err)
	}
	sameModel(t, r, flat)
	batch := predictOK(t, r.Model, d.X, d.Rows)
	method, err := r.Model.Predict(ctx, d.X, d.Rows)
	if err != nil || method == nil || !slices.Equal(method.Margin, batch.Margin) || !slices.Equal(method.Probability, batch.Probability) {
		t.Fatalf("batch facade: %v", err)
	}
	for i := range d.Y {
		row := d.X[i*d.Cols : (i+1)*d.Cols]
		one, err := r.Model.PredictRow(ctx, row)
		if err != nil || one == nil || len(one.Margin) != 1 || len(one.Probability) != 1 {
			t.Fatalf("row %d: %v", i, err)
		}
		prob, err := r.Model.PredictProbability(ctx, row)
		if err != nil || one.Margin[0] != batch.Margin[i] || one.Probability[0] != batch.Probability[i] || prob != batch.Probability[i] {
			t.Fatalf("row %d differs from canonical batch: %v", i, err)
		}
	}
	bad, err := gbdt.FitRows(nil, nil, nil, 0, gbdt.Plan{})
	mustErrorIs(t, err, gbdt.ErrNilContext)
	mustNilState(t, bad, true, "flat fit")
	bad, err = gbdt.FitRows(ctx, d.X[:3], d.Y, d.Cols, p)
	mustErrorIs(t, err, gbdt.ErrShape)
	mustNilState(t, bad, true, "flat shape")
	var zero gbdt.Model
	for _, test := range []struct {
		m    gbdt.Model
		ctx  context.Context
		row  []float64
		want error
	}{
		{zero, nil, nil, gbdt.ErrNilContext}, {zero, ctx, nil, gbdt.ErrModel}, {r.Model, ctx, nil, gbdt.ErrShape}, {r.Model, ctx, []float64{math.NaN()}, gbdt.ErrValue},
	} {
		out, err := test.m.PredictRow(test.ctx, test.row)
		mustErrorIs(t, err, test.want)
		mustNilState(t, out, true, "row facade")
		prob, err := test.m.PredictProbability(test.ctx, test.row)
		mustErrorIs(t, err, test.want)
		if prob != 0 {
			t.Fatal("partial probability")
		}
	}
	mustNilState(t, &gbdt.FitResult{}, false, "non-nil zero fit")
	mustNilState(t, &gbdt.PredictionResult{}, false, "non-nil zero prediction")
}

// TestPortableAllocationLimit rejects an otherwise int-representable giant plan
// before allocating even one tree or inspecting the training values.
func TestPortableAllocationLimit(t *testing.T) {
	d, p := golden()
	maxInt := int(^uint(0) >> 1)
	// On a 64-bit target this exceeds the portable payload ceiling without
	// overflowing the node count or the signed byte arithmetic. On 32-bit the
	// ordinary byte bound already rejects it.
	p.Rounds = maxInt / 1024
	if maxInt == math.MaxInt32 {
		// The 32-bit target needs a smaller divisor to exceed its byte ceiling.
		p.Rounds = maxInt / 128
	}
	p.MaxNodes = maxInt
	d.X[0] = math.NaN()
	r, err := gbdt.Fit(context.Background(), d, p)
	mustErrorIs(t, err, gbdt.ErrBudget)
	mustNilState(t, r, true, "allocation limit")
}

// TestFullByteBinRange verifies that the maximum byte code (255) is not wrapped
// and that the largest observed value is excluded as a split threshold.
func TestFullByteBinRange(t *testing.T) {
	const n = 256
	d := gbdt.Data{Rows: n, Cols: 1, X: make([]float64, n), Y: make([]uint8, n)}
	for i := range d.X {
		d.X[i] = float64(i)
	}
	d.Y[n-1] = 1
	p := gbdt.Plan{Rounds: 1, Depth: 1, Bins: n, MinLeaf: 1, LearnRate: 0.5, Lambda: 1, MaxCells: n, MaxNodes: 3}
	r := fitOK(t, d, p)
	root := nodeOK(t, r.Model, 0, 0)
	if root.Leaf || root.Feature != 0 || root.Threshold != n-2 {
		t.Fatalf("root %+v", root)
	}
	q := predictOK(t, r.Model, []float64{n - 2, math.Nextafter(n-2, math.Inf(1)), n - 1}, 3)
	if q.Margin[0] >= q.Margin[1] || q.Margin[1] != q.Margin[2] {
		t.Fatal(q.Margin)
	}
	p.MinLeaf = 2
	r = fitOK(t, d, p)
	root = nodeOK(t, r.Model, 0, 0)
	if root.Leaf || root.Threshold != n-3 {
		t.Fatalf("MinLeaf boundary %+v", root)
	}
}

// TestNegativeSaturatedTail mirrors the positive-class saturation case and
// tests the signed gradient on both sides of the binary logistic loss.
func TestNegativeSaturatedTail(t *testing.T) {
	d, p := golden()
	for i := range d.Y {
		d.Y[i] = 1 - d.Y[i]
	}
	p.Rounds = 50
	p.Lambda = math.SmallestNonzeroFloat64
	r := fitOK(t, d, p)
	q := predictOK(t, r.Model, d.X, d.Rows)
	if q.Margin[2] >= -40 || q.Probability[2] <= 0 || r.Loss[40] <= 0 {
		t.Fatal(q, r.Loss[40])
	}
	leaf := nodeOK(t, r.Model, 39, 2)
	if leaf.Weight >= -0.99 {
		t.Fatal("lost negative-class tail", leaf)
	}
}

// TestLongPredictionCancellation crosses the 256-round polling boundary even
// for a single observation. Cancellation must not return a partially summed margin.
func TestLongPredictionCancellation(t *testing.T) {
	d, p := golden()
	p.Rounds = 257
	p.MaxNodes = 3 * p.Rounds
	r := fitOK(t, d, p)
	probe := newCountContext(0)
	q, err := r.Model.PredictRow(probe, []float64{1})
	probe.cancel()
	if err != nil || q == nil {
		t.Fatal(err)
	}
	for at := 1; at <= probe.calls; at++ {
		c := newCountContext(at)
		q, err = r.Model.PredictRow(c, []float64{1})
		c.cancel()
		mustErrorIs(t, err, context.Canceled)
		mustNilState(t, q, true, "long prediction")
	}
}

// FuzzAdmission checks complete sentinel precedence on a bounded fixture without
// allocating a matrix from untrusted dimensions. Valid multidimensional shapes
// and mixed/invalid label sequences all reach the public boundary.
func FuzzAdmission(f *testing.F) {
	f.Add(4, 1, 2, []byte{0, 0, 1, 1})
	f.Add(4, 3, 256, []byte{0, 1, 0, 1})
	f.Add(2, 4, 3, []byte{1, 2})
	f.Add(4, 2, 4, []byte{1, 1, 1, 1})
	f.Add(-1, 1, 2, []byte{0})
	f.Add(4, 1, 257, []byte{0, 1})
	f.Add(int(^uint(0)>>1), 2, 2, []byte{1})
	f.Fuzz(func(t *testing.T, rows, cols, bins int, labels []byte) {
		const maxFixtureRows = 64
		const maxFixtureCols = 4
		if len(labels) > maxFixtureRows {
			return
		}
		_, p := golden()
		p.Bins = bins
		// Independently bound the actual borrowed storage, not the asserted shape.
		width := max(1, min(cols, maxFixtureCols))
		d := gbdt.Data{Rows: rows, Cols: cols, X: make([]float64, len(labels)*width), Y: labels}
		// Distinct finite feature values exercise successful nonconstant training paths.
		for i := range d.X {
			d.X[i] = float64(i%7 - 3)
		}
		want := referenceAdmission(d, p)
		r, err := gbdt.Fit(context.Background(), d, p)
		if want != nil {
			mustErrorIs(t, err, want)
			mustNilState(t, r, true, "fuzz fit")
			return
		}
		if err != nil || r == nil || len(r.Loss) != p.Rounds+1 || r.Model.FeatureCount() != cols {
			t.Fatalf("unexpected success shape or error: %v", err)
		}
		q, err := gbdt.Predict(context.Background(), r.Model, d.X, rows)
		if err != nil || q == nil || len(q.Margin) != rows || len(q.Probability) != rows {
			t.Fatalf("replay: %v", err)
		}
	})
}

// TestImmutableMetadata inspects a model without relying on FitResult diagnostics.
// A caller can discard those diagnostics and still enumerate every real tree node.
func TestImmutableMetadata(t *testing.T) {
	var zero gbdt.Model
	mustEqualInt(t, zero.FeatureCount(), 0, "zero features")
	mustEqualInt(t, zero.RoundCount(), 0, "zero rounds")
	if count, ok := zero.NodeCount(0); count != 0 || ok {
		t.Fatal("zero model reported a tree")
	}
	d, p := golden()
	p.Rounds = 3
	fit := fitOK(t, d, p)
	m := fit.Model
	counts := slices.Clone(fit.TreeNodes)
	// Deliberately discard all caller-owned diagnostic storage and the original handle.
	clear(fit.TreeNodes)
	fit.TreeNodes, fit.Loss, fit.Model = nil, nil, gbdt.Model{}
	mustEqualInt(t, m.FeatureCount(), d.Cols, "fitted features")
	mustEqualInt(t, m.RoundCount(), p.Rounds, "fitted rounds")
	for round, want := range counts {
		count, ok := m.NodeCount(round)
		if !ok || count != want {
			t.Fatalf("round %d: count=%d want=%d present=%t", round, count, want, ok)
		}
		for node := 0; node < count; node++ {
			nodeOK(t, m, round, node)
		}
		if cut, ok := m.Node(round, count); ok || cut != (gbdt.Cut{}) {
			t.Fatal("reserved capacity exposed as real node")
		}
	}
	for _, round := range []int{-1, p.Rounds, math.MaxInt} {
		if count, ok := m.NodeCount(round); count != 0 || ok {
			t.Fatal("absent round reported a count", round, count, ok)
		}
	}
	// A constant-feature fit retains one actual node despite reserving a complete tree.
	for i := range d.X {
		d.X[i] = 3
	}
	p.Depth = 4
	constant := fitOK(t, d, p)
	if count, ok := constant.Model.NodeCount(0); count != 1 || !ok {
		t.Fatal("actual constant-tree size", count, ok)
	}
}

// TestUnusedColumnStillValidated prevents a fast path from skipping an invalid
// feature just because no tree uses it. Empty batches still need a valid model.
func TestUnusedColumnStillValidated(t *testing.T) {
	d, p := golden()
	d.Cols, d.X = 2, []float64{0, 9, 1, 9, 2, 9, 3, 9}
	m := fitOK(t, d, p).Model
	for _, v := range []float64{math.NaN(), math.Inf(-1), math.Inf(1)} {
		result, err := m.PredictRow(context.Background(), []float64{1, v})
		mustErrorIs(t, err, gbdt.ErrValue)
		mustNilState(t, result, true, "unused column")
	}
	result, err := m.Predict(context.Background(), nil, 0)
	if err != nil || result == nil || result.Margin == nil || result.Probability == nil || len(result.Margin) != 0 || len(result.Probability) != 0 {
		t.Fatalf("empty batch: %v, %v", result, err)
	}
}

// TestMinGainRepresentableBoundary checks strict comparison at an actual split gain.
// An adjacent binary64 value below the analytical gain admits the split, whereas
// equality and the adjacent value above it reject the split without epsilon drift.
// This uses the public golden fixture with two gradients of magnitude one and
// child denominators 1.5, so the represented gain is exactly float64(2)/3.
func TestMinGainRepresentableBoundary(t *testing.T) {
	// The analytical golden gain is independent of any fitted artifact.
	const gain = 2.0 / 3.0
	for _, tc := range []struct {
		name  string
		floor float64
		nodes int
	}{
		{"below", math.Nextafter(gain, math.Inf(-1)), 3},
		{"equal", gain, 1},
		{"above", math.Nextafter(gain, math.Inf(1)), 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Each case owns its input and changes only the split admission floor.
			d, p := golden()
			p.MinGain = tc.floor
			r := fitOK(t, d, p)
			count, ok := r.Model.NodeCount(0)
			if !ok || count != tc.nodes || r.TreeNodes[0] != tc.nodes {
				t.Fatalf("floor %.17g: nodes=%d present=%t want=%d", tc.floor, count, ok, tc.nodes)
			}
			root := nodeOK(t, r.Model, 0, 0)
			// Inspect the admitted topology and the represented gain, not an approximate rank.
			if tc.nodes == 3 && (root.Leaf || root.Feature != 0 || root.Threshold != 1 || root.Gain != gain) {
				t.Fatalf("unexpected strict winner: %+v", root)
			}
			if tc.nodes == 1 && (!root.Leaf || root.Feature != -1 || root.Weight != 0) {
				t.Fatalf("unexpected terminal node: %+v", root)
			}
		})
	}
}

// TestUnbalancedConstantPrior checks the analytical class-frequency intercept
// on a sample where no feature can split. This anchors the initial loss and
// probability for both majority-class directions without a balanced-only oracle.
func TestUnbalancedConstantPrior(t *testing.T) {
	for _, positives := range []int{1, 3} {
		// Four equal observations provide no candidate threshold, regardless of labels.
		d, p := golden()
		d.X = []float64{7, 7, 7, 7}
		for i := range d.Y {
			d.Y[i] = 0
			if i < positives {
				d.Y[i] = 1
			}
		}
		p.Rounds = 3
		p.Bins = 256
		// Compute the prior and entropy directly from class counts, not fitted nodes.
		prior := float64(positives) / float64(d.Rows)
		base := math.Log(prior / (1 - prior))
		entropy := -prior*math.Log(prior) - (1-prior)*math.Log1p(-prior)
		r := fitOK(t, d, p)
		if !slices.Equal(r.TreeNodes, []int{1, 1, 1}) || len(r.Loss) != p.Rounds+1 {
			t.Fatalf("constant sample diagnostics: %v / %v", r.TreeNodes, r.Loss)
		}
		for _, loss := range r.Loss {
			closeTo(t, loss, entropy)
		}
		// The theoretical Newton residual is zero; allow the documented float rounding.
		for round := 0; round < r.Model.RoundCount(); round++ {
			cut := nodeOK(t, r.Model, round, 0)
			if !cut.Leaf || cut.Rows != d.Rows || cut.Feature != -1 {
				t.Fatalf("constant sample leaf: %+v", cut)
			}
			closeTo(t, cut.Weight, 0)
		}
		q := predictOK(t, r.Model, []float64{-math.MaxFloat64, 7, math.MaxFloat64}, 3)
		for i := range q.Margin {
			closeTo(t, q.Margin[i], base)
			closeTo(t, q.Probability[i], prior)
		}
	}
}
