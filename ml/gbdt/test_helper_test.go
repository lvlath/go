// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package gbdt_test

import (
	"context"
	"errors"
	"github.com/lvlath/go/ml/gbdt"
	"math"
	"math/big"
	"math/bits"
	"slices"
	"testing"
)

func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v want %v", err, target)
	}
}
func mustNilState(t *testing.T, v any, want bool, op string) {
	t.Helper()
	if isNilLike(v) != want {
		t.Fatalf("%s: nil state != %v", op, want)
	}
}
func isNilLike(v any) bool {
	if v == nil {
		return true
	}
	if n, ok := v.(interface{ IsNil() bool }); ok {
		return n.IsNil()
	}
	return false
}
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %v want %v", op, got, want)
	}
}
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d want %d", op, got, want)
	}
}
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q want %q", op, got, want)
	}
}
func closeTo(t *testing.T, got, want float64) {
	t.Helper()
	if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-want) > 1e-12+1e-11*math.Abs(want) {
		t.Fatalf("got %.17g want %.17g", got, want)
	}
}
func golden() (gbdt.Data, gbdt.Plan) {
	return gbdt.Data{Rows: 4, Cols: 1, X: []float64{0, 1, 2, 3}, Y: []uint8{0, 0, 1, 1}}, gbdt.Plan{Rounds: 1, Depth: 1, Bins: 2, MinLeaf: 2, LearnRate: 1, Lambda: 1, MaxCells: 1024, MaxNodes: 1024}
}
func fitOK(t testing.TB, d gbdt.Data, p gbdt.Plan) *gbdt.FitResult {
	t.Helper()
	r, e := gbdt.Fit(context.Background(), d, p)
	if e != nil || r == nil {
		t.Fatalf("fit: %v", e)
	}
	return r
}
func predictOK(t testing.TB, m gbdt.Model, x []float64, rows int) *gbdt.PredictionResult {
	t.Helper()
	r, e := gbdt.Predict(context.Background(), m, x, rows)
	if e != nil || r == nil {
		t.Fatalf("predict: %v", e)
	}
	return r
}
func nodeOK(t testing.TB, m gbdt.Model, round, index int) gbdt.Cut {
	t.Helper()
	c, ok := m.Node(round, index)
	if !ok {
		t.Fatalf("missing node %d/%d", round, index)
	}
	return c
}
func sameModel(t testing.TB, a, b *gbdt.FitResult) {
	t.Helper()
	if len(a.Loss) != len(b.Loss) || len(a.TreeNodes) != len(b.TreeNodes) {
		t.Fatal("diagnostic shape")
	}
	for i, v := range a.Loss {
		if math.Float64bits(v) != math.Float64bits(b.Loss[i]) {
			t.Fatalf("loss %d changed", i)
		}
	}
	for r, n := range a.TreeNodes {
		if n != b.TreeNodes[r] {
			t.Fatalf("tree %d size changed", r)
		}
		for j := 0; j < n; j++ {
			if nodeOK(t, a.Model, r, j) != nodeOK(t, b.Model, r, j) {
				t.Fatalf("node %d/%d changed", r, j)
			}
		}
	}
}

// countContext drives a real cancelable context at a deterministic Err checkpoint.
// The test owns the wrapper and never shares it across workers.
type countContext struct {
	context.Context
	cancel    context.CancelFunc
	calls, at int
}

func newCountContext(at int) *countContext {
	c, cancel := context.WithCancel(context.Background())
	return &countContext{Context: c, cancel: cancel, at: at}
}
func (c *countContext) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

func fixture(n, d int) gbdt.Data {
	x := make([]float64, n*d)
	y := make([]uint8, n)
	// An integer recurrence makes identical inputs on every architecture and run.
	var state uint64 = 72341
	for i := 0; i < n; i++ {
		for j := 0; j < d; j++ {
			state = state*6364136223846793005 + 1
			x[i*d+j] = float64((state>>32)%4096) / 4096
		}
		if x[i*d]+0.8*x[i*d+min(1, d-1)] > 0.85 {
			y[i] = 1
		}
	}
	// Guarantee both classes without altering matrix shape.
	y[0], y[n-1] = 0, 1
	return gbdt.Data{Rows: n, Cols: d, X: x, Y: y}
}

// oracleLimit bounds the finite exhaustive domain; the real-valued input space is infinite.
const oracleLimit = 6

// referenceCuts obtains observed quantiles by independently sorting a tiny column.
// Direct rank multiplication is safe in this intentionally bounded oracle only.
func referenceCuts(d gbdt.Data, col, bins int) []float64 {
	values := make([]float64, d.Rows)
	for row := range values {
		values[row] = d.X[row*d.Cols+col]
		if values[row] == 0 {
			values[row] = 0
		}
	}
	slices.Sort(values)
	var cuts []float64
	for b := 1; b < bins; b++ {
		v := values[(b*d.Rows+bins-1)/bins-1]
		if v != values[len(values)-1] && (len(cuts) == 0 || v != cuts[len(cuts)-1]) {
			cuts = append(cuts, v)
		}
	}
	return cuts
}

// referenceGroup represents the exactly rounded sums of a tiny constant-margin group.
// Score and weight then follow the specified binary64 operations on those sums.
type referenceGroup struct{ score, weight float64 }
type referenceTable [oracleLimit + 1][oracleLimit + 1]referenceGroup

// referenceGroups computes the first-round derivative sums by exact rational
// arithmetic on represented derivatives, independent of Neumaier accumulation.
// For balanced samples these are exactly G=(m-2*k)/2 and H=m/4. In the binary
// feature domain each candidate has just one bucket on either side, so there
// is no extra rounding from combining multiple nonempty bucket totals.
func referenceGroups(n, positives int, lambda float64) referenceTable {
	margin := math.Log(float64(positives) / float64(n-positives))
	var p, q float64
	// Compute the represented sigmoid tails from the mathematical definition.
	// Separate branches avoid subtracting a rounded probability from one.
	if margin >= 0 {
		e := math.Exp(-margin)
		p = 1 / (1 + e)
		q = e / (1 + e)
	} else {
		e := math.Exp(margin)
		p = e / (1 + e)
		q = 1 / (1 + e)
	}
	curvature := new(big.Rat).SetFloat64(p * q)
	g0, g1 := new(big.Rat).SetFloat64(p), new(big.Rat).SetFloat64(-q)
	var table referenceTable
	for count := 1; count <= n; count++ {
		for ones := 0; ones <= count; ones++ {
			g := new(big.Rat).Add(new(big.Rat).Mul(g0, big.NewRat(int64(count-ones), 1)), new(big.Rat).Mul(g1, big.NewRat(int64(ones), 1)))
			h := new(big.Rat).Mul(curvature, big.NewRat(int64(count), 1))
			G, _ := g.Float64()
			H, _ := h.Float64()
			table[count][ones] = referenceGroup{score: (G * G) / (H + lambda), weight: -G / (H + lambda)}
		}
	}
	return table
}

// oracleCut carries a direct mask of original rows satisfying one observed threshold.
// Intersecting masks partitions a node without building any histograms.
type oracleCut struct {
	feature   int
	threshold float64
	mask      uint8
}

// referenceCandidates scans each original row at every independently obtained cut.
func referenceCandidates(d gbdt.Data, bins int) []oracleCut {
	var out []oracleCut
	for col := 0; col < d.Cols; col++ {
		for _, threshold := range referenceCuts(d, col, bins) {
			var mask uint8
			for row := 0; row < d.Rows; row++ {
				if d.X[row*d.Cols+col] <= threshold {
					mask |= uint8(1) << row
				}
			}
			out = append(out, oracleCut{col, threshold, mask})
		}
	}
	return out
}

// checkReferenceTree audits every actual node recursively using direct row masks.
// All discrete choices are exact; tolerance applies solely to reported floats.
// This oracle is used for binary features and balanced multi-valued fixtures,
// where the independent rounded sums agree with the required histogram boundaries.
func checkReferenceTree(t *testing.T, m gbdt.Model, p gbdt.Plan, table *referenceTable, candidates []oracleCut, labels, rows uint8, depth, index int) int {
	t.Helper()
	count := bits.OnesCount8(rows)
	ones := bits.OnesCount8(rows & labels)
	parent := table[count][ones]
	bestGain := p.MinGain
	var best oracleCut
	found := false
	if depth < p.Depth {
		for _, cut := range candidates {
			l, r := rows&cut.mask, rows&^cut.mask
			lc, rc := bits.OnesCount8(l), bits.OnesCount8(r)
			if lc < p.MinLeaf || rc < p.MinLeaf {
				continue
			}
			gain := 0.5 * (table[lc][bits.OnesCount8(l&labels)].score + table[rc][bits.OnesCount8(r&labels)].score - parent.score)
			if gain > bestGain {
				bestGain, best, found = gain, cut, true
			}
		}
	}
	got, ok := m.Node(0, index)
	if !ok || got.Rows != count {
		t.Fatalf("node %d rows=%d want=%d present=%t", index, got.Rows, count, ok)
	}
	if !found {
		if !got.Leaf || got.Feature != -1 || math.Float64bits(got.Threshold) != 0 || math.Float64bits(got.Gain) != 0 {
			t.Fatalf("expected leaf at %d: %+v", index, got)
		}
		closeTo(t, got.Weight, parent.weight)
		return index + 1
	}
	if got.Leaf || got.Feature != best.feature || got.Threshold != best.threshold || math.Float64bits(got.Weight) != 0 {
		t.Fatalf("node %d = %+v want feature=%d threshold=%g gain=%g rows=%08b labels=%08b", index, got, best.feature, best.threshold, bestGain, rows, labels)
	}
	closeTo(t, got.Gain, bestGain)
	next := checkReferenceTree(t, m, p, table, candidates, labels, rows&best.mask, depth+1, index+1)
	return checkReferenceTree(t, m, p, table, candidates, labels, rows&^best.mask, depth+1, next)
}

// auditLabels enumerates every nonconstant binary target on one feature matrix.
// Failure identifies the feature matrix and label mask without inspecting internals.
func auditLabels(t *testing.T, d gbdt.Data, p gbdt.Plan, tables *[oracleLimit + 1]referenceTable, balancedOnly bool) {
	t.Helper()
	candidates := referenceCandidates(d, p.Bins)
	all := uint8((1 << d.Rows) - 1)
	for labels := uint8(1); labels < all; labels++ {
		ones := bits.OnesCount8(labels)
		if balancedOnly && ones*2 != d.Rows {
			continue
		}
		for i := range d.Y {
			d.Y[i] = (labels >> i) & 1
		}
		fit, err := gbdt.Fit(context.Background(), d, p)
		if err != nil || fit == nil {
			t.Fatalf("fit matrix=%v labels=%08b: %v", d.X, labels, err)
		}
		end := checkReferenceTree(t, fit.Model, p, &tables[ones], candidates, labels, all, 0, 0)
		if end != fit.TreeNodes[0] {
			t.Fatalf("preorder=%d want %d", end, fit.TreeNodes[0])
		}
	}
}
