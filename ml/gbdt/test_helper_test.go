// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package gbdt_test provides independent reference arithmetic and deterministic fixtures.
// Helpers never consult private bin codes, accumulators or fitted state as an oracle input.
package gbdt_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"slices"
	"testing"

	"github.com/lvlath/go/ml/gbdt"
)

// mustErrorIs checks the sentinel chain rather than the diagnostic string.
// It keeps wrapped cancellation and package error classes independently observable.
func mustErrorIs(t *testing.T, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v want %v", err, target)
	}
}

// mustNilState checks a possibly typed-nil result through its nilability contract.
// It does not inspect or validate successful result fields.
func mustNilState(t *testing.T, v any, want bool, op string) {
	t.Helper()
	if isNilLike(v) != want {
		t.Fatalf("%s: nil state != %v", op, want)
	}
}

// isNilLike recognizes nil interfaces and the explicit structural Nilable contract.
// Unrelated non-nil values are not interpreted using reflection.
func isNilLike(v any) bool {
	if v == nil {
		return true
	}
	if n, ok := v.(interface{ IsNil() bool }); ok {
		return n.IsNil()
	}
	return false
}

// mustEqualBool compares one exact Boolean contract field.
// It reports the operation so admission and presence failures remain distinguishable.
func mustEqualBool(t *testing.T, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %v want %v", op, got, want)
	}
}

// mustEqualInt checks exact counts, indices or dimensions.
// Numerical tolerances are inappropriate for these discrete outputs.
func mustEqualInt(t *testing.T, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d want %d", op, got, want)
	}
}

// mustEqualString compares deterministic descriptive output without classifying errors.
// Sentinel classification belongs exclusively to mustErrorIs.
func mustEqualString(t *testing.T, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q want %q", op, got, want)
	}
}

// closeTo compares an independently computed binary64 reference using the declared
// absolute-plus-relative tolerance. It is not used to select a production split.
func closeTo(t *testing.T, got, want float64) {
	// Register the helper only on failure, avoiding millions of testing locks
	// in the exhaustive oracle's successful numerical comparisons.
	if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-want) > 1e-12+1e-11*math.Abs(want) {
		t.Helper()
		t.Fatalf("got %.17g want %.17g", got, want)
	}
}

// golden returns a detached four-row split witness with analytically known weights.
// Fresh slices let each test mutate its own fixture without cross-test interference.
func golden() (gbdt.Data, gbdt.Plan) {
	return gbdt.Data{Rows: 4, Cols: 1, X: []float64{0, 1, 2, 3}, Y: []uint8{0, 0, 1, 1}}, gbdt.Plan{Rounds: 1, Depth: 1, Bins: 2, MinLeaf: 2, LearnRate: 1, Lambda: 1, MaxCells: 1024, MaxNodes: 1024}
}

// fitOK invokes the canonical public training boundary and rejects incomplete success.
// It is used only when the fixture is expected to be admitted.
func fitOK(t testing.TB, d gbdt.Data, p gbdt.Plan) *gbdt.FitResult {
	t.Helper()
	r, e := gbdt.Fit(context.Background(), d, p)
	if e != nil || r == nil {
		t.Fatalf("fit: %v", e)
	}
	return r
}

// predictOK invokes canonical batch inference and requires a complete result.
// Callers still check all relevant numerical and structural invariants.
func predictOK(t testing.TB, m gbdt.Model, x []float64, rows int) *gbdt.PredictionResult {
	t.Helper()
	r, e := gbdt.Predict(context.Background(), m, x, rows)
	if e != nil || r == nil {
		t.Fatalf("predict: %v", e)
	}
	return r
}

// nodeOK reads an existing preorder node through the public presence contract.
// It never obtains a private traversal offset or mutable pointer.
func nodeOK(t testing.TB, m gbdt.Model, round, index int) gbdt.Cut {
	t.Helper()
	c, ok := m.Node(round, index)
	if !ok {
		t.Fatalf("missing node %d/%d", round, index)
	}
	return c
}

// sameModel compares all caller-visible training diagnostics and preorder nodes.
// Loss equality is bitwise; structural values are compared exactly on the same platform.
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

// newCountContext owns a real cancelable context and an explicit logical stop.
// A nonpositive stop counts checkpoints without canceling the operation.
func newCountContext(at int) *countContext {
	c, cancel := context.WithCancel(context.Background())
	return &countContext{Context: c, cancel: cancel, at: at}
}

// Err advances one logical checkpoint and observes the real context state.
// The wrapper is intentionally single-owner; concurrent reads use standard contexts.
func (c *countContext) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// fixture creates a deterministic, bounded mixed-class matrix for tests and benchmarks.
// Its recurrence uses explicit modular uint64 arithmetic and no ambient random state.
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
	// Avoid repeated testing-helper registration in the hot exhaustive traversal.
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
		t.Helper()
		t.Fatalf("node %d rows=%d want=%d present=%t", index, got.Rows, count, ok)
	}
	if !found {
		if !got.Leaf || got.Feature != -1 || math.Float64bits(got.Threshold) != 0 || math.Float64bits(got.Gain) != 0 {
			t.Helper()
			t.Fatalf("expected leaf at %d: %+v", index, got)
		}
		closeTo(t, got.Weight, parent.weight)
		return index + 1
	}
	if got.Leaf || got.Feature != best.feature || got.Threshold != best.threshold || math.Float64bits(got.Weight) != 0 {
		t.Helper()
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

// auditOrderedBinary enumerates every ordered matrix and nonconstant target on
// shapes 2..maxRows by 1..3. Each extended shard owns its fixture and reference
// tables; t.Parallel uses the runner's explicit -parallel budget. No matrix or
// target is omitted. Routine small-domain runs keep a single shard per shape.
// Complexity: O(sum(2^(n*d)*(2^n-2)*Fit(n,d))) time; bounded fixture workspace
// per concurrent shard. The order inside a shard is deterministic.
func auditOrderedBinary(t *testing.T, maxRows int, parallel bool) {
	t.Helper()
	const extendedShards = 8
	for n := 2; n <= maxRows; n++ {
		for cols := 1; cols <= 3; cols++ {
			// Name each shape so an interrupted extended run has useful checkpoints.
			t.Run(fmt.Sprintf("%dx%d", n, cols), func(t *testing.T) {
				patterns := 1 << (n * cols)
				parts := 1
				if parallel {
					parts = min(patterns, extendedShards)
				}
				for part := 0; part < parts; part++ {
					// Half-open, disjoint intervals cover [0,patterns) exactly.
					start, end := part*patterns/parts, (part+1)*patterns/parts
					t.Run(fmt.Sprintf("part%02d", part), func(t *testing.T) {
						if parallel {
							t.Parallel()
						}
						auditOrderedRange(t, n, cols, start, end)
					})
				}
			})
		}
	}
}

// auditOrderedRange checks one disjoint interval of bit-encoded matrices.
// The fixture and precomputed exact derivative tables are local to this test.
// Complexity: O((end-start)*(2^n-2)*Fit(n,d)); one reusable matrix per shard.
func auditOrderedRange(t *testing.T, n, cols, start, end int) {
	t.Helper()
	d := gbdt.Data{Rows: n, Cols: cols, X: make([]float64, n*cols), Y: make([]uint8, n)}
	p := gbdt.Plan{Rounds: 1, Depth: 2, Bins: 3, MinLeaf: 1, Lambda: 1, LearnRate: 1, MaxCells: 64, MaxNodes: 7}
	var tables [oracleLimit + 1]referenceTable
	for ones := 1; ones < n; ones++ {
		tables[ones] = referenceGroups(n, ones, p.Lambda)
	}
	for pattern := start; pattern < end; pattern++ {
		for i := range d.X {
			d.X[i] = float64((pattern >> i) & 1)
		}
		auditLabels(t, d, p, &tables, false)
	}
	// The count is derived from the complete interval, not sampled executions.
	t.Logf("patterns [%d,%d), fits=%d", start, end, (end-start)*((1<<n)-2))
}

// referenceTotals rounds an exact rational sum of the represented derivative
// values at a node. Unlike the production path, it neither builds a histogram
// nor invokes a compensated summation primitive.
// Complexity: O(len(rows)) bounded rational additions for a small oracle fixture.
func referenceTotals(rows []int, gradients, curvatures []float64) (g, h float64) {
	var sumG, sumH, term big.Rat
	for _, row := range rows {
		// Every derivative has already been represented as binary64.
		term.SetFloat64(gradients[row])
		sumG.Add(&sumG, &term)
		term.SetFloat64(curvatures[row])
		sumH.Add(&sumH, &term)
	}
	g, _ = sumG.Float64()
	h, _ = sumH.Float64()
	return g, h
}

// referenceTree constructs one tiny expected tree by scanning original feature
// values for every candidate. It updates an independent next-margin vector only
// after a terminal partition is selected, using the frozen input derivatives.
// This is intentionally expensive and used only on bounded binary-feature grids:
// one nonempty bucket per side removes ambiguities from intermediate bucket rounding.
// Complexity: O(d*B*n*D) rational additions and O(n*D+2^D) scratch.
func referenceTree(d gbdt.Data, p gbdt.Plan, cuts [][]float64, rows []int, depth int, gradients, curvatures, next []float64, out *[]gbdt.Cut) {
	// Sum the parent directly over its original rows, independently of every candidate.
	g, h := referenceTotals(rows, gradients, curvatures)
	parentScore := (g * g) / (h + p.Lambda)
	best := gbdt.Cut{Feature: -1, Rows: len(rows), Leaf: true, Weight: -g / (h + p.Lambda)}
	bestGain := p.MinGain
	var bestLeft, bestRight []int
	if depth < p.Depth {
		// The candidate ordering is part of the observable tie-breaking contract.
		for feature, thresholds := range cuts {
			for _, threshold := range thresholds {
				left, right := make([]int, 0, len(rows)), make([]int, 0, len(rows))
				// Revisit every original row; use raw comparisons, never production bin codes.
				for _, row := range rows {
					if d.X[row*d.Cols+feature] <= threshold {
						left = append(left, row)
					} else {
						right = append(right, row)
					}
				}
				if len(left) < p.MinLeaf || len(right) < p.MinLeaf {
					continue
				}
				lg, lh := referenceTotals(left, gradients, curvatures)
				rg, rh := referenceTotals(right, gradients, curvatures)
				gain := 0.5 * ((lg*lg)/(lh+p.Lambda) + (rg*rg)/(rh+p.Lambda) - parentScore)
				if gain > bestGain {
					bestGain = gain
					best = gbdt.Cut{Feature: feature, Threshold: threshold, Gain: gain, Rows: len(rows)}
					bestLeft, bestRight = left, right
				}
			}
		}
	}
	// A node appears before either child, exactly as the public preorder contract requires.
	*out = append(*out, best)
	if best.Leaf {
		for _, row := range rows {
			next[row] += p.LearnRate * best.Weight
		}
		return
	}
	referenceTree(d, p, cuts, bestLeft, depth+1, gradients, curvatures, next, out)
	referenceTree(d, p, cuts, bestRight, depth+1, gradients, curvatures, next, out)
}

// referenceMeanLoss sums represented label-directed softplus terms exactly before
// the mean is rounded; it is independent of production loss accumulation.
// Complexity: O(n) bounded rational additions and constant-count scratch.
func referenceMeanLoss(margins []float64, labels []uint8) float64 {
	var sum, term big.Rat
	for i, z := range margins {
		if labels[i] == 1 {
			z = -z
		}
		term.SetFloat64(max(z, 0) + math.Log1p(math.Exp(-math.Abs(z))))
		sum.Add(&sum, &term)
	}
	sum.Quo(&sum, big.NewRat(int64(len(labels)), 1))
	loss, _ := sum.Float64()
	return loss
}

// auditBoosting checks independent reference trees and losses at every round.
// Binary feature grids permit exact structure comparison despite the production
// histogram's intermediate rounding boundaries. Numerical tolerances are used
// only for the published real-valued outputs, never for selecting a reference cut.
func auditBoosting(t *testing.T, d gbdt.Data, p gbdt.Plan) {
	t.Helper()
	fit := fitOK(t, d, p)
	cuts := make([][]float64, d.Cols)
	for j := range cuts {
		cuts[j] = referenceCuts(d, j, p.Bins)
	}
	rows := make([]int, d.Rows)
	margins := make([]float64, d.Rows)
	var positives int
	for _, y := range d.Y {
		positives += int(y)
	}
	initial := math.Log(float64(positives) / float64(d.Rows-positives))
	for i := range rows {
		rows[i], margins[i] = i, initial
	}
	closeTo(t, fit.Loss[0], referenceMeanLoss(margins, d.Y))
	gradients, curvatures := make([]float64, d.Rows), make([]float64, d.Rows)
	for round := 0; round < p.Rounds; round++ {
		// Independently evaluate the represented sigmoid tails at the previous margin.
		for i, z := range margins {
			var positive, negative float64
			if z >= 0 {
				e := math.Exp(-z)
				positive, negative = 1/(1+e), e/(1+e)
			} else {
				e := math.Exp(z)
				positive, negative = e/(1+e), 1/(1+e)
			}
			gradients[i], curvatures[i] = positive, positive*negative
			if d.Y[i] == 1 {
				gradients[i] = -negative
			}
		}
		// Grow a completely independent tree; do not obtain next margins from actual nodes.
		next := slices.Clone(margins)
		expected := make([]gbdt.Cut, 0, (1<<(p.Depth+1))-1)
		referenceTree(d, p, cuts, rows, 0, gradients, curvatures, next, &expected)
		count, present := fit.Model.NodeCount(round)
		if !present || count != len(expected) || fit.TreeNodes[round] != count {
			t.Fatalf("round %d: node count=%d expected=%d", round, count, len(expected))
		}
		for i, want := range expected {
			got := nodeOK(t, fit.Model, round, i)
			if got.Feature != want.Feature || got.Threshold != want.Threshold || got.Rows != want.Rows || got.Leaf != want.Leaf {
				t.Fatalf("round %d node %d: got %+v want %+v", round, i, got, want)
			}
			closeTo(t, got.Weight, want.Weight)
			closeTo(t, got.Gain, want.Gain)
		}
		margins = next
		closeTo(t, fit.Loss[round+1], referenceMeanLoss(margins, d.Y))
	}
	pred := predictOK(t, fit.Model, d.X, d.Rows)
	for i, want := range margins {
		closeTo(t, pred.Margin[i], want)
		closeTo(t, pred.Probability[i], 1/(1+math.Exp(-want)))
	}
}

// referenceAdmission classifies the bounded fuzz fixture independently of the
// production multiplication guards. The actual storage lengths prove or disprove
// shape using quotient and remainder, without any product of asserted dimensions.
// All non-Bins plan fields and feature values are valid in this fixture.
func referenceAdmission(d gbdt.Data, p gbdt.Plan) error {
	if p.Bins < 2 || p.Bins > 256 {
		return gbdt.ErrPlan
	}
	if d.Rows < p.MinLeaf || d.Cols < 1 || d.Rows != len(d.Y) || len(d.X)%d.Rows != 0 || len(d.X)/d.Rows != d.Cols {
		return gbdt.ErrShape
	}
	// The bounded actual payload and fixed plan guarantee the resource limits.
	var zero, one bool
	for _, label := range d.Y {
		switch label {
		case 0:
			zero = true
		case 1:
			one = true
		default:
			return gbdt.ErrValue
		}
	}
	if !zero || !one {
		return gbdt.ErrClass
	}
	return nil
}

// preparationCheckpoint identifies the first cancellation check after the complete
// public admission and train-only bin preparation prefix. It follows the explicit
// polling schedule: entry, feature/label blocks, validation end, preparation entry,
// two row passes and two sort-boundary checks per feature, then post-preparation.
// Complexity: O(1); the fixture dimensions and cell lengths are already bounded.
func preparationCheckpoint(d gbdt.Data) int {
	const stride = 256 // Public cancellation granularity in observations/cells.
	// The benchmark fixtures are small enough for this ceiling division.
	blocks := func(n int) int { return (n + stride - 1) / stride }
	return 1 + blocks(len(d.X)) + blocks(d.Rows) + 1 + 1 + d.Cols*(2*blocks(d.Rows)+2) + 1
}
