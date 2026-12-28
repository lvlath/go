// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic

import (
	"context"
	"math"
	"math/big"
)

// accumulator uses Neumaier compensation and signals when exact replay is needed.
type accumulator struct {
	s, c float64
	bad  bool
}

func (a *accumulator) add(x float64) {
	t := a.s + x
	if math.Abs(a.s) >= math.Abs(x) {
		a.c += (a.s - t) + x
	} else {
		a.c += (x - t) + a.s
	}
	a.s = t
	a.bad = a.bad || !finite(t) || !finite(a.c)
}
func (a *accumulator) product(x, y float64) {
	v := x * y
	if v == 0 && x != 0 && y != 0 {
		a.bad = true
	}
	a.add(v)
}
func (a accumulator) value() (float64, bool) { v := a.s + a.c; return v, !a.bad && finite(v) }
func rat(x float64) *big.Rat                 { return new(big.Rat).SetFloat64(x) }
func productRat(x, y float64) *big.Rat       { return new(big.Rat).Mul(rat(x), rat(y)) }
func rounded(r *big.Rat) (float64, error) {
	v, _ := r.Float64()
	if !finite(v) {
		return 0, ErrNumeric
	}
	return v, nil
}
func logit(ctx context.Context, w, x []float64) (float64, error) {
	a := accumulator{s: w[0]}
	for j, v := range x {
		if j%1024 == 0 {
			if e := ctx.Err(); e != nil {
				return 0, e
			}
		}
		a.product(w[j+1], v)
	}
	if v, ok := a.value(); ok {
		return v, nil
	}
	r := rat(w[0])
	for j, v := range x {
		if j%1024 == 0 {
			if e := ctx.Err(); e != nil {
				return 0, e
			}
		}
		r.Add(r, productRat(w[j+1], v))
	}
	return rounded(r)
}
func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	e := math.Exp(z)
	return e / (1 + e)
}
func loss(z float64, y uint8) float64 {
	if y == 1 {
		z = -z
	}
	return math.Max(0, z) + math.Log1p(math.Exp(-math.Abs(z)))
}
func residual(z float64, y uint8) float64 {
	if y == 1 {
		return -sigmoid(-z)
	}
	return sigmoid(z)
}

// evaluate scans the sample in row-major order; exact replay is per scalar.
func evaluate(ctx context.Context, d Data, p Plan, w, g []float64) (float64, error) {
	if e := ctx.Err(); e != nil {
		return 0, e
	}
	for _, v := range w {
		if !finite(v) {
			return 0, ErrNumeric
		}
	}
	n := float64(d.Rows)
	a := make([]accumulator, len(w))
	var total accumulator
	for i, y := range d.Y {
		row := d.X[i*d.Cols : (i+1)*d.Cols]
		z, e := logit(ctx, w, row)
		if e != nil {
			return 0, e
		}
		total.add(loss(z, y))
		r := residual(z, y)
		a[0].add(r)
		for j, x := range row {
			if j%1024 == 0 {
				if e := ctx.Err(); e != nil {
					return 0, e
				}
			}
			a[j+1].product(r, x)
		}
	}
	// Use tanh for the centered prior derivative, avoiding subtraction near zero.
	priorLoss := math.Abs(w[0])/2 + math.Log1p(math.Exp(-math.Abs(w[0])))
	priorGrad := 0.5 * math.Tanh(w[0]/2)
	total.product(p.BalancedPriorMass, priorLoss)
	a[0].product(p.BalancedPriorMass, priorGrad)
	var obj accumulator
	v, ok := total.value()
	obj.add(v / n)
	obj.bad = obj.bad || !ok || (v != 0 && v/n == 0)
	for j := 1; j < len(w); j++ {
		q := w[j] * w[j]
		if !finite(q) || (q == 0 && w[j] != 0) {
			obj.bad = true
		}
		obj.product(p.L2/2, q)
	}
	f, ok := obj.value()
	if !ok {
		r := new(big.Rat)
		for i, y := range d.Y {
			z, e := logit(ctx, w, d.X[i*d.Cols:(i+1)*d.Cols])
			if e != nil {
				return 0, e
			}
			r.Add(r, rat(loss(z, y)))
		}
		r.Add(r, productRat(p.BalancedPriorMass, priorLoss))
		r.Quo(r, rat(n))
		for j := 1; j < len(w); j++ {
			q := productRat(w[j], w[j])
			q.Mul(q, rat(p.L2/2))
			r.Add(r, q)
		}
		var e error
		f, e = rounded(r)
		if e != nil {
			return 0, e
		}
	}
	for j := range g {
		if j%1024 == 0 {
			if e := ctx.Err(); e != nil {
				return 0, e
			}
		}
		v, ok := a[j].value()
		var q accumulator
		q.add(v / n)
		q.bad = !ok || (v != 0 && v/n == 0)
		if j > 0 {
			q.product(p.L2, w[j])
		}
		v, ok = q.value()
		if !ok {
			r := new(big.Rat)
			for i, y := range d.Y {
				row := d.X[i*d.Cols : (i+1)*d.Cols]
				z, e := logit(ctx, w, row)
				if e != nil {
					return 0, e
				}
				s := residual(z, y)
				if j == 0 {
					r.Add(r, rat(s))
				} else {
					r.Add(r, productRat(s, row[j-1]))
				}
			}
			if j == 0 {
				r.Add(r, productRat(p.BalancedPriorMass, priorGrad))
			}
			r.Quo(r, rat(n))
			if j > 0 {
				r.Add(r, productRat(p.L2, w[j]))
			}
			var e error
			v, e = rounded(r)
			if e != nil {
				return 0, e
			}
		}
		g[j] = v
	}
	return f, ctx.Err()
}
