// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import (
	"math/big"
	"sort"
)

// frequency rounds a ratio of exactly representable integer operands.
func frequency(b Block) float64 { return float64(b.Positives) / float64(b.Total) }

// linear evaluates a strict gap without binary64 subtraction or intermediate rounding.
func linear(s float64, l, r Block) float64 {
	var x, lo, hi, t, width, ql, qr, delta big.Rat
	x.SetFloat64(s)
	lo.SetFloat64(l.High)
	hi.SetFloat64(r.Low)
	t.Sub(&x, &lo)
	width.Sub(&hi, &lo)
	t.Quo(&t, &width)
	ql.SetFrac64(int64(l.Positives), int64(l.Total))
	qr.SetFrac64(int64(r.Positives), int64(r.Total))
	delta.Sub(&qr, &ql)
	delta.Mul(&delta, &t)
	ql.Add(&ql, &delta)
	q, _ := ql.Float64()
	return q
}

// predict searches inclusive high endpoints, then distinguishes gaps and plateaus.
func predict(bs []Block, s float64, m Interpolation, b Boundary) (*PredictionResult, error) {
	last := len(bs) - 1
	if s < bs[0].Low || s > bs[last].High {
		if b == Reject {
			return nil, ErrOutOfRange
		}
		i := 0
		if s > bs[last].High {
			i = last
		}
		return &PredictionResult{Probability: frequency(bs[i]), LowerBlock: i, UpperBlock: i, Outside: true}, nil
	}
	i := sort.Search(len(bs), func(i int) bool { return bs[i].High >= s })
	if s >= bs[i].Low {
		return &PredictionResult{Probability: frequency(bs[i]), LowerBlock: i, UpperBlock: i}, nil
	}
	q := frequency(bs[i-1])
	if m == Linear {
		q = linear(s, bs[i-1], bs[i])
	}
	return &PredictionResult{Probability: q, LowerBlock: i - 1, UpperBlock: i}, nil
}
