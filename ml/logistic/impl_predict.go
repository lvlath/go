// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package logistic

import "context"

func (m *Model) predict(ctx context.Context, row []float64) (*PredictionResult, error) {
	if e := checkContext(ctx); e != nil {
		return nil, e
	}
	if m == nil || len(m.weights) < 2 {
		return nil, ErrNilModel
	}
	if len(row) != len(m.weights)-1 {
		return nil, ErrBadShape
	}
	for j, v := range row {
		if j%1024 == 0 {
			if e := ctx.Err(); e != nil {
				return nil, e
			}
		}
		if !finite(v) {
			return nil, ErrNaNInf
		}
	}
	z, e := logit(ctx, m.weights, row)
	if e != nil {
		return nil, e
	}
	if e = ctx.Err(); e != nil {
		return nil, e
	}
	return &PredictionResult{Logit: z, Probability: sigmoid(z)}, nil
}
