// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package competingrisk

import (
	"cmp"
	"context"
	"slices"
)

func prepare(ctx context.Context, rows []Subject) ([]Subject, int, error) {
	// Copy in bounded chunks so cancellation is observed even for a large cohort.
	ordered := make([]Subject, len(rows))
	for i := 0; i < len(rows); i += pollInterval {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		copy(ordered[i:min(i+pollInterval, len(rows))], rows[i:min(i+pollInterval, len(rows))])
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	slices.SortFunc(ordered, func(a, b Subject) int { return cmp.Compare(a.Duration, b.Duration) })
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	// Count unique times to avoid retaining n points for a highly tied cohort.
	m := 1
	for i := 1; i < len(ordered); i++ {
		if err := poll(ctx, i); err != nil {
			return nil, 0, err
		}
		if ordered[i].Duration != ordered[i-1].Duration {
			m++
		}
	}
	return ordered, m, nil
}
func group(ctx context.Context, rows []Subject, start int) (Point, int, error) {
	p := Point{Time: rows[start].Duration}
	i := start
	for ; i < len(rows) && rows[i].Duration == p.Time; i++ {
		if err := poll(ctx, i); err != nil {
			return Point{}, 0, err
		}
		switch rows[i].Cause {
		case First:
			p.FirstCount++
		case Second:
			p.SecondCount++
		case Censor:
			p.Censored++
		default:
			return Point{}, 0, ErrNumeric
		}
	}
	return p, i, nil
}
