// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import (
	"context"
	"errors"
	"testing"
)

func TestInvariantInternal(t *testing.T) {
	ctx := context.Background()
	good := Block{Low: 0, High: 0, Total: 1, Rows: 1, Knots: 1}
	for _, bs := range [][]Block{nil, {{}}, {{Low: 1, High: 0, Total: 1, Rows: 1, Knots: 1}}, {good, good}, {{Low: 0, High: 0, Total: 2, Rows: 1, Knots: 1}}} {
		if e := validateBlocks(ctx, bs, good); !errors.Is(e, ErrInvariant) {
			t.Fatal(bs, e)
		}
	}
	w := good
	w.Total = 2
	if e := validateBlocks(ctx, []Block{good}, w); !errors.Is(e, ErrInvariant) {
		t.Fatal(e)
	}
	r := []Observation{{Score: 0, Count: 1}, {Score: 1, Count: 1}}
	for _, idx := range [][]int{nil, {-1, 0}, {0, 2}, {1, 0}} {
		if _, _, e := pool(ctx, r, idx); !errors.Is(e, ErrInvariant) {
			t.Fatal(idx, e)
		}
	}
	r[0].Label = 2
	if _, _, e := pool(ctx, r, []int{0, 1}); !errors.Is(e, ErrInvariant) {
		t.Fatal(e)
	}
	r = []Observation{{Score: 0, Count: maxWeight}, {Score: 1, Count: 1}}
	if _, _, e := pool(ctx, r, []int{0, 1}); !errors.Is(e, ErrInvariant) {
		t.Fatal(e)
	}
}
