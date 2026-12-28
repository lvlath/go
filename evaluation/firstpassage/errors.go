// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage

import (
	"errors"
	"fmt"
)

var (
	// ErrNilContext rejects a nil context interface before any method call.
	ErrNilContext = errors.New("firstpassage: nil context")
	// ErrWindow rejects invalid endpoints, step, availability cutoff or grid divisibility.
	ErrWindow = errors.New("firstpassage: invalid window")
	// ErrGrid identifies a row outside the post-origin grid or off its lattice.
	ErrGrid = errors.New("firstpassage: off grid or out of range")
	// ErrOrder identifies a duplicate or descending observation coordinate.
	ErrOrder = errors.New("firstpassage: non-increasing observation")
	// ErrTime identifies evidence outside the admitted availability interval.
	ErrTime = errors.New("firstpassage: invalid availability")
	// ErrMask identifies asserted predicates on an explicitly missing row.
	ErrMask = errors.New("firstpassage: asserted event on missing observation")
)

// rowError preserves the sentinel and original slice index for diagnostics.
func rowError(i int, err error) error { return fmt.Errorf("firstpassage: observation[%d]: %w", i, err) }
