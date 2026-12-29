// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic exposes narrow test-build-only access to private stages.
// No test, benchmark, mutable model storage or additional production API lives here.
package isotonic

var (
	// ValidateBlocksForTest allows adversarial consistency checks through the external suite.
	ValidateBlocksForTest = validateBlocks
	// PoolForTest allows malformed-order regression tests and isolated stage measurement.
	PoolForTest = pool
	// OrderRowsForTest allows stable-permutation verification and isolated stage measurement.
	OrderRowsForTest = orderRows
)

// BlockCapacityForTest reports retained backing capacity without exposing mutable storage.
// The external suite uses it to distinguish a compact result from a resliced working stack.
func BlockCapacityForTest(f *FitResult) int { return cap(f.blocks) }
