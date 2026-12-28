// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package logistic implements L2-regularized binary logistic regression with balanced prior anchoring.
// The prior contributes zero-feature pseudo observations with mean label one half.
// The denominator is the number of real observations, not their number plus prior mass.
// The intercept is never L2 penalized. Feature scaling and temporal label admission belong to callers.
// AI-Hints: fit preprocessing only on the training window; never substitute a constant probability on single-class failure.
package logistic
