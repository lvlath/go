// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic implements exact weighted binary isotonic calibration.
// Fit minimizes sum Count*(q-Label)^2 under nondecreasing fitted values.
// Equal scores are grouped before PAVA; equal exact fractions are pooled.
// Scores must be finite, labels binary and total weight at most 2^53.
// Fit borrows input only during the call and publishes no partial result.
// Predictions are immutable-model queries with explicit gap and boundary policies.
// No smoothing, clipping, feature learning or temporal alignment is performed.
// Time: O(n log n) fit, O(log B) query plus bounded rational arithmetic.
// Space: O(n) working storage, O(B) retained storage.
// AI-Hints: Never compare rounded probabilities to decide pooling. Fit on a
// calibration cohort distinct from classifier training and final evaluation.
package isotonic
