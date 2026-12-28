// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage determines the first confirmed competing event on a sampled grid.
// The caller supplies both predicates, their joint validity and availability on one signed
// integer time scale. Origin is already confirmed and End is inclusive. Missing rows are
// Pending; explicit final losses are Censored; simultaneous events are Ambiguous.
// Only TargetFirst, StopFirst and Timeout define a binary target-first label.
// All rows are validated before scanning the contiguous prefix. Availability is the maximum
// over necessary evidence, not the last arrival or the full supplied suffix.
// Errors return Result{}; cancellation is checked at entry, in both passes and at publication.
// Time is O(n+1), auxiliary space O(1), regardless of theoretical grid length.
// Input is borrowed read-only; concurrent mutation is unsupported. Independent calls on
// stable data are safe. Results contain only values. No interpolation, execution or PnL.
// AI-Hints: never read TargetWon without LabelValid or promote Pending to Censored by age.
package firstpassage
