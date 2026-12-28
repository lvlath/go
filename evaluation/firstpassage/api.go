// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage

import "context"

// Evaluate determines the first proven competing event on one sampled episode.
// It separates observed outcome from earliest availability of the required evidence.
// Implementation:
//   - Admit context and window, then validate all observations in original order.
//   - Scan the contiguous prefix once, including the event at End before timeout.
//   - Check cancellation immediately before publication.
//
// Inputs: ctx must be usable and non-nil; typed nil with unusable methods is unsupported.
// observations is borrowed read-only until return; window specifies signed integer times.
// Returns: detached Result, including successful uncertainty; every error yields Result{}.
// Errors: ErrNilContext, ctx.Err, ErrWindow, then first row error in grid/order/time/mask order.
// Row errors wrap sentinels with original indices; context errors preserve errors.Is identity.
// Determinism: both passes use ascending original indices; no sorting or stop priority.
// Complexity: O(n+1) time, O(1) auxiliary space; no calendar-sized storage.
// Notes: context polling occurs at each pass entry, indices 0,256,... and before publication.
// Independent calls on immutable input are safe; no concurrent mutation or retained input.
// AI-Hints: never use TargetWon without LabelValid; missing rows remain Pending, not Censored.
func Evaluate(ctx context.Context, observations []Observation, window Window) (Result, error) {
	if ctx == nil {
		return Result{}, ErrNilContext
	}
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	if err := validateWindow(window); err != nil {
		return Result{}, err
	}
	if err := validateRows(ctx, observations, window); err != nil {
		return Result{}, err
	}
	r, err := scan(ctx, observations, window)
	if err != nil {
		return Result{}, err
	}
	// Even early successful witnesses are discarded when cancellation is observed here.
	if err = ctx.Err(); err != nil {
		return Result{}, err
	}
	return r, nil
}
