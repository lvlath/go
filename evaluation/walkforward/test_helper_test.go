// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward_test provides typed assertions and an independent tick oracle.
// The reference enumerates a bounded calendar rather than duplicating the classifier.
package walkforward_test

import (
	"context"
	"errors"
	"testing"

	"github.com/lvlath/go/evaluation/walkforward"
)

// standardWindow returns the fixed regression schedule with two nonempty embargoes.
// Each caller owns its configuration and can independently vary its endpoints.
func standardWindow() walkforward.Window {
	return walkforward.Window{Start: 0, TrainEnd: 10, CalibrationStart: 12, CalibrationEnd: 20, TestStart: 21, TestEnd: 30, MaxRows: 16}
}

// readyRow constructs a complete observation with features available exactly at issue.
// All coordinates are supplied explicitly; no duration or key is inferred.
func readyRow(issue int64, key uint64, horizon, label int64) walkforward.Observation {
	return walkforward.Observation{Issue: issue, Key: key, HorizonEnd: horizon, FeaturesReady: true, FeaturesAt: issue, LabelReady: true, LabelAt: label}
}

// mustErrorIs checks sentinel identity without depending on human-facing error strings.
// It also supports cancellation roots wrapped by the public facade.
func mustErrorIs(t testing.TB, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error = %v, want errors.Is(_, %v)", err, target)
	}
}

// mustFail verifies the transactional failure law, including the zero window.
// A nil Rows buffer alone would not establish complete result clearing.
func mustFail(t testing.TB, got walkforward.Result, err, target error) {
	t.Helper()
	mustErrorIs(t, err, target)
	if got.Rows != nil || got.Window != (walkforward.Window{}) {
		t.Fatalf("failure published an artifact: %+v", got)
	}
}

// mustSplit runs the canonical facade and checks length and metadata ownership.
// It rejects the accidental nil representation of a successful empty result.
func mustSplit(t testing.TB, rows []walkforward.Observation, w walkforward.Window) walkforward.Result {
	t.Helper()
	got, err := walkforward.Split(context.Background(), rows, w)
	if err != nil {
		t.Fatalf("Split: %v", err)
	}
	if got.Window != w || got.Rows == nil || len(got.Rows) != len(rows) {
		t.Fatalf("invalid publication: %+v, input length %d", got, len(rows))
	}
	return got
}

// mustAdmission compares every field, including the first reason and both masks.
// It separately checks the logical implication so failures identify the broken row.
func mustAdmission(t testing.TB, got, want walkforward.Admission, index int) {
	t.Helper()
	if got != want || got.Reason == 0 || (got.CanScore && !got.CanIssue) {
		t.Fatalf("row %d: got %+v, want %+v", index, got, want)
	}
}

// tickOracle builds a discrete role calendar and enumerates each possible risk tick.
// Its bounded inputs belong to short synthetic grids, not arbitrary int64 times.
// Complexity: O(grid + horizon length), unlike the production comparison kernel.
// AI-Hints: keep this witness independent of production endpoint comparisons.
func tickOracle(row walkforward.Observation, w walkforward.Window) walkforward.Admission {
	// Paint each valid decision tick with its owning role; gaps remain absent.
	calendar := make(map[int64]walkforward.Role)
	for _, p := range []struct {
		start, end int64
		role       walkforward.Role
	}{
		{w.Start, w.TrainEnd, walkforward.Train},
		{w.CalibrationStart, w.CalibrationEnd, walkforward.Calibration},
		{w.TestStart, w.TestEnd, walkforward.Test},
	} {
		for tick := p.start; tick < p.end; tick++ {
			calendar[tick] = p.role
		}
	}
	// Missing calendar entries distinguish the exterior from reserved internal gaps.
	role, exists := calendar[row.Issue]
	if !exists {
		reason := walkforward.Embargo
		if row.Issue < w.Start || row.Issue >= w.TestEnd {
			reason = walkforward.OutOfWindow
		}
		return walkforward.Admission{Role: walkforward.Outside, Reason: reason}
	}
	// Feature availability is decided without reading any outcome information.
	if !row.FeaturesReady {
		return walkforward.Admission{Role: role, Reason: walkforward.MissingFeatures}
	}
	if row.FeaturesAt > row.Issue {
		return walkforward.Admission{Role: role, Reason: walkforward.LateFeatures}
	}
	// An inclusive tick of risk must not occupy a different role or an embargo.
	for tick := row.Issue; tick < row.HorizonEnd; tick++ {
		if calendar[tick] != role {
			return walkforward.Admission{Role: role, Reason: walkforward.Overlap, CanIssue: true}
		}
	}
	if !row.LabelReady {
		return walkforward.Admission{Role: role, Reason: walkforward.MissingLabel, CanIssue: true}
	}
	// The label is admissible iff every tick before its availability belongs to the role.
	// This deliberately checks membership instead of comparing LabelAt to a cutoff.
	for tick := row.Issue; tick < row.LabelAt; tick++ {
		if calendar[tick] != role {
			return walkforward.Admission{Role: role, Reason: walkforward.LateLabel, CanIssue: true}
		}
	}
	return walkforward.Admission{Role: role, Reason: walkforward.Accepted, CanIssue: true, CanScore: true}
}

// pollContext wraps a real cancellable context and cancels at an exact Err call.
// A single test goroutine owns its count; no timers or races decide the outcome.
type pollContext struct {
	context.Context
	cancel context.CancelFunc
	stopAt int
	calls  int
}

// Err triggers genuine context cancellation at the configured logical checkpoint.
// Before that point the embedded context remains active, including its Done channel.
func (c *pollContext) Err() error {
	c.calls++
	if c.calls == c.stopAt {
		c.cancel()
	}
	return c.Context.Err()
}

// newPollContext supplies a deterministic cancellation instrument and cleanup.
// Its caller must register cancel even when the configured checkpoint is not reached.
func newPollContext(t testing.TB, stopAt int) *pollContext {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	return &pollContext{Context: ctx, cancel: cancel, stopAt: stopAt}
}

// gridRows builds one bounded group per issue, with every combination of relevant readiness.
// The keys are assigned in increasing order even when feature/label states differ.
func gridRows() []walkforward.Observation {
	var rows []walkforward.Observation
	for issue := int64(-1); issue <= 8; issue++ {
		var key uint64
		for horizon := issue + 1; horizon <= 9; horizon++ {
			for feature := 0; feature < 4; feature++ {
				// Include missing, early, exact and late feature availability.
				for label := issue; label <= 9; label++ {
					row := readyRow(issue, key, horizon, label)
					switch feature {
					case 0:
						row.FeaturesReady, row.FeaturesAt = false, 0
					case 1:
						row.FeaturesAt = issue - 1
					case 3:
						row.FeaturesAt = issue + 1
					}
					// Use the otherwise illegal label equality as an explicit missing case.
					if label == issue {
						row.LabelReady, row.LabelAt = false, 0
					}
					rows = append(rows, row)
					key++
				}
			}
		}
	}
	return rows
}
