// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk exposes private guards only in the test build.
// All assertions and behavioral tests remain in the external test package.
package competingrisk

var TestBudget = validateBudget
var TestNumeric = validateNumeric
var TestProduct = product
var TestBuild = buildCurve
var TestGroup = group

var TestPayload = validatePayload

// AdvanceForTest exercises the private transition with deliberately invalid numerical states.
// This bridge exists only in the test binary; production callers cannot inject state.
func AdvanceForTest(y int, s, f1, f2 float64, p Point, m int) (Point, error) {
	state := curveState{y: y, s: s, f1: compensated{sum: f1}, f2: compensated{sum: f2}}
	return state.advance(p, m)
}
