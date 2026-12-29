// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package tailrisk provides a test-build-only admission bridge.
// No production symbol or additional algorithm is introduced.
package tailrisk

// AdmitForTest reaches admission with a synthetic size without allocating arrays.
var AdmitForTest = admit
