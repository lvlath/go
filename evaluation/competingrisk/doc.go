// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk implements nonparametric Aalen-Johansen cumulative incidence estimation.
// It models a common origin, two mutually exclusive absorbing causes and inclusive
// right censoring on a caller-normalized discrete time grid. Each subject appears once.
// Conditional independent censoring within the selected cohort is required for
// population interpretation; the estimator cannot repair informative missingness.
//
// Both causes use the same risk set and pre-event survival. Censor-only ticks
// remain visible; residual survival is never assigned to an absorbing cause.
// No weights, delayed entry, interval censoring, hidden causes or repeated events
// are supported. The package does not classify paths, predict individual outcomes,
// reconstruct quotes or close positions.
//
// Estimate is deterministic and atomic on error. Input is borrowed read-only;
// output owns its points, which must remain ordered and unchanged for At queries.
// Independent calls and concurrent read-only queries are safe. Cancellation is
// polled every 256 rows and at phase boundaries except inside standard sorting.
// Time O(n log n), space O(n); queries O(log m). Budget admission checks payload
// representability, not physical memory availability. Numeric failures return
// ErrNumeric without renormalization. Classify errors with errors.Is.
//
// AI-Hints: never substitute one minus cause-specific Kaplan-Meier for CIF;
// never place a lost trajectory at the next recovered quote or extrapolate At.
package competingrisk
