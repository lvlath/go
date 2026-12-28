// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package firstpassage determines the first confirmed competing event on a sampled grid.
// It labels one episode from a known unresolved origin, two caller-defined event predicates,
// their joint observation mask and an explicit information cutoff.
//
// # Domain and non-goals
//
// Window, Observation, Outcome and Result describe exact signed integer time coordinates and
// deterministic evidence. The caller fixes units, the risk endpoint, predicate semantics,
// source revisions and whether an observation loss is final. The package does not infer
// intrainterval paths, executable prices, financial outcomes, probabilities or missing data.
// It uses only the standard library; graph, matrix and evaluation packages are not prerequisites.
//
// # Shape, arithmetic and evidence laws
//
// Origin is excluded and End is inclusive. Origin<End, Step>0, AsOf>=Origin and exact
// divisibility of End-Origin by Step are required. Negative and zero coordinates are admitted.
// A guarded mapping preserves signed coordinates modulo 2^64; unsigned subtraction after
// signed ordering recovers the full distance even from MinInt64 to MaxInt64. The next tick
// is computed only from a nonfinal aligned point, so End+Step is never evaluated.
//
// Supplied rows are strictly increasing on the lattice and satisfy At<=KnownAt<=AsOf.
// Valid=false requires both predicates false. Delivery need not be chronological. All supplied
// rows, including the suffix after a decisive event, are structurally validated before scanning.
// A missing expected tick produces Pending, even after End; explicit loss produces Censored.
// A jointly observed double event produces Ambiguous, not a guessed stop or target.
// Only exclusive TargetFirst/StopFirst and a fully observed Timeout have valid binary labels.
//
// KnownAt is the maximum availability of all necessary rows including a decisive present
// witness; a Pending result contains only prefix availability, or Origin when empty.
// Confirmed includes an ambiguous observation but excludes explicit loss and absent ticks.
// Index is the original source index, or -1 for Pending. The event at End precedes Timeout.
//
// # API, errors and cancellation
//
// Evaluate is canonical. EvaluateAt replaces only the knowledge cutoff in a copy of Window;
// it never filters future evidence. Result.BinaryLabel projects a valid flag and its maturity
// coordinate together; Result.IsNil is pointer identity, not label or result validity.
// There are no configurable tie-break, gap-filling or clock modes.
//
// Nil context, entry context error, window error and first malformed row are checked in that
// order; per-row priority is ErrGrid, ErrOrder, ErrTime, ErrMask. Row errors wrap their index
// and sentinel; use errors.Is. Context is polled at pass entry, before each block of 256 rows
// and before publication. On every error Result{} is returned; zero Outcome is reserved.
// Uncertainty is a successful diagnosis, not a partial result. A typed-nil context with
// unusable methods is unsupported. Cancellation after the final poll cannot revoke success.
//
// # Determinism, resources and ownership
//
// Two ascending input-order passes, no sorting, no theoretical-calendar loop. Time O(n+1),
// auxiliary space O(1), independent of the calendar length. No successful-path heap allocation.
// The input is borrowed read-only until return; the detached value result has no references.
// Independent calls on stable input are safe concurrently; concurrent input mutation is not.
// No shared mutable state, hidden defaults or wall clocks are used.
//
// # AI-Hints
//
// Never read TargetWon without LabelValid or treat a missing predicate as false evidence.
// Never use At instead of KnownAt as the label maturity cutoff, shorten a predetermined risk
// horizon after early success, or count a future supplied row as Pending. A Timeout does not
// establish a monetary loss. Preserve all six outcome counts and original opportunity IDs.
package firstpassage
