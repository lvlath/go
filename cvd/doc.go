// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package cvd computes exact Cumulative Volume Delta of preclassified records.
// It maintains signed and unknown-volume prefixes over explicit reset segments.
//
// # Domain and non-goals
//
// Trade stores integer quantity units; Method labels the upstream classifier.
// The package does not classify trades, infer sessions, fill feed gaps, aggregate
// records, infer absorption, or establish the accuracy of upstream labels.
// Exchange flags, causal quote classification, tick rules and proxies are distinct.
//
// # Contract laws
//
// Compute requires equal input lengths and an initial reset for nonempty input.
// Nil slices are empty; a nil context is rejected. Options are checked on empty input.
// ComputeStrict and ComputeTracked select RejectUnknown and TrackUnknown,
// respectively, while requiring the same explicit Method and reset slice.
// Both delegate to Compute and return the same complete result artifact.
// Each reset clears both accumulators before processing the corresponding record.
// There is one output per input, including zero-volume records and repeated resets.
// Inputs must already use a single quantity unit and classifier version; changing
// provenance requires a separate artifact. No calendar or ordering is inferred.
// Buy quantities fit MaxInt64; Sell permits the extra magnitude 2^63.
// Ordinary signed magnitudes are admitted before lossless two-word reconstruction;
// only widening uint32-to-int64 conversions are used. The extra Sell endpoint
// returns MinInt64 directly. Every signed delta and prefix and every unsigned
// unknown prefix is checked; later compensation or reset cannot repair overflow.
// TrackUnknown keeps unknown volume separate; RejectUnknown rejects even zero.
// Valid is true on success; Complete is equivalent to UnknownVolume == 0.
// Neither flag establishes ingestion coverage or classifier correctness.
// A tracked Unknown(0) does not affect completeness; known records cannot restore
// it after positive unknown volume. No warmup, imputation or look-ahead is used.
// Keep sequence IDs, source coverage, unit scale, reset calendar and classifier
// identity upstream; IntrabarProxy must not be reported as exchange aggressor flow.
//
// # Errors, ownership and determinism
//
// Errors are classified with errors.Is. Admission order is context, Method,
// UnknownPolicy, shape, initial anchor and output payload size, then record
// failures left to right (side/delta, unknown prefix, signed prefix). No partial
// result is returned on failure; record errors wrap the index and channel.
// ErrNilInput is reserved; nil slices follow length semantics in Compute v1.
// Context cancellation is checked at entry, before record 0 and every 1024 records
// thereafter, and before return. A typed-nil custom context is not supported.
// Inputs are never mutated or retained; output channels are detached, including
// non-nil empty slices. Independent calls may read shared immutable input;
// concurrent input mutation is unsupported. Result.IsNil is a pure pointer check,
// including a typed nil behind an interface; it is not a validity predicate.
//
// # Complexity and AI-Hints
//
// Time O(n), output payload 26*n bytes, auxiliary state O(1). No successful
// per-record heap allocations, no production dependency outside the standard
// library, and no stream or snapshot API.
// Allocation admission checks the representable payload before any output allocation.
// Allocation overhead is additional; physical memory exhaustion is not recoverable.
// Never negate MinInt64, combine unknown volume with signed delta, or mask an
// overflowing prefix with later compensation. Split batches only at actual resets.
// Do not subtract int64 endpoints or add session totals without downstream range
// checks. A price/CVD divergence is a research candidate, not absorption proof.
package cvd
