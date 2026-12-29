// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package competingrisk implements nonparametric Aalen-Johansen cumulative incidence estimation.
// It models one initial state, two mutually exclusive absorbing events and right censoring
// on a common normalized discrete time grid. Each subject enters at zero and appears once.
//
// # Domain and mathematical contract
//
// Subject records an event time or the last jointly confirmed event-free tick (inclusive).
// At each distinct tick the integer risk Y includes all observations with Duration >= tick.
// Let d1 and d2 count the two events and c count censors. The transition is
//
//	Fj <- Fj + S_before * (dj / Y), j in {1,2}
//	S  <- S_before * ((Y - d1 - d2) / Y)
//	Y  <- Y - d1 - d2 - c
//
// Both CIFs use the identical pre-event survival; censors leave only after that transition.
// Censor-only groups remain visible, with unchanged survival bits. Complete absorption
// produces exact positive zero. When the last observations are censored, Y may be zero
// with S > 0: removing observation is not an absorbing event. In exact arithmetic,
// S+F1+F2=1 and S >= Y_after/n. A terminal point need not equal the requested horizon.
//
// Conditional independent censoring within the selected cohort is required for population
// interpretation. Informative missingness, such as a quote outage during turbulent trading,
// is not corrected by this estimator. Observed proportions, estimated cohort incidence and
// individual predictions are different quantities. One minus cause-specific Kaplan-Meier
// is not the CIF when the competing cause removes subjects.
//
// # Admission, resource and numerical laws
//
// Estimate is canonical; EstimateAt and EstimateFinal delegate to it. Admission checks nil
// context, existing context error, positive explicit row limit (at most 10,000,000), count
// and native-byte representability, then empty cohort. All original rows are validated
// before allocation; negative Duration precedes unknown Cause within the first invalid row.
// Zero duration is legal, unknown cause zero is not. The upper payload bound is 16n+64n
// bytes on supported 32/64-bit targets; the actual Point allocation is exactly m elements
// for m distinct durations. This is not a physical RAM guarantee and does not include
// allocator overhead or the sort stack. No allocation depends on the largest duration.
//
// Each CIF uses an independent Neumaier compensated sum. Integer remainder subtraction
// precedes division and multiplication. ErrNumeric reports invalid internal counts,
// nonfinite/negative operands or results, a positive product rounded to zero, a structural
// group mismatch, or |(S+F1)+F2-1| greater than 32*(m_processed+1)*2^-52. The threshold
// is a binary64 rounding policy, not a confidence interval. No clipping, renormalization,
// hidden smoothing, or reassignment of residual survival is permitted.
//
// # Ownership, nilability, determinism and cancellation
//
// Estimate borrows read-only input during the call, validates in original order, sorts a
// private value copy by duration, and emits ascending unique times. Ties reduce to exact
// integer counts, so permutation and cause code order do not affect the result. Independent
// calls on stable input may run concurrently. CurveResult owns its detached Points; preserve
// their order and contents and Initial for At and concurrent read-only queries. IsNil checks
// pointer identity, including a typed-nil pointer in an interface; it is not a validity test.
// At returns the last stored Time <= t inside [0,last.Time], or an initial value before the
// first point; negative times, nil/empty curves and times beyond the last point return
// Point{},false. Counts belong to the returned witness time. A zero Point is not a validity flag.
//
// Context checks occur every 256 logical objects during validation, copying, distinct-time
// counting and grouping, on both sides of the standard non-interruptible sort and before
// publication. No hard real-time latency is promised. A usable non-nil context is required;
// typed-nil implementations with unusable methods are unsupported. Every failure yields nil
// from Estimate, zero projections from wrappers, and an errors.Is-compatible cause. There is
// no partial curve. Cancellation after the final successful poll cannot revoke a result.
// Estimate uses O(n log n) time and O(n+m) space including copy and output; At is O(log m)
// time, O(1) space. Reuse a curve for many queries instead of repeatedly estimating it.
//
// # Non-goals and composition
//
// No delayed entry, weights, interval censoring, hidden causes, repeated events, individual
// forecasting, confidence intervals, source reconstruction, calendar conversion, execution
// or financial closure. The caller classifies paths (for example with firstpassage), declares
// origins and maturity windows (for example with walkforward), resolves ambiguous events via
// sensitivity scenarios, and maintains the complete scheduled cohort and its provenance.
// There are no algorithm-package imports: nilability is structural and the two-cause kernel
// needs no general graph or matrix representation.
//
// AI-Hints:
//   - Do not substitute one minus cause-specific Kaplan-Meier for cumulative incidence.
//   - Do not remove same-tick censors before computing either hazard.
//   - Do not turn a recovered quote into a confirmed prefix, or extrapolate At beyond support.
//   - Preserve timeout, loss, pending and ambiguity in the external episode registry.
package competingrisk
