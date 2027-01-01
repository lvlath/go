// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds computes causal clock-offset envelopes from two-way probes.
// It bounds remote-minus-local clock offset at an explicit decision time without
// assuming symmetric transport or consulting system time.
//
// # Domain and assumptions
//
// All coordinates are nonnegative integer nanoseconds on caller-normalized
// clocks. A batch describes one identified pair of clocks and one uninterrupted
// epoch. A remote timestamp is created somewhere between send and receive and
// rounded down to its positive quantum. Its true integer value lies in the
// inclusive bucket [StampNS, StampNS+QuantumNS-1]. Relative offset is assumed
// Lipschitz-continuous with rate DriftPPB/1e9 per local nanosecond. The caller
// establishes source identity, these physical assumptions, and availability.
//
// # Contract and numerical policy
//
// Estimate validates context, explicit Options, input count, then every probe
// in original order (shape, availability, delivery order). Only after complete
// admission does it intersect the envelopes of accepted probes. EstimateAt only
// replaces AtNS in a copied policy and delegates to Estimate. It never selects
// a prefix or changes the other options. Age precedes
// RTT filtering, both limits are inclusive, and even filtered probes must pass
// availability and ordering checks. Nil and empty slices are legal.
//
// For each accepted probe, the exact drift allowance is
// d = ceil((AtNS-SentNS)*DriftPPB/1e9). The lower endpoint is StampNS-ReceivedNS-d;
// the upper endpoint is StampNS+QuantumNS-1-SentNS+d. Wide signed arithmetic
// preserves intermediates; only the maximum lower and minimum upper endpoints
// must fit int64. Equal extrema retain the earliest original index. The width of
// a representable pair may itself exceed MaxInt64; widen before subtracting.
//
// Conflict outranks Insufficient, which otherwise precedes Bounded. With no
// accepted evidence, both endpoints are zero and both witnesses are -1. Status
// zero is unclassified, not a successful result. A zero-width interval is valid.
// A nonempty outer intersection does not prove global trajectory feasibility.
//
// # Errors, resources and ownership
//
// Domain failures use ErrNilContext, ErrOptions, ErrResource, ErrProbe, ErrFuture,
// ErrOrder or ErrRange; errors.Is classifies wrapped errors. Cancellation keeps
// the standard context error and any distinct caller cause. Every failure
// returns nil, never partially validated evidence. Estimate checks cancellation
// before admission, before each 256-element block in both scans, and before
// successful publication. Cancellation is cooperative, not a real-time bound.
//
// Time is O(n), space O(1) for bounded-width arithmetic and scalar output, with
// n at most MaxProbes. Independent calls may share read-only inputs; mutation
// during a call is unsupported. Results are detached, caller-owned values;
// IsNil only checks pointer presence. No input references or mutable caches
// survive a call. Typed-nil context implementations are outside the domain.
//
// # Caller composition
//
// For an identified remote event with inclusive bucket [E0,E1], translate to
// [E0-U,E1-L] only after widening the offset envelope to account for the full
// possible separation between the estimate time and event creation. Perform
// checked or wide arithmetic. Require the entire local interval to fit the
// freshness window and physical receipt; actual availability is at least receipt
// and completion of every required dependency. Bounded alone establishes none
// of these application conditions. ASOF selects evidence on an already agreed
// local clock; it cannot turn a remote stamp into an exact local event time.
//
// Persist method, options, source identity, epoch, original rows and cutoff with
// issued decisions. On a clock step or reboot start a new caller-owned epoch;
// a numerically ordered mixed-epoch input may not be detectable by this package.
// Independent read-only calls are not an incremental estimator.
//
// # Non-goals and AI-Hints
//
// The package does not synchronize clocks, choose a transport, authenticate a
// source, reconstruct epochs, infer drift, align market events or estimate a
// statistical confidence interval. There are no implicit default policies.
// Keep future deliveries outside the historical prefix; never retrospectively
// recalibrate an already issued decision. Do not replace the envelope by a
// midpoint, combine unrelated clocks, or treat Bounded as permission to trade.
package clockbounds
