// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds defines scalar evidence and explicit admission policy.
// This file fixes units, statuses, witness coordinates and result ownership.
package clockbounds

const (
	// Method identifies the exact versioned envelope mathematics.
	// Persist it with the original options and epoch; it is not a clock identity.
	Method = "causal-offset-envelope-v1"

	// MaxProbes limits the complete input, including stale and slow probes.
	// The limit is inclusive and bounds work before any probe is inspected.
	MaxProbes = 65536

	// ppbScale is the exact integer denominator of a parts-per-billion rate.
	// It is also the exclusive upper bound of the admitted relative drift rate.
	ppbScale = 1_000_000_000

	// pollInterval bounds the number of rows between context polls in each pass.
	// Rejected observations count toward this logical work budget.
	pollInterval = 256

	// missingIndex denotes absence of an accepted endpoint witness.
	// Index zero remains a valid witness in the original input slice.
	missingIndex = -1
)

// Probe represents one delivered two-way timestamp observation.
// It separates physical receipt from the first instant of decision availability.
// Implementation:
//   - The adapter records raw clock coordinates and a certified delivery sequence.
//   - Estimate validates shape, availability and order before any filtering.
//   - Accepted probes contribute one conservative offset envelope.
//
// Behavior highlights:
//   - 0 <= SentNS <= ReceivedNS <= AvailableNS; server stamp is aligned to QuantumNS.
//   - Parallel requests may be sent in a different order from their deliveries.
//
// Inputs:
//   - All time fields are integer nanoseconds; Sequence is a positive delivery key.
//
// Returns:
//   - A scalar evidence row, not an authenticated observation or an offset estimate.
//
// Errors:
//   - Estimate returns ErrProbe, ErrFuture or ErrOrder for inadmissible rows.
//
// Determinism:
//   - Input order is preserved, including simultaneous deliveries with distinct keys.
//
// Complexity:
//   - Time O(1) per validation/classification; Space O(1) per row.
//
// Notes:
//   - The zero value is invalid; one batch must use one pair of clocks and one epoch.
//
// AI-Hints:
//   - Do not infer AvailableNS from an event timestamp or treat Sequence gaps as samples.
type Probe struct {
	// Sequence is the positive delivery identifier, strictly increasing in input order.
	// Gaps are legal; equal availability still requires a certified sequence order.
	Sequence uint64
	// SentNS is the local send coordinate and earliest possible creation time.
	// It anchors the full drift duration, not half the round-trip delay.
	SentNS int64
	// ReceivedNS is the local receipt coordinate, at least SentNS.
	// It defines both the age filter and the latest possible creation time.
	ReceivedNS int64
	// AvailableNS is when the observation actually became usable by a decision.
	// It is at least ReceivedNS and must not exceed the estimate's AtNS.
	AvailableNS int64
	// StampNS is the nonnegative remote timestamp rounded down to QuantumNS.
	// Its remainder modulo QuantumNS must be zero.
	StampNS int64
	// QuantumNS is the positive width of the remote integer quantization bucket.
	// The last included true stamp is StampNS+QuantumNS-1, evaluated widely.
	QuantumNS int64
}

// Options fixes the decision coordinates and explicit evidence admission policy.
// Every field is caller-supplied; no default clock or tolerance is inferred.
// EstimateAt replaces only the decision coordinate in a value copy of this policy.
// Implementation:
//   - Validate all policy fields before inspecting the input length or rows.
//   - Apply the same immutable age and RTT policy in both scans.
//   - Apply MinProbes only after endpoint representability and conflict checks.
//
// Behavior highlights:
//   - Age and RTT equality are admitted; drift zero means constant offset.
//
// Inputs:
//   - Nonnegative decision and age, positive RTT, drift below 1e9, valid minimum count.
//
// Returns:
//   - A copied-by-value configuration; the zero value is not an admitted policy.
//
// Errors:
//   - ErrOptions for a field outside its documented domain.
//
// Determinism:
//   - No environment, timing defaults, or adaptive threshold changes.
//
// Complexity:
//   - Time O(1), Space O(1) for validation and storage.
//
// Notes:
//   - MaxAgeNS=0 requires receipt exactly at AtNS; it does not disable filtering.
//   - AtNS is the sole field ignored by EstimateAt, which takes the cutoff explicitly.
//
// AI-Hints:
//   - DriftPPB=0 is a physical assumption, not an unknown-rate sentinel.
type Options struct {
	// AtNS is the nonnegative local decision coordinate in nanoseconds.
	// Every supplied probe must already be available at this inclusive cutoff.
	AtNS int64
	// MaxAgeNS is the inclusive maximum AtNS-ReceivedNS in nanoseconds.
	// Age is evaluated before RTT, independently of delivery latency.
	MaxAgeNS int64
	// MaxRTTNS is the positive inclusive maximum ReceivedNS-SentNS in nanoseconds.
	// A zero-RTT probe is legal even though this policy limit must be positive.
	MaxRTTNS int64
	// DriftPPB is the maximum absolute relative offset change per billion local nanoseconds.
	// Its domain is [0, 1e9); the drift allowance is rounded outward exactly.
	DriftPPB uint32
	// MinProbes is the required accepted count in [1, MaxProbes].
	// A conflict is still reported when the count is below this threshold.
	MinProbes int
}

// Status classifies the published evidence, independently of API failure.
// Zero is unclassified and is never emitted by a successful Estimate.
// Implementation:
//   - With no accepted rows, publish Insufficient and absent witnesses.
//   - Otherwise test conflict before count sufficiency.
//
// Behavior highlights:
//   - A nonempty zero-width interval is allowed; a reversed interval is Conflict.
//
// Returns:
//   - Exactly one of Insufficient, Conflict or Bounded on successful estimation.
//
// Determinism:
//   - Fixed classification priority, with no statistical or adaptive threshold.
//
// Complexity:
//   - Time O(1), Space O(1) after endpoint reduction.
//
// Notes:
//   - A successful classification is not an error and does not establish source identity.
//
// AI-Hints:
//   - Do not treat a non-nil result as proof that evidence is usable.
type Status uint8

const (
	// Insufficient means fewer than MinProbes were accepted without a conflict.
	// Zero accepted rows have no witnesses; nonzero counts retain both endpoints.
	Insufficient Status = 1
	// Conflict means the maximum lower endpoint exceeds the minimum upper endpoint.
	// Both witnesses survive, even when fewer than MinProbes were accepted.
	Conflict Status = 2
	// Bounded means enough probes were accepted and their outer intervals overlap.
	// This is conditional evidence, not proof of trajectory feasibility or freshness.
	Bounded Status = 3
)

// Result carries a detached scalar offset envelope and its admission evidence.
// Both extrema and original witnesses survive successful conflicts and sparse evidence.
// Implementation:
//   - Count admitted rows using mutually exclusive age/RTT classifications.
//   - Reduce accepted intervals with strict extrema comparisons in input order.
//   - Publish only after final range and context checks.
//
// Behavior highlights:
//   - Used+TooOld+TooSlow equals the complete admitted input length.
//   - With Used==0, endpoints are zero and indices are -1.
//
// Returns:
//   - A caller-owned *Result on success; no result is published on an error.
//
// Errors:
//   - Estimate returns nil on any error, including a nonrepresentable final endpoint.
//
// Determinism:
//   - Each extremum retains its earliest original witness independently.
//
// Complexity:
//   - Space O(1); reading or copying the scalar artifact is O(1).
//   - A nonempty width may exceed MaxInt64; subtract endpoints in a wide domain.
//
// Notes:
//   - No slices or pointers into input memory. Concurrent reads are safe without writes.
//   - The allocated zero value is non-nil but unclassified, not a published result.
//
// AI-Hints:
//   - Gate use on Status, not just IsNil or a numeric zero; do not swap conflict endpoints.
type Result struct {
	// Status is the evidence classification, not a statement of source authenticity.
	// Only Bounded meets the numerical overlap and minimum-count policy.
	Status Status
	// Used counts accepted observations, including conflicting ones.
	// A zero count means the numerical endpoints are absent.
	Used int
	// TooOld counts rows whose receipt age strictly exceeds MaxAgeNS.
	// These rows are never counted again as TooSlow.
	TooOld int
	// TooSlow counts nonstale rows whose RTT strictly exceeds MaxRTTNS.
	// Equality at the RTT limit does not increment this counter.
	TooSlow int
	// LowerNS is the maximum accepted lower offset in nanoseconds.
	// It is zero without evidence and may exceed UpperNS in a conflict.
	LowerNS int64
	// UpperNS is the minimum accepted upper offset in nanoseconds.
	// It is zero without evidence; the interval is inclusive when nonempty.
	UpperNS int64
	// LowerIndex is the earliest original input index attaining LowerNS.
	// The value -1 means no accepted probe, not the first rejected row.
	LowerIndex int
	// UpperIndex is the earliest original input index attaining UpperNS.
	// It is independent of LowerIndex and equals -1 without evidence.
	UpperIndex int
	// AtNS records the explicit local decision coordinate used by the estimate.
	// It does not change when additional observations later become available.
	AtNS int64
}

// IsNil reports whether the Result receiver is a nil pointer.
// It implements the structural Nilable method set without a graph dependency.
// Implementation:
//   - Compare the receiver with nil without dereferencing it.
//
// Behavior highlights:
//   - Typed nil is supported; an allocated zero value is not nil.
//
// Inputs:
//   - r: any *Result, including a typed nil held in an interface.
//
// Returns:
//   - bool: true exactly when r == nil.
//
// Errors:
//   - None; no validation or allocation occurs.
//
// Determinism:
//   - Pointer presence alone determines the answer.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// Notes:
//   - This is not a readiness or integrity check for caller-mutated fields.
//
// AI-Hints:
//   - Use Status for evidence classification; do not use reflection to test nilability.
func (r *Result) IsNil() bool {
	return r == nil // A non-nil zero result remains unclassified, not absent.
}

// Assert the required method set without importing its graph-domain owner.
var _ interface{ IsNil() bool } = (*Result)(nil)
