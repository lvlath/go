// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package walkforward defines chronological observation and admission artifacts.
// This file owns the public value carriers, stable codes, memory and nilability laws.
package walkforward

// Observation describes one scheduled forecast opportunity and its temporal evidence.
// It contains no feature or target values; the caller establishes the provenance.
// Implementation:
//   - Validate identity and readiness masks before strict time dependencies.
//   - Classify Issue against the window, then admit features, risk and label maturity.
//
// Behavior highlights:
//   - Equal issue times are indivisible for Role, not for individual admission masks.
//
// Inputs: exact int64 coordinates on one common scale; Key is an identity, not a time.
// Returns: a value carrier without references to caller storage.
// Errors: Split reports ErrOrder, ErrMask or ErrTime at the first malformed row.
// Determinism: strictly ascending (Issue, Key) with no sorting or key interpretation.
// Complexity: O(1) storage and per-row work.
// Notes: the zero Observation is invalid because its horizon does not follow Issue.
// AI-Hints:
//   - Fix HorizonEnd before any target outcome; do not replace it by an early stop.
//   - FeaturesAt includes availability of the last required fitted transformation.
//   - A false flag requires a zero timestamp; a true flag makes zero a real coordinate.
type Observation struct {
	// Issue is the scheduled decision coordinate on the common signed time scale.
	// Rows with equal Issue retain the same role even if their horizons differ.
	Issue int64
	// HorizonEnd is the predetermined exclusive endpoint of the maximum risk window.
	// It must follow Issue and must not be shortened after an outcome is observed.
	HorizonEnd int64
	// Key distinguishes opportunities at one Issue; zero and MaxUint64 are valid.
	// Keys need strictly increase only within an equal-Issue group.
	Key uint64
	// FeaturesReady declares that all mandatory inputs have known availability times.
	// False means incomplete evidence and requires FeaturesAt == 0.
	FeaturesReady bool
	// FeaturesAt is the latest availability of every required input and transformation.
	// When ready, a time after Issue is a late feature, not a structural error.
	FeaturesAt int64
	// LabelReady declares that the required final target version is available.
	// False requires LabelAt == 0 and cannot admit retrospective scoring.
	LabelReady bool
	// LabelAt is the first availability of the required final label version.
	// When ready it strictly follows Issue; it may precede, equal or follow HorizonEnd.
	LabelAt int64
}

// Window defines one explicit chronological train, calibration and test schedule.
// Each period is nonempty and half-open for issuance; its end is inclusive for maturity.
// Implementation:
//   - Compare consecutive endpoints to validate ordering without subtraction.
//   - Admit MaxRows and the representable result payload before visiting input rows.
//
// Behavior highlights:
//   - Adjacent periods are legal; intervening gaps are explicit embargoes.
//
// Inputs: six signed time coordinates on the Observation scale and a positive row limit.
// Returns: an independent value configuration, copied unchanged into Result.
// Errors: ErrWindow precedes ErrLimit, which precedes ErrSize.
// Determinism: the explicit endpoints alone decide roles and maturity cutoffs.
// Complexity: O(1) validation and storage.
// Notes: the zero value is invalid; scheduling multiple folds belongs to the caller.
// AI-Hints: never extend TrainEnd to CalibrationStart for a delayed training label.
type Window struct {
	// Start includes the first possible Train issue and excludes earlier decisions.
	Start int64
	// TrainEnd excludes Train issues at equality but includes risk and label maturity there.
	TrainEnd int64
	// CalibrationStart includes the first possible calibration issue; it may equal TrainEnd.
	CalibrationStart int64
	// CalibrationEnd excludes calibration issues at equality but includes their maturity there.
	CalibrationEnd int64
	// TestStart includes the first held-out issue; it may equal CalibrationEnd.
	TestStart int64
	// TestEnd excludes later issues and bounds both test risk and label maturity.
	TestEnd int64
	// MaxRows bounds the complete input length, not just rows eligible for scoring.
	// It must be positive even for empty input and is independent of byte representability.
	MaxRows int
}

// Role identifies the chronological period of an observation's Issue.
// Its value is independent of keys, features, horizons and target availability.
// Behavior highlights: stable uint8 codes; Outside is the zero value.
// Determinism: all rows with the same Issue receive the same Role in one Window.
// Complexity: O(1) comparison work and one byte on supported gc targets.
// Notes: Outside combines both explicit embargoes and the exterior; see Reason to distinguish.
// AI-Hints: never infer CanScore from Role alone.
type Role uint8

const (
	// Outside identifies issues not belonging to any decision interval.
	// It carries neither issue nor score admission.
	Outside Role = iota
	// Train identifies issues in [Start, TrainEnd).
	// Supervised fitting still requires CanScore.
	Train
	// Calibration identifies issues in [CalibrationStart, CalibrationEnd).
	// Use frozen forecasts from the corresponding trained model.
	Calibration
	// Test identifies issues in [TestStart, TestEnd).
	// Held-out target evaluation requires CanScore and a precommitted forecast.
	Test
)

// Reason identifies the first applicable admission outcome in the fixed priority order.
// Zero is invalid in a successful result; these uint8 codes are not combinable flags.
// Behavior highlights: priority is defined by the classifier, not the numeric code order.
// Determinism: exterior, embargo, features, horizon, label, then acceptance.
// Complexity: O(1) storage and evaluation.
// Notes: an unscorable row can still be issuable; structural errors are separate.
// AI-Hints: do not pass outcome-dependent reasons to a forecast or trading decision.
type Reason uint8

const (
	// Accepted means timely features, contained risk and a mature final label.
	// Both admission masks are true.
	Accepted Reason = iota + 1
	// OutOfWindow identifies Issue outside [Start, TestEnd).
	// Both masks are false regardless of the other valid metadata.
	OutOfWindow
	// Embargo identifies an issue in either explicit inter-period gap.
	// It never supplies additional time to mature previous-period outcomes.
	Embargo
	// MissingFeatures identifies absent mandatory feature evidence.
	// Both masks are false; this precedes late features and outcome checks.
	MissingFeatures
	// LateFeatures identifies a ready feature set available strictly after Issue.
	// Both masks are false even if a final label is available by the cutoff.
	LateFeatures
	// Overlap identifies HorizonEnd beyond the role's own period end.
	// CanIssue is true, CanScore false, even if an early stop is already known.
	Overlap
	// MissingLabel identifies an absent final label on a contained, issuable row.
	// CanIssue is true and CanScore false; it never masks an earlier overlap.
	MissingLabel
	// LateLabel identifies a final label first available after its role's period end.
	// CanIssue is true and CanScore false even if it matured in the embargo.
	LateLabel
)

// Admission is the original-index temporal decision for one validated observation.
// It separates issue-time eligibility from retrospective outcome admission.
// Implementation:
//   - Locate the decision interval or outside/embargo state.
//   - Check missing then late features; fix CanIssue independently of outcomes.
//   - Check risk overlap, missing label, late label, then accept.
//
// Behavior highlights: CanScore implies CanIssue; equality at the maturity cutoff is legal.
// Inputs: one validated Observation and Window; no feature or target values.
// Returns: four value fields, 4 bytes on gc/386, gc/amd64 and gc/arm64.
// Errors: admission rejection is a successful classification, not a Split error.
// Determinism: first applicable condition in the stated order; no global state.
// Complexity: O(1) time and storage per row.
// Notes: zero Reason is not a published classification; the zero value is uncomputed.
// AI-Hints: expose only Role and CanIssue when issuing a forecast, never the whole Admission.
type Admission struct {
	// Role records the issue period even when mandatory features are absent.
	Role Role
	// Reason records the first applicable admission outcome, including Accepted.
	Reason Reason
	// CanIssue permits issuance when the row has a role and timely mandatory features.
	// It cannot depend on either outcome availability or the predetermined horizon.
	CanIssue bool
	// CanScore permits retrospective use of the label within the assigned period.
	// It is true only if CanIssue, contained risk and timely final label all hold.
	CanScore bool
}

// Result publishes an exact copy of Window and one Admission for every input index.
// It is detached from inputs and other successful calls; no partial result is published.
// Implementation: validate all rows, allocate one result buffer, classify, then publish.
// Behavior highlights: a successful empty input produces a non-nil empty Rows slice.
// Inputs: validated configuration and original-order observations supplied to Split.
// Returns: caller-owned values and buffer; a failed operation returns Result{}.
// Errors: inspect the error from Split before reading any result field.
// Determinism: result index i always describes input index i.
// Complexity: O(n) output storage, O(1) metadata and nil check.
// Notes: a shallow copy of Result aliases Rows; independent Split calls do not alias.
// AI-Hints: preserve the mask and original indices across evaluation, not a compacted sequence.
type Result struct {
	// Window is the exact caller-supplied schedule and resource policy on success.
	Window Window
	// Rows holds one original-index classification per supplied Observation.
	// It is non-nil on success; the caller owns it and may mutate it after return.
	Rows []Admission
}

// IsNil reports whether the receiver is a nil pointer, without reading its fields.
// It satisfies the structural nilability convention independently of result validity.
// Implementation:
//   - Compare the receiver pointer to nil and return that comparison.
//   - Do not inspect Window or Rows, allocate memory, or mutate state.
//
// Behavior highlights: a typed-nil *Result in a non-nil interface is recognized.
// Inputs: r, a possibly nil *Result receiver.
// Returns: true exactly when r == nil; false for every non-nil pointer.
// Errors: none; nil receivers are supported.
// Determinism: depends exclusively on receiver identity.
// Complexity: Time O(1), Space O(1), no allocations.
// Notes: &Result{} and a successful empty result are both non-nil.
// AI-Hints: IsNil is not a validity test; always inspect the error from Split.
func (r *Result) IsNil() bool {
	// Compare pointer identity without dereferencing potentially absent storage.
	return r == nil
}

// Assert structural nilability without importing graph/core for an unrelated operation.
var _ interface{ IsNil() bool } = (*Result)(nil)
