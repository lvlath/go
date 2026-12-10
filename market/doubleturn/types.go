// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package doubleturn declares the immutable-by-value configuration and event contracts.
// The continuation and result containers explicitly transfer ownership to callers.
package doubleturn

import "github.com/lvlath/go/timeseries/pivots"

// Options fixes the pivot shoulders and complete temporal and geometric policy.
// Every threshold and horizon is explicit; zero Options is invalid.
//
// Implementation:
//   - Stage 1: Validate separation, wait and finite relative thresholds.
//   - Stage 2: Delegate shoulder and width admission to pivots.New.
//   - Stage 3: Freeze a value copy for all subsequent decisions.
//
// Behavior highlights:
//   - Separation and wait endpoints are inclusive; geometry compares exact real values represented by binary64.
//   - No default, auto-tuning, smoothing or implicit threshold normalization.
//
// Inputs:
//   - Pivots: positive left/right counts; full window width must fit int.
//   - MinSeparation >= 2, MaxSeparation >= MinSeparation, MaxWait >= 1; original bar coordinates.
//   - Tolerance in [0,1), MinDepth in (0,1); finite dimensionless fractions.
//
// Returns:
//   - A configuration value without caller-owned reference fields.
//
// Errors:
//   - ErrOption on admission; nested invalid shoulders preserve pivots.ErrOption.
//
// Determinism:
//   - Equal option values select identical window, geometry, replacement and timing laws.
//
// Complexity:
//   - Time O(1) for admission; Space O(1) for the configuration.
//
// Notes:
//   - A masked observation still advances the physical grid; options do not change inside a stream.
//
// AI-Hints:
//   - Measure MaxWait from C.KnownAt, not C.Index.
//   - Use 0.015 for a 1.5 percent tolerance, not 1.5. Do not infer options from future prices.
type Options struct {
	Pivots        pivots.Options // Strict extrema shoulders; frozen for the stream lifetime.
	MinSeparation int64          // Inclusive minimum distance C.Index-A.Index, at least two.
	MaxSeparation int64          // Inclusive maximum distance in original observations.
	MaxWait       int64          // Maximum age at crossing, measured from C.KnownAt.
	Tolerance     float64        // Maximum relative endpoint mismatch, in [0,1).
	MinDepth      float64        // Minimum relative neckline depth, in (0,1).
}

// Kind identifies one of the two admitted reversal geometries.
// The numeric identifiers remain fixed in serialized version-1 states.
//
// Behavior highlights:
//   - Top and Bottom are distinct crossing directions; zero denotes no candidate.
//
// Determinism:
//   - Exact enum comparison; no ranking or fallback kind.
//
// Complexity:
//   - Space O(1).
//
// Notes:
//   - A zero Event is not a published signal.
//
// AI-Hints:
//   - Test the Push ok flag rather than interpreting a zero kind as a third detector mode.
type Kind uint8

const (
	// Top identifies Peak, Trough, Peak with a downward neckline crossing.
	// Publication requires prevClose >= B.Value and BreakClose < B.Value.
	Top Kind = 1
	// Bottom identifies Trough, Peak, Trough with an upward neckline crossing.
	// Publication requires prevClose <= B.Value and BreakClose > B.Value.
	Bottom Kind = 2
)

// Candidate records three consecutive confirmed extrema in one valid segment.
// The geometry becomes eligible for a subsequent crossing only when C is confirmed.
//
// Implementation:
//   - Stage 1: Collect every confirmed pivot in chronological FIFO order, including repeated kinds.
//   - Stage 2: Test the latest ordered triple against separation, symmetry and depth.
//   - Stage 3: Replace the active value only if the new triple qualifies.
//
// Behavior highlights:
//   - The neckline is B.Value; no interpolation or fitted line.
//   - No crossing is attributed to a newly registered candidate on its confirmation bar.
//
// Inputs:
//   - A, B, C: positive finite pivot values with original Index and KnownAt.
//
// Returns:
//   - Detached value record; no reference to the mutable window.
//
// Errors:
//   - Restore rejects malformed, contradictory or geometrically invalid candidates with ErrState.
//
// Determinism:
//   - The latest qualifying consecutive triple replaces the previous one; invalid triples do not.
//
// Complexity:
//   - Time O(1) for geometry over fixed binary64; Space O(1).
//
// Notes:
//   - A candidate is provisional with respect to breakout, not a forecast or published event.
//
// AI-Hints:
//   - Do not skip an inconvenient intervening pivot to force a qualifying triple.
//   - Gate a trading or research feature on Event.BreakAt, not candidate presence.
type Candidate struct {
	Kind Kind         // Top or Bottom; determines strict crossing direction.
	A    pivots.Event // First extremum, with its own original confirmation coordinate.
	B    pivots.Event // Middle extremum; B.Value is the constant neckline.
	C    pivots.Event // Third extremum; C.KnownAt is the geometry availability index.
}

// Event records a completed geometry and its first eligible strict neckline crossing.
// BreakAt is the first decision coordinate available to the downstream consumer.
//
// Implementation:
//   - Stage 1: Evaluate only the previously active candidate and its inclusive wait horizon.
//   - Stage 2: Compare the previous and current adjacent valid closes with B.Value.
//   - Stage 3: Publish a value record and consume that candidate before registering a new pivot.
//
// Behavior highlights:
//   - GeometryKnownAt equals Candidate.C.KnownAt; 1 <= BreakAt-GeometryKnownAt <= MaxWait.
//   - The current price must strictly exceed the neck in the bottom direction or fall below it for a top.
//
// Inputs:
//   - A previously active candidate and adjacent valid closes; all prices are in the source unit.
//
// Returns:
//   - Detached event, at most one per accepted observation.
//
// Determinism:
//   - Batch order is strictly increasing BreakAt; the same candidate is not emitted twice.
//
// Complexity:
//   - Time O(1) to construct; Space O(1) per record.
//
// Notes:
//   - BreakClose is an observed close, not a promised executable fill; no probabilities or targets are inferred.
//
// AI-Hints:
//   - Do not join this record at C.Index or GeometryKnownAt: doing so backdates the signal.
//   - Preserve the embedded pivot KnownAt values when serializing the event ledger.
type Event struct {
	Candidate       Candidate // The consumed geometric triple, by value.
	GeometryKnownAt int64     // Exact third-pivot confirmation index.
	BreakAt         int64     // Original index of the first eligible strict crossing.
	BreakClose      float64   // Positive finite close at BreakAt in the original price unit.
}

// State is the version-1 detached continuation for one configured detector.
// It preserves the exact nested suffix and the bounded outer transition state.
//
// Implementation:
//   - Stage 1: Snapshot copies the dependency state, chronological FIFO and active value.
//   - Stage 2: Restore validates identity, numeric domains, visible extrema and candidate compatibility.
//   - Stage 3: Rebuild a fresh nested stream and commit only after all checks succeed.
//
// Behavior highlights:
//   - PrevValid=false requires +0 PrevClose, empty nested suffix, empty FIFO and no Active.
//   - Age is measured at Next-1; a candidate at age MaxWait can still appear in a checkpoint.
//
// Inputs:
//   - Matching Options; nested Next >= 0; Recent has at most three strictly ordered events.
//   - Active is nil or an eligible geometric triple; its identity must agree with the retained FIFO.
//
// Returns:
//   - Independent slices and optional pointer, owned by the checkpoint caller.
//
// Errors:
//   - ErrState for invalid structure; nested state/range causes are retained when returned by the dependency.
//
// Determinism:
//   - Replay starts at the same next original coordinate and does not re-emit historical events.
//
// Complexity:
//   - Time O(W), Space O(W), W=Left+Right+1; the outer FIFO and candidate use O(1).
//
// Notes:
//   - State is not a history authenticator or a store of previously published events.
//   - External serializers must preserve binary64 values, all int64 indices and the version.
//
// AI-Hints:
//   - Persist source identity, revision, grid, history digest and published-event offset separately.
//   - Never repair a changed input history by manually editing Active; replay from a trusted checkpoint.
type State struct {
	Version    uint16         // Outer continuation format; configured snapshots use 1.
	Options    Options        // Frozen complete detector policy.
	PivotState pivots.State   // Detached nested continuation; Next is the next original index.
	PrevValid  bool           // Whether the immediately preceding bar was valid.
	PrevClose  float64        // Last accepted close or canonical +0 after a reset.
	Recent     []pivots.Event // Detached chronological FIFO, length at most three.
	Active     *Candidate     // Detached awaiting-break triple; nil means no active candidate.
}

// Result is the canonical detached artifact of batch neckline-crossing detection.
// It represents an ordered sparse event ledger, including successful absence.
//
// Implementation:
//   - Stage 1: Admit all valid input observations before entering the batch transition.
//   - Stage 2: Append confirmed crossings in chronological order.
//   - Stage 3: Publish the result only after successful completion and final cancellation checks.
//
// Behavior highlights:
//   - Successful detection yields a non-nil Result with non-nil Events even for an empty history.
//
// Inputs:
//   - Produced by DetectResult from a chronological completed-close series.
//
// Returns:
//   - Caller-owned Events without retained aliases; no partial result on failure.
//
// Errors:
//   - DetectResult returns nil on any validation, range or cancellation error.
//
// Determinism:
//   - Strictly increasing BreakAt on publication; edits by the owner are outside the detector guarantee.
//
// Complexity:
//   - Space O(e) for e events; reading the slice header is O(1).
//
// Notes:
//   - Concurrent reads require no caller mutation. The zero Result value is not evidence of a successful run.
//
// Nilability:
//   - IsNil safely distinguishes nil pointer from a non-nil empty result.
//
// AI-Hints:
//   - Check errors before interpreting an empty ledger as absence of confirmed crossings.
type Result struct {
	Events []Event // Caller-owned chronological ledger, non-nil on successful detection.
}

// IsNil reports exactly whether the receiver pointer is nil.
// It implements core.Nilable structurally without introducing a graph-storage dependency.
//
// Implementation:
//   - Stage 1: Compare the receiver with nil without dereferencing it.
//   - Stage 2: Return the pointer-presence test directly.
//
// Behavior highlights:
//   - Safe on a typed nil *Result stored in a Nilable interface.
//
// Inputs:
//   - r: possibly nil receiver.
//
// Returns:
//   - True exactly for a nil pointer; false for any non-nil result, regardless of Events.
//
// Determinism:
//   - Pure pointer check; no mutable state is inspected.
//
// Complexity:
//   - Time O(1), Space O(1); no allocation.
//
// Notes:
//   - Not an error, event-count, or readiness predicate.
//
// Nilability:
//   - A nil receiver is supported explicitly.
//
// AI-Hints:
//   - Do not replace the error check or len(Events) with IsNil.
func (r *Result) IsNil() bool {
	return r == nil // Do not inspect Events; empty and nil results are different states.
}
