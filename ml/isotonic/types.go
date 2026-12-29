// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package isotonic defines reference-free observations, policies and result artifacts.
// This file owns field meaning, resource constants and pointer-presence semantics.
package isotonic

import "strconv"

const (
	// maxRows is the inclusive number of source records; it bounds indices and stack capacity.
	maxRows = 1_000_000
	// maxWeight is the inclusive individual and aggregate multiplicity limit.
	// Every admitted count and block total converts to binary64 exactly.
	maxWeight uint64 = 1 << 53
	// blockBytes conservatively bounds a Block payload on both 32- and 64-bit ABIs.
	// The budget excludes borrowed rows and allocator/runtime overhead.
	blockBytes = 48
	// indexBytes is the native int payload, derived without unsafe or reflection.
	indexBytes = strconv.IntSize / 8
	// pollInterval bounds logical work between cancellation checks, not elapsed time.
	pollInterval = 1024
)

// Observation is one binary outcome at a finite ordered score.
// Count compresses independent repetitions, not arbitrary real weights.
//
// Implementation:
//   - Stage 1: Admit the score, label and count in original row order.
//   - Stage 2: Group equal scores, summing the binary sufficient statistics.
//   - Stage 3: Release the borrowed observation after fitting.
//
// Behavior highlights:
//   - Count preserves integer multiplicity without expanding the input slice.
//
// Inputs: finite Score, Label in {0,1}, Count in [1,2^53].
// Returns: a reference-free record; Fit borrows enclosing rows without retention.
// Errors: Fit checks Score, Label, Count then aggregate budget per row.
// Determinism: stable original-index ties; zero signs are equivalent.
// Complexity: O(1) storage per record.
// Notes: a zero Observation is invalid because Count=0.
// AI-Hints: do not multiply observations by the number of accounts viewing the same event.
type Observation struct {
	// Score is the finite scalar ordering coordinate, including negative values.
	Score float64
	// Label is the binary outcome, zero or one.
	Label uint8
	// Count is the positive integer multiplicity, at most 2^53.
	Count uint64
}

// Block describes a maximal fitted plateau with exact sufficient statistics.
// Its frequency is Positives/Total; boundaries are inclusive.
//
// Implementation: combine adjacent knot statistics exactly and retain outer endpoints.
// Behavior highlights: 1<=Knots<=Rows<=Total<=2^53 and 0<=Positives<=Total.
// Inputs: admitted equal-score group or consecutive pooled groups.
// Returns: detached scalar record from Blocks; caller mutation is independent.
// Errors: malformed support or boundaries prevent Fit publication with ErrInvariant.
// Notes: Rows counts stored records, not total represented outcomes.
// Determinism: ascending endpoints, strict exact frequency order across blocks.
// Complexity: O(1) payload per block.
// AI-Hints: never reconstruct exact counts from a rounded Probability.
type Block struct {
	// Low is the smallest score in the plateau.
	Low float64
	// High is the largest score in the plateau.
	High float64
	// Positives is the total multiplicity of positive outcomes.
	Positives uint64
	// Total is the multiplicity of all outcomes.
	Total uint64
	// Rows counts original records before score grouping.
	Rows int
	// Knots counts distinct scores before pooling.
	Knots int
}

// FitResult owns a compact immutable sequence of maximal plateaus.
// Concurrent read methods are safe; the zero value is uninitialized.
//
// Implementation: validate the pooled stack, copy exactly B blocks and publish once.
// Behavior highlights: no training row or working stack is retained.
// Inputs: obtain through successful Fit; no public mutable model fields.
// Returns: Blocks copies and Predict publishes detached scalar artifacts.
// Errors: ErrNilResult on data access for nil and zero-value receivers.
// Determinism: private plateaus in score order, never changed after publication.
// Complexity: O(B) retained space, O(1) pointer-presence check.
// Notes: replacing a shared model pointer requires caller synchronization.
// AI-Hints: IsNil is not an initialization check; never retain a training stack by reslicing.
type FitResult struct{ blocks []Block }

// IsNil reports pointer nilness, not initialization.
// A nonnil zero value still rejects Blocks and Predict.
// Implementation: compare the receiver with nil; inspect no model fields.
// Returns: true exactly for a nil pointer, including a typed nil behind a Nilable interface.
// Errors: none. Determinism: pure pointer check.
// Complexity: Time O(1), Space O(1).
func (f *FitResult) IsNil() bool { return f == nil }

// Interpolation selects how strict gaps between plateaus are evaluated.
// Zero is invalid; neither mode changes the fitted blocks.
// Implementation: Predict admits the enumeration, locates a gap, then evaluates it.
// Behavior highlights: on a plateau the two modes return identical results.
// Inputs: StepLeft or Linear only.
// Returns: a gap probability with both supporting block indices through Predict.
// Errors: ErrPolicy for any other value.
// Determinism: explicit policy; exact endpoint equality is never a strict gap.
// Complexity: O(1) policy storage and validation.
// Notes: this selection does not enter the fitting objective.
// AI-Hints: choose continuation using separate evidence; PAVA proves neither gap model.
type Interpolation uint8

const (
	// StepLeft uses the left plateau frequency in a strict gap.
	// At the next Low endpoint its own frequency is returned.
	StepLeft Interpolation = iota + 1
	// Linear interpolates exact rational frequencies between nearest endpoints.
	// Only the final rational value rounds to binary64.
	Linear
)

// Boundary selects treatment of finite scores outside the fitted domain.
// Zero is invalid; no policy extrapolates a slope.
// Implementation: Predict admits the enumeration and compares fitted endpoints.
// Behavior highlights: Clamp preserves Outside; Reject withholds the probability.
// Inputs: Reject or Clamp only.
// Returns: boundary probability with provenance, or a classified error through Predict.
// Errors: ErrPolicy for any other value; ErrOutOfRange for Reject outside the domain.
// Determinism: strict comparisons with first Low and last High.
// Complexity: O(1) policy storage and validation.
// Notes: neither policy clips an in-domain probability.
// AI-Hints: do not remove outside requests from coverage merely because Reject failed.
type Boundary uint8

const (
	// Reject returns ErrOutOfRange outside the fitted domain.
	// Both fitted endpoints are included.
	Reject Boundary = iota + 1
	// Clamp returns the nearest endpoint frequency and sets Outside.
	// It never continues the linear slope outside the admitted interval.
	Clamp
)

// PredictionResult is a detached probability and its block provenance.
// A caller may modify it without affecting any fitted state.
//
// Implementation: locate a plateau or strict gap, then apply the selected policy.
// Behavior highlights: both supporting indices coincide except in a strict gap.
// Inputs: produced by Predict for an admitted model, score and policy pair.
// Returns: scalar probability and zero-based supporting indices for this fit only.
// Errors: Predict returns nil on failure; a zero struct is not proof of success.
// Determinism: same admitted score and policies give identical probability bits and indices.
// Complexity: O(1) retained payload.
// Notes: indices are meaningful only relative to the fit that produced them.
// AI-Hints: Outside is not missingness; keep it in coverage diagnostics.
type PredictionResult struct {
	// Probability is the rounded calibrated probability in [0,1].
	Probability float64
	// LowerBlock is the zero-based left supporting block index.
	LowerBlock int
	// UpperBlock is the zero-based right supporting block index.
	UpperBlock int
	// Outside indicates a clamped score strictly outside the fitted domain.
	Outside bool
}

// IsNil reports pointer nilness without interpreting fields.
// Implementation: compare the receiver with nil; do not inspect Probability.
// Returns: true exactly for nil, including typed nil through a Nilable interface.
// Errors: none. Determinism: pure pointer check.
// Complexity: Time O(1), Space O(1).
func (p *PredictionResult) IsNil() bool { return p == nil }
