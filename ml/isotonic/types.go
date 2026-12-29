// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package isotonic

import "strconv"

const (
	maxRows             = 1_000_000           // Maximum admitted input records.
	maxWeight    uint64 = 1 << 53             // Largest admitted aggregate weight.
	blockBytes          = 48                  // Conservative block payload on supported ABIs.
	indexBytes          = strconv.IntSize / 8 // Native index payload.
	pollInterval        = 1024                // Maximum logical operations between cancellation polls.
)

// Observation is one binary outcome at a finite ordered score.
// Count compresses independent repetitions, not arbitrary real weights.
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
type FitResult struct{ blocks []Block }

// IsNil reports pointer nilness, not initialization.
// A nonnil zero value still rejects Blocks and Predict. Time and space O(1).
func (f *FitResult) IsNil() bool { return f == nil }

// Interpolation selects how strict gaps between plateaus are evaluated.
// Zero is invalid; neither mode changes the fitted blocks.
type Interpolation uint8

const (
	// StepLeft uses the left plateau frequency in a strict gap.
	StepLeft Interpolation = iota + 1
	// Linear interpolates exact rational frequencies between nearest endpoints.
	Linear
)

// Boundary selects treatment of finite scores outside the fitted domain.
// Zero is invalid; no policy extrapolates a slope.
type Boundary uint8

const (
	// Reject returns ErrOutOfRange outside the fitted domain.
	Reject Boundary = iota + 1
	// Clamp returns the nearest endpoint frequency and sets Outside.
	Clamp
)

// PredictionResult is a detached probability and its block provenance.
// A caller may modify it without affecting any fitted state.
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
// Time and space are O(1).
func (p *PredictionResult) IsNil() bool { return p == nil }
