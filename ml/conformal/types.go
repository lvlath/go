// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package conformal defines value-only configuration, immutable calibration and detached results.
// This file owns public shape, exact rank preflight, nilability and result-access contracts.
package conformal

const (
	// MaxRowsLimit is the inclusive maximum of Plan.MaxRows.
	// Its successor fits a signed 32-bit int, and rank products fit uint64 for every valid Fraction.
	MaxRowsLimit = (1 << 31) - 2

	// pollStride bounds logical row work between cancellation checks in every sequential pass.
	// The standard sort remains a separately bracketed, non-interruptible operation.
	pollStride = 256

	// scoreBytes is the binary64 scratch payload per calibration row.
	scoreBytes = 8

	// boundsBytes is the payload of two adjacent float64 endpoints per output row.
	// Neither this nor scoreBytes includes allocator overhead or fixed-size result metadata.
	boundsBytes = 2 * scoreBytes
)

// Fraction represents an exact error probability strictly between zero and one.
// Unreduced fractions are accepted without floating-point conversion or normalization.
//
// Implementation:
//   - Stage 1: validate Num>0 and Num<Den before subtracting unsigned operands.
//   - Stage 2: compute the rank by integer quotient and remainder.
//   - Stage 3: retain the original fraction in the immutable model.
//
// Behavior highlights:
//   - Equivalent fractions select identical ranks and numerical intervals.
//
// Inputs: unsigned numerator and denominator; neither zero nor one is admitted as alpha.
// Returns: a value carrier; Fit and Plan.Rank consume it without mutation.
// Errors: ErrPlan for a fraction outside the open unit interval.
// Determinism: exact integer arithmetic, independent of float64 precision.
// Complexity: Time O(1), Space O(1) for rank calculation and storage.
// Notes: the zero value is invalid; negative fractions cannot be represented by these fields.
// AI-Hints: do not convert a desired decimal error through float64; use its intended exact ratio.
type Fraction struct {
	// Num is the strictly positive error numerator, not the coverage numerator.
	// It must be smaller than Den; a value of zero is invalid.
	Num uint32

	// Den is the denominator of the exact error fraction.
	// The full uint32 range is supported subject to Den > Num > 0.
	Den uint32
}

// Bounds represents a closed interval in the original regression target units.
// Equal endpoints represent a point forecast, and both endpoints participate in coverage.
//
// Implementation:
//   - Stage 1: admit finite endpoints in nondecreasing order.
//   - Stage 2: evaluate only a violated side during Fit or expand both sides during Apply.
//   - Stage 3: publish outward-rounded finite endpoints with canonical positive zeros.
//
// Behavior highlights:
//   - Negative values, subnormals, equal endpoints and [0,0] are legal.
//
// Inputs: finite Lower<=Upper on the same scale as calibration targets.
// Returns: a detached pair of float64 values, not a slice or reference.
// Errors: ErrBounds for non-finite or inverted bounds; ErrNumeric for expansion overflow.
// Determinism: lower then upper for validation and expansion; no endpoint reordering.
// Complexity: Time O(1), Space O(1) per value.
// Notes: the zero value is a valid point prediction; it cannot represent missing evidence.
// AI-Hints: never replace a missing outcome or unavailable interval with Bounds{} and true.
type Bounds struct {
	// Lower is the finite inclusive lower endpoint in target units.
	// The value must not exceed Upper; Fit and Apply never swap crossed quantiles.
	Lower float64

	// Upper is the finite inclusive upper endpoint in target units.
	// Equality with Lower is a valid scalar prediction.
	Upper float64
}

// Example pairs a frozen forecast with one mature calibration target.
// Both values must correspond to the same episode, target definition, scale and model version.
//
// Implementation:
//   - Stage 1: validate Base, then Target, before computing any scores.
//   - Stage 2: calculate the nonnegative distance to the closed base interval.
//   - Stage 3: retain only the selected statistic, not the example itself.
//
// Behavior highlights: targets inside or on Base produce positive zero, not a signed CQR score.
// Inputs: Base and a finite observed Target, in identical units.
// Returns: a value carrier borrowed by Fit; no model retains it.
// Errors: ErrBounds precedes ErrValue within the row; ErrNumeric occurs in the arithmetic phase.
// Determinism: one score per original input row, in ascending index order.
// Complexity: Time O(1), Space O(1) per observation.
// Notes: readiness, identity and forecast timing must be established by the caller.
// AI-Hints: never feed imputed missing labels or predictions refitted on their calibration targets.
type Example struct {
	// Base is the already issued, uncalibrated point or interval forecast.
	// It must not incorporate this row's observed outcome.
	Base Bounds

	// Target is the finite mature outcome in the same physical or financial units.
	// Numeric zero is a real outcome, not a missing-data marker.
	Target float64
}

// Plan fixes an exact error level and a row resource limit for one calibration.
// Its zero value is invalid: neither alpha nor the maximum batch size has an implicit default.
//
// Implementation:
//   - Stage 1: validate Alpha and MaxRows before inspecting any data.
//   - Stage 2: use Alpha to select an exact rank; enforce payload limits before allocations.
//   - Stage 3: copy the plan's values into Calibration for later application admission.
//
// Behavior highlights:
//   - Plan.Rank can assess sample adequacy without allocating examples or assuming a radius.
//
// Inputs: valid Fraction and MaxRows in [1,MaxRowsLimit].
// Returns: a value-only configuration, independent of the caller after Fit.
// Errors: ErrPlan for invalid fields; ErrBudget if actual input exceeds the admitted limit.
// Determinism: explicit fields alone determine the rank and row-count budget.
// Complexity: Time O(1), Space O(1) to validate or copy.
// Notes: MaxRows is a bound on rows, not a reservation or physical memory guarantee.
// AI-Hints: choose alpha and the resource policy before looking at held-out outcomes.
type Plan struct {
	// Alpha is the exact nominal marginal error fraction.
	// It must satisfy 0<Num<Den; no default or online adaptation is performed.
	Alpha Fraction

	// MaxRows bounds both calibration and application input lengths.
	// It must be positive and no greater than MaxRowsLimit, even for an empty Apply batch.
	MaxRows int
}

// Rank returns the exact one-based rank for a proposed nonempty calibration count.
// It supports planning sample acquisition without allocating examples or producing a model.
//
// Implementation:
//   - Stage 1: validate the plan and nonnegative count, then reject zero or over-limit counts.
//   - Stage 2: invoke the same exact integer rank kernel used by Fit.
//   - Stage 3: return the rank, including count+1 when a finite radius cannot be selected.
//
// Behavior highlights:
//   - A rank of count+1 is a successful preflight, not an error.
//   - No byte check is necessary here: no input or result payload is allocated.
//
// Inputs: p, an explicit Plan; count, proposed number of calibration observations.
// Returns: rank in [1,count+1], or zero and an error on invalid admission.
// Errors: ErrPlan for invalid fields or negative count; ErrEmpty for zero; ErrBudget above MaxRows.
// Determinism: exact uint64 quotient/remainder, with no data access.
// Complexity: Time O(1), Space O(1), including at MaxRowsLimit.
// Notes: Fit separately checks byte representability, row validity, scores and context.
// AI-Hints: do not treat a feasible rank as proof of coverage, sufficient RAM or valid calibration data.
func (p Plan) Rank(count int) (int, error) {
	// Validate configuration before considering the proposed data count.
	if !validPlan(p) || count < 0 {
		return 0, ErrPlan
	}
	// Match Fit's nonempty and row-limit admission without requiring a slice.
	if count == 0 {
		return 0, ErrEmpty
	}
	if count > p.MaxRows {
		return 0, ErrBudget
	}
	// Keep one source of truth for rank arithmetic in the kernel.
	return rank(count, p.Alpha), nil
}

// Calibration is the immutable, constant-size state of a successful Fit.
// Its private value fields encode rank availability separately from the numerical radius.
//
// Implementation:
//   - Stage 1: Fit admits the plan and evaluates every calibration score.
//   - Stage 2: select the rank and copy its radius, or the inactive positive zero.
//   - Stage 3: Apply checks the value-state invariants before reading predictions.
//
// Behavior highlights:
//   - The zero value is invalid; a fitted unavailable model is valid.
//
// Inputs: produced by Fit only; no public mutable parameters or construction protocol.
// Returns: safe value copies; no references to calibration or result buffers.
// Errors: ErrModel if Apply receives an invalid state.
// Determinism: exact rank and frozen radius are independent of future predictions and diagnostics.
// Complexity: O(1) storage and validation.
// Notes: concurrent reads and value copies are safe; changing model identity requires a new Fit.
// AI-Hints: persist caller-owned provenance and replay Fit, not private fields or mutable diagnostics.
type Calibration struct {
	valid  bool     // Set only when the entire calibration kernel has completed.
	count  int      // Nonempty admitted sample size.
	rank   int      // Exact one-based rank; count+1 encodes unavailability.
	limit  int      // Frozen MaxRows admission policy for subsequent Apply calls.
	radius float64  // Finite nonnegative radius; canonical +0 when inactive.
	alpha  Fraction // Original exact error fraction, including unreduced representation.
}

// FitResult publishes a model and detached order-statistic diagnostics.
// Mutating its diagnostic fields does not change the private arithmetic of a retained Model value.
//
// Implementation:
//   - Stage 1: compute scores and exact rank on the admitted calibration sample.
//   - Stage 2: count strict predecessors and equal scores for the selected finite radius.
//   - Stage 3: publish the complete result together with an independent Calibration value.
//
// Behavior highlights:
//   - Finite implies Below<Rank<=Below+Equal; otherwise Rank=Count+1 and Below=Count.
//
// Inputs: returned by Fit; manual construction does not construct a valid Calibration.
// Returns: caller-owned scalar diagnostics and value model; nil on Fit failure.
// Errors: check Fit's error before reading the result.
// Determinism: ties use exact binary64 equality, not a tolerance or stable row position.
// Complexity: O(1) retained storage; IsNil takes O(1) time and space.
// Notes: callers may mutate diagnostics; do not concurrently mutate a shared result variable.
// AI-Hints: Finite=false means the radius is inactive, whereas a finite Radius=0 is meaningful.
type FitResult struct {
	// Model is the independently usable value snapshot of calibration.
	// Assigning or copying diagnostics does not mutate this snapshot's private state.
	Model Calibration

	// Count is the number of validated calibration observations.
	// A successful Fit always has Count>=1.
	Count int

	// Rank is the exact one-based order statistic, not a zero-based score index.
	// Its maximum is Count+1, which signals an unavailable finite radius.
	Rank int

	// Finite reports whether Rank is attainable within the sample.
	// It is independent of errors, which return no FitResult.
	Finite bool

	// Radius is the selected outward-rounded nonnegative score in target units.
	// When Finite is false it is inactive canonical +0, not an exact forecast.
	Radius float64

	// Below counts scores strictly smaller than Radius when finite.
	// When unavailable it is Count, representing the full admitted sample.
	Below int

	// Equal counts scores exactly equal to Radius when finite.
	// It is at least one for a finite result and zero when unavailable.
	Equal int
}

// IntervalResult owns the detached, original-order expansion of a prediction batch.
// It distinguishes unavailable intervals from finite zero-width or empty results.
//
// Implementation:
//   - Stage 1: Apply admits the model and all predictions.
//   - Stage 2: expand into a private output buffer only if a finite radius exists.
//   - Stage 3: publish Count and the complete caller-owned buffer after cancellation checks.
//
// Behavior highlights: unavailable means nil Intervals; finite empty means non-nil empty Intervals.
// Inputs: returned by Apply; fields may be edited by the caller after return.
// Returns: detached output; At returns a value, not a pointer into the slice.
// Errors: Apply returns nil on error; At uses a boolean for absence rather than a sentinel.
// Determinism: interval index i corresponds to the original prediction index i.
// Complexity: O(m) storage when finite, O(1) otherwise; At and IsNil take O(1) time/space.
// Notes: copying IntervalResult shallowly aliases Intervals; independent Apply calls never alias.
// Nilability: At and IsNil accept nil receivers without dereferencing them.
// AI-Hints: preserve Count and availability when joining results to the original decision schedule.
type IntervalResult struct {
	// Finite reports whether calibrated intervals are available.
	// A true value is meaningful even when Count is zero.
	Finite bool

	// Intervals holds caller-owned closed bounds in input order, nil when unavailable.
	// It is non-nil for every finite success, including the empty batch.
	Intervals []Bounds

	// Count is the original number of supplied predictions.
	// It is preserved even when no interval can be materialized.
	Count int
}

// IsNil reports whether the FitResult pointer is nil, including a typed nil interface.
// It implements structural nilability independently of model validity or rank availability.
// Implementation: compare the pointer without reading any fields or allocating memory.
// Inputs: r, a possibly nil receiver.
// Returns: true exactly when r is nil; false for an allocated zero-value result.
// Errors: none. Determinism: receiver identity alone.
// Complexity: Time O(1), Space O(1).
// Notes: no graph/core import is needed to implement its structural Nilable interface.
// AI-Hints: IsNil is not a substitute for checking Fit's error or Finite.
func (r *FitResult) IsNil() bool { return r == nil }

// IsNil reports whether the IntervalResult pointer is nil, including a typed nil interface.
// It does not inspect interval availability, Count or the output slice.
// Implementation: compare the pointer without dereferencing it.
// Inputs: r, a possibly nil receiver.
// Returns: true exactly for a nil receiver.
// Errors: none. Determinism: receiver identity alone.
// Complexity: Time O(1), Space O(1).
// Notes: a successful unavailable or empty result is non-nil.
// AI-Hints: use At or Finite, not IsNil, to distinguish missing intervals.
func (r *IntervalResult) IsNil() bool { return r == nil }

// At returns a closed interval at the original zero-based prediction index.
// Its availability boolean distinguishes a valid [0,0] from an absent interval.
//
// Implementation:
//   - Stage 1: reject a nil receiver or unavailable result before reading the slice.
//   - Stage 2: check the index against both Count and the current slice length.
//   - Stage 3: return a detached Bounds value and true for an accessible row.
//
// Behavior highlights: safe even after a caller shortens the exported slice or changes Count.
// Inputs: r, possibly nil result; i, original zero-based prediction index.
// Returns: Bounds{},false for absence; otherwise a value copy of the indexed bounds and true.
// Errors: none; absence is represented by false.
// Determinism: direct index access, no scanning, sorting or hidden validation.
// Complexity: Time O(1), Space O(1), no allocation.
// Notes: caller-mutated endpoint values are not revalidated; concurrent mutation is unsupported.
// AI-Hints: always check ok before treating a zero-valued interval as a forecast.
func (r *IntervalResult) At(i int) (Bounds, bool) {
	// Check both metadata and actual slice length because the result belongs to the caller.
	if r == nil || !r.Finite || i < 0 || i >= len(r.Intervals) || i >= r.Count {
		return Bounds{}, false
	}
	// A value copy does not alias mutable interval storage.
	return r.Intervals[i], true
}

// Structural compile-time checks preserve nilability without coupling scalar code to graphs.
var (
	_ interface{ IsNil() bool } = (*FitResult)(nil)
	_ interface{ IsNil() bool } = (*IntervalResult)(nil)
)
