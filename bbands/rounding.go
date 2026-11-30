// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package bbands certifies nearest-even binary64 publication of algebraic channels.
// This file owns directed enclosures and exact rational comparisons, never displayed-band arithmetic.
package bbands

import (
	"math"
	"math/big"
)

const (
	// intervalPrecision keeps a narrow outward-rounded enclosure in significant bits.
	// It controls only the cost of certification, not final numerical correctness.
	intervalPrecision = 96
	// rootFractionBits controls the absolute dyadic resolution of the integer-root enclosure.
	// Q>=1 and P-DDOF<=MaxInt ensure the lower root bound is positive for nonconstant windows.
	rootFractionBits = 128
	// maxFiniteBits is the largest positive finite binary64 bit pattern, used for monotone search.
	maxFiniteBits = 0x7fefffffffffffff
)

// interval is a closed outward-rounded enclosure. Its methods preserve
// inclusion, including for negative residuals. Denominators are positive.
// Receivers may alias the numerator but not a subtrahend or divisor.
//
// Implementation:
//   - Stage 1: Store independent lower/upper endpoints with opposite rounding modes.
//
// Behavior highlights:
//   - every operation encloses the corresponding exact real expression.
//
// Complexity:
//   - bounded O(1) scratch for fixed precision and binary64/int exponent domains.
//
// Notes:
//   - initialize both endpoints before use; never shallow-copy a used big.Float.
//
// AI-Hints:
//   - increasing precision is a cost policy, not a substitute for exact comparisons.
type interval struct {
	lo big.Float // Lower endpoint rounded toward negative infinity.
	hi big.Float // Upper endpoint rounded toward positive infinity.
}

// init fixes the directed rounding policy before writing any endpoint.
//
// Implementation:
//   - Stage 1: Set both precisions, then choose opposite outward rounding modes.
//
// Returns:
//   - initialized scratch; no error or caller-owned data.
//
// Complexity:
//   - Time O(1), Space O(1) for the fixed precision.
//
// AI-Hints:
//   - nearest-even endpoint arithmetic would not provide a certified enclosure.
func (v *interval) init() {
	// Fix independent directed modes before any conversion can round.
	v.lo.SetPrec(intervalPrecision).SetMode(big.ToNegativeInf)
	v.hi.SetPrec(intervalPrecision).SetMode(big.ToPositiveInf)
}

// integer encloses an exact signed integer without intermediate binary64 conversion.
//
// Implementation:
//   - Stage 1: Independently convert x under the lower and upper directed modes.
//
// Inputs:
//   - exact x; v has been initialized and does not retain x.
//
// Returns:
//   - v bounds x even if significant bits are discarded.
//
// Complexity:
//   - bounded O(1) arithmetic and space.
func (v *interval) integer(x *big.Int) {
	// Both endpoints start from the same exact integer, not from one rounded endpoint.
	v.lo.SetInt(x)
	v.hi.SetInt(x)
}

// scalar embeds a finite binary64 scalar exactly in the initialized interval.
//
// Implementation:
//   - Stage 1: Copy the same represented value to both 96-bit endpoints.
//
// Inputs:
//   - finite x, already validated where it is caller-controlled.
//
// Returns:
//   - a degenerate interval containing x; Time O(1), Space O(1).
//
// AI-Hints:
//   - use this for the original multiplier, not for a previously rounded width.
func (v *interval) scalar(x float64) {
	// Binary64 significands fit exactly in the initialized endpoint precision.
	v.lo.SetFloat64(x)
	v.hi.SetFloat64(x)
}

// add encloses the sum of two intervals by monotonicity of addition.
//
// Implementation:
//   - Stage 1: Add low+low and high+high with outward modes.
//
// Inputs:
//   - initialized a and b; v may alias either because no opposite endpoint is read.
//
// Returns:
//   - v contains every exact a+b; Time O(1), Space O(1) at fixed precision.
func (v *interval) add(a, b *interval) {
	// Addition is increasing in both operands.
	v.lo.Add(&a.lo, &b.lo)
	v.hi.Add(&a.hi, &b.hi)
}

// sub encloses the difference by reversing the subtrahend endpoints.
//
// Implementation:
//   - Stage 1: Subtract b.hi from a.lo and b.lo from a.hi, rounding outward.
//
// Inputs:
//   - initialized a,b; v may alias a but must not alias b.
//
// Returns:
//   - v contains every exact a-b; Time O(1), Space O(1) at fixed precision.
//
// AI-Hints:
//   - subtracting corresponding endpoints would miss severe cancellation cases.
func (v *interval) sub(a, b *interval) {
	// The minimum difference uses the largest possible subtrahend.
	v.lo.Sub(&a.lo, &b.hi)
	v.hi.Sub(&a.hi, &b.lo)
}

// mulPositive multiplies two nonnegative intervals using monotonicity.
//
// Implementation:
//   - Stage 1: Multiply low*low and high*high with outward rounding.
//
// Inputs:
//   - nonnegative initialized a,b; v may alias either input.
//
// Returns:
//   - v encloses their product; Time O(1), Space O(1) at fixed precision.
//
// AI-Hints:
//   - this specialized operation is not a general signed interval product.
func (v *interval) mulPositive(a, b *interval) {
	// Nonnegativity makes both endpoint products monotone.
	v.lo.Mul(&a.lo, &b.lo)
	v.hi.Mul(&a.hi, &b.hi)
}

// divide encloses a signed numerator divided by a strictly positive interval.
// It selects denominator endpoints according to the sign of each numerator endpoint.
//
// Implementation:
//   - Stage 1: Choose the denominator giving the minimum ratio for a.lo.
//   - Stage 2: Choose the denominator giving the maximum ratio for a.hi.
//   - Stage 3: Divide and round outward independently.
//
// Inputs:
//   - initialized a,b with b.lo>0; v may alias a but must not alias b.
//
// Returns:
//   - v encloses every exact ratio, including negative and zero-crossing numerators.
//
// Complexity:
//   - Time O(1), Space O(1) at fixed precision.
//
// AI-Hints:
//   - a negative numerator reverses denominator monotonicity; do not use one rule for both signs.
func (v *interval) divide(a, b *interval) {
	// Positive numerators decrease as a positive denominator grows.
	lower, upper := &b.hi, &b.lo
	// Negative lower numerator needs the smallest denominator for the most negative quotient.
	if a.lo.Sign() < 0 {
		lower = &b.lo
	}
	// Negative upper numerator needs the largest denominator for the least negative quotient.
	if a.hi.Sign() < 0 {
		upper = &b.hi
	}
	// Endpoint selections are complete before in-place writes to a possible numerator alias.
	v.lo.Quo(&a.lo, lower)
	v.hi.Quo(&a.hi, upper)
}

// scale multiplies both endpoints by the exact positive factor 2^exp.
//
// Implementation:
//   - Stage 1: Adjust big.Float exponents in place, without binary64 materialization.
//
// Inputs:
//   - initialized v and a bounded exponent from the root or sample grid.
//
// Returns:
//   - v encloses the scaled expression; Time O(1), Space O(1).
//
// AI-Hints:
//   - do not replace this with math.Ldexp on a materialized float64.
func (v *interval) scale(exp int) {
	// Adjust only exponent; the scale is positive and preserves endpoint order.
	v.lo.SetMantExp(&v.lo, exp)
	v.hi.SetMantExp(&v.hi, exp)
}

// channel identifies the exact expression to compare, not an output array.
// It routes certification to the correct algebraic comparison after interval evaluation.
//
// Behavior highlights:
//   - Band channels restore sample units; derivative channels cancel the shared scale.
//   - Only defined derivative channels may reach the comparison layer.
//
// Complexity:
//   - Space O(1); channel selection uses a fixed switch, not dynamic dispatch.
//
// AI-Hints:
//   - Do not use a channel as a mask index; validity is determined independently.
type channel uint8

const (
	middleChannel    channel = iota // M*2^e/P, independent of width.
	upperChannel                    // (M+H)*2^e/P.
	lowerChannel                    // (M-H)*2^e/P.
	percentChannel                  // 1/2+D/(2H), only for H>0.
	bandwidthChannel                // 2H/M, only for M>0.
)

// rounding owns reusable scratch for the directed path and exact comparisons.
// Only intervals that cannot certify one binary64 value invoke the rational comparator.
//
// Implementation:
//   - Stage 1: Freeze P, P-DDOF and k once; prepare shared window quantities;
//     certify each channel or compare its exact algebraic value against binary64 boundaries.
//
// Complexity:
//   - bounded scratch and arithmetic count per window; exact fallback has
//     larger constants, and math/big operations may allocate temporary backing storage.
//
// Notes:
//   - state belongs to one call and must not be shallow-copied or shared concurrently.
//
// AI-Hints:
//   - reset cached H^2 at every window; it is not a function of options alone.
type rounding struct {
	p, divisor, one                                                    big.Int   // Exact P, P-DDOF and root increment.
	shifted, root, quotient, square                                    big.Int   // Integer square-root enclosure scratch.
	mean, deviation, halfWidth, width, period, multiplier, half, value interval  // Enclosures in lattice units, except scale factors and selected output.
	max, min                                                           big.Float // Exact finite output range endpoints.
	k                                                                  float64   // Original represented multiplier for rational fallback.
	exactH2                                                            big.Rat   // Lazy exact H^2, independent of sample grid scale.
	h2Ready                                                            bool      // Whether exactH2 belongs to the current window.
}

// newRounding freezes the validated window policy in exact and interval forms.
// It allocates reusable scratch once per complete-window batch, not once per observation.
//
// Implementation:
//   - Stage 1: Store exact P, P-DDOF, k and the integer root increment.
//   - Stage 2: Initialize all interval endpoints with directed modes.
//   - Stage 3: Cache constant intervals and finite range endpoints.
//
// Inputs:
//   - validated opts; in particular P-DDOF>0 and k>0.
//
// Returns:
//   - private initialized rounding state with no window prepared yet.
//
// Determinism:
//   - fixed initialization order; no input scan or shared mutable state.
//
// Complexity:
//   - bounded Time O(1), Space O(1) for fixed numeric domains.
//
// AI-Hints:
//   - do not initialize the intervals with default nearest-even modes.
func newRounding(opts Options) *rounding {
	// Stage 1: retain the original multiplier, not an approximate derived quantity.
	r := &rounding{k: opts.Multiplier}
	r.p.SetInt64(int64(opts.Period))                   // Exact window denominator for the center and bands.
	r.divisor.SetInt64(int64(opts.Period - opts.DDOF)) // Validated positive variance denominator.
	r.one.SetInt64(1)                                  // Integer successor used only for a nonexact root.
	// Stage 2: establish directed rounding on every reusable interval.
	for _, v := range []*interval{&r.mean, &r.deviation, &r.halfWidth, &r.width, &r.period, &r.multiplier, &r.half, &r.value} {
		v.init() // Preserve independent directed modes across all subsequent writes.
	}
	// Stage 3: prepare immutable per-call factors and exact output range bounds.
	r.period.integer(&r.p)
	r.multiplier.scalar(opts.Multiplier) // Enclose the represented k exactly.
	r.half.scalar(0.5)                   // Exact relative-position origin.
	r.max.SetFloat64(math.MaxFloat64)    // Finite upper range boundary, not an overflow rounding threshold.
	r.min.SetFloat64(-math.MaxFloat64)   // Symmetric lower range boundary.
	return r
}

// prepare encloses H=k*sqrt(Q/(P-DDOF)), using an exact integer square root.
// For F=rootFractionBits and q=P-DDOF, floor(sqrt(floor(Q*2^(2F)/q)))
// equals floor(2^F*sqrt(Q/q)); the next integer is an upper bound unless exact.
//
// Implementation:
//   - Stage 1: Reset the cached radical and enclose exact M and D.
//   - Stage 2: Form the integer radicand, compute its floor root and test exactness.
//   - Stage 3: Scale by 2^-F, multiply by k and double to form the width enclosure.
//
// Inputs:
//   - exact nonconstant m (Q>0) and initialized rounding policy.
//
// Returns:
//   - reusable enclosures of center, deviation, H and 2H; no channel is rounded yet.
//
// Determinism:
//   - integer quotient and root plus fixed directed endpoint operations.
//
// Complexity:
//   - bounded integer and fixed-precision operations per window, with big.Int scratch.
//
// Notes:
//   - for Q>=1 and q<=MaxInt, the chosen root resolution keeps the lower width positive.
//
// AI-Hints:
//   - never derive H or its positivity from displayed bands or rounded variance.
func (r *rounding) prepare(m *moments) {
	// Stage 1: invalidate the previous window radical before replacing its moments.
	r.h2Ready = false
	r.mean.integer(&m.mean)           // M, without division by P or sample-scale rounding.
	r.deviation.integer(&m.deviation) // D, in the same lattice numerator units.
	// Stage 2: compute floor(Q*2^(2F)/q) exactly, then its integer floor square root.
	r.shifted.Lsh(&m.squares, 2*rootFractionBits)
	r.quotient.Quo(&r.shifted, &r.divisor) // Positive integer quotient rounds toward zero, i.e. floor.
	r.root.Sqrt(&r.quotient)               // Exact floor square root of the integer quotient.
	// The lower endpoint is the floor root before restoring the dyadic scale.
	r.halfWidth.lo.SetInt(&r.root)
	// Compare against the original shifted numerator, not the truncated quotient.
	r.square.Mul(&r.root, &r.root).Mul(&r.square, &r.divisor)
	if r.square.Cmp(&r.shifted) != 0 {
		r.root.Add(&r.root, &r.one) // Nonexact root: the next integer is a strict upper bound.
	}
	// Stage 3: the endpoint pair encloses the unscaled root; restore 2^-F and k.
	r.halfWidth.hi.SetInt(&r.root)
	r.halfWidth.scale(-rootFractionBits)                 // Restore the root enclosure scale.
	r.halfWidth.mulPositive(&r.halfWidth, &r.multiplier) // k>0 preserves endpoint ordering.
	r.width.add(&r.halfWidth, &r.halfWidth)              // Double before any binary64 rounding.
}

// band encloses a selected exact band in original observation units.
// It evaluates (M+H)*2^e/P, (M-H)*2^e/P or M*2^e/P before publication.
//
// Implementation:
//   - Stage 1: Select the numerator enclosure, divide by P, scale by 2^e, then certify.
//
// Inputs:
//   - prepared m and one of middleChannel, upperChannel, lowerChannel.
//
// Returns:
//   - nearest-even binary64 band or ErrOverflow for an out-of-range exact band.
//
// Complexity:
//   - bounded O(1) operations including possible exact boundary search.
//
// AI-Hints:
//   - do not compute Upper or Lower by adding a rounded half-width to rounded Middle.
func (r *rounding) band(m *moments, c channel) (float64, error) {
	// Select a numerator in lattice units; all three share the same exact center.
	switch c {
	case upperChannel:
		r.value.add(&r.mean, &r.halfWidth) // Upper numerator M+H.
	case lowerChannel:
		r.value.sub(&r.mean, &r.halfWidth) // Lower numerator M-H, outward across cancellation.
	default:
		r.value.integer(&m.mean) // Middle has no width term.
	}
	// Restore observation units only after the numerator has been formed.
	r.value.divide(&r.value, &r.period)
	r.value.scale(m.exponent) // Restore the dyadic sample unit only for band channels.
	return r.publish(m, c)
}

// percent publishes current relative position using the exact deviation and width.
//
// Implementation:
//   - Stage 1: Enclose D/(2H), add the exact 1/2, then certify or compare exactly.
//
// Inputs:
//   - prepared nonconstant window; width lower endpoint is strictly positive.
//
// Returns:
//   - unclamped nearest-even PercentB or ErrOverflow.
//
// Complexity:
//   - bounded O(1) operations including possible exact fallback.
//
// AI-Hints:
//   - neither x-roundedMiddle nor Upper-Lower is an admissible numerator or denominator.
func (r *rounding) percent(m *moments) (float64, error) {
	// The common factor 2^e/P cancels from deviation divided by width.
	r.value.divide(&r.deviation, &r.width)
	r.value.add(&r.value, &r.half) // Shift the centered position by exactly one half.
	return r.publish(m, percentChannel)
}

// bandwidth publishes relative width with respect to the exact positive center.
//
// Implementation:
//   - Stage 1: Enclose 2H/M and certify without restoring the common lattice scale.
//
// Inputs:
//   - prepared nonconstant m with M>0; caller decides readiness before invocation.
//
// Returns:
//   - nearest-even Bandwidth or ErrOverflow, even if bands themselves fit.
//
// Complexity:
//   - bounded O(1) operations including possible exact fallback.
//
// AI-Hints:
//   - exact positive mean can round to zero; do not test the published Middle.
func (r *rounding) bandwidth(m *moments) (float64, error) {
	// Both quantities share the same positive unit and period scale, which cancel.
	r.value.divide(&r.width, &r.mean)
	return r.publish(m, bandwidthChannel)
}

// publish certifies a binary64 result from the complete outward enclosure.
// An interval that crosses a finite range boundary or a rounding boundary needs exact comparison.
//
// Implementation:
//   - Stage 1: Reject an interval lying strictly outside the finite exact output range.
//   - Stage 2: If entirely inside range, convert both endpoints and compare their bits.
//   - Stage 3: Otherwise resolve the exact radical against binary64 boundaries.
//
// Inputs:
//   - prepared m, selected channel c, and r.value enclosing its exact real value.
//
// Returns:
//   - nearest-even finite binary64 or ErrOverflow; no tolerance or clamping.
//
// Determinism:
//   - fixed endpoint checks, then monotone exact comparisons when necessary.
//
// Complexity:
//   - bounded O(1), with at most 63 search iterations in the exact path.
//
// AI-Hints:
//   - compare bits, not float equality: -0 and +0 encode distinct rounded results.
func (r *rounding) publish(m *moments, c channel) (float64, error) {
	// Stage 1: reject only when the entire enclosure proves an exact range violation.
	if r.value.lo.Cmp(&r.max) > 0 || r.value.hi.Cmp(&r.min) < 0 {
		return 0, ErrOverflow
	}
	// Stage 2: equal nearest-even endpoint bits certify the whole in-range enclosure.
	if r.value.lo.Cmp(&r.min) >= 0 && r.value.hi.Cmp(&r.max) <= 0 {
		lo, _ := r.value.lo.Float64() // Conversion is nearest-even regardless of endpoint operation mode.
		hi, _ := r.value.hi.Float64() // Convert independently; accuracy flags are not interval tests.
		if math.Float64bits(lo) == math.Float64bits(hi) {
			return lo, nil // Monotone nearest-even conversion certifies every value between endpoints.
		}
	}
	// Stage 3: ambiguous rounding or range boundary; compare the algebraic value exactly.
	return r.roundExact(m, c)
}

// radicalSign returns sign(a+b*sqrt(h2)) exactly for nonnegative h2.
// It avoids approximating a radical even when rational and radical terms nearly cancel.
//
// Implementation:
//   - Stage 1: Resolve zero terms and terms of the same sign without squaring.
//   - Stage 2: For opposite signs, compare exact squared magnitudes a^2 and b^2*h2.
//   - Stage 3: Restore the sign of a, including exact equality as zero.
//
// Inputs:
//   - exact rational coefficients a,b and nonnegative radicand h2; read-only.
//
// Returns:
//   - -1, 0 or +1, with no floating-point approximation.
//
// Complexity:
//   - bounded rational operations for the binary64/int-derived domain.
//
// AI-Hints:
//   - squaring before checking signs loses the direction of the comparison.
func radicalSign(a, b, h2 *big.Rat) int {
	// Stage 1: resolve signs before comparing magnitudes.
	sa, sb := a.Sign(), b.Sign()
	if sb == 0 || h2.Sign() == 0 {
		return sa // The radical contribution is exactly zero.
	}
	if sa == 0 || sa == sb {
		return sb // A zero rational term or equal signs cannot cancel.
	}
	// Stage 2: opposite signs permit exact comparison of the squared magnitudes.
	var aa, bb big.Rat
	aa.Mul(a, a)              // Square the rational term exactly.
	bb.Mul(b, b).Mul(&bb, h2) // Square the radical term without evaluating its root.
	return sa * aa.Cmp(&bb)   // Stage 3: restore direction; equal magnitudes cancel exactly.
}

// halfSquared constructs H^2=k^2*Q/(P-DDOF) lazily and exactly.
//
// Implementation:
//   - Stage 1: Convert the original k to a rational, form Q/q, multiply by k twice,
//     then mark the cached radicand as belonging to the current window.
//
// Inputs:
//   - prepared m; prepare has reset cache readiness for this window.
//
// Returns:
//   - borrowed pointer to private rational scratch, valid until the next prepare.
//
// Complexity:
//   - bounded O(1) rational operations; subsequent calls reuse the exact value.
//
// AI-Hints:
//   - never mutate the returned rational or square a rounded H.
func (r *rounding) halfSquared(m *moments) *big.Rat {
	// The cached radicand is valid only until prepare advances to another window.
	if !r.h2Ready {
		var k big.Rat
		k.SetFloat64(r.k)                                 // Exact rational representation of the original binary64 multiplier.
		r.exactH2.SetFrac(&m.squares, &r.divisor)         // Q/(P-DDOF), no square root yet.
		r.exactH2.Mul(&r.exactH2, &k).Mul(&r.exactH2, &k) // Apply the exact multiplier twice.
		r.h2Ready = true                                  // All later comparisons in this window reuse the exact radicand.
	}
	return &r.exactH2
}

// compareBand compares a selected exact band against a rational in original input units.
// It rescales the threshold by the strictly positive factor P*2^-e, preserving sign.
//
// Implementation:
//   - Stage 1: Represent the reciprocal dyadic scale exactly and rescale the target.
//   - Stage 2: Compare M directly for Middle, or use coefficient +1/-1 for Upper/Lower.
//   - Stage 3: Resolve the sign of M-target*P*2^-e +/- sqrt(H^2).
//
// Inputs:
//   - prepared m, a band channel, read-only rational target.
//
// Returns:
//   - -1, 0 or +1 according to exact band ordering relative to target.
//
// Complexity:
//   - bounded rational arithmetic and scratch for fixed machine domains.
//
// AI-Hints:
//   - retain the scale as an exact rational; 2^-e may not fit in float64.
func (r *rounding) compareBand(m *moments, c channel, target *big.Rat) int {
	// Stage 1: prepare independent rational scratch for the transformed threshold.
	var a, b, t, pow big.Rat
	var power big.Int
	// Obtain 2^(-e) without signed-to-unsigned conversions or a float64 scale.
	var scale big.Float
	scale.SetFloat64(1).SetMantExp(&scale, -m.exponent) // Exact power of two with an exponent beyond the binary64 range.
	scale.Rat(&pow)                                     // A power of two has an exact rational representation.
	t.Mul(target, &pow).Mul(&t, pow.SetInt(&r.p))       // Transform target to the numerator grid.
	// Stage 2: subtract the rescaled target from M; Middle has no radical term.
	a.SetInt(&m.mean).Sub(&a, &t)
	if c == middleChannel {
		return a.Sign() // A rational center comparison needs no radical.
	}
	power.SetInt64(1) // Upper uses +H; Lower uses -H.
	if c == lowerChannel {
		power.Neg(&power) // Lower subtracts the positive radical.
	}
	b.SetInt(&power)                             // Coefficient for the signed half-width term.
	return radicalSign(&a, &b, r.halfSquared(m)) // Evaluate the exact sign, including equality.
}

// compare compares the selected exact output with a rational threshold.
// Ratios are compared by multiplying by their strictly positive exact denominator.
//
// Implementation:
//   - PercentB: sign(D+(1-2*target)*H), after multiplication by 2H>0.
//   - Bandwidth: sign(-target*M+2H), after multiplication by M>0.
//   - Bands: delegate to compareBand to restore input-unit scaling.
//
// Inputs:
//   - prepared m, channel c and read-only rational target; derivative domains must hold.
//
// Returns:
//   - -1, 0 or +1 according to exact ordering, not rounded output ordering.
//
// Complexity:
//   - bounded rational operations per comparison.
//
// AI-Hints:
//   - do not cross-multiply Bandwidth when M<=0 or PercentB when Q=0.
func (r *rounding) compare(m *moments, c channel, target *big.Rat) int {
	var a, b, t big.Rat
	switch c {
	case percentChannel:
		// Multiply the comparison by 2H>0, preserving its direction.
		a.SetInt(&m.deviation)
		t.SetInt64(2).Mul(&t, target) // Scale target by the exact denominator factor.
		b.SetInt64(1).Sub(&b, &t)     // Coefficient 1-2*target of H.
	case bandwidthChannel:
		// Multiply the comparison by M>0, preserving its direction.
		a.SetInt(&m.mean).Mul(&a, target).Neg(&a) // Rational term -target*M.
		b.SetInt64(2)                             // Width is twice the half-width radical.
	default:
		return r.compareBand(m, c, target) // Restore input units only for band channels.
	}
	return radicalSign(&a, &b, r.halfSquared(m)) // Evaluate the exact sign, including equality.
}

// roundExact resolves an ambiguous enclosure by comparing exact algebraic values.
// It locates adjacent finite magnitudes using monotone binary64 bit ordering,
// then compares their exact rational midpoint (ties-to-even).
//
// Implementation:
//   - Stage 1: Resolve exact sign and enforce the strict finite range before rounding.
//   - Stage 2: Binary-search nonnegative finite encodings for the greatest value <= |output|.
//   - Stage 3: Compare with the midpoint to choose nearest-even, then restore sign.
//
// Inputs:
//   - prepared m and a defined channel c; no approximate estimate is needed.
//
// Returns:
//   - finite nearest-even binary64, including signed underflow, or ErrOverflow.
//
// Determinism:
//   - at most 63 binary-search iterations plus sign, range and midpoint comparisons.
//
// Complexity:
//   - bounded rational operations and scratch for fixed binary64/int domains;
//     this expensive path is independent of the amount of cancellation in the expression.
//
// Notes:
//   - exact zero is +0; a negative nonzero value can round to -0. Exact magnitude
//     above MaxFloat64 fails even when a rounded conversion alone would return MaxFloat64.
//
// AI-Hints:
//   - do not use an approximate midpoint, epsilon or arbitrary precision ceiling to resolve ties.
func (r *rounding) roundExact(m *moments, c channel) (float64, error) {
	// Stage 1: compare against exact zero, then reduce to a nonnegative magnitude.
	var target big.Rat
	sign := r.compare(m, c, &target)
	if sign == 0 {
		return 0, nil // Exact mathematical zero has canonical positive sign.
	}
	// Each target is fresh or overwritten before reuse; negating it does not mutate moment state.
	compareMagnitude := func(q *big.Rat) int {
		if sign < 0 {
			q.Neg(q) // Compare the negative threshold when the exact output is negative.
		}
		return sign * r.compare(m, c, q) // Reverse ordering for negative outputs.
	}
	// Check the exact range before rounding; endpoint-rounding cannot hide overflow.
	if compareMagnitude(target.SetFloat64(math.MaxFloat64)) > 0 {
		return 0, ErrOverflow
	}
	// Stage 2: search monotonically ordered nonnegative finite binary64 encodings.
	lo, hi := uint64(0), uint64(maxFiniteBits)
	for lo < hi {
		mid := lo + (hi-lo+1)/2 // Upper midpoint ensures progress when two encodings remain.
		if compareMagnitude(target.SetFloat64(math.Float64frombits(mid))) >= 0 {
			lo = mid // This magnitude is no greater than the exact output.
		} else {
			hi = mid - 1 // Discard the too-large encoding and everything above it.
		}
	}
	// Stage 3: compare to the exact midpoint between adjacent magnitudes.
	if lo < maxFiniteBits {
		var upper, two big.Rat
		target.SetFloat64(math.Float64frombits(lo))               // Exact lower neighboring magnitude.
		upper.SetFloat64(math.Float64frombits(lo + 1))            // Exact adjacent upper magnitude.
		target.Add(&target, &upper).Quo(&target, two.SetInt64(2)) // Form exact rational midpoint.
		cmp := compareMagnitude(&target)                          // Rational midpoint, not a binary64 average.
		if cmp > 0 || (cmp == 0 && lo&1 != 0) {
			lo++ // Above midpoint or exact tie with an odd lower encoding: choose the even/upper value.
		}
	}
	// Restore the original sign after magnitude rounding, preserving negative underflow.
	value := math.Float64frombits(lo)
	if sign < 0 {
		value = math.Copysign(value, -1) // Keep negative sign even if the magnitude underflows to zero.
	}
	return value, nil
}
