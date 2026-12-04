// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pairedloss defines the versioned checkpoint boundary.
// This file owns the canonical big-endian PLL1 grammar and atomic restore.
package pairedloss

import (
	"encoding/binary"
	"fmt"
	"math"
)

const (
	stateMagic   = "PLL1"              // Versioned ASCII identity; not a checksum.
	countBytes   = wordBits / byteBits // Full unsigned counter width.
	countOffset  = len(stateMagic)
	modelOffset  = countOffset + countFields*countBytes
	baseOffset   = modelOffset + sumBytes
	stateSize    = baseOffset + sumBytes
	topWordBytes = sumBytes % countBytes // Seven wire bytes of the highest limb.
	topByteBits  = sumBits % byteBits
	topByteMask  = (1 << topByteBits) - 1 // Only three high-byte bits carry magnitude.
)

// MarshalBinary encodes the exact state into a new 586-byte PLL1 frame.
// The frame is deterministic for any ordering of the same admitted rows.
//
// Implementation:
//   - Stage 1: Reject nil receiver.
//   - Stage 2: Write magic, five big-endian counts and two 271-byte unsigned sums.
//   - Stage 3: Return an independent buffer, including canonical leading zeros.
//
// Behavior highlights: preserves continuation even when Summary cannot publish.
// Inputs: stable accumulator, no other buffer or options.
// Returns: caller-owned []byte, nil on failure.
// Errors: ErrInput for nil receiver.
// Determinism: fixed field order and big-endian encoding.
// Complexity: O(W) time and fixed 586-byte output.
// Notes: no checksum, authentication, data identities or configuration manifest.
// AI-Hints: persist the frame with external provenance and integrity metadata.
func (a *Accumulator) MarshalBinary() ([]byte, error) {
	if a == nil {
		return nil, fmt.Errorf("MarshalBinary: %w", ErrInput)
	}
	// Allocate one independent canonical frame; the zero-filled prefix handles padding.
	data := make([]byte, stateSize)
	copy(data, stateMagic)
	for i, c := range a.counts {
		binary.BigEndian.PutUint64(data[countOffset+i*countBytes:], c)
	}
	encodeWide(data[modelOffset:baseOffset], &a.model)
	encodeWide(data[baseOffset:], &a.base)
	return data, nil
}

// encodeWide writes lower complete words and the seven-byte highest word.
// The caller supplies the exact wire width and an admitted magnitude. O(W) time, O(1) scratch.
func encodeWide(dst []byte, w *wide) {
	var top [countBytes]byte
	binary.BigEndian.PutUint64(top[:], w[sumWords-1])
	copy(dst, top[countBytes-topWordBytes:])
	for i := 0; i < sumWords-1; i++ {
		end := sumBytes - i*countBytes
		binary.BigEndian.PutUint64(dst[end-countBytes:end], w[i])
	}
}

// decodeWide reads an admitted fixed-width magnitude without retaining the input.
// The high padding was checked before this call. O(W) time and O(W) result storage.
func decodeWide(src []byte) (w wide) {
	var top [countBytes]byte
	copy(top[countBytes-topWordBytes:], src[:topWordBytes])
	w[sumWords-1] = binary.BigEndian.Uint64(top[:])
	for i := 0; i < sumWords-1; i++ {
		end := sumBytes - i*countBytes
		w[i] = binary.BigEndian.Uint64(src[end-countBytes : end])
	}
	return w
}

// validCounts enforces exact feasibility of the three availability marginals.
// Subtracting P gives residual universe S-P with no triple intersection.
// All comparisons are exact even when A+M+B or 2*S+P exceeds uint64. O(1).
func validCounts(c [countFields]uint64) bool {
	s, p := c[countScheduled], c[countPaired]
	a, m, b := c[countActual], c[countModel], c[countBaseline]
	if p > a || p > m || p > b || a > s || m > s || b > s {
		return false
	}
	// A+M+B <= 2S+P is equivalent to A-P <= (S-M)+(S-B).
	// Compare by subtraction to avoid overflowing either original sum.
	left, gap := a-p, s-m
	return left <= gap || left-gap <= s-b
}

// UnmarshalBinary validates and atomically replaces the exact continuation state.
// A successful restore is independent of all subsequent input-buffer mutation.
//
// Implementation:
//   - Stage 1: Check receiver, exact length, magic, counts and high padding bits.
//   - Stage 2: Decode into a private candidate; verify each exact sum <= P*2*MaxFloat64.
//   - Stage 3: Replace the receiver only when all checks succeed.
//
// Behavior highlights: zero-pair frames require both sums zero by the same bound.
// Inputs: data is a borrowed read-only 586-byte PLL1 frame.
// Returns: nil after commit; previous state unchanged on any failure.
// Errors: ErrInput for nil receiver; ErrState for any invalid frame.
// Determinism: length/magic, counts, padding, model/base bound check order.
// Complexity: O(W) time and scratch, no retained input buffer.
// Notes: structural validation does not prove authenticity or row provenance.
// AI-Hints: reject unknown versions; never restore by replaying rounded means.
func (a *Accumulator) UnmarshalBinary(data []byte) error {
	if a == nil {
		return fmt.Errorf("UnmarshalBinary: %w", ErrInput)
	}
	// Short-circuit length admission before slicing the magic or any count field.
	if len(data) != stateSize || string(data[:countOffset]) != stateMagic {
		return fmt.Errorf("UnmarshalBinary length/magic: %w", ErrState)
	}
	// Decode into a detached candidate; every subsequent failure preserves the receiver.
	var next Accumulator
	for i := range next.counts {
		next.counts[i] = binary.BigEndian.Uint64(data[countOffset+i*countBytes:])
	}
	if !validCounts(next.counts) {
		return fmt.Errorf("UnmarshalBinary counts: %w", ErrState)
	}
	// Reject noncanonical high bits before converting the magnitudes.
	if data[modelOffset]&^byte(topByteMask) != 0 || data[baseOffset]&^byte(topByteMask) != 0 {
		return fmt.Errorf("UnmarshalBinary padding: %w", ErrState)
	}
	next.model = decodeWide(data[modelOffset:baseOffset])
	next.base = decodeWide(data[baseOffset:])
	// Exact integer bound also excludes nonzero losses when P=0.
	bound := magnitude(math.MaxFloat64)
	bound.add(&bound)
	bound.mulCount(next.counts[countPaired])
	if next.model.cmp(&bound) > 0 || next.base.cmp(&bound) > 0 {
		return fmt.Errorf("UnmarshalBinary loss sum: %w", ErrState)
	}
	// Publish only the fully validated numeric candidate.
	*a = next
	return nil
}
