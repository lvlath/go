// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package pivots defines bounded circular storage for the comparison kernel.
// This file implements monotone extrema queues with exact front multiplicities.
package pivots

// ring stores a contiguous logical sequence in circular, reusable storage.
// The owner admits capacity before append; offsets are always within capacity.
//
// Implementation:
//   - Translate chronological offsets into physical slots without overflowing int.
//   - Grow geometrically through reserve, copying only the currently live sequence.
//   - Remove logical ends without advancing a slice base or retaining an old array.
//
// Behavior highlights:
//   - The zero value has no allocated storage and is logically empty.
//   - The kernel instantiates only pointer-free float64 and point elements.
//
// Complexity: O(capacity) storage, O(1) indexing and end updates; growth O(size+capacity).
// Notes: private single-owner container; callers establish every capacity/index precondition.
// AI-Hints: do not replace the ring with front-reslicing or full-window shifting.
type ring[T any] struct {
	data []T // Allocated physical slots, including unused reusable slots.
	head int // Physical position of the oldest live entry.
	size int // Number of live entries in chronological order.
}

// position translates a logical offset into its physical slot.
// Subtraction before addition avoids potentially overflowing head+offset.
//
// Inputs: offset is a nonnegative admitted logical offset; the ring has storage.
// Returns: an index in [0,len(data)); offset==len(data) may wrap for a head advance.
// Determinism: wrap once at the physical array boundary.
// Complexity: Time O(1), Space O(1).
func (r *ring[T]) position(offset int) int {
	remaining := len(r.data) - r.head // Distance from the head to the array end.
	if offset >= remaining {
		return offset - remaining // Wrapped offset, without evaluating head+offset.
	}
	return r.head + offset // The non-wrapping branch proves the sum fits.
}

// at reads one live entry in chronological rather than physical array order.
// The kernel supplies offsets within [0,size), so no user input reaches indexing.
//
// Returns: an independent scalar or point value; no storage alias.
// Complexity: Time O(1), Space O(1).
func (r *ring[T]) at(offset int) T {
	return r.data[r.position(offset)]
}

// reserve installs a previously admitted capacity, preserving every live value.
// Copying chronological order resets the physical head and discards old storage.
//
// Implementation:
//   - Stage 1: reuse identical capacity without copying or allocating.
//   - Stage 2: allocate admitted slots, then copy the live sequence in logical order.
//   - Stage 3: replace storage and reset head to zero without changing size.
//
// Inputs: capacity is at least size and was checked before any allocation.
// Complexity: Time O(capacity+size), Space O(capacity) during growth; O(1) on reuse.
// Notes: old and new arrays coexist while copying; neither escapes the owning stream.
func (r *ring[T]) reserve(capacity int) {
	if capacity == len(r.data) {
		return // Steady-state path: no allocation and no redundant copy.
	}
	data := make([]T, capacity)
	for i := 0; i < r.size; i++ {
		data[i] = r.at(i) // Wrapped old storage is flattened into chronological order.
	}
	r.data, r.head = data, 0
}

// append writes the next chronological entry into a free slot.
// Capacity is admitted by the caller before any state transition.
//
// Inputs: v is the scalar or point to retain; size<len(data).
// Complexity: Time O(1), Space O(1); no allocation.
func (r *ring[T]) append(v T) {
	r.data[r.position(r.size)] = v
	r.size++ // Publish the new logical length only after writing its payload.
}

// popFront retires the oldest live element without moving any other entry.
// The freed physical slot remains available for subsequent appends.
//
// Inputs: a nonempty ring; storage is retained, not returned.
// Complexity: Time O(1), Space O(1).
func (r *ring[T]) popFront() {
	r.head = r.position(1)
	r.size--
}

// popBack removes the newest live entry without changing the head.
// It is used only on nonempty queues during strict dominance pruning.
//
// Complexity: Time O(1), Space O(1).
func (r *ring[T]) popBack() {
	r.size--
}

// clear retires every live entry while retaining reusable physical storage.
// No reference-bearing elements are used, so clearing each slot is unnecessary.
//
// Complexity: Time O(1), Space O(1); retained capacity is unchanged.
func (r *ring[T]) clear() {
	r.head, r.size = 0, 0
}

// point binds one admitted scalar to its original observation coordinate.
// Both fields survive monotone pruning together; neither is a ring offset.
// Complexity: constant-size value with no references.
type point struct {
	index int64   // Original absolute index, including masked positions.
	value float64 // Finite observation with canonical positive zero.
}

// monotone stores extrema candidates in chronological order with monotone values.
// Equal values survive separately, and count is the exact equal-value front run.
//
// Behavior highlights:
//   - Maximum queue values are nonincreasing; minimum values are nondecreasing.
//   - A nonempty queue has count>=1; an empty queue has count==0.
//   - Each index appears at most once in a given queue.
//
// Complexity: O(W) storage; O(1) amortized insertion and expiration.
// AI-Hints: a deque for window maxima alone may remove equal values; pivots cannot.
type monotone struct {
	q     ring[point] // Candidate indices in ascending chronological order.
	count int         // Number of entries tied at the current front value.
}

// push inserts a new candidate after removing only strictly dominated suffix points.
// Equal values must remain so front multiplicity proves strict uniqueness.
//
// Implementation:
//   - Stage 1: prune strictly weaker newest points, preserving ties and stronger points.
//   - Stage 2: initialize or extend the front run only when the new value is extremal.
//   - Stage 3: append the new point in chronological order.
//
// Inputs: p is a finite canonical point with increasing index; maximum selects
// nonincreasing (true) or nondecreasing (false) order for this queue.
// Returns: updated queue and exact front run; capacity was admitted by the owner.
// Determinism: strict domination, equality preserved, input order retained.
// Complexity: Time O(1) amortized, O(W) worst-case pruning; Space O(1) additional.
// AI-Hints: changing >=/<= to strict >/< in the stop condition destroys plateau evidence.
func (d *monotone) push(p point, maximum bool) {
	// A later strictly stronger point outlives a weaker point in every future window.
	for d.q.size > 0 {
		last := d.q.at(d.q.size - 1).value
		if (maximum && last >= p.value) || (!maximum && last <= p.value) {
			break // Preserve equal values, not just the numeric extreme.
		}
		d.q.popBack() // This discarded point can never again be a window extreme.
	}
	if d.q.size == 0 {
		d.count = 1 // All prior candidates were dominated, or the queue was empty.
	} else if d.q.at(0).value == p.value {
		d.count++ // Monotonicity guarantees the matching front run remains contiguous.
	}
	// Otherwise, the existing front run is unaffected by removal of weaker suffix points.
	d.q.append(p)
}

// expire removes an outgoing observation if it survived strict dominance pruning.
// A new front multiplicity is counted only when the preceding front run disappears.
//
// Implementation:
//   - Stage 1: skip an already-pruned outgoing index.
//   - Stage 2: retire the front and decrement its exact multiplicity.
//   - Stage 3: if another value becomes extremal, count its contiguous equal run once.
//
// Inputs: index is the oldest original coordinate of the just-confirmed window.
// Returns: queue restricted to the W-1 observations eligible for future windows.
// Determinism: expiration is by original index, not by value or physical offset.
// Complexity: O(1) amortized, O(W) worst-case front scan, O(1) auxiliary space.
// Notes: each point can enter a newly counted front run at most once before removal.
// AI-Hints: rescanning the front run on every step would make constant series quadratic.
func (d *monotone) expire(index int64) {
	if d.q.size == 0 || d.q.at(0).index != index {
		return // The outgoing observation was already dominated or the queue is empty.
	}
	d.q.popFront()
	d.count--
	if d.count != 0 || d.q.size == 0 {
		return // The same extreme survives, or there is no next extreme.
	}
	front := d.q.at(0).value
	for d.count < d.q.size && d.q.at(d.count).value == front {
		d.count++ // Monotone order makes all ties with the new extreme contiguous.
	}
}

// uniqueAt proves strict extremality at the designated candidate coordinate.
// Both uniqueness and identity are necessary: a unique extremum elsewhere is not a pivot now.
//
// Inputs: index is the one candidate eligible at the current confirmation index.
// Returns: true exactly when the front run has one entry and its index matches.
// Complexity: Time O(1), Space O(1); short-circuiting protects empty queues.
func (d *monotone) uniqueAt(index int64) bool {
	return d.count == 1 && d.q.at(0).index == index
}

// clear retires every queue point and resets front multiplicity together.
// A new valid run must begin without any candidate from before the gap.
//
// Complexity: Time O(1), Space O(1); backing memory remains reusable.
func (d *monotone) clear() {
	d.q.clear()
	d.count = 0
}
