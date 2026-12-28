// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package firstpassage

// distance is exact after signed ordering has established later >= earlier.
// Unsigned subtraction modulo 2^64 represents even the full signed interval.
func distance(later, earlier int64) uint64 { return uint64(later) - uint64(earlier) }

// nextTick advances only from a proven nonfinal aligned coordinate. Window admission
// guarantees remaining unsigned distance >= Step, so the signed sum is representable.
// Neither caller invokes this function at End.
func nextTick(at int64, w Window) int64 { return at + w.Step }
