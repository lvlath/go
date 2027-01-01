// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package clockbounds defines sentinel-first failures for atomic estimates.
// This file separates input violations from valid evidence classifications.
package clockbounds

import "errors"

var (
	// ErrNilContext identifies an absent context interface at call admission.
	// It precedes options and probe inspection; typed-nil implementations are unsupported.
	ErrNilContext = errors.New("clockbounds: nil context")
	// ErrOptions identifies a policy field outside the admitted domain.
	// It is checked before the resource budget and any probe coordinates.
	// EstimateAt validates the replacement cutoff, not the ignored original AtNS.
	ErrOptions = errors.New("clockbounds: invalid bounds")
	// ErrProbe identifies malformed timestamp coordinates or quantization.
	// Shape errors precede availability and order errors within the same row.
	ErrProbe = errors.New("clockbounds: invalid clocks")
	// ErrOrder identifies zero/non-increasing sequence or decreasing availability.
	// Original order is mandatory; no sort or deduplication repairs the input.
	ErrOrder = errors.New("clockbounds: unsupported order")
	// ErrFuture identifies evidence not yet available at the decision cutoff.
	// It is checked before order and filtering, including for stale or slow probes.
	ErrFuture = errors.New("clockbounds: unavailable probe")
	// ErrResource identifies a complete input count greater than MaxProbes.
	// No probe is examined or wide workspace prepared on this admission failure.
	ErrResource = errors.New("clockbounds: probe limit exceeded")
	// ErrRange identifies a nonrepresentable final signed endpoint.
	// It never rejects a wide intermediate merely for exceeding int64.
	// Width is not a published field; a representable pair can have a wide difference.
	ErrRange = errors.New("clockbounds: endpoint out of range")
)
