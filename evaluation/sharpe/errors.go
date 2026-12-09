// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package sharpe defines stable failure categories for batch Sharpe evaluation.
// Sentinels distinguish invalid inputs from an unrepresentable required output.
package sharpe

import "errors"

// ErrNilContext identifies a missing context interface at the first validation gate.
// It precedes options, shape and data checks; pass an actual non-nil context.
var ErrNilContext = errors.New("sharpe: nil context")

// ErrShape identifies unequal input lengths after context and policy validation.
// A missing nonempty risk-free counterpart is not an implied zero rate.
var ErrShape = errors.New("sharpe: unequal input lengths")

// ErrInvalidOption identifies a DDOF outside {0,1} or a negative/nonfinite K.
// It is checked before shape and observations, including for empty inputs.
var ErrInvalidOption = errors.New("sharpe: invalid option")

// ErrNonFinite identifies NaN or either infinity in an input observation.
// Finite signed values are allowed; undefined status never masks invalid input.
var ErrNonFinite = errors.New("sharpe: nonfinite input")

// ErrOverflow identifies an exact required output magnitude above MaxFloat64.
// This includes requested annualization; intermediate excess/moments alone cannot cause it.
// Classify with errors.Is and do not use an unavailable partial result.
var ErrOverflow = errors.New("sharpe: output overflow")
