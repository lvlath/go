// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// File api_test.go protects facade parity and conflicting-error precedence.
// Wrapper calls must never bypass canonical validation or introduce their own mathematics.

package cvd_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/market/cvd"
)

// TestCVD_WrapperParity compares both policy wrappers with the full canonical artifact.
// Every supported method and meaningful failure class is exercised through each wrapper.
func TestCVD_WrapperParity(t *testing.T) {
	ctx := context.Background()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	for _, mode := range []struct {
		name    string
		policy  cvd.UnknownPolicy
		compute func(context.Context, []cvd.Trade, []bool, cvd.Method) (*cvd.Result, error)
	}{{"strict", cvd.RejectUnknown, cvd.ComputeStrict}, {"tracked", cvd.TrackUnknown, cvd.ComputeTracked}} {
		t.Run(mode.name, func(t *testing.T) {
			for _, method := range []cvd.Method{cvd.ExchangeAggressor, cvd.QuoteClassified, cvd.TickRule, cvd.IntrabarProxy} {
				for _, ts := range [][]cvd.Trade{nil, {}, {trade(cvd.Buy, 0), trade(cvd.Sell, 1<<63), trade(cvd.Buy, math.MaxInt64)}, {trade(cvd.Unknown, 0)}, {trade(cvd.Unknown, 4), trade(cvd.Buy, 3)}} {
					r := anchors(len(ts))
					want, wantErr := cvd.Compute(ctx, ts, r, cvd.Options{Method: method, UnknownPolicy: mode.policy})
					got, err := mode.compute(ctx, ts, r, method)
					if wantErr != nil {
						if !got.IsNil() || !errors.Is(err, cvd.ErrSide) || !errors.Is(wantErr, cvd.ErrSide) {
							t.Fatalf("method=%d got=%v/%v want=%v", method, got, err, wantErr)
						}
						continue
					}
					if err != nil {
						t.Fatal(err)
					}
					equal(t, got, want)
				}
			}
			for _, tc := range []struct {
				name   string
				ctx    context.Context
				ts     []cvd.Trade
				reset  []bool
				method cvd.Method
				want   error
			}{
				{"nil-context", nil, nil, nil, 0, cvd.ErrNilContext},
				{"canceled", canceled, nil, nil, 0, context.Canceled},
				{"method", ctx, nil, nil, 0, cvd.ErrInvalidOption},
				{"shape", ctx, []cvd.Trade{trade(cvd.Buy, 1)}, nil, cvd.TickRule, cvd.ErrShape},
				{"anchor", ctx, []cvd.Trade{trade(cvd.Buy, 1)}, []bool{false}, cvd.TickRule, cvd.ErrAnchor},
				{"side", ctx, []cvd.Trade{trade(255, math.MaxUint64)}, anchors(1), cvd.TickRule, cvd.ErrSide},
				{"delta", ctx, []cvd.Trade{trade(cvd.Buy, 1<<63)}, anchors(1), cvd.TickRule, cvd.ErrOverflow},
				{"prefix", ctx, []cvd.Trade{trade(cvd.Buy, math.MaxInt64), trade(cvd.Buy, 1)}, anchors(2), cvd.TickRule, cvd.ErrOverflow},
			} {
				t.Run(tc.name, func(t *testing.T) {
					got, err := mode.compute(tc.ctx, tc.ts, tc.reset, tc.method)
					if !got.IsNil() || !errors.Is(err, tc.want) {
						t.Fatalf("got=%v/%v want=%v", got, err, tc.want)
					}
					fail(tc.ctx, t, tc.ts, tc.reset, cvd.Options{Method: tc.method, UnknownPolicy: mode.policy}, tc.want)
				})
			}
		})
	}
	got, err := cvd.ComputeTracked(ctx, []cvd.Trade{trade(cvd.Unknown, math.MaxUint64), trade(cvd.Unknown, 1)}, anchors(2), cvd.QuoteClassified)
	if !got.IsNil() || !errors.Is(err, cvd.ErrOverflow) {
		t.Fatalf("tracked unknown overflow: %v %v", got, err)
	}
}

// TestCVD_ErrorPrecedence deliberately combines conflicting input defects.
// The structural checks precede scanning; the first record failure precedes any later failure.
func TestCVD_ErrorPrecedence(t *testing.T) {
	ctx := context.Background()
	bad := []cvd.Trade{trade(255, math.MaxUint64)}
	for _, tc := range []struct {
		name   string
		trades []cvd.Trade
		reset  []bool
		opts   cvd.Options
		want   error
	}{
		{"options-before-shape", bad, nil, cvd.Options{}, cvd.ErrInvalidOption},
		{"policy-before-anchor", bad, []bool{false}, cvd.Options{Method: cvd.TickRule, UnknownPolicy: 255}, cvd.ErrInvalidOption},
		{"shape-before-anchor", bad, []bool{false, false}, track, cvd.ErrShape},
		{"anchor-before-side", bad, []bool{false}, track, cvd.ErrAnchor},
		{"side-before-delta", bad, anchors(1), track, cvd.ErrSide},
		{"earlier-delta-before-side", []cvd.Trade{trade(cvd.Buy, 1<<63), bad[0]}, anchors(2), track, cvd.ErrOverflow},
		{"earlier-prefix-before-side", []cvd.Trade{trade(cvd.Buy, math.MaxInt64), trade(cvd.Buy, 1), bad[0]}, anchors(3), track, cvd.ErrOverflow},
		{"earlier-side-before-overflow", []cvd.Trade{bad[0], trade(cvd.Buy, 1<<63)}, anchors(2), track, cvd.ErrSide},
		{"strict-unknown-before-bounds", []cvd.Trade{trade(cvd.Unknown, math.MaxUint64)}, anchors(1), cvd.Options{Method: cvd.ExchangeAggressor}, cvd.ErrSide},
	} {
		t.Run(tc.name, func(t *testing.T) { fail(ctx, t, tc.trades, tc.reset, tc.opts, tc.want) })
	}
}
