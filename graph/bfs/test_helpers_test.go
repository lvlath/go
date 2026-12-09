// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package bfs_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/lvlath/go/graph/core"
)

// AI-HINTS (file):
//   - Explicit comparisons give better error messages and avoid hiding mismatches.
//   - Use errors.Is for error protocol checks; never compare error strings.
//   - Keep helpers small and deterministic; they must not allocate in hot loops (tests are OK, but stay disciplined).

func mustNoError(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

func mustErrorIs(t *testing.T, err error, sentinel error) {
	t.Helper()
	if err == nil {
		t.Fatalf("expected error %v, got nil", sentinel)
	}
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected errors.Is(err, %v)=true, got err=%v", sentinel, err)
	}
}

func mustEqualSlice(t *testing.T, got, want []string) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("slice length mismatch: got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("slice mismatch at index %d: got=%q want=%q got=%v want=%v", i, got[i], want[i], got, want)
		}
	}
}

func mustEqualIntMap(t *testing.T, got, want map[string]int) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("map length mismatch: got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}

	for k, wantV := range want {
		gotV, ok := got[k]
		if !ok {
			t.Fatalf("map missing key %q: got=%v want=%v", k, got, want)
		}
		if gotV != wantV {
			t.Fatalf("map value mismatch for key %q: got=%d want=%d got=%v want=%v", k, gotV, wantV, got, want)
		}
	}

	for k := range got {
		if _, ok := want[k]; !ok {
			t.Fatalf("map has unexpected key %q: got=%v want=%v", k, got, want)
		}
	}
}

func mustEqualBoolMap(t *testing.T, got, want map[string]bool) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("map length mismatch: got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}

	for k, wantV := range want {
		gotV, ok := got[k]
		if !ok {
			t.Fatalf("map missing key %q: got=%v want=%v", k, got, want)
		}
		if gotV != wantV {
			t.Fatalf("map value mismatch for key %q: got=%t want=%t got=%v want=%v", k, gotV, wantV, got, want)
		}
	}

	for k := range got {
		if _, ok := want[k]; !ok {
			t.Fatalf("map has unexpected key %q: got=%v want=%v", k, got, want)
		}
	}
}

func mustEqualStringMap(t *testing.T, got, want map[string]string) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("map length mismatch: got=%d want=%d got=%v want=%v", len(got), len(want), got, want)
	}

	for k, wantV := range want {
		gotV, ok := got[k]
		if !ok {
			t.Fatalf("map missing key %q: got=%v want=%v", k, got, want)
		}
		if gotV != wantV {
			t.Fatalf("map value mismatch for key %q: got=%q want=%q got=%v want=%v", k, gotV, wantV, got, want)
		}
	}

	for k := range got {
		if _, ok := want[k]; !ok {
			t.Fatalf("map has unexpected key %q: got=%v want=%v", k, got, want)
		}
	}
}

func mustEqualBool(t *testing.T, got, want bool, format string, args ...any) {
	t.Helper()
	if got != want {
		t.Fatalf(format, args...)
	}
}

func mustPanicFree(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("unexpected panic: %v", r)
		}
	}()
	fn()
}

func mustFmt(t *testing.T, format string, args ...any) string {
	t.Helper()
	return fmt.Sprintf(format, args...)
}

// coverageEdgeWeight is the required stored weight of an unweighted graph edge.
const coverageEdgeWeight = 0

// mustCoverageGraph constructs a graph without silently accepting a setup error.
// A rejected configuration invalidates every subsequent mathematical assertion.
// Implementation:
//   - Stage 1: Invoke the public graph constructor with the requested policies.
//   - Stage 2: Validate construction and publish the graph to the test.
//
// Behavior highlights:
//   - Setup errors are fatal in the owning test goroutine.
//
// Inputs:
//   - t: owning test; opts: explicit graph construction policies.
//
// Returns:
//   - *core.Graph: non-nil graph with the requested configuration.
//
// Errors:
//   - Terminates the test if construction fails or the graph is nil.
//
// Determinism:
//   - Preserves option application order.
//
// Complexity:
//   - Time and space follow core.NewGraph and the supplied options.
//
// Notes:
//   - Invoke only in the owning test goroutine.
//
// AI-Hints:
//   - Never discard a constructor error when creating a test fixture.
func mustCoverageGraph(t *testing.T, opts ...core.GraphOption) *core.Graph {
	t.Helper()                       // Attribute setup failures to the caller.
	g, err := core.NewGraph(opts...) // Apply exactly the requested graph policies.
	mustNoError(t, err)              // Reject invalid fixtures before traversal.
	mustEqualBool(t, g != nil, true, "graph constructor returned nil")
	return g // Transfer the validated fixture to the caller.
}

// coverageCancelContext triggers real context cancellation at a selected Done call.
// It preserves the context.Context contract while making a kernel checkpoint
// reproducible without timers, topology mutation, or background goroutines.
// AI-Hints:
//   - The checkpoint number is a white-box fixture detail, not a public BFS law.
//   - Done must always return the same underlying channel; Err must agree with it.
type coverageCancelContext struct {
	context.Context                    // Delegate Deadline, Err, and Value to the real context.
	cancel          context.CancelFunc // Close the underlying context through its public API.
	mu              sync.Mutex         // Serialize Done calls, including calls from multiple goroutines.
	remaining       int                // Number of Done observations before cancellation.
}

// newCoverageCancelContext creates a context that cancels at the at-th Done call.
// The caller owns the cancellation function and must release it after the test.
// Inputs:
//   - at: positive, one-based checkpoint index.
//
// Returns:
//   - *coverageCancelContext: fresh context with independent checkpoint state.
//
// Complexity:
//   - Time O(1), Space O(1).
//
// AI-Hints:
//   - Derive the checkpoint from the fixture and actual cancellation boundaries.
func newCoverageCancelContext(at int) *coverageCancelContext {
	ctx, cancel := context.WithCancel(context.Background()) // Use standard cancellation semantics.
	return &coverageCancelContext{Context: ctx, cancel: cancel, remaining: at}
}

// Done advances the deterministic checkpoint and returns the real cancellation channel.
// Every call returns the same channel, and cancellation is synchronous at the target.
// Implementation:
//   - Stage 1: Lock and decrement the remaining checkpoint count.
//   - Stage 2: Cancel exactly when the count reaches zero.
//   - Stage 3: Return the underlying context channel.
//
// Complexity:
//   - Time O(1), Space O(1) for this context without children.
//
// AI-Hints:
//   - Do not synthesize Err independently of the returned channel.
func (c *coverageCancelContext) Done() <-chan struct{} {
	c.mu.Lock()         // Protect checkpoint state against simultaneous observations.
	defer c.mu.Unlock() // Release the lock before handing the channel to the caller.
	if c.remaining > 0 {
		c.remaining-- // Advance one cancellation checkpoint.
		if c.remaining == 0 {
			c.cancel() // Close the real Done channel before select evaluates it.
		}
	}
	return c.Context.Done() // Preserve channel identity and standard Err semantics.
}

// Verify that the checkpoint fixture satisfies the public context interface.
var _ context.Context = (*coverageCancelContext)(nil)
