<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/pivots.md
  Package reference: github.com/lvlath/go/timeseries/pivots
  Purpose: mathematical contract, implementation and causal integration guide.
  Contract status: v1; exported Go API and package charter define behavior.
  Scope: scalar closed observations, strict extrema, validity, replay, resource admission.
-->

# pivots - confirmed local extrema

[Go reference](https://pkg.go.dev/github.com/lvlath/go/timeseries/pivots) · [Package charter](../timeseries/pivots/doc.go) · [Executable examples](../timeseries/pivots/example_test.go) · [Replay scenario](../examples/market_structure_surveillance.go)

## 1. What and why

Detect structural swing highs and lows without backdating the time of knowledge.
One detector consumes one chronological scalar series of closed observations in a
fixed unit. Separate high, low, close and indicator curves require separate
runs. Applications own the time grid, actual source availability, instrument,
feed revision, observation units and session policy. This is not a trading rule,
calendar engine, missing-value imputer, global extremum, prominence filter,
zigzag or double-turn recognizer. A confirmed pivot is a geometric fact about a
specified window, not a forecast or a fill.

```text
closed observations -> series/grid/mask -> pivots -> Event ledger
                                                      |
                           Index: historical location |
                     KnownAt: first eligible index    |
                                                      v
                          caller-side pattern / S/R / risk policy
```

The arrows denote data composition, not mandatory imports. The package uses
only the Go standard library.

## 2. Mathematical contract

For positive integer shoulders L=Left and R=Right:

$$
W=L+R+1,\qquad i=j-R,\qquad A_i=\{i-L,\ldots,i+R\}.
$$

At arrival j, the candidate exists only if j >= W-1 and every observation in
A_i is valid. With mask m, omitted mask means m[k]=true everywhere.

$$
\mathrm{Peak}(i)\iff\left(\bigwedge_{k\in A_i}m_k\right)\land
\left(\forall k\in A_i\setminus\{i\}:x_i>x_k\right).
$$

$$
\mathrm{Trough}(i)\iff\left(\bigwedge_{k\in A_i}m_k\right)\land
\left(\forall k\in A_i\setminus\{i\}:x_i<x_k\right).
$$

Both use exact order of finite representable float64 values, without epsilon or
arithmetic on prices. Both zeros compare equal and are published as +0. Negative,
subnormal and extreme finite values are admitted. A duplicate of the candidate
anywhere in the window invalidates its strict-extremum classification. Equal
values among non-candidate neighbors do not by themselves invalidate it.

$$
\mathrm{Index}=i,\qquad \mathrm{KnownAt}=i+R=j.
$$

```text
 L=2, R=2, W=5
 observation    0    1    2    3    4    5
 value          1    3    7    5    4    ?
                [ left | ^ | right ]    future
                         i         j
 at j=3: no event; at j=4: Peak(Index=2,KnownAt=4,Value=7)
```

At most one event per arrival. The first W-1 observations are warm-up; an
incomplete right edge remains unconfirmed. No Flush or synthetic observations.

| Input | Shoulders | Event ledger (Kind, Index, KnownAt, Value) |
|---|---|---|
| [1,3,2,0,4] | 1/1 | Peak(1,2,3), Trough(3,4,0) |
| [1,3] | 1/1 | empty |
| [1,3,3,2] | 1/1 | empty |
| [0,1,3,2,2] | 2/1 | Peak(2,3,3) |
| [1,3,gap,1,3,0] | 1/1 | Peak(4,5,3) |
| [-tiny,-0,-tiny] | 1/1 | Peak(1,2,+0) |

A gap consumes a real index. It clears the valid suffix and both queues; a
complete new valid window must accumulate. A gap payload can be any float64 bit
pattern, even NaN or Inf. Do not remove gap rows or infer a calendar inside the
kernel. If a weekend is excluded by the application's observation grid, no
implicit gap is inserted by this package; use an explicit false flag when a
continuity break is part of the feature definition.

## 3. Public API

```go
opts := pivots.Options{Left: 2, Right: 1}
r, err := pivots.DetectResult(ctx, observations, valid, opts)
```

| Symbol | Contract |
|---|---|
| `Options{Left,Right int}` | Positive shoulders, checked sum fits int and int64; zero options invalid. |
| `Kind` | uint8: Peak=1, Trough=2, zero only for absent event. |
| `Event{Kind,Index,KnownAt,Value}` | Zero-based int64 coordinates, finite canonical value. |
| `DetectResult` | Canonical batch, detached *Result and non-nil Events on success. |
| `Detect` | Slice projection of DetectResult, same math and errors. |
| `Result.IsNil` | Pointer-presence check, not an emptiness/readiness test. |
| `New` | Validated single-owner stream with Next=0; lazy storage. |
| `Stream.Push` | Event,ok,error; ok true only for confirmed candidate now. |
| `Stream.Snapshot` | Detached version-1 continuation state. |
| `Stream.Restore` | Validate, rebuild, commit; no event emission. |

Inputs are read-only for a call and not retained. Returned Events and Tail are
caller-owned; changing either cannot affect any other run. Nil/zero stream Push
and Restore return ErrState; Snapshot returns zero State. Construct with New;
do not copy a configured Stream by value or share one across concurrent writers.
Independent streams and read-only batches can run concurrently.

## 4. Engine and complexity

Maintain one nonincreasing and one nondecreasing deque of (index,value) points.
Delete only strictly dominated points from the back. A newer strictly dominating
point outlives the old one, so the latter cannot be a future window extremum.
Equal points remain distinct. At each queue front maintain the exact length of
its equal run. A candidate is a strict extremum precisely when its index is the
front index and the run length is one. On expiration of the final point of a
front run, count the new front run once. Each point can enter a counted front
run at most once, so even alternating plateaus and long equal runs have linear
aggregate work. Circular storage avoids pinning consumed prefixes.

```text
accept(j,x,valid):
  if not valid: clear both deques and tail; advance j; return absent
  admit all required capacities before mutation
  canonicalize zero; insert into both queues with strict dominance pruning
  if tail has W-1 observations:
      i = j-Right
      if max front index == i and multiplicity == 1: event = Peak(i,j,x_i)
      else if min front index == i and multiplicity == 1: event = Trough(i,j,x_i)
      expire index j-(W-1) in both queues; pop oldest tail value
  append current value to tail; advance j; return event or absent
```

Batch validates all input before computation, including when n<W. If n<W, it
returns empty without allocating a window. Otherwise it uses the same kernel as
Push. Each point enters and exits each deque at most once; each front-run scan
is charged to points that become front candidates. Geometrically grown rings
copy O(n) total elements, and geometric event storage copies O(e) elements.

| Operation | Time | Storage |
|---|---|---|
| New | O(1) | O(1), no W-sized buffer |
| Detect/DetectResult | O(n+e) | O(min(W,n)) auxiliary + O(e) output |
| Push | amortized O(1), worst-case O(W) | O(min(W,n)) retained after n observations |
| Snapshot | O(m) | O(m) detached, m<=W-1 |
| Restore | O(m) | O(m) new storage; old+new coexist before commit |

After sufficient capacities have been reached for the input regime, Push has
zero allocations; later changes of regime can still grow a ring that has not
reached its maximum. Capacity is checked before multiplication/allocation;
per-element payload sizes are conservative across supported architectures.
Runtime OOM is not a recoverable sentinel or an OS-memory-budget guarantee.
Gaps reset logical state in O(1) while retaining reusable scalar backing buffers.
The algorithm does not promise bounded single-call real-time latency.

## 5. Errors and cancellation

Use `errors.Is`. Batch admission order: nil/canceled context -> options -> mask
shape -> empty/finite-value validation -> computation. A non-nil empty mask
for nonempty data is invalid. No partial artifact on any error. Context is
polled on entry, at 256-observation boundaries during validation and computation,
and at each pass completion. A cancellation observed before publication returns
nil and the context error. A final successful check does not retroactively fail.

| Sentinel | Condition |
|---|---|
| ErrNilContext (ErrInput alias) | nil batch context interface |
| ErrOption | Left or Right <1 or width overflow |
| ErrShape (ErrLength alias) | non-nil mask length mismatch |
| ErrNonFinite (ErrValue alias) | valid input NaN or infinity |
| ErrRange | stream Next=MaxInt64 or unrepresentable storage payload |
| ErrState | invalid receiver or structurally incompatible snapshot |

An arbitrary custom typed-nil context is not discovered via reflection; callers
must supply a working context implementation. Rejected Push preserves Next,
Tail and queues; counter exhaustion precedes numeric checks. Restore validates
all supplied state before allocation/replay. There is no partial restore.

## 6. Restart and snapshot semantics

`State{Version uint16, Options Options, Next int64, Tail []float64}` has version 1.
Tail contains exactly the last min(W-1,continuous valid length) values ending
just before Next. The indices are `[Next-len(Tail),Next)`. A truncated valid
suffix after a gap is legal. Restore accepts finite tail, Next>=0, matching
options, version 1 and length <=min(W-1,Next); negative zero is normalized.
Next=MaxInt64 is restorable but cannot accept another observation. A state with
an empty suffix at a positive Next can represent a prior gap. There is no need
to serialize the deques because no older point can belong to a future window.
Chronological replay of the suffix reconstructs both queues before committing.

Persist instrument, series ID, grid/timezone, data revision and offset alongside
the snapshot in a caller-owned authenticated durable envelope. The numeric
state alone cannot prove origin, completeness or that a claimed gap actually
occurred. For exactly-once external publication, atomically checkpoint the feed
offset and ledger cursor, or make writes idempotent with a source/version/
options/KnownAt key. Restore intentionally emits no historical events.

## 7. Causal consumption and runnable example

For confirmed price/feature disagreement, pass two independent confirmed ledgers to [divergence](DIVERGENCE.md) after attaching actual availability on a common uninterrupted row grid. Mathematical KnownAt alone does not prove receipt. The matcher never re-detects extrema; use the [confirmed-extrema scenario](../examples/confirmed_extrema.go) for an end-to-end masked replay.

```go
package main

import (
    "context"
    "fmt"
    "github.com/lvlath/go/timeseries/pivots"
)

func main() {
    r, err := pivots.DetectResult(context.Background(),
        []float64{1,3,2,0,4}, nil, pivots.Options{Left:1,Right:1})
    if err != nil { fmt.Println(err); return }
    decisionIndex := int64(2)
    for _, e := range r.Events {
        if e.KnownAt <= decisionIndex {
            fmt.Printf("index=%d known=%d value=%.0f\n", e.Index,e.KnownAt,e.Value)
        }
    }
}
// Output:
// index=1 known=2 value=3
```

In a real backtest iterate decisions and advance an event cursor in KnownAt
order rather than scanning all events at every decision. Join actual bar-close
and source-availability timestamps before policy evaluation. A downstream
pattern requiring multiple events becomes eligible no earlier than the maximum
of their KnownAt indices and the availability of all other inputs. Do not
rewrite historical decisions when a new pivot is confirmed. Causal geometry
alone does not establish predictive value, trade execution or profitability.

For an intraday reference use separate streams for high and low, select peaks
from the high stream and troughs from the low stream, and align to the same
closed-bar index; do not interleave incomparable series. For same-series
retracements see the intraday example, whose midpoint becomes available only
when the second anchor is confirmed. For feed restarts and masked telemetry see
all five [package examples](../timeseries/pivots/example_test.go). The standalone replay
checks every step against an independent window witness, batch ledger, JSON
checkpoint and UTC timestamp mapping:

```sh
go run ./examples/market_structure_surveillance.go
```

## 8. Verification and pitfalls

The external test suite uses both a direct center-based comparison oracle and
an arrival-index/rank oracle. It enumerates all ternary words and masks through
length seven, then all observationally distinct gap/value words at every split.
Additional tests cover state ownership, errors, cancellation, future mutation,
large windows, exact bit-level zeros and subnormals. Benchmarks distinguish
monotone dominance, plateau multiplicity and random event output for W=5/129,
plus warmed stream allocation measurements.

```sh
go test ./pivots -count=1 -coverprofile=pivots.cover
go test -race ./pivots -count=1
go vet ./pivots
go test ./pivots -run '^$' -bench . -benchmem
```

Common mistakes: pruning equal deque entries, confusing `Index` and `KnownAt`,
using `Value==0` instead of ok, allocating W at construction, omitting numeric
validation in the short batch fast path, copying a configured stream, treating
snapshot state as authenticated history, or interpreting absent events as gaps.
