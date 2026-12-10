<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/DOUBLETURN.md
  Package reference: github.com/lvlath/go/market/doubleturn
  Purpose: mathematical guide, causal transition, numeric policy and recoverable usage.
  Contract status: implemented v1 behavior; the selected source revision and GoDoc own the API.
  Scope: completed positive closes, strict pivots, exact geometry, sparse breakout events,
         batch admission, directional projections, continuation and caller-side composition.
  License: AGPL-3.0-only. See ../LICENSE.
-->

# DoubleTurn - confirmed double tops and double bottoms

> A geometrically eligible triple is not a confirmed breakout. A confirmed breakout is not a forecast or an execution.

[Go reference](https://pkg.go.dev/github.com/lvlath/go/market/doubleturn) · [Package charter](../doubleturn/doc.go) · [API source](../doubleturn/api.go) · [Pivot guide](pivots.md) · [Tutorial](TUTORIAL.md#doubleturn-foundations) · [FAQ](FAQ_%26_TIPS.md#doubleturn-faq) · [Examples](../doubleturn/example_test.go)

## Contents

1. [Objective and boundaries](#1-objective-and-boundaries)
2. [Public API and options](#2-public-api-and-options)
3. [Mathematics and exact comparisons](#3-mathematics-and-exact-comparisons)
4. [Causal transition and readiness](#4-causal-transition-and-readiness)
5. [Worked observation ledger](#5-worked-observation-ledger)
6. [Batch and streaming usage](#6-batch-and-streaming-usage)
7. [Checkpoint and replay](#7-checkpoint-and-replay)
8. [Errors, ownership and complexity](#8-errors-ownership-and-complexity)
9. [Composition and research evidence](#9-composition-and-research-evidence)
10. [Verification and operational checklist](#10-verification-and-operational-checklist)

## 1. Objective and boundaries

`doubleturn` recognizes a specific, reproducible family of completed-close
patterns, not all visually plausible M/W shapes. It consumes the public
[`pivots.Stream`](../pivots/stream.go) internally. The caller supplies one
chronological scalar series of **finalized, finite, strictly positive closes**,
not a hand-selected list of extrema. Every observation occupies its original
zero-based grid position, even when missing. All prices use the same unit and
source identity; an options value fixes the observation-count policy.

```text
 Finalized closes + validity (caller grid)
                      │
           ╔══════════▼══════════╗
           ║ doubleturn.Stream   ║
           ║  ┌───────────────┐  ║
           ║  │ pivots.Stream │  ║  actual Go dependency
           ║  └───────┬───────┘  ║
           ║          ▼          ║
           ║  recent A, B, C    ║  strict consecutive FIFO
           ║          │          ║
           ║  exact geometry     ║
           ║          │          ║
           ║  one active triple  ║
           ║          │          ║
           ║  later crossing     ║  previous and current close
           ╚══════════╤══════════╝
                      ▼
          sparse Event ledger (BreakAt)
                      │
                      ▼
          caller archive / feature join / evaluation
```

The diagram shows the detector boundary and conceptual artifact flow, **not**
the order of operations on a single bar. At each bar the existing candidate is
checked *before* the newly confirmed pivot is registered (Section 4).
`doubleturn` imports `pivots`, not `series`, `fvg`, `core`, `matrix` or trading
applications. It does not search intrabar highs/lows, infer time intervals,
resample, smooth, choose thresholds, authenticate history, require a preceding
trend, fit predictive probabilities, calculate a measured-move target, choose
stops or generate orders. A different pivot/tie or crossing rule defines a
different detector. Detection alone does not establish predictive efficacy.

Choose the appropriate mathematical object:

| Objective | Owner | Availability |
| --- | --- | --- |
| Strict local extrema in a finite scalar window | [pivots](pivots.md) | `KnownAt = Index + Right` |
| Confirmed double-turn neckline event | `doubleturn` | `BreakAt > C.KnownAt` |
| Three-bar gap from high/low geometry | [fvg](FVG.md) | Third closed bar (`ConfirmedAt`) |
| Previous-window high/low comparison | [donchian](DONCHIAN.md) | Explicit current/prior range policy |
| Previous completed-session reference | [sessionlevels](SESSIONLEVELS.md) | Explicit completed predecessor |

## 2. Public API and options

Import `github.com/lvlath/go/market/doubleturn` and `github.com/lvlath/go/timeseries/pivots` for
explicit pivot shoulders. There is no default policy or hidden tolerance.

| API | Successful result / purpose |
| --- | --- |
| `DetectResult(ctx, closes, valid, o) (*Result, error)` | Canonical detached ledger of both kinds |
| `Detect(ctx, closes, valid, o) ([]Event, error)` | Transfers the canonical `Events` slice without a second copy |
| `DetectTops(ctx, closes, valid, o) ([]Event, error)` | Stable Top subsequence of the full canonical ledger |
| `DetectBottoms(ctx, closes, valid, o) ([]Event, error)` | Stable Bottom subsequence of the full canonical ledger |
| `New(o) (*Stream, error)` | Empty configured single-owner detector, next index 0 |
| `(*Stream).Push(price, valid) (Event, bool, error)` | One accepted original slot; event only when `ok` is true |
| `(*Stream).Snapshot() State` | Detached logical continuation, not historical outputs |
| `(*Stream).Restore(state) error` | Transactional replacement under identical options |
| `(*Result).IsNil() bool` | Pointer presence only; implements `core.Nilable` structurally |

`Options` is passed by value. All five scalar fields and both nested shoulders
must satisfy their domain; an all-zero `Options` is invalid.

| Field (type) | Admitted values | Units / effect |
| --- | --- | --- |
| `Pivots.Left`, `Pivots.Right` (`int`) | Both >= 1; `Left+Right+1` must fit `int` | Observation counts before/after a pivot; `Right` delays confirmation |
| `MinSeparation`, `MaxSeparation` (`int64`) | `2 <= MinSeparation <= MaxSeparation` | Inclusive distance from A.Index to C.Index; not the wait from C.KnownAt |
| `MaxWait` (`int64`) | >= 1 | Inclusive maximum difference from C.KnownAt to BreakAt |
| `Tolerance` (`float64`) | Finite, 0 <= value < 1 | Dimensionless endpoint mismatch; zero requires equal endpoints |
| `MinDepth` (`float64`) | Finite, 0 < value < 1 | Dimensionless minimum relative neckline depth |

A value of `0.015` means 1.5%, represented as binary64, not 1.5 units of price.
`valid == nil` admits all closes. A non-nil mask must have exactly the same
length as `closes`, including a non-nil zero-length mask for empty history.
A false flag ignores *all* payload bits (including NaN, infinity and zero),
consumes the grid index and resets continuity. An unmasked zero (either sign),
negative finite value or nonfinite close is an error. Do not pass a signed
return, z-score or spread as a price without a separately justified domain.

### Result fields

`Kind` is `uint8`: `Top=1`, `Bottom=2`; zero is not a published pattern.
`Candidate{Kind, A, B, C}` contains three detached `pivots.Event` values. Each
pivot has `Kind`, `Index`, `KnownAt` and `Value`. The nested kinds are
`pivots.Peak` and `pivots.Trough`, not `doubleturn.Kind`.

| Event field | Meaning |
| --- | --- |
| `Candidate` | The exact consumed triple; B.Value is the fixed neckline |
| `GeometryKnownAt` | C.KnownAt, the earliest time the triple is available |
| `BreakAt` | Original index of the eligible strict crossing, the event publication coordinate |
| `BreakClose` | Original positive finite close at BreakAt, not an interpolated neckline or fill price |

`Result.Events` is a non-nil, caller-owned sparse slice on success, strictly
ordered by `BreakAt`, at most one event per index. There is no dense readiness
mask or provisional event. No event can mean warm-up, rejection of geometry,
waiting, expiry, replacement or simply no crossing; these are not all the same
research observation. On every batch error the returned result/slice is nil.
`IsNil` distinguishes a typed nil pointer from a non-nil result even when the
latter's `Events` is empty. It does not validate caller-created or edited data.

Directional facades compute both kinds before selecting a subsequence. If a
competing bottom displaced an older top, `DetectTops` must not revive the top.
A proper subset has its own backing array, so it does not retain discarded
records. Use one canonical result when both kinds are needed.

## 3. Mathematics and exact comparisons

### 3.1 Strict window, consecutive identity and separation

Write the close at original coordinate $i$ as $x_i$. Let L and R be the left and
right shoulders and W the full window length.

$$
W=L+R+1,\qquad \mathrm{KnownAt}(i)=i+R.
$$

At bar j, the only possible pivot has index i=j-R. Its entire closed window
[i-L,i+R] must exist and be valid. A peak is strictly larger than every other
value in the window; a trough is strictly smaller. Equal competing extrema
suppress that pivot. The pivot kinds do not force alternating output;
if two peaks are emitted consecutively, retain both in the FIFO.

At each new pivot, take exactly the last three emissions A,B,C since the last
gap, without selection or skipped events. Their indices and KnownAt values
are strictly increasing. Their temporal test is

$$
2\le s_{\min}\le C.Index-A.Index\le s_{\max}.
$$

`MinSeparation` and `MaxSeparation` bound the **whole** A-to-C span, not A-to-B
and B-to-C separately. A gap breaks both the pivot window and the pattern
sequence; no compacting or cross-gap stitching is permitted.

### 3.2 Symmetry and depth

Let a=A.Value, b=B.Value, c=C.Value, h=max(a,c), l=min(a,c),
$\tau=\text{Tolerance}$ and $\delta=\text{MinDepth}$. All prices are positive.
Both directions require

$$
\frac{h-l}{h}\le\tau\quad\Longleftrightarrow\quad h-l\le\tau h.
$$

| Geometry | Strict orientation | Inclusive minimum depth |
| --- | --- | --- |
| Top (Peak, Trough, Peak) | b < l | (l-b)/l >= MinDepth |
| Bottom (Trough, Peak, Trough) | h < b | (b-h)/b >= MinDepth |

For Top and Bottom respectively, the exact inequalities are

$$
l-b\ge\delta l\quad\Longleftrightarrow\quad b\le(1-\delta)l,
$$

$$
b-h\ge\delta b\quad\Longleftrightarrow\quad h\le(1-\delta)b.
$$

The smaller peak is the Top depth denominator; the neckline is the Bottom
depth denominator. Using the larger peak for Top, the smaller trough for
Bottom, or a rounded average changes classification. The orientation is also
checked explicitly, including when pivot windows do not overlap.

These inequalities include equality at separation, symmetry and depth
boundaries. They are statements over the *exact real values represented by
binary64 inputs*, not a prescription to evaluate floating-point division or
`(1-MinDepth)*price`. Exact positive scaling of every price preserves both
geometry and crossing coordinates; an independently rounded rescaling or
unit conversion may change ties and threshold decisions.

### 3.3 Why the numeric implementation is exact

The common predicate compares the real difference and product:

$$
\mathrm{sgn}(u-v-tu),\qquad 0<v\le u,\quad 0\le t<1.
$$

The symmetry check uses a nonpositive sign; depth uses a nonnegative sign.
The kernel ([geometry.go](../doubleturn/geometry.go)) first uses a certified
fast path when `v >= u/2`. The difference is exactly representable by
Sterbenz's lemma; if halving rounds in the subnormal region, the admitted
difference is still representable on that grid. `math.FMA(-u,t,u-v)` rounds
only once. A strictly negative or positive rounded result certifies the
exact sign. A zero result is inconclusive (underflow may erase a nonzero sign),
and distant operands also use the exact path.

The exact path represents every nonnegative operand as an integer significand
and power of two:

$$
x=m2^q,\quad 0\le m<2^{53},\quad -1074\le q\le971.
$$

A normal significand restores its implicit bit; `math.Frexp` supplies the
integer exponent without a narrowing conversion. Subnormals and zero use
q=-1074. `bits.Mul64` retains the full product of the two significands; the
product has exponent at least -2148. On the common 2^-2148 grid, compare u
against v+tu using two fixed 50-word unsigned accumulators with exact carries.
The sum is strictly less than 2^1025; at most 3173 bits suffice on that grid,
and 50*64=3200 bits include headroom. Comparison scans the high words first.
No floating-point ratio, premature underflow/overflow, rounded complement,
global epsilon or heap-sized integer is needed. This fixed binary64 bound
makes even the fallback O(1) time and scratch space. `math/big.Rat` is used by
the independent test oracle, not the production hot path.

For a boundary fixture, `[6,8,3,6,4,2]` with shoulders 1/1 has a=8,b=3,c=6:
endpoint mismatch is exactly 1/4, depth exactly 1/2. With `Tolerance=.25`,
`MinDepth=.5`, separation 2..8 and wait 3 the Top is admitted. The immediately
smaller representable tolerance or immediately larger depth rejects it.
This is an exact equality test, not a decimal approximate-value assertion.

## 4. Causal transition and readiness

Geometry first becomes available at g=C.KnownAt. With j the current bar, a
previous valid close p=x_(j-1), and age k=j-g, the candidate is eligible iff

$$
1\le k\le \text{MaxWait}.
$$

The horizontal neckline is b. A Top requires p >= b and x_j < b; a Bottom
requires p <= b and x_j > b. The *current* close must cross strictly. Previous
equality is allowed; current equality is not a breakout. Remaining beyond
the level without a new crossing is not a breakout either. All times are
original observation indices, not timestamps or trading-session durations.

```text
 Top (schematic)                         Bottom (schematic)
      A           C                                         ● break
      ●           ●                                        ╱
     ╱ ╲         ╱ ╲                      neck ───● B────● touch
    ╱   ╲       ╱   ╲                            ╱ ╲    ╱
 neck ───● B─────────● touch                ╲   ╱   ╲  ╱
                      ╲                      ● A     ● C
                       ● break
 time ──────────────────────►            time ──────────────────────►
```

The schematics illustrate shape and crossing direction, not an observation
scale or timing guarantee. C is a physical extremum; C.KnownAt occurs Right
bars later. The separate causal gate must still hold.

### 4.1 One transition, exact priority

```text
admit receiver, index and unmasked price; reject without mutation on error
if missing:
    advance nested pivots with valid=false
    on success clear Recent, Active, PrevValid and PrevClose
    return no event
stage a fixed-size copy of outer state
if an old candidate exists:
    age = j - old.C.KnownAt
    if age > MaxWait: clear it
    else if age >= 1 and previous valid and strict crossing:
        stage its Event; clear it
advance the nested pivot stream with the current close
if nested admission fails: discard staged changes; return error
if a pivot is confirmed:
    append to fixed FIFO, evict oldest if full
    if three most recent pivots qualify: replace Active with that triple
store the current close and validity; advance the outer next index
return the staged old-candidate Event, if any
```

The active triple is checked only on **subsequent** bars. New qualifying
geometry replaces the old candidate regardless of whether the old one crossed
on this same bar. Nonqualifying geometry leaves an unexpired, unconsumed old
candidate intact. Only the latest three emissions are evaluated on a new pivot;
there is no backlog of alternatives and no repeated scan of an unchanged triple.
A consumed candidate cannot emit again; a later distinct triple may emit.
A candidate still present after age exactly MaxWait is legal in a snapshot;
it expires at the next accepted valid bar before the crossing check. A gap
clears it regardless of age. There is no Flush operation.

### 4.2 Proof of timing and prefix invariance

Initially the machine has no candidate. Assume the state before index j is
fully determined by the prefix ending at j-1. The eligible old candidate was
registered on some index g <= j-1. Its break test uses only the adjacent prior
close, current close, g and explicit options. Any newly registered triple on j
has g=j and cannot be tested on j. Thus every emitted event satisfies

$$
C.Index<C.KnownAt=GeometryKnownAt<BreakAt,
\qquad 1\le BreakAt-GeometryKnownAt\le MaxWait.
$$

The new state is a deterministic function of the prior state and admitted
current slot. Induction gives identical events through any unchanged admitted
prefix, independent of later valid suffixes. This is a numerical causality
property, not proof that an external vendor made the observation available on
time. Also, an invalid future unmasked observation can make a full batch fail
with nil result; prefix invariance refers to successful admitted histories,
not partial publication on failed batch calls.

### 4.3 Warm-up lower bound

The first possible A.Index is L. For s=C.Index-A.Index, C.KnownAt >= L+s+R;
the first possible break is at least L+s+R+1. Therefore n >= W+s+1 is necessary
for an event. With s>=2 this implies n>=W+3; a stricter MinSeparation can
raise the bound. This is necessary, not sufficient: ties, shoulders, masks,
geometry and crossings can delay or prevent every event. The batch checks
these impossible lengths using safe differences **after** admitting prices;
no nested window storage is grown on that fast path. `MaxWait` never controls
allocation size.

## 5. Worked observation ledger

Use shoulders 1/1, separation 2..8, wait 3, tolerance .02, depth .1, with
closes `[8,10,7,9.9,8,6]`. The three pivot values are 10,7,9.9; the endpoint
mismatch is about 1%, depth about 29.29% (display approximations only).

| j | Close | Newly confirmed pivot (Index, KnownAt) | Recent after bar | Active after bar | Published |
| ---: | ---: | --- | --- | --- | --- |
| 0 | 8 | — | empty | none | — |
| 1 | 10 | — | empty | none | — |
| 2 | 7 | Peak A(1,2) | A | none | — |
| 3 | 9.9 | Trough B(2,3) | A,B | none | — |
| 4 | 8 | Peak C(3,4) | A,B,C | Top, age 0 | — |
| 5 | 6 | — | A,B,C | none | Top at 5, close 6 |

The golden Bottom `[12,10,13,10.1,12,14]` has the same pivot and
confirmation coordinates, B.Value=13 and BreakClose=14. On all prefixes
ending before index 5 no confirmed event exists.

Further cases using the same options unless explicitly changed:

| Input / change | Expected effect |
| --- | --- |
| `[8,10,7,9.9,8,7,6]`, MaxWait=2 | Touch at 5, Top at 6 (age 2) |
| Same, MaxWait=1 | Touch at 5, expiry before processing 6; empty ledger |
| `[8,10,7,9.9,6]` | Crossing at C.KnownAt=4 ignored; active candidate can wait |
| Extend previous with `[8,6]` | Re-entry and new crossing at 6; no backdated event |
| Golden Top, mask index 5 false | Reset; no event; Next advances to 6 |
| `[8,10,7,9.9,8.5,9.8,9,8]`, MaxWait=8 | New valid Top ending at C.Index=5 supersedes the old one; first and only break at 7 |
| `[8,10,7,9.9,8.5,9.8,6,9,8]`, MaxWait=8 | Old Top crosses at 6 before the new Top registers; later new Top crosses at 8 |

For the last case the new triple uses pivot indices 3,4,5 and neckline 8.5;
its confirmation is index 6. Testing the new candidate on 6 would violate the
priority and the strict post-confirmation requirement. The existing external
regression `TestDoubleTurn_ReplacementAndSameBarPublication` protects both
cases.

## 6. Batch and streaming usage

### 6.1 Daily surveillance with explicit geometry policy

The following standalone program uses an engineered 27-session USD-like
fixture, not historical exchange observations. It reports a closed-bar alert
for downstream review; no order is placed. A caller must map the original
indices to its actual finalized-session timestamps.

<!-- executable: doubleturn-daily -->
```go
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/timeseries/pivots"
)

func run() error {
	// Engineered daily closing prices in one consistent unit.
	closes := []float64{93, 94, 95, 97, 99, 102, 105, 103, 100, 98, 96, 94, 92, 93, 95, 98, 100, 102, 104, 102, 100, 98, 96, 94, 92, 91, 90}
	opts := doubleturn.Options{
		Pivots:        pivots.Options{Left: 5, Right: 5},
		MinSeparation: 8, MaxSeparation: 20, MaxWait: 4,
		Tolerance: .015, MinDepth: .08,
	}
	// Nil mask admits every finalized close; the result owns its event slice.
	result, err := doubleturn.DetectResult(context.Background(), closes, nil, opts)
	if err != nil {
		return err
	}
	for _, e := range result.Events {
		fmt.Printf("kind=%d pivots=%d/%d/%d neck=%.2f known=%d break=%d close=%.2f\n",
			e.Candidate.Kind, e.Candidate.A.Index, e.Candidate.B.Index,
			e.Candidate.C.Index, e.Candidate.B.Value, e.GeometryKnownAt,
			e.BreakAt, e.BreakClose)
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
```

Expected output:

```text
kind=1 pivots=6/12/18 neck=92.00 known=23 break=25 close=91.00
```

At index 23 the 5-right shoulder confirms C. At 24 the price equals 92; at 25
the close 91 crosses strictly. The span is 12, not the wait of two bars.
These settings illustrate a screening policy; they are not calibrated defaults.

### 6.2 Continuous chunks, gap and restart

Use `New` once for a chronological stream, `Push(price, valid)` once per
original finalized slot. The following program demonstrates JSON continuation
at a touch and a missing slot immediately after a published event. It checks
actual state and event fields, not only printed values.

<!-- executable: doubleturn-restart -->
```go
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/timeseries/pivots"
)

func run() error {
	opts := doubleturn.Options{
		Pivots:        pivots.Options{Left: 1, Right: 1},
		MinSeparation: 2, MaxSeparation: 8, MaxWait: 2,
		Tolerance: .02, MinDepth: .1,
	}
	stream, err := doubleturn.New(opts)
	if err != nil {
		return err
	}
	// Consume exactly six slots, including the neckline touch at index 5.
	for _, closePrice := range []float64{8, 10, 7, 9.9, 8, 7} {
		_, ok, err := stream.Push(closePrice, true)
		if err != nil {
			return err
		}
		if ok {
			return fmt.Errorf("premature event")
		}
	}
	// JSON is a transport illustration, not an authenticated durable envelope.
	raw, err := json.Marshal(stream.Snapshot())
	if err != nil {
		return err
	}
	var state doubleturn.State
	if err := json.Unmarshal(raw, &state); err != nil {
		return err
	}
	resumed, err := doubleturn.New(opts)
	if err != nil {
		return err
	}
	if err := resumed.Restore(state); err != nil {
		return err
	}
	if state.PivotState.Next != 6 || state.Active == nil {
		return fmt.Errorf("checkpoint lost candidate or cursor")
	}
	// The next close crosses at the inclusive maximum age.
	event, ok, err := resumed.Push(6, true)
	if err != nil {
		return err
	}
	if !ok || event.Candidate.Kind != doubleturn.Top || event.BreakAt != 6 || event.GeometryKnownAt != 4 {
		return fmt.Errorf("incorrect continuation: %+v", event)
	}
	fmt.Printf("break=%d age=%d close=%.0f\n", event.BreakAt, event.BreakAt-event.GeometryKnownAt, event.BreakClose)
	// The masked NaN occupies index 7 without entering the price domain.
	_, ok, err = resumed.Push(math.NaN(), false)
	if err != nil {
		return err
	}
	after := resumed.Snapshot()
	if ok || after.PrevValid || after.Active != nil || len(after.Recent) != 0 || after.PivotState.Next != 8 {
		return fmt.Errorf("gap did not clear continuity")
	}
	fmt.Printf("next=%d recent=%d active=%t previous-valid=%t\n", after.PivotState.Next, len(after.Recent), after.Active != nil, after.PrevValid)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
```

Expected output:

```text
break=6 age=2 close=6
next=8 recent=0 active=false previous-valid=false
```

Do not approximate this continuation by independently running each chunk or
by keeping only the last W-1 closes. The candidate may be much older than the
nested tail. Restart with the complete snapshot or replay from a trusted
checkpoint before the affected observations.

## 7. Checkpoint and replay

The public `State` is a logical numeric continuation, not a serialized dump
of internal queues and not an event ledger. Version 1 consists of:

| Field | Invariant / meaning |
| --- | --- |
| `Version uint16` | 1 for a configured snapshot; zero is not restorable |
| `Options Options` | Equal to the receiver's frozen policy |
| `PivotState pivots.State` | Nested version and options, Next >= 0, chronological valid Tail of at most W-1 and Next values |
| `PrevValid bool` | Whether immediately preceding slot was valid |
| `PrevClose float64` | Positive finite previous close matching the final tail value; canonical +0 if PrevValid=false |
| `Recent []pivots.Event` | Detached latest <=3 emissions, increasing original indices and valid confirmation lags |
| `Active *Candidate` | Detached optional pending triple, exact geometry and age of the last accepted bar in 0..MaxWait |

`PivotState.Next` is the **next** index (not the last accepted index). A
checkpoint after j has Next=j+1; the stored active age is Next-1-C.KnownAt.
Next=MaxInt64 is a valid exhausted checkpoint; another Push returns ErrRange.
`PrevValid=false` requires an empty tail/FIFO, nil Active and +0 PrevClose.
When Tail length is less than W-1, no recent pivot or active triple can be
present. Tail and both sequences contain only positive finite prices; a
snapshot after a gap does not store the masked payload.

Restore admits the outer version/options, nested options/lengths/index, prior
close, pivot kinds/indices/confirmation delays, chronological and strict
window consistency. For visible tail observations it checks actual pivot
values and strict comparisons; it also checks pairwise overlapping shoulder
constraints, shared active/recent identities, latest qualifying replacement,
geometry and age. It reconstructs the nested queues through the dependency's
own `Restore` and replaces the receiver only after every check succeeds.
The active candidate may predate every element of Recent; do not require
Active to equal the current FIFO. Conversely, when its events overlap Recent,
those identities must agree. Neither sequence proves that omitted historical
pivots never existed or that an old neckline never crossed outside the tail.

Take snapshots only at committed boundaries. Snapshot and Restore detach
Tail, Recent and Active; editing a returned state cannot change the stream.
Do not mutate a state concurrently with Restore. No previous outputs are
re-emitted by restoring. A failed Push or Restore commits no observation,
index, previous value, candidate or dependency state.

For durable production operation, persist a bounded caller-owned authenticated
envelope containing source/instrument/venue, clock and grid identity, price
unit and adjustments, source revision, detector and dependency revision,
complete options, next source cursor, last committed event identity/offset
and numeric State. Verify authenticity, version and source compatibility
before admission; coordinate publication and checkpoint commit or use an
idempotent event key (source identity, detector policy/revision, BreakAt).
Avoid JSON decoders that first convert integer indices to floating-point or
lossy decimal conversions. Decode into typed State; authenticate the stored
representation. Corrections require replay from a trusted earlier checkpoint
and caller-managed revision of affected outputs, not editing Active fields.

## 8. Errors, ownership and complexity

Classify errors with `errors.Is`, not message strings. The package preserves
joined dependency causes as well as its own sentinel.

| Error | Condition and stage |
| --- | --- |
| `ErrInput` / `ErrNilContext` (same sentinel) | Nil context interface on batch entry |
| `ctx.Err()` | Cancellation/deadline observed at a documented poll or phase boundary |
| `ErrOption` | Invalid outer policy or nested shoulder/width admission (also `pivots.ErrOption` for dependency rejection) |
| `ErrShape` | Non-nil validity mask has different length from closes |
| `ErrNonFinite` | NaN or either infinity in an unmasked close |
| `ErrPrice` | Nonpositive finite unmasked close, including signed zeros |
| `ErrState` | Nil/unconfigured stream or inconsistent/incompatible Restore; dependency Restore causes retained |
| `ErrRange` | Exhausted next index, unrepresentable buffer capacity or nested Push admission; nested cause retained |

Batch order: nil context, existing cancellation, options, shape, numeric
admission, computation, publication. During numeric admission, the first
observed unmasked nonfinite value wins over **any** nonpositive finite price,
even one at an earlier index. Nonpositive values are remembered while scanning
for the higher-priority nonfinite class. Empty input is successful after
context/options/shape admission; all-masked input is also successful. Context
is polled on entry, index 0 and each 256 observations in validation and
computation, at phase ends, and each 256 events in projection passes and
before publication. Cancellation detected at a poll wins at that boundary;
a nonfinite value can return before the next poll. This is not a hard
real-time latency guarantee. Typed-nil unusable Context implementations are
outside the contract. No partial batch ledger is published on any failure.

Push order: receiver, exhausted index, finite/positive price if valid, then
staged transition and dependency admission. An error returns the zero Event,
false and error. No event returns the zero Event, false and nil. Check error
first; do not use a numeric field to infer success. Restore is transactional
and does not change frozen options. Nil/unconfigured Snapshot returns zero
State; Push/Restore return ErrState.

The caller owns result slices and can edit them; do not concurrently mutate
input slices during batch calls. The package does not retain them. Independent
streams and read-only independent batch inputs may run concurrently; a
configured Stream has a single owner and must not be copied by value or used
concurrently, including Snapshot. Atomic failure semantics are not a lock.

Let n be input length, W the pivot width, e the number of canonical published
events, k the number selected by a directional projection, and T=len(Tail).

| Operation | Time | Space / allocation |
| --- | --- | --- |
| New | O(1) | O(1); no eager period buffer |
| Exact geometry and outer transition | O(1) | O(1) fixed scratch/state; no per-transition heap allocation |
| Push (including pivots) | O(1) amortized; O(W) worst case | O(W) retained upper bound, lazy actual occupancy growth |
| DetectResult / Detect | O(n+e) | O(min(W,n)) working storage + O(e) owning ledger, with constant-size metadata |
| DetectTops / DetectBottoms | O(n+e) | Full canonical transient cost, plus O(k) proper subset; retained O(k) |
| Snapshot / Restore | O(1+T) | O(1+T) new storage, bounded by O(W); Restore may temporarily coexist with old receiver buffers |

Both batch passes and output growth are counted. Output growth checks
representability before allocation using a conservative 128-byte Event
payload bound. The nested detector maintains chronological and monotone rings
with amortized insertion/removal; an individual update can prune/grow O(W).
Steady-state Push can be allocation-free after actual ring capacities suffice,
not a universal guarantee for every Push or for snapshots. The exact fallback
uses fixed-size arithmetic independent of price exponents; no memory grows
with `MaxWait`. These are asymptotic bounds, not an OOM-recovery or hard-latency
promise. Go runtime and allocator overhead are not a user-specified budget.

## 9. Composition and research evidence

A caller may first validate timestamps with [series](SERIES.md), materialize
missing grid slots with explicit false flags, and run doubleturn on the
resulting original close grid. `series` does not automatically fill slots or
become an import of doubleturn. At a decision j, join by original index,
source identity, unit and actual availability time. A prior-session reference,
prior Donchian range, ATR volatility, classified volume or a ready momentum
feature is a separate artifact; none is silently computed by this detector.

```text
  caller grid / completed closes ──► doubleturn ──► sparse BreakAt events
             │                                            │
             ├──► prior levels / ATR / volume features ───┤ as-of join
             │                                            ▼
             └──► source availability ──────────► feature/decision archive
                                                          │
                        later matured targets ────────────┤
                                                          ▼
                                              paired research evaluation
```

The second diagram is caller-side composition, not a Go import graph. A sparse
row at j records an actual event only after `BreakAt` and the caller's source
availability. A dense encoding of event absence must use a separate admission
mask: warm-up, missing bars and an admitted non-event are not automatically
interchangeable. The earliest decision timestamp is the latest of all required
input availability times. `BreakClose` is evidence of a completed observation,
not proof that an order could be executed at that price.

Freeze detector options, data provenance and baseline before evaluation.
Use chronological training/validation/holdout with targets fully matured in
the intended evaluation partition. If measuring additional predictive value
for a fixed next-close return horizon, compare the model with and without
the event feature on **the same admitted decision/target pairs**. Report the
number of eligible rows, confirmed events by kind, unmatched/excluded rows,
paired MAE difference and uncertainty under a justified dependence policy.
Do not compare different selected cohorts as though the difference were a
paired forecast improvement. Keep censored horizons separate. A downstream
strategy simulation needs explicit fills, slippage, fees and marks before
computing [drawdown](DRAWDOWN.md), [Sharpe](SHARPE.md), [Sortino](SORTINO.md) or
[Profit Factor](PROFITFACTOR.md). An event count is not a trade count.

For empirical context, Lo, Mamaysky and Wang's [Foundations of Technical
Analysis: Computational Algorithms, Statistical Inference, and Empirical
Implementation](https://www.nber.org/papers/w7613) motivates formalized
pattern recognition and separate statistical testing. It does not validate
this exact detector, its thresholds or any instrument-specific forecast.

## 10. Verification and operational checklist

Package-local [examples](../doubleturn/example_test.go) are executable and use
engineered market-scale fixtures with deterministic expected output:

| Example | Contract demonstrated |
| --- | --- |
| `ExampleDetectResult_equityDailySurveillance` | 5/5 shoulders, geometry at 23, touch at 24, strict break at 25 |
| `ExampleStream_Push_cryptoMinuteMonitor` | Minute-close Bottom, known at 14, touch at 16, break at 17 |
| `ExampleDetectTops_touchAndExpiry` | Three-slot vs five-slot wait; delayed break at 28 only with extended wait |
| `ExampleStream_Restore_energyFeedRecovery` | JSON restart with active candidate, touch then break at 10, masked slot |
| `ExampleDetectBottoms_directionalResearchLedger` | Stable directional subsequence, original grid with missing slot 11 |

The [standalone surveillance scenario](../examples/market_structure_surveillance.go)
combines the daily fixture with its engineered mirror, one masked slot at 27,
and a JSON checkpoint at Next=25. It checks full expected event coordinates,
strict crossing and batch/restart equality. Its default stdout is:

```text
review kind=1 first=6 neck=92.00 geometry=23 decision=25 close=91.00
review kind=2 first=34 neck=108.00 geometry=51 decision=53 close=109.00
PASS doubleturn surveillance: bars=55 gap=27 checkpoint=25 events=2
```

Run from the module root using the selected revision's Go toolchain:

```sh
go test -count=1 ./doubleturn
go test -run '^Example' -count=1 ./doubleturn
go test -race -count=1 -covermode=atomic -coverprofile=doubleturn.cover ./doubleturn
go tool cover -func=doubleturn.cover
go vet ./doubleturn
go run ./examples/market_structure_surveillance.go
go run ./examples/verify.go -only structure -repeat
go test -run '^$' -bench . -benchmem ./doubleturn
golangci-lint run
```

Use a fresh coverage profile and sum statement weights per production file
as well as package-wide. `errors.go` and `doc.go` contain no instrumentable
function statements; report N/A rather than an invented 100%. The UES gate is
at least 92% for every instrumented file and package. Actual coverage and CI
are revision/toolchain-specific, not a permanent numerical guarantee.

The [external oracle tests](../doubleturn/oracle_test.go) enumerate short
prefixes, scan full windows independently, use exact rational thresholds,
and test randomized and neighboring binary64 policies. The [contract tests](../doubleturn/doubleturn_test.go)
cover validation precedence, strict timing, ties, expiry, replacement and
suffix modification; [stream tests](../doubleturn/stream_test.go) cover splits,
transactional rejection, corrupt states, ownership and exhausted indices.
The [benchmarks](../doubleturn/bench_test.go) measure 100,000 observations in
three shoulder regimes (1/1, 5/5, 64/64) with separate batch and warmed Push
workloads. Record actual environment, timing and allocation output; do not
extrapolate a microbenchmark into exchange latency or a universal speed claim.

Before integrating:

- Check finalized positive close semantics and explicit original-index mask.
- Preserve consecutive pivot events and separate geometry and decision times.
- Test exact equality, just-outside thresholds, touch, expiry and old/new candidate priority.
- Keep direction filtering after canonical detection and never infer a trade.
- Use a single owner for each stream; persist authenticated source/cursor and event-offset metadata.
- Replay corrected history and compare prefix/continuation evidence against the selected version.
- Read [FAQ](FAQ_%26_TIPS.md#doubleturn-faq), [UES](lvlath_UES.md) and the [package charter](../doubleturn/doc.go) before changing policy or numeric code.
