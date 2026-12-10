<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/CUSUM.md
  Package reference: github.com/lvlath/go/timeseries/cusum
  Purpose: mathematical contract, numerical proof, public API and operational recipes.
  Contract status: binary64 transition and State format version 1.
  Scope: two-sided tabular CUSUM, scalar/batch/chunk analysis, transactional continuation and causal composition.
  License: lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->
# CUSUM: causal mean-shift monitoring

> Detect sustained deviations from a fixed reference level without rewriting the past.

`cusum` is a pure-Go two-sided tabular cumulative-sum detector. It turns a
chronological scalar stream into sparse, direction-bearing alarms and a bounded
continuation state. It is suitable for closed-bar returns, matured forecast
losses, sensor residuals and service-latency diagnostics. It does not infer a
latent state, calibrate a distribution, estimate a probability of change or
issue an execution signal. The historical foundation is [Page (1954), Continuous
Inspection Schemes](https://doi.org/10.1093/biomet/41.1-2.100); the reset and
binary64 laws below define this particular implementation.

**Navigation:** [package charter](../cusum/doc.go) · [API](../cusum/api.go) ·
[types](../cusum/types.go) · [checked examples](../cusum/example_test.go) ·
[Tutorial](TUTORIAL.md#cusum-foundations) · [FAQ](FAQ_%26_TIPS.md#cusum-faq) ·
[standalone scenario](../examples/forecast_quality_monitor.go) · [UES](lvlath_UES.md).

## 1. Choose the detector by the mathematical question

| Question | Appropriate surface | Boundary |
| --- | --- | --- |
| Is evidence of a sustained mean deviation accumulating against a frozen baseline? | `cusum` | Online crossing; no onset estimate or probability. |
| What is the current posterior over a fitted hidden regime? | [`hmm`](HMM.md) filtering | A probabilistic model, not a CUSUM score. |
| Has a strict local extremum been confirmed? | [`pivots`](pivots.md) | Index and KnownAt differ. |
| Did a later close cross a confirmed neckline? | [`doubleturn`](DOUBLETURN.md) | Strict crossing at BreakAt, not an assumed reversal. |
| What is the body/shadow geometry of this finalized bar? | [`candleshape`](../candleshape/doc.go) | Scalar morphology, no historical state. |
| Is a trajectory similar despite time warping? | [`dtw`](DTW.md) | Alignment objective on complete supplied windows. |
| How does conditional return variance evolve? | [`gjrgarch`](GJRGARCH.md) | Conditional variance, not mean-shift evidence. |

CUSUM can monitor a suitable transformed observation (e.g. absolute returns or
squared residuals) for a change in its mean. It does not guarantee detection of
arbitrary variance or distribution shifts on raw observations. An alarm does
not establish that a forecast model's conditional law changed, or that a
particular market actor caused a move.

<a id="api-and-units"></a>
## 2. API, units and result ownership

```go
opts := cusum.Options{Center: 0, Scale: 10, Allowance: 0.5, Threshold: 4}
```

| Field | Meaning | Admitted domain |
| --- | --- | --- |
| `Center` | Fixed reference level, in the units of x | Finite signed binary64 |
| `Scale` | Fixed positive normalization scale, same units as x | Finite and > 0, including positive subnormal |
| `Allowance` | k, per-observation reference allowance in normalized units | Finite and >= 0 |
| `Threshold` | h, normalized crossing level | Finite and > 0 |

`Options{}` is invalid; there are no hidden defaults or baseline estimation.
The example above uses returns measured in basis points. If the same source
uses fractional returns, convert both observations and baseline to matching
units. `AnalyzeStandardized` is for **already standardized** binary64 inputs;
it uses identity normalization and does not fit or apply another scale.

| Surface | Successful result | When to choose it |
| --- | --- | --- |
| `New(opts Options) (*Stream, error)` | Configured zero-origin stream | One slot at a time; fresh state. |
| `NewFromState(state State) (*Stream, error)` | Validated saved continuation | Trusted checkpoint with externally checked identity. |
| `Analyze(ctx, x, valid, opts) (*Result, error)` | Events and Final | Batch with later continuation or silent-state diagnostics. |
| `Detect(ctx, x, valid, opts) ([]Event, error)` | Events only | Event-only projection, no result-header allocation. |
| `AnalyzeStandardized(ctx, z, valid, allowance, threshold) (*Result, error)` | Events and Final | Identity normalization, same validation/transition. |
| `(*Stream).Push(x float64, valid bool) (Event, bool, error)` | One slot, optional event | Hot path, O(1) space and no internal heap allocation on success. |
| `(*Stream).PushBatch(ctx, x, valid) (*Result, error)` | Chunk events, absolute Final | All-or-nothing chunk, preserves absolute index. |
| `(*Stream).Snapshot() State` | Detached value | Copy complete numeric continuation. |
| `(*Stream).Restore(state State) error` | Replaced compatible state | Validate against the already configured options. |
| `(*Result).IsNil() bool` | Pointer nilness | Safe typed-nil check, not a validity test. |
| `(*Result).Clone() *Result` | Detached event slice and value-copy Final | Retain an independent mutable copy. |

`ctx` is `context.Context`; `x` and `z` are `[]float64`; `valid` is `[]bool`.
Allowance and threshold are `float64`. `Analyze` and `Detect` start from
index zero; `PushBatch` starts from the receiver's committed Next. Events are
from the current call only, never from a hidden retained log. `Event.Index` is
an `int64` absolute zero-based slot index, including gaps; `Side` is `Up=1` or
`Down=-1`; `Score` is the finite nonnegative candidate at crossing, not a
percentage, likelihood or a signed residual. There is at most one event per slot.

`Result.Events` is caller-owned, chronological and non-nil even when empty on
success. `Result.Final` is the post-scan `State` including silent updates and
resets, not the last event score. `Clone` preserves nil versus non-nil empty
slices even for caller-created results; a nil receiver returns nil. The
`IsNil` method implements `core.Nilable` structurally, without a Go dependency
on core. An allocated zero Result is not a successful computed artifact.
Inputs are read-only during a call and not retained; mutating returned events
or Final cannot modify a Stream. No partial result is returned on error.

<a id="mathematics-and-rounding"></a>
## 3. Mathematics and numerical proof

### 3.1. Two explicitly rounded stages

Define RN64 as rounding the exact expression on the supplied binary64 operands
to the nearest binary64, with ties to even. At slot i:

$$
z_i=\mathrm{RN}_{64}\left(\frac{x_i-\mu_0}{\sigma_0}\right).
$$

![Normalization](https://latex.codecogs.com/svg.image?z_i=%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft(%5Cfrac%7Bx_i-%5Cmu_0%7D%7B%5Csigma_0%7D%5Cright))

$$
p_i=\max(0,\mathrm{RN}_{64}(P_{i-1}+z_i-k)),\qquad
n_i=\max(0,\mathrm{RN}_{64}(N_{i-1}-z_i-k)).
$$

![Two-sided recurrence](https://latex.codecogs.com/svg.image?p_i=%5Cmax%280%2C%5Coperatorname%7BRN%7D_%7B64%7D%28P_%7Bi-1%7D%2Bz_i-k%29%29%2C%5Cquad%20n_i=%5Cmax%280%2C%5Coperatorname%7BRN%7D_%7B64%7D%28N_%7Bi-1%7D-z_i-k%29%29)

Here Center is mu0, Scale is sigma0, Allowance is k and Threshold is h.
Start with P=N=0. Normalize and round once; then round each complete ternary
expression once, using the already rounded z and stored P/N. A finite inexact
intermediate is not sufficient to certify the direct path. There is no epsilon,
compensation term, cross-step exact sum or saturation policy. Underflow to zero
is permitted; all published zeros are canonical +0. Non-finite valid x is
ErrValue; infinite rounded z or either nonnegative candidate is ErrRange,
**before** comparing with h. Negative exact candidates clipped to zero are not
range errors, regardless of their negative magnitude.

### 3.2. Threshold, reset and invariant

$$
(P_i,N_i)=\begin{cases}
(0,0),&p_i\ge h\ \text{or}\ n_i\ge h,\\
(p_i,n_i),&\text{otherwise}.
\end{cases}
$$

![Dual reset](https://latex.codecogs.com/svg.image?%28P_i%2CN_i%29%3D%5Cbegin%7Bcases%7D%280%2C0%29%26p_i%5Cge%20h%5C%20%5Ctext%7Bor%7D%5C%20n_i%5Cge%20h%5C%5C%28p_i%2Cn_i%29%26%5Ctext%7Botherwise%7D%5Cend%7Bcases%7D)

Emit `(i, Up, p_i)` if p_i >= h; otherwise emit `(i, Down, n_i)` if n_i >= h.
Store both candidates only when neither crosses. Both sums reset immediately
after either event and on a gap. Inductively all committed states have sums in
[0,h): the origin and resets satisfy this, and silent candidates are strictly
below h. For z >= 0, N-z-k <= N; nearest-even rounding is monotone and N is
representable, so n cannot exceed N. Symmetrically for z <= 0, p cannot exceed
P. Simultaneous crossings therefore cannot occur in a structurally admitted
state, even when both sums are positive. The explicit Up-first comparison is
retained as the deterministic rule. Equality with h is a crossing.

With Center=0, Scale=1, k=.5, h=3:

```text
index          0     1     2     3     4
x              1     2     2    -2    -2
candidate P   0.5   2.0   3.5   0     0
candidate N   0     0     0     1.5   3.0
alarm          -     -     Up    -     Down
stored P      0.5   2.0   0     0     0
stored N      0     0     0     1.5   0
```

```text
candidate
 3.5 |              ● Up(2,3.5)
 3.0 |──────────────│───────────────● Down(4,3.0)  h
 2.0 |        ●─────┘               │
 1.5 |                       ○──────┘
 0.5 |  ●─────┘       reset         reset
 0.0 |  ○─────○──────┴───────●──────┴──────
        0     1      2       3      4      slot
        ● positive candidate   ○ negative candidate
```

The table is authoritative; vertical resets occur within the emitting slot.
Masking slot 3 removes the Down alarm. No warm-up: the first valid observation
may trigger. An event on slot 2 is the time a crossing becomes detectable,
not an estimate that the change started at slot 2.

The transition depends only on the admitted current observation, options and
previous state. By induction an unchanged valid/masked prefix yields identical
state and events at every prefix boundary, regardless of a changed future
suffix in successful runs. This is numerical causality, not proof of actual
publication time. A failing full batch publishes no prefix by contract.

For exactly representable dyadic paths after the last reset b, the ideal
recurrence also admits the suffix-maximum representation:

$$
P_i=\max\left(0,\max_{b\le j\le i}\sum_{t=j}^{i}(z_t-k)\right).
$$

The negative side uses -z. This is a useful independent oracle when the
intermediate sums are exact. It is not generally bit-equivalent to a long
rounded recurrence on arbitrary binary64 observations. Correct rounding at
each boundary is not zero accumulated error relative to infinite precision.

<a id="exact-arithmetic-design"></a>
### 3.3. Exact arithmetic design and range proof

Let u=2^-1074. Each finite binary64 magnitude is an integer multiple of u.
A nonzero normal value is m*2^(q-1074), with 53-bit m and q in [0,2045];
subnormal values use their stored fraction with q=0. A finite magnitude needs
at most 2098 bits in this grid, a sum of two at most 2099 and a sum of three
at most 2100. The fixed 35-word (2240-bit) unsigned arrays admit separate
positive/negative magnitudes and exact subtraction; there is no heap-sized
integer whose width grows with history length.

For normalization, let D be the exact numerator magnitude in units of u and
let Scale=m*2^(q-1074). `divideExtended` computes Q=floor(D*2^106/m) and remainder
R. The exact quotient magnitude is (Q+R/m)*2^(-q-106). The extra 106 bits fit:
a two-operand magnitude extended by 106 needs at most 2205 bits. With D>=1 and
0<m<2^53, Q>=2^53, so at least one bit is discarded before rounding to binary64.
Let base=-q-106. Choose the integer shift:

$$
s=\max\{0,\mathrm{bitLength}(Q)-53,-1074-\mathrm{base}\}.
$$

Retain Q shifted right by s; the guard bit is bit s-1, and sticky records any
lower set bit or nonzero division remainder. Increment iff guard is set and
(sticky or the retained integer is odd). If s exceeds bit length, the value is
strictly below half the smallest retained unit and rounds to zero. Retained
integer <=2^53 can convert exactly; final scaling by a power of two yields the
chosen binary64 grid (or the correct infinity at the rounded range boundary).
The sign is reapplied symmetrically and zero canonicalized. A ternary sum is
already an exact dyadic magnitude, so the same rounding needs no division remainder.

Fast paths use ordinary rounded division when Center=0, subtraction when Scale=1,
or an exact numerator certified by FastTwoSum. The recurrence similarly uses
one operation when k=0, or a certified exact pair before the last operation.
Otherwise use the fixed-width path. `math.Frexp` yields a bounded `int` exponent
for normal numbers; subnormals have a separate fraction path. No unsafe wide
integer cast, saturation, reflection or explicit panic is needed.

| Adversarial case | Required outcome |
| --- | --- |
| x=M, Center=-M, Scale=M (M=MaxFloat64) | z=2; intermediate 2M is allowed. |
| x=M, Center=0, Scale=SmallestNonzeroFloat64 | ErrRange, no consumed slot. |
| P=M/2, z=M, k=M, h=M | p=M/2; no false overflow from P+z. |
| Exact negative candidate below -MaxFloat64 | Clipped to +0, not ErrRange. |
| Rounded positive candidate is +Inf | ErrRange even if it would cross h. |
| Rounded candidate exactly h | Event, then both stored sums +0. |

See [norm.go](../cusum/norm.go), [wide.go](../cusum/wide.go) and the independent
[oracle tests](../cusum/oracle_test.go). Replacing the numerator with x/Scale -
Center/Scale or replacing the recurrence with sequential rounded additions can
change crossing decisions by a single ULP and invalidate all later resets.

<a id="admission-and-state-machine"></a>
## 4. Admission, errors and publication

```text
    fresh batch                        existing Stream.PushBatch
  context → options → mask shape       context → receiver → mask shape
                │                                   │
                └───────────────┬───────────────────┘
                                ▼
                      private Stream value
                                │
                    ascending original slots
                                │
                  poll cancellation as scheduled
                                │
                         shared step(i) ◄──── Push (one slot)
                                │
             index bound → mask ├──── false → reset P,N; advance Next
                                │ true
                                ▼
                      finite x → normalize → range
                                │
                      both candidates → range
                                │
                      Up first / Down / silence
                                │
                        commit candidate state
                                │
                      collect emitted Event only
                                │
                       final context check
                                │
                  publish result / commit chunk once
```

| Boundary | Priority and behavior |
| --- | --- |
| Fresh `Analyze`, `Detect`, `AnalyzeStandardized` | Context → options → shape → scan → final context check. |
| `PushBatch` | Context → initialized receiver → shape → scan on a value copy → final context check → commit. |
| `Push` | Initialized receiver → index bound → mask → finite payload → normalization range → both candidates' range → crossing → commit. |
| `New` | Validate all options before returning an initialized stream. |
| `Restore` | Receiver → version, saved options, compatibility, index and accumulator invariants → commit. |
| `NewFromState` | Validate saved state and its own options before constructing a stream. |

A nil context yields `ErrInput`; an already canceled context propagates its
error. Arbitrary typed-nil context implementations are not supported. Poll at
admission, before rows 256, 512, ... of the current scan, and before successful
publication (even for empty or all-masked input). Cancellation is cooperative,
not a hard real-time deadline. A row failure between polls is returned rather
than being reclassified by a later poll. No validation pre-scan reorders row
errors. A cancellation after the final successful check does not retroactively
undo an admitted commit.

| Sentinel | Trigger | Published result / receiver |
| --- | --- | --- |
| `ErrInput` | Nil context or nil/zero-value Stream for a mutation | No result; no mutation. |
| `ErrOption` | Invalid fresh Options, including non-finite fields | No constructed stream or batch result. |
| `ErrShape` | Non-nil mask with len different from observations | Rejected before row inspection. |
| `ErrValue` | NaN or +/-Inf on a valid slot | Indexed error; no slot/chunk commit. |
| `ErrRange` | Infinite rounded normalization or either nonnegative sum, exhausted index or event capacity | No slot/chunk commit, no partial batch. |
| `ErrState` | Invalid or incompatible saved State | No replacement; NewFromState returns nil. |
| `context.Canceled` / `context.DeadlineExceeded` | Admitted cancellation poll | Context error unchanged; no partial batch. |

Use `errors.Is`, not string matching. Row diagnostics identify the absolute
index and, for numeric overflow, its stage. Event capacity exhaustion is a
batch-level range failure, not an indexed bad observation. Counter exhaustion
precedes even the gap branch: Next==MaxInt64 rejects the next slot. A zero-row
chunk at this index may succeed and leaves the state unchanged. Empty successful
fresh analysis has a non-nil empty Events slice and initialized zero-origin Final;
empty non-nil mask is legal only with empty input. An error always yields nil
for batch results; a rejected scalar Push returns `Event{}, false, err`.

### 4.1. Missing slots, measured zero and silence

| Input state | Consumes index? | Accumulators | Alarm? |
| --- | --- | --- | --- |
| `valid=false`, any payload bits | Yes | Both reset to +0 | Never |
| `valid=true`, finite x (including zero) | Yes | Normal recurrence | If crossing |
| `valid=true`, non-finite x | No | Unchanged | ErrValue |
| Failed arithmetic or exhausted index | No | Unchanged | ErrRange |

Do not compact gaps, forward-fill them, or silently turn non-finite valid data
into a gap. `x=0` is an actual observation, not a reset. A gap and a silent
measurement produce the same zero Event/false return but different numerical
state; use the input mask and Snapshot to distinguish them. Delayed labels
need a caller-owned publication policy; do not insert newly arrived data into
an already published prefix without issuing a corrected source revision.

### 4.2. Canonical pseudocode (transactional scalar step)

```text
require initialized receiver
candidate := value copy of state
if candidate.Next == MaxInt64: return zero event, false, ErrRange
i := candidate.Next; candidate.Next++
if not valid:
    candidate.Positive = candidate.Negative = +0
    commit candidate; return zero event, false, nil
require finite x else ErrValue
z := RN64(exact quotient); require finite z else ErrRange
p,n := clipped independently rounded complete expressions
require finite p and n else ErrRange
if p >= h: event := (i,Up,p)
else if n >= h: event := (i,Down,n)
else: no event
if event exists: candidate.Positive = candidate.Negative = +0
else: candidate.Positive = p; candidate.Negative = n
commit candidate; return event and presence, nil
```

Every rejection returns before publishing the local candidate. The batch kernel
calls this same step on a private Stream, collects events and checks context
before returning `Result{Events, Final}`. PushBatch publishes the Final to the
receiver exactly once; Detect projects Events without a separate Result header.

## 5. State ABI, continuation and durable delivery

| State field | Invariant |
| --- | --- |
| `Version uint16` | Exactly 1; arithmetic identity includes the rounding and reset boundaries. |
| `Options Options` | Finite valid frozen parameters; canonical +0 for Center/Allowance. |
| `Next int64` | >= 0, next unconsumed absolute slot; MaxInt64 is an exhausted counter. |
| `Positive`, `Negative float64` | Both finite in [0,Threshold); both zero at Next=0; canonical +0. |

A structurally valid State may have both sums positive: k=0, h=4 and z=[2,-1]
yields P=N=1. Neither sum may equal h because an emitted event resets both.
Restore validates against the initialized receiver's canonical options;
NewFromState takes options from the snapshot, so validate the expected baseline
externally. Both reject invalid saved options as ErrState, not ErrOption.
A nil/zero-value Stream cannot be initialized by Restore; Snapshot returns the
zero State for those receivers (Version=0, not a restorable continuation).
State contains only values. A detached snapshot remains independent of later
updates; a clone copies event storage in addition to Final.

```text
  committed (Next,P,N)    → scan private chunk → error/cancel
             │                       │                │
             │                       │                └─ discard all events/state
             │                       ▼
             │                 final ctx check
             │                       │ success
             └──────────────────────► commit Final + return Events
```

One owner serializes every method on a Stream, including Snapshot. No locks
or synchronization are supplied. Independent streams and fresh batch calls
may run concurrently over immutable inputs. Do not mutate shared input buffers
while a scan is running. Scalar successful prefixes remain committed if a later
Push fails; a failed PushBatch rolls back the entire chunk, even when earlier
rows would have emitted events. Retry at the original Next.

Persist floats as exact binary64 bits or round-trip decimal numbers (Go's
standard JSON encoder/decoder into the typed State is one option for finite
values). Preserve the int64 index without conversion through a JSON float64 or
JavaScript Number; for cross-language transport encode it as an exact integer
or a decimal string in the outer schema. Include source ID and revision,
calibration/model ID, units, grid/horizon, origin and cursor, numeric ABI,
committed event cursor, and authenticated integrity metadata. A public hash or
structural State validation is not authentication and cannot verify prior history.

`NewFromState` is appropriate only after checking the trusted envelope. With
an independently fixed expected configuration, `New(expected)` + `Restore`
adds an explicit option-compatibility check. A numeric transaction does not
atomically commit broker offsets, external event delivery or downstream side
effects. Use an application-controlled transaction or idempotent event keys
(e.g. source revision + calibration ID + absolute event index + side), and
persist its committed state/cursor together with the associated output. For
corrections replay from a verified checkpoint preceding the changed slot;
start a new configuration/stream when changing Center, Scale, k or h.

<a id="executable-examples"></a>
## 6. Runnable workflows

### 6.1. Atomic chunk retry and continuation

The engineered example below models a monitoring service ingesting already
standardized residuals. A failed chunk contains a non-finite **valid** final
row; a separately declared gap may contain NaN without error. The last good
checkpoint is retained. Use `Analyze` when a batch must later become a stream.
All numeric inputs here are exact dyadic values, so the expected output can be
checked by hand. Paste this complete program into a local module that resolves
`github.com/lvlath/go` at the selected version. No public Playground run is implied.

<!-- executable: cusum-guide-retry -->
```go
package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/timeseries/cusum"
)

func run() error {
	ctx := context.Background()
	opts := cusum.Options{Scale: 1, Allowance: 0.5, Threshold: 3}
	// Two valid observations build P=2; the next valid observation crosses.
	first, err := cusum.Analyze(ctx, []float64{1, 2}, nil, opts)
	if err != nil {
		return err
	}
	fmt.Printf("checkpoint next=%d P=%.1f\n", first.Final.Next, first.Final.Positive)

	// In production, verify the source envelope and expected options first.
	stream, err := cusum.NewFromState(first.Final)
	if err != nil {
		return err
	}
	before := stream.Snapshot()
	bad := []float64{2, math.NaN(), -2, math.NaN()}
	mask := []bool{true, false, true, true}
	rejected, err := stream.PushBatch(ctx, bad, mask)
	if !errors.Is(err, cusum.ErrValue) || !rejected.IsNil() || stream.Snapshot() != before {
		return errors.New("chunk rollback failed")
	}
	fmt.Printf("rejected next=%d\n", stream.Snapshot().Next)

	// Retry all four slots, not merely the repaired last value.
	corrected := []float64{2, math.NaN(), -2, -2}
	chunk, err := stream.PushBatch(ctx, corrected, mask)
	if err != nil {
		return err
	}
	full, err := cusum.AnalyzeStandardized(ctx,
		[]float64{1, 2, 2, math.NaN(), -2, -2},
		[]bool{true, true, true, false, true, true}, 0.5, 3)
	if err != nil {
		return err
	}
	if !slices.Equal(full.Events, chunk.Events) || full.Final != chunk.Final {
		return errors.New("continuation disagrees with fresh analysis")
	}
	for _, event := range chunk.Events {
		fmt.Printf("slot=%d side=%+d score=%.1f\n", event.Index, event.Side, event.Score)
	}
	fmt.Printf("next=%d P=%.1f N=%.1f\n", chunk.Final.Next, chunk.Final.Positive, chunk.Final.Negative)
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
checkpoint next=2 P=2.0
rejected next=2
slot=2 side=+1 score=3.5
slot=5 side=-1 score=3.0
next=6 P=0.0 N=0.0
```

The two chunks have no overlapping rows. The failed chunk's provisional Up at
slot 2 is not published until the corrected batch succeeds. `Result.Final`
contains the only continuation needed by the numerical detector; events alone
cannot recover silent accumulated evidence. Use [the tutorial](TUTORIAL.md#cusum-foundations)
for the delayed-label alignment example.

<a id="causal-pipelines"></a>
### 6.2. Caller-side integration with neighboring packages

```text
  contiguous finalized closes         prior matured training observations
        │                                         │
   series.LogReturns                  stats / explicit calibration policy
   Values + Valid                                 │ frozen Center/Scale/k/h
        │                                         │
        ├───────────────────┐                     │
  forecast + matched target │                     │
        │                   │                     │
   matured loss + mask ─────┴──► scalar slot grid ├────► cusum
                                                        │ Event.Index
    closed OHLC → candleshape (Valid && Defined)         │
    scalar closes → pivots (KnownAt)                     │
    positive closes → doubleturn (BreakAt)               │
        │                                               │
        └──────────► availability-aware caller join ◄───┘
                                      │
                          diagnostic / cohort report
```

The arrows represent admitted data and explicit conversions, not Go imports.
CUSUM itself uses only the standard library. In particular:

- `series.LogReturns` accepts a nonempty, finite strictly positive contiguous
  price slice and produces length-preserving `Values`/`Valid` (first false).
  It has no mask argument; do not pass invalid price payloads or bridge missing
  quotes. Split into contiguous admitted runs and map outputs back onto the
  original grid, marking the first return after each gap unavailable. Supply
  that full grid and mask to CUSUM. `series.Validate` reports missing slots;
  it does not insert them.
- `stats.SummarizePopulation` accepts a finite nonempty training vector and
  returns `Mean` and `Variance`. A caller may select Center=Mean and
  Scale=sqrt(Variance) when the variance and scale are representable and scale
  positive. Do not convert a zero/underflowed variance into a hidden unit scale;
  choose and document a domain-supported baseline policy or reject calibration.
  Preserve the estimator and training cut-off. CUSUM does not fit either field.
- ATR measures price ranges; do not mix raw price ATR with fractional return
  units. It can inform a prior calibration in matching units, not an automatic
  evolving Scale. EMA/residual models must use only the information available at
  the declared decision instant. Already standardized inputs can use
  AnalyzeStandardized, but the upstream normalization's own rounding is part of
  that input contract, not a replacement for CUSUM's direct raw-input normalization.
- `candleshape` provides per-bar geometry, with separate Valid and Defined;
  join only measured shapes at finalized OHLC availability. `pivots` uses
  KnownAt for a confirmed extremum, `doubleturn` uses BreakAt for the later strict
  crossing. Preserve source, timeframe, grid and actual availability. A CUSUM
  alarm can be independent contextual evidence, not proof of a genuine reversal.
- An OLS/Ridge/ARIMA or external prediction model must be frozen on its held-out
  interval. LSTM supplies recurrent features, not a forecast head. Align predictions
  to actual targets; compute the chosen loss only after both are available.
  Maintain separate streams for distinct metrics, source IDs and horizons.

### 6.3. Practical scenarios and admission evidence

| Domain | Observation and baseline | Interpret Up / Down | External validation |
| --- | --- | --- | --- |
| XRP/USDT close monitoring | Log returns in basis points; prior admitted returns define fixed baseline | Persistent positive / negative relative return evidence | Out-of-sample false alarms, delay and coverage; no trade inference. |
| Forecast degradation | Absolute error in MW or domain units; prior matured errors only | Larger / smaller loss relative to baseline | Matched label IDs, model revision and paired held-out MAE. |
| Market-session gaps | Explicit aligned grid with missing slots | Reset at actual declared gap, not calendar inference | Independent session/coverage evidence. |
| Compressor RMS vibration | Fixed sensor and calibration revision, mm/s | Sustained higher / lower vibration level | Maintenance labels, other sensors, equipment operating mode. |
| Service p95 latency | One metric per completed reporting window, ms | Persistent latency deviation from fixed baseline | Traffic mix, quantile estimator, missing windows and incident evidence. |

The five [GoDoc examples](../timeseries/cusum/example_test.go) are executable engineered
fixtures, not exchange-audited historical records or production model claims:
`ExampleStream_Push_cryptoRegime`, `ExampleAnalyze_forecastDegradation`,
`ExampleDetect_sessionGap`, `ExampleNewFromState_checkpointReplay`, and
`ExampleStream_PushBatch_latencyRecovery`. The standalone
[`forecast_quality_monitor.go`](../examples/forecast_quality_monitor.go) preserves the engineered
XRP/USDT return fixture, includes a masked NaN and restart, and checks the
expected two events (including scores), scalar/batch/chunk parity and final
state. The verifier checks its exact stdout and exit status. Run from the module root:

```sh
go test ./cusum -run '^Example' -count=1
go run ./examples/forecast_quality_monitor.go
go run ./examples/verify.go -only quality -repeat
```

## 7. Calibration and interpretation (not automatic defaults)

For standardized independent Gaussian observations with a common variance,
a one-sided likelihood-ratio derivation for a hypothesized mean change of
magnitude delta>0 gives per-sample log-likelihood increment
`delta*(z-delta/2)` for an upward change. This motivates k=delta/2 in normalized
units under that model. A threshold h controls evidence accumulation; there
is no distribution-free mapping from h to probability or delay. Real returns,
absolute losses and latency windows may be dependent, asymmetric, heavy-tailed
or regime-dependent; the Gaussian derivation does not establish their alarm rate.

A reproducible calibration/evaluation protocol:

1. Define the observation, units, direction of deterioration, grid, provenance,
   eligible rows and reset policy before looking at held-out data. Record label
   maturity separately from forecast issue time.
2. Fit Center/Scale and select candidate k/h **only** inside the training period,
   using inner chronological validation. One configuration per source and metric.
   An allowance is a per-sample deduction, not a fixed dead zone for all history.
3. On independent stationary or dependent-data simulations of the chosen baseline,
   measure first-alarm run length (including censoring) and false alarms per
   valid exposure. `rng`, `bootstrap` and `montecarlo` can drive caller-owned
   reproducible experiments; each logical trial has its own detector. Keep gap
   and reset policies consistent with the intended deployment. A finite run
   with no alarm is censored, not evidence of infinite run length.
4. Inject controlled shifts at known times, measure delay conditional on eligible
   detection, and report pre-shift false alarms, misses/censoring and valid coverage
   separately. Do not credit a pre-shift alarm as a detection of a later shift.
5. Freeze the selected configuration; evaluate once on a genuinely held-out
   interval, comparing matched forecast losses to a baseline and reporting the
   excluded rows and actual available-at times. Record model/source revisions,
   options, seeds, output ledger and calibration cutoff. Alarm effectiveness
   and model MAE are separate metrics; do not claim risk reduction or profitability
   from synthetic event parity alone.

Larger k generally discounts smaller persistent shifts; larger h generally
requires more evidence. Once resets, finite samples and missing slots are
involved, repeated event counts need not be monotonic in either parameter.
Tune using an explicit workload and the actual reset semantics, not folklore
such as treating h=4 as a four-standard-deviation confidence level.

<a id="complexity-and-verification"></a>
## 8. Complexity, allocation and verification

| Operation | Time | Additional space |
| --- | --- | --- |
| New / NewFromState / Snapshot / Restore / IsNil | O(1) | O(1) |
| Push | O(1) | O(1), no heap allocation on successful path |
| Analyze / Detect / AnalyzeStandardized / PushBatch | O(n) | O(e+1), including owned events and constant scratch |
| Clone | O(e+1) | O(e+1), independent events |

n is input slot count (including gaps), e the number of emitted events. The
35-word exact path has a larger fixed arithmetic cost; it is bounded by
binary64 width, not by history size. Event capacity grows geometrically only
on demand, bounded conservatively by math.MaxInt/24 elements. Allocation
failure due to runtime OOM is not recoverable, and this bound is not a caller
memory budget. Detect does not allocate a Result header and may allocate no
heap storage on silence. Structured analysis includes a constant-size result
header; exact numerical scratch remains fixed. Serialization, input-grid
construction, model fitting, delivery and application replay storage are
separate costs, not part of the kernel measurement.

Use the actual selected go.mod and a compatible, version-pinned linter for
reproducible admission. Record the version actually executed; an @latest CI
installation is not a pin. The package contract
suite must remain external `package cusum_test` and exercise the exported
API without reflection, panic, unsafe, cgo, go:embed, or suppression of valid
lint findings. Independent rational tests use `math/big.Rat` to round z and
then each ternary expression independently. Exactly representable dyadic
suffix sums check reset behavior. Include midpoint and subnormal ties, both
normalization signs, the overflow boundary, dual resets, both accumulators
positive, all split points, corrected retry, cancellation polls, input/result
ownership, future-suffix independence and nilability. Fuzzing augments those
regressions; coverage alone does not prove correctness. The minimum coverage
is 92% total and for each instrumented production file; declaration-only
files are N/A.

```sh
gofmt -l cusum
# Run contract tests, examples, and the race detector.
go test ./cusum -count=1
go test -race ./cusum
go vet ./cusum
go test ./cusum -coverprofile=cusum.cover -count=1
go tool cover -func=cusum.cover
# Separate ordinary, frequent-event and wide-normalization workloads.
go test ./cusum -run '^$' -bench . -benchmem -count=5
# Check scenario and full repository admission gates.
go run ./examples/verify.go -only quality -repeat
go test ./...
go test -race ./...
go vet ./...
go run ./examples/verify.go
golangci-lint run
govulncheck ./...
```

Check file coverage using statement weights from the fresh profile, not rounded
function averages. Report toolchain, CPU, workload and exact command when
publishing performance; distinguish successful scalar zero allocation from
constructor, event list, structured result and serialization allocations.
The benchmark suite includes million-row inputs; no timing number is a universal
throughput guarantee. Verify on the target architecture rather than inferring
execution parity from cross-compilation alone.

## 9. Common mistakes and design boundaries

| Mistake | Correct interpretation |
| --- | --- |
| Use Options{} or let Scale=0 | Validate a real positive frozen scale; no hidden default. |
| Independently divide x and Center before subtraction | One exact represented-input quotient, rounded once. |
| Split P+z-k into two rounded operations | Certified exact pair or fixed-width complete expression. |
| Saturate at h or at MaxFloat64 | Check rounded finite range before threshold; Score is not clamped to h. |
| Reset only the firing side | Always reset both on event or gap. |
| Drop gaps or substitute a valid zero | Keep the absolute slot; mask false and reset. |
| Treat lack of events as missing result | Non-nil successful silence; Final may have nonzero sums. |
| Resume using the last event's score | Use the full State, including silent evidence and index. |
| Publish provisional events after a failed chunk | No partial result; retry the entire rejected chunk. |
| Share a Stream concurrently without serialization | One owner or caller-managed lock around all methods. |
| Change Center/Scale with each observation | New configuration/stream, with explicit source mapping. |
| Backdate a regime or join at an unavailable pivot | Join original indices and actual release/confirmation times. |
| Interpret Score as a probability or execution action | It is an alarm statistic in normalized units. |

For practical questions see the [CUSUM FAQ](FAQ_%26_TIPS.md#cusum-faq).
