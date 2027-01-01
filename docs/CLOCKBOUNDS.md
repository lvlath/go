<!--
File: docs/CLOCKBOUNDS.md
Package: github.com/lvlath/go/timeseries/clockbounds
Purpose: causal two-way clock-offset evidence, exact arithmetic and caller admission
Contract status: implemented; method causal-offset-envelope-v1
Scope: one identified clock pair and uninterrupted epoch; batch estimation only
License: AGPL-3.0-only
-->

# ClockBounds: causal clock-offset envelopes

[Package charter](../timeseries/clockbounds/doc.go) · [API](../timeseries/clockbounds/api.go) · [Types](../timeseries/clockbounds/types.go) · [Executable examples](../timeseries/clockbounds/example_test.go) · [Composition audit](../examples/clock_evidence.go)

## 1. What problem does this solve?

A local controller sends a request and receives a remote timestamp. The timestamp
was created somewhere between the local send and receipt; forward, processing
and reverse delays need not be equal. At an explicit local decision coordinate,
ClockBounds publishes the intersection of conservative offset envelopes implied
by the admitted evidence. The sign convention is **remote minus local**.

Applications include industrial sensor freshness checks, asymmetric transport
monitoring, distributed robot controllers, and diagnostic review of market-event
clock uncertainty. The result is a deterministic outer bound, conditional on
physical and provenance assumptions, not a point clock correction, probability
interval, synchronization protocol, or order-admission policy. An interval may
be wide or insufficient even when every transport response is structurally valid.

Use [ASOF](ASOF.md) to select a delivered revision on an already agreed clock,
[Series](SERIES.md) to validate a grid and preserve slots, and ClockBounds to
reason about uncertainty *between* clocks. There is no import edge between these
packages. The caller owns conversion, provenance, and feature readiness.

## 2. Coordinates, provenance and explicit policy

All time fields are integer nanoseconds, with nonnegative local and remote origins.
An input slice belongs to one identified pair of clocks and one uninterrupted epoch.
The caller must certify clock identity, quantization (rounding down), creation inside
the send/receive interval, the relative drift bound, and actual availability. An HTTP
Date header, an exchange event, a trade stamp and a separate time server can refer
to different clocks even on one venue. The package cannot infer their identity.

| Probe field | Admitted meaning |
| --- | --- |
| `Sequence` | Positive strictly increasing delivery key; gaps are legal. |
| `SentNS` | Local request send; earliest possible timestamp creation. |
| `ReceivedNS` | Local receipt; at least send; age is measured from this coordinate. |
| `AvailableNS` | Actual usable delivery, at least receipt and at most the decision cutoff. |
| `StampNS` | Nonnegative remote timestamp, aligned to the positive quantum. |
| `QuantumNS` | Width of the inclusive integer bucket `[StampNS, StampNS+QuantumNS-1]`. |

Availability is nondecreasing in original slice order. Equal availability requires
an independently certified sequence order. Concurrent requests can complete in a
different order from sending. Do not sort by send time, delete duplicates, infer
missing sequence IDs or silently truncate at a future row inside the estimator.

| Options field | Domain and interpretation |
| --- | --- |
| `AtNS` | Nonnegative explicit local decision time. |
| `MaxAgeNS` | Nonnegative inclusive receipt-age bound. Zero means receipt exactly at the cutoff. |
| `MaxRTTNS` | Strictly positive inclusive RTT bound. A zero-RTT probe is valid. |
| `DriftPPB` | Unsigned relative drift rate less than 1,000,000,000 ppb. Zero explicitly assumes constant offset. |
| `MinProbes` | Inclusive accepted-count requirement in `[1, MaxProbes]`. |

`MaxProbes = 65536` caps the entire supplied slice, including stale or slow rows.
Nil and empty slices are valid; the all-zero Options value is not. Unknown drift
or quantum has no implicit default. A caller must obtain a justified bound or
withhold the dependent feature. The estimate does not certify physical assumptions.

```text
 Local continuous epoch
    SentNS                 ReceivedNS        AvailableNS        AtNS
       │                        │                  │              │
       ├──── creation t_c ──────┤                  │              │
       └──────── maximum drift duration ─────────────────────────┘
                                └── decode / delivery ──┘
 Remote clock: [StampNS, StampNS + QuantumNS - 1] at t_c

 caller-owned evidence prefix ──► validate every row ──► count dispositions
                                             │
                                             ▼
                         exact wide endpoint intersection (second scan)
                                             │
                                 range check and status
                                             │
                                 final context gate
                                             ▼
                                  detached scalar Result
```

## 3. Mathematics and numerical domain

Let local time be the independent coordinate, and let the signed offset be
$\theta(t)=C_R(t)-C_L(t)$. Within the identified epoch assume

$$
|\theta(t_2)-\theta(t_1)| \leq \frac{D}{10^9}|t_2-t_1|,
\qquad 0 \leq D < 10^9.
$$

For a probe with send $s_i$, receipt $r_i$, stamp $z_i$, quantum $q_i$, and
decision $A$, the creation time $t_c$ lies in $[s_i,r_i]$. The true integer
remote stamp lies in $[z_i,z_i+q_i-1]$, so

$$
z_i-r_i \leq \theta(t_c) \leq z_i+q_i-1-s_i.
$$

Since $A\geq\mathrm{AvailableNS}_i\geq r_i\geq t_c\geq s_i$, use the *full*
send-to-decision duration to bound drift from creation to the decision:

$$
d_i=\left\lceil\frac{(A-s_i)D}{10^9}\right\rceil.
$$

$$
L_i=z_i-r_i-d_i,\qquad U_i=z_i+q_i-1-s_i+d_i.
$$

The true offset at $A$ is in every accepted interval under the assumptions;
therefore it is contained in

$$
[L,U]=[\max_i L_i,\min_i U_i].
$$

The drift allowance is applied once per side, not once for network delay and again
for age. No division by two of RTT occurs. For example, a stamp of 160 created
between local 100 and 140 with quantum 1 and constant offset admits every offset
in `[20,60]`. A midpoint of 40 discards valid asymmetric-delay explanations.

A nonempty intersection is a necessary outer condition, not a sufficient proof
of one feasible trajectory. Two simultaneous exact probes at local time 0 with
remote stamps 0 and 1 cannot both describe one clock. At `AtNS=2`, with
`DriftPPB=500000000`, the individual envelopes are `[-1,1]` and `[0,2]`.
The result is `[0,1]`, `Bounded` with minimum count 2; no global feasibility
solver is implied. `Conflict` establishes that at least one supplied assumption
or observation is inconsistent, not which clock is at fault.

### Exact arithmetic and representability

Let $M=2^{63}-1$. Validated local differences are in `[0,M]`; a drift product
has at most 93 bits, and individual endpoint magnitudes are below `3*M` (65
magnitude bits). The kernel widens before addition, subtraction and multiplication
of interval coordinates. `math/big.Int` quotient/remainder implements the
ceiling without `float64`, and mutable buffers are reused independently per call.
Only the final two extrema are checked for `int64` representability, even for a
conflict. A wide individual interval can be constrained by another observation;
rejecting it prematurely changes the contract. A representable endpoint pair does
not imply a representable signed width: use wide subtraction when consuming it.

With one accepted point probe `(100,100,100)` (send, receipt, stamp), quantum 1,
`AtNS=101`, and 1 ppb, the exact positive fractional drift rounds up to 1 ns;
`[-1,1]` is the published outer interval. Zero drift yields `[0,0]`.

## 4. API, classifications and ownership

```go
func Estimate(ctx context.Context, probes []Probe, opts Options) (*Result, error)
func EstimateAt(ctx context.Context, probes []Probe, opts Options, atNS int64) (*Result, error)
func (r *Result) IsNil() bool
```

`Estimate` is canonical. `EstimateAt` replaces only `AtNS` in a local copy of
`opts` and calls `Estimate`. Its explicit `atNS` is authoritative even when the
original `opts.AtNS` was invalid. Every other field, error, poll, tie rule and
result is unchanged. It does not select a prefix and is not a streaming update.
`Method` remains `causal-offset-envelope-v1`; the wrapper is an additive API and
not a change in the mathematical method. There is no default or midpoint facade.

Every successful result has `Used+TooOld+TooSlow == len(probes)` and its explicit
`AtNS`. Age strictly above `MaxAgeNS` is classified as `TooOld` before RTT;
only a nonstale probe strictly above `MaxRTTNS` becomes `TooSlow`. Both equalities
pass. The witnesses are earliest **original zero-based input indices**, independently
for each endpoint. Equal extrema never displace the earlier witness.

| Status (numeric code) | Condition after range admission | Published evidence |
| --- | --- | --- |
| `Insufficient` (1) | `Used==0` | Zero endpoints; both indices `-1`; counts retained. |
| `Conflict` (2) | `Used>0` and `LowerNS>UpperNS` | Both reversed extrema and witnesses retained; outranks count policy. |
| `Insufficient` (1) | Nonempty intersection but `Used<MinProbes` | Both endpoints and witnesses retained for diagnostics. |
| `Bounded` (3) | Nonempty intersection and enough used probes | Both endpoints and witnesses; zero width is legal. |

These are successful classifications, not sentinel errors. Status zero is
unclassified; an allocated zero-value Result is not a successful estimate.
`IsNil` checks only pointer presence (including typed nil) and structurally
satisfies `core.Nilable` without importing `graph/core`. All fields are scalar;
copy by value for an independent artifact. Caller mutation of inputs after return
is safe, but concurrent mutation during either pass is unsupported. Independent
calls may share read-only input; concurrent reads of a result require no writes.
There is no retained input reference, mutable cache, or stateful continuation.

## 5. Admission, error precedence and pseudocode

Errors are classified with `errors.Is`. There is no partial result on any error.
A nil context interface is rejected; arbitrary typed-nil custom implementations
are outside the supported context domain. A distinct cancellation cause is
preserved along with the standard context error.

| Ordered gate | Failure | Minimal witness |
| --- | --- | --- |
| Context interface | `ErrNilContext` | nil context |
| Initial context error | `context.Canceled` / `context.DeadlineExceeded` | terminated context, even with invalid options |
| Options | `ErrOptions` | `MaxRTTNS=0` or `DriftPPB=1000000000` |
| Complete input budget | `ErrResource` | 65,537 rows |
| Current row shape | `ErrProbe` | receipt before send, negative stamp, zero/misaligned quantum |
| Current row availability | `ErrFuture` | `AvailableNS>AtNS`, even if stale and slow |
| Current row order | `ErrOrder` | zero/duplicate/decreasing sequence or decreasing availability |
| Final range | `ErrRange` | unrepresentable selected endpoint after both scans |
| Final successful-publication poll | context error | cancellation before successful publication |

The three row gates run at each original index in order: a shape error in a later
row does not override an earlier order error. A later row failure anywhere in
admission does override any hypothetical arithmetic failure in an earlier row.
Cancellation observed at any polling boundary aborts the current phase. There is
no hard real-time cancellation guarantee; cancellation after successful publication
cannot retroactively invalidate a returned artifact.

```text
admit context, options, full count
initialize Insufficient, zero counters/endpoints, absent indices
for original row i:                        # first pass
    poll at each 256-row block boundary
    admit shape -> availability -> order
    count age rejection, else RTT rejection, else used
for original row i:                        # second pass
    poll at each 256-row block boundary, including rejected rows
    if rejected by the same filters: continue
    lazily initialize reusable wide operands
    compute exact d, L_i, U_i
    replace lower on strictly greater, upper on strictly smaller
if Used > 0:
    check final extrema representability
    publish private extrema and classify Conflict -> Insufficient -> Bounded
poll context before success
return detached Result
```

Both scans are linear, with O(1) algorithm-owned storage under bounded integer
widths. No sorted copy, accepted-index vector or per-probe output is created.
For repeated cutoffs, independent `EstimateAt` calls cost O(sum of supplied
prefix lengths); selecting and retaining historical prefixes is caller work.

## 6. Executable minimal workflow

This engineered example includes a third probe received before the decision but
not decoded until later. The entire admitted prefix produces `[20,49]` ns; passing
the full archive at the earlier cutoff is an explicit causal error. No live data
or external service is required.

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"github.com/lvlath/go/timeseries/clockbounds"
)

func run() error {
	ctx := context.Background()
	rows := []clockbounds.Probe{
		{Sequence: 1, SentNS: 100, ReceivedNS: 140, AvailableNS: 140, StampNS: 160, QuantumNS: 10},
		{Sequence: 2, SentNS: 160, ReceivedNS: 180, AvailableNS: 180, StampNS: 200, QuantumNS: 10},
		{Sequence: 3, SentNS: 190, ReceivedNS: 200, AvailableNS: 220, StampNS: 220, QuantumNS: 10},
	}
	// The adapter has certified the append order and clock identity for this epoch.
	const cut = 200
	policy := clockbounds.Options{MaxAgeNS: 100, MaxRTTNS: 40, DriftPPB: 0, MinProbes: 2}
	result, err := clockbounds.EstimateAt(ctx, rows[:2], policy, cut)
	if err != nil {
		return err
	}
	if result.Status != clockbounds.Bounded {
		return fmt.Errorf("unexpected status %d", result.Status)
	}
	fmt.Printf("offset=[%d,%d] witnesses=%d,%d\n", result.LowerNS, result.UpperNS, result.LowerIndex, result.UpperIndex)
	rejected, err := clockbounds.EstimateAt(ctx, rows, policy, cut)
	if !errors.Is(err, clockbounds.ErrFuture) || rejected != nil {
		return fmt.Errorf("unexpected late-probe result=%+v error=%v", rejected, err)
	}
	fmt.Println("late probe rejected")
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
offset=[20,49] witnesses=0,1
late probe rejected
```

Changing the second stamp to 260 in the admitted prefix gives `[80,69]`,
`Conflict`, witnesses `(1,0)`, even if `MinProbes` is raised to 3. An additional
slow row cannot remove that contradiction. See the external package tests for
empty, range, cancellation, ties, and extreme-precision cases.

## 7. Consuming the offset: freshness is a separate gate

For an event's remote inclusive integer bucket $[E_0,E_1]$, suppose its source
is the *same* remote clock as the accepted probes. If the estimate at $A$ is
$[L,U]$ and the caller can independently certify an upper bound $T$ on the
absolute local time separation between event creation and $A$, widen by

$$
\delta=\left\lceil\frac{TD}{10^9}\right\rceil.
$$

Then a conservative local-time interval is

$$
[T_{\min},T_{\max}]=[E_0-U-\delta,E_1-L+\delta].
$$

If the offset was estimated at receipt rather than the decision, bound the
entire possible event-to-receipt duration separately; also account for any other
translation time separation used by the adapter. A freshness threshold alone
does not establish this duration: using the desired window as the assumed drift
horizon would be circular. If the required bound is unknown, refuse conversion.
Use wide or proven-safe integer arithmetic for quantization, widening, signed
subtractions and narrowing. Do not compute `(L+U)/2` or `U-L` in int64 without a
range proof.

For a causal diagnostic freshness window `[max(0,A-W), A]`, also require the
local interval's upper endpoint to be no later than physical receipt, and
actual availability (including completion of the full dependency pair) to be
no later than `A`. Require the **entire** interval to lie inside the window:

$$
T_{\min}\geq\max(0,A-W),\qquad T_{\max}\leq R\leq V\leq A,
$$

where $R$ is physical receipt and $V$ is actual availability after all necessary
processing. A disjoint interval can prove a violation; a partially overlapping
one remains ambiguous and is withheld under this conservative diagnostic policy.
`Bounded` alone does not establish freshness, clock identity, sufficient precision
or statistical adequacy. The diagnostic policy is caller-owned and must never
silently weaken the existing future-event guard in an execution application.

On a clock step, reboot, suspend discontinuity or source change, open a new
caller-owned epoch. Preserve earlier outputs and old archives; do not concatenate
unrelated coordinates or recalibrate issued decisions. Numeric order alone cannot
identify every mixed epoch. Persist original source/session IDs, sequences, send,
receipt, availability, raw quantized stamp, policy, method, cutoff, classification,
counts and witnesses. Keep diagnostic uncertainty even for rejected event rows.
For a downstream acceptance experiment, compare with an independent source in at
least two continuous sessions; measure conflict frequency, offset widths, known
future versus ambiguous cases, and common readiness. Require zero late-probe
admissions in prior decisions. This is an external experiment, not a result
certified by a library test.

## 8. Reproducible examples and composition

| Executable package example | Practical evidence |
| --- | --- |
| `ExampleEstimate_industrialTelemetry` | Twelve probes and four event deliveries; full containment, partial window overlap, late decoder and inconsistent receipt. |
| `ExampleEstimate_asymmetricRoutes` | Twelve probes on opposite queueing routes; exact wide interval width, no midpoint assumption. |
| `ExampleEstimate_gatewayCongestion` | Twelve delayed probes plus four recovery exchanges; retained rejection counts and a new cutoff under the same policy. |
| `ExampleEstimate_conflictingSources` | Twelve mixed-source observations, conflict witnesses and externally identified separate source cohorts. |
| `ExampleEstimate_epochRestart` | Two twelve-probe epochs; reset-order rejection and detached historical evidence. |

All examples are deterministic engineered fixtures, not historical exchange or
plant telemetry. The standalone [clock evidence scenario](../examples/clock_evidence.go)
uses four real algorithm APIs in a Focused composition:

```text
 identified epoch + delivered probes ──► clockbounds ──► offset envelope ─┐
          └────────────────────────────► asof ──► receipt witness       │
 two displayed books ──────────────────► orderbook ──► exact imbalance  │
                                                                        ▼
                                                         caller freshness/readiness
                                                                        │
 fixed issue rule ──► frozen forecasts + masks ─────────────────────────┤
 separately matured targets ────────────────────────► forecastscore ◄───┘
```

The arrows are caller-side artifact routes, not kernel imports. The fixture has
five scheduled decisions across two epochs, two admitted books/forecasts, and
five mature labels. On the two common rows, Brier scores are 0.0625 and 0.25
for the demonstration rule and baseline, with gain 0.1875. Model coverage is
2/5, not 2/2; the other three rows retain explicit missing features. Changing a
future probe cannot change the earlier issued evidence. These engineered scores
prove the intended composition and cohort logic, not predictive skill.

## 9. Verification and performance

From the module root:

```sh
go test -count=1 ./timeseries/clockbounds
go test -race -count=1 ./timeseries/clockbounds
go test -run '^Example' -count=1 ./timeseries/clockbounds
go vet ./timeseries/clockbounds
golangci-lint run ./timeseries/clockbounds
go test -count=1 -covermode=atomic -coverprofile=clockbounds.cover ./timeseries/clockbounds
go tool cover -func=clockbounds.cover
go test -run '^$' -bench . -benchmem -count=5 ./timeseries/clockbounds
go run ./examples/clock_evidence.go
go run -race ./examples/clock_evidence.go
go run ./examples/verify.go -only clock_evidence -repeat
go run ./examples/verify.go -only clock_evidence -race
```

The external tests exercise sentinel precedence, exact inclusive boundaries,
all classifications, earliest witnesses, wide rescue and final range errors,
source mutation, nilability, context causes and cancellation at original block
boundaries. A small half-nanosecond lattice enumerates physically admissible
trajectories; a rational oracle independently rounds full signed endpoints. The
wrapper has direct checks for cutoff replacement, preserved policy, error parity
and no automatic trimming. Per-file coverage uses statement weight, not a rounded
average; the UES acceptance threshold is 92% for every executable production
file and the package as a whole.

Benchmarks measure the full public operation with 16, 1,024 and 65,536 probes
under all-used, 50%-rejected, late-conflict and 93-bit-product regimes. Fixture
construction and complete correctness checks occur outside the timed loop. Report
actual toolchain, CPU, repetitions and allocations; there is no throughput SLA or
zero-allocation guarantee. Caller-side buffering and asof joins have their own
resource costs, separate from the O(1) kernel workspace.

## 10. Pitfalls and safe extension

- Do not treat HTTP Date, trade time and an independent time server as one clock.
- Never replace interval endpoints by a midpoint or fit a drift rate from these bounds alone.
- Never use receipt as a substitute for actual availability, or later evidence to reissue history.
- Preserve age-before-RTT classification, inclusive boundaries, original order and witnesses.
- Do not confuse a valid zero offset with absent evidence, or a conflict with an API error.
- Do not check every individual endpoint against int64 before reduction; check the final extrema.
- Use `EstimateAt` only with a justified available prefix and explicit policy, not as a future-data filter.
- Keep external epoch and source provenance; a nonempty intersection cannot authenticate them.

[Time-series family](../timeseries/README.md) · [ASOF](ASOF.md) · [Tutorial](TUTORIAL.md#tutorial-clockbounds) · [FAQ](FAQ_%26_TIPS.md#faq-clockbounds) · [Engineering standard](lvlath_UES.md)
