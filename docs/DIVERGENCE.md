<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  File: docs/DIVERGENCE.md
  Package reference: github.com/lvlath/go/indicators/divergence
  Purpose: teach causal correspondence of confirmed price and feature extrema.
  Contract status: implemented batch API; the package charter and source govern behavior.
  Scope: original row coordinates, confirmed extrema, availability, unique directional
  matching, strict geometric evidence and caller-side publication and evaluation.
  License: AGPL-3.0-only.
-->

# Divergence: causal confirmed-extrema matching

[Package charter](../indicators/divergence/doc.go) · [API](../indicators/divergence/api.go) ·
[Executable examples](../indicators/divergence/example_test.go) ·
[Tutorial](TUTORIAL.md#divergence-foundations) · [FAQ](FAQ_%26_TIPS.md#divergence-faq) ·
[Composite scenario](../examples/confirmed_extrema.go)

## 1. Choose the mathematical operation

`divergence` answers two questions: which already available, independently
confirmed feature extremum could be paired with a confirmed price extremum;
and at which original observation coordinate did the complete geometric
witness first become available? Its evidence is useful for auditing an additional
momentum or flow feature alongside a baseline selection rule. It is not a reversal
prediction, a price target, a trading instruction, or an estimate of probability.

| Operation | Owner | Boundary |
| --- | --- | --- |
| Scalar oscillator, momentum or another aligned feature | `indicators/rsi`, another numerical package or caller | Freeze the transformation, units and readiness; retain original rows. |
| Strict local extrema and mathematical confirmation | [`timeseries/pivots`](PIVOTS.md) | Complete valid windows, strict ties, separate Index and KnownAt. |
| Actual delivery, session and source versions | Caller, optionally using [`timeseries/asof`](ASOF.md) for bitemporal alignment | Align only admitted information to the original row grid; complete equal-delivery groups. |
| Unique leftward correspondence and strict signed geometry | `indicators/divergence` | Match, Pair, Event, Unmatched. |
| Local price pattern and subsequent crossing | [`market/doubleturn`](DOUBLETURN.md) | Different geometry and a distinct later trigger, not this matching operation. |
| Discrete distribution shift | [`numeric/information`](INFORMATION.md) | Jensen-Shannon divergence between distributions, not extremum matching. |
| Outcomes, costs, coverage and operational decisions | Caller and owning evaluation/execution packages | Common chronological cohorts, independent target maturity, confirmed fills and risk. |

Only `timeseries/pivots` is a direct algorithm import of `indicators/divergence`.
RSI, ASOF, and evaluation packages are optional caller-side composition. There
is no dependency on graph/core, numeric/matrix or numeric/information. Do not
create RSI-specific or MACD-specific implementations of the matcher.

```text
  Original finalized price rows ──► pivots.DetectResult ──► price events
                │                                               │
                └─► aligned feature ─► pivots.DetectResult ─► feature events
                                                                │
  Caller: shared session + actual delivery + versions ──────────┤
                                                                ▼
                                                        divergence.Match
                                                                │
                                        detached Pairs + Events + Unmatched
                                                                ▼
                                    publication ledger / independent evaluation
```

Arrows above mean artifact flow; the direct Go import is `divergence -> pivots`.

## 2. The three time coordinates and admission

Write I(X) for `X.Pivot.Index`, K(X) for `X.Pivot.KnownAt` and A(X) for
`X.AvailableAt`. All three are nonnegative int64 original row coordinates,
not Unix nanoseconds or a duration. One call covers one uninterrupted valid
session, one feature version and one coordinate system.

$$
0\le I(X)<K(X)\le A(X),\qquad X.\mathrm{Value}\in\mathbb{R}_{\mathrm{finite64}}.
$$

![Index, confirmation and actual delivery](https://latex.codecogs.com/svg.image?0%5Cle%20I%3CK%5Cle%20A)

| Field | Meaning | Example |
| --- | --- | --- |
| Index | Original extremum location | Price high at row 9 |
| Pivot.KnownAt | First mathematically possible confirmation after the right shoulder closes | Row 11 |
| AvailableAt | First actual admissible delivery to the consuming process | Row 12 |
| Pair.KnownAt | Maximum delivery of its price and feature records | Row 12 |
| Event.KnownAt | Maximum delivery of its two complete pairs | Row 12 for the second pair |

Price and feature streams each require strictly increasing Index and
Pivot.KnownAt, and nondecreasing AvailableAt. Only `pivots.Peak` and
`pivots.Trough` are admitted. Finite negative spreads and subnormals are
valid; signed zero levels are normalized to positive zero only on copies.
The matcher does not re-detect extrema or prove the caller's delivery claims.

A missing source observation is not the same as an unmatched price or a
missing extremum. A false validity mask preserves the original row. Segment
on any real gap, warmup discontinuity, feature revision or session boundary.
Do not concatenate valid runs or compact row indices. A caller using ASOF's
nanosecond evidence must explicitly map actual release to the first eligible
closed row, respecting source order and completeness. Never cast nanoseconds to
row numbers or use an old timestamp as evidence of earlier receipt. If the
order within a physical timestamp is unknown, defer publication to a later
logical tick instead of inventing an ordering.

### Options (no implicit defaults)

| Field | Domain | Units and semantics |
| --- | --- | --- |
| MaxLag | int64 >= 0 | Maximum inclusive price index minus feature index; zero means exact-index correspondence. |
| MaxSpan | int64 > 0 | Maximum inclusive distance between consecutive matched same-kind price indices. |
| MinPriceMove | finite float64 >= 0 | Strict signed price movement in original price units. |
| MinFeatureMove | finite float64 >= 0 | Strict signed feature movement in its own units. |
| MaxPoints | int > 0 | Maximum combined count of both input streams, including unmatched/unused points. |

Zero Options is invalid. Zero amplitude thresholds mean strict nonzero moves;
they do not allow equality. Options do not control confirmation shoulders,
publication delay, gap filling, percentage scaling or risk. Set these policies
before evaluating outcomes.

## 3. Directional matching, retirement and two independent chains

For the current price P consider the not-retired same-kind feature records with
both availability and leftward distance admitted:

$$
C(P)=\{F:\operatorname{kind}(F)=\operatorname{kind}(P),\ A(F)\le A(P),\ 0\le I(P)-I(F)\le L,\ F\text{ not retired}\}.
$$

$$
F^*(P)=\arg\max_{F\in C(P)} I(F),\qquad L=\mathrm{MaxLag}.
$$

![Causal leftward candidate](https://latex.codecogs.com/svg.image?A_F%5Cle%20A_P%2C%5Cquad%200%5Cle%20I_P-I_F%5Cle%20L)

Process prices in increasing Index order (therefore nondecreasing availability).
At equal availability admit all index-eligible features before each price.
No right-hand feature is eligible even when it has already arrived. A late
feature may enter at a later price, but cannot repair a past match. Selecting
one feature permanently retires it and every earlier feature of its kind.

For each kind retain only the immediately previous successful pair. A price
without a match clears **only that kind's** previous pair. A price of the
other kind cannot break this chain. When a successful current pair is too far
from its previous anchor (`span > MaxSpan`), do not evaluate its differences;
retain the current pair as the new anchor. Every other successful pair also
becomes the next anchor, even when the thresholds do not produce a witness.

## 4. Strict geometric mathematics and arithmetic range

For consecutive matched pairs of one kind, first admit the price-row span:

$$
0<I(P_2)-I(P_1)\le S,\qquad S=\mathrm{MaxSpan}.
$$

Then compute both differences in binary64, in their original units:

$$
\Delta P=P_2.\mathrm{Value}-P_1.\mathrm{Value},\qquad
\Delta F=F_2.\mathrm{Value}-F_1.\mathrm{Value}.
$$

Both must be finite before **any threshold predicate**. Finite operands may
produce infinity. For example, `MaxFloat64 - (-MaxFloat64)` overflows; this is
`ErrRange`, not an ordinary non-signal. An excessive span never evaluates
these differences. Binary64 subtraction, not exact rational subtraction, is
the comparison domain; no epsilon, normalization, relative slope, implicit
clipping or hidden-divergence mode is provided.

$$
\begin{aligned}
\mathrm{Bearish}&\iff \operatorname{kind}=\mathrm{Peak}\ \land\ \Delta P>\theta_P\ \land\ \Delta F<-\theta_F,\\
\mathrm{Bullish}&\iff \operatorname{kind}=\mathrm{Trough}\ \land\ \Delta P<-\theta_P\ \land\ \Delta F>\theta_F.
\end{aligned}
$$

![Bearish geometry](https://latex.codecogs.com/svg.image?%5CDelta%20P%3E%5Ctheta_P%2C%5Cquad%5CDelta%20F%3C-%5Ctheta_F)
![Bullish geometry](https://latex.codecogs.com/svg.image?%5CDelta%20P%3C-%5Ctheta_P%2C%5Cquad%5CDelta%20F%3E%5Ctheta_F)

Equality to either bound suppresses the witness, but still advances the pair
anchor. The positive and negative labels describe geometry, not the probability
or direction of a future outcome. At most one event can be emitted per second
pair, and adjacent events can share an anchor (not a feature matched twice).

## 5. Publication and determinism proof

$$
T_{\rm pair}=\max(A(P),A(F))=A(P),\quad
T_{\rm event}=\max(T_1,T_2)=T_2=A(P_2).
$$

The equalities follow from eligibility and nondecreasing price availability.
An output row can share its publication coordinate with other outputs. Publish
complete groups, in original price order. Do not deduplicate by KnownAt alone.

**Blocked-head lemma.** If the next feature has I(F)>I(P), strict index growth
excludes every later feature. If A(F)>A(P), nondecreasing availability excludes
every later feature. Thus the eligible feature prefix can be advanced with one
cursor; neither a skip nor a search over the remainder is needed.

**Dominance and retirement.** Within that prefix the latest unconsumed candidate
of each kind dominates all earlier candidates of that kind. It has the smallest
lag and wins maximal-index selection. If it has expired, every earlier candidate
has expired too; since price indices grow, expiration is permanent. Consuming
it retires it and all earlier candidates. Two candidate slots and two previous
pair slots suffice; no queue or sort is required.

```text
validate context -> options -> budget -> price -> feature
allocate bounded detached ledgers
for price in original index order:
    poll price cursor
    while feature head is both leftward and actually available:
        poll feature cursor; retain latest candidate of its kind; advance
    if candidate absent or expired:
        clear current kind candidate and previous pair; count miss; continue
    consume candidate; append Pair
    if previous pair of this kind exists and span is admitted:
        compute both differences; reject nonfinite difference
        if both strict inequalities hold: append Event
    replace previous pair of this kind
check cancellation; publish complete artifact
```

**Prefix invariance.** Append valid new records whose availability is strictly
later than a completed cutoff T. For every old price with A(P)<=T, none of
these records can satisfy the availability test. Induction over the unchanged
price prefix gives identical candidate choice, retirement, misses, previous
anchors and ordered event fields, including normalized float bits on the same
numeric environment. This is a statement about successful calls under the same
options, not a guarantee that a malformed or over-budget suffix will succeed.
Appending records at T itself can alter decisions: seal equal-delivery groups
before publication. A historical revision must have a separate identity; never
use a successful replay to rewrite decisions that were issued earlier.

**Complexity.** Validation and matching each traverse at most p+f points.
Time O(p+f), auxiliary space O(1), result capacity O(min(p,f)). Each successful
pair consumes one unique point from each stream. Each ledger reserves at most
m=min(p,f) entries, so on the supported 32/64-bit Go layouts its conservative
payload bound is 56+280m bytes (Pair <=88, Event <=192, header <=56), including
when no pair matches. Count admission uses subtraction and byte admission uses
division, before allocation. MaxPoints is not a physical memory guarantee;
allocator overhead, input storage and the caller's concurrent jobs are excluded.
Cancellation is checked before stages, every 256 logical steps of the scans and
cursors and before successful publication; this is not a hard real-time deadline.

## 6. Canonical Go surface, ownership and errors

```go
func Match(ctx context.Context, price, feature []Point, options Options) (*MatchResult, error)
func MatchEvents(ctx context.Context, price, feature []Point, options Options) ([]Event, error)
func MatchLatestEvent(ctx context.Context, price, feature []Point, options Options) (Event, bool, error)
func (r *MatchResult) At(i int) (Event, bool)
func (r *MatchResult) LatestEvent() (Event, bool)
func (r *MatchResult) IsNil() bool
```

| Surface | Result and cost | When to use |
| --- | --- | --- |
| Match | Pairs, Events, Unmatched; O(p+f) | Canonical audit, coverage and complete publication. |
| MatchEvents | Transfers owned Events from full Match; same peak memory/time | Event-only consumption after coverage is recorded elsewhere. |
| MatchLatestEvent | Last historical event or zero,false; same full Match cost | Single historical lookup when no result exists yet. |
| At | O(1) value query on the current event ledger | Indexed inspection; not a source-coordinate lookup. |
| LatestEvent | O(1) last current event; no rerun | Reuse a complete existing result, including absence. |
| IsNil | O(1) receiver-presence check | Structural nilable; not readiness, validity or freshness. |

Success produces non-nil slices even with empty input, and
`len(result.Pairs)+result.Unmatched == len(price)`. Pair stores both Point
values and its KnownAt; Event stores both Pair values, Kind (`Bullish=1`,
`Bearish=2`) and its KnownAt. Caller-owned result memory is detached from inputs
and from other calls. Events do not alias Pairs. `At` and `LatestEvent` return
value copies and are nil-safe; `At` rejects negative and out-of-range positions
with `Event{}, false`. A non-nil zero result is not proof of successful Match.

The most recent event may be historical even if the last price matched or
was unmatched. To use it at a cutoff, require `ok`, `KnownAt <= cutoff`, and
an independently configured age rule. A last-only projection must not be used
as a complete publication ledger. Independent calls may share read-only inputs;
concurrent mutation of input or result slices is unsupported.

| Admission priority | Condition | Error |
| --- | --- | --- |
| 1 | nil context interface | ErrNilContext |
| 2 | observed cancellation or expired deadline | ctx.Err() |
| 3 | invalid options | ErrOptions |
| 4 | combined count or representability bound | ErrBudget |
| 5 | price stream, each individual record before ordering | ErrEvent then ErrOrder as applicable |
| 6 | feature stream, same row priority | ErrEvent then ErrOrder as applicable |
| 7 | admitted comparison produces nonfinite difference | ErrRange |

Use `errors.Is`, not error-string parsing. Stream diagnostics name the offending
input and position; arithmetic diagnostics identify the second price row.
Cancellation checkpoints also occur between stages. All failures return nil
canonical result; wrappers return nil or zero,false plus the unchanged error.
An empty witness ledger is normal success, not an error, zero coverage or proof
that every price matched. A context must satisfy the standard context contract;
no reflection-based discovery of arbitrary typed-nil implementations is used.

## 7. Hand-checkable executable example

For the golden peak-only fixture, `MaxLag=2`, `MaxSpan=8`, strict thresholds
1 and 2, the first two matched pairs yield movements +3 and -5. Price row 14
cannot consume feature row 13 until 17, so the miss breaks the peak chain.
Price row 19 starts again. Delaying the second feature from 12 to 13 or changing
MinFeatureMove from 2 to 5 removes the only event. Negating both series and
changing Peak to Trough yields the symmetric Bullish witness at row 12.

| Price (I,K,A,value) | Feature (I,K,A,value) | Result |
| --- | --- | --- |
| (4,6,6,100) | (3,4,5,72) | Pair at 6 |
| (9,11,12,103) | (8,9,12,67) | Bearish at 12 |
| (14,16,16,107) | (13,14,17,60) | Unmatched at 16 |
| (19,21,21,111) | (18,19,20,56) | New anchor at 21 |

```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/indicators/divergence"
    "github.com/lvlath/go/timeseries/pivots"
)

func peak(i, k, a int64, value float64) divergence.Point {
    return divergence.Point{Pivot: pivots.Event{Kind: pivots.Peak, Index: i, KnownAt: k, Value: value}, AvailableAt: a}
}

func run() error {
    prices := []divergence.Point{peak(4, 6, 6, 100), peak(9, 11, 12, 103), peak(14, 16, 16, 107), peak(19, 21, 21, 111)}
    features := []divergence.Point{peak(3, 4, 5, 72), peak(8, 9, 12, 67), peak(13, 14, 17, 60), peak(18, 19, 20, 56)}
    opts := divergence.Options{MaxLag: 2, MaxSpan: 8, MinPriceMove: 1, MinFeatureMove: 2, MaxPoints: 8}
    result, err := divergence.Match(context.Background(), prices, features, opts)
    if err != nil {
        return err
    }
    fmt.Printf("pairs=%d misses=%d events=%d\n", len(result.Pairs), result.Unmatched, len(result.Events))
    if event, ok := result.LatestEvent(); ok {
        fmt.Printf("bearish=%t price rows=%d,%d publish=%d\n", event.Kind == divergence.Bearish, event.First.Price.Pivot.Index, event.Second.Price.Pivot.Index, event.KnownAt)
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
pairs=3 misses=1 events=1
bearish=true price rows=4,9 publish=12
```

The last price arrived at 21; the latest event remains at 12. It is not a
new event at 21. The six executable package examples use engineered operational
inputs, not historical trading records. They cover weakening momentum, signed
spread recovery, delayed delivery, threshold audit, separate sessions, and
mixed-kind batched publication on 14 irregular price/feature relations.

## 8. Composite scenario: causal RSI evidence on finalized rows

`examples/confirmed_extrema.go` uses `rsi.Compute` within a contiguous closed
run and maps its aligned values and validity back to original rows. It combines
price and feature readiness, calls `pivots.DetectResult` twice with explicit masks,
and checks strict complete windows by independent enumeration. It projects
confirmed points into the same coordinate system, then uses `Match` and checks
exact-index correspondence independently. It replays the first pair at j-1, j
and j+1 and delays one feature's delivery without changing its confirmation.
The original fixture includes a missing initial row and a final unclosed row.
The scenario's immediate-delivery assumption is explicit, not a market-data claim.

```sh
go run ./examples/confirmed_extrema.go
go run ./examples/verify.go -only confirmed_extrema -repeat -race
```

The engineered replay reports 40 original rows, 38 finalized, first RSI ready
at row 6, 31 matched pairs and five witnesses. With the selected delayed feature
it reports 30 pairs, one miss and three witnesses. One missed pair can remove
both its own comparison and the next same-kind comparison. The program prints
PASS only after its checks; the verifier checks the entire Output block.

## 9. Application adapter: history, publication and independent evaluation

The following is a caller-side integration specification, not a new public API
or a claim about private application internals. In a consumer where
`internal/patternlab/signals.go:TailSignals` reads the last three bars, preserve
that responsibility. A separate history and publication adapter owns both
confirmed ledgers. Never make a three-bar function infer an older extremum or
retroactively change an issued decision.

### 9.1 Admission, identity and publication protocol

1. Freeze instrument/venue, grid/session, feature definition and version,
   pivot shoulder options, matching Options, data-revision ID and cutoff policy.
   Maintain the original schedule and validity masks; do not turn zero volume
   into missing data or a missing observation into a valid zero.
2. In close order, update each admitted feature and detect extrema only from
   complete valid windows. Store Index, Pivot.KnownAt, value, kind and the first
   actual delivery mapped to AvailableAt. If a gap or incompatible revision
   occurs, start a separate session retaining original offsets. A delayed
   out-of-order record that violates monotone delivery requires a documented
   refusal or new revision; sorting by Index alone cannot make it causal.
3. Close a delivery group only when completeness is proved. Run Match over the
   immutable admitted prefix of both ledgers, including the necessary history;
   the library does not persist streaming state. Do not drop prior anchors to
   implement a sliding batch unless that new policy is explicitly evaluated.
4. Persist the complete new event group with its original price and feature
   coordinates, all four confirmations and availabilities, values, Kind and
   KnownAt. Keep an external publication cursor and actual emission time; the
   geometric availability row does not prove the process emitted immediately.
   Use a stable identity such as (instrument, venue, session, data revision,
   feature version, policy ID, second price Index, Kind). A repeated identity
   with differing contents is a conflict, not an update to historical decisions.
5. Freeze decisions before outcomes. Keep independent counters for scheduled
   rows, valid sessions, price confirmations, matched and unmatched prices,
   late confirmations, stale/expired candidates (if computed by caller-side
   diagnostics), missing source rows and complete witness groups. Match itself
   exposes only pair/event ledgers and the aggregate Unmatched counter; it does
   not attribute causes or expose late counters.

### 9.2 Fair experiment and stop criteria

Compare on the same predeclared episode IDs and original decision schedule:

| Variant | Available information | Separate evidence |
| --- | --- | --- |
| A: baseline selection | Existing features only | Retain every scheduled opportunity, including refusals. |
| B: feature sampled at price extrema | Sample value available at decision time | No feature-extremum confirmation; not a divergence.Match equivalent. |
| C: confirmed pairs | Both confirmations actually available, geometric strict rules | Report pair coverage and delay, including no-witness successes. |

Use an availability-qualified feature value in B, not its eventual historical
revision. Use mature, common targets across admitted variants for forecast
metrics; also report the full schedule coverage before intersection. Freeze
thresholds, freshness and model versions before the independent control period.
If scores are used, use appropriate paired forecast metrics; do not substitute
Bullish/Bearish for a probability. Overlapping pairs/events are not independent;
use calendar blocks and independent outcome accounting when estimating variation.

For a closed-session cut report matched/confirmed-price counts, events, lost
or late confirmations, delay from extremum to mathematical confirmation,
confirmation to delivery, and delivery to actual issue. Keep denominators and
age quantiles in row units (or separately measured elapsed time), plus unknown
outcomes and coverage. Compare net effect after declared execution delay, spread,
fees, slippage and fill/exit uncertainty. Geometry is not evidence of execution.

Predeclare the maximum acceptable delay, minimum coverage, cost stress policy,
minimum meaningful improvement and required independent calendar blocks with
the application owner. If delay/coverage limits fail or the independent net
comparison deteriorates beyond the registered tolerance, disable the feature
for decisions and retain the diagnostic ledger; do not widen MaxLag after
viewing outcomes. Insufficient independent data means no promotion. There is
no universal numeric disable threshold in this library.

### 9.3 Negative controls and replay checks

- Replace or reorder the future arrival suffix without changing its admitted
  prefix, complete delivery groups or revision. After admission, earlier
  publication records must be field-for-field unchanged. Invalid delivery order
  must be rejected rather than repaired with retrospective availability.
- Delay one feature confirmation's actual receipt across a price cutoff. The
  corresponding old match must be absent, and a later eligible feature must not
  change it. Separately record how many later comparisons disappear on reset.
- Mask a missing interval, including a volume feed outage. No compression, no
  fabricated zero and no cross-session pair comparison. A genuine valid zero
  volume must instead pass the owning feature's numeric/mask contract.
- Re-run a completed group with identical records and policy: the evidence
  must be identical; the caller's deduplication must not issue it twice.

## 10. Verification and pitfalls

From the selected repository root, using its Go version and pinned linter:

```sh
gofmt -l indicators/divergence
go vet ./indicators/divergence
go test -count=1 ./indicators/divergence
go test -race -count=1 ./indicators/divergence
go test -covermode=atomic -coverprofile=divergence.cover ./indicators/divergence
go tool cover -func=divergence.cover
go test ./indicators/divergence -run '^Example' -count=1 -v
go test ./indicators/divergence -run '^$' -fuzz '^FuzzMatchOracle$' -fuzztime=5s
go test ./indicators/divergence -run '^$' -fuzz '^FuzzPointAdmission$' -fuzztime=5s
go test ./indicators/divergence -run '^$' -bench . -benchmem -count=3
go run ./examples/verify.go -only confirmed_extrema -repeat -race
go test ./...
go vet ./...
golangci-lint run
```

External `divergence_test` tests compare complete typed ledgers and binary64
bits against an exhaustive candidate-set oracle (no production cursor), with
seeded cases, native fuzzing, strict thresholds, overflow, order/precedence,
retirement, prefix, aliasing, nilability, projection and cancellation regressions.
Coverage must reach 92% both package-wide and per instrumented production file;
files without instrumented statements are N/A. Coverage is not mathematical
proof or branch coverage. Benchmark preparation separately from Match for
512, 16384 and 262144 combined points, sparse and grouped confirmations,
dense matches and no matches. Report time, B/op, allocs/op and toolchain.

| Mistake | Correct action |
| --- | --- |
| Backdate an event to the second extremum | Use Event.KnownAt and actual external issue time. |
| Match a right-side feature or wait for a later publication | Enforce both leftward index and availability; do not revise old pairs. |
| Compare only prior signaling pairs | Every successful pair becomes the next same-kind anchor. |
| Match through a missed price or source gap | Same-kind miss resets its chain; caller separates real sessions. |
| Treat equality as divergence | Both inequalities are strict, even when thresholds are zero. |
| Short-circuit after one failed amplitude | Check both differences for range failure before either threshold. |
| Use LatestEvent as a group ledger or stream | Read all Events in price order; LatestEvent is a historical value query. |
| Declare a non-nil result or positive witness count a successful strategy | Inspect Unmatched, source validity, independent outcomes, costs and policy limits. |

License: AGPL-3.0-only. See the repository LICENSE.
