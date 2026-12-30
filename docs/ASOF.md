<!--
File: docs/ASOF.md
Package: github.com/lvlath/go/timeseries/asof
Purpose: deterministic causal bitemporal evidence selection and integration guide.
Contract status: batch API with explicit policy facades and nilable result; no streaming.
Scope: clocks, revision precedence, validity, freshness, admission, verification.
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->

# ASOF — causal bitemporal evidence alignment

[Package charter](../timeseries/asof/doc.go) · [Public API](../timeseries/asof/api.go) ·
[Executable examples](../timeseries/asof/example_test.go) ·
[Decision-clock scenario](../examples/decision_clock.go) · [SERIES](SERIES.md)

## 1. What and why

An event timestamp identifies what happened; an availability timestamp identifies
when a particular version could first be used. The two coordinates are not
interchangeable. A candle may close at second 10 and reach a confirmed journal
at second 15; a decision at second 12 cannot use that candle. A motor sensor may
later publish an invalid correction to a sample that was previously admissible.
ASOF selects the original index of the latest event version actually available
at a decision cutoff. It never supplies a price or rewrites a source history.

The contract is deliberately not the usual latest-arrival join. Old events can
be delivered late; a lower revision can arrive after a higher revision. Invalid
winning versions mask prior evidence rather than being skipped. Every scheduled
decision is retained, including those for which no payload is usable.

All quantities are on **one nonnegative int64 nanosecond clock** for one source
and one session per call. The package accepts irregular arrivals, delayed
versions, duplicate decision times and equal-availability batches. It rejects
negative clocks, availability before the event, and non-strict delivery keys.
It does not infer UTC, exchange calendars, clock offsets or session identity.

## 2. ADR-TS-01-001 — owning package and boundary

**Decision:** use a separate `timeseries/asof` package with one canonical batch
facade and narrow delegating conveniences. Retain `timeseries/series` unchanged. The baseline `series.Validate`
accepts strictly increasing timestamps; `CadenceNS=0` disables grid checking,
not delta checks. `Lag` shifts by sample positions, and `WindowRanges` describes
complete index windows. None of these contracts models bitemporal revision
precedence. Extending them with implicit sorting, duplicate timestamp policy,
or event-time availability would change already supported behavior.

`graph/core` represents graph relationships; `numeric/matrix` represents dense
numerical algebra. Neither is needed for a scalar prefix maximum. No direct
algorithm-package imports are required. `asof` keeps only two indices beyond
its output, and does not depend on a matrix, map, sorted copy or queue.

`JoinResult.At` and `JoinResult.IsNil` support nil and zero-value receivers.
`IsNil` structurally implements `graph/core.Nilable` without a direct graph
import. `JoinAt` and `JoinExact` delegate to `Join` without introducing another
kernel or inferred defaults. These additive entry points preserve all existing
signatures, status values, error identities, resource gates, and type identities.
No streaming state, implicit clock policy, or new sentinel is introduced.

| Owner | Invariant or responsibility |
|---|---|
| Data adapter | Source/session identity, timestamps, payload versions, normalization and release evidence |
| ASOF | Original index of maximum eligible version, exact age, status, consumed prefix |
| Series | Finite, ordered data and contiguous index-grid transformations |
| Research caller | Feature publication, frozen decisions, label maturity, cohorts, comparison |
| Execution ledger | Confirmed executions, open obligations and risk policy |

Market and industrial-sensor consumers share the law: a newer invalid version
must block the earlier value for that event, and a delayed old event cannot
replace a more recent event. If a sensor requires deletion to restore the
previous event instead, that is a different operation; do not emulate it by
filtering `Valid=false` rows. If either real consumer cannot provide the clock
and revision laws, keep its adapter experimental until its source contract is
verified.

## 3. Exact mathematics

Write $E_i$ for event time, $A_i$ for availability, $R_i$ for revision,
$V_i$ for validity, $t$ for the decision and $H$ for the maximum event age.

$$
0 \le E_i \le A_i \le 2^{63}-1,\qquad 0 \le t,H \le 2^{63}-1.
$$

The input delivery key and winner key are different permutations:

$$
K_O(i)=(A_i,E_i,R_i),\qquad K_W(i)=(E_i,R_i,A_i).
$$

[Rendered key formula (CodeCogs)](https://latex.codecogs.com/svg.image?K_O%28i%29%3D%28A_i%2CE_i%2CR_i%29%2C%5Cquad%20K_W%28i%29%3D%28E_i%2CR_i%2CA_i%29)

The input requires strictly increasing lexicographic delivery keys. Queries
require nondecreasing decision times. Revisions occupy all of `uint64`; no
signed conversion, arithmetic increment or wraparound rule is imposed by Join.
The adapter must ensure that repeated event/revision identities have identical
payload and validity. ASOF does not store payloads and cannot prove identity.
An identical complete delivery key is always an order error.

$$
I(t)=\{i:A_i\le t\},\qquad b(t)=\operatorname*{argmax}_{i\in I(t)}^{\mathrm{lex}}K_W(i).
$$

![Eligible set and winner](https://latex.codecogs.com/svg.image?I%28t%29%3D%5C%7Bi%3AA_i%5Cleq%20t%5C%7D%2C%5Cquad%20b%28t%29%3D%5Coperatorname%7Bargmax%7D_%7Bi%5Cin%20I%28t%29%7DK_W%28i%29)

When $I(t)$ is empty there is no winner. Otherwise the unique maximum exists
because the strict delivery key and winner key contain the same three fields.
For a selected row, freshness is exact event age, not delay since receipt:

$$
\mathrm{AgeNS}=t-E_{b(t)},\qquad 0\le E_{b(t)}\le A_{b(t)}\le t.
$$

![Age formula](https://latex.codecogs.com/svg.image?%5Cmathrm%7BAgeNS%7D%3Dt-E_%7Bb%28t%29%7D)

The last chain proves the difference is representable even at `MaxInt64`.
Never compute freshness with `EventNS + MaxAgeNS`, whose sum may overflow.

| Priority | Status | Numeric code | Index | AgeNS |
|---|---|---:|---|---|
| No eligible row | Missing | 1 | -1 | 0 |
| Winning row invalid | Invalid | 2 | Original index | Exact age |
| Valid winner and age > H | Stale | 3 | Original index | Exact age |
| Valid winner and age <= H | Ready | 4 | Original index | Exact age |

Status zero is not an operational classification. At `MaxAgeNS=0`, a valid
winner is Ready only at its event time. An invalid winner remains Invalid even
if it is stale. Do not use a nonnegative index as a payload-readiness flag.

### 3.1 Canonical witness

For `MaxAgeNS=3` (all coordinates in nanoseconds):

| Index | EventNS | AvailableNS | Revision | Valid |
|---:|---:|---:|---:|---|
| 0 | 3 | 4 | 0 | true |
| 1 | 8 | 8 | 0 | true |
| 2 | 5 | 9 | 3 | true |
| 3 | 8 | 10 | 1 | false |
| 4 | 8 | 11 | 2 | true |
| 5 | 9 | 14 | 0 | true |

| DecisionNS | Index | AgeNS | Status | Eligible count at t |
|---:|---:|---:|---|---:|
| 2 | -1 | 0 | Missing | 0 |
| 4 | 0 | 1 | Ready | 1 |
| 7 | 0 | 4 | Stale | 1 |
| 9 | 1 | 1 | Ready | 3 |
| 10 | 3 | 2 | Invalid | 4 |
| 11 | 4 | 3 | Ready | 5 |
| 12 | 4 | 4 | Stale | 5 |
| 14 | 5 | 5 | Stale | 6 |

The last delivery at t=9 is index 2 but the correct winner is index 1.
At t=10, index 3 blocks index 1, regardless of the prior valid price. At t=11,
the higher valid revision restores the witness precisely on the age boundary.
At t=14, the new delivery is already stale. A later delivery of the same event
and revision changes the evidence index without changing event time or age
at any fixed decision; a later lower revision cannot replace the higher one.

## 4. Algorithm, invariants and resource bounds

```text
validate context, policy and count/byte budgets
validate every observation, then every query
allocate a detached result of q matches
cursor = 0; best = absent
for each decision t in input order:
    poll cancellation at the prescribed interval
    while cursor < n and observations[cursor].AvailableNS <= t:
        poll cancellation independently in this inner loop
        replace best iff candidate's winner key is greater
        cursor++
    emit Missing or classify the winning evidence by Invalid > Stale > Ready
poll cancellation immediately before publication
return matches and cursor
```

```text
             ┌── event/revision key selects the maximum ──┐
Delivery     │                                            ▼
order ───► [eligible prefix: 0 ... cursor-1] | future rows | best
                     ▲                        excluded       │
                     │                                       ▼
                 cutoff t                           classify once
```

After each consumed row, `best` is the maximum winner key in the consumed
prefix. Adding a row can only replace that maximum or leave it unchanged.
The next decision cannot decrease the eligible prefix, so the previous
maximum is a sufficient state. Equal event and revision on a later scanned
row imply greater availability after strict delivery admission; the kernel
uses the equivalent `Revision >= previous.Revision` tie-break in that branch.
No losing row can become the maximum merely because a query advances: it
remains dominated by an already eligible row. Validity and age classify the
maximum after selection and never participate in it. This establishes
induction over consumed rows and all nondecreasing decisions.

If two structurally valid streams have identical available prefixes at t,
future-only suffix changes cannot affect any `Matches` up to t. The guarantee
is about source coordinates and admitted observations, not the accuracy of
an adapter's clock evidence. A malformed future suffix rejects the entire
call instead of producing a partial valid prefix.

| Phase | Time | Extra storage beyond output |
|---|---|---|
| Header and budget | O(1) | O(1) |
| Complete observation admission | O(n) | O(1) |
| Complete query admission | O(q) | O(1) |
| Prefix scan/classification | O(n+q) | O(1) |
| Total | O(n+q) | O(1) |

One detached `[]Match` of length q and one result object are published on
success. The count and byte admission precede allocation and traversal.
For Go gc targets the `Match` bound is 16 bytes for 32-bit words and 24 for
64-bit words; it is derived from machine word size, the status field plus
padding, and `int64`. The check uses `q <= MaxInt / matchStorageBytes` rather
than a potentially overflowing product. This is an arithmetic representability
check, not an assurance of physical RAM, runtime allocation limits or a
recovery mechanism for a fatal runtime OOM. The caller selects realistic
count budgets.

The loops poll cancellation at the beginning and every 256 elements; the
observation admission, query admission, outer query loop and inner delivery
loop are independently bounded. Context is also checked before each phase and
just before publication. This is a logical-work bound, not a real-time bound.

## 5. Public API and ownership

```go
func Join(ctx context.Context, observations []Observation, queries []Query, opts Options) (*JoinResult, error)
func JoinAt(ctx context.Context, observations []Observation, decisionNS int64, opts Options) (*JoinResult, error)
func JoinExact(ctx context.Context, observations []Observation, queries []Query, maxObservations, maxQueries int) (*JoinResult, error)
func (r *JoinResult) At(i int) (Match, bool)
func (r *JoinResult) IsNil() bool
```

| Entry point | Choose it when | Preserved policy and cost |
|---|---|---|
| `Join` | Align a chronological decision schedule | Explicit age and count budgets; O(n+q) time, O(q) result |
| `JoinAt` | Audit one isolated decision, including its consumed count | Exactly `Join` with one query; O(n) time and O(1) result |
| `JoinExact` | Require zero event age at all decision times | Exactly `Join` with MaxAgeNS=0 and explicit positive limits; O(n+q) |

`JoinAt` is not a per-row fast path: it validates the entire input, including
future deliveries. Do not call it in a loop for a chronological schedule; the
repeated admission would cost O(nq). `JoinExact` does not discard delayed
records. A delayed invalid winner is Invalid; a delayed valid winner is Stale.
Ready implies `EventNS == AvailableNS == DecisionNS` on the validated clock.
Both wrappers publish the same complete artifact and preserve canonical
cancellation checks, diagnostics, precedence, and ownership.

| Carrier | Fields and law |
|---|---|
| Observation | EventNS, AvailableNS: int64; Revision: uint64; Valid: bool |
| Query | DecisionNS: int64 |
| Options | MaxAgeNS: int64 >= 0; MaxObservations, MaxQueries: positive int |
| Match | Index: int; Status: Status; AgeNS: int64 |
| JoinResult | Matches: []Match; Consumed: int |

`At` returns a scalar copy and true for every existing position, including
Missing. Nil receiver, negative index and indices outside Matches return
`Match{}, false`. Its boolean denotes a position, not readiness. `IsNil`
reports pointer absence (including a typed nil held in an interface), never
validates fields. An allocated zero-value or successful empty result is not nil.

| Result state | IsNil | At(0) |
|---|---|---|
| nil pointer | true | zero Match, false |
| allocated zero value | false | zero Match, false |
| successful empty result | false | zero Match, false |
| successful result containing Missing | false | Missing match, true |

`Consumed`
counts all deliveries with `AvailableNS <= last DecisionNS`, including losing
revisions, and equals zero for empty queries. It is not a validation count.

Nil and non-nil empty input slices are equivalent. Empty success has a non-nil
result pointer and non-nil empty Matches. Options zero value is invalid because
both limits must be positive. Observation and Query zero values are legal;
Match zero value is not a published classification. A nil result is a failed
or absent result. Successful results own their scalar slices; no input or
context is retained. Independent calls may share read-only inputs and results
may be read concurrently. Callers must synchronize all mutation. Copying a
JoinResult struct by value aliases its public slice; use an explicit slice
copy when a second independently mutable result is needed.

### 5.1 Failure order

1. Nil context interface: `ErrNilContext`.
2. Completed context: `context.Canceled` or `context.DeadlineExceeded`.
3. Options, in order MaxAgeNS, MaxObservations, MaxQueries: `ErrOptions`.
4. Observation count, then query count and byte-size representation: `ErrBudget`.
5. Observation rows in index order: event clock, availability clock, then delivery key: `ErrClock` or `ErrOrder`.
6. Query rows in index order: decision clock, then nondecreasing order: `ErrClock` or `ErrOrder`.

Cancellation at subsequent phase gates or polling points interrupts remaining
checks. A distinct `context.Cause` is retained along with `ctx.Err()` through
`errors.Is`; a standard cancellation error is otherwise returned unchanged.
Input errors include the original row index and field, never its value.
Caller-created context causes may carry caller-owned diagnostics. A nil
interface is rejected; a custom context with an unusable typed-nil receiver
is outside the supported domain. Any error returns nil, including cancellation
at the last gate. No sorting, normalization or partial publication occurs.

## 6. Safe minimal executable example

```go
package main

import (
    "context"
    "fmt"
    "github.com/lvlath/go/timeseries/asof"
)

func main() {
    observations := []asof.Observation{
        {EventNS: 8, AvailableNS: 8, Valid: true},
        {EventNS: 5, AvailableNS: 9, Revision: 3, Valid: true},
        {EventNS: 8, AvailableNS: 10, Revision: 1, Valid: false},
    }
    values := []float64{0, 42, 0} // Zero is a valid engineered measurement.
    queries := []asof.Query{{DecisionNS: 9}, {DecisionNS: 10}}
    opts := asof.Options{MaxAgeNS: 3, MaxObservations: 3, MaxQueries: 2}
    r, err := asof.Join(context.Background(), observations, queries, opts)
    if err != nil {
        fmt.Println(err)
        return
    }
    for i := range queries {
        m, ok := r.At(i)
        if !ok || m.Status != asof.Ready {
            fmt.Printf("row %d withheld (index=%d status=%d)\n", i, m.Index, m.Status)
            continue
        }
        fmt.Printf("row %d value=%.0f index=%d\n", i, values[m.Index], m.Index)
    }
}
// Output:
// row 0 value=0 index=0
// row 1 withheld (index=2 status=2)
```

The five runnable package examples cover sensor correction, candle revision,
quote outage, independent session reset, and immutable early replay. Each
uses at least twelve engineered observation rows; no market data or secret
configuration is embedded.

### 6.1 Operational examples and interpretation

Run `go test ./timeseries/asof -run '^ExampleJoin_' -v`. The five deterministic
GoDoc programs use engineered measurements with documented units and policies:

| Scenario | Actual use of the result | Protected failure |
|---|---|---|
| Motor-temperature gateway | Celsius maintenance-review classification, full scheduled denominator | Older correction, invalid calibration, age-bound recovery |
| Confirmed market journal | Indicative fixed-position USD notional, separate withheld marks | Equal-delivery revisions, stale revision arrival, invalid retransmit |
| Quote-feature outage | Basis-point width review, including valid zero | Reconnect backlog is not fresh evidence |
| Vibration gateway restart | Two independent twelve-row sessions, JoinExact on the second | No cross-session evidence or delayed exact-time payload |
| Water-treatment flow replay | Frozen evidence, isolated JoinAt audit and low-flow review | Future corrections cannot repair earlier published decisions |

Each line includes original index, event and availability times, revision,
actual age and status; only Ready rows read the corresponding payload. The
engineering thresholds demonstrate caller-side interpretation, not approved
industrial safety setpoints, executable prices, or historical market results.

## 7. Composition, evidence and adapter protocol

For [divergence](DIVERGENCE.md), the caller maps actual admissible delivery to the first eligible original closed observation row. ASOF uses nanosecond coordinates, whereas divergence uses row indices; never cast one coordinate system into the other. Seal equal-delivery groups and retain gaps and source revisions.

```text
 confirmed source deliveries (append-only)    decision schedule (unchanged)
                       │                              │
                       └─────────► ASOF ◄─────────────┘
                                    │
                          indices, ages, statuses
                                    │
                         caller-owned readiness mask
                      ┌─────────────┴────────────┐
                      ▼                          ▼
                SERIES returns              ACF(mask)
             contiguous runs only      descriptive coverage audit
                      │
             frozen feature artifact
                      │
          caller-side label maturity gate
```

This is caller-side artifact flow, not a mandatory Go import graph. The
standalone decision-clock example aligns three engineered feeds; one is late,
stale and then invalid. It validates the actual decision grid with `series`,
computes simple returns on each **jointly ready contiguous run**, and verifies
all return values and masks independently. The first row of every run has no
return. Dropping blocked rows and joining the surrounding price segments would
create a fictitious adjacent return. A held but still Ready quote may yield a
valid zero return; that is a declared decision-grid policy, not a new trade.
`acf` is applied to the full binary readiness indicator as a descriptive
clustering diagnostic, not to gap-filled prices and not as a trading feature.

For a composite feature record the maximum availability of all required inputs,
including the actual completion of the transformation. A false readiness flag
means an absent feature and an availability marker of zero; a true flag at
zero time is permitted. Same physical timestamps require an independently
proven order within the tick, or distinct logical times. Keep original query
and source indices, session, source ID, source clock version, revision, age,
classification, policy version and publication time in the consumer's durable
record. Never re-issue an earlier feature as if a later replay had been known
at the original cutoff.

The [decision-clock example](../examples/decision_clock.go) demonstrates a local label-maturity predicate, retaining the exclusive horizon end, issue index and actual label availability; that program does not implement fold splitting, purge, embargo, model fitting or evaluation.

For chronological evaluation use the now implemented [evaluation/walkforward](WALKFORWARD.md) API. The caller maps Ready evidence and any additional transformation availability into FeaturesReady/FeaturesAt on the common clock, preserves the scheduled Issue/Key and fixes HorizonEnd before outcomes. Set absent timestamps to zero under false flags. `Split` supplies Role/CanIssue at issuance and, after independent target reconciliation, period-local CanScore. ASOF Ready alone never establishes label maturity. The [causal split audit](../examples/causal_split_audit.go) separately demonstrates `series`, `walkforward` and `pairedloss`; neither scenario implies a direct ASOF-to-WalkForward import or a completed application comparison.

### 7.1 First v23 comparison and rollback

Use the unchanged scheduled decision coordinates and original journal. The
adapter compares the old v23 selection to ASOF in shadow mode, not in order
execution. Record an immutable common decision identity, old/new selected
source coordinates, actual availability, status, age and cause of difference.
Separate never-recorded, late, stale, invalid, missing-required-input and
clock-rejected decisions; retain all scheduled rows in the denominator.
`Ready` is not sufficient for liquidity, execution or profitability. No
confirmed price may be filled from future data; no open obligation may be
discarded when quotes are missing. If only a local reception timestamp is
known, use a separate source/feature version and do not claim exchange event
provenance. A real consumer must verify its release-time and revision evidence.

Roll back by selecting the former adapter path, leaving the original append-only
journal and frozen decision history unchanged. Do not delete diagnostic results
or rewrite prior availability during rollback. Private v23 replay and product
admission are separate from the mathematical package acceptance.

## 8. Verification and performance

```sh
gofmt -l timeseries/asof examples/decision_clock.go examples/verify.go
go test ./timeseries/asof -count=1 -coverprofile=asof.coverage.out
go tool cover -func=asof.coverage.out
go test -race ./timeseries/asof -count=1
go vet ./timeseries/asof
golangci-lint run ./timeseries/asof
go test ./timeseries/asof -run '^$' -bench '^BenchmarkJoin$' -benchmem -count=3
go test ./timeseries/asof -run '^$' -bench '^BenchmarkJoinScaling$' -benchmem -count=3
go run ./examples/decision_clock.go
go run ./examples/verify.go -only decision_clock -repeat -race
```

All package tests are external `asof_test` tests, with an independent full-scan
oracle in `test_helper_test.go`. The finite corpus contains all 583,569
strictly ordered subsets of up to five of the 20 delivery keys on the grid
0..3 with revisions 0..1 and both possible validity flags. Six age policies
and six queries (including a repeated query and a late query) give 21,008,484
match comparisons. Structurally valid combinations include adversarial
inconsistent repeat-validity data, which the kernel cannot reject by design.
The facade tests additionally compare JoinAt and JoinExact against the canonical
call and independent scan, including nilability inside an interface, extreme clocks,
error precedence, detached ownership, and identical cancellation polling.
The tests also assert every context poll in a selected deterministic schedule,
including an inner-loop cancellation, future-suffix validation, all sentinel
classes, extreme signed clocks, extreme unsigned revisions, ownership,
concurrent reads and independent calls. Fuzzing supplies additional bounded
valid and reordered streams. Coverage is statement-weighted per instrumented
file; it is not a branch or mathematical proof. In particular the enormous
query-count overflow branch is proved by integer bounds rather than a forced
huge allocation in a safe external test.

Benchmarks measure the full public call including validation and allocation,
not just the scan. The fixtures cross n=1,024, 86,400 and 1,000,000 with q=n
or floor(n/300), and 0% or 50% revision rows. The final query consumes the
whole fixture. `ns/row` divides by n; `ns/item` divides by n+q. B/op includes
allocator size classes and result object overhead. The scaling benchmark
compares 250k, 500k and 1M rows at fixed density and revision share. No
wall-clock threshold is a unit test: a linearity proof and controlled repeated
measurements serve different purposes. Run the repository-wide vet, test,
race, pinned linter, scenario runner and coverage gates on the target toolchain
before release.

## 9. Common mistakes

| Mistake | Correct policy |
|---|---|
| Binary search for latest delivery and return it | Search eligibility, then maximize event/revision/availability |
| Drop invalid rows | Keep them in competition; classify the winner afterward |
| Use availability age | Subtract EventNS from DecisionNS |
| Treat duplicate delivery keys as harmless | Reject with ErrOrder; deduplication belongs to source adapter |
| Treat a valid zero as Missing | Gate payload by Ready, not numeric value |
| Ignore unused suffix or empty-query validation | Validate the entire input before allocation |
| Merge sessions or independently join chunks of one session | Keep session boundary explicit; batch API has no continuation |
| Treat `Consumed` as the last validated row | It counts eligibility, not admission coverage |
| Claim prefix invariance proves source release time | Verify release provenance in the caller |
| Treat `IsNil()==false` as usable evidence | Check At and Status independently |
| Run JoinAt once per decision in a large replay | Use one Join over the ordered schedule |
| Claim `Ready` proves tradability or label maturity | Keep liquidity, execution and evaluation as separate contracts |

License: AGPL-3.0-only. See the repository LICENSE.
