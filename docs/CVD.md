<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/CVD.md
  Package: github.com/lvlath/go/market/cvd
  Purpose: exact classified-volume prefixes and feed-quality audit.
  Contract status: implemented batch API; package GoDoc and source are normative.
  Scope: provenance, reset law, exact integer domains, error and ownership semantics,
    causal composition, executable workflows and operational limitations.
-->

# Cumulative Volume Delta (CVD)

`cvd` computes the signed contribution of each already classified observation and
its exact cumulative value from a caller-selected reset. It keeps unclassified
quantity in an independent unsigned channel and preserves the classification
method. A successful numerical result is not a certificate of market coverage.

## Contents

1. [Domain and data admission](#1-domain-and-data-admission)
2. [API and policy selection](#2-api-and-policy-selection)
3. [Mathematics and integer boundaries](#3-mathematics-and-integer-boundaries)
4. [Algorithm, validation and ownership](#4-algorithm-validation-and-ownership)
5. [Worked trace and Go usage](#5-worked-trace-and-go-usage)
6. [Operational workflows](#6-operational-workflows)
7. [Composition and limitations](#7-composition-and-limitations)
8. [Verification and resource model](#8-verification-and-resource-model)

## 1. Domain and data admission

A `Trade` has `Volume uint64` in a fixed integer quantity unit and `Side` in
{Unknown, Buy, Sell}. Buy and Sell denote the initiating/aggressive side, not the
side of a particular account. Zero quantity is a record, not a missing observation.
`reset []bool` is aligned one-for-one with `trades`. The first flag is mandatory
for a nonempty input; consecutive true flags start successive one-record segments.
The caller owns the chronology and boundaries. No timestamps, prices, time zones,
venue calendar, classifiers or trade IDs are inferred by the kernel.

| `Method`                | Meaning                              | Upstream evidence                                                          |
|-------------------------|--------------------------------------|----------------------------------------------------------------------------|
| `ExchangeAggressor` (1) | Exchange-supplied aggressor label    | Venue schema and interpretation of maker/taker flags                       |
| `QuoteClassified` (2)   | Causal quote-based classification    | Quote available as of the execution, tie policy and classifier version     |
| `TickRule` (3)          | Direction from price changes         | Previous eligible execution, equal-tick carry policy and version           |
| `IntrabarProxy` (4)     | Signed interval volume approximation | Interval definition and candle-direction rule, not a true trade-side label |

Use a single instrument, quantity scale and classifier version per result. The
upstream manifest should retain the venue, instrument, source revision, sequence
IDs and gap evidence, timestamp/availability cutoff, tie ordering, classifier
version, quantity unit, and segment calendar. Normalize decimal volumes with an
explicit exact scale and check that the resulting integer is representable before
calling CVD. Do not silently round quantities, drop unknown records, synthesize
missing trades, or label a proxy as exchange aggressor flow.

For multiple classifier methods, create separate artifacts. A supported Method
is only provenance supplied by the caller; the package cannot verify that a
particular side label is correct. Feed coverage is also an external property.

## 2. API and policy selection

Import `github.com/lvlath/go/market/cvd`. The three facades share exactly one validator
and kernel. Every method and reset vector is explicit; there is no default method.

| Facade                                       | Policy                           | Use                                                        |
|----------------------------------------------|----------------------------------|------------------------------------------------------------|
| `Compute(ctx, trades, reset, opts)`          | `Options{Method, UnknownPolicy}` | Configured research and production pipelines               |
| `ComputeStrict(ctx, trades, reset, method)`  | `RejectUnknown` (0)              | Reject every unknown side, including zero quantity         |
| `ComputeTracked(ctx, trades, reset, method)` | `TrackUnknown` (1)               | Retain unknown quantity and flag incomplete classification |

A zero `Options` value is invalid because `Method(0)` is unsupported. An unknown
`Side` enum code is rejected under both policies; it is not normalized to `Unknown`.
All facades return `(*Result, error)`. They preserve every channel, including
empty channels, and the same error precedence. `(*Result).IsNil()` returns true
exactly when the receiver is nil, even through a `core.Nilable` interface. It does
not inspect masks or classify errors. No production dependency on `core` is needed.

| Result field    | Type       | Interpretation                                                           |
|-----------------|------------|--------------------------------------------------------------------------|
| `Delta`         | `[]int64`  | Signed contribution of the current observation                           |
| `Cumulative`    | `[]int64`  | Signed prefix including the current observation                          |
| `UnknownVolume` | `[]uint64` | Unclassified quantity prefix, including the current observation          |
| `Valid`         | `[]bool`   | Numerically defined classified prefix; true at every successful position |
| `Complete`      | `[]bool`   | No positive unknown quantity since the current segment origin            |
| `Method`        | `Method`   | Unchanged classification provenance                                      |

## 3. Mathematics and integer boundaries

Let `V_i` be the unsigned quantity, `s_i` the mathematical sign (+1, -1, 0 for
Buy, Sell, Unknown respectively), and `r_i` equal 1 for a reset, 0 otherwise.
The sign is a mathematical mapping, not the numeric value of the `Side` enum.
Define `C_-1 = U_-1 = 0` for the first record.

![Signed delta and reset prefix](https://latex.codecogs.com/svg.image?D_i%3Ds_iV_i%2C%5Cquad%20C_i%3DD_i%2B%281-r_i%29C_%7Bi-1%7D)

![Independent unknown prefix and masks](https://latex.codecogs.com/svg.image?U_i%3D%5Cmathbf%7B1%7D_%7Bs_i%3D0%7DV_i%2B%281-r_i%29U_%7Bi-1%7D%2C%5Cquad%20Valid_i%3Dtrue%2C%5Cquad%20Complete_i%3D%28U_i%3D0%29)

The unknown recurrence applies only when `TrackUnknown` admits the record.
Because U is nonnegative and never decreases except at a reset, and overflow is
rejected, `Complete = (UnknownVolume == 0)` is exactly equivalent to a sticky
false completeness flag after a positive unknown quantity. A known trade cannot
restore completeness. Tracked Unknown(0) changes neither prefix nor completeness.
Strict mode rejects it before arithmetic. A reset discards both preceding totals
before admitting the current observation, so a positive Unknown at a reset is
immediately incomplete in the new segment.

### Signed and unsigned domains

| Quantity                          | Accepted range         | Failure                                             |
|-----------------------------------|------------------------|-----------------------------------------------------|
| Buy volume                        | 0 through 2^63 - 1     | `ErrOverflow`                                       |
| Sell volume                       | 0 through 2^63         | `ErrOverflow`                                       |
| Tracked Unknown volume            | 0 through 2^64 - 1     | Unsigned prefix overflow, not signed delta overflow |
| Delta and every Cumulative prefix | -2^63 through 2^63 - 1 | `ErrOverflow`                                       |
| Every UnknownVolume prefix        | 0 through 2^64 - 1     | `ErrOverflow`                                       |

For ordinary magnitudes `V <= MaxInt64`, exact unsigned decomposition gives
`V = H*2^32 + L`, where `0 <= H <= 2^31-1` and `0 <= L <= 2^32-1`.
The implementation writes all eight bytes in a fixed little-endian representation,
reads two uint32 words, widens each to int64, and reconstructs `(H << 32) | L`.
The shifted high word and low word occupy disjoint bit ranges, and their maximum
combined value is MaxInt64. No lossy narrowing, sign-bit reinterpretation,
floating conversion, host-endian assumption or heap-backed arbitrary precision is
required. The Sell-only endpoint is returned directly as MinInt64; it must never
be represented as a positive int64 or negated as MinInt64.

For an admitted signed delta `D` and preceding prefix `C`, addition is allowed
only when `C <= MaxInt64 - D` for `D > 0`, or `C >= MinInt64 - D` for `D < 0`.
These bounds are themselves representable, including `MinInt64 - MinInt64 = 0`.
The unsigned accumulator admits `V` only when `V <= MaxUint64 - U`.

Every output prefix is mandatory. The sequence Buy(MaxInt64), Buy(1), Sell(1)
fails at index 1 even though its mathematical final total would fit. The same
rule applies at the lower bound and to unsigned unknown prefixes before a later
reset. Even a representable sum cannot admit an unrepresentable individual delta.

### What can be inferred from incomplete classification?

For the admitted records only, if every unknown quantity were eventually assigned
Buy or Sell, the true signed prefix would belong to the interval

![Uncertainty envelope](https://latex.codecogs.com/svg.image?C_i-U_i%5Cleq%20C_i%5E%7Bclassified%5C%2Cafter%5C%2Cresolution%7D%5Cleq%20C_i%2BU_i)

This is a conservative envelope, not necessarily every reachable integer (whole
record quantities may constrain the reachable sums). It is not an estimate of
missing executions or mislabeled known records. Computing the envelope can exceed
int64: use caller-side checked or wider arithmetic. CVD does not return these
bounds or an inferred completion.

## 4. Algorithm, validation and ownership

```text
context -> options -> shape -> initial anchor -> output size
                       |
                       v
             allocate five output channels
                       |
                       v
        input index i, ascending (one pass)
           | poll at 0, 1024, 2048, ...
           | reset before current record if requested
           | validate side/policy and signed delta
           | check/add unsigned unknown prefix if Unknown
           | check/add signed prefix
           v
    Delta | Cumulative | UnknownVolume | Valid | Complete
                       |
                       v
          final context check -> publish Result
          any error           -> nil + error
```

| Failure                                                | Classification     | Stage                                          |
|--------------------------------------------------------|--------------------|------------------------------------------------|
| Nil context interface                                  | `ErrNilContext`    | Before input access                            |
| Context canceled or expired                            | `ctx.Err()`        | Entry, record 0/every 1024, before publication |
| Invalid Method, then invalid UnknownPolicy             | `ErrInvalidOption` | Before shape, including empty input            |
| Different input lengths                                | `ErrShape`         | Before first anchor                            |
| Missing initial true flag                              | `ErrAnchor`        | Nonempty input only                            |
| Unrepresentable output payload size                    | `ErrOverflow`      | Before allocating outputs                      |
| Invalid side or rejected Unknown                       | `ErrSide`          | First failing record                           |
| Unrepresentable Delta, unknown prefix or signed prefix | `ErrOverflow`      | First failing record/channel                   |

Use `errors.Is` for classification. Error strings include useful field/index
context where appropriate but are not a machine protocol. `ErrNilInput` is a
reserved sentinel: nil slices have length zero, so unequal lengths return
`ErrShape`. Both nil/empty inputs with valid options produce non-nil empty slices
and the selected Method, provided the context remains active through publication.
A typed-nil custom context is unsupported. Cancellation is cooperative; it is
not a hard deadline bound on allocation or an individual operation.

All failures discard the private result. The caller retains ownership of inputs,
which are neither mutated nor retained. The caller owns each successful output
slice; channels and independent calls do not alias one another. Concurrent calls
may read the same immutable inputs. Concurrent mutation of inputs during a call
or unsynchronized mutation of the same result by callers is unsupported.

## 5. Worked trace and Go usage

| Record    | Reset | Delta | Cumulative | UnknownVolume | Valid | Complete |
|-----------|-------|------:|-----------:|--------------:|-------|----------|
| Buy 5     | true  |     5 |          5 |             0 | true  | true     |
| Sell 3    | false |    -3 |          2 |             0 | true  | true     |
| Unknown 2 | false |     0 |          2 |             2 | true  | false    |
| Buy 1     | false |     1 |          3 |             2 | true  | false    |
| Unknown 0 | false |     0 |          3 |             2 | true  | false    |
| Sell 4    | true  |    -4 |         -4 |             0 | true  | true     |

The following complete program demonstrates tracked diagnostics and strict admission
on the same preclassified records. The fixture is engineered, not exchange history.

```go
package main

import (
    "context"
    "errors"
    "fmt"

    "github.com/lvlath/go/market/cvd"
)

func main() {
    ctx := context.Background()
    trades := []cvd.Trade{
        {Side: cvd.Buy, Volume: 5},
        {Side: cvd.Sell, Volume: 3},
        {Side: cvd.Unknown, Volume: 2},
        {Side: cvd.Buy, Volume: 1},
        {Side: cvd.Unknown, Volume: 0},
        {Side: cvd.Sell, Volume: 4},
    }
    reset := []bool{true, false, false, false, false, true}
    r, err := cvd.ComputeTracked(ctx, trades, reset, cvd.ExchangeAggressor)
    if err != nil {
        fmt.Println(err)
        return
    }
    fmt.Println(r.Delta, r.Cumulative, r.UnknownVolume)
    fmt.Println(r.Valid, r.Complete)
    strict, err := cvd.ComputeStrict(ctx, trades, reset, cvd.ExchangeAggressor)
    fmt.Println(strict.IsNil(), errors.Is(err, cvd.ErrSide))
}
```

```text
[5 -3 0 1 0 -4] [5 2 2 3 3 -4] [0 0 2 2 2 0]
[true true true true true true] [true true false false false true]
true true
```

## 6. Operational workflows

The [five executable package examples](../cvd/example_test.go) are deterministic
synthetic scenarios. They demonstrate actual decisions and diagnostics, not
claimed economic benefits or live market performance.

| Example                      | Data and result                                                                                | Engineering decision                                                                     |
|------------------------------|------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| `ExampleCompute_divergence`  | 16 gold-futures-like executions, +4 price ticks, final CVD -163 contracts                      | Investigate contemporaneous quotes and depth; divergence alone does not prove absorption |
| `ExampleCompute_sessions`    | 100,000 executions, European +50,000 and US -62,500 contracts; separately day-anchored -12,500 | Reconcile explicit session and daily origins on disjoint data                            |
| `ExampleCompute_feedQuality` | Separate partitions with unknown labels, missing sequence IDs, and clean coverage              | Quarantine incomplete classification or a sequence gap independently                     |
| `ExampleCompute_proxy`       | 48 executions and 12 signed interval proxies on the same population                            | Preserve separate Method labels and compare aligned interval endpoints                   |
| `ExampleCompute_boundary`    | Full signed endpoints and deliberately adversarial integer magnitudes                          | Reject unrepresentable deltas or intermediate prefixes; route to reconciliation          |

The [standalone audit](../examples/cvd/main.go) generates three synthetic
50,000-record expected partitions, then compares the classified prefixes with
independent sequence coverage and reports release or quarantine per partition.
It is an offline admission example, not an exchange client or trading strategy.

```sh
go test ./cvd -run '^Example' -count=1 -v
go run ./examples/cvd
```

## 7. Composition and limitations

- **VolumeProfile:** use the same admitted executions, normalized tick/lot units
  and source manifest. VolumeProfile measures unsigned executed volume per price
  bin; CVD measures chronological signed flow. A POC is not a CVD level.
- **VWAP:** choose compatible actual resets for a price-volume benchmark and CVD.
  VWAP readiness is governed by weight; it is not CVD classification completeness.
- **OBV and A/D:** these use candle-derived signs/weights; they cannot certify
  exchange aggressor order flow. `IntrabarProxy` likewise remains a proxy.
- **Feature engineering:** use the prefix available at each causal decision,
  preserve method/units, and gate with both result masks and external source
  evidence. Prefix differences, session-total sums, and derived ratios can
  overflow or lose precision even when the underlying CVD is valid.
- **Session replay:** each genuine reset segment can be replayed independently
  with identical channels. Never introduce a synthetic reset to chunk a segment
  or to bypass an overflow. After corrections recompute from the affected actual
  origin. No stream, continuation token or snapshot API is exposed.
- **Economic interpretation:** price/CVD divergence alone cannot prove hidden
  orders, absorption or predictive power. Align quote/depth evidence and use
  chronological out-of-sample evaluation with explicit availability and costs.

## 8. Verification and resource model

Validation is O(1), and each admitted record is scanned exactly once. Time O(n),
output storage O(n), auxiliary space O(1). The channel payload is 26*n bytes
(three eight-byte integer channels and two byte-sized bool channels), excluding
slice headers, Result, input storage, allocator rounding and GC overhead. The
fixed eight-byte magnitude reconstruction is local storage, not another output
or per-record heap allocation. The output-size admission guard checks the
representability of the payload in `int`; it does not guarantee available RAM or
recovery after runtime OOM. No throughput, hard real-time or latency SLA is implied.

The external suite covers shape and precedence, both policies and all methods,
reset/cancellation, signed endpoints and 32-bit word boundaries, every mandatory
prefix, unknown volume, ownership and concurrent calls. A separate `big.Int`
oracle checks exact arithmetic and masks; fuzzing exercises full-width volumes.

```sh
go test ./cvd -count=1 -coverprofile=cvd.cover.out
go tool cover -func=cvd.cover.out
go test -race ./cvd
go test ./cvd -run '^$' -fuzz FuzzCompute -fuzztime=30s
go test ./cvd -run '^$' -bench . -benchmem
go test ./...
go test -race ./...
go vet ./...
golangci-lint run
govulncheck ./...
```

Coverage expectations apply to executable statements overall and per production
file; declaration-only files have no statement coverage denominator. Benchmarks
include output allocation and report actual allocs/op; fixture construction is
outside the measured loop. See [package charter](../cvd/doc.go),
[tutorial](TUTORIAL.md#11ai-cvd-foundations-classified-flow-and-completeness),
[FAQ](FAQ_%26_TIPS.md#13ah-cvd-faq-anchored-flow-and-provenance) and the
[engineering standard](lvlath_UES.md).

Background (external platform definitions, not normative API):
[TradingView Cumulative Volume Delta](https://www.tradingview.com/support/solutions/43000725058-cumulative-volume-delta/)
and [tick-based calculations](https://www.tradingview.com/blog/en/tick-based-calculations-footprint-volume-delta-cvd-62523/).
