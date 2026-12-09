<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/VOLUMEPROFILE.md
  Package reference: github.com/lvlath/go/market/volumeprofile
  Purpose: teach exact fixed-range execution-volume profiles and audit rules.
  Contract status: trade-bins-v1; package GoDoc and exported source define the API.
  Scope: integer grid, volume conservation, POC, contiguous VA, ingestion and composition.
  License: AGPL-3.0-only. See ../LICENSE.
-->
# Fixed Range Volume Profile (`volumeprofile`)

> Exact executed lots, explicit price grid, deterministic point of control and value area.

[GoDoc](../volumeprofile/doc.go) · [Public API](../volumeprofile/api.go) ·
[Five executable examples](../volumeprofile/example_test.go) ·
[Standalone audit](../examples/volumeprofile/main.go)

## 1. What problem does the package solve?

A time-weighted chart answers when prices moved. A volume profile answers **where
recorded executions occurred**, measured in the instrument's agreed lots. It is a
price-domain histogram, not a forecast or a measurement of resting liquidity.
Fixed range means both the observation interval and the price grid are selected
by the application; the package never derives a grid from future extremes.

`trade-bins-v1` aggregates executions exactly into uniform, half-open price bins.
It is suitable for auction analysis, reporting traded-volume concentration,
feature construction with a frozen information set, and reconciliation of
compatible session histograms. `vwap` answers a different question (weighted
price); `series` governs time alignment; `sessionlevels` supplies previous
completed-session references. None is a production dependency of this package.

Unlike OHLCV proxies, this method does not distribute a candle's volume across
its high/low range or assume all lots traded at a representative price. The
[TradingView FRVP guide](https://www.tradingview.com/support/solutions/43000480324-fixed-range-volume-profile-indicator/)
describes a charting indicator based on its available data resolution. The
present algorithm is defined independently; it does not promise platform parity.
It is not visible-range volume profiling (VPVR), order-book depth, signed flow,
volume delta, HVN/LVN detection, a quantile estimator, a trade signal, or a
streaming profile.

## 2. Public API and units

```go
import "github.com/lvlath/go/market/volumeprofile"
```

| Symbol                                                       | Contract                                                                                                       |
|--------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| `Trade.PriceTick`                                            | `int64`, signed coordinate in a fixed tick unit                                                                |
| `Trade.VolumeLots`                                           | `uint64`, number of indivisible volume units                                                                   |
| `Options.MinTick`                                            | Inclusive lower endpoint in ticks                                                                              |
| `Options.TicksPerBin`                                        | Positive signed `int64` bin width                                                                              |
| `Options.Bins`                                               | Explicit `int` count, 1 through 65,536                                                                         |
| `Options.ValueAreaBPS`                                       | Explicit `int` target, 1 through 10,000 (7,000 = 70%)                                                          |
| `Compute(ctx, trades, opts)`                                 | Canonical `(*Result, error)`; no defaults or partial results                                                   |
| `Compute70Percent(ctx, trades, minTick, ticksPerBin, bins)`  | Exact delegation to Compute with BPS=7000; all geometry remains explicit                                       |
| `ComputeFullVolume(ctx, trades, minTick, ticksPerBin, bins)` | Exact delegation with BPS=10000; every nonzero bin is included, not necessarily every bin                      |
| `Options.BinBounds(index)`                                   | `(lower, upper int64, err error)`; checked half-open signed interval, O(1)                                     |
| `Result.BinVolumes`                                          | Non-nil, detached `[]uint64` in ascending price order, length `Bins`                                           |
| `Result.TotalVolume`                                         | Exact `uint64` sum of all lots                                                                                 |
| `Result.POC`                                                 | Lowest index of a maximum-volume bin; `-1` if undefined                                                        |
| `Result.VAL`, `Result.VAH`                                   | Inclusive indices of the contiguous area; `-1` if undefined                                                    |
| `Result.Valid`, `Result.Reason`                              | Positive volume -> `true`, `""`; zero -> `false`, `"no_volume"`                                                |
| `Result.MethodID`                                            | Always `trade-bins-v1` on successful computation                                                               |
| `(*Result).IsNil()`                                          | Direct pointer nil test, safe on a typed-nil receiver; satisfies the structural `core.Nilable` method contract |
| `MaxBins`, `StandardValueAreaBPS`, `FullVolumeBPS`           | Stable public limits/presets: 65536, 7000, 10000                                                               |
| `MethodTradeBinsV1`, `ReasonNoVolume`                        | Machine-readable identifiers `trade-bins-v1`, `no_volume`                                                      |

`Options{}` is invalid. Negative prices and zero lots are representable; a zero
lot does not exempt its price from validation. The exclusive upper tick must
fit `int64`. Consequently `MaxInt64` cannot itself be an admitted price tick:
no representable exclusive endpoint above it exists. `MinInt64` may be legal.
`ValueAreaBPS` is an integer, not a ratio or percentage in floating point.

### Selecting the facade

Use `Compute` for an explicit custom BPS, including policy-controlled reporting
or sensitivity analysis. Use `Compute70Percent` for a deliberately selected
70-percent convention and `ComputeFullVolume` for an all-lots reconciliation.
Both presets only construct `Options` and call `Compute`; neither discards fields,
selects the grid, relaxes validation, or introduces another kernel. `Compute`
with BPS=0 remains invalid. A full-volume area can include exterior zero bins
encountered along the prescribed left-tie path; it is not a shortest occupied span.

`BinBounds` is a coordinate query, not another profiling algorithm. It validates
all four original option fields and the mathematical upper endpoint before the
index. Negative, one-past-end and other invalid indices return `ErrRange` and
two zero endpoints. Invalid options or an unrepresentable grid return their
canonical sentinels first. It does not inspect a histogram, so a valid index
can denote an empty bin. Use the same options and check `Result.Valid` before
decoding indices from a result.

The zero value of `Result` is not a computed result. A successful zero-volume
profile has a fully allocated all-zero histogram and all three indices `-1`.
Do not index with them. `Valid` is not a data-coverage certificate: it only
means that the supplied total is positive.

## 3. Exact mathematics

Let `a = MinTick`, `w = TicksPerBin`, `B = Bins`, and `b = ValueAreaBPS`.
The exclusive upper endpoint is `U = a+B*w`. Bin `k` is
`[a+k*w, a+(k+1)*w)` for `0 <= k < B`. A trade exactly at a shared boundary
belongs to the bin on the right. All tick comparisons and accumulations are
integer operations. No price interpolation or floating-point tolerance applies.

![Volume aggregation](https://latex.codecogs.com/svg.image?V_k%3D%5Csum_%7Bj%3A%5C%2Ca%2Bkw%5Cleq%20p_j%3Ca%2B%28k%2B1%29w%7Dv_j)

The total is `T = sum(V[k])`. Because lots are nonnegative, `T` is also the
exact sum in input order and bounds every individual bin and every partial
area. If `T` cannot fit `uint64`, the result is an error, not saturation or wrap.

### 3.1. Grid representability and projection

Use the monotone key `K(x) = x + 2^63`, with mathematical (not signed machine)
addition. For `x < 0`, `x-MinInt64` lies in `[0, MaxInt64]`. For `x >= 0`,
adding `2^63` to its unsigned magnitude is representable. Both branches preserve
order, and `K(U)` is representable exactly when the mathematical U fits int64.

`bits.Mul64(B,w)` yields the high and low words of the nonnegative span. The
span may be larger than `MaxInt64`; that alone is not an error. The exact
endpoint is legal iff the high word is zero and adding the low word to `K(a)`
produces no carry. A high word greater than zero cannot be rescued by a negative
origin: `K(a)` is nonnegative. The grid stores these biased unsigned endpoints,
so the hot accumulation path never needs to convert the upper endpoint back
into a signed machine value. `Options.BinBounds` reconstructs only the requested
signed endpoints from the original options on demand.

Check `K(a) <= K(p) < K(U)` for every trade before any volume arithmetic. The
subsequent difference `K(p)-K(a)` is exact, nonnegative and strictly smaller
than `B*w`, and the quotient by `w` is less than `B`. This proof also permits
unsigned slice indexing without a narrowing conversion. A signed subtraction
followed by a cast is not the same safety argument, even if modular arithmetic
sometimes happens to recover the intended bits.

Example: `a=MinInt64, w=2^62, B=3` gives `U=2^62`, and price `0` maps to bin 2.
The signed distance `0-MinInt64` is unrepresentable. Both endpoints and the
unsigned distance are valid. With `B=4` the upper endpoint is out of range.

### 3.1.1. Inverse coordinates and public interval queries

For an admitted bin `k`, the mathematical endpoints are `L=a+k*w` and
`H=L+w`. Complete grid admission and `0 <= k < B` prove
`MinInt64 <= L < H <= U <= MaxInt64`. The span `k*w` itself need not fit
`int64`. Instead, `BinBounds` uses Go's signed truncating division with
positive `w` to reconstruct the lower endpoint:

```text
q = a / w
r = a % w          // a = q*w + r; -w < r < w
L = (q+k)*w + r
H = L + w
```

The intermediate product `P=(q+k)*w` equals `L-r` mathematically.
If `r < 0`, then `L <= P < H <= MaxInt64`. If `r > 0`, then `a > 0`,
`q >= 0` and `0 <= P <= L`; if `r = 0`, `P=L`. In all cases `P` fits
`int64`, and so does `q+k`, because `w >= 1`. The final sums are exactly the
admitted endpoints. No unsigned-to-signed coordinate cast, unchecked signed
span, floating-point conversion or arbitrary-precision allocation is needed.

The reserved bin width is essential to the proof for negative remainders.
For `a=-3, w=2^62+1, B=2`, the full span exceeds MaxInt64 but `U=MaxInt64`.
The last bin is `[2^62-2, MaxInt64)`. Evaluating `(q+B)*w` would overflow
before adding the negative remainder; reconstruct only the admitted lower
endpoint, then add its width. For `a=MinInt64, w=2^62, B=3`, bin 2 remains
`[0, 2^62)` even though `2*w` is not representable in signed arithmetic.
The complete query is O(1) time and space, with no histogram allocation.
Use `Options.BinBounds` rather than reconstructing POC or VA prices with
an unchecked signed index-times-width expression.

### 3.2. Point of control

Scan the completed histogram in ascending bin index order. Update the POC only
for a strictly greater volume. The first occurrence of the maximum therefore
wins every tie. `POC` is an interval index, not necessarily the exact tick at
which the largest number of individual executions occurred.

### 3.3. Value-area target

![Exact target volume](https://latex.codecogs.com/svg.image?T_{VA}%3D%5Cleft%5Clceil%5Cfrac%7BTb%7D%7B10000%7D%5Cright%5Crceil)

Direct multiplication `T*b` can overflow, even when the quotient is legal.
Write `T=10000*q+r`, `0<=r<10000`. The exact calculation is:

```text
target = q*b + (r*b + 9999)/10000    // integer division
```

`q*b <= T`; `r*b+9999 <= 99,999,999`; the combined ceiling is at most `T`.
For positive T and positive BPS the target is at least one. No big integer
allocation is required in production. The tests use independent `math/big`
quotient/remainder arithmetic to check this identity, including `MaxUint64`.

### 3.4. Discrete continuous expansion

Start with `VAL=VAH=POC` and the POC bin's volume. If the target is not met,
consider the immediately adjacent left and right bins. Include exactly one:
choose the larger volume; choose left on equal volume, even equal zero. If
there is only one neighbor, take it. Continue until the accumulated volume is
at least the target. Every iteration includes a distinct bin, so it terminates
in at most `B-1` steps and its sum is bounded by `T`. It can overshoot the
requested fraction (the final bin is indivisible). It need not be the
shortest possible interval covering the target. At 100% it stops upon including
all nonzero bins; exterior empty tails need not be included, but some empty
bins may be included during deterministic traversal.

```text
higher price
bin 3 | ##          2
bin 2 | ###         3   VAH
bin 1 | ####        4   POC, VAL
bin 0 | #           1
lower price
T=10; BPS=7000; target=7; area=7; POC=1; VAL=1; VAH=2
```

With `[2,5,2,5]` and BPS=5000, target=7; POC=1 wins the maximum tie and the
left neighbor wins the equal adjacent volumes, yielding `[0,1]`. With
`[1,0,4,0,2]` and BPS=10000, left-zero tie, then left nonzero, then the only
available right neighbors yield `[0,4]`. With `[0,5,0]` and BPS=10000, the
area is exactly `[1,1]`.

## 4. Algorithm and architecture

```mermaid
flowchart TD
    C[Compute] --> A[Check context and options]
    A --> G[Admit exact upper endpoint]
    G --> R[Validate all trade prices]
    R --> S[Allocate bins and accumulate checked totals]
    S --> Z{Total zero?}
    Z -->|Yes| N[Construct no_volume result]
    Z -->|No| P[Scan lowest maximum]
    P --> V[Compute target and expand neighbors]
    N --> F[Check context before publication]
    V --> F
    F --> O[Publish detached Result]
```

```text
check context, scalar options, grid endpoint
for each trade in original order:
    poll context at indices 0, 1024, ...
    reject price outside the half-open grid, even zero lots
allocate exactly B uint64 bins
for each trade in original order:
    poll context at indices 0, 1024, ...
    k = (K(price)-K(a))/w
    next_total, carry_total = add64(total, lots)
    next_bin, carry_bin = add64(bins[k], lots)
    reject any carry; otherwise commit both
if total == 0:
    construct no_volume result
else:
    scan bins in ascending index order, polling context
    calculate exact ceiling target
    expand one neighbor at a time, polling context
    construct valid result
check context immediately before publication
return result
```

`api.go` orchestrates the contract and explicit presets. `validators.go` admits the grid and checks
all prices; `grid.go` owns the coordinate transform, index and public `Options.BinBounds` query; `compute.go`
owns checked accumulation and assembly; `valuearea.go` owns POC, target and VA.
`types.go`, `errors.go` and `doc.go` define the public contract. All production
imports are standard-library imports. There are no hidden defaults, maps,
sorts, floating-point kernels, mutable global caches or reflection-based nil
checks.

The complete validation pass is deliberate. A would-be overflowing prefix
followed by an out-of-grid zero-lot trade must return `ErrRange`, not volume
`ErrOverflow`. Both passes visit the input in original order. Time remains
`O(n+B)` and space `O(B)` output plus `O(1)` scratch, including validation.
At most 65,536 bins consume 524,288 bytes (512 KiB) of histogram payload;
result metadata and runtime allocator overhead are additional. The caller's
input is not copied or counted as new working memory. Benchmarks in
`bench_test.go` vary input length, bin count and a sparse long VA path.

## 5. Errors, cancellation, ownership and reproducibility

| Phase                     | Condition                                              | Classification                         |
|---------------------------|--------------------------------------------------------|----------------------------------------|
| Entry                     | Nil context interface                                  | `ErrNilContext`                        |
| Entry                     | Already canceled / expired context                     | `ctx.Err()`                            |
| Options                   | Nonpositive width, bin count or BPS outside domain     | `ErrInvalidOption`                     |
| Grid                      | Mathematical exclusive endpoint not representable      | `ErrOverflow`                          |
| Price validation          | First price outside `[a,U)` (including zero lots)      | `ErrRange`                             |
| Accumulation              | Exact mandatory sum exceeds `MaxUint64`                | `ErrOverflow`                          |
| Long passes / publication | Context error observed at a poll                       | `ctx.Err()`                            |
| Completion                | Zero total with admitted prices                        | Successful `no_volume` result          |
| BinBounds                 | Invalid scalar options, then unrepresentable grid      | `ErrInvalidOption`, then `ErrOverflow` |
| BinBounds                 | Negative or out-of-grid bin index after grid admission | `ErrRange`; both endpoints zero        |

Option checks occur in order width, bins, BPS. All prices are validated before
volume arithmetic. `errors.Is` is the machine classification protocol; wrapped
messages contain useful field or trade-index information but are not stable
identifiers. Every calculation error returns `nil, error`; BinBounds instead returns `0, 0, error`. Context checks are cooperative,
not instantaneous: at entry, index zero/every 1024 iterations of each long
pass (price validation, accumulation, POC, VA), and immediately before result
publication. A cancellation after the final observation may race with a
successful return. Custom context implementations must obey the standard
`context.Context` contract; typed-nil invalid implementations are not detected
via reflection.

All input records remain caller-owned and immutable during a call. No caller
slice is retained. Each successful call, including no-volume, owns an independent
non-nil slice and result. Mutating a result is permitted by ownership but may
invalidate its fields' relationships. Independent calls can read the same
immutable input concurrently; concurrent writes to shared inputs or results
are unsupported.

For valid input and absent cancellation, permutations or splits of a trade into
nonnegative exact lots at the same price give identical fields, provided the
sum remains representable. The exact bin sums and total are independent of
accumulation order, and all tie-breaks are price-index based. Error diagnostics
may name different input indices after permutations; their classification obeys
the documented phase priority.

## 6. Complete Go example

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/lvlath/go/market/volumeprofile"
)

func main() {
    trades := []volumeprofile.Trade{
        {PriceTick: 0, VolumeLots: 1},
        {PriceTick: 1, VolumeLots: 4},
        {PriceTick: 2, VolumeLots: 3},
        {PriceTick: 3, VolumeLots: 2},
    }
    opts := volumeprofile.Options{
        MinTick: 0, TicksPerBin: 1, Bins: 4, ValueAreaBPS: 7000,
    }
    r, err := volumeprofile.Compute(context.Background(), trades, opts)
    if err != nil {
        log.Fatal(err)
    }
    if !r.Valid {
        fmt.Println(r.Reason)
        return
    }
    fmt.Printf("bins=%v total=%d POC=%d VA=%d..%d\n",
        r.BinVolumes, r.TotalVolume, r.POC, r.VAL, r.VAH)
}
```

Output: `bins=[1 4 3 2] total=10 POC=1 VA=1..2`.

Decode the result's three indices only after checking `Valid`. This complete
fragment belongs inside an error-returning function with `r` and `opts` from
that call:

```go
pocLow, pocHigh, err := opts.BinBounds(r.POC)
if err != nil {
    return err
}
vaLow, _, err := opts.BinBounds(r.VAL)
if err != nil {
    return err
}
_, vaHigh, err := opts.BinBounds(r.VAH)
if err != nil {
    return err
}
fmt.Printf("POC=[%d,%d) VA=[%d,%d) ticks\n", pocLow, pocHigh, vaLow, vaHigh)
```

For the four-bin golden case this prints `POC=[1,2) VA=[1,3) ticks`. Both
price intervals are half-open although `VAL` and `VAH` are inclusive bin
indices. The upper endpoint of VAH is not an included raw tick. For an
integer grid, the last included raw tick is `vaHigh-1`; for a quote or spread
report, keep the exclusive endpoint label. Use exact decimal/rational unit
conversion in application code when float display cannot represent the price.
The checked examples use small quarter-point tick values only for display.

## 7. Operational integration: source evidence and causal evaluation

A production adapter must persist or validate:

- venue and instrument (including contract month or unique listing identity);
- tick size and lot unit, and their effective versions;
- half-open observation interval `[start,end)`, timezone/session calendar and
  data availability cutoff, not just exchange event time;
- feed identity, revision, deduplication policy, completeness, corrections,
  outages, late messages and inclusion of eligible execution conditions;
- exact fixed grid (`MinTick`, `TicksPerBin`, `Bins`), BPS and `MethodID`;
- input and output identifiers sufficient for replay/audit.

Normalize exact exchange decimals before building `Trade`. When tick or lot
size changes, split the period or prove exact conversion into a common unit.
Do not truncate a float to create price ticks. Duplicate executions double
volume; missing trades reduce reported volume, potentially shifting POC/VA.
The algorithm cannot infer any of these data quality failures from its input.
Reject an out-of-grid execution rather than silently clipping it or silently
extending the fixed range. Choose a new grid explicitly if policy permits and
recompute, keeping a new provenance record. Missing data is not equivalent to
an externally verified completed no-volume interval.

For causal analysis, freeze the time and price policy before the evaluation
cutoff. Include only records actually available at that cutoff. A completed
session profile cannot be used as an earlier intraday signal. A previous
completed profile can serve as an external prior reference; an evolving prefix
profile must be recomputed from the admitted prefix under the same grid. Corrected
historical results should have explicit revisions; never replace the as-of
information set in a backtest. VPVR-style visible-range selection is not an
implicit training feature. To assess economic value, conduct a separate
chronological out-of-sample evaluation with realistic trading costs, latency,
coverage, baseline comparison and source revision controls. Neither high
traded volume nor a 70% area establishes tradable support or resistance.

## 8. Combining compatible sessions

Ensure same venue/instrument/units, grid and `MethodID`; reconcile temporal
overlap and source revisions outside the library. The intended combined BPS
is a caller choice for the newly computed area. For disjoint admitted sessions,
`Vcombined[k] = V1[k] + V2[k]` with checked unsigned addition. Then recompute
POC and VA from the merged histogram (not from the two POCs or areas).

`Compute` is the canonical calculation facade; the preset facades delegate to it. To avoid reconstructing the original tape,
form one aggregate `Trade` per bin at its exact lower edge with the combined
volume, and call Compute on that fixed grid. This is lossless for the current
histogram only; it discards intra-bin price, time, count, trade identity and
execution ordering. Do not pass these synthetic lower-edge records to VWAP
or microstructure calculations as if they were original trades. Use `opts.BinBounds(k)` for exact lower edges, and check the
combined total; a set of individually representable bins may overflow the
profile total. No dedicated merge, stream, snapshot or automatic grid-selection
API is exposed.

## 9. Five executable scenarios and the standalone program

The checked examples use deterministic **engineered** records in realistic
market units. They are not downloads of historical exchange executions or
validated evidence of a trading advantage. No network, embedded binary or
credentials are required.

| Example                              | Operational lesson                                                                                                                                   |
|--------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ExampleCompute_esIntraday`          | 100,000 three-regime ES-like fills; explicit 70% vs 100% coverage, safe price intervals, later fills reviewed against the frozen completed reference |
| `ExampleCompute_negativeYieldSpread` | 18 signed spread executions crossing zero, fixed 100,000 face-amount lots, compare 70% and 90% coverage without changing POC/histogram               |
| `ExampleCompute_mergeSessions`       | 60,000/40,000 disjoint session records, checked bin addition, exact lower-edge aggregate adapter and independent raw replay                          |
| `ExampleCompute_sourceReadiness`     | Reject an incomplete positive-volume source window before computing; distinguish a certified quiet interval from a certified active one              |
| `ExampleCompute_gridAdmission`       | Quarantine an exclusive-upper zero-lot coordinate, preserve sentinel identity and reject partial publication; use a separately reconciled tape       |

Run the five checked examples and the independent standalone demo:

```sh
go test ./volumeprofile -run '^Example' -count=1 -v
go run ./examples/volumeprofile
```

The ES-like checked example contains 429,456 contracts and reports
`POC=[5509.00,5509.50)`, `VA70=[5505.00,5511.00)` with 305,145 covered
contracts. Its six later illustrative fills have 12 contracts below the area,
38 inside and 10 above. Those fills are not in the historical reference.
The fixed-income fixture has 90 lots (9,000,000 face units) and reports a
signed POC interval `[-10,0)` basis points. Its 70% area covers 68 lots and
its 90% area covers 81, with the same histogram. These are reproducible
operational examples, not live market conclusions.

The default standalone program generates two separate ES-like tapes of
60,000 and 40,000 records on one frozen grid, merges the exact bin volumes
and verifies every composite field against the pooled original tape. The
illustrative session labels do not certify coverage; the package has no time input.

### 9.1. Use the standalone scenario with an actual admitted execution tape

The command also accepts **your** normalized exact execution records from
standard input. It checks an explicit grid, a caller-supplied source manifest,
`start < end <= cutoff`, the exact two-column CSV header, signed tick parsing,
unsigned lot parsing, and the declared row count. Its example-process budget
is one million records; this is not a limit imposed by the library. The
`-coverage-certified` flag is an external attestation: the command cannot
verify venue completeness, timestamp membership, trade-ID deduplication or
source revisions from two columns. A parser or computation failure publishes
no profile. Successful no-volume input prints its status without price indices.

Create an illustrative four-row file `executions.csv` (replace with a real
externally admitted source for production analysis):

```csv
price_tick,volume_lots
22000,1
22002,4
22004,3
22006,2
```

```sh
go run ./examples/volumeprofile -csv \
  -min 22000 -width 2 -bins 4 -bps 7000 \
  -venue CME -instrument ESZ6 -tick-unit '0.25 index point' -lot-unit '1 contract' \
  -start 2026-11-24T09:30:00-05:00 -end 2026-11-24T16:00:00-05:00 \
  -cutoff 2026-11-24T16:01:00-05:00 -source illustrative-fixture-v1 \
  -expected-records 4 -coverage-certified < executions.csv
```

For the illustrative file, the report is `total=10 POC=[22002,22004) ticks
VA=[22002,22006) ticks covered=7 target=7000 BPS method=trade-bins-v1`.
The printed source labels are caller declarations, not evidence of actual
CME history. Preserve the declared metadata with the report. The command
holds the input tape in memory (O(n+B)); the reusable package itself uses
O(B) output memory and O(1) scratch beyond the caller's tape.

## 10. Verification and benchmark design

External tests use `volumeprofile_test`, explicit structural equality, a
`math/big` oracle for the endpoint, distances, sums and ceiling target, and
independent candidate selection. They exercise golden outputs, both grid
endpoints, the MinInt64 crossing, maximal lots, global range precedence,
zero-volume states, area ties and empty gaps, permutation and splitting,
conservation, ownership, deterministic cancellation in every phase, and
concurrent calls. Preset tests compare every result field, errors, ownership and
in-flight cancellation with the canonical policy. BinBounds tests compare
signed endpoints to independent big.Int arithmetic, test shared/exclusive
edges and the full bin count, and verify zero endpoints on errors. Exhaustive
small ternary histograms compare 9,828 policy/profile combinations to the oracle
and check the nested area property as BPS increases. The three fuzz targets
cover dense small profiles, arbitrary signed grids/unsigned lots and coordinate
queries. The full 100,000-record ES-like fixture is also checked against the
independent oracle at both coverage targets. Test fixtures are generated in Go;
no embedded data or private production exports are required.

```sh
gofmt -l volumeprofile examples/volumeprofile
go test ./volumeprofile -count=1 -coverprofile=coverage.out
go tool cover -func=coverage.out
go test -race ./volumeprofile
go test ./volumeprofile -run '^$' -fuzz '^FuzzVolumeProfile_SmallOracle$' -fuzztime=30s
go test ./volumeprofile -run '^$' -fuzz '^FuzzVolumeProfile_WideOracle$' -fuzztime=30s
go test ./volumeprofile -run '^$' -fuzz '^FuzzOptions_BinBoundsOracle$' -fuzztime=30s
go test ./volumeprofile -run '^$' -bench . -benchmem -count=3
go test ./...
go test -race ./...
go vet ./...
golangci-lint run
govulncheck ./...
```

The dense suite crosses n=1,000/100,000/1,000,000 with B=16/1,024/65,536.
The sparse-VA suite uses two nonzero records at opposite ends and a 100%
coverage target, forcing expansion across B-2 empty bins. Input generation
and a validity check occur before timing; `ReportAllocs` measures Compute
including output allocation, not setup. Use the same Go version, processor,
GOMAXPROCS and benchmark duration for comparisons. A short local benchmark is
not evidence of production latency or superiority over other libraries.

## 11. Pitfalls and safe usage checklist

| Avoid                                                              | Correct action                                                                 |
|--------------------------------------------------------------------|--------------------------------------------------------------------------------|
| `int64` subtraction across the entire signed range                 | Use the checked unsigned coordinate transform in Compute                       |
| Rejecting every span above MaxInt64                                | Admit only the representability of mathematical U                              |
| Skipping zero-lot rows                                             | Validate every price before any sum                                            |
| Direct `total*bps` or floating-point threshold                     | Exact quotient/remainder ceiling                                               |
| Ranking all bins by volume for VA                                  | Expand one adjacent bin; left wins every tie                                   |
| Treating indices as quote prices or forming signed offset products | Use `Options.BinBounds` on the original options and retain half-open intervals |
| Treating no-volume as nil or a zero price                          | Check Valid/Reason and retain the allocated histogram                          |
| Merging POC indices or averaging session VA bounds                 | Add compatible bin volumes and recompute                                       |
| Assuming returned profiles are immutable or shared                 | Caller-owned detached storage; synchronize caller mutations                    |
| Assuming exact profile equals complete market evidence             | Preserve coverage, timing, revisions and ingestion policy                      |

See [`doc.go`](../volumeprofile/doc.go) for the package charter and
[`api.go`](../volumeprofile/api.go) for exact error precedence. The source,
examples and tests all implement only `trade-bins-v1`.
