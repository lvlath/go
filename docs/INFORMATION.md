<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/INFORMATION.md
  Package: github.com/lvlath/go/numeric/information
  Purpose: mathematical and operational guide to equal-weight discrete Jensen-Shannon divergence.
  Contract status: implemented API; the selected revision's source and charter are authoritative.
  Scope: exact count admission, stable nats and per-bin diagnostics, caller-side monitoring.
  License: AGPL-3.0-only; see ../LICENSE.
-->

# Information: discrete distribution shift with per-bin evidence

> **Import:** `github.com/lvlath/go/numeric/information` · **Units:** nats · **Input:** two aligned `[]uint64` histograms · **Output:** detached `*JSResult` · **Cost:** O(k) time, O(1) working words beyond O(k) output.

[Package charter](../numeric/information/doc.go) · [API](../numeric/information/api.go) · [Executable examples](../numeric/information/example_test.go) · [Composite shift monitor](../examples/shift_monitor.go) · [UES](lvlath_UES.md)

## 1. Choose the correct mathematical owner

A feed can lose records without changing the distribution of usable prices. A model can change its probability occupancy without changing its predictive reliability. A plant can keep the same total number of failures while their types change. Each is a different measurement.

| Question | Owner | Required evidence |
| --- | --- | --- |
| Did a fixed discrete distribution change? | `information.JensenShannon` | Aligned categories, independent exact counts, common units and bin edges. |
| Did scalar location or variability change? | [`stats`](STATS.md) | Finite observations and the chosen denominator. |
| What evidence was available at each decision? | [`asof`](ASOF.md) | Source event and delivery times, revision order and freshness policy. |
| Did a frozen probability predict the same binary target well? | [`forecastscore`](FORECASTSCORE.md) | Common matured cohort and independent validity flags. |
| Did chronological residual evidence cross a frozen baseline? | [`cusum`](CUSUM.md) | Ordered values, explicit gaps and externally fixed detector parameters. |

The package does not estimate a density, automatically select bins, add pseudocounts, compute conditional information, other divergences, a square-root distance, a p-value, or an alarm threshold. Price/oscillator divergence is a different mathematical object. Graph topology and dense matrix operations are not required for independent one-dimensional counters.

## 2. A dictionary is part of the data, not part of the kernel

Freeze the dictionary ID, version, order, edge conventions, source/session identity, units and eligibility policy before generating either histogram. Equal array lengths are necessary, not sufficient.

| Index | Category | Reference | Current | Reference share | Current share |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Missing | 10 | 25 | 10% | 10% |
| 1 | Invalid | 20 | 50 | 20% | 20% |
| 2 | Stale | 30 | 75 | 30% | 30% |
| 3 | Ready | 40 | 100 | 40% | 40% |
| | Total | 100 | 250 | 100% | 100% |

The windows differ in sample count but their distributions are exactly proportional. The result is positive zero, including each contribution, and `MaxIndex=0`. The equal weights are weights of *distributions*, not of the pooled observations.

| Index | Reference dictionary | Reference count | Incorrect current dictionary | Current count |
| ---: | --- | ---: | --- | ---: |
| 0 | Missing | 10 | Ready | 100 |
| 1 | Invalid | 20 | Invalid | 50 |
| 2 | Stale | 30 | Stale | 75 |
| 3 | Ready | 40 | Missing | 25 |

The second table compares different categories by mistake. The numerical kernel legitimately reports a positive JS for those arrays. The caller must reject the mismatched schema before invocation; no count-only method can recover category semantics. Applying the *same* permutation to both sides preserves the exact mathematical divergence and maps bin contributions, but the ordered float64 reduction may differ in its last bits and the earliest maximum can move.

A category with zero observed events is still a present coordinate. A missing observation belongs to the availability dictionary or is excluded by an explicitly recorded mask; it must not be replaced by a zero-valued feature.

## 3. Mathematics and numerical integrity

### 3.1. Exact mathematical definition

Let k be the common positive length, and let the exact independent masses be

$$
A=\sum_{i=0}^{k-1}a_i,\qquad B=\sum_{i=0}^{k-1}b_i,\qquad 1\le A,B\le 2^{53}.
$$

Define normalized probabilities and the equal-weight mixture:

$$
p_i=\frac{a_i}{A},\qquad q_i=\frac{b_i}{B},\qquad m_i=\frac{p_i+q_i}{2}.
$$

![Equal-weight Jensen-Shannon formula](https://latex.codecogs.com/svg.image?J%28P%2CQ%29%3D%5Cfrac12D_%7BKL%7D%28P%5CVert%20M%29%2B%5Cfrac12D_%7BKL%7D%28Q%5CVert%20M%29)

$$
J(P,Q)=\sum_i c_i,\qquad c_i=\frac12\left[p_i\ln\frac{p_i}{m_i}+q_i\ln\frac{q_i}{m_i}\right].
$$

Zero-mass terms are defined by their continuous limit. If both counts vanish, the contribution is +0; if exactly one vanishes, the contribution is `(p+q)*ln(2)/2`. For positive shares, convexity of x ln(x) ensures a nonnegative contribution, and the mixture is at least half of either share. Hence the exact divergence is symmetric and lies in `[0, ln(2)]`. It is zero exactly for equal normalized distributions and reaches ln(2) for disjoint support. The natural logarithm fixes nats, not bits. These are the classical equal-weight discrete Jensen-Shannon laws (Jianhua Lin, *Divergence measures based on the Shannon entropy*, IEEE Transactions on Information Theory, 1991, DOI: [10.1109/18.61115](https://doi.org/10.1109/18.61115)).

### 3.2. Why integer counts and two words matter

Every admitted integer up to 2^53 converts exactly to binary64. A normalized share does not necessarily convert exactly. Computing `p-q` after division can erase a real difference. For example, with N=2^52-1, use

$$
a=[N,N-1],\qquad b=[N+1,N],\qquad A=2N-1,\quad B=2N+1.
$$

The first determinant is `N*(2*N+1)-(N+1)*(2*N-1)=1`. Both bins have positive contributions even though rounded shares can coincide. Equality of cross-products, not an epsilon test, determines exact proportional equality.

For two positive counts compute the exact unsigned products `X=a_i*B` and `Y=b_i*A` via `math/bits.Mul64`. Each product and their absolute difference needs at most 107 bits; their sum needs 108 bits (`[MaxTotal]` against itself gives sum 2^107). Compare `(hi,lo)` lexicographically and subtract smaller from larger with `Sub64`, add with `Add64`, propagating carry/borrow. Two uint64 limbs suffice. A final carry or borrow is impossible under the admitted invariants.

![Exact wide ratio](https://latex.codecogs.com/svg.image?d%3D%5Cfrac%7B%7Ca_iB-b_iA%7C%7D%7Ba_iB%2Bb_iA%7D)

If the integer difference vanishes, return +0. Otherwise convert each completed integer with `math.Ldexp(float64(hi),64)+float64(lo)`, then divide. The conversion order is part of the implementation law; it is not a claim of a single correctly rounded rational operation. For admitted unequal positive shares the difference is at least one and the sum is at most 2^107, so the resulting positive ratio cannot underflow. Never subtract rounded shares or convert the products before subtracting.

### 3.3. The small-ratio and direct-log branches

Writing `s=p+q`, with `d=abs(p-q)/s`, the mathematical bin contribution is

$$
c=\frac{s}{4}\left[(1+d)\ln(1+d)+(1-d)\ln(1-d)\right].
$$

The derivative of the bracket is `2*atanh(d)`. Integration produces the even series:

$$
c=\frac{s}{2}\sum_{j=1}^{\infty}\frac{d^{2j}}{(2j-1)2j}.
$$

![Ten-term series](https://latex.codecogs.com/svg.image?c%5Capprox%5Cfrac%7Bs%7D%7B2%7D%5Csum_%7Bj%3D1%7D%5E%7B10%7D%5Cfrac%7Bd%5E%7B2j%7D%7D%7B%282j-1%292j%7D)

For computed `0 < d <= 1/8`, evaluate exactly ten terms in ascending degree by repeatedly multiplying by `d*d`. The omitted unscaled series tail obeys

$$
R_{10}\le\frac{d^{22}}{21\cdot22(1-d^2)}.
$$

At d=1/8 this is less than 3.0e-23 before scaling by s/2. Binary64 rounding remains separate from this truncation bound. Very close rational neighbors may round onto the same side of the threshold; both branches approximate the same continuous mathematical function. The external oracle checks the seam and legal rational neighbors, rather than asserting an internal branch choice from an exact ratio that was subsequently rounded.

For computed `d > 1/8`, evaluate `(p*log(2*p/s)+q*log(2*q/s))/2` with the larger exact share first. This canonical ordering is independent of input order. Both shares are strictly positive and every positive share is at least 2^-53, so both logarithm arguments are positive and finite. Do not use `log(1-d)` in this branch, which would unnecessarily introduce a singular expression if d rounds to one.

### 3.4. Reduction and publication

A full Neumaier correction recovers low-order terms when a small contribution is added to a larger running sum; the branch also handles the reverse magnitude order. Scan by original index, preserve every rounded contribution and track the first maximum with strict `>`. At finalization return `sum+correction`. Do not reconstruct Nats by naïvely summing the rounded public trace. Do not round a positive signal to zero or replace an invalid value with a clipped value.

The exact range is `[0,ln(2)]`. The binary64 publication policy admits the computed total up to `ln(2)+64*2^-52` (absolute allowance about 1.4211e-14 nats); a value within the allowance is not forced to ln(2). A negative or nonfinite contribution, a nonfinite or negative total, or a total outside the allowance is `ErrNumeric`. Negative zero is canonicalized to positive zero. The policy is a bounded approximate calculation, not a correctly rounded transcendental function or a global certified relative-error theorem.

## 4. API, errors and resource contract

```go
func JensenShannon(ctx context.Context, left, right []uint64, maxBins int) (*JSResult, error)
func JensenShannonNats(ctx context.Context, left, right []uint64, maxBins int) (float64, error)
func (r *JSResult) IsNil() bool
func (r *JSResult) Contribution(i int) (float64, bool)
func (r *JSResult) MaxContribution() (index int, nats float64, ok bool)
```

| Result field / accessor | Meaning |
| --- | --- |
| `LeftTotal`, `RightTotal` | Exact masses before normalization, each in `[1,MaxTotal]`. |
| `Nats` | Finite nonnegative compensated total, in nats. |
| `Contributions` | Detached, caller-owned slice of k original-coordinate contributions. |
| `MaxIndex` | First index attaining the maximum computed float64 contribution. All-zero traces select zero. |
| `Contribution(i)` | Copy of a present scalar, including +0; absent coordinate returns `(+0,false)`. |
| `MaxContribution()` | Bounds-safe projection of recorded maximum; absent coordinate returns `(-1,+0,false)`. It does not recalculate metadata after mutation. |
| `IsNil()` | Pure receiver pointer check satisfying `core.Nilable` structurally. Not a validity predicate. |

The canonical call always allocates one result slice and publishes the complete artifact. `JensenShannonNats` is an ergonomic projection that still invokes the canonical call, including trace allocation. It returns zero with a non-nil error on failure; never consume that zero as a measurement. No implicit default budget or options change the mathematical contract.

| Ordered gate | Error and action |
| --- | --- |
| Nil context interface | `ErrNilContext`; use a usable context. |
| Initial context cancellation | `ctx.Err()`; separate cause remains discoverable via `errors.Is`. |
| Shape | `ErrShape` for empty or unequal lengths. One bin is legal. |
| Resource admission | `ErrBudget` for nonpositive maxBins, k above the limit, or unrepresentable k*8 payload. |
| Exact left sum, then exact right sum | `ErrExactRange` with first offending side/index. Reject `count > MaxTotal-runningSum` before addition. |
| Positive masses | `ErrEmptyMass`, left before right; evaluated after both complete range scans. |
| Computation | `ErrNumeric`, including original bin when a contribution fails. |
| Final context poll | Context error rather than a partially published artifact. |

Context polls occur before the budget gate, at entry to each exact scan (and every 256 bins), before the empty-mass gate, before allocation, at entry to and every 256 bins of the reduction, and before publication. A row error detected between polls remains that row error. Arbitrary typed-nil implementations of `context.Context` are outside the usable context contract. Cancellation is cooperative, not a deadline on individual machine instructions.

Use `errors.Is` rather than parsing diagnostics. Every canonical failure returns `nil,err`; no partial trace, valid zero, or provisional maximum is published. Inputs are borrowed read-only only during the call and are never retained. Results are detached across calls. Caller mutation of exported fields may invalidate their relationship; read-only concurrent use is safe, concurrent mutation is not. The zero-value result is non-nil but has no existing coordinates.

For k bins, validation makes two exact scans and the kernel makes one indexed scan. Work is O(k); scratch state is O(1), output storage is O(k), with 8*k logical bytes for the slice plus constant result/allocator overhead. The budget checks representability, not physical heap availability. No hash tables, sorting, global mutable workspace, matrix allocation or arbitrary-precision runtime is used.

## 5. Pseudocode and architecture

```text
JensenShannon(ctx, left, right, maxBins)
  admit context; validate common length; admit bin/byte budget
  scan left with checked exact sum, then right with checked exact sum
  require both totals positive
  poll; allocate contributions[k]
  sum = correction = 0; maximum = 0
  for i = 0 .. k-1:
    poll at logical block entry
    if both counts zero: c = +0
    else if one count zero: c = (p+q)*ln(2)/2
    else:
      X = exact two-word a[i]*B; Y = exact two-word b[i]*A
      D = |X-Y|; S = X+Y
      if D = 0: c = +0
      else:
        d = convert(D)/convert(S)
        order rounded shares by exact product order
        c = ten-term series when d <= 1/8, otherwise direct logs
    reject negative/nonfinite c; canonicalize zero
    save c; update maximum only on strict greater-than
    update sum and full Neumaier correction
  total = sum+correction; validate range; canonicalize zero
  poll; return detached result and nil
```

```text
┌────────────────────────────────────────────┐
│ Caller: dictionary, schedule, source masks │
└────────────────────┬───────────────────────┘
                     ▼
             exact count admission
                     │
                     ▼
             two-word share ratio
                     │
                     ▼
            stable per-bin contribution
                     │
                     ▼
             Neumaier + first maximum
                     │
                     ▼
┌────────────────────────────────────────────┐
│ Caller: report, comparison and experiment  │
└────────────────────────────────────────────┘
```

## 6. Complete minimal executable use

The consumer checks the schema before this example's count-only call. The output identifies the stale category; its contribution has no direction, so the consumer reports the independently normalized shares as well.

```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/numeric/information"
)

func main() {
    dictionary := []string{"missing", "invalid", "stale", "ready"}
    left := []uint64{1, 1, 1, 13}
    right := []uint64{3, 1, 5, 11}
    r, err := information.JensenShannon(context.Background(), left, right, len(dictionary))
    if err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
    i, c, ok := r.MaxContribution()
    if !ok {
        fmt.Fprintln(os.Stderr, "no maximum coordinate")
        os.Exit(1)
    }
    fmt.Printf("scheduled=%d/%d JS=%.6f nats\n", r.LeftTotal, r.RightTotal, r.Nats)
    fmt.Printf("inspect=%s contribution=%.6f share=%.2f%% -> %.2f%%\n",
        dictionary[i], c, 100*float64(left[i])/float64(r.LeftTotal),
        100*float64(right[i])/float64(r.RightTotal))
}
```

Expected output:

```text
scheduled=16/20 JS=0.052468 nats
inspect=stale contribution=0.030116 share=6.25% -> 25.00%
```

The full package examples preserve the raw synthetic observations (not historical data) and exercise five distinct consumers:

| Example | Evidence and interpretation |
| --- | --- |
| `ExampleJensenShannon_telemetry` | 16/20 scheduled slots, 13/11 Ready; availability JS 0.052468. Spread JS 0.136580 on six common ready slots. Inspect freshness independently of the conditional spread change. |
| `ExampleJensenShannon_saxWords` | 16/18 encoded vibration windows, fixed dictionary with an explicit other bin; JS 0.109657. Inspect lost `abc` occupancy and retain novel windows. |
| `ExampleJensenShannon_orderFlow` | 16/16 order messages; JS 0.082131. Cancel share increases from 3/16 to 9/16 while executed lots increase from 31 to 36. No inferred fill probability. |
| `ExampleJensenShannon_coarsening` | 16/16 incident records; detailed JS 0.082317 collapses to zero after common aggregation. Keep fine categories for investigation. |
| `ExampleJensenShannon_calibration` | 16/16 matured forecasts; occupancy JS 0.091123, joint score/outcome JS 0.163574, Brier and per-bin mean/event-rate diagnostics. A zero probability remains a valid forecast. |

A common deterministic category merging cannot increase exact JS: it follows from the log-sum inequality applied to both KL terms using the identically coarsened mixture. Finite computation can change the last bits; the regression uses an absolute 1e-13 allowance. A one-sided merging or an independently chosen set of edges does not satisfy this law.

## 7. Composition: availability, features, and matured prediction evidence

The [shift monitor](../examples/shift_monitor.go) uses four substantive packages. This is caller-side data flow, not a mandatory import chain within `information`.

```text
 scheduled decisions + delivered observations
                      │
                    [asof]
                      │ original coordinates, availability, age
          ┌───────────┴───────────────────┐
          ▼                               ▼
 all status counts                common ready slot classes
          │                               │
          ▼                               ├──► fixed feature bins ──► [information]
 [information]                            │
 availability JS                          └──► frozen forecasts + matured labels
                                                      │
                                                [forecastscore]
                                                      │ original included mask + loss
                                                    [cusum]
                                                      │
              caller compares refusal-rate, JS, and JS + upward CUSUM
```

The availability histogram counts every scheduled moment under a fixed policy. Missing, Invalid, Stale, Ready are separate. Preserve original event/availability times and the freshness boundary. Do not copy an invalid winning revision from an older valid row. Conditional feature distributions use identical bin edges and a common readiness policy on explicitly paired slot classes; no extrapolation to missing observations. The matured scoring cohort uses common forecast and target availability as well; a ready zero and a matured zero probability remain valid. Preserve the original schedule and mask for CUSUM; a false mask consumes a coordinate and resets the detector's accumulators.

The engineered scenario compares three frozen policies. Each CUSUM scan starts at the window origin, not a persistent detector across sessions. Window 1 has a benign feature shift; window 2 starts a changed outcome regime whose labels are still unripe; the matured loss signal appears in window 3. Its full reproducible transcript is in the source. Expected qualitative result:

| Policy | False alarms in benign windows | Delay in windows | Missed changed regime |
| --- | ---: | --- | --- |
| Refusal-rate difference | 0 | NA | yes |
| JS (availability or feature) | 1 | 0 | no |
| JS + upward CUSUM of matured loss | 0 | 1 | no |

These are engineered witnesses, not estimates of operating false-alarm rates or a guarantee that combining detectors improves every problem. All thresholds, pairing policies and the detector baseline are fixed for the example before inspecting its outputs.

### 7.1. Application boundary and diagnostic admission

For a consumer such as `scripts/book_v23.py:evaluate`, retain each scheduled decision and counts for absent records, unavailable prices, stale prices, insufficient visible volume and admissible decisions. Do not conflate feed loss, liquidity loss and model refusal. For a consumer such as `internal/regimes23/features.go:measure`, freeze edges for absolute returns and beta on eligible historical data; compare these features on a common ready cohort. These names describe integration boundaries, not verified implementations in this library.

Record dictionary identity/version/edges, clocks, reference and current exact totals, original schedule counts, readiness intersections, issue/target identity and maturity, baseline configuration and threshold revision. Compare refusal-rate, JS and JS + CUSUM using independently labeled chronological holdout windows. Predeclare a false-alarm denominator, the change definition, acceptable delay, unknown-label handling and minimum occupancy. Keep calibration and validation periods disjoint; do not reuse a calibration sample to validate a selected threshold. Respect temporal dependence when estimating uncertainty and retain unscored opportunities. If occupancy or provenance is inadequate, schema changes, or the more complex detector does not improve on the baseline, report descriptive evidence only. Never turn a chosen constant JS into automatic retraining, an order or a claim of causality.

## 8. Verification, performance and source map

```sh
gofmt -l numeric/information
go vet ./numeric/information
go test -count=1 ./numeric/information
go test -race -count=1 ./numeric/information
go test -coverprofile=coverage.out ./numeric/information
go tool cover -func=coverage.out
go test -run '^$' -fuzz '^FuzzJensenShannonWideCounts$' -fuzztime=5s ./numeric/information
go test -run '^$' -bench '^BenchmarkJensenShannon$' -benchmem ./numeric/information
go run examples/verify.go -only shift_monitor -repeat -race
```

The high-precision test reference is deliberately independent: normalize with `big.Rat`, evaluate positive rational logarithms with 256-bit `big.Float`, reduce the mantissa to `[1,2)` and use the 100-term atanh series, then compute entropy differences at high precision. Exact rational equality is tested explicitly. Positive oracle values use a relative 2e-12 tolerance without an absolute floor; oracle zeros require exact positive zero. This is regression evidence for the tested inputs, not a universal error certificate. Tests include full-width count admission, unit determinant, seam neighbors, disjoint supports, first maxima, cancellation, detached storage, 65,536 bins, common coarsening, dictionary permutation and two external fuzz targets. Measure weighted statement coverage per executable production file and per package; no internal test-only exports or reflection are needed. Protective `ErrNumeric` branches should not be forced by invalid private state.

Benchmarks cover 10, 256, 4096 and 65,536 bins for proportional equality, disjoint support and rare positive events. They measure the whole public call, not fixture generation. Report actual toolchain, CPU, architecture, ns/op, B/op and allocs/op. The mathematical cost is O(k); the returned buffer itself is 8*k bytes, excluding constant metadata and allocator rounding. The scalar facade retains the allocation cost of its canonical operation. Do not interpret benchmark latency as an external feed or real-time SLA.

| File | Responsibility |
| --- | --- |
| [`doc.go`](../numeric/information/doc.go) | Package laws and exclusions. |
| [`api.go`](../numeric/information/api.go) | One canonical operation and scalar projection. |
| [`types.go`](../numeric/information/types.go) | Bounds, result, lookup and nilability. |
| [`errors.go`](../numeric/information/errors.go) | Stable sentinel identities. |
| [`validators.go`](../numeric/information/validators.go) | Ordered admission, context, safe sums. |
| [`impl_ratio.go`](../numeric/information/impl_ratio.go) | Two-word exact product difference and sum. |
| [`impl_jensen_shannon.go`](../numeric/information/impl_jensen_shannon.go) | Stable contribution and compensated reduction. |
| [`imp_jensen_shannon_test.go`](../numeric/information/imp_jensen_shannon_test.go) | Public contract, adversarial and fuzz tests. |
| [`test_helpers_test.go`](../numeric/information/test_helpers_test.go) | Independent high-precision and admission oracles. |
| [`example_test.go`](../numeric/information/example_test.go) | Reproducible domain workflows and output. |
| [`bench_test.go`](../numeric/information/bench_test.go) | Whole-call workload regimes and allocations. |

## 9. Common mistakes

- Using `H(M)-(H(P)+H(Q))/2` in production loses the signal when large entropies nearly cancel. The high-precision test oracle is intentionally different.
- Converting counts to float64 and subtracting normalized shares is not an exact equality test. Preserve the integer determinant before conversion.
- Pooled normalization weights the bigger sample more. Equal-weight JS normalizes both sides independently.
- A large symmetric contribution is not a signed change, sample-size-adjusted statistic, or proof of causality; retain original shares and denominators.
- `MaxContribution` validates a stored coordinate, not the truth of mutated exported metadata. A valid +0 is not absence and a failed scalar call is not a measurement.
- Never clip, smooth, hide unavailable rows or fit and validate thresholds on the same data.

[Back to the numeric family](../numeric/README.md) · [Tutorial](TUTORIAL.md#information-foundations) · [FAQ](FAQ_%26_TIPS.md#information-faq) · [Composition maps](PACKAGE_COMPOSITION.md)
