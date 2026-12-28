# Market observations & structural evidence

**Execution measurements, session anchors, price geometry and confirmed events.**

This family owns specialized measurements of market observations and explicit structural events. It covers anchored price/quantity averages, classified execution volume, fixed-grid volume distributions, admitted displayed order books, previous completed session levels, closed-bar geometry and confirmed price structures. The inputs are different evidence classes, not interchangeable approximations.

Use it when the task depends on the provenance of actual trade or bar records, the session or anchor policy, or the availability of a structural event. The family does not classify raw exchange feeds automatically, reconstruct unobserved intrabar paths, estimate reversal probabilities or execute orders.

This directory groups 9 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/market/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`vwap`](vwap/doc.go) | Exact anchored weighted mean with explicit reset and positive-weight readiness. | Measure a volume-weighted level from compatible supplied prices and quantities. | [Guide](../docs/VWAP.md) |
| [`cvd`](cvd/doc.go) | Exact preclassified signed deltas and reset prefixes, unknown volume and completeness; batch-only. | Audit classified flow under a declared provenance/unknown policy. | [Guide](../docs/CVD.md) |
| [`volumeprofile`](volumeprofile/doc.go) | Fixed tick/lot execution histogram, deterministic POC and contiguous value area; batch-only. | Measure traded volume by price level, not infer a true profile from OHLCV. | [Guide](../docs/VOLUMEPROFILE.md) |
| [`orderbook`](orderbook/doc.go) | Complete L1/L2 admission, owning full sides, exact spread, Mid, WeightedMid and I(K). | Validate displayed quote depth, compare K, or read ranks without constructing metrics. | [Guide](../docs/ORDERBOOK.md) |
| [`impact`](impact/doc.go) | Exact filled cost, matched horizon move and markout. | Audit a confirmed ledger at a fixed cut with explicit quote freshness, coverage and detached row evidence. | [Guide](../docs/IMPACT.md) |
| [`sessionlevels`](sessionlevels/doc.go) | High, low and final close of the previous completed session, with explicit partitions and shared readiness. | Use completed references rather than look ahead within the current session. | [Guide](../docs/SESSIONLEVELS.md) |
| [`candleshape`](candleshape/doc.go) | Independent correctly rounded body/shadow proportions and exact direction; separate Valid/Defined. | Describe one finalized OHLC bar; missing and flat are different states. | [Guide](../docs/CANDLESHAPE.md) |
| [`fvg`](fvg/doc.go) | Causal three-bar gap geometry, exact represented-width threshold and confirmation index; batch-only. | Detect confirmed intervals on admitted complete bar runs. | [Guide](../docs/FVG.md) |
| [`doubleturn`](doubleturn/doc.go) | Consecutive confirmed close pivots, geometry and strict later neckline crossing, masked replay. | Publish confirmed double-top/bottom events, not unconfirmed candidates. | [Guide](../docs/DOUBLETURN.md) |

## How these packages compose

```text
       Execution records                     Finalized bars
              │                                    │
      ┌───────┼──────────┐           ┌─────────────┼──────────────┐
      ▼       ▼          ▼           ▼             ▼              ▼
    vwap     cvd   volumeprofile  sessionlevels  candleshape     fvg
      │       │          │           │             │              │
      └───────┴──────────┴───────────┼─────────────┴──────────────┘
                                     │
  Positive closes ──► doubleturn ────┤
                      (pivots*)      │
                                     ▼
                       Availability-aligned evidence
```
`vwap` can also use an explicitly admitted price/volume proxy. `pivots*` is in [`timeseries`](../timeseries/README.md); DoubleTurn owns its nested close-pivot stream. The join is caller-side.

A separate caller-certified displayed snapshot flows through `orderbook` into exact features or full-rank reads, then into the caller's availability ledger. This does not require trade records or import another market package.

For static modeled execution feasibility, pass that admitted snapshot to [`execution/sweep`](../execution/sweep/doc.go). It is a separate mathematical owner: explicit participation, price and budget constraints, exact nominal and a remaining-quantity witness. This cross-family dependency goes from sweep to orderbook; the application still owns consumed capacity and confirmed fills.

For confirmed execution attribution, pair actual confirmation records with caller-selected quote witnesses at each horizon and invoke [`impact.Measure`](impact/api.go). Keep modeled and confirmed ledgers independent; `impact` imports no other library package. CostAll uses FilledLots, while the three matched averages share MatchedLots.

## Contract boundaries

- Use a consistent instrument, venue, clock, quantity unit and explicit price grid. A bar proxy is not an observed trade; identical OHLCV can hide different aggressor flow and price distributions.
- `orderbook` checks every rank before checked prefix sums. `AnalyzeL1` admits actual L1 only, `Counts` exposes both full extents, and WeightedMid is not a trained micro-price. Never infer source completeness or executable fills from admission.
- Use complete session manifests, explicit anchors and source completeness. Preserve zero observations, missing slots, unready outputs and actual availability separately.
- CandleShape describes geometry only. FVG becomes available at third-bar confirmation; DoubleTurn separates confirmed geometry from a later strict crossing. No event alone authorizes a trade.

## Applied workflows

- [Execution tape audit](../examples/execution_tape_audit.go) — Combine VWAP, CVD, volume profile, completed sessions and gap evidence.
- [Market structure surveillance](../examples/market_structure_surveillance.go) — Combine morphology, pivots, confirmed double turns, FVG and causal range context.
- [Order book scenarios](orderbook/example_test.go) — Compare depths, inspect displayed bands, quarantine a damaged tail, preserve ownership, audit symmetry and measure L1 coverage. Run `go test ./market/orderbook -run '^Example' -count=1`.
- [Book execution audit](../examples/book_execution.go) — Compare independent synthetic modeled/confirmed ledgers; join 1/15/60-second marks via asof and check fixed-cut replay.

From the repository root, `go test ./market/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
