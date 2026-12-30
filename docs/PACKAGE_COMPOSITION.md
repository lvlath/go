<!-- SPDX-License-Identifier: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran -->
# Package composition

Architecture reviewed at [`d1eff6f5e73168c4c7d0e78811f6a7196977a906`](https://github.com/lvlath/go/commit/d1eff6f5e73168c4c7d0e78811f6a7196977a906).

Seven data-flow views across all 73 packages. The [eleven domain directories](PACKAGE_LAYOUT.md) now group the public algorithm packages on `main`. The families classify objectives, not import layers. The box-drawing palette follows `docs/ascii_draw_helper.md`.

**Reading the maps:** arrows denote data/artifact flow, not Go import direction. `══►` (including double-line joins ending in `►`) marks a selected verified implementation composition; `──►` and single-line branches denote admitted artifact flow, optional caller preparation, or alternative inputs. Boxes and brackets identify named packages or explicit caller stages. Repeated names mark the same package in different roles, not duplicate implementations. These are not an exhaustive Go import DAG. Independent branches need not all be executed. The owning package charter defines input admission, output law and error semantics.

## 1. Graph + Numeric: topology and optimization

```text
                 Caller topology / builder fixtures / gridgraph conversion
                                             │
                                             ▼
                           ╔═══════════════════════════════════╗
                           ║             core.Graph            ║
                           ║  capabilities + original edge IDs ║
                           ╚═══════════════════════════════════╝
                                             │
      ┌──────────────┬──────────────┬────────┴─────┬───────────────┬─────────────────┐
      ▼              ▼              ▼              ▼               ▼                 ▼
┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌─────────────┐  ┌───────────────┐
│    bfs    │  │    dfs    │  │  dijkstra │  │    flow   │  │     mst     │  │     matrix    │
│  hop view │  │ structure │  │   costs   │  │  capacity │  │ tree/forest │  │ graph adapter │
└───────────┘  └───────────┘  └───────────┘  └───────────┘  └─────────────┘  └───────────────┘
    UnweightedView for hops; original graph for costs or capacities.

    core.Graph + terminal IDs ─────► [mst: SteinerTree / SteinerWalk]
    [dijkstra] ═══════════════════► [mst: KMB shortest-path stage]

    Independent dense data ──► [matrix] ◄── graph-to-matrix adapter
                                   │
             ┌─────────────────────┴───────────────────────┐
             ▼                                             ▼
        Feature matrix                              Admitted cost matrix
             │                                  ┌──────────┴──────────┐
             ▼                                  ▼                     ▼
          [stats]                            [match]                [tsp]
       Fit / Transform                     Perfect pairs            Tours
    [match] ══► [tsp: Christofides matching stage]
```

- BFS uses unweighted topology; create `core.UnweightedView` when appropriate. DFS is not downstream of BFS. Dijkstra requires admitted nonnegative costs; flow consumes capacities, not distances.
- MST/MSF, KMB Steiner networks, covering walks, perfect matching and Hamiltonian tours solve different objectives. `mst` invokes Dijkstra internally for KMB terminal distances/path recovery; the caller does not pass a precomputed Dijkstra result. TSP consumes a cost matrix; its Christofides branch calls `match`, but exact and local-search solvers do not require a matching. A Steiner walk is not a Hamiltonian tour.
- `matrix` also accepts independent dense numeric data. Distinguish missing arcs, real zero weights, parallel-edge aggregation, directed incidence loops and closure provenance. `stats` has scalar moments and optional matrix standardization.

## 2. Time series: observations to representation and retrieval

```text
                      Ordered finite observations + explicit time policy
                                              │
                                              ▼
                             ╔═════════════════════════════════╗
                             ║  series (optional preparation)  ║
                             ║  grid / lag / returns / windows ║
                             ╚═════════════════════════════════╝
                                              │
         ┌──────────────────┬─────────────────┼───────────────────┬─────────────────┐
         ▼                  ▼                 ▼                   ▼                 ▼
┌─────────────────┐  ┌─────────────┐  ┌───────────────┐  ┌─────────────────┐  ┌───────────┐
│       acf       │  │     pacf    │  │      paa      │  │       sax       │  │    dtw    │
│  lag dependence │  │ partial lag │  │ segment means │  │  symbolic words │  │ alignment │
└─────────────────┘  └─────────────┘  └───────────────┘  └─────────────────┘  └───────────┘
    [acf] ───┐
             ├──► caller order review ──► [arima] (map 4)
    [pacf] ──┘

    [paa] ══► [sax]    internal fractional aggregation

    [sax] ══╗
            ╠══► [tfsax: research gate] ──► retrieval diagnostics
    [dtw] ══╝    SAX ranking vs exact DTW truth

    Revisioned deliveries ──► [asof] ──► caller readiness mask ──► [series]
    Masked scalar slots ──► [pivots] / [cusum] (map 6)
    Optional matrix feature or cost input ──► [dtw]
```

`asof` selects evidence on the caller's decision clock, before grid transforms. The readiness mask preserves all scheduled coordinates, including gaps; neither an invalid winner nor late old data permits a fallback. See [ASOF](ASOF.md) and [decision-clock audit](../examples/decision_clock.go). These arrows represent caller-side data flow, not a Go import edge.

`series` is optional caller-side preparation, not a mandatory importer or resampler. ACF and PACF independently analyze complete fixed windows; neither provides an automatically causal feature stream. ACF/PACF can inform caller-selected ARIMA order. SAX invokes fractional PAA internally; do not double-compress a raw sequence by passing the segment means as though they were the original samples. Euclidean MINDIST is not a certified DTW pruning bound. `tfsax` audits exact-DTW truth versus SAX ranking; it is not an admitted new encoder. A heuristic shortlist must not be described as an exact global nearest-neighbor result.

## 3. Numeric + Machine Learning

```text
         Admitted features + separate target
                          │
                          ▼
          ╔═══════════════════════════════╗
          ║             matrix            ║
          ║ feature rows + declared units ║
          ╚═══════════════════════════════╝
                          │
         ┌────────────────┴─────────────────┐
         ▼                                  ▼
┌─────────────────┐                ┌─────────────────┐
│      stats      │                │    No scaling   │
│ fit on training │                │  original units │
└─────────────────┘                └─────────────────┘
         │                                  │
         └────────────────┬─────────────────┘
                          ▼
          ╔═══════════════════════════════╗
          ║ Frozen / declared coordinates ║
          ╚═══════════════════════════════╝

    Frozen coordinates feed the selected model-specific adapter.

                       ┌───────────────────────────────┐
                       │  Model-specific input adapter │
                       └───────────────────────────────┘
                                       │
        ┌───────────────────┬──────────┴─────────┬─────────────────────┐
        ▼                   ▼                    ▼                     ▼
┌───────────────┐   ┌───────────────┐   ┌─────────────────┐   ┌─────────────────┐
│      ols      │   │     ridge     │   │       pca       │   │       lstm      │
│ QR regression │   │ L2 regression │   │  latent factors │   │ packed sequence │
└───────────────┘   └───────────────┘   └─────────────────┘   └─────────────────┘

    [pca] ──► frozen factors ──► optional downstream fitted model
    [ols] / [ridge] ───────────► physical-unit predictions
    [logistic] ──────────────────► binary logit + probability (row-major adapter)
    [gbdt] ──────────────────────► binary margin + probability (train-only cuts)
    Frozen scalar score + later mature labels ──► [isotonic] ──► calibrated probability
    Frozen regression bounds + mature targets ──► [conformal] ──► expanded regression intervals
    [lstm] + external weights ─► recurrent outputs ──► prediction head

    Frozen forecasts + reconciled targets ──► [walkforward] ──► [pairedloss] (map 7)
    Binary probability cohort from walkforward ─► [forecastscore] (map 7)
    Independent scalar samples ──────────► [stats] (moments)
    Frozen aligned count dictionaries ───► [information] (discrete JS)
```

Fit optional scaling and PCA on training rows only; PCA factors can enter a downstream regression or a caller-packed recurrent tensor only under the frozen feature schema. Fit the task model separately; freeze coordinates and model identity before holdout. OLS and Ridge are different objectives. Covariance PCA is not an implicit SVD solver. LSTM provides recurrent inference with external weights, not a trained task-specific forecasting head. Preserve original units at the evaluation boundary.

For a binary target, the caller admits matured labels and row-major features, then passes the frozen `logistic` probabilities to a later common `forecastscore` cohort. `logistic` directly imports `optim/lbfgs`; it does not import matrix, stats or the scoring packages. `isotonic` fits a nondecreasing map of a frozen score using a disjoint matured calibration window, never the final scoring sample. It has no algorithm imports. Freeze its policies and record `Outside`; compare common-cohort probabilities through `forecastscore` and compute strict log loss separately. `gbdt` is a separate nonlinear competitor with no direct algorithm imports; do not share quantiles with any holdout or confuse its summed leaf penalty with logistic's mean-loss penalty.

For regression uncertainty, [conformal](CONFORMAL.md) consumes a separate mature calibration cohort from the same frozen predictor. The exact rank can be unavailable; retain that state instead of substituting a maximum residual. Apply the immutable model before test outcomes, then report coverage, widths and refusals on original indices. No algorithm import is implied; marginal coverage requires exchangeability.

For distribution monitoring, build status histograms across **all** scheduled decisions from [asof](ASOF.md); compare feature histograms on common ready slot classes using [information](INFORMATION.md). Preserve counts, dictionary ID and units. Independently score matured common predictions through [forecastscore](FORECASTSCORE.md), then pass original-index loss and mask to [cusum](CUSUM.md) with frozen baseline. See [shift_monitor](../examples/shift_monitor.go) for refusal rate versus JS versus JS + CUSUM. The arrows are caller-owned artifact routes, not imports by information; JS is symmetric and does not authorize retraining.

### Caller-owned smooth objective and numerical search

```text
Frozen training design + targets + penalty + units
                         │
                         ▼
               ┌───────────────────┐
               │  caller Objective │
               │    f(x), grad f   │
               └─────────┬─────────┘
                         ▼
                ┌─────────────────┐
                │      lbfgs      │
                │ two-loop, Wolfe │
                │ explicit Plan   │
                └────────┬────────┘
                         ▼
           stationary parameters or nil + error
                         │
                         ▼
           independent model / holdout validation
```

For an origin-constrained quadratic comparison, build one admitted design with `numeric/matrix`, pass it to `ml/ridge.FitThroughOrigin`, and define exactly the same objective and gradient for `optim/lbfgs`. Compare both coefficient vectors against an independent normal-equation witness in [optimizer_regression.go](../examples/optimizer_regression.go). The penalty basis, denominator and absence of intercept must match. These are caller-side artifact routes: `lbfgs` imports only standard-library packages. The specialized linear OLS/Ridge solvers remain independent; `ml/logistic` calls `optim/lbfgs` explicitly for its fixed regularized binary objective. See [LBFGS.md](LBFGS.md).

## 4. Stochastic + Econometrics

```text
                   ╔═════════════════════════════╗
                   ║   Historical observations   ║
                   ║  series / stats preparation ║
                   ╚═════════════════════════════╝
                                  │
          ┌───────────────────────┼───────────────────────┐
          ▼                       ▼                       ▼
┌───────────────────┐    ┌─────────────────┐    ┌───────────────────┐
│        hmm        │    │      arima      │    │      gjrgarch     │
│  regime posterior │    │  level forecast │    │ variance forecast │
└───────────────────┘    └─────────────────┘    └───────────────────┘
   Filter for live use; Smooth/Decode retrospective. Model fitting is separate.

   Closed returns + explicit masks ──► [rv] ──► observed RV / BPV / excess
   Observed variation is not another additive conditional-variance estimate.
   Explicit frames + previous posterior ──► [kalman] ──► prior / posterior / innovations
   [kalman] ══► [matrix]   SPD admission and multi-RHS Cholesky solve (Go import)

     Explicit seed + logical sample IDs
                     │
                     ▼
       ╔═══════════════════════════╗
       ║            rng            ║
       ║ versioned logical streams ║
       ╚═══════════════════════════╝
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
┌───────────────┐          ┌─────────────┐
│   bootstrap   │          │  montecarlo │
│ replicate RNG │          │   path RNG  │
└───────────────┘          └─────────────┘
    bootstrap → eligible source-index replicates
    montecarlo → supplied path RNG → caller Sampler

  ┌─────────────────────────────────────┐
  │  Sampler: RNG + explicit parameters │
  │     choose one model / time grid    │
  └─────────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
┌─────────────────┐      ┌───────────────┐
│       gbm       │      │ jumpdiffusion │
│  lognormal path │      │  Merton path  │
└─────────────────┘      └───────────────┘
         │                       │
         └───────────┬───────────┘
                     ▼
        ╔═════════════════════════╗
        ║  Complete sample vector ║
        ╚═════════════════════════╝

   Complete sample vector ──► [montecarlo: ordered reduction]
                          ──► scenario distribution

   [gbm] ══► [jumpdiffusion]   shared grid / zero-intensity delegation
   Both models can run independently of Monte Carlo.
```

HMM filtering is causal; smoothing and Viterbi are retrospective. Conditional GJR-GARCH variance is not a tail quantile. ARIMA's level prediction and innovation variance are distinct. GBM and Merton use explicit units and independently identified random streams. Monte Carlo supplies the path RNG to the caller’s Sampler, which runs the selected model and returns its complete admitted vector. The driver schedules and reduces, not calibrates models. Bootstrap returns indices; the caller chooses a statistically justified resampling design. Intensity zero in jumpdiffusion delegates to GBM under its existing contract.

For observed risk, [rv](RV.md) consumes regular log-return intervals from caller-admitted contiguous price runs. One missing close invalidates two adjacent returns. Its past W-return feature and the separately matured future W-return target may feed a frozen forecast comparison through [pairedloss](PAIREDLOSS.md); see [realized_regime](../examples/realized_regime.go). These are caller-side artifact paths, not direct imports or a combined conditional variance.

For causal linear state estimation, [kalman](KALMAN.md) directly imports [matrix](../numeric/matrix/doc.go) only for SPD admission and solution. An application supplies the time-specific F/G/H/R, owns source availability and checkpoints, and may combine a frozen [ols](OLS.md) baseline with dynamic beta and [pairedloss](PAIREDLOSS.md) on common matured residuals. See [causal_beta](../examples/causal_beta.go). The OLS and evaluation links are caller data flow, not Kalman imports.

## 5. Indicators + Market: measured levels and execution evidence

```text
                     ╔═══════════════════════════════╗
                     ║ Finalized market observations ║
                     ║ source policy + aligned slots ║
                     ╚═══════════════════════════════╝
                                     │
        ┌────────────────────┬───────┴──────────┬─────────────────┐
        ▼                    ▼                  ▼                 ▼
┌───────────────┐   ┌─────────────────┐   ┌───────────┐   ┌───────────────┐
│     Close     │   │      H/L/C      │   │   OHLCV   │   │     Trades    │
│   ema / rsi   │   │       atr       │   │ mfi / obv │   │      cvd      │
│ macd / bbands │   │  donchian (H/L) │   │     ad    │   │ volumeprofile │
└───────────────┘   └─────────────────┘   └───────────┘   └───────────────┘

    [ema] ══╗
            ╠══► [keltner] (mean + range; joint readiness)
    [atr] ══╝

    Price + compatible quantity + anchor ──► [vwap]
    Final bars + complete session manifest ──► [sessionlevels]
    OHLC + mask / complete H/L runs ──────────► structural map 6

┌─────────────────────┐   ┌───────────────────────┐   ┌─────────────────────┐
│  Indicator channels │   │   Execution evidence  │   │    Session levels   │
│     ready masks     │   │ flow / profile / VWAP │   │  previous completed │
└─────────────────────┘   └───────────────────────┘   └─────────────────────┘
           │                          │                          │
           └──────────────────────────┼──────────────────────────┘
                                      ▼
                      ╔═══════════════════════════════╗
                      ║ Caller-aligned feature ledger ║
                      ╚═══════════════════════════════╝
```

Keltner directly composes EMA(close) and Wilder ATR. MACD’s EMA recurrence is not a claim that callers must feed it an EMA result. Donchian uses highs/lows, BBands uses the admitted price window; each readiness policy is independent. MFI, OBV and A/D are independent volume indicators. CVD requires classified records with an explicit unknown policy; VolumeProfile requires ticks/lots, VWAP requires compatible prices/weights and explicit anchors. Keep observed zero-volume rows, missing slots, readiness and session finality separate. No bar proxy becomes actual execution flow just by using an indicator.

```text
Caller-certified L1/L2 cut ──► orderbook ──► Counts / Bid / Ask
                                   │
                                   └──────► exact M, W, I(K)
                                                │
                                                ▼
                                   caller-aligned feature ledger
```

This independent displayed-liquidity branch is caller data flow, not an import edge. Record grid, source cut, availability, Method and K. `AnalyzeL1` cannot create deeper levels; `WeightedMid` is a static best-quote statistic, not a learned micro-price or a fill estimate. A rejected observation remains unavailable.

```text
Caller-certified L1/L2 cut ──► orderbook.SnapshotResult ──► sweep.Compute
Explicit tick/lot grid + Request ────────────────────────────────┘
                                                               │
                                                               ▼
                                      Modeled parts / nominal / remainder / Stop
                                                               │
                                                               ▼
                                      Caller scenario and reconciliation ledger
```

`sweep` directly imports `market/orderbook`; the remaining arrows are caller-side data flow. Sweep walks full ranks rather than feature K, floors participation independently, and publishes exact nominal plus rational VWAP and adverse cost relative to the original best quote. The caller owns prior consumed capacity, fee reserve, latency and confirmed exchange fills. See [SWEEP.md](SWEEP.md).

```text
Caller-certified decision quote ──────┐
Confirmed fill ledger ────────────────┼──► impact.Measure ──► exact cost / matched move / markout
Quote history ──► asof ──► paired marks┘                         + pending / missing / matched lots
```
This is caller-side composition, not an import edge. Pair marks at each fill's checked DueNS, restore original delivery indices and retain the source status. Model and confirmation ledgers stay independent; see [IMPACT.md](IMPACT.md) and [book_execution.go](../examples/book_execution.go).

## 6. Structural events + sequential change monitoring

```text
                          ╔═══════════════════════════════════════╗
                          ║          Indexed observations         ║
                          ║  original masks + actual availability ║
                          ╚═══════════════════════════════════════╝
                                              │
        ┌──────────────────┬──────────────────┴┬──────────────────┬──────────────────┐
        ▼                  ▼                   ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌─────────────────┐  ┌─────────────┐  ┌─────────────────┐
│  candleshape  │  │     pivots    │  │    doubleturn   │  │     fvg     │  │      cusum      │
│  closed OHLC  │  │ scalar window │  │  positive close │  │   H/L runs  │  │ frozen baseline │
│ Valid/Defined │  │    KnownAt    │  │     BreakAt     │  │ ConfirmedAt │  │   Index/Score   │
└───────────────┘  └───────────────┘  └─────────────────┘  └─────────────┘  └─────────────────┘
        │                  │                   │                  │                  │
        └──────────────────┴──────────────────┬┴──────────────────┴──────────────────┘
                                              ▼
                       ╔═════════════════════════════════════════════╗
                       ║ Availability-aligned feature / event ledger ║
                       ╚═════════════════════════════════════════════╝

    [pivots.Stream] ══► [doubleturn] (nested; its own positive closes)
    [price pivots] + [feature pivots] ──► [divergence] ──► Pair/Event ledgers at actual delivery
    GeometryKnownAt is not BreakAt; a confirmed pivot is not a reversal.

    Complete compatible feature windows ──► [dtw] (map 2)
    Matured forecast errors / deltas ──────► [cusum] (map 7)
```

`doubleturn` directly uses `pivots.Stream` on its own admitted close stream; do not pass arbitrary external high/low pivots into it. Keep the independent pivot ledger at `KnownAt`; a doubleturn event is available at `BreakAt`, not its third extremum or `GeometryKnownAt`. CandleShape is a per-bar descriptor, not a detector: missing differs from flat, direction is independent of rounded Body. FVG is confirmed on the third bar, not the first. CUSUM crosses relative to a frozen baseline, resets both sums after an alarm or gap, and does not estimate historical shift onset. No joint detector, automatic signal, probability or fill is implied. Intersect relevant flags and use actual publication times.

`divergence` directly imports only `timeseries/pivots`. The caller supplies independently confirmed price and feature extrema on one uninterrupted original-row grid and their actual availability. It consumes each latest eligible left-hand feature once, resets only the missed price kind, and publishes strict geometric witnesses at the second price's availability. RSI and ASOF are optional caller-side artifact flow, not imports of the matching kernel. Read [DIVERGENCE.md](DIVERGENCE.md) and the [composite scenario](../examples/confirmed_extrema.go).

## 7. Evaluation: realized outcomes and forecast quality

```text
                        ╔═════════════════════════════╗
                        ║ Strategy / portfolio ledger ║
                        ║   caller accounting policy  ║
                        ╚═════════════════════════════╝
                                       │
        ┌───────────────────┬──────────┴─────────┬─────────────────────┐
        ▼                   ▼                    ▼                     ▼
┌───────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌───────────────────┐
│    drawdown   │  │      sharpe     │  │     sortino     │  │    profitfactor   │
│  equity marks │  │  excess returns │  │  target returns │  │ net closed cycles │
└───────────────┘  └─────────────────┘  └─────────────────┘  └───────────────────┘
        │                   │                    │                     │
        └───────────────────┴──────────┬─────────┴─────────────────────┘
                                       ▼
                    ╔═════════════════════════════════════╗
                    ║  Risk / realized performance report ║
                    ╚═════════════════════════════════════╝

                  Scheduled Issue + feature evidence + explicit Window
                                       │
                                       ▼
                  ╔═════════════════════════════════════════╗
                  ║               walkforward               ║
                  ║       Role + CanIssue (issue view)      ║
                  ╚═════════════════════════════════════════╝
                                       │
                    freeze model / calibrator / forecasts
                                       │
                          reconcile final target metadata
                                       │
                                       ▼
                  ╔═════════════════════════════════════════╗
                  ║               walkforward               ║
                  ║  Test/CanScore + original-index reasons ║
                  ╚═════════════════════════════════════════╝
                                       │
                  caller aligns target + frozen candidate + baseline
                                       │
                                       ▼
                  ╔═════════════════════════════════════════╗
                  ║                pairedloss               ║
                  ║  common target / horizon / unit + masks ║
                  ╚═════════════════════════════════════════╝
                                       │
             ┌─────────────────────────┴┬────────────────────────┐
             ▼                          ▼                        ▼
┌─────────────────────────┐   ┌───────────────────┐   ┌─────────────────────┐
│         Summary         │   │       Trace       │   │     Accumulator     │
│  coverage / MAEs / gain │   │ RowDelta + Paired │   │ exact sums / counts │
└─────────────────────────┘   └───────────────────┘   └─────────────────────┘

    Summary ──────────────────────────► forecast-quality report
    Trace ───┬──► [cusum]     frozen earlier calibration
             └──► [bootstrap] eligible blocks inside folds

    Accumulator A ──► PLL1 checkpoint ──► restore A (resume, not merge)

    State A (original OR restored) ──┐
                                     ├──► Merge ──► pooled Summary
    State B (disjoint observations) ─┘

    Sampled predicates ──► [firstpassage] ──► caller label / maturity / fixed risk
    Normalized mature cohort ──► [competingrisk] ──► Survival / two CIFs / risk counts

    Reconciled comparable losses ──► [tailrisk] ──► Exact VaR / ES / boundary mass
    Binary probabilities + reconciled labels ──► [forecastscore] (Brier / Gain / ECE)

    No realized PnL or individual-forecast confidence follows from skill.
```

For a chronological three-way experiment, `walkforward.Split` first separates issue eligibility from retrospective target admission: only Role/CanIssue reaches forecasting, while a later audit requires both the predetermined exclusive risk endpoint and final label availability to fit the same period cutoff. An early stop or embargo cannot extend that cutoff. Retain all scheduled Test positions and independent forecast masks. These are caller-owned artifact flows, not mandatory imports.

The two reports are independent: forecast skill is not realized PnL. Risk measures require a cashflow policy, matched return/target fractions or settled closed cycles in a common monetary unit. `pairedloss` compares candidate and baseline on exactly the same three-way admitted cohort; Coverage has its own denominator and defined flag. Exact Gain is rounded independently of both MAEs and the trace. Summary-only and trace requests have different output-range obligations. Merge requires caller-proven disjoint identities and target revisions. PLL1 is a structural continuation frame, not authentication. Feed a finite requested RowDelta or another explicitly defined loss series to CUSUM only after target maturity and frozen calibration; do not confuse rounded trace resampling with exact Gain. Bootstrap blocks must not cross missing slots or independent fold boundaries unless the separately stated model explicitly permits it.

For two frozen probabilities of the same binary event, `forecastscore.ScoreBinary` is an independent caller-selected branch from the same aligned records. It reports the original-index common cohort, exact paired Brier Gain, two independent reliability histograms and ECE. Its output is not a PairedLoss trace or checkpoint. Keep the historical and zero stress comparators on the same mask, and replay disjoint original rows for pooled Brier/ECE.

`firstpassage.Evaluate` contributes a caller-owned target label and prefix proof availability. Keep uncertainty counts; project only valid labels into WalkForward with checked End+1 and an unchanged declared horizon. This is data flow, not a dependency.

## Actual implementation versus application composition

Selected direct implementation relations (consumer → provider), not an exhaustive import list:

| Consumer | Provider | Meaning |
| --- | --- | --- |
| `mst` | `dijkstra` | KMB terminal shortest paths and path recovery. |
| `tsp` | `match` | Christofides perfect matching; not every solver. |
| `sax` | `paa` | Internal fractional aggregation of the transformed sequence. |
| `tfsax` | `sax`, `dtw` | Research ranking and exact alignment evidence. |
| `keltner` | `ema`, `atr` | Jointly ready mean/range channels. |
| `doubleturn` | `pivots` | Own nested causal extrema stream. |
| `divergence` | `pivots` | Confirmed extrema value type; actual delivery is attached by the caller. |
| `montecarlo`, `bootstrap` | `rng` | Path-indexed streams / replicate streams. |
| `jumpdiffusion` | `gbm`, `rng` | Shared time-grid/RNG contracts; intensity zero delegates to GBM. |
| `logistic` | `lbfgs` | Fixed analytic binary objective, bounded search and independent final verification. |

Cross-family imports are legitimate; family directories are navigation namespaces, not dependency layers. Generate the complete import DAG from source on the target checkout. Other arrows describe admitted artifact routes. Keep source time, revision, units, masks, event/target availability, error status and ownership with every boundary. No directory grouping changes a mathematical contract.
