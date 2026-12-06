<!-- SPDX-License-Identifier: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran -->
# Package composition

Architecture reviewed at [`4033439d2c5810ea3b5c76056b4b729524423841`](https://github.com/lvlath/go/commit/4033439d2c5810ea3b5c76056b4b729524423841).

Seven data-flow views across all 55 packages. The nine families classify objectives; source imports remain at the module root. The box-drawing palette follows `docs/ascii_draw_helper.md`.

**Reading the maps:** arrows denote data/artifact flow, not Go import direction. `══►` marks a specifically identified direct implementation composition (the consumer uses the producer); `──►` denotes caller-side or optional data flow. Ordinary arrows may also coincide with real imports; the diagrams are not an exhaustive import DAG. Independent branches need not all be executed. The owning package charter defines input admission, output law and error semantics.

## 1. Graph + Numeric: topology and optimization

```text
                 ┌────────────┐     ┌─────────────┐
                 │  builder   │     │  gridgraph  │
                 └──────┬─────┘     └──────┬──────┘
                        └────────┬─────────┘
                                 ▼
                        ╔════════════════╗
                        ║   core.Graph   ║
                        ╚════════╤═══════╝
                                 │
       ┌────────┬─────────┬──────┴──────┬───────────┬────────┐
       ▼        ▼         ▼             ▼           ▼        ▼
    ┌─────┐  ┌─────┐  ┌──────────┐  ┌──────┐   ┌───────┐ ╔════════╗
    │ bfs │  │ dfs │  │ dijkstra │  │ flow │   │  mst  │ ║ matrix ║
    └─────┘  └─────┘  └──────────┘  └──────┘   └───────┘ ╚═══╤════╝
      Hops   Structure    Costs     Capacity    MST/MSF      │
                                                             │
    dijkstra paths + core.Graph ──► mst (Steiner)            │
                                                             │
    Independent numeric data ──► matrix ─────────────────────┤
                                  │                          │
                                  ▼                  ┌───────┴───────┐
                                stats                ▼               ▼
                                                 ┌───────┐       ┌───────┐
                                                 │ match │══════►│  tsp  │
                                                 └───────┘       └───────┘
                                                   Pairs        Metric tours
                                                    (Christofides only)
```

- BFS uses unweighted topology; create `core.UnweightedView` when appropriate. DFS is not downstream of BFS. Dijkstra requires admitted nonnegative costs; flow consumes capacities, not distances.
- MST/MSF, KMB Steiner networks, covering walks, perfect matching and Hamiltonian tours solve different objectives. Metric closure plus matching may support Christofides; a Steiner walk is not its tour input.
- `matrix` also accepts independent dense numeric data. Distinguish missing arcs, real zero weights, parallel-edge aggregation, directed incidence loops and closure provenance. `stats` has scalar moments and optional matrix standardization.

## 2. Time series: observations to representation and retrieval

```text
                         Ordered observations
                                  │
                           ╔══════▼══════╗
                           ║   series    ║
                           ╚══════╤══════╝
                       Admitted grids/windows
                                  │
             ┌─────────┬──────────┴──────────┬─────────┐
             ▼         ▼                     ▼         ▼
          ┌─────┐  ┌──────┐             ┌───────┐  ┌───────┐
          │ acf │  │ pacf │             │  paa  │  │  dtw  │
          └──┬──┘  └──┬───┘             └───┬───┘  └───┬───┘
             │        │                     │          │
             │        │                     ▼          │
             │        │                 ┌───────┐      │
             │        │                 │  sax  │      │
             │        │                 └───┬───┘      │
             └────┬───┘                     └────┬─────┘
                  ▼                              ▼
             Caller order                  ┌───────────────┐
                review                     │     tfsax     │
                  │                        │ research gate │
                  ▼                        └───────────────┘
                arima

      Scalar observations + original mask ──► pivots / cusum (map 6)
```

ACF and PACF independently analyze complete fixed windows; neither provides an automatically causal feature stream. ACF/PACF can inform caller-selected ARIMA order. SAX uses fractional PAA. Euclidean MINDIST is not a certified DTW pruning bound. `tfsax` audits exact-DTW truth versus SAX ranking; it is not an admitted new encoder. A heuristic shortlist must not be described as an exact global nearest-neighbor result.

## 3. Numeric + Machine Learning

```text
                       Admitted feature rows
                                │
                       ╔════════▼═══════╗
                       ║     matrix     ║
                       ╚════════╤═══════╝
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
             ┌────────────┐        Original coordinates
             │   stats    │                 │
             │ Fit/Scale  │                 │
             └──────┬─────┘                 │
                    └────────────┬──────────┘
                                 ▼
                         Declared coordinates
            ┌───────────┬────────┴─────────┬───────────┐
            ▼           ▼                  ▼           ▼
        ┌───────┐   ┌───────┐          ┌───────┐  Caller tensor packing
        │  ols  │   │ ridge │          │  pca  │       + frozen weights
        └───┬───┘   └───┬───┘          └───┬───┘           │
            │           │                  │               ▼
            │           │                  │          ┌────────┐
            ▼           ▼                  ▼          │  lstm  │
         Linear     Regularized          Latent       └───┬────┘
        prediction  prediction           factors          ▼
                                                     Recurrent outputs

      Explicit prediction head/target adapter ──► pairedloss (map 7)
```

Fit optional scaling and PCA on training rows only; freeze coordinates and model identity before holdout. OLS and Ridge are different objectives. Covariance PCA is not an implicit SVD solver. LSTM provides recurrent inference with external weights, not a trained task-specific forecasting head. Preserve original units at the evaluation boundary.

## 4. Stochastic + Econometrics

```text
         Historical observations              Seed + logical path ID
                    │                                │
             ┌──────▼───────┐                  ┌─────▼─────┐
             │ series/stats │                  │    rng    │
             └──────┬───────┘                  └─────┬─────┘
                    │                                │
           ┌────────┼─────────┐             ┌────────┴────────┐
           ▼        ▼         ▼             ▼                 ▼
        ┌─────┐ ┌───────┐ ┌──────────┐  ┌───────┐     ┌───────────────┐
        │ hmm │ │ arima │ │ gjrgarch │  │  gbm  │     │ jumpdiffusion │
        └──┬──┘ └───┬───┘ └────┬─────┘  └───┬───┘     └───────┬───────┘
           │        │          │            └────────┬────────┘
           ▼        ▼          ▼                     ▼
        Regimes  Mean/level  Variance           Caller Sampler
           │        │          │                     │
           │        │          │                ┌────▼──────┐
           │        │          │                │ montecarlo│
           │        │          │                └────┬──────┘
           ▼        ▼          ▼                     ▼
          Separate model evidence             Scenario distribution

    Explicit GBM/Merton parameters + time grid ──► model paths
    Observations + rng ──► bootstrap ──► source index replicates
```

HMM filtering is causal; smoothing and Viterbi are retrospective. Conditional GJR-GARCH variance is not a tail quantile. ARIMA's level prediction and innovation variance are distinct. GBM and Merton use explicit units and independently identified random streams; the caller's sampler uses complete paths only. Monte Carlo schedules and reduces, not calibrates models. Bootstrap returns indices; the caller chooses a statistically justified resampling design. Intensity zero in jumpdiffusion delegates to GBM under its existing contract.

## 5. Indicators + Market: measured levels and execution evidence

```text
                       Finalized market observations
                                     │
                            series / source policy
                                     │
             ┌───────────┬───────────┼───────────────┐
             ▼           ▼           ▼               ▼
           Close        H/L/C       OHLCV        Executed trades
             │           │           │               │
     ┌───────┼───────┐   ├──────┐    ├─────┬─────┐   ├──────────────┐
     ▼       ▼       ▼   ▼      ▼    ▼     ▼     ▼   ▼              ▼
    ema     rsi    macd atr donchian mfi  obv    ad cvd      volumeprofile
     ║                   ║
     ╚═════════╤═════════╝
               ▼
            keltner

    Close windows ─────────────────► bbands
    Price + quantity + reset ──────► vwap
    Bars + complete session manifest ► sessionlevels
    Closed OHLC + mask ────────────► candleshape (map 6)
    Closed H/L ────────────────────► fvg (map 6)
```

Keltner directly composes EMA(close) and Wilder ATR. MFI, OBV and A/D are independent volume indicators. CVD requires classified records with an explicit unknown policy; VolumeProfile requires ticks/lots, VWAP requires compatible prices/weights and explicit anchors. Keep observed zero-volume rows, missing slots, readiness and session finality separate. No bar proxy becomes actual execution flow just by using an indicator.

## 6. Structural events + sequential change monitoring

```text
                                     Original indexed observations
                                 Caller admission / source availability
                                                   │
         ┌────────────────────┬────────────────────┼────────────────────┬────────────────────┐
         ▼                    ▼                    ▼                    ▼                    ▼
    Closed OHLC         Scalar + mask       Positive closes         Closed H/L         Scalar + mask
       + mask           strict window            + mask           complete runs       frozen baseline
         │                    │                    │                    │                    │
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│   candleshape   │  │      pivots     │  │    doubleturn   │  │       fvg       │  │      cusum      │
└─────────────────┘  └─────────────────┘  └─────────────────┘  └─────────────────┘  └─────────────────┘
         │                    │                    │                    │                    │
         ▼                    ▼                    ▼                    ▼                    ▼
  Valid / Defined      Index / KnownAt      GeometryKnownAt        ConfirmedAt         Index / Score
    Body / Wicks        Peak / Trough           BreakAt              Interval            Up / Down
         │                    │                    │                    │                    │
         └────────────────────┴────────────────────┼────────────────────┴────────────────────┘
                                                   ▼
                             Availability-aligned feature and event ledger

    Direct composition: pivots.Stream ═════► doubleturn (nested, positive closes)
```

`doubleturn` directly uses `pivots.Stream` on its own admitted close stream; do not pass arbitrary external high/low pivots into it. Keep the independent pivot ledger at `KnownAt`; a doubleturn event is available at `BreakAt`, not its third extremum or `GeometryKnownAt`. CandleShape is a per-bar descriptor, not a detector: missing differs from flat, direction is independent of rounded Body. FVG is confirmed on the third bar, not the first. CUSUM crosses relative to a frozen baseline, resets both sums after an alarm or gap, and does not estimate historical shift onset. No joint detector, automatic signal, probability or fill is implied. Intersect relevant flags and use actual publication times.

## 7. Evaluation: realized outcomes and forecast quality

```text
    Strategy / portfolio ledger          Versioned forecasts + matured labels
                 │                                      │
       ┌─────────┼──────────┐                  Target/horizon/unit join
       ▼         ▼          ▼                            │
     Equity    Matched    Closed                   Independent masks
     marks     returns    cycles                         │
       │       ┌─┴──┐       │                            ▼
       ▼       ▼    ▼       ▼                     ╔════════════╗
   drawdown sharpe sortino profitfactor           ║ pairedloss ║
       │       │    │       │                     ╚══════╤═════╝
       └───────┴────┴──┬────┘                            │
                       ▼                    ┌────────────┼────────────┐
                 Risk and realized          ▼            ▼            ▼
                 performance report      Summary      RowDelta      Exact fold
                                         Coverage      + Paired      accumulator
                                            │            │            │
                                            │       ┌────┴─────┐      ▼
                                            │       ▼          ▼     PLL1
                                            │     cusum    bootstrap  Merge
                                            │       │          │      │
                                            ▼       ▼          ▼      ▼
                                         Model-quality and monitoring report
```

The two reports are independent: forecast skill is not realized PnL. Risk measures require a cashflow policy, matched return/target fractions or settled closed cycles in a common monetary unit. `pairedloss` compares candidate and baseline on exactly the same three-way admitted cohort; Coverage has its own denominator and defined flag. Exact Gain is rounded independently of both MAEs and the trace. Summary-only and trace requests have different output-range obligations. Merge requires caller-proven disjoint identities and target revisions. PLL1 is a structural continuation frame, not authentication. Feed a finite requested RowDelta or another explicitly defined loss series to CUSUM only after target maturity and frozen calibration; do not confuse rounded trace resampling with exact Gain. Bootstrap blocks must not cross missing slots or independent fold boundaries unless the separately stated model explicitly permits it.

## Actual implementation versus application composition

The selected direct compositions to highlight are `paa` into `sax`, `ema` and `atr` into `keltner`, `match` into the Christofides branch of `tsp`, and `pivots.Stream` into `doubleturn`. Other arrows describe admitted artifact routes; a full import graph should be generated from source on the target checkout. Keep source time, revision, units, masks, event/target availability, error status and ownership with every boundary. No directory grouping changes a mathematical contract.
