<!-- SPDX-License-Identifier: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran -->
# Package composition

Six caller-side data-flow views across the 50 current packages. Arrows are not an assertion of actual Go imports. The nine approved navigation families are listed in [the index](README.md). No directory relocation is claimed.

### Graph + Numeric: topology and optimization

```text
                    ┌───────────────────────┐
                    │ builder  │  gridgraph │
                    └───────────┬───────────┘
                                ▼
                       ╔════════════════╗
                       ║ core.Graph     ║
                       ╚═══════╤════════╝
          ┌────────┬───────────┼────────┬──────────┐
          ▼        ▼           ▼        ▼          ▼
        bfs       dfs       dijkstra   flow    ╔════════╗
    hop view   structure       │      capacity ║ matrix ║
                               ▼               ╚═══╤════╝
                              mst                  ├─────────┐
                           (Steiner)               ▼         ▼
                               │                 match      stats
                               │                   │         │
                               └──── metric costs ─┤         │
                                                   ▼         ▼
                                                  tsp    features
```

Use `core.UnweightedView` for hop-count BFS over weighted topology. Graph weights, capacity, adjacency, incidence and metric closure are distinct representations. `matrix` also accepts independent numeric data. Matching and MST are building blocks of metric TSP; a Steiner covering walk is not a Hamiltonian tour.

### Time series: observations to patterns

```text
                       Ordered observations
                                │
                         ╔══════▼══════╗
                         ║   series    ║
                         ╚══════╤══════╝
                      admitted grids / windows
           ┌──────────┬─────────┴────────┬──────────┐
           ▼          ▼                  ▼          ▼
          acf        pacf                paa        dtw
           │          │                  ▼          │
           │          │                 sax         │
           └────┬─────┘                  └────┬─────┘
                ▼                             ▼
              arima                         tfsax
         caller order choice           research gate
```

ACF and PACF independently consume a window; PACF does not require an ACF result. SAX uses PAA; Euclidean MINDIST is not a certified DTW bound. TFSAX audits exact DTW versus SAX retrieval, not a production trend encoder.

### Numeric + Machine Learning

```text
                         Feature matrix
                                │
                         ╔══════▼══════╗
                         ║   matrix    ║
                         ╚══════╤══════╝
                                ▼
                         ┌─────────────┐
                         │ stats       │
                         │ Fit / Scale │
                         └──────┬──────┘
                       Frozen coordinates
           ┌────────────┬───────┴────────┬────────────┐
           ▼            ▼                ▼            ▼
          ols          ridge            pca          lstm
           │            │                │            │
           ▼            ▼                ▼            ▼
        Linear      Regularized        Latent      Recurrent
      predictions   predictions       factors      features
```

Scaling is optional and fitted on training data only. LSTM receives caller-packed batch-first tensors and already trained weights, not an automatic matrix-to-LSTM conversion. PCA is an unsupervised model, not a regression target or automatic SVD fallback.

### Stochastic + Econometrics

```text
   Historical observations           Explicit model parameters
              │                                │
              ▼                                ▼
      ┌──────────────┐                    ┌─────────┐
      │ series/stats │                    │   rng   │
      └──────┬───────┘                    └────┬────┘
     ┌───────┼──────────┐              ┌───────┴────────┐
     ▼       ▼          ▼              ▼                ▼
    hmm    arima     gjrgarch         gbm         jumpdiffusion
     │       │          │              │                │
     │       │          │              └────────┬───────┘
     ▼       ▼          ▼                       ▼
  Regimes   Mean     Variance               montecarlo
                                                │
                                                ▼
                                          Scenario moments

   Observations ──► bootstrap (rng) ──► indexed replicates
```

Filtering is causal; HMM smoothing is retrospective. ACF/PACF can guide a caller's ARIMA order. Conditional variance is not a tail quantile. Bootstrap returns indices, while Monte Carlo consumes a sampler and reduces independent logical paths in canonical order; no model calibration is implied.

### Indicators + Market

```text
                      Finalized observations
                                │
                        series / validity
                                │
          ┌─────────────┬───────┴────────┬─────────────┐
          ▼             ▼                ▼             ▼
       Close          H/L/C          OHLCV         Executions
          │             │                │             │
   ┌──────┼──────┐      ├─────────┐    ┌─┼───┐     ┌───┴───────┐
   ▼      ▼      ▼      ▼         ▼    ▼ ▼   ▼     ▼           ▼
  ema    rsi    macd   atr    donchian mfi obv ad  cvd    volumeprofile
   │                    │
   └─────────┬──────────┘
             ▼
          keltner

   Close windows ──────────────────► bbands
   Price + weights + reset ─────────► vwap
   Bars + explicit session partition ► sessionlevels
   Closed first/third-bar geometry ─► fvg
```

Only Keltner directly composes the public EMA and ATR kernels. MFI, OBV and A/D are independent candle features; CVD needs classified quantities, and VolumeProfile needs executed ticks/lots. Intersect readiness masks and retain actual availability times; FVG is sparse confirmed geometry, not a fill or lifecycle state.

### Risk: performance evidence

```text
                       Strategy / portfolio ledger
                                  │
                ┌─────────────────┼─────────────────┐
                ▼                 ▼                 ▼
           Marked equity     Matched returns    Closed cycles
                │                 │                 │
                ▼            ┌────┴────┐            ▼
             drawdown        ▼         ▼       profitfactor
                │          sharpe    sortino        │
                │            │         │            │
                └────────────┴────┬────┴────────────┘
                                 ▼
                       Quantitative risk report
```

Equity must be admitted under a cashflow policy; rates/targets are matched fractions, net realized cycles use one fixed monetary unit. Undefined ratios are not zero or infinity, annualization is explicit and conditional, and final drawdown recovery is retrospective.
