<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/README.md
  Package reference: github.com/lvlath/go (all mapped packages)
  Purpose: package guide and source charter discovery.
  Contract status: navigation; the selected revision's source defines the API.
  Scope: eleven objective-based package families, tutorials and engineering rules.
  License: lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->
# lvlath documentation index

For the first stable release: [changelog](../CHANGELOG.md) · [v0-to-v1 migration](MIGRATION_V1.md) · [release and compatibility policy](RELEASE.md).

| Start with                              | Follow the values through these packages                                                                                                   | Caller responsibility                                                                  |
|-----------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| Nodes, edges, capacities                | [core](../graph/core/doc.go) → [bfs](../graph/bfs/doc.go), [dijkstra](../graph/dijkstra/doc.go) or [flow](../graph/flow/doc.go)                                    | Select graph capabilities and edge semantics.                                          |
| Aligned series                          | [series](../timeseries/series/doc.go) → [paa](../timeseries/paa/doc.go), [sax](../timeseries/sax/doc.go) or [dtw](../timeseries/dtw/doc.go)                                            | Choose clock, representation and scale before comparing distances.                     |
| Irregular, revisioned evidence | [asof](../timeseries/asof/doc.go) → caller readiness mask → [series](../timeseries/series/doc.go) | Keep event and availability clocks distinct; transform contiguous ready runs. |
| Features and target                     | [pca](../ml/pca/doc.go), [ols](../ml/ols/doc.go) or [ridge](../ml/ridge/doc.go)                                                                     | Fit preprocessing and models on eligible training rows. Keep the target maturity time. |
| Matured binary target | [logistic](../ml/logistic/doc.go) → [forecastscore](../evaluation/forecastscore/doc.go) through a caller adapter | Freeze scaling and model; compare probabilities only on a common later cohort. |
| Nonlinear binary target | [gbdt](../ml/gbdt/doc.go) → [forecastscore](../evaluation/forecastscore/doc.go) through a caller adapter | Fit observed cuts only on mature train; compare frozen scores with logistic on the same indices. |
| Frozen score calibration | [isotonic](../ml/isotonic/doc.go) → [forecastscore](../evaluation/forecastscore/doc.go) through a caller adapter | Use a separate matured calibration cohort; preserve range diagnostics and common final test rows. |
| Regression uncertainty | [ridge](RIDGE.md) or another frozen regressor → [conformal](CONFORMAL.md) through a caller adapter | Separate mature calibration cohort; exact rank, outward bounds, unavailable state and later coverage/width audit. |
| Fixed smooth scalar objective | [lbfgs](../optim/lbfgs/doc.go) | Supply a complete analytic gradient, explicit Plan and fixed training snapshot; validate the fitted parameters independently. |
| Market observations                     | [donchian](../indicators/donchian/doc.go), [sessionlevels](../market/sessionlevels/doc.go), [cvd](../market/cvd/doc.go) or [volumeprofile](../market/volumeprofile/doc.go) | Supply the correct window, session boundaries and source fields.                       |
| Displayed quote depth | [orderbook](../market/orderbook/doc.go) → caller readiness/feature ledger | Certify one L1/L2 cut and grid; keep full ranks, explicit K and missing observations. |
| Static execution feasibility | [orderbook](../market/orderbook/doc.go) → [sweep](../execution/sweep/doc.go) | Explicit request, tick/lot units, prior-consumption ledger; distinguish modeled parts and actual fills. |
| Confirmed execution attribution | [asof](../timeseries/asof/doc.go) → caller pairing → [impact](../market/impact/doc.go) | Fixed decision reference, independent confirmed fills, inclusive horizon witnesses; report matched/filled lot coverage. |
| Closed OHLC morphology                 | [candleshape](../market/candleshape/doc.go) → caller-side join with [pivots](../timeseries/pivots/doc.go), [doubleturn](../market/doubleturn/doc.go); complete feature windows → [dtw](../timeseries/dtw/doc.go) | Preserve masks, original indices and actual availability; geometry is not confirmation. |
| Confirmed price/feature disagreement | [pivots](PIVOTS.md) + independently confirmed feature pivots → [divergence](DIVERGENCE.md) | Same session and original row axis, actual availability, unique leftward matches and strict geometry; not a reversal probability. |
| Sequential change monitoring | [series](../timeseries/series/doc.go) returns or matched matured forecast losses → [cusum](../timeseries/cusum/doc.go) with a frozen [stats](../numeric/stats/doc.go) baseline | Keep every masked slot, actual availability, calibration identity and the committed event cursor. |
| Discrete distribution shift | [asof](ASOF.md) status counts or frozen feature bins → [information](INFORMATION.md); matured scores → [forecastscore](FORECASTSCORE.md) / [cusum](CUSUM.md) | Keep dictionary version, scheduled and common-ready counts, label maturity and independent threshold validation. |
| Model and reproducible randomness       | [rng](../stochastic/rng/doc.go), [bootstrap](../stochastic/bootstrap/doc.go) and [montecarlo](../stochastic/montecarlo/doc.go)                                              | Record configuration and sampling unit.                                                |
| Scheduled forecasting and maturity | [walkforward](../evaluation/walkforward/doc.go) | Three explicit periods, fixed-risk purge and independent issue/score masks before fitting or scoring. |
| Matured forecast targets | [pairedloss](../evaluation/pairedloss/doc.go), [cusum](../timeseries/cusum/doc.go) and [bootstrap](../stochastic/bootstrap/doc.go) | Common target identity, frozen baseline, masks, gap-safe blocks and disjoint folds. |
| Matured binary probability forecasts | [forecastscore](../evaluation/forecastscore/doc.go) | Explicit shared cohort, exact Brier Gain, independent reliability bins and ECE. |
| Sampled competing events | [firstpassage](../evaluation/firstpassage/doc.go) | First proven outcome, explicit uncertainty and maximum prefix availability on a fixed grid. |
| Competing-risk cohort incidence | [competingrisk](../evaluation/competingrisk/doc.go) | Two causes, inclusive right censoring, risk counts and supported CIF queries. |
| Marked equity, returns or closed trades | [drawdown](../evaluation/drawdown/doc.go), [sharpe](../evaluation/sharpe/doc.go), [sortino](../evaluation/sortino/doc.go), [profitfactor](../evaluation/profitfactor/doc.go), [tailrisk](../evaluation/tailrisk/doc.go)           | Match the measure to its input and accounting rule.                                    |
| Closed adjacent returns on a regular grid | [series](../timeseries/series/doc.go), [rv](../econometrics/rv/doc.go), [pairedloss](../evaluation/pairedloss/doc.go) | Keep missing intervals and score frozen forecasts only on matured targets. |
| Synchronized measurements and explicit transition models | [kalman](../econometrics/kalman/doc.go), [matrix](../numeric/matrix/doc.go), [pairedloss](../evaluation/pairedloss/doc.go) | Own clocks, full R and model identity; compare only matured common residuals. |

Rows give example routes, not import chains. See [the seven composition maps](PACKAGE_COMPOSITION.md) and [the physical layout](PACKAGE_LAYOUT.md). The eleven family tables below list each package once; the linked domain directories are the current source layout, not a Go dependency hierarchy.

| Composition view | When to use it |
| --- | --- |
| [1. Graph + Numeric](PACKAGE_COMPOSITION.md#1-graph--numeric-topology-and-optimization) | Topology, hop/cost/capacity objectives, graph-to-matrix adapters, matching and tours. |
| [2. Time series](PACKAGE_COMPOSITION.md#2-time-series-observations-to-representation-and-retrieval) | Bitemporal evidence, ordered grids, dependence, fractional PAA/SAX, alignment and research retrieval. |
| [3. Numeric + Machine Learning](PACKAGE_COMPOSITION.md#3-numeric--machine-learning) | Frozen coordinates, fitted regression, PCA, recurrent inference or smooth numerical optimization. |
| [4. Stochastic + Econometrics](PACKAGE_COMPOSITION.md#4-stochastic--econometrics) | Regimes, conditional forecasts, model paths, RNG and scenario reduction. |
| [5. Indicators + Market](PACKAGE_COMPOSITION.md#5-indicators--market-measured-levels-and-execution-evidence) | Finalized bar features, quantities, anchor/session policy and execution data. |
| [6. Structural events + change monitoring](PACKAGE_COMPOSITION.md#6-structural-events--sequential-change-monitoring) | Geometry, confirmed extrema, crossings, gap evidence and calibrated alarms. |
| [7. Evaluation](PACKAGE_COMPOSITION.md#7-evaluation-realized-outcomes-and-forecast-quality) | Realized outcome accounting, chronological admission, matched forecasts and disjoint evaluation state. |

Start with the [repository README](../README.md), [tutorial](TUTORIAL.md),
[FAQ & Tips](FAQ_%26_TIPS.md), [UES](lvlath_UES.md) and [AGENTS](../AGENTS.md).
The following map contains 73 packages grouped into eleven directions by mathematical objective, not
by Go import dependency. Read the owning package charter and public GoDoc at
the actual module revision before using a result. The root GoDoc is an overview,
not a re-exporting facade. FVG, CVD, VolumeProfile and CandleShape are independent
batch kernels; CandleShape also provides scalar morphology. DoubleTurn uses
Pivots; CUSUM is an independent scalar detector with transactional batch/stream/chunk replay. Application-level joins do not otherwise imply imports.

From the repository root, run `go test ./<family>/<package> -run '^Example' -count=1` using the actual grouped path (for example, `./timeseries/dtw`).
For combined programs see [examples](../examples/README.md).


## Graph: topology, paths, capacity and discrete optimization (10)

Domain directory: [`graph/`](../graph/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `core`      | [CORE.md](CORE.md)                 | [doc.go](../graph/core/doc.go)      | Deterministic capability-driven graph topology, stable IDs and traversal surfaces.                                  |
| `builder`   | [Builder GoDoc](../graph/builder/doc.go) | [doc.go](../graph/builder/doc.go)   | Deterministic graph constructors and numeric datasets for experiments.                                              |
| `gridgraph` | [GRID_GRAPH.md](GRID_GRAPH.md)     | [doc.go](../graph/gridgraph/doc.go) | Rectangular lattice connectivity, island analysis, 0-1 expansion and conversion to core.Graph.                      |
| `bfs`       | [BFS.md](BFS.md)                   | [doc.go](../graph/bfs/doc.go)       | Unweighted shortest-hop traversal, deterministic paths and weak components.                                         |
| `dfs`       | [DFS.md](DFS.md)                   | [doc.go](../graph/dfs/doc.go)       | Depth-first forest, finish order, cycle witnesses and topological sort.                                             |
| `dijkstra`  | [DIJKSTRA.md](DIJKSTRA.md)         | [doc.go](../graph/dijkstra/doc.go)  | Full SSSP and four target methods: Dijkstra, bidirectional, consistent A*, balanced bidirectional A*.               |
| `mst`       | [MST.md](MST.md)                   | [doc.go](../graph/mst/doc.go)       | Prim/Kruskal MST/MSF, KMB graph Steiner approximation, closed or fixed-end tree-covering walks.                     |
| `flow`      | [FLOW.md](FLOW.md)                 | [doc.go](../graph/flow/doc.go)      | Canonical MaxFlow (Dinic, Edmonds-Karp, Ford-Fulkerson) with MaxFlowResult residual, cut and interruption evidence. |
| `match`     | [MATCH.md](MATCH.md)               | [doc.go](../graph/match/doc.go)     | Minimum-weight perfect matching on an ordered even matrix subset; exact-or-error Blossom and explicit Greedy.       |
| `tsp`       | [TSP.md](TSP.md)                   | [doc.go](../graph/tsp/doc.go)       | Matrix-backed TSP/ATSP, exact Held-Karp and completed Branch-and-Bound, Christofides and local search.              |

## Dense algebra and numerical statistics (3)

Domain directory: [`numeric/`](../numeric/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `matrix`    | [MATRICES.md](MATRICES.md)         | [doc.go](../numeric/matrix/doc.go)    | Row-major dense algebra, graph adapters, APSP, stable statistics, pivoted solves and direct economy SVD.            |
| `stats` | [STATS.md](STATS.md) | [doc.go](../numeric/stats/doc.go) | Stable scalar moments, Chan merges, immutable fitted column standardization.                                     |
| `information` | [INFORMATION.md](INFORMATION.md) | [doc.go](../numeric/information/doc.go) | Equal-weight discrete Jensen-Shannon divergence with exact count admission and per-bin evidence. |

## Time, features and alignment (10)

Domain directory: [`timeseries/`](../timeseries/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `series` | [SERIES.md](SERIES.md) | [doc.go](../timeseries/series/doc.go) | Exact integer-nanosecond grids, causal lag/difference/returns, complete index windows.                                      |
| `asof` | [ASOF.md](ASOF.md) | [doc.go](../timeseries/asof/doc.go) | Deterministic decision-time evidence, revision precedence, exact age, detached results and explicit readiness. |
| `acf`    | [ACF.md](ACF.md)       | [doc.go](../timeseries/acf/doc.go)    | Direct fixed-window sample autocorrelation with common or lag-adjusted denominator and pair counts.                         |
| `pacf`   | [PACF.md](PACF.md)     | [doc.go](../timeseries/pacf/doc.go)   | Common-n Durbin-Levinson partial autocorrelation and order-wise prediction-error variance.                                  |
| `paa`    | [PAA.md](PAA.md)       | [doc.go](../timeseries/paa/doc.go)    | Fractional equal-duration compression with exact rational segment geometry and correctly rounded means.                     |
| `sax`    | [SAX.md](SAX.md)       | [doc.go](../timeseries/sax/doc.go)    | Immutable symbolic encoders over fractional PAA, explicit normalization and compatible Euclidean MINDIST.                   |
| `dtw`    | [DTW.md](DTW.md)       | [doc.go](../timeseries/dtw/doc.go)    | Scalar, cost-matrix and multivariate alignment; bounded classifications and exact fixed-length squared-scalar top-K search. |
| `tfsax`  | [TFSAX.md](TFSAX.md)   | [doc.go](../timeseries/tfsax/doc.go)  | Research-only exact absolute-cost DTW oracle versus classical SAX TopM retrieval.                                           |
| `pivots` | [PIVOTS.md](PIVOTS.md) | [doc.go](../timeseries/pivots/doc.go) | Confirmed strict local extrema; distinct Index/KnownAt, mask, batch and replayable stream. |
| `cusum` | [CUSUM.md](CUSUM.md) | [doc.go](../timeseries/cusum/doc.go) | Correctly rounded two-sided mean-shift detection with frozen baseline, dual reset, gap isolation, sparse Events and v1 Final; transactional scalar/chunk continuation. |

## Fitted models and recurrent inference (8)

Domain directory: [`ml/`](../ml/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `ols`   | [OLS.md](OLS.md)     | [doc.go](../ml/ols/doc.go)   | Full-rank least squares by column-pivoted QR, physical-unit coefficients and frozen prediction.                  |
| `ridge` | [RIDGE.md](RIDGE.md) | [doc.go](../ml/ridge/doc.go) | Positive-Lambda L2 regression via protected augmented pivoted QR, including wide/collinear designs.              |
| `logistic` | [LOGISTIC.md](LOGISTIC.md) | [doc.go](../ml/logistic/doc.go) | Slope-only L2, explicit balanced intercept anchoring, verified stationarity and immutable binary probability inference. |
| `gbdt` | [GBDT.md](GBDT.md) | [doc.go](../ml/gbdt/doc.go) | Train-only observed quantiles, ordered second-order binary trees, explicit budgets and immutable predictions. |
| `isotonic` | [ISOTONIC.md](ISOTONIC.md) | [doc.go](../ml/isotonic/doc.go) | Exact weighted PAVA, immutable maximal plateaus, rational interpolation and explicit boundary treatment. |
| `conformal` | [CONFORMAL.md](CONFORMAL.md) | [doc.go](../ml/conformal/doc.go) | Nonnegative split-conformal distance, exact uint64 rank, outward interval expansion and explicit unavailable calibration. |
| `pca`   | [PCA.md](PCA.md)     | [doc.go](../ml/pca/doc.go)   | Immutable training covariance eigenbasis, projection and reconstruction in original units.                       |
| `lstm`  | [LSTM.md](LSTM.md)   | [doc.go](../ml/lstm/doc.go)  | Frozen single-layer unidirectional PyTorch IFGO recurrent inference over masked batch-first tensors.             |

## Stochastic computation and resampling (5)

Domain directory: [`stochastic/`](../stochastic/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `rng`           | [RNG.md](RNG.md)                     | [doc.go](../stochastic/rng/doc.go)           | Version-pinned SHA-256/PCG-DXSM logical-path streams, open uniforms and cached normals.                      |
| `bootstrap`     | [BOOTSTRAP.md](BOOTSTRAP.md)         | [doc.go](../stochastic/bootstrap/doc.go)     | Moving, Circular and Stationary dependent-data block-index ensembles.                                        |
| `montecarlo`    | [MONTECARLO.md](MONTECARLO.md)       | [doc.go](../stochastic/montecarlo/doc.go)    | Bounded-parallel independent vector sampling with ordered moments and optional exact empirical quantiles.    |
| `gbm`           | [GBM.md](GBM.md)                     | [doc.go](../stochastic/gbm/doc.go)           | Exact-in-distribution lognormal endpoint paths on explicit elapsed-time grids.                               |
| `jumpdiffusion` | [JUMPDIFFUSION.md](JUMPDIFFUSION.md) | [doc.go](../stochastic/jumpdiffusion/doc.go) | Experimental Merton compound-Poisson lognormal jumps on GBM grids.                                           |

## Hidden regimes and econometrics (5)

Domain directory: [`econometrics/`](../econometrics/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `hmm`   | [HMM.md](HMM.md)     | [doc.go](../econometrics/hmm/doc.go)   | Categorical and diagonal-Gaussian hidden Markov models, filtering, smoothing, Viterbi and multi-sequence MAP-EM. |
| `arima`         | [ARIMA.md](ARIMA.md)                 | [doc.go](../econometrics/arima/doc.go)         | Fixed nonseasonal conditional Gaussian ARIMA with anchored level forecasts and marginal innovation variance. |
| `gjrgarch`      | [GJRGARCH.md](GJRGARCH.md)           | [doc.go](../econometrics/gjrgarch/doc.go)      | Stationary asymmetric GJR-GARCH(1,1), causal variance, expected-variance forecasts and Gaussian QMLE.        |
| `rv` | [RV.md](RV.md) | [doc.go](../econometrics/rv/doc.go) | Exact rolling realized and bipower variation; independent root and positive excess, explicit readiness. |
| `kalman` | [KALMAN.md](KALMAN.md) | [doc.go](../econometrics/kalman/doc.go) | Causal linear state estimation with correlated masks, Joseph covariance and immutable continuation. |

## Trend, momentum, range and candle volume (11)

Domain directory: [`indicators/`](../indicators/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `ema`           | [EMA.md](EMA.md)                     | [doc.go](../indicators/ema/doc.go)           | Exact affine exponential levels with explicit SMA or First seed and recoverable streams.                                                    |
| `rsi`           | [RSI.md](RSI.md)                     | [doc.go](../indicators/rsi/doc.go)           | Wilder gain/loss oscillator over ordered finite positive prices, batch and checkpointable stream.                                           |
| `divergence` | [DIVERGENCE.md](DIVERGENCE.md) | [doc.go](../indicators/divergence/doc.go) | Causal confirmed-extrema matching, permanent feature retirement and strict geometric evidence at actual delivery. |
| `macd`          | [MACD.md](MACD.md)                   | [doc.go](../indicators/macd/doc.go)          | SMA-seeded fast/slow Appel EMAs, signed Line/Signal/Histogram and separate masks.                                                           |
| `atr`           | [ATR.md](ATR.md)                     | [doc.go](../indicators/atr/doc.go)           | Exact signed-candle True Range and Wilder ATR with independent readiness and replay.                                                        |
| `bbands`        | [BBANDS.md](BBANDS.md)               | [doc.go](../indicators/bbands/doc.go)        | Current-inclusive arithmetic-mean bands, independently rounded PercentB/Bandwidth and three readiness masks; batch-only.                    |
| `keltner`       | [KELTNER.md](KELTNER.md)             | [doc.go](../indicators/keltner/doc.go)       | Public EMA(close)/Wilder ATR composition, jointly ready fused bands and detached batch output.                                              |
| `donchian`      | [DONCHIAN.md](DONCHIAN.md)           | [doc.go](../indicators/donchian/doc.go)      | Observed rolling high/low channels with explicit current-bar policy and exact midpoint.                                                     |
| `mfi`           | [MFI.md](MFI.md)                     | [doc.go](../indicators/mfi/doc.go)           | Rolling volume-weighted typical-price flow over P transitions, compensated sums.                                                            |
| `obv`           | [OBV.md](OBV.md)                     | [doc.go](../indicators/obv/doc.go)           | Cumulative signed current-candle base volume with compensated accumulation.                                                                 |
| `ad`            | [AD.md](AD.md)                       | [doc.go](../indicators/ad/doc.go)            | Chaikin close-location-weighted current-candle base volume with compensated accumulation.                                                   |

<a id="market-structure-and-execution-evidence-8"></a>

## Market structure and execution evidence (9)

Domain directory: [`market/`](../market/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `vwap`          | [VWAP.md](VWAP.md)                   | [doc.go](../market/vwap/doc.go)          | Exact anchored price-volume means with positive-weight readiness and transactional reset.                                                   |
| `cvd`           | [CVD.md](CVD.md)                     | [doc.go](../market/cvd/doc.go)           | Exact preclassified signed deltas and reset prefixes, independent unknown volume and completeness, four explicit method labels; batch-only. |
| `volumeprofile` | [VOLUMEPROFILE.md](VOLUMEPROFILE.md) | [doc.go](../market/volumeprofile/doc.go) | Exact fixed-grid executed-volume histogram, lowest-index POC and contiguous left-tie value area; batch-only.                                |
| `orderbook` | [ORDERBOOK.md](ORDERBOOK.md) | [doc.go](../market/orderbook/doc.go) | Full validated immutable L1/L2 sides, exact best-price metrics and prefix imbalance; allocation-free rank access. |
| `impact` | [IMPACT.md](IMPACT.md) | [doc.go](../market/impact/doc.go) | Exact filled price cost and jointly observed horizon move/markout, explicit maturity and independently owned rows. |
| `sessionlevels` | [SESSIONLEVELS.md](SESSIONLEVELS.md) | [doc.go](../market/sessionlevels/doc.go) | Exact previous completed session high, low and final close over explicit partitions, with shared readiness.                                 |
| `candleshape` | [CANDLESHAPE.md](CANDLESHAPE.md) | [doc.go](../market/candleshape/doc.go) | Independently rounded closed OHLC body/shadow proportions, exact direction, separate presence and defined flags, row/column batches and detached results. |
| `fvg`           | [FVG.md](FVG.md)                     | [doc.go](../market/fvg/doc.go)           | Causal three-bar gap events, exact represented-width thresholds, original boundaries and confirmation indices; batch-only.                  |
| `doubleturn` | [DOUBLETURN.md](DOUBLETURN.md) | [doc.go](../market/doubleturn/doc.go) | Exact consecutive-pivot geometry, strict later neckline crossing and replayable masked close stream. |

## Evaluation: risk, realized performance and forecast quality (10)

Domain directory: [`evaluation/`](../evaluation/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `drawdown`      | [DRAWDOWN.md](DRAWDOWN.md)           | [doc.go](../evaluation/drawdown/doc.go)      | Correctly rounded sampled equity depth, exact maximum witness and first recovery; batch-only.                                               |
| `sharpe`        | [SHARPE.md](SHARPE.md)               | [doc.go](../evaluation/sharpe/doc.go)        | Exact-input excess-return ratio, explicit population/sample denominator and conditional independently rounded annualization; batch-only.    |
| `sortino`       | [SORTINO.md](SORTINO.md)             | [doc.go](../evaluation/sortino/doc.go)       | Exact target-relative full-count downside RMS ratio, independently rounded conditional annualization; batch-only.                           |
| `profitfactor`  | [PROFITFACTOR.md](PROFITFACTOR.md)   | [doc.go](../evaluation/profitfactor/doc.go)  | Exact closed-cycle net PnL aggregation, correctly rounded ratio and explicit undefined reasons; batch-only.                                 |
| `tailrisk` | [TAILRISK.md](TAILRISK.md) | [doc.go](../evaluation/tailrisk/doc.go) | Exact empirical VaR and rational ES with atomic boundary mass; rational confidence, full-report presets and definition-preserving projections. |
| `pairedloss` | [PAIREDLOSS.md](PAIREDLOSS.md) | [doc.go](../evaluation/pairedloss/doc.go) | Exact matched forecast losses and independent coverage; trace or bounded summary, disjoint fold Merge and PLL1. |
| `walkforward` | [WALKFORWARD.md](WALKFORWARD.md) | [doc.go](../evaluation/walkforward/doc.go) | Causal train/calibration/test admission, predetermined risk purge, embargo, independent masks and label maturity. |
| `forecastscore` | [FORECASTSCORE.md](FORECASTSCORE.md) | [doc.go](../evaluation/forecastscore/doc.go) | Exact paired binary Brier and Gain, original-index coverage, represented-value reliability bins and ECE. |
| `firstpassage` | [FIRSTPASSAGE.md](FIRSTPASSAGE.md) | [doc.go](../evaluation/firstpassage/doc.go) | First confirmed competing event, exact signed lattice, explicit uncertainty and proof availability. |
| `competingrisk` | [COMPETINGRISK.md](COMPETINGRISK.md) | [doc.go](../evaluation/competingrisk/doc.go) | Grouped Aalen–Johansen, compensated CIFs, explicit observed support and uncertainty boundaries. |

## Continuous numerical optimization (1)

Domain directory: [`optim/`](../optim/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `lbfgs` | [LBFGS.md](LBFGS.md) | [doc.go](../optim/lbfgs/doc.go) | Smooth unconstrained minimization with bounded curvature history, strong Wolfe search and explicit stationarity/budget laws. |

## Execution: deterministic feasibility and witnesses (1)

Domain directory: [`execution/`](../execution/README.md).

| Package | Guide | Source charter | Objective |
| --- | --- | --- | --- |
| `sweep` | [SWEEP.md](SWEEP.md) | [doc.go](../execution/sweep/doc.go) | Exact full-side modeled consumption with independent participation, inclusive price and buy budget; original-rank witness, rational prices and explicit remaining quantity. |

