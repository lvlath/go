<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  File: docs/TUTORIAL.md
  Package reference: divergence, conformal, rv, lbfgs, impact, firstpassage, competingrisk, tailrisk, sweep, orderbook, forecastscore, walkforward, asof, pairedloss, cusum, candleshape, doubleturn, pivots, fvg, cvd, volumeprofile, keltner, bbands, profitfactor, sortino, sharpe, drawdown, sessionlevels, vwap, donchian, atr, ema, matrix, stats, ols, ridge, series, pacf, tfsax, rsi, macd, mfi, obv, ad, montecarlo, gbm, jumpdiffusion, gjrgarch, arima, lstm and the wider lvlath package family
  Contract status: learning guide; package doc.go and source define the public API.
  Scope: graph, matrix, factorization, statistical and temporal workflows, including causal chronological admission, bitemporal evidence and exact paired forecast evaluation and PLL1 replay, correctly rounded two-sided CUSUM mean-shift alarms and atomic continuation, exact closed OHLC morphology, confirmed double-turn neckline events and strict pivot windows, causal three-bar FVG events, composed Keltner bands with joint readiness, current-inclusive exact Bollinger Bands and independent ratios, exact closed-cycle Profit Factor, sampled equity drawdown and recovery, exact excess-return Sharpe and target-relative Sortino with conditional annualization, previous completed session levels, exact anchored VWAP, causal Donchian ranges, exact affine EMA, causal MACD, rolling MFI, cumulative OBV, Chaikin A/D, reproducible parallel Monte Carlo, exact-in-distribution GBM, experimental Merton jump diffusion, GJR-GARCH causal volatility with constrained Gaussian QMLE, and fixed-order conditional Gaussian ARIMA with anchored forecasts, and frozen IFGO LSTM recurrent inference, and finite-window Durbin-Levinson PACF estimation, and the TFSAX research-only DTW-versus-SAX retrieval gate.
  lvlath - Repository Tutorial

  Purpose:
    This tutorial is the first educational entry point for lvlath. It introduces
    fundamental graph, matrix, stable-statistics, causal time-series, and symbolic SAX ideas; explains how lvlath
    maps mathematical algorithms into deterministic Go packages, and helps readers move from basic
    graph and series concepts to package-specific documentation. It does not duplicate every
    package specification; instead it teaches the mental model, core entities,
    options, result surfaces, and engineering discipline needed before reading
    docs/{PACKAGE}.md and {package}/doc.go files.

  License:
    lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->

# lvlath Tutorial

> **hard math on an easy level**

Welcome to **lvlath**, a pure-Go toolkit for reproducible mathematical computation: graph optimization, dense algebra, temporal features and alignment, fitted models, econometrics, stochastic paths, indicators, market data and risk. This tutorial teaches representations, result laws and composition; the owning package guide contains the full mathematical contract.

## Table of Contents

**Getting started**

- [1. Introduction](#tutorial-introduction)
- [2. Documentation Map](#tutorial-documentation-map)
- [3. Installation](#tutorial-installation)
- [4. Mental Model: How lvlath Is Built](#tutorial-mental-model-how-lvlath-is-built)

**Graph**

- [5. Graph Foundations](#tutorial-graph-foundations)
- [6. First Rich Graph: Build, Inspect, Traverse](#tutorial-first-rich-graph-build-inspect-traverse)
- [7. Graph Algorithms on the Same Topology](#tutorial-graph-algorithms-on-the-same-topology)
- [8. Graph-to-Matrix Example: Incident Routing, Closure, and Spectral-Ready Data](#tutorial-graph-to-matrix-example-incident-routing-closure-and-spectral-ready-data)

**Numeric**

- [9. Matrix Foundations](#tutorial-matrix-foundations)
- [10. Stats Foundations: Stable Moments and Fitted Scaling](#tutorial-stats-foundations-stable-moments-and-fitted-scaling)
  - [Discrete distribution shift: information](#information-foundations)

**Time, features and alignment**

- [11. Series Foundations: Exact Grids and Causal Features](#tutorial-series-foundations-exact-grids-and-causal-features)
  - [Causal evidence before a grid transform: ASOF](#tutorial-asof-decision-clock)
- [12. ACF Foundations: Fixed-Window Serial Dependence and Estimator Conventions](#tutorial-acf-foundations-fixed-window-serial-dependence-and-estimator-conventions)
- [13. PACF Foundations: Partial Dependence and Prediction Variance](#tutorial-pacf-foundations-partial-dependence-and-prediction-variance)
- [14. PAA Foundations: Fractional Dimensionality Reduction](#tutorial-paa-foundations-fractional-dimensionality-reduction)
- [15. SAX Foundations: Symbolic Words and Euclidean Screening](#tutorial-sax-foundations-symbolic-words-and-euclidean-screening)
- [16. DTW Foundations: Alignment, Bounds and Exact Retrieval](#dtw-foundations)
- [17. TFSAX Research Gate: Exact DTW Truth, SAX Ranking and Reproducible Evidence](#tutorial-tfsax-research-gate-exact-dtw-truth-sax-ranking-and-reproducible-evidence)
- [18. Pivots Foundations: Strict Extrema and Confirmation Time](#pivots-foundations)
- [19. CUSUM Foundations: Frozen Baselines, Matured Losses and Transactional Replay](#cusum-foundations)

**Fitted models and recurrent inference**

- [20. OLS Foundations: Stable QR Regression and Frozen Prediction](#tutorial-ols-foundations-stable-qr-regression-and-frozen-prediction)
- [21. Ridge Foundations: Correlated Factors, Wide Matrices and Numerical Preconditioning](#tutorial-ridge-foundations-correlated-factors-wide-matrices-and-numerical-preconditioning)
- [22. PCA Foundations: Certified Covariance Factors and Frozen Inference](#tutorial-pca-foundations-certified-covariance-factors-and-frozen-inference)
- [23. LSTM Foundations: Frozen IFGO Inference and Masked Streaming](#tutorial-lstm-foundations-frozen-ifgo-inference-and-masked-streaming)

**Stochastic computation and resampling**

- [24. RNG Foundations: Version-Pinned Stochastic Streams](#tutorial-rng-foundations-version-pinned-stochastic-streams)
- [25. Bootstrap Foundations: Reproducible Dependent-Data Index Ensembles](#tutorial-bootstrap-foundations-reproducible-dependent-data-index-ensembles)
- [26. Monte Carlo Foundations: Path-Indexed Simulation, Ordered Reduction and Bounded Parallelism](#tutorial-monte-carlo-foundations-path-indexed-simulation-ordered-reduction-and-bounded-parallelism)
- [27. GBM Foundations: Exact Lognormal Paths and Explicit Time Units](#tutorial-gbm-foundations-exact-lognormal-paths-and-explicit-time-units)
- [28. Jump Diffusion Foundations: Discrete Jumps, Compensated Drift and Replay](#tutorial-jump-diffusion-foundations-discrete-jumps-compensated-drift-and-replay)

**Hidden regimes and econometrics**

- [29. HMM Foundations: Causal Hidden-State Filtering and Independent-Sequence Learning](#tutorial-hmm-foundations-causal-hidden-state-filtering-and-independent-sequence-learning)
- [30. ARIMA Foundations: Conditional Likelihood, Differencing and Anchored Forecasts](#tutorial-arima-foundations-conditional-likelihood-differencing-and-anchored-forecasts)
- [31. GJR-GARCH Foundations: Causal Leverage, Variance Forecasts and Auditable QMLE](#tutorial-gjr-garch-foundations-causal-leverage-variance-forecasts-and-auditable-qmle)

**Trend, momentum, range and candle volume**

- [32. EMA Foundations: Exact Levels, Readiness, and Replay](#tutorial-ema-foundations-exact-levels-readiness-and-replay)
- [33. RSI Foundations: Causal Wilder Momentum and Recoverable Streaming](#tutorial-rsi-foundations-causal-wilder-momentum-and-recoverable-streaming)
- [34. MACD Foundations: SMA-Seeded EMA, Signed Momentum and Checkpoint Replay](#tutorial-macd-foundations-sma-seeded-ema-signed-momentum-and-checkpoint-replay)
- [35. ATR Foundations: Exact Ranges and Replay](#tutorial-atr-foundations-exact-ranges-and-replay)
- [36. BBands Foundations: Exact Dispersion and Independent Masks](#tutorial-bbands-foundations-exact-dispersion-and-independent-masks)
- [37. Keltner Foundations: Composed Volatility and Joint Readiness](#tutorial-keltner-foundations-composed-volatility-and-joint-readiness)
- [38. Donchian Foundations: Observed Ranges and Information Sets](#tutorial-donchian-foundations-observed-ranges-and-information-sets)
- [39. MFI Foundations: Volume-Weighted Typical Price, Compensated Windows and Recoverable Streams](#tutorial-mfi-foundations-volume-weighted-typical-price-compensated-windows-and-recoverable-streams)
- [40. OBV Foundations: Cumulative Signed Volume and Checkpointed Streams](#tutorial-obv-foundations-cumulative-signed-volume-and-checkpointed-streams)
- [41. AD Foundations: Close-Location Volume and Deterministic Replay](#tutorial-ad-foundations-close-location-volume-and-deterministic-replay)

**Market structure and execution evidence**

- [42. VWAP Foundations: Exact Weights, Explicit Anchors, and Replay](#tutorial-vwap-foundations-exact-weights-explicit-anchors-and-replay)
- [43. CVD Foundations: Classified Flow and Completeness](#tutorial-cvd-foundations-classified-flow-and-completeness)
- [44. VolumeProfile Foundations: Exact Executed Volume and Value Area](#tutorial-volumeprofile-foundations-exact-executed-volume-and-value-area)
  - [Displayed order book admission and depth features](#orderbook-snapshot-workflow)
  - [Static execution feasibility from a displayed book](#sweep-visible-depth-workflow)
  - [Confirmed execution price attribution and markout](#impact-confirmed-execution-workflow)
- [45. SessionLevels Foundations: Previous Completed Session Levels](#tutorial-sessionlevels-foundations-previous-completed-session-levels)
- [46. FVG Foundations: Causal Events and Exact Width](#tutorial-fvg-foundations-causal-events-and-exact-width)
- [47. DoubleTurn Foundations: Geometry, Crossing and Replay](#doubleturn-foundations)
- [48. CandleShape Foundations: Closed OHLC Morphology and Causal Cohorts](#candleshape-foundations)

**Evaluation: risk, realized performance and forecast quality**

- [49. Drawdown Foundations: Sampled Equity Risk and Recovery](#tutorial-drawdown-foundations-sampled-equity-risk-and-recovery)
- [50. Sharpe Foundations: Excess Returns and Annualization](#tutorial-sharpe-foundations-excess-returns-and-annualization)
- [51. Sortino Foundations: Target-Relative Downside Risk](#tutorial-sortino-foundations-target-relative-downside-risk)
- [52. Profit Factor Foundations: Exact Realized Trade Performance](#tutorial-profit-factor-foundations-exact-realized-trade-performance)
- [53. PairedLoss Foundations: Matched Targets, Exact Gain and Replay](#pairedloss-foundations)
- [54. WalkForward Foundations: Causal Admission, Purge and Label Maturity](#walkforward-foundations)
- [55. ForecastScore Foundations: Paired Binary Probabilities and Reliability](#forecastscore-foundations)
- [56. FirstPassage Foundations: Sampled Competing Events and Causal Evidence](#firstpassage-foundations)

**Engineering and recipes**

- [57. Algorithm Selection Guide](#tutorial-algorithm-selection-guide)
- [58. Professional Best Practices](#tutorial-professional-best-practices)
- [59. Where To Go Next](#tutorial-where-to-go-next)

**Continuous numerical optimization**

- [60. LBFGS Foundations: Fixed Objectives, Strong Wolfe and Stationary Parameters](#lbfgs-foundations)

**Binary probability modeling**

- [61. Logistic Foundations: Regularized Binary Probabilities and Matured Holdout](#logistic-foundations)
- [62. GBDT Foundations: Train-only Quantiles and Frozen Binary Trees](#gbdt-foundations)
- [63. Isotonic Foundations: Exact Weighted Calibration of Frozen Scores](#isotonic-foundations)
- [64. CompetingRisk Foundations: Cohort Incidence and Right Censoring](#competingrisk-foundations)
- [65. TailRisk Foundations: Exact Empirical VaR and ES](#tailrisk-foundations)

**Observed econometrics**

- [66. RV Foundations: Exact Observed Variation and Causal Readiness](#rv-foundations)
- [67. Kalman Foundations: Causal State Estimation and Missing Observations](#kalman-foundations)

**Regression uncertainty**

- [68. Conformal Foundations: Exact Ranks and Outward Regression Intervals](#conformal-foundations)
- [69. Divergence Foundations: Confirmed Extrema and Actual Availability](#divergence-foundations)

---

<a id="tutorial-introduction"></a>

## 1. Introduction

### What is lvlath?

`lvlath` is a deterministic Go library for graph algorithms, dense graph algebra, routing, network optimization, time-series alignment, tour planning, and reproducible algorithm fixtures.

It is built around a simple engineering idea:

> Algorithms should publish results you can explain, test, reproduce, and safely compose.

The library has 73 packages grouped into eleven directions. The [documentation index](README.md) enumerates each once; the composition diagrams below show how their data can interact. The following table identifies result artifacts rather than treating the library as one common numerical kernel.

```text
Mathematical object        Package surface             Contract idea
────────────────────────────────────────────────────────────────────────────
G = (V,E)                  *core.Graph                 deterministic topology
hop layers                 *bfs.Result                 depth / parent / visited
DFS forest                 *dfs.Result                 finish order, not discovery
weighted SSSP              *dijkstra.Result            all known distances / optional predecessor
weighted target            *dijkstra.PathResult        finite cost / +Inf / original EdgeIDs
full-vertex backbone       *mst.Result                 strict MST or explicit MSF
terminal-only network      *mst.SteinerResult          original EdgeIDs, KMB approximation
cover edges of one tree    *mst.WalkResult             repeated passage IDs, closed/fixed endpoints
flow network               residual *core.Graph        capacity state after flow
dense operator             *matrix.Dense               row-major numeric artifact
warping alignment          *dtw.Result                 distance, reachability, path
causal sample transform    *series.TransformResult     detached Values + Valid mask
timestamp-grid inspection  *series.ValidationResult    exact cadence / missing slots
causal available evidence  *asof.JoinResult             original index / status / exact event age
dependent index ensembles  *bootstrap.Result           detached complete rows / RNG replay revision
versioned stochastic path  rng.RNG                     mutable PCG-DXSM draw stream, owned by one goroutine
independent path ensemble  *montecarlo.Result          ordered means/variance/SE, optional exact quantiles and detached samples
GBM lognormal path         *gbm.Result                 complete exact-distribution endpoints / valid prefix on error
Merton jump-diffusion path *jumpdiffusion.Result       compensated compound-Poisson endpoints / valid prefix
GJR-GARCH fit candidate    *gjrgarch.FitResult         immutable Model / accepted diagnostics / explicit nonconvergence
observed return variation  *rv.VariationResult         original grid / Count / Gap-Warmup-Ready / exact independent rounding
linear conditional state   *kalman.Result              immutable prior/posterior / masked innovations / Joseph covariance
ARIMA forecast levels      *arima.ForecastResult       anchored mean / marginal innovation variance / horizon
frozen LSTM features       *lstm.Result                optional zero-padded Sequence / detached Hidden+Cell / ModelID
sample autocorrelation     *acf.Result                 fixed-window lag coefficients / pair counts
sample partial ACF         *pacf.Result                lag reflection coefficients / order-wise V_m
exact affine level         *ema.Result                 original-index Values / Valid; exact seed and rounded recurrence
exact candle range         *atr.Result                 always-present TR / independently ready ATR / Valid
observed rolling range     *donchian.Result            Upper / Middle / Lower / shared Valid; explicit current-bar policy
rolling dispersion         *bbands.Result              Middle / Upper / Lower / PercentB / Bandwidth / three masks
composed volatility        *keltner.Result             Middle / Upper / Lower / joint EMA and ATR Valid
exact anchored price mean  *vwap.Result                Values / Valid; explicit resets and positive-weight readiness
prior completed session    *sessionlevels.Result       PreviousHigh / PreviousLow / PreviousClose / shared Valid
sampled equity risk        *drawdown.Result            Depth / Maximum / exact peak, trough and first recovery
excess-return performance  *sharpe.Result              Value / Annualized / independent flags / Reason / Count
target-relative downside   *sortino.Result             Value / Annualized / independent flags / Reason / Count
closed-cycle profit factor *profitfactor.Result        Value / Valid / Reason / exact decimal sums / Wins / Losses / Flat
empirical signed-loss tail tailrisk.Result             Rank / VaR / mass witnesses / exact ES / Defined
fixed-grid traded volume   *volumeprofile.Result       BinVolumes / TotalVolume / POC / VAL / VAH / Valid / Reason
displayed L1/L2 book       *orderbook.SnapshotResult   Counts / Bid / Ask / exact detached Metrics
static visible-depth sweep *sweep.Result               Parts / exact Notional / rational VWAP and CostFromBest / Remaining / Stop
confirmed execution cost   *impact.Result              CostAll / CostMatched / MoveMatched / MarkoutMatched / lot coverage
classified-volume flow     *cvd.Result                 Delta / Cumulative / UnknownVolume / Valid / Complete / Method
confirmed price-gap events []fvg.Gap / *fvg.Result     original boundaries / ConfirmedAt / optional BarCount and Options
confirmed strict extrema   *pivots.Result              sparse Index / KnownAt ledger
confirmed double turns     *doubleturn.Result          Candidate / GeometryKnownAt / BreakAt / BreakClose
closed OHLC morphology     *candleshape.Result         aligned Shapes / Body, Upper, Lower / exact Direction / Valid, Defined
mean-shift alarms          *cusum.Result               absolute sparse Events / complete v1 Final state
paired forecast evaluation pairedloss.Result           exact-pair Summary / original-index RowDelta and Paired
chronological admission    walkforward.Result          original-index Role / Reason / CanIssue / CanScore
binary probability audit   forecastscore.Result        common Included / Brier, Gain, independent bins and ECE
sampled competing events   firstpassage.Result         Outcome / At / KnownAt / binary label validity
competing-risk cohorts     competingrisk.CurveResult   Survival / FirstCIF / SecondCIF / risk counts
Wilder RSI factor          *rsi.Result                 aligned oscillator / Valid mask
MACD trend difference      *macd.Result                aligned Line / Signal / Histogram masks
MFI volume-weighted flow   *mfi.Result                 aligned Values / Valid with compensated rolling window
OBV cumulative flow        *obv.Result                 aligned valid Values / Valid with compensated cumulative sum
AD close-location flow     *ad.Result                  aligned, all-valid Values / Valid from bar zero
streaming statistics       *stats.Summary              exact-binary-input mean / scaled variance
train-only scaling         *stats.ScaleFitResult       detached fit metadata / immutable model
full-rank regression       *ols.FitResult              physical beta / intercept / rank / SSE / QR condition
L2 regularized regression  *ridge.FitResult            physical beta / SSE / penalty / objective
regression uncertainty     *conformal.FitResult        immutable radius / exact rank / explicit unavailable state
calibrated intervals       *conformal.IntervalResult   original-order closed bounds / availability
confirmed extrema          *divergence.MatchResult   detached pairs / witnesses / unmatched prices
smooth minimization        *lbfgs.Result               detached point / gradient / stationarity / budgets
fitted PCA subspace        *pca.FitResult              verified covariance rank / loadings / reconstruction
causal regime              *hmm.FilterResult           current log posterior / optional causal history
retrospective regime       *hmm.SmoothResult           future-conditioned posterior
joint regime trajectory    *hmm.DecodeResult           optimal path / joint log probability
fractional PAA             *paa.Result                 detached means / exact rational segments
SAX symbolic word          *sax.Result                 detached symbols / policy identity / optional PAA
closed tour                *tsp.Result                 cost, exactness, timeout, ratio
```

### Why lvlath?

Because real algorithm work fails at the edges, not in the textbook recurrence.

A shortest-path formula is easy. A reliable Go package must also answer:

* Is traversal order stable enough for CI and golden tests?
* Is this graph really directed, weighted, loop-enabled, or multi-edge capable?
* Is a missing target different from a known but unreachable target?
* Is a zero edge a real zero-cost edge or an absent edge?
* In which numeric domain is `+Inf` being used: graph storage, runtime policy, dense representation, or algorithm result?
* Is a disconnected MST request an error or an explicit forest request?
* Am I connecting every vertex (MST), only required terminals (graph Steiner), or covering every edge of an existing tree (SteinerWalk)?
* Is this cost a unique installed-network total or the distance of a route with repeated traversals?
* Is a DTW path recoverable under the selected memory mode?
* Is a TSP result exact, approximate, locally improved, or merely a timed-out incumbent?
* Does the returned result own its data, or does it alias the input?
* Does a time-series zero mean a computed value or an invalid warmup cell?
* Are timestamp gaps merely recorded, or has the application really resampled its data?
* Can a variance be computed without cancellation or premature overflow?
* Are inference features normalized with fixed training parameters, or was the model accidentally refitted?
* Did a live hidden-state decision accidentally use future-conditioned smoothing instead of filtering?
* Were independent HMM training sequences illegally concatenated into fabricated transitions?
* Did an EMA pipeline treat an invalid warmup zero as a measured level, or discard exact unfinished seed state during failover?
* Did a previous-range comparison accidentally include the current high, or normalize by a scale that already includes the same shock?
* Did a BBands consumer subtract rounded bands, clamp PercentB, or infer width readiness from a rounded mean?
* Did a Keltner consumer leak a ready EMA into masked rows, reconstruct a rounded-away width, or use today's band before today's close?
* Did a VWAP consumer assume a first anchor, lose a small product through cancellation, reset on a rejected row, or mistake Count for the persisted source cursor?
* Did a prior-session feature use a developing current-session extreme, mark an incomplete predecessor complete, or confuse a trading session with a UTC day?
* Did a risk report feed raw balances containing cashflows, pick a rounded argmax instead of the exact drawdown witness, or use final recovery at an earlier decision time?
* Did a performance report interpret undefined Sharpe as numeric zero, subtract funding prematurely, or annualize a rounded ratio under an inferred calendar?
* Did a downside report divide by only shortfall observations, silently assume a zero target, treat `zero_downside` as a measured score, or use unavailable inflation releases?
* Did a market-data loader drop a legitimate zero-volume candle and change the MFI rolling window?
* Did an FVG archive backdate the event to the first bar, discard earlier events after a crossing, or use a rounded width as an exact filter?
* Did a double-turn consumer publish at the third pivot or geometry-confirmation bar, accept a neckline touch, discard a competing pivot, or restart from a truncated price tail?
* Did a morphology consumer confuse a masked bar, a present flat bar and a measured zero body, or erase a subnormal price move by looking at the rounded fraction?
* Did a CUSUM consumer round the numerator and recurrence prematurely, compact a masked slot, lose silent accumulators, or publish a provisional event from a rejected chunk?
* Did a forecast audit compare different eligible cohorts, subtract rounded MAEs, compact a mask or merge overlapping folds?
* Did an OBV calculation add the very first candle's volume, lose Neumaier correction, or reuse a mismatched feed cursor after Restore?
* Did an A/D calculation accidentally discard the first contribution, form 2*Close, divide by a flat spread, or authenticate a public Config digest?
* Was a public Snapshot configuration digest mistaken for state authentication?

`lvlath` treats those questions as the API, not as afterthoughts.

### What makes lvlath different?

1. **Contract-first packages**

   Each package defines its mathematical domain, result artifact, error law, determinism law, and non-goals. A function is not “just an implementation”; it is a public contract.

2. **Deterministic result surfaces**

   Stable graph order, deterministic tie-breaks, strict improvement laws, fixed DP traversal, deterministic matching/local-search policy, and detached result artifacts make outputs reproducible.

3. **Explicit modeling instead of hidden fallback**

   `mst` does not silently turn strict MST into a forest. `tsp` does not silently replace Blossom matching with Greedy matching. `dtw` does not pretend rolling-row memory can reconstruct a path.

4. **Numeric domains are explicit**

   `core.Graph` edge weights are finite. Individual algorithms may impose stricter
   input subsets. `+Inf` may still be valid as an unbounded option, an unreachable
   result, or a dense absence sentinel. Arithmetic overflow is a separate error and
   must not be silently converted into another domain state.

5. **Graph, matrix, and time-series workflows compose**

   `core` owns topology. `matrix` turns topology into dense artifacts. `series` validates ordered observations and produces causal masks without depending on those packages. `stats` provides stable scalar reductions and immutable fitted feature scaling on matrix inputs; it does not fill gaps or refit during inference. `dijkstra`, `mst`, `flow`, `tsp`, and `dtw` solve different mathematical questions without collapsing their result meanings.

---

<a id="tutorial-documentation-map"></a>

## 2. Documentation Map

Start with the [complete guide index](README.md), then the owning `doc.go`, per-symbol GoDoc, and [composite examples](../examples/README.md). The eleven [domain families](PACKAGE_LAYOUT.md) below classify mathematical objectives; import each package under its current family directory. Each family has one learning route:

- **Topology, paths, capacity and discrete optimization (`graph/` target):** [core](CORE.md), [builder](../builder/doc.go), [gridgraph](GRID_GRAPH.md), [bfs](BFS.md), [dfs](DFS.md), [dijkstra](DIJKSTRA.md), [mst](MST.md), [flow](FLOW.md), [match](MATCH.md), [tsp](TSP.md).
- **Dense algebra and numerical statistics (`numeric/` target):** [matrix](MATRICES.md), [stats](STATS.md), [information](INFORMATION.md).
- **Time, features and alignment (`timeseries/`):** [series](SERIES.md), [asof](ASOF.md), [acf](ACF.md), [pacf](PACF.md), [paa](PAA.md), [sax](SAX.md), [dtw](DTW.md), [tfsax](TFSAX.md), [pivots](PIVOTS.md), [cusum](CUSUM.md).
- **Fitted models and recurrent inference (`ml/` target):** [ols](OLS.md), [ridge](RIDGE.md), [logistic](LOGISTIC.md), [gbdt](GBDT.md), [isotonic](ISOTONIC.md), [conformal](CONFORMAL.md), [pca](PCA.md), [lstm](LSTM.md).
- **Stochastic computation and resampling (`stochastic/` target):** [rng](RNG.md), [bootstrap](BOOTSTRAP.md), [montecarlo](MONTECARLO.md), [gbm](GBM.md), [jumpdiffusion](JUMPDIFFUSION.md).
- **Hidden regimes and econometrics (`econometrics/` target):** [hmm](HMM.md), [arima](ARIMA.md), [gjrgarch](GJRGARCH.md), [rv](RV.md), [kalman](KALMAN.md).
- **Trend, momentum, range and candle volume (`indicators/` target):** [ema](EMA.md), [rsi](RSI.md), [macd](MACD.md), [atr](ATR.md), [bbands](BBANDS.md), [keltner](KELTNER.md), [donchian](DONCHIAN.md), [mfi](MFI.md), [obv](OBV.md), [ad](AD.md), [divergence](DIVERGENCE.md).
- **Market structure and execution evidence (`market/` target):** [vwap](VWAP.md), [cvd](CVD.md), [volumeprofile](VOLUMEPROFILE.md), [orderbook](ORDERBOOK.md), [impact](IMPACT.md), [sessionlevels](SESSIONLEVELS.md), [fvg](FVG.md), [doubleturn](DOUBLETURN.md), [candleshape](CANDLESHAPE.md).
- **Evaluation: risk, realized performance and forecast quality (`evaluation/` target):** [drawdown](DRAWDOWN.md), [sharpe](SHARPE.md), [sortino](SORTINO.md), [profitfactor](PROFITFACTOR.md), [tailrisk](TAILRISK.md), [pairedloss](PAIREDLOSS.md), [walkforward](WALKFORWARD.md), [forecastscore](FORECASTSCORE.md), [firstpassage](FIRSTPASSAGE.md), [competingrisk](COMPETINGRISK.md).
- **Continuous numerical optimization (`optim/`):** [lbfgs](LBFGS.md) — fixed smooth objective, explicit plan and computed stationarity.
- **Execution feasibility and witnesses (`execution/`):** [sweep](SWEEP.md) — one admitted snapshot, explicit request, independently rounded capacity and exact price-lot witness.

The exact-search guide [DTW_SEARCH.md](DTW_SEARCH.md) extends DTW. The [UES](lvlath_UES.md) specifies engineering discipline; the [FAQ](FAQ_%26_TIPS.md) diagnoses failures.

---

<a id="tutorial-installation"></a>

## 3. Installation

```bash
go get github.com/lvlath/go@latest
```

Requires Go 1.23.4 or newer. Pure Go. No cgo. No external runtime dependencies.

---

<a id="tutorial-mental-model-how-lvlath-is-built"></a>

## 4. Mental Model: How lvlath Is Built

Seven composition views cover all 73 packages. Read the [canonical maps](PACKAGE_COMPOSITION.md), [package index](README.md) and [physical layout](PACKAGE_LAYOUT.md). Import each package from its actual family directory. Choose the mathematical objective before choosing a package; the same package can appear in several workflows without becoming several implementations.

**Reading the maps:** arrows denote data/artifact flow, not Go import direction. `══►` (including double-line joins ending in `►`) marks a selected verified implementation composition; `──►` and single-line branches denote admitted artifact flow, optional caller preparation, or alternative inputs. Boxes and brackets identify named packages or explicit caller stages. Repeated names mark the same package in different roles, not duplicate implementations. These are not an exhaustive Go import DAG. Independent branches need not all be executed. The owning package charter defines input admission, output law and error semantics.

### Graph + Numeric: topology and optimization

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

### Time series: observations to representation and retrieval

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

`series` is optional caller-side preparation, not a mandatory importer or resampler. ACF and PACF independently analyze complete fixed windows; neither provides an automatically causal feature stream. ACF/PACF can inform caller-selected ARIMA order. SAX invokes fractional PAA internally; do not double-compress a raw sequence by passing the segment means as though they were the original samples. Euclidean MINDIST is not a certified DTW pruning bound. `tfsax` audits exact-DTW truth versus SAX ranking; it is not an admitted new encoder. A heuristic shortlist must not be described as an exact global nearest-neighbor result.

### Numeric + Machine Learning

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

#### General numerical search on frozen model coordinates

A caller may instead construct a differentiable loss and its complete gradient in the frozen feature/parameter basis, then invoke `lbfgs.Minimize`. Its result is a stationary parameter vector, not a trained model or a prediction interface. Feed that vector to a caller-owned physical model or prediction function, then score only independent eligible outcomes. See the [LBFGS chapter](#lbfgs-foundations) and the [shared Ridge comparison](../examples/optimizer_regression.go).

### Stochastic + Econometrics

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

### Indicators + Market: measured levels and execution evidence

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

<a id="orderbook-snapshot-workflow"></a>

### OrderBook: admit a synchronized snapshot before deriving depth features

A displayed quote is a different evidence class from an execution record or an OHLC bar. On one caller-certified grid and observation cut, pass complete best-to-worst bid/ask slices to `orderbook.Analyze(ctx, bids, asks, K)`. Use `AnalyzeL1(ctx, bid, ask)` only for an actual available quote pair. No L2 feature may be synthesized from L1 or candles.

For the small book bids `(100,8),(99,2)` and asks `(102,2),(104,18)`, K=1 gives I=3/5 and K=2 gives I=-1/3. Both produce spread 2, Mid=101 and WeightedMid=508/5. The two means use only best prices and best lots; only the imbalance uses K-prefix totals. A sign change is a feature-definition difference, not evidence that one estimate predicts execution.

Store Method, K, grid revision, event and available-at times, source identity and readiness with each accepted feature. Retain every rejected or missing scheduled observation in the denominator. Compare L1 and L2 on the common admitted cohort; a valid zero imbalance is not missing. Full validation catches malformed tails even at K=1. `Counts()` and `Bid`/`Ask` read all retained ranks without allocating rational metrics; the consumer owns its own arbitrary-depth quantity and notional bounds.

Run the [six executable scenarios](../market/orderbook/example_test.go), including depth reversal, visible-band audit, quarantine and L1 coverage: `go test ./market/orderbook -run '^Example' -count=1`. Read [ORDERBOOK.md](ORDERBOOK.md) for the complete API, rational range proof and ownership/cancellation rules. WeightedMid is static, not Stoikov's learned Markov micro-price; no admitted book guarantees a fill.

<a id="sweep-visible-depth-workflow"></a>

### Sweep: audit a cash envelope without assuming a fill

The immutable `orderbook.SnapshotResult` is the producer. `execution/sweep` is the consumer and imports `market/orderbook` directly. Choose the instrument grid before admission: for XRP at 0.0001 USDT/XRP per tick and 0.1 XRP per lot, one tick-lot is 0.00001 USDT. A 100 USDT gross budget is 10,000,000 tick-lots; reserve any fee allowance in the caller before computing.

For asks `(101,3),(103,5)`, `K=1` and an admitted bid at tick 100, use `sweep.ComputeBuyBudget(ctx, snapshot, 6, sweep.FullBPS, 508)` (imports and snapshot preparation in the [complete runnable program](SWEEP.md#a-complete-budget-audit)). The first part consumes three lots at 101; the second consumes one at 103. Exact nominal is 406, VWAP=203/2 ticks, CostFromBest=1/2 tick, Remaining=2, Checked=2 and Stop=BudgetLimit. The unspent 102 tick-lots cannot buy the next lot at 103. The algorithm uses all ranks, not K.

Set `ParticipationBPS` explicitly. At 100 bps, displayed quantities 99 and 199 yield independent capacities 0 and 1; do not floor their combined sum. Price gates precede affordability even on the zero-capacity rank. A budget exactly spent at the end of the last available rank is EndOfBook if quantity remains, not BudgetLimit.

After checking the error, keep three distinct concepts: a nil result (failure), a non-nil zero-taken success (Notional=0, nil prices/Parts), and a positive-taken result that may still have Remaining>0. `IsNil` tests pointer identity; it does not assert readiness or completion. Inspect Stop and Remaining, then use Part(i).Rank to join the positive witness to original snapshot ranks. Exact rational comparison is preferable to float conversion for a review gate.

The [five package scenarios](../execution/sweep/example_test.go) demonstrate an external fee reserve, a hard sale floor with open inventory, coarse/fine quantity grids, exhausted visible depth and independent policy replay. Run `go test ./execution/sweep -run '^Example' -count=1 -v`. All are engineered, reproducible observations; none constitutes a venue confirmation. Retain the snapshot/grid/request identity, prior consumed capacity and actual fill ledger outside the package. The [book execution audit](../examples/book_execution.go) compares this modeled witness with a separate engineered confirmation ledger.

<a id="impact-confirmed-execution-workflow"></a>

### Impact: attribute confirmed execution prices at a causal horizon

One intent fixes its side, requested lots and the reference quote known by DecisionNS. The adapter supplies unique confirmed fills in Sequence order and chooses marks using event **and** availability clocks at `DueNS = EventNS + HorizonNS`. Sort separate due queries for `asof.Join`, then restore original fill indices. Never sort the confirmation ledger by execution time. Confirmation can arrive after Due; a horizon quote cannot.

For a Buy of six lots at decision midpoint 100, use fills 101×2, 99×1, 102×1 and 104×1. The first two have horizon midpoints 103 and 98; the third is Missing and the fourth Pending. `impact.Measure(ctx, order, fills, opts)` yields FilledLots=5, RemainingLots=1, MatchedLots=3, MissingLots=1 and PendingLots=1. CostAll=7/5, CostMatched=1/3, MoveMatched=4/3 and MarkoutMatched=1, in ticks per lot. The matched identity is exact; replacing 1/3 with 7/5 breaks it. Use `MeasureExact` for a zero-age policy, or `MeasureAt` to replace only the cut on an already prepared ledger. Neither performs a historical join.

Retain both the all-attempt population and matched/filled coverage. For 1s, 15s and 60s, build separate mark witnesses and call the canonical facade with the explicit age for each horizon. A nil average is undefined, not zero. Keep fees, unfilled opportunity cost and position accounting outside this report; observed price movement does not establish causal impact. `Result.At(i)` deep-copies each rational for audit export, and `IsNil` checks pointer identity only.

See [IMPACT.md](IMPACT.md), [Impact FAQ](FAQ_%26_TIPS.md#impact-faq) and the [five package examples](../market/impact/example_test.go). Execute `go run ./examples/verify.go -only book_execution -repeat -race` for the four-package synthetic pipeline and fixed-cut future-suffix check.

### Structural events + sequential change monitoring

```text
                          ╔═══════════════════════════════════════╗
                          ║          Indexed observations         ║
                          ║  original masks + actual availability ║
                          ╚═══════════════════════════════════════╝
                                               │
        ┌──────────────────┬───────────────────┼──────────────────┬──────────────────┐
        ▼                  ▼                   ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌─────────────────┐  ┌─────────────┐  ┌─────────────────┐
│  candleshape  │  │     pivots    │  │    doubleturn   │  │     fvg     │  │      cusum      │
│  closed OHLC  │  │ scalar window │  │  positive close │  │   H/L runs  │  │ frozen baseline │
│ Valid/Defined │  │    KnownAt    │  │     BreakAt     │  │ ConfirmedAt │  │   Index/Score   │
└───────────────┘  └───────────────┘  └─────────────────┘  └─────────────┘  └─────────────────┘
        │                  │                   │                  │                  │
        └──────────────────┴───────────────────┼──────────────────┴──────────────────┘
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

`divergence` consumes independent confirmed price/feature extrema with actual availability. Its only direct algorithm import is `timeseries/pivots`; RSI and ASOF are optional caller-side artifact flow. Split real gaps, never reuse a feature or compare across a missed same-kind price.

### Evaluation: realized outcomes and forecast quality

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
             ┌──────────────────────────┼────────────────────────┐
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

FirstPassage supplies a causal sampled label and prefix proof availability; the caller preserves uncertainty counts and converts the fixed inclusive risk end before WalkForward admission.

### Actual implementation versus application composition

Selected direct implementation relations (consumer → provider), not an exhaustive import list:

| Consumer | Provider | Meaning |
| --- | --- | --- |
| `mst` | `dijkstra` | KMB terminal shortest paths and path recovery. |
| `tsp` | `match` | Christofides perfect matching; not every solver. |
| `sax` | `paa` | Internal fractional aggregation of the transformed sequence. |
| `tfsax` | `sax`, `dtw` | Research ranking and exact alignment evidence. |
| `keltner` | `ema`, `atr` | Jointly ready mean/range channels. |
| `doubleturn` | `pivots` | Own nested causal extrema stream. |
| `divergence` | `pivots` | Confirmed extrema value type; caller supplies actual availability. |
| `montecarlo`, `bootstrap` | `rng` | Path-indexed streams / replicate streams. |
| `jumpdiffusion` | `gbm`, `rng` | Shared time-grid/RNG contracts; intensity zero delegates to GBM. |

Cross-family imports are legitimate; family directories are navigation namespaces, not dependency layers. Generate the complete import DAG from source on the target checkout. Other arrows describe admitted artifact routes. Keep source time, revision, units, masks, event/target availability, error status and ownership with every boundary. No directory grouping changes a mathematical contract.

<a id="previous-range-example"></a>

### Compare a close with the previous range

At the fourth close the last three *completed, preceding* highs are 10, 11 and 12. Comparing 13 against their upper bound detects a breakout. Including the fourth high in the bound would answer a different question. Keep the input index of every result, including warm-up rows.

```go
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/lvlath/go/indicators/donchian"
)

func main() {
	high := []float64{10, 11, 12, 13}
	low := []float64{8, 9, 10, 11}
	closePrice := []float64{9, 10, 11, 13}
	rangeBefore, err := donchian.ComputeExcludeCurrent(context.Background(), high, low, 3)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	i := len(closePrice) - 1
	fmt.Println(rangeBefore.Valid[i], rangeBefore.Upper[i], closePrice[i] > rangeBefore.Upper[i])
}
```

Expected output is `true 12 true`. A forecast made after this close can use the comparison. Its next-close outcome enters the evaluation only after that next close becomes available. Session, instrument, observation time and availability time belong to the caller's dataset.

Think of `lvlath` as a contract stack.

### Repository laws

1. **Topology is modeled before algorithms run**

   Directedness, weights, loops, multi-edges, and mixed edges are graph capabilities. They are not loose comments around a map.

2. **Different algorithms answer different questions**

   BFS minimizes hops. Dijkstra minimizes non-negative route cost. MST minimizes selected backbone cost. Flow maximizes feasible throughput. MATCH partitions selected matrix vertices into disjoint pairs. DTW minimizes temporal alignment cost. TSP minimizes closed-tour cost.

3. **Result artifacts carry meaning**

   Do not reduce results to “a slice and a number.” A result may contain reachability, path tracking, exactness, approximation ratio, timeout state, component roots, residual capacity, matrix policy, or detached IDs. In `mst`, `Result` spans all vertices, `SteinerResult` selects one original-edge terminal network, and `WalkResult` records repeated travel passages. Their costs are not interchangeable.

4. **Policy is explicit and local to the run**

   Filters, thresholds, forest mode, metric closure, local search, matching algorithm, DTW memory mode, and time limits are explicit options. Hidden fallback is not a feature.

5. **Numeric values need domain context**

   `0`, `+Inf`, `NaN`, negative weights, and missing edges are interpreted differently by different packages. In `series`, an invalid warmup is represented by `Values[i] == 0` **and** `Valid[i] == false`, while timestamp gaps are separate records. Correct code respects these different contracts. A statistical result must also distinguish exact binary-input mean accumulation from approximate scaled second moments, and a fitted model must never adapt to heldout values. `acf` uses a whole-window fitted mean (not a causal prefix transform) and must never substitute `LagAdjusted` for `CommonDenominator` in PSD-dependent downstream calculations.

---

<a id="tutorial-graph-foundations"></a>

## 5. Graph Foundations

A graph is:

$$ G = (V, E) $$

where:

* `V` is a set of vertices;
* `E` is a set of edges between vertices.

In `lvlath/core`, vertices are identified by string IDs, and edges carry direction, weight, ID, and policy-dependent behavior.

### Core capabilities

| Capability | What it controls | Typical use |
| :--- | :--- | :--- |
| `WithDirected(true)` | Default orientation of edges. | Dependency graphs, one-way roads, call graphs. |
| `WithWeighted()` | Non-zero `float64` edge values. | Cost, distance, latency, capacity. |
| `WithLoops()` | Self-edges such as `A -> A`. | State machines, roundabouts, internal transitions. |
| `WithMultiEdges()` | Parallel edges between the same endpoints. | Road + rail, multiple network links, redundant channels. |
| `WithMixedEdges()` | Per-edge direction overrides. | City maps with one-way streets and two-way roads. |

### Storage intuition

```text
+------------------------------------------------------------------+
| core.Graph                                                       |
|------------------------------------------------------------------|
| vertices:       map[string]*Vertex                               |
| edges:          map[string]*Edge                                 |
| adjacency:      map[fromID]map[toID]map[edgeID]struct{}          |
| config:         directed / weighted / loops / multi / mixed      |
| locks:          vertex/config lock + edge/adjacency lock         |
+------------------------------------------------------------------+
            │                         │
            │                         └── edge IDs preserve identity
            │
            └── vertex IDs are the stable public coordinate system
```

### Directed vs undirected

```text
Directed edge A -> B:

   [A] ──▶ [B]

Storage intent:
   A can reach B through this edge.
   B does not automatically reach A.

Undirected edge A -- B:

   [A] ◀──▶ [B]

Storage intent:
   Traversal can move both ways.
```

### Weight is not just decoration

```text
Unweighted graph:
  all edges have weight 0;
  BFS/DFS are natural tools.

Weighted graph:
  edge values carry cost/capacity/distance;
  Dijkstra, MST, flow, matrix closure, and TSP become meaningful.
```

---

<a id="tutorial-first-rich-graph-build-inspect-traverse"></a>

## 6. First Rich Graph: Build, Inspect, Traverse

The first example should be visually useful, not a toy line. We use a 10-vertex directed service graph with a central loop, two branches, and a storage tail.

```text
                         ┌────────────┐
                         │  incident  │
                         └──────┬─────┘
                                │
                                ▼
                         ┌────────────┐
                         │  gateway   │
                         └───┬────┬───┘
                             │    │
                ┌────────────┘    └──────────┐
                ▼                            ▼
            ┌────────┐                  ┌────────┐
            │  auth  │                  │  api   │
            └───┬────┘                  └────┬───┘
                │                            │
                ▼                            ▼
          ┌──────────┐                 ┌──────────┐
          │ profile  │◀──────┐         │ search   │
          └─────┬────┘       │         └─────┬────┘
                │            │               │
                ▼            │               ▼
           ┌────────┐        │         ┌──────────┐
           │   db   │        └─────────│  index   │
           └────┬───┘                  └─────┬────┘
                │                            │
                ▼                            ▼
           ┌────────┐                  ┌──────────┐
           │ backup │                  │  cache   │
           └────────┘                  └──────────┘

Features:
  - main dependency chain: incident -> gateway -> auth -> profile -> db -> backup
  - parallel branch: gateway -> api -> search -> index -> cache
  - cross-loop: index -> profile
  - 10 vertices, visible depth layers, one meaningful feedback-style structural join
```

```go
package main

import (
	"context"
	"fmt"
	"sort"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

func main() {
	g, err := core.NewGraph(core.WithDirected(true))
	if err != nil {
		fmt.Println(err)
		return
	}

	// Static tutorial data. Ignoring AddEdge errors is acceptable only here because
	// the topology is predetermined and the graph is unweighted. Check errors in
	// production and tests.
	_, _ = g.AddEdge("incident", "gateway", 0)
	_, _ = g.AddEdge("gateway", "auth", 0)
	_, _ = g.AddEdge("gateway", "api", 0)
	_, _ = g.AddEdge("auth", "profile", 0)
	_, _ = g.AddEdge("profile", "db", 0)
	_, _ = g.AddEdge("db", "backup", 0)
	_, _ = g.AddEdge("api", "search", 0)
	_, _ = g.AddEdge("search", "index", 0)
	_, _ = g.AddEdge("index", "cache", 0)
	_, _ = g.AddEdge("index", "profile", 0)

	// BFS: hop-distance layers from incident.
	bfsResult, err := bfs.BFS(g, "incident")
	if err != nil {
		fmt.Println(err)
		return
	}

	layers := map[int][]string{}
	for id, depth := range bfsResult.Depth {
		layers[depth] = append(layers[depth], id)
	}
	for depth := 0; depth <= 5; depth++ {
		sort.Strings(layers[depth])
		fmt.Printf("depth %d: %v\n", depth, layers[depth])
	}

	path, err := bfsResult.PathTo("backup")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("path-to-backup:", path)

	// DFS: finish order, useful for dependency reasoning.
	dfsResult, err := dfs.DFS(g, "incident")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("dfs-finish-order:", dfsResult.Order)

	// Components: direction ignored for weak membership.
	components, err := bfs.Components(context.Background(), g)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("weak-components:", components.Count)
}
```

### What to notice

* `BFS.Depth` is a shortest-hop certificate.
* `BFS.PathTo` reconstructs one deterministic shortest path from `StartID`.
* `DFS.Order` is finish order, not discovery order.
* `Components` answers weak connectivity and should not be confused with strongly connected components.

### Layer visualization

```text
Depth 0:   incident
              │
Depth 1:   gateway
           /      \
Depth 2: auth      api
          │         │
Depth 3: profile  search
          │         │
Depth 4: db       index
          │       /    \
Depth 5: backup  cache  profile(already discovered earlier)
```

---

<a id="tutorial-graph-algorithms-on-the-same-topology"></a>

## 7. Graph Algorithms on the Same Topology

The fastest way to misuse graph libraries is to treat every algorithm as “pathfinding.” `lvlath` keeps the objective visible.

### BFS: hop-distance and frontier waves

Use BFS when every edge has equal cost and you care about layers.

```text
Objective:
  minimize number of edges

Result meaning:
  Depth[v] = shortest hop count from start
  Parent[v] = deterministic shortest-hop witness tree
```

Good questions:

* “Which services are within 2 hops?”
* “What is the blast radius wave by wave?”
* “Which weak components exist?”

### DFS: structure, finish order, cycles

Use DFS when completion structure matters.

```text
Objective:
  inspect depth-first structure

Important law:
  dfs.Result.Order = finish order, not discovery order
```

Good questions:

* “Can this dependency graph be topologically sorted?”
* “Where is a deterministic cycle witness?”
* “What is the post-order structure of this graph?”

### Dijkstra and consistent A*: non-negative weighted routing

Use the **full SSSP** method when one source needs distances to many destinations, and a **target method** when only one original-cost route is required.

```text
Full Dijkstra:     Dijkstra(...)         -> Result, all known distances
One target:        Search(...)           -> PathResult, original EdgeIDs
Two frontiers:     Bidirectional(...)    -> certified meeting and lower bound
Consistent A*:    AStar(...)            -> frozen target estimates, no reopening
Balanced A*:      BidirectionalAStar(...) -> two frozen directional estimates
```

All target methods operate on one `core.Clone`, retain original edge identities and have stricter exact-binary64 cost/key requirements than the legacy SSSP runner. A target result contains one complete witness, **not** a map of finalized distances.

Good questions:

* “What are the shortest costs from ingress to every service?” - full `Dijkstra`.
* “What single route uses these particular original multigraph links?” - `Search` / `Bidirectional`.
* “Can my grid Manhattan estimate legally accelerate settlement?” - consistent `AStar`.
* “Do I have reliable, directionally consistent estimates from both endpoints?” - balanced `BidirectionalAStar`.

Run the [three standalone shortest-path scenarios](DIJKSTRA.md#59-compilable-scenarios-and-their-runner-tests) to compare public APIs and exact witness semantics.

### MST, graph Steiner, and tree-covering walks: three different objectives

Use exact MST for **every** graph vertex; KMB graph Steiner for an **explicit required subset**; and `SteinerWalk` when the goal is to **traverse every edge of one validated tree**.

```text
Strict MST, Prim/Kruskal:
  connect every original vertex; Result.TotalWeight counts selected unique links.

Explicit MSF:
  one exact MST per connected component; WithForest() must be requested.

SteinerTree (KMB approximation):
  connect only requested terminals through original graph vertices/edge IDs.
  Every original edge weight must be finite and nonnegative, even on loops/islands.
  SteinerResult.TotalWeight counts unique selected original edges, not closure links.

SteinerWalk:
  closed start=end: cover every tree edge twice.
  fixed start!=end: cover unique spine edges once, off-spine edges twice.
  WalkResult.Distance sums actual repeated original-ID passages.
```

On a simple hub with `AX=BX=CX=1` and direct terminal connections costing 3, `SteinerTree(g, []string{"A", "B", "C"})` chooses original `AX,BX,CX`, total **3**, while the terminal closure MST totals **4**. A closed walk from A costs **6**, a fixed-end walk from A to B costs **4**. Neither is a proof of globally optimal original-graph routing.

The KMB kernel uses source-grouped public Dijkstra SSSP queries and reuses Kruskal selection twice, then prunes unused nonterminal leaves. `SteinerRecomputePaths` favors bounded live predecessor history; `SteinerRetainPaths` retains O(kV) source history for fewer repeated SSSP queries. The walk validates the caller-owned tree independently, including correct `TotalWeight` in original Edge.ID order.

Good questions:

* “What is the cheapest cable, fiber, or relay backbone spanning **all** nodes?” - MST.
* “Which required sensor or chiplet pins can share original relay links?” - `SteinerTree`.
* “How do I inspect every link of the selected tree and finish at a specified endpoint?” - `SteinerWalk`.
* “Are disconnected islands allowed when they contain no required terminal?” - yes, for graph Steiner.

### Flow: maximum feasible throughput

Use flow when weights are capacities.

```text
Objective:
  maximize source-to-sink flow

Residual graph:
  records remaining forward capacity and possible reverse cancellation.
```

Good questions:

* “How much traffic can reach storage?”
* “Which cut limits throughput?”
* “What residual capacity remains after routing maximum flow?”

### Match: independent assignment of disjoint pairs, not a traveling route

Use `match` when each selected vertex must participate in **exactly one** pair:
for example, pairing 20 handoff appointments, backup radio stations or redundant
control modules. `match.Perfect` accepts an even ordered subset of original
`matrix.Matrix` indices and returns global-index `[]match.Pair` plus raw cost.
It does not output a path or mutate a graph.

```go
// The matrix encodes the costs of three possible pairings of four tasks.
// The example prints an exact optimum; the input order is intentional.
weights, err := matrix.NewDense(4, 4)
if err != nil {
    return err
}
if err := weights.Fill([]float64{
    0, 2, 2, 1,
    2, 0, 100, 2,
    2, 100, 0, 3,
    1, 2, 3, 0,
}); err != nil {
    return err
}
result, err := match.Perfect(weights, []int{0, 1, 2, 3})
if err != nil {
    return err
}
fmt.Println(result.Pairs, result.Cost) // [{0 2} {1 3}] 4
```

The above fragment belongs inside a function that returns `error`; it assumes
imports `fmt`, `github.com/lvlath/go/numeric/matrix` and `github.com/lvlath/go/graph/match`.
For a ready-to-run program see [`MATCH.md`](MATCH.md) and
[`match/example_test.go`](../graph/match/example_test.go). By explicit choice,
`match.GreedyPerfect` would instead produce cost **101** for this fixture.
The three possible perfect-matching costs are **5**, **4**, and **101**.

Do not sort a caller-supplied subset before solving: original order controls
local Blossom indices and Greedy tie selection. `Result.Pairs` are normalized
for publication *after* solving, and each index refers to the source matrix,
not an index in the selected subset. A nonempty call validates the **whole**
input matrix; empty selections succeed without matrix reads. Neither mode
checks triangle inequality, and Greedy cannot support a Christofides 1.5
approximation proof.

The direction of dependencies is `tsp -> match -> matrix -> core`. In the
Christofides pipeline, TSP owns MST, adjacency and Eulerian traversal, while
`match` owns only the detached numerical pair selection. The TSP adapter
checks completeness of all pairs before adding any undirected edge.

### TSP: closed tour over a complete cost model

Use TSP when the result must visit every required stop exactly once and return to start.

```text
Objective:
  minimize closed Hamiltonian tour cost

Input model:
  complete finite matrix after optional metric closure
```

Good questions:

* “What is the best inspection/delivery route?”
* “Do I need exact optimality or a heuristic/local-search result?”
* “Can I claim a Christofides ratio, or did I choose weaker matching?”

### DTW: temporal alignment, not graph routing

Use DTW when two sequences describe the same process at different speeds.

```text
Objective:
  minimize accumulated alignment cost through a time-time grid

Path meaning:
  diagonal = both advance
  vertical/horizontal = one side stretches
```

Good questions:

* “Do these two vibration signatures match despite phase drift?”
* “Which phase was stretched?”
* “Can I afford path recovery, or do I only need distance?”
* “Which complete fixed-length windows are my exact top-K matches?” - use `dtw.Search`.
* “Is a score within a known inclusive limit?” - use `dtw.AlignBounded`.

For exact timestamps and causal preprocessing **before** alignment, use `series`; it does not perform DTW or infer a resampling policy.

---

<a id="9-graph-to-matrix-example-incident-routing-closure-and-spectral-ready-data"></a>

<a id="tutorial-graph-to-matrix-example-incident-routing-closure-and-spectral-ready-data"></a>

## 8. Graph-to-Matrix Example: Incident Routing, Closure, and Spectral-Ready Data

This example models a small incident-response service network.

The story is intentionally realistic:

* `edge` receives user traffic;
* requests split into authentication and API paths;
* `profile`, `search`, and `index` represent service dependencies;
* `db -> backup` is a real zero-cost replication edge;
* `logs` and `archive` preserve operational evidence;
* the same topology can feed routing, dense matrices, spectral analysis, MST backbone planning, terminal-only Steiner network selection, tree-edge covering walks, flow capacity analysis, TSP inspection tours, and DTW telemetry comparison.

The goal of this section is not to run every package in one oversized code block. The goal is to show the **graph-to-matrix foundation** that later packages can reuse.

```text
Incident-response service graph
weights = latency / operational cost

                   
        ┌──────────2────────────▶ auth ─────1────▶ profile ─────2────▶ db
        │                           └─4─┐                               │
        │                               │                               │0
        │                               ▼                               ▼
      edge ────3────▶ api ─────4────▶ search ─────3────▶ logs ───2──▶ backup
        │              │                 │
        │              │2                │1
        │              ▼                 ▼
        └─────6────▶ cache             index ─────5────▶ archive

Important semantics:
  - `db -> backup = 0` is a real zero-cost replication link.
  - missing edges are not zero-cost edges.
  - metric closure answers shortest reachable distance, not original topology.
  - symmetrized adjacency is a derived operator for spectral inspection.
  
```

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/numeric/matrix"
)

func main() {
	g, err := core.NewGraph(core.WithDirected(true), core.WithWeighted())
	if err != nil {
		fmt.Println(err)
		return
	}

	// Static tutorial data only. In production and tests, check AddEdge errors.
	_, _ = g.AddEdge("edge", "auth", 2)
	_, _ = g.AddEdge("edge", "api", 3)
	_, _ = g.AddEdge("edge", "cache", 6)
	_, _ = g.AddEdge("auth", "profile", 1)
	_, _ = g.AddEdge("auth", "search", 4)
	_, _ = g.AddEdge("api", "search", 4)
	_, _ = g.AddEdge("api", "cache", 2)
	_, _ = g.AddEdge("search", "index", 1)
	_, _ = g.AddEdge("search", "logs", 3)
	_, _ = g.AddEdge("index", "archive", 5)
	_, _ = g.AddEdge("logs", "backup", 2)
	_, _ = g.AddEdge("profile", "db", 2)
	_, _ = g.AddEdge("db", "backup", 0)

	opts, err := matrix.NewMatrixOptions(
		matrix.WithDirected(),
		matrix.WithWeighted(),
		matrix.WithPreserveZeroWeights(),
	)
	if err != nil {
		fmt.Println(err)
		return
	}

	// NewAdjacencyMatrix gives the graph a deterministic dense coordinate system:
	// string vertex IDs become stable matrix row/column indices.
	adj, err := matrix.NewAdjacencyMatrix(g, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("vertices:", len(adj.VertexIndex))

	// DegreeVector is a compact topology signal. In this weighted directed example,
	// it summarizes outgoing structure under the adjacency policy.
	degree, err := adj.DegreeVector()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("degree-vector-len:", len(degree))

	// PreserveZeroWeights is essential here: db -> backup is a real edge with cost 0,
	// not an absent relation. Missing edges are represented by +Inf under this policy.
	db := adj.VertexIndex["db"]
	backup := adj.VertexIndex["backup"]
	replicationCost, err := adj.Mat.At(db, backup)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("replication-cost:", replicationCost)

	// BuildMetricClosure converts direct-edge costs into all-pairs shortest distances.
	// This is a distance artifact. It must not be confused with original topology.
	closure, err := matrix.BuildMetricClosure(g, opts)
	if err != nil {
		fmt.Println(err)
		return
	}

	edge := adj.VertexIndex["edge"]
	distToBackup, err := closure.Mat.At(edge, backup)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("distance-edge-backup:", distToBackup)

	// The zero-preserving adjacency contains +Inf for missing relations.
	// Spectral routines require a separate finite numerical operator.
	binaryOptions, err := matrix.NewMatrixOptions(
		matrix.WithDirected(), matrix.WithUnweighted(),
	)
	if err != nil {
		fmt.Println("binary options:", err)
		return
	}
	binaryAdjacency, err := matrix.NewAdjacencyMatrix(g, binaryOptions)
	if err != nil {
		fmt.Println("binary adjacency:", err)
		return
	}
	symmetricOperator, err := matrix.Symmetrize(binaryAdjacency.Mat)
	if err != nil {
		fmt.Println("symmetrize:", err)
		return
	}
	eigenvalues, _, err := matrix.EigenSym(symmetricOperator, 1e-10, 2000)
	if err != nil {
		fmt.Println("spectral analysis:", err)
		return
	}
	fmt.Println("spectral eigenvalues:", len(eigenvalues))

	// Illustrative output when the finite symmetric operator converges:
	// vertices: 11
	// degree-vector-len: 11
	// replication-cost: 0
	// distance-edge-backup: 5
	// spectral eigenvalues: 11
}
```

Run this code in a `main` package inside the repository module. The old Playground snapshot is intentionally not linked because it contains a different numerical-policy example.

### What this example proves

* `core.NewGraph` models topology and capability: directed + weighted.
* `matrix.NewMatrixOptions` is the graph-to-matrix policy boundary.
* `matrix.NewAdjacencyMatrix` gives string vertices deterministic dense coordinates.
* `matrix.WithPreserveZeroWeights` keeps a real zero-cost edge distinct from absence.
* `matrix.BuildMetricClosure` turns topology into shortest-distance data.
* A zero-preserving distance/adjacency encoding containing `+Inf` is **not** a valid spectral input.
* A separate finite binary adjacency can be symmetrized and passed to `matrix.EigenSym` as a derived operator. This does not make it a graph Laplacian or prove causality.

### How the same incident graph connects to other lvlath packages

| Package | Incident-response use |
| :--- | :--- |
| `bfs` | Hop blast radius: “which services are within 2 calls of `edge`?” |
| `dfs` | Dependency cycle audit before deployment. |
| `dijkstra` | Cheapest failover route from ingress to storage or backup. |
| `mst` | Exact full-vertex MST/MSF, or KMB for required service terminals; walk covers all edges of a selected tree. |
| `flow` | Maximum capacity from ingress tier to storage tier on a capacity version of this topology. |
| `matrix` | Adjacency, incidence, closure, spectral features, statistics, sanitation. |
| `series` | Validate a service telemetry grid and prepare causal differences/returns before comparing signals. |
| `dtw` | Compare incident telemetry signature against historical outages. |
| `tsp` | Plan a closed inspection / maintenance route over a complete distance matrix. |
| `gridgraph` | Model the same incident over a datacenter floor or network zone map. |
| `builder` | Generate repeatable larger incident fixtures for tests and benchmarks. |

### Spectral interpretation

The eigen step is not “magic centrality.” It is a compact structural signal over a derived symmetric operator.

Use it as:

* a ranking hint for central services;
* a seed for graph clustering;
* a sanity check before heavier analytics;
* a feature source for dashboards or anomaly models.

Do not use it as:

* proof of causality;
* replacement for shortest-path or flow analysis;
* direct evidence that an edge exists in the original directed graph.

---

<a id="8-matrix-foundations"></a>

<a id="tutorial-matrix-foundations"></a>

## 9. Matrix Foundations

Graphs describe relationships. Matrices make those relationships computable.

`lvlath/matrix` is the dense layer for:

* adjacency and incidence artifacts;
* metric closure / all-pairs shortest paths;
* degree vectors and reductions;
* row-major dense algebra;
* legacy unpivoted LU/QR, reusable pivoted LU/Householder QR, Cholesky, least-squares, inverse, symmetric eigen decomposition, and direct rectangular economy SVD;
* stable sample covariance, direct Pearson correlation, and scale-aware L2 row normalization;
* numeric sanitation and tolerant comparison.

### Matrix core capabilities

| Capability | What it controls | Why it matters |
| :--- | :--- | :--- |
| `Dense` row-major storage | One flat `[]float64` buffer. | Predictable memory layout and fast loops. |
| `Matrix` interface | `Rows`, `Cols`, `At`, `Set`, `Clone`. | Kernels can accept dense and wrapped/fallback inputs. |
| `NewPreparedDense` options | Finite/`+Inf` admissibility. | Numeric policy is explicit. |
| `View` | Shared no-copy submatrix. | Block assembly and write-through workflows. |
| `Induced` | Copied submatrix by selected rows/cols. | Independent result artifact. |
| Graph adapters | Adjacency, incidence, metric closure. | Topology becomes numeric data without losing policy. |
| Sanitizers | `ReplaceInfNaN`, `Clip`. | Raw telemetry becomes safe for statistics/algebra. |
| Comparators | `AllClose`. | Tests compare numeric results by tolerance, not fragile equality. |
| Rectangular SVD | `SVD` / `SVDDefault` / option wrappers. | Direct singular modes, economy shapes, no Gram-based solver. |

### Storage intuition

A dense matrix with `R` rows and `C` columns stores `(i,j)` at:

$$ offset(i,j)=i \times C+j $$

```text
Logical 3×4 matrix:

      c0   c1   c2   c3
r0  [ a00  a01  a02  a03 ]
r1  [ a10  a11  a12  a13 ]
r2  [ a20  a21  a22  a23 ]

Physical row-major storage:

[ a00 a01 a02 a03 | a10 a11 a12 a13 | a20 a21 a22 a23 ]
  row 0 contiguous   row 1 contiguous   row 2 contiguous
```

### Graph-to-matrix semantics

```text
Adjacency matrix: V × V
  cell(i,j) means relation from vertex i to vertex j.

Incidence matrix: V × E
  column(k) means structural contribution of edge k.

Metric closure: V × V
  cell(i,j) means shortest-path distance, not original edge existence.
```

### Zero and infinity law

```text
Classic adjacency:
  0 may mean “no edge”.

Zero-preserving weighted adjacency:
  finite 0 may mean “real zero-cost edge”;
  +Inf means absence.

Metric closure:
  finite value means shortest distance;
  +Inf means unreachable.

Sanitation/statistics:
  NaN and invalid Inf values must be cleaned or rejected before analysis.
```

### Stable statistics and reusable factors: the numerical workflow

Matrix-native statistics and linear solvers answer **different** questions:

```text
      observations X[n×d]               linear model A[m×p], RHS B[m×r]
               │                                      │
       ┌───────┴────────┐                ┌────────────┴──────────────┐
CenterColumns       Covariance     square full rank           tall full rank
       │                │                │                           │
centered data       d×d moments       FactorLU                    FactorQR
       │                │                │                           │
NormalizeRowsL2    Correlation    row pivot + Solve         Householder + Solve
       │                │                └───────────┬───────────────┘
feature geometry    pair relations             SolveResult
                                       solution / rank / residuals /
                                         condition estimate

  Symmetric positive definite operator:
      FactorCholesky -> reusable Solve -> accepted-A residuals
```

Use `Covariance` for a sample covariance **with denominator `rows-1`**; use `Correlation` to compare signed feature relationships even when an unscaled covariance is too large to represent. Both require `rows>=2`, including zero-feature requests. A constant feature has an all-zero correlation row and diagonal. `CenterColumns` and `NormalizeRowsL2` use stable finite-only reductions; on zero-element shapes their returned `Matrix` intentionally aliases the source.

For linear systems, select by mathematical structure rather than convenience: pivoted `FactorLU` for square systems, `FactorQR` or `SolveLeastSquares` for tall full-column-rank least squares, and `FactorCholesky` **only** when symmetry and positive definiteness hold. The legacy `LUDecompose` and `QRDecompose` have different, historically preserved output conventions; they are not reusable solver factors. Numerical rank rejection (`ErrRankDeficient`) does not trigger a hidden pseudoinverse, and a positive diagonal is not a proof of SPD.

### An executable calibration example

Five field measurements follow a linear response law. The QR solver recovers the baseline and sensitivity without squaring the design's condition number through normal equations. The result also carries the actual original-coordinate residual and a measured `kappa_1(R)` diagnostic.

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/numeric/matrix"
)

func main() {
	design, err := matrix.NewDense(5, 2)
	if err != nil {
		fmt.Println("matrix:", err)
		return
	}
	if err = design.Fill([]float64{1, 0, 1, 1, 1, 2, 1, 3, 1, 4}); err != nil {
		fmt.Println("design:", err)
		return
	}
	response, err := matrix.NewDense(5, 1)
	if err != nil {
		fmt.Println("response:", err)
		return
	}
	if err = response.Fill([]float64{8, 11, 14, 17, 20}); err != nil {
		fmt.Println("observations:", err)
		return
	}
	fit, err := matrix.SolveLeastSquares(
		context.Background(), design, response, matrix.FactorOptions{},
	)
	if err != nil {
		fmt.Println("solve:", err)
		return
	}
	intercept, err := fit.Solution.At(0, 0)
	if err != nil {
		fmt.Println("intercept:", err)
		return
	}
	slope, err := fit.Solution.At(1, 0)
	if err != nil {
		fmt.Println("slope:", err)
		return
	}
	fmt.Printf("baseline %.0f, slope %.0f, rank %d\n", intercept, slope, fit.Rank)
	fmt.Printf("residual below 1e-12: %t\n", fit.ResidualNorms[0] < 1e-12)

	// Output:
	// baseline 8, slope 3, rank 2
	// residual below 1e-12: true
}
```

For repeated response batches with the same design, call `FactorQR` once and reuse `factor.Solve(ctx,B)`. Each call receives a separate workspace; inputs must remain unchanged during calculation. `FactorOptions{ConditionLimit: limit}` can reject a measured condition above `limit`; it does not regularize or improve a badly conditioned model.

The full derivation, dimension rules, numerical limits, and the separate LU/QR/Cholesky conventions are in [`MATRICES.md`](MATRICES.md#1011-reusable-factorizations-different-problems-different-contracts).

### Economy SVD: rectangular measurements without normal equations

A calibration design and an observation table are different mathematical
objects. QR solves a **full-column-rank** system against a response; economy SVD
finds singular directions of an **arbitrary finite nonempty rectangular**
matrix without requiring a response or forming `A^T*A`.

```text
  measurements A[m x n]
           |
    matrix.SVDDefault
           |
    +------+------+---------------+
    |             |               |
    U[m x k]   s[0:k]          VT[k x n]
    |             |               |
    +-------------+---------------+
           |
   k = min(m,n); A ~= U diag(s) VT
           |
   rank / truncation / diagnostics belong to caller policy
```

For wide observations with `m<n`, the kernel decomposes `A^T`, then maps the
small factors back. A `5 x 18` instrument experiment therefore returns
`U[5 x 5]` and `VT[5 x 18]`, **not** a needless `18 x 18` right basis.
Each working column retains an independent binary exponent, protecting
representable orthogonal modes with vastly different amplitudes.

**Executable RF calibration example (synthetic fixture).** Five controlled
excitation pulses are sampled at eighteen frequencies. We use singular values
and economy shapes to inspect the observable response subspace; SVD does not
claim to identify eighteen unique physical calibration parameters from only
five independent pulse experiments.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/numeric/matrix"
)

func main() {
    const pulses, frequencyBands = 5, 18
    readings, err := matrix.NewDense(pulses, frequencyBands)
    if err != nil {
        fmt.Println("allocation:", err)
        return
    }

    // The fixed deterministic fixture models different pulse/frequency envelopes.
    for pulse := 0; pulse < pulses; pulse++ {
        for frequency := 0; frequency < frequencyBands; frequency++ {
            response := float64((pulse+1)*(1+frequency%7) +
                (pulse*pulse+frequency*frequency)%11)
            if err := readings.Set(pulse, frequency, response); err != nil {
                fmt.Println("observation:", err)
                return
            }
        }
    }
    result, err := matrix.SVDDefault(context.Background(), readings)
    if err != nil {
        // A non-nil diagnostic on ErrNotConverged is not a usable basis.
        fmt.Println("decomposition:", err)
        return
    }
    fmt.Printf("pulses=%d bands=%d U=%dx%d VT=%dx%d rank=%d\n",
        pulses, frequencyBands,
        result.U.Rows(), result.U.Cols(),
        result.VT.Rows(), result.VT.Cols(), result.Rank)

    // Output: pulses=5 bands=18 U=5x5 VT=5x18 rank=5
}
```

`SVDOptions{}` selects 100 full cyclic sweeps and a normalized column
correlation tolerance of `8*2^-52`. A zero-rotation diagonal matrix can still
report `Iterations=0`. `Rank` is a numerical, relative singular-value cutoff;
it **does not** erase modes below that cutoff. Cancellation, nonfinite input,
true output overflow and invalid options return nil results. Exhausted sweeps
instead return `ErrNotConverged` plus a diagnostic `SVDResult{Converged:false}`;
do not feed its factors into a numerical decision.

For already-centered observations, the first `r` singular values can quantify
retained **matrix energy**; for uncentered data, this is not PCA explained
variance. Do not use `means []float64` as a substitute for the actual output
of `CenterColumns` when extreme-offset precision matters. The currently
implemented `pca.Fit` remains a covariance-eigensolver; its reserved `ThinSVD`
mode still rejects the request. Using `matrix.SVD` explicitly does not change
that cross-package contract.

Read the complete [rectangular SVD reference](MATRICES.md#1016-rectangular-economy-svd-direct-singular-mode-analysis)
and the [matrix SVD FAQ](FAQ_%26_TIPS.md#6-matrix-faq). The five runnable
engineering scenarios are in `matrix/example_test.go`, and
the three required tall/wide/square SVD benchmarks are in
`matrix/bench_test.go`. Source, test, and documentation contracts remain separate.

### Matrix as bridge to other packages

`matrix` is not isolated from graph algorithms:

* Dijkstra-style route outputs can become dense distance surfaces.
* `match` consumes validated complete matrix weights to pair an even ordered subset; it publishes original indices, not routes.
* TSP consumes matrix-backed complete cost models; Christofides calls `match` to repair odd MST degrees.
* Spectral analysis starts from adjacency or symmetrized adjacency.
* Flow/cut analysis can use incidence-style structural thinking.
* DTW can align matrix rows as multivariate time steps through `dtw.AlignMatrix`.
* `series` works directly on 1-D arrays and exact nanosecond timestamps; it has no matrix dependency or implicit timestamp resampler.
* `sax` reuses `paa` for fractional aggregation and publishes symbolic Euclidean lower bounds; its words are not compatible DTW pruning certificates.
* `stats` streams finite scalar data and fits immutable per-feature transforms over `matrix.Matrix`; it never changes the matrix or infers a validity mask.
* `ols` uses the same QR and stats kernels for full-rank linear-factor modeling, preserves physical coefficients and never refits on heldout data.
* `ridge` builds a positive-Lambda augmented system, equilibrates its QR coordinates and accepts collinear/wide designs without hidden OLS fallback; it also predicts from frozen physical parameters.
* `pca` delegates sample covariance and symmetric Jacobi to `matrix`, freezes train-only means/scales and eigenvectors, and reconstructs new observations without recalibrating their coordinate origin. The existence of `matrix.SVD` does not activate the reserved `pca.ThinSVD` enum.
* `hmm` consumes typed categorical symbols or finite feature matrices, keeps online filtering causal, and trains without crossing independent sequence boundaries.

---

<a id="11-stats-foundations-stable-moments-and-fitted-scaling"></a>

<a id="tutorial-stats-foundations-stable-moments-and-fitted-scaling"></a>

## 10. Stats Foundations: Stable Moments and Fitted Scaling

`stats` is the layer for **stable scalar reductions** and **training-only feature calibration**. It complements `matrix` (storage and algebra) and `series` (timestamp validation and causal masks); it does not subsume their responsibilities.

A common data pipeline has three distinct mathematical stages:

```text
    raw time-stamped observations
                  |
      series.Validate / Difference
                  |
          Values + Valid mask
                  |
        explicit caller filtering
                  |
        +---------+-------------------+
        |                             |
        v                             v
  stats.Moments                 matrix.Matrix
 Update / Merge                 rows=samples
        |                       cols=features
        v                             |
  Summary(ddof)                       v
                           FitStandardizer(training)
                                      |
                               immutable Model
                              /              \
                       heldout matrix    production batch
                             |                |
                          Transform        Transform
                              \              /
                            standardized features
```

**There is no implicit missing-value filter or refit.** A `series.TransformResult` may contain placeholder zeros with `Valid=false`; `stats` sees only numeric values and therefore requires the caller to select valid observations first.

### 10.1. Why ordinary variance calculations can fail

Subtracting raw second moments, `E[x*x] - E[x]*E[x]`, is mathematically sound in real arithmetic but susceptible to catastrophic floating-point cancellation. For values near `1e12` with a spread of just one or two units, the two large terms can round to the same value even though the variance is positive.

`Moments.Update` uses the centered Welford recurrence:

$$\mu' = \mu + \frac{x-\mu}{n+1},\qquad M'_2=M_2+\frac{n(x-\mu)^2}{n+1}.$$

![Welford update](https://latex.codecogs.com/svg.image?%5Cmu%5Cprime%3D%5Cmu%2B%5Cfrac%7Bx-%5Cmu%7D%7Bn%2B1%7D%2C%5Cquad%20M_2%5Cprime%3DM_2%2B%5Cfrac%7Bn%28x-%5Cmu%29%5E2%7D%7Bn%2B1%7D)

`Moments.Merge` combines two completed partitions using Chan-Golub-LeVeque:

$$M_{2,A\cup B}=M_{2,A}+M_{2,B}+\frac{n_A n_B}{n_A+n_B}(\mu_B-\mu_A)^2.$$

Internally, `M2` uses compensated extended-exponent arithmetic. A separate fixed-width exact binary sum protects the final mean. The resulting `Variance` is still an **approximate** floating-point central moment, not an exact rational variance or a universal error-bound certificate.

The population variance divides `M2` by `n` (`ddof=0`); sample variance divides by `n-1` (`ddof=1`). Both require `n > ddof`.

### 10.2. Ordinary batches versus independent partitions

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/numeric/stats"
)

func main() {
	values := []float64{1e12 + 1, 1e12 + 2, 1e12 + 3}
	summary, err := stats.SummarizeSample(values)
	if err != nil {
		fmt.Println("summary:", err)
		return
	}
	fmt.Printf("count=%d mean=%.0f variance=%.0f\n",
		summary.Count, summary.Mean, summary.Variance)
	// Output: count=3 mean=1000000000002 variance=1
}
```

For streaming input, declare `var moments stats.Moments` and call `Update` on each finite observation. For parallel work, give each worker an **independent** accumulator and combine finished states through `Merge`. Do not call `Update` or `Merge` concurrently on the same mutable accumulator. A fixed merge order improves reproducibility of rounded `M2`.

### 10.3. Fit once, transform heldout data without leakage

Training matrices use **rows as observations** and **columns as features**. `ScaleOptions{}` selects population variance and `RejectConstant`. If a training feature is constant but should remain usable, choose `UnitScaleConstant` explicitly: it retains the feature's training mean, assigns scale `1`, and maps a new value to the deviation from the **training** mean.

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
)

func main() {
	train, err := matrix.NewDense(4, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	for row, features := range [4][2]float64{{10, 5}, {12, 5}, {14, 5}, {16, 5}} {
		for col, value := range features {
			if err := train.Set(row, col, value); err != nil {
				fmt.Println(err)
				return
			}
		}
	}

	fit, err := stats.FitPopulationStandardizer(train, stats.UnitScaleConstant)
	if err != nil {
		fmt.Println(err)
		return
	}
	heldout, err := matrix.NewDense(1, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	for col, value := range []float64{18, 7} {
		if err := heldout.Set(0, col, value); err != nil {
			fmt.Println(err)
			return
		}
	}

	standardized, err := fit.Model.Transform(heldout)
	if err != nil {
		fmt.Println(err)
		return
	}
	constantDelta, err := standardized.At(0, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("constant=%t trainingMean=%.0f heldoutDelta=%.0f\n",
		fit.Constant[1], fit.Means[1], constantDelta)
	// Output: constant=true trainingMean=5 heldoutDelta=2
}
```

What this demonstrates:

* `FitPopulationStandardizer` is an explicit wrapper over the canonical `FitStandardizer`, with `DDOF=0`; `FitSampleStandardizer` selects `DDOF=1`.
* `ScaleFitResult.Means`, `.Scales`, and `.Constant` are detached metadata, not live aliases into `Model`.
* `Transform` does not adjust the training mean on heldout samples, and each successful call allocates its own output matrix.
* `InverseTransform` reconstructs values with `math.FMA`; ordinary rounding prevents a universal bitwise round-trip guarantee.
* A `0×d` inference batch is legal when `d` equals the fitted feature count; fitting a `0×d` matrix is not.

### 10.4. The error and numeric boundary

| Situation | Contract |
| :--- | :--- |
| `NaN` or `±Inf` input | `stats.ErrNonFinite`, not a successful infinite statistic |
| Nil slice, receiver, or supported typed-nil matrix | `stats.ErrNilInput` |
| Empty non-nil scalar batch or zero-extent training matrix | `stats.ErrEmptyInput` |
| Invalid `ddof` or constant policy | `stats.ErrInvalidOption` before inspecting data |
| `n <= ddof` | `stats.ErrInsufficientSamples` |
| Constant training feature with default policy | `stats.ErrZeroVariance` |
| Count overflow or unrepresentable *final* result | `stats.ErrOverflow` |
| Inference column count differs from training | `stats.ErrShape` |

`Summary` divides extended-range `M2` before converting variance to `float64`. `FitStandardizer` takes the square root in the scaled domain. An intermediate `M2` or unsquared variance greater than `MaxFloat64` does not automatically make a representable summary or scale invalid. Conversely, a strictly positive but tiny variance may round to zero when published; fitted constancy is evaluated from internal `M2`, not from the rounded summary or an arbitrary epsilon.

**Concurrency and ownership:** `Moments` mutation is not goroutine-safe. Fitted `Standardizer` inference is safe for simultaneous calls as long as callers keep their input matrices unchanged throughout each call; the model does not snapshot them, and inference scans inputs twice. All returned output matrices are detached.

For detailed derivations, ASCII diagrams, independent-oracle tests, and end-to-end scenarios, continue to [`STATS.md`](STATS.md), [`stats/doc.go`](../numeric/stats/doc.go), and [`stats/example_test.go`](../numeric/stats/example_test.go).

<a id="information-foundations"></a>

### 10.5. A separate numerical objective: discrete distribution shift

`information` compares a fixed categorical histogram with another, not a scalar sample or a matrix. Freeze the dictionary and edges before either window. Equal-weight Jensen-Shannon divergence normalizes each window independently, so the raw masses can differ. The measure is in nats, theoretically between zero and ln(2).

| Scheduled quote status | Reference | Current |
| --- | ---: | ---: |
| Missing | 1 | 3 |
| Invalid | 1 | 1 |
| Stale | 1 | 5 |
| Ready | 13 | 11 |
| Total | 16 | 20 |

Run the complete, checked [telemetry example](../numeric/information/example_test.go):

```sh
go test -run '^ExampleJensenShannon_telemetry$' -v ./numeric/information
```

`JensenShannon` returns 0.052468 nats and a detached contribution for every bin. The recorded maximum is stale (0.030116 nats); its share increased from 6.25% to 25%. Use `MaxContribution()` to obtain the coordinate and its value safely, and retain the counts to recover the direction. `Contribution(i)` distinguishes a present +0 from an absent coordinate. The scalar-only `JensenShannonNats` delegates to the same allocating call.

On the six jointly ready relative slot classes, spread counts `[1,5,0]` versus `[1,3,2]` give JS 0.136580. This conditional result cannot describe unavailable slots. Preserve the original 16 and 20 scheduled counts as a separate availability comparison. A one-sided dictionary reorder silently changes the meaning of a numerical comparison; use source schema identity, not shape alone.

Now run the [four-package scenario](../examples/shift_monitor.go):

```sh
go run examples/verify.go -only shift_monitor -repeat -race
```

`asof` supplies causal availability; `information` compares all status counts and common-ready features; `forecastscore` uses frozen probabilities and matured outcomes; `cusum` consumes original-index loss and readiness. In this engineered example refusal rate misses the changed regime, JS alone detects it with one benign-window alarm, and JS plus upward CUSUM confirms it one monitoring window later without that alarm. This is a fixture witness, not a calibrated false-alarm estimate. Select and evaluate thresholds on different chronological samples; no automatic retraining follows from JS.

Numerical contract: each positive total is at most 2^53, exact two-word cross-product difference/sum precedes binary64 division, small ratios use ten even-series terms and the reduction uses full Neumaier compensation. Reject invalid shape, budget, counts and arithmetic rather than clipping or adding pseudocounts. See [INFORMATION.md](INFORMATION.md) for the proof, full standalone Go program, error precedence and benchmark regimes. For calibration, inspect both score-bin occupancy and outcome-conditioned reliability on matured labels; JS alone is not Brier or calibration error.

---

<details>
<summary>Read the package tutorials for sequences, models, indicators and risk measures</summary>

<a id="10-series-foundations-exact-grids-and-causal-features"></a>

<a id="tutorial-series-foundations-exact-grids-and-causal-features"></a>

## 11. Series Foundations: Exact Grids and Causal Features

`series` is the boundary between **the supplied order of observations** and
the time grid that an application expects. It answers two different questions:

1. **Grid validity**: Are signed nanosecond timestamps strictly increasing,
   representable as positive `int64` differences, and (when requested) aligned
   to an exact positive cadence?
2. **Causal preprocessing**: Which values can be computed from current and
   earlier supplied samples, and which positions still lack enough history?

The second answer is carried by both `Values` and `Valid`; never discard the
validity mask and then interpret every zero as a real observation.

### Integer grid versus sample index

```text
Original sample index:    0      1      2               3      4
Timestamp in ns:          0     10     20              40     50
Expected 10-ns grid:      *------*------*------o--------*------*
                                            ^
                                      missing 30-ns slot

Grid validation:  Gap{AfterIndex: 2, MissingCount: 1}
Lag(values, 1):   uses the previous SUPPLIED index, not the 30-ns slot
```

`series.Validate` will reject that grid with `AllowGaps: false`. With
`AllowGaps: true`, it succeeds and reports the missing whole slot. Neither
mode interpolates or changes the input values. `CadenceNS == 0` checks strict
order and delta representability only; it never guesses a frequency.

For cadence `c > 0`, each adjacent positive delta `d` must satisfy the exact
integer rule `d % c == 0`. The number of missing slots is `d/c - 1`.
Even if two timestamps are ordered, their mathematical difference may exceed
`math.MaxInt64`; `Validate` then returns `ErrOverflow`, not a wrapped delta.

### Causal transforms preserve length

For a finite array `x`, `Lag(x,k)` reads `x[i-k]` for `i >= k` and
`Difference(x,k)` reads `x[i] - x[i-k]` for a strictly positive lag.
`SimpleReturns` computes `x[i]/x[i-1] - 1` when its previous denominator is
nonzero; `LogReturns` computes `ln(x[i]) - ln(x[i-1])` when **all** inputs are
positive. Both returns operations mark their first output position invalid.

```text
Input:                [2, 4, 4, 8]
Difference(lag=1):
  Values:             [0, 2, 0, 4]
  Valid:              [F, T, T, T]
                        ^     ^
                 no history   computed zero
```

The output for index `i` uses no future values. Appending more observations
cannot change an already computed prefix **when both full calls succeed**.
This qualification matters for returns: appending after a terminal zero can
make `SimpleReturns` fail because that zero becomes a used denominator.

### Executable grid-and-mask example

```go
package main

import (
	"errors"
	"fmt"

	"github.com/lvlath/go/timeseries/series"
)

func main() {
	times := []int64{0, 10, 20, 40, 50}
	values := []float64{2, 4, 4, 8, 0}

	grid, err := series.Validate(times, values, series.GridOptions{
		CadenceNS: 10,
		AllowGaps: true,
	})
	if err != nil {
		fmt.Println("validate:", err)
		return
	}

	difference, err := series.Difference(values, 1)
	if err != nil {
		fmt.Println("difference:", err)
		return
	}
	returns, err := series.SimpleReturns(values)
	if err != nil {
		fmt.Println("returns:", err)
		return
	}

	fmt.Println("gaps:", grid.Gaps)
	fmt.Println("difference:", difference.Values, difference.Valid)
	fmt.Println("simple returns:", returns.Values, returns.Valid)

	_, err = series.Validate(times, values, series.GridOptions{CadenceNS: 10})
	fmt.Println("strict cadence rejected:", errors.Is(err, series.ErrGap))
}
```

Output:

```text
gaps: [{2 1}]
difference: [0 2 0 4 -8] [false true true true true]
simple returns: [0 1 0 1 -1] [false true true true true]
strict cadence rejected: true
```

This example intentionally computes an adjacent-index return **across** the
missing timestamp slot; it does not assert that such a return is appropriate
for every downstream model. If uninterrupted cadence matters, require
`AllowGaps: false` or segment the input explicitly.

### Complete windows and subsequent analysis

`WindowRanges(8,3,2)` returns half-open `[0,3)`, `[2,5)`, `[4,7)`;
no partial tail is emitted. The arguments describe **sample indices**, not
durations. Windows can overlap, touch, or be separated, according to stride.
When no complete range exists, the successful return is empty **and non-nil**.

To compose packages, keep the boundaries explicit. A downstream SAX encoder can consume only the valid, uniformly sampled scalar window selected by the application; it never interprets `Valid` masks or repairs reported gaps:

```text
signed timestamps --Validate--> gap policy / alignment proof
                                       |
finite samples -----Lag/Difference/Returns-----> Values + Valid
                                       |
                               caller chooses valid data
                                       |
                         WindowRanges / dtw / matrix / model
```

`series` never synthesizes samples, fills gaps, constructs a DTW alignment,
computes rolling statistics, or provides a streaming buffer. For proofs,
error precedence, float64 stability, and ownership rules, continue to
[`SERIES.md`](SERIES.md) and [`series/doc.go`](../timeseries/series/doc.go).

<a id="tutorial-asof-decision-clock"></a>

### Causal evidence before a grid transform: ASOF

A delayed or revised event needs two times: when it happened and when that
version first became usable. `series.Validate` does not model that distinction.
Use [asof](ASOF.md) to select the original evidence before transforming values.
For one source/session, delivery keys (AvailableNS, EventNS, Revision) must
strictly increase; the winner maximizes (EventNS, Revision, AvailableNS) among
deliveries with AvailableNS at or before the decision. Invalid winners block
prior versions, and freshness is measured from the event rather than reception.

The following engineered feed records a measurement at seconds 1 and 3, a
late delivery of event 2, a withdrawal of event 3, and a later fresh event.
Every scheduled decision remains present. Status values are 1 Missing,
2 Invalid, 3 Stale, 4 Ready.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/timeseries/asof"
)

func main() {
    const second = int64(1_000_000_000)
    observations := []asof.Observation{
        {EventNS: 1 * second, AvailableNS: 1 * second, Valid: true},
        {EventNS: 3 * second, AvailableNS: 3 * second, Valid: true},
        {EventNS: 2 * second, AvailableNS: 4 * second, Revision: 4, Valid: true},
        {EventNS: 3 * second, AvailableNS: 5 * second, Revision: 1, Valid: false},
        {EventNS: 6 * second, AvailableNS: 7 * second, Valid: true},
    }
    values := []float64{12, 0, 13, 0, 14}
    queries := []asof.Query{
        {DecisionNS: 0}, {DecisionNS: 3 * second},
        {DecisionNS: 4 * second}, {DecisionNS: 5 * second},
        {DecisionNS: 6 * second}, {DecisionNS: 7 * second},
        {DecisionNS: 9 * second},
    }
    opts := asof.Options{MaxAgeNS: 2 * second, MaxObservations: 16, MaxQueries: 16}
    result, err := asof.Join(context.Background(), observations, queries, opts)
    if err != nil {
        fmt.Println(err)
        return
    }
    for i, q := range queries {
        m, ok := result.At(i)
        if !ok {
            fmt.Println("unexpected result position")
            return
        }
        fmt.Printf("t=%ds index=%d age=%ds status=%d", q.DecisionNS/second, m.Index, m.AgeNS/second, m.Status)
        if m.Status == asof.Ready {
            fmt.Printf(" value=%.0f\n", values[m.Index])
        } else {
            fmt.Println(" withheld")
        }
    }
    fmt.Printf("consumed=%d\n", result.Consumed)
}
```

```text
t=0s index=-1 age=0s status=1 withheld
t=3s index=1 age=0s status=4 value=0
t=4s index=1 age=1s status=4 value=0
t=5s index=3 age=2s status=2 withheld
t=6s index=3 age=3s status=2 withheld
t=7s index=4 age=1s status=4 value=14
t=9s index=4 age=3s status=3 withheld
consumed=5
```

Only Ready allows the payload read. The zero at seconds 3 and 4 is a genuine
measurement. At second 5 the invalid winning revision overrides the earlier
valid zero, even at the age boundary. At second 6 it remains Invalid, not
Stale. The readiness mask is indexed by the original decision schedule.

For one forensic cutoff use `JoinAt`; for zero age use `JoinExact` with
positive explicit limits. Neither wrapper changes admission or error ordering.
`IsNil` checks result presence only. Do not call JoinAt repeatedly over a
schedule: the full batch Join takes O(n+q) time, O(1) workspace beyond output.

When preparing regular-grid returns with `series.SimpleReturns`, retain all
scheduled slots and partition into contiguous ready runs. Do not concatenate
valid payloads across a blocked slot; also check the transform's denominator
domain (a valid zero cannot serve as the prior denominator). Remap each run's
mask and values to the original positions. Keep actual feature publication
time and later label maturity separate from source availability. Run the
[three-feed decision clock](../examples/decision_clock.go) for a complete
composition with series and a descriptive ACF of readiness, and see the
[five executable examples](../timeseries/asof/example_test.go).

---

<a id="11g-acf-foundations-fixed-window-serial-dependence-and-estimator-conventions"></a>

<a id="tutorial-acf-foundations-fixed-window-serial-dependence-and-estimator-conventions"></a>

## 12. ACF Foundations: Fixed-Window Serial Dependence and Estimator Conventions

`acf` measures **serial dependence within one fixed, equally indexed sample
window**. It complements `series` (time-grid validation and causal transforms),
`stats` (stable moments), and `dtw` (comparison of differently timed sequences).
It does not forecast, create lagged features, fill missing observations, or
certify stationarity. A sample lag is an **index offset**, not a clock duration
unless the application has separately validated cadence.

### 12.1. One center, two mathematically different conventions

Given the entire observation window `x[0:n]`, fit **one** mean and form
`c_i=x_i-mean`, or select `NoCenter=true` and use `c_i=x_i`:

![ACF normalization](https://latex.codecogs.com/svg.image?r_k%5E%7BC%7D%3D%5Cfrac%7BS_k%7D%7BS_0%7D%2C%5Cqquad%20r_k%5E%7BL%7D%3D%5Cfrac%7Bn%7D%7Bn-k%7D%5Cfrac%7BS_k%7D%7BS_0%7D)

Here `S_k=sum(c_i*c_(i-k), i=k..n-1)`. `CommonDenominator` divides every
lag by one full-window energy `S_0`; in exact arithmetic its Toeplitz
sequence is positive semidefinite. `LagAdjusted` corrects each lag by the
**number of available pairs** `n-k` and loses the general Toeplitz PSD
property. It may legitimately return values outside `[-1,1]`.

```text
Sample [1,2,3], centered once at mean 2
  c = [-1,0,+1]
  S0 = 2, S2 = -1, pairs at lag 2 = 1

  CommonDenominator:  r2 = -0.5
  LagAdjusted:        r2 = -1.5  (VALID; do not clip)
```

The zero options value selects **centered CommonDenominator**. Convenience
calls make the mathematical choice readable:

| Caller intention | Public function |
| :--- | :--- |
| Ordinary centered sample ACF | `acf.ComputeDefault(values, maxLag)` |
| Centered, available-pairs adjustment | `acf.ComputeLagAdjusted(values, maxLag)` |
| Raw second-moment ACF around physical zero | `acf.ComputeUncentered(values, maxLag)` |
| Raw second moment with pair adjustment | `acf.ComputeUncenteredLagAdjusted(values, maxLag)` |
| Explicit policy and custom combination | `acf.Compute(values, maxLag, acf.Options{...})` |

All delegate to the **same direct kernel**. `Result` publishes `Values`,
`PairCounts`, `Mean`, and `Denominator`, with `Values[0]==1` on success and
`PairCounts[k]==n-k`. Its `IsNil()` is a safe `core.Nilable`-compatible
pointer-presence method; `Clone()` copies both result slices. Neither method
modifies the original data. A nonzero constant is valid for an uncentered raw
second moment, but the same constant is `ErrZeroVariance` after centering.

### 12.2. Operational example: periodic workload in refrigeration telemetry

A cold-storage plant logs equal hourly power-demand samples. A repeat peak at
24 samples suggests a **daily** structure *only after confirming the actual
one-hour grid*. Here the trace is deterministic synthetic data, not measured
plant telemetry; the result is a model-selection clue, not a fault or
forecast-accuracy certificate.

```go
package main

import (
    "fmt"
    "math"

    "github.com/lvlath/go/timeseries/acf"
)

func main() {
    const (
        hoursPerDay = 24
        days = 21
        weeklyLag = 7 * hoursPerDay
    )
    watts := make([]float64, days*hoursPerDay)
    for hour := range watts {
        daily := 20 * math.Cos(2*math.Pi*float64(hour%hoursPerDay)/hoursPerDay)
        weekly := 6 * math.Cos(2*math.Pi*float64(hour%weeklyLag)/weeklyLag)
        watts[hour] = 120 + daily + weekly
    }
    result, err := acf.ComputeDefault(watts, weeklyLag)
    if err != nil {
        fmt.Println("acf:", err)
        return
    }
    fmt.Printf("samples=%d daily pairs=%d weekly pairs=%d\n",
        len(watts), result.PairCounts[hoursPerDay], result.PairCounts[weeklyLag])
    fmt.Printf("daily stronger than zero: %t\n", result.Values[hoursPerDay] > 0)
}
```

The pair-count metadata helps interpret why late-lag estimates use less
information, but it is **not** a confidence interval or an effective sample
size adjusted for dependence. For a more realistic compressor/dock-load model
and six additional executable scenarios, read
[`acf/example_test.go`](../timeseries/acf/example_test.go). For a retry-storm incident
investigation, run `go run ./examples/acf`.

### 12.3. The numerical boundary, ownership and errors

Large finite amplitudes can overflow an unscaled sum of squares. The direct
kernel chooses an overflow-aware midpoint, normalizes observations, subtracts
**one compensated global mean shift**, rescales, and accumulates signed pair
products with Neumaier compensation. `math.FMA` protects final reconstruction
of the reported mean, including certain subnormal rounding cases. The kernel
never forms an unscaled energy that could overflow before ratio division. It
does **not** promise universally correctly rounded ACF coefficients, or
numerically PSD float64 Toeplitz matrices.

Input must be finite, non-nil and nonempty, with `0<=maxLag<n`. Error order is
invalid enum/negative lag, nil, empty, overlarge lag, nonfinite input, zero
energy, arithmetic overflow. Use `errors.Is` for `acf.ErrInvalidOption`,
`ErrNilInput`, `ErrEmptyInput`, `ErrNonFinite`, `ErrZeroVariance`, and
`ErrOverflow`. **Every error yields a nil Result.** No invalid sample is
silently omitted or imputed.

Time is `O(n*(maxLag+1))`, space `O(n+maxLag)`; a full-lag query is quadratic.
The input is read-only and never retained. Returned slices are detached and
caller-owned. Concurrent calls over unchanged input are safe; concurrent
caller mutation is not supported. ACF is a **whole-window fit**: appending an
observation can change every previous coefficient. Never report a historical
ACF as if a live controller knew the future window.

### 12.4. Integration decision tree

```text
Need timestamp cadence or a validity mask?
  -> series.Validate / Difference / LogReturns (no inferred gaps)
  -> choose complete valid fixed window

Need one-window dependence by exact sample-index lag?
  -> acf.ComputeDefault (centered common)
  -> inspect Values, PairCounts and the fitted window provenance

Need physical-zero raw second moments?
  -> acf.ComputeUncentered (Mean=0 is mode metadata)

Need pair-adjusted covariance ratios?
  -> acf.ComputeLagAdjusted (may exceed unit magnitude; not PSD)

Need an online causal feature at time t?
  -> series, or a separately fitted/updated causal model
  -> NOT the ACF of a window extending into the future

Need partial lag dependence and prediction variance?
  -> pacf.ComputeCentered (uses biased common-n autocovariance)
  -> NOT a confidence band, a p-value, or a spectral estimate

Need confidence intervals or a spectrum?
  -> separate inference/spectral methods with their own assumptions
  -> neither acf nor pacf claims these outputs
```

`stats` may independently summarize a fitted mean; `ols`/`ridge` residuals
may be examined for fixed-window dependence; `pca` scores may be inspected
without refitting heldout coordinates; `hmm.FilterStep` keeps a different,
causal inference contract. `dtw` aligns **two** time series, while ACF
compares a series against its own shifted values at *fixed* lags. The existing `pacf.ComputeCentered` uses its own biased/common-`n`
autocovariance and Durbin-Levinson recursion; it does not accept an ACF
result as input. The exact-arithmetic Gram property is not a machine
PSD certificate. See [`PACF.md`](PACF.md) for its independent contract.

For the mathematical Gram proof, explicit adjusted-estimator counterexample,
full error table, three executable workflows, independent-oracle strategy and
benchmark guidance, see [`docs/ACF.md`](ACF.md) and [`acf/doc.go`](../timeseries/acf/doc.go).

---

<a id="11u-pacf-foundations-partial-dependence-and-prediction-variance"></a>

<a id="tutorial-pacf-foundations-partial-dependence-and-prediction-variance"></a>

## 13. PACF Foundations: Partial Dependence and Prediction Variance

`pacf` estimates **partial** rather than ordinary autocorrelation over one
fully supplied scalar window. At lag `m`, it estimates the remaining linear
relationship between endpoints after accounting for shorter lags `1..m-1`.
It also reports the in-sample one-step linear prediction-error variance at
each order. This supports AR-order **screening**, not automatic ARIMA fitting,
forecast calibration, confidence intervals, or evidence of IID innovations.

### 13.1. Why lag conventions matter

A single sample origin and the **same divisor `n`** are used for all lags:

$$
\gamma_k=\frac{1}{n}\sum_{t=k}^{n-1}c_tc_{t-k}, \qquad
c_t=\begin{cases}x_t-\bar x,&\text{Center=true}\\ x_t,&\text{Center=false}.\end{cases}
$$

![Common-n PACF autocovariance](https://latex.codecogs.com/svg.image?%5Cgamma_k%3D%5Cfrac%7B1%7D%7Bn%7D%5Csum_%7Bt%3Dk%7D%5E%7Bn-1%7Dc_tc_%7Bt-k%7D)

This is compatible **mathematically** with `acf.CommonDenominator` and not
with `acf.LagAdjusted` (`n-k`). Unlike `acf.Options{}`, the zero
`pacf.Options{}` selects **uncentered lag zero only**. There is no hidden
automatic maximum lag; select `MaxLag` explicitly in `[0,n-1]`.

The common denominator gives an exact-arithmetic Toeplitz Gram matrix.
For a nonzero finite centered/raw window, the necessary finite systems are
positive definite in exact arithmetic; binary64 rounding can still cause a
conservative numerical `ErrSingular`. Never clamp a failed prediction
variance to a made-up epsilon.

### 13.2. Durbin-Levinson is not an ordinary ACF ratio at high lags

For order `m`, the new reflection coefficient is

$$
\kappa_m=\frac{\gamma_m-\sum_{j=1}^{m-1}a_{m-1,j}\gamma_{m-j}}
                  {V_{m-1}},\qquad
V_m=V_{m-1}(1-|\kappa_m|)(1+|\kappa_m|).
$$

The coefficients update as `a[m,j]=a[m-1,j]-kappa[m]*a[m-1,m-j]`.
Both reads must use the completed **previous** order: two disjoint
ping-pong arrays prevent the mirrored operand from being overwritten.
At lag one, `Values[1]=gamma[1]/gamma[0]` mathematically; at later lags
PACF differs from ordinary ACF. `PredictionVariance[m]` is an in-window
linear projection diagnostic in squared input units, not forecast
uncertainty or the probability of a future event.

```text
fixed chronological window
        |
choose Center and inclusive MaxLag
        |
common-n scaled autocovariance
        |
Durbin-Levinson, previous/next rows
        |
complete detached PACF and variance profile
        |
application chooses candidate order and holdout validation
```

### 13.3. Runnable vibration-memory screening

This example generates **synthetic**, reproducible vibration residuals
whose stable data-generating law is AR(2). The code knows those coefficients
only to construct a deterministic demonstration; `pacf` does not receive
them. The `3/sqrt(n)` cutoff is an **illustrative screening heuristic**, not
a p-value, confidence limit, or validated model-selection procedure.

```go
package main

import (
    "context"
    "fmt"
    "math"
    "math/rand"

    "github.com/lvlath/go/timeseries/pacf"
)

func main() {
    const samples = 8192
    const maxLag = 12

    source := rand.New(rand.NewSource(27))
    vibration := make([]float64, samples)
    for t := 2; t < len(vibration); t++ {
        vibration[t] = 0.6*vibration[t-1] - 0.2*vibration[t-2] + source.NormFloat64()
    }

    profile, err := pacf.ComputeCentered(context.Background(), vibration, maxLag)
    if err != nil {
        fmt.Println("PACF error:", err)
        return
    }

    screeningCutoff := 3 / math.Sqrt(float64(profile.Count))
    candidate := 0
    for lag := 1; lag <= maxLag; lag++ {
        if math.Abs(profile.Values[lag]) > screeningCutoff {
            candidate = lag
        }
    }
    gain := 100 * (1 - profile.PredictionVariance[2]/profile.PredictionVariance[1])
    fmt.Printf("samples=%d candidate=%d PACF(1)=%.3f PACF(2)=%.3f\n",
        profile.Count, candidate, profile.Values[1], profile.Values[2])
    fmt.Printf("order-2 in-window incremental variance reduction=%.1f%%\n", gain)
}
```

Output (Go 1.23.2 reference run on this deterministic fixture):

```text
samples=8192 candidate=2 PACF(1)=0.502 PACF(2)=-0.192
order-2 in-window incremental variance reduction=3.7%
```

The result is a **candidate**, not an automatically fitted AR(2) model.
To qualify a forecast model, fit candidate models only on training
observations, compare them on a later chronological holdout, and inspect
held-out residuals. See the complete
[`examples/pacf/main.go`](../examples/pacf/main.go) demonstration for a
training/holdout workflow using synthetic known-coefficient filtering.

### 13.4. API, failure and ownership laws

| Need | API | Contract point |
| :--- | :--- | :--- |
| Explicit mode and lag | `pacf.Compute(ctx,x,pacf.Options{MaxLag:L,Center:true})` | Canonical kernel, full result |
| Mean-adjusted dependence | `pacf.ComputeCentered(ctx,x,L)` | One full-window fitted mean |
| Physical-zero second moments | `pacf.ComputeUncentered(ctx,x,L)` | No fitted mean |
| One coefficient | `pacf.ComputeAtLag(ctx,x,m,true)` | Calculates full prefix through `m` |
| Independent result copy | `result.Clone()` | Both slices detached |
| Nil-safe result presence | `result.IsNil()` | `core.Nilable`-compatible typed nil |

A successful `Result` contains equally sized `Values` and
`PredictionVariance` slices indexed from zero through `L`, and `Count=n`.
`Values[0]` is exactly one; every published variance is strictly positive
and finite. Each slice is privately allocated and caller-owned.

Validation precedence is **context → nil input → empty input → lag range →
nonfinite observations → computation**. Nil context produces
`ErrInvalidOption`; a pre-canceled context returns `ctx.Err()`; zero
selected energy returns `ErrZeroVariance`, failed recursion returns
`ErrSingular`, and nonrepresentable numeric output returns `ErrOverflow`.
Use `errors.Is` for classification. Every failed canonical call returns
`nil` result, never a partial lag prefix. Independent calls can read the
same unchanged inputs concurrently; no caller mutation during Compute is
supported.

### 13.5. Cost and safe composition

For a window of `n` values and inclusive `L`, the direct pair scans and
recurrence cost **`O(n*(L+1)+L²)`** time and **`O(L+1)`** additional
memory, including both output slices. There is no FFT/Burg fallback and
no allocated `n`-sized normalized buffer. An O(n) lag-zero request is not
an O(1) shortcut; late lags are expensive.

The safe pipeline is:

```text
series.Validate (optional upstream fixed-cadence gate)
    -> stable historical train window
    -> acf.ComputeDefault (ordinary dependence, if needed)
    -> pacf.ComputeCentered (partial dependence / V_m)
    -> application-owned ARIMA order review and holdout test
    -> optional held-out residual PACF diagnostic
```

`acf` and `pacf` are independent numerical packages; the diagram does
not imply that `pacf` imports `acf` or that `arima.Fit` automatically
selects an order. See [`PACF.md`](PACF.md), [`../pacf/doc.go`](../timeseries/pacf/doc.go),
and [the PACF FAQ](FAQ_%26_TIPS.md#13t-pacf-faq---covariance-recurrence-and-safe-interpretation)
for the full mathematical and operational boundaries.

---

<a id="11a-paa-foundations-fractional-dimensionality-reduction"></a>

<a id="tutorial-paa-foundations-fractional-dimensionality-reduction"></a>

## 14. PAA Foundations: Fractional Dimensionality Reduction

`paa` compresses a uniformly sampled scalar sequence to `w` equal-duration cells **without dropping the non-divisible tail**. It is distinct from `series`: the latter validates timestamps and creates masks/ranges; PAA assumes the caller has already chosen a valid, uniformly sampled window. It is also distinct from `stats`: each output value is a spatially localized weighted average, not a single global batch statistic.

### Exact fractional overlap (not floor blocks)

Treat the input as a step function: observation `i` lives on `[i,i+1)`. The `j`th output cell lives on `[j*n/w,(j+1)*n/w)` and includes contributions weighted by each input interval's actual overlap.

```text
n = 5, w = 2

source index      0       1       2       3       4
source value      0       2       4       6       8
sample cells    |---0---|---2---|---4---|---6---|---8---|
                        exact split at t=2.5
PAA cells     |--------1.6--------|--------6.4--------|
                              ^
                          t = 2.5
local ranges  [0/2,5/2)            [5/2,10/2)
```

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/timeseries/paa"
)

func main() {
	observations := []float64{99, 0, 2, 4, 6, 8, 99}
	result, err := paa.TransformRange(observations, 1, 6, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("window=%d PAA=%.1f,%.1f boundary=%d/%d\n",
		result.OriginalLength, result.Values[0], result.Values[1],
		result.Segments[0].RightNumerator, result.Segments[0].Denominator)
	// Output: window=5 PAA=1.6,6.4 boundary=5/2
}
```

`TransformRange` validates `[start,end)` before slicing and publishes **local** coordinates measured from `start`. For a window that is already safe to index, `Transform(values[start:end],w)` is equivalent. `Means(values,w)` returns only detached means and discards the geometry; use the full `Result` whenever SAX segment boundaries or lower-bound scaling matter.

`n/w` is never rounded to an integer block length. An exact fixed-point weighted sum rounds only once at the end of each cell, which keeps large signed inputs finite when their convex average is representable. `w=n` gives a detached bit-preserving identity. Nil, empty, nonfinite and invalid segment count are distinct failures classified through `errors.Is`; all failures return a nil result.

**What this does not prove:** a general `LB_PAA <= DTW` bound. SAX's Euclidean lower-bound construction needs common input lengths, common segmentation and a separate quantization proof. See [`PAA.md`](PAA.md) and [`paa/example_test.go`](../timeseries/paa/example_test.go) for the full mathematical contract and executable regimes.

---

<a id="11b-sax-foundations-symbolic-words-and-euclidean-screening"></a>

<a id="tutorial-sax-foundations-symbolic-words-and-euclidean-screening"></a>

## 15. SAX Foundations: Symbolic Words and Euclidean Screening

`paa` represents a window by real-valued segment means; `sax` converts those means into **ordered, fixed-alphabet symbols** and supplies a compatible Euclidean lower bound. The reduced representation is useful for approximate candidate ranking, telemetry pattern exploration and external indexing, but quantization deliberately loses information. An identical SAX word never proves that two original series are identical.

### 15.1. How the pipeline changes the mathematical object

```text
Source time-series window of n finite uniformly sampled observations
                    │
           choose a coordinate system
             /                    \
Raw (preserve levels)       ZPopulation (window-local shape)
             \                    /
                 fractional PAA
               w equal-duration cells
                    │
           a-1 ordered thresholds
                    │
        w unsigned symbolic bin IDs
                    │
      Result: Symbols, n/w geometry,
      EncodingID, mean/std, optional PAA
                    │
       Euclidean MINDIST of compatible words
                    │
  approximate ranking ONLY - not a DTW pruning certificate
```

Every input interval contributes its complete overlap measure to the PAA. For `n=5, w=2`, `paa.Transform([0,2,4,6,8],2)` yields `[1.6,6.4]`: the middle sample is divided at the fractional boundary `t=2.5`, not discarded. SAX discretizes those same fractional averages. Each bin is half-open **on the right**: threshold equality enters the higher-index bin.

With `a=3`, breakpoints `[0,1]`, and `w=n=5`, the Raw vector `[-1,0,0.5,1,2]` yields symbols `[0,1,1,2,2]`. Binary search finds the first threshold strictly greater than each PAA value. The last symbol is `a-1`, including the upper tail.

### 15.2. What does MINDIST actually guarantee?

For compatible words from equally long input windows, let `gap_j` be the minimum separation of the two bins in segment `j`. Equal or adjacent bins have `gap_j=0`; separated bins use their nearest breakpoint endpoints. The reported distance is

$$
\mathrm{MINDIST}=\sqrt{\frac{n}{w}\sum_{j=0}^{w-1}gap_j^2}.
$$
![Symbolic Euclidean MINDIST formula](https://latex.codecogs.com/svg.image?%5Cmathrm%7BMINDIST%7D%3D%5Csqrt%7B%5Cfrac%7Bn%7D%7Bw%7D%5Csum_%7Bj%3D0%7D%5E%7Bw-1%7D%5Cmathrm%7Bgap%7D_j%5E2%7D)


In **exact arithmetic**, interval separation and Jensen's inequality establish

$$
\mathrm{MINDIST}\le D_{\mathrm{PAA}}\le D_{\mathrm{Euclidean}}(Q^*,C^*).
$$

`Q*` and `C*` are the source windows *after* their selected transformations; with `ZPopulation`, they are independently normalized, not the original Raw observations. Binary64 rounding is not by itself a directed-rounding certificate for certified Euclidean pruning. MINDIST is also **not a metric on symbolic words**: adjacent but different symbols can have zero separation.

Most importantly, **this proof does not apply to unrestricted DTW**. For `Q=[0,0,1]`, `C=[0,1,1]`, three segments and thresholds `[0.25,0.75]`, SAX MINDIST is `0.5` while unrestricted DTW has a zero-cost warping path. Never use `MINDIST>cutoff` to discard a DTW candidate. If SAX builds an approximate shortlist before `dtw.Align`, measure its retrieval `Recall@K` against exhaustive DTW on the same dataset.

### 15.3. A runnable infrastructure example: CPU saturation signatures

This small workload intentionally uses `Raw` with boundaries in **CPU percentage points**, not Gaussian Z-scores. The normal window is constant: `ZPopulation` with default `RejectConstant` would reject it, while `Raw` preserves the absolute load and enables comparison.

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/timeseries/sax"
)

func main() {
	baseline := []float64{35, 35, 35, 35, 35, 35, 35, 35}
	saturated := []float64{35, 35, 35, 35, 90, 90, 90, 90}

	policy := sax.Options{
		Segments:      4,
		Alphabet:      5,
		Normalization: sax.Raw,
		Breakpoints:   []float64{20, 40, 60, 80},
		BreakpointID:  "cpu-percent-v1",
	}
	encoder, err := sax.NewEncoder(policy)
	if err != nil {
		fmt.Println("policy:", err)
		return
	}
	reference, err := encoder.Encode(baseline)
	if err != nil {
		fmt.Println("baseline:", err)
		return
	}
	observation, err := encoder.Encode(saturated)
	if err != nil {
		fmt.Println("saturated:", err)
		return
	}
	bound, err := encoder.Mindist(reference, observation)
	if err != nil {
		fmt.Println("comparison:", err)
		return
	}
	fmt.Printf("reference=%v saturated=%v\n", reference.Symbols, observation.Symbols)
	fmt.Printf("symbolic Euclidean lower bound=%.0f\n", bound)

	// Output:
	// reference=[1 1 1 1] saturated=[1 1 4 4]
	// symbolic Euclidean lower bound=80
}
```

This `80` is a **lower bound on Raw Euclidean distance between two eight-sample windows**, not a percent utilization, a probability, or a certificate that DTW exceeds 80. The true Raw Euclidean distance here is `110`: four source observations differ by 55 percentage points. The example uses a synthetic trace; production monitoring requires validated sampling cadence and an alert policy supported by operational evidence.

### 15.4. Picking the policy and keeping results comparable

| Question | Choose | Why |
| :--- | :--- | :--- |
| Are amplitude and physical units the signal? | `Raw` + calibrated `Breakpoints` | No per-window rescaling; easier to audit threshold meaning. |
| Do offsets and amplitudes vary but shape matters? | `ZPopulation` + Gaussian | Per-window population fit emphasizes normalized shape. |
| Should an exactly constant normalized window be accepted? | Explicit `ZeroWord` | Emits a flagged degenerate result; all normalized coordinates become zero. |
| Do I need threshold diagnostics? | `ReturnPAA=true` | Publishes a detached PAA slice in the same transformed coordinates. |
| Do I compare many windows with one policy? | `sax.NewEncoder(opts)` reused | Immutable thresholds and `EncodingID`; per-call detached results. |
| Do source windows have differing `n`, `w`, `a`, or thresholds? | Do **not** compare with MINDIST | The geometric scale or symbolic meaning differs; `ErrIncompatible`. |

`Result.EncodingID` is a SHA-256 identifier of mathematical policy, not of input observations and not an authentication tag. The custom `BreakpointID` label is for human audit, not compatibility. `OriginalLength` is validated separately. `Result.IsNil` implements `core.Nilable` by checking pointer presence; it does not test whether manually edited fields remain valid.

For a full pipeline, validate timestamps with `series.Validate`, explicitly handle any gaps or invalid masks, select complete source-index windows using `series.WindowRanges`, encode with one immutable `sax.Encoder`, and optionally compare/index the resulting words. `series` does not fill missing slots. For DTW refinement, retain the **original windows**, not only their symbols; a shortlist is approximate until recall has been measured.

Read [`SAX.md`](SAX.md) for the formal bin-gap proof, canonical `EncodingID`, complete error-precedence table, numerical limits, benchmarking and examples. Five executed, application-oriented examples live in [`sax/example_test.go`](../timeseries/sax/example_test.go).

---

<a id="dtw-foundations"></a>

## 16. DTW Foundations: Alignment, Bounds and Exact Retrieval

The earlier graph comparison explains why temporal alignment is not graph routing. DTW compares ordered observations with an explicit local cost and a monotone warping path. A generic recurrence uses the minimum of the legal predecessor costs plus the current local cost; any step penalty and boundary convention belong to the selected options, not to a hidden default.

$$
D_{ij}=c(x_i,y_j)+\min\{D_{i-1,j-1},D_{i-1,j},D_{i,j-1}\}
$$

This is the unpenalized recurrence, not a replacement for the complete package contract. Choose a path/window, local cost and bounded output surface that agree with the intended query. Never silently map a missing slot into zero or compact a gap into adjacency. `Align` and `AlignMatrix` consume explicit sequences/matrices; preserve coordinate and feature-schema identity. The exact fixed-length squared-scalar top-K search has its own cost, tie, cutoff and witness laws; do not confuse it with arbitrary DTW or SAX's Euclidean MINDIST.

Run [alignment workflows](../examples/dtw_alignment_workflows.go) and [telemetry pattern retrieval](../examples/telemetry_pattern_retrieval.go). Read [DTW](DTW.md) and [DTW_SEARCH](DTW_SEARCH.md) for actual options and classifications. The TFSAX research gate below compares evidence against an exact oracle without claiming a production trend encoder or certified arbitrary-DTW pruning.

---

<a id="11v-tfsax-research-gate-exact-dtw-truth-sax-ranking-and-reproducible-evidence"></a>

<a id="tutorial-tfsax-research-gate-exact-dtw-truth-sax-ranking-and-reproducible-evidence"></a>

<a id="16-tfsax-research-gate-exact-dtw-truth-sax-ranking-and-reproducible-evidence"></a>

## 17. TFSAX Research Gate: Exact DTW Truth, SAX Ranking and Reproducible Evidence

The package [`github.com/lvlath/go/timeseries/tfsax`](../timeseries/tfsax/doc.go) is an intentionally **restricted research adapter**, not an additional implemented symbolic encoding. The title “TFSAX” is only a research label until a precise source-backed (or clearly original) representation, score, alphabet and independent reference encoder are specified. Neither a passing benchmark nor `Definition.Approved=true` activates missing mathematics.

<a id="161-three-distinct-notions-of-retrieval-completeness"></a>

### 17.1. Three distinct notions of retrieval completeness

A scientific search experiment must distinguish **what was executed**, **which candidates were examined**, and **whether the returned TopK is globally exact**. The current package implements:

```text
                  frozen candidate universe (N finite equal-length windows)
                           /                         \
                  ScanExact /                           \ PrepareSAXIndex
                           |                              |
                    full DTW over N                    SAX MINDIST sort
                           |                              |
                    exact TopK, ID ties             TopM exact-DTW refine
                           |                              |
                   Complete = true                 Complete = true
                   Exact    = true                 Exact    = false
                           \                            /
                            \-- strict Recall@K -------/
                                        |
                                family-local report
```

The underlying objective is `dtw.Align` with **absolute** local cost `|a-b|`, fixed endpoints and explicit Sakoe-Chiba radius. `window=-1` is unrestricted, `window=0` is diagonal only. Classical `sax.Encoder.Mindist` relates to compatible Euclidean representations; it is **not** a safe universal lower bound for this DTW objective. Therefore `SAXIndex.Search` returns exact DTW scores *within the heuristic shortlist*, but `Diagnostics.Exact=false` for the global corpus, even when measured recall happens to equal one.

`RetrievalResult.Complete` means the requested algorithm has finished; `Diagnostics.Exact` means mathematical completeness relative to the frozen exact target. They are not synonyms. An empty exact TopK makes `RecallAtK(...).Applicable=false` rather than a fabricated 100% success. Equal DTW costs break ties by the smaller numerical `CandidateID`.

<a id="162-executable-research-audit-industrial-sensor-patterns-without-any-json-input"></a>

### 17.2. Executable research audit: industrial sensor patterns without any JSON input

A rotating-equipment quality team may compare a library of 20 fixed-length vibration signatures against a new independent measurement. The fixed synthetic generator stands in for *authorized, timestamp-validated physical data*; it does not assert any real diagnostic threshold, defective-bearing identification or live predictive accuracy. We test the research API and the mathematics of result flags, rather than inventing a business decision.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/timeseries/tfsax"
)

func main() {
    corpus, err := tfsax.GenerateFamily(tfsax.FamilyWarp, 91, 20, 32)
    if err != nil { fmt.Println("corpus:", err); return }
    independent, err := tfsax.GenerateFamily(tfsax.FamilyWarp, 1091, 1, 32)
    if err != nil { fmt.Println("query:", err); return }
    query := tfsax.Query{Values: independent[0].Values, TopK: 3}

    exact, err := tfsax.ScanExact(context.Background(), corpus, query, 4)
    if err != nil { fmt.Println("exact:", err); return }
    shortlist, err := tfsax.ScanSAXWithOptions(
        context.Background(), corpus, query,
        tfsax.SAXSearchOptions{Window: 4, Shortlist: 10, Segments: 8, Alphabet: 8},
    )
    if err != nil { fmt.Println("SAX:", err); return }
    recall := tfsax.RecallAtK(shortlist.Candidates, exact.Candidates)
    fmt.Printf("exact=%t, SAX-exact=%t, recall-applicable=%t\n",
        exact.Diagnostics.Exact, shortlist.Diagnostics.Exact, recall.Applicable)
    // Output: exact=true, SAX-exact=false, recall-applicable=true
}
```

No external JSON plan is loaded or checked in. `DefaultProtocol`, `UnresolvedDefinition` and typed `Experiment` provide the in-memory run configuration for `RunAvailableComparison`. Keep optional `encoding/json` tags stable for the existing export/digest contract; they do not introduce a required file or third-party module.

<a id="163-train-only-statistics-require-raw-time-provenance"></a>

### 17.3. Train-only statistics require raw-time provenance

```text
Raw chronological data
       |
       +-- freeze Train -> Calibration -> Test BEFORE slicing
       |
       +-- validate gaps: purge >= window width
       |                  separation >= purge + horizon + embargo
       |
       +-- validate every WindowRecord.Support and LabelEnd
       |
       +-- FitIDs must be a subset of TrainIDs
       |
       +-- freeze fitting and representation parameters
       |
       +-- run independent heldout queries against frozen candidate universe
```

`ValidateSplit` only proves declared separation and disjoint IDs. `ValidateWindowRecords` also checks that each ID has one witness with its entire support and prediction-label endpoint within its raw partition. Neither routine can independently authenticate a dishonest importer or discover a global normalization model fitted earlier on Test; source timestamps and fit history must be retained by the application. Window-local SAX population Z normalization is explicitly part of SAX's encoding policy, not a fitted global train/test standardizer.

<a id="164-freeze-evidence-before-benchmarking-and-refuse-incomplete-claims"></a>

### 17.4. Freeze evidence before benchmarking, and refuse incomplete claims

Record `GeneratorVersion`, `rng.Factory.Version()`, original corpus/query hashes, query seed(s), immutable protocol thresholds, DTW band, SAX dimensions, benchmark environment, raw timing observations and memory measurements. Do **not** include volatile `DurationNS` in deterministic semantic hashes. `SAXIndex.IndexBytes()` measures only the ID+symbol payload; it excludes retained raw corpus, allocator overhead and resident memory and cannot justify a memory-benefit claim.

The engineering research gates are **zero certified false exclusions**, strict Recall@K **at least 0.99** on each predeclared non-adversarial family, missed-best **at most 0.01**, median speedup **at least 2×**, and measured index-memory ratio **at most 2×** the actual SAX baseline. Report each synthetic family, adversarial failures and the worst case; never optimize these criteria on the heldout Test set. These numbers are *acceptance targets*, not achieved results.

`RunAvailableComparison` currently produces **two arms only**. `Run` and `ScanLBConservative` refuse to claim four-arm completion or proven floating-point DTW pruning. Until a source-backed definition, independent encoder, certified lower bound and independently audited benchmark exist, production promotion remains **NOT ADMITTED**. See [`TFSAX.md`](TFSAX.md) for the mathematical restrictions, method matrix, resource equations and reproducible evidence checklist, [`tfsax/example_test.go`](../timeseries/tfsax/example_test.go) for executable stress cases, and [`examples/tfsax_go_only`](../examples/tfsax_go_only/main.go) for a completely file-free runnable comparison.

---

<a id="pivots-foundations"></a>

## 18. Pivots Foundations: Strict Extrema and Confirmation Time

For shoulders $L,R$, a strict high at $i$ is confirmed only at $j=i+R$ after the complete valid window has arrived:

$$
W=L+R+1,\qquad x_i>x_k\quad\text{for all }k\in[i-L,i+R],\ k\ne i.
$$

A trough reverses the inequality. Equal competitors suppress the event; no implicit tie winner or future padding exists. For the observed closes `[100,101,104,103,102]` with shoulders 2/2, the peak is at Index=2 and KnownAt=4, not 2. A mask of false at any point in that complete window precludes its confirmation. A gap consumes an original slot and resets the suffix.

`DetectResult` publishes sparse original-index events. A single-owner stream uses the same causal law; v1 state includes the required valid suffix and cursor. After a failure, continue only from the last committed state. A versioned snapshot is not source authentication. There is no flush that fabricates a right shoulder. Batch time is O(n+e), auxiliary space O(min(W,n)); streaming Push is amortized O(1), O(W) worst case.

Use [the package guide](PIVOTS.md) and [structure surveillance](../examples/market_structure_surveillance.go) for the preserved 24-slot replay with checkpoint, an independent strict-window oracle, and the joint causal event ledger. DoubleTurn directly consumes the same pivot stream but adds consecutive geometry and a separate later crossing. CandleShape is an independent finalized-bar measurement. Join every result at actual availability, not at a retrospective extremum index.

---

<a id="cusum-foundations"></a>

## 19. CUSUM Foundations: Frozen Baselines, Matured Losses and Transactional Replay

A pointwise limit on an error does not distinguish an isolated spike from a
persistent smaller bias. A two-sided CUSUM deducts an explicit allowance each
step and accumulates the remaining evidence in two nonnegative directions.
For a fixed baseline (Center, Scale), define the normalized observation and
rounded candidates:

$$
z_i=\mathrm{RN}_{64}((x_i-\mu_0)/\sigma_0),\qquad
p_i=\max(0,\mathrm{RN}_{64}(P+z_i-k)),\qquad
n_i=\max(0,\mathrm{RN}_{64}(N-z_i-k)).
$$

Each complete expression is rounded to nearest-even binary64. Compare both
finite candidates with h; Up is tested first and either crossing resets both
sums. `Event.Index` is the current absolute slot (not the onset of a shift),
and `Score` is the pre-reset rounded sum in normalized units. A false mask
occupies its original slot and resets both sums without inspecting its value.
There is no warm-up or hidden calibration. See [the numerical proof](CUSUM.md#3-mathematics-and-numerical-proof).

<a id="16a1-from-forecast-issue-to-an-admitted-loss"></a>

### 19.1. From forecast issue to an admitted loss

Suppose a load forecast is issued for a target two 15-minute slots later. We
monitor absolute error in MW, not the forecast itself or raw load level. Use a
separate, already matured training window to set Center and Scale; k and h are
selected before the monitored period. For a production implementation, the
actual target publication time (not merely its nominal horizon) determines
eligibility. Here the engineered target is released at its due slot except
for one declared missing label. Every missing slot remains on the grid.

```text
  issue i       target/release i+2
     │                  │
  forecast ──────────► paired absolute loss
                        │ original release-slot index + Valid
  earlier matured       │
  training losses ──► frozen Options
                        │
                        ▼
                   cusum.Analyze
                        │ Events + Final
                        ▼
               checkpoint / NewFromState
                        │
                   PushBatch suffix
                        │
              diagnostic review, not auto-retrain
```

The following complete example uses a small exactly calibrated training cohort:
losses [1,3] repeated have population mean 2 MW and population scale 1 MW.
These are explicit illustrative parameters, not recommended universal defaults.
In a fitted pipeline use `stats.SummarizePopulation` on eligible prior errors
and take the square root of its finite positive Variance, or another documented
baseline estimator. The example retains issue/target pairing and all 16
publication slots, checks exact expected events, and proves resumed chunk
parity on the fixture. A real calibration also evaluates held-out false alarms
and delay; passing this program is not statistical admission.

<!-- executable: tutorial-cusum-matured-loss -->
```go
package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/timeseries/cusum"
)

func run() error {
	const horizon, split = 2, 9
	ctx := context.Background()
	// Prior training errors were all available before publication slot zero.
	// Their population mean and scale are exactly 2 and 1 MW.
	opts := cusum.Options{Center: 2, Scale: 1, Allowance: 0.5, Threshold: 4}
	forecast := []float64{100, 102, 104, 106, 108, 110, 111, 113, 114, 112, 110, 109, 107, 106}
	actual := []float64{101, 105, 106, 108, 110, 115, 116, 118, 116, 116, 114, 111, 108, 108}
	loss := make([]float64, len(forecast)+horizon)
	valid := make([]bool, len(loss))
	for issue, prediction := range forecast {
		available := issue + horizon
		if issue == 8 { // This label is absent at the declared publication slot.
			loss[available] = math.NaN()
			continue
		}
		loss[available] = math.Abs(actual[issue] - prediction)
		valid[available] = true
	}

	whole, err := cusum.Analyze(ctx, loss, valid, opts)
	if err != nil {
		return err
	}
	first, err := cusum.Analyze(ctx, loss[:split], valid[:split], opts)
	if err != nil {
		return err
	}
	// The saved record is trusted locally; durable storage must bind source and model.
	stream, err := cusum.NewFromState(first.Final)
	if err != nil {
		return err
	}
	second, err := stream.PushBatch(ctx, loss[split:], valid[split:])
	if err != nil {
		return err
	}
	joined := append(first.Clone().Events, second.Events...)
	expected := []cusum.Event{{Index: 8, Side: cusum.Up, Score: 5}}
	if !slices.Equal(joined, expected) || !slices.Equal(joined, whole.Events) || second.Final != whole.Final {
		return errors.New("unexpected loss alarms or continuation")
	}
	for _, e := range joined {
		fmt.Printf("available=%d issued=%d side=%+d score=%.1f\n", e.Index, e.Index-horizon, e.Side, e.Score)
	}
	fmt.Printf("checkpoint=%d final=%d P=%.1f N=%.1f\n", first.Final.Next, second.Final.Next, second.Final.Positive, second.Final.Negative)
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
available=8 issued=6 side=+1 score=5.0
checkpoint=9 final=16 P=0.5 N=0.0
```

The alarm becomes available at slot 8, not slot 6 when the forecast was issued.
Initial unavailable slots 0 and 1 and the missing target at slot 10 remain in
the grid. The two later elevated errors do not bridge the gap. Down on an
absolute error stream can indicate improvement relative to the fixed baseline;
it does not prove that a retrained model would perform better.

<a id="16a2-choose-the-public-surface-and-continuation-boundary"></a>

### 19.2. Choose the public surface and continuation boundary

| Need | API |
| --- | --- |
| Event ledger only | `Detect` |
| Events plus silent accumulated evidence | `Analyze` |
| Already standardized inputs | `AnalyzeStandardized` (Center=0, Scale=1) |
| Real-time finalized observations | `New` + `Stream.Push` |
| Transactional ingestion of a complete packet | `Stream.PushBatch` |
| Resume a trusted saved state | `NewFromState`, or `New(expected)` + `Restore` |
| Independent result ownership | `Result.Clone`; `Result.IsNil` checks pointer presence |

Check errors before consuming any output. A successful empty result has a
non-nil empty event slice; failed batches return nil and no partial events.
A failed scalar Push leaves that slot unconsumed, whereas a failed PushBatch
rejects the entire chunk including earlier provisional events. Use the same
original slots for retry. `Final.Next` is an absolute index, not a count of
valid observations or a broker offset. Preserve the exact v1 State, source
revision, expected options, horizon, units and committed event cursor in a
trusted outer envelope. One owner serializes all stream operations. For changed
baseline options start a new stream; for corrected history replay from a
verified earlier checkpoint. Neither rollback nor state validation provides
exactly-once external delivery.

<a id="16a3-connect-evidence-not-incompatible-indices"></a>

### 19.3. Connect evidence, not incompatible indices

For a market pipeline, run `series.LogReturns` on contiguous positive finite
closes, retain its `Values` and `Valid`, and explicitly map each contiguous
run back to the original grid. A return crossing a missing close is unavailable;
CUSUM must see the false slot rather than a compressed return series. Do not
pass NaN prices to LogReturns or assume it accepts a validity mask. Fit baseline
in matching units on previous training observations. A prior ATR in price units
cannot directly normalize fractional returns. At decisions join independent
CandleShape geometry only when Valid and Defined and final OHLC is available;
join Pivots at KnownAt and DoubleTurn at BreakAt, not at an earlier geometric
pivot. CUSUM events join at their current Index mapped to actual availability.
No Go dependency on those packages is implied.

To choose k/h, measure stationary false-alarm frequency, censored first-alarm
run length, known-shift delay and eligible coverage on train/validation data;
freeze the selection before held-out evaluation. An h of 4 is not a probability
or confidence level. For model monitoring compare paired matured losses and
alarm metrics separately. For exact numerical boundary cases and the complete
failure/ownership law read [CUSUM.md](CUSUM.md); for diagnosis use
[CUSUM FAQ](FAQ_%26_TIPS.md#cusum-faq). Run the five
[examples](../timeseries/cusum/example_test.go) and the self-verifying standalone program:

```sh
go test ./cusum -run '^Example' -count=1
go run ./examples/verify.go -only quality -repeat
```

---

<a id="11c-ols-foundations-stable-qr-regression-and-frozen-prediction"></a>

<a id="tutorial-ols-foundations-stable-qr-regression-and-frozen-prediction"></a>

<a id="17-ols-foundations-stable-qr-regression-and-frozen-prediction"></a>

## 20. OLS Foundations: Stable QR Regression and Frozen Prediction

`ols` is the next layer after `matrix` and `stats` when the question is no longer
"what is the variance?" or "how do I solve a linear system?" but **"which
linear factor coefficients explain this response, and how do I reuse the fitted
model on future observations?"** It turns an explicit numerical design into
an independently owned, original-unit `Model` and a `FitResult` containing
rank, SSE, and a QR condition diagnostic. It does **not** promise causal
identification or automatic significance tests.

<a id="171-from-training-rows-to-a-fitted-physical-model"></a>

### 20.1. From training rows to a fitted physical model

```text
  timestamped telemetry / financial factor observations
                         |
             caller validates timestamps,
               feature order and masks
                         |
         train X[n x p] + response y[n]          heldout X[h x p]
                         |                              |
                   ols.Fit(...)                         |
                         |                              |
     explicit intercept or strict zero-origin basis     |
                         |                              |
        optional stats population train scales          |
                         |                              |
                 pivoted Householder QR                 |
                         |                              |
               full-rank acceptance gate                |
                         |                              |
            physical beta[j] and intercept b            |
                         |                              |
                immutable ols.Model --------------------+
                         |                              |
                   training SSE                 Model.Predict(heldout)
                         |                              |
                QR kappa_1(R)                   no heldout refit or drift
```

OLS minimizes `sum((y[i]-b-sum(x[i,j]*beta[j]))²)`. Let `q=p+1` when
fitting an intercept, otherwise `q=p`: **training needs `p>=1`, `n>=q`, and
rank=q**. The design is solved by `matrix.SolveLeastSquares` with a
column-pivoted Householder QR factor, not by inverting `XᵀX`. The latter
squares the spectral condition number for a full-rank design and is not an
acceptable production shortcut.

There are two crucial scaling laws:

* **Intercept enabled:** always use an explicit ones column and training
  centering; optionally divide predictors by `stats` population scales.
  Convert the QR solution back to physical slopes and intercept.
* **`NoIntercept=true`:** never center. Optional standardization uses
  `x/scale` only, so `b` remains exactly `+0` even with changed holdout
  feature distributions.

`stats.UnitScaleConstant` gives constant training columns unit scale rather
than silently dropping them. QR still rejects a constant predictor alongside
an intercept when it makes the design rank-deficient. A nonzero constant
predictor without an intercept may form a legitimate rank-one design.

<a id="172-a-small-executable-calibration-pipeline"></a>

### 20.2. A small executable calibration pipeline

The six measurements below contain pressure in bar, temperature in Celsius,
and the voltage measured from a compensated transducer. Scaling is learned
**only on these six training rows**. The later pressure/temperature pair is
never part of the fit.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/numeric/matrix"
    "github.com/lvlath/go/ml/ols"
)

func main() {
    train, err := matrix.NewDense(6, 2)
    if err != nil {
        fmt.Println("allocate:", err)
        return
    }
    if err = train.Fill([]float64{
        5, 20,
        10, 27,
        15, 22,
        20, 31,
        25, 19,
        30, 29,
    }); err != nil {
        fmt.Println("training matrix:", err)
        return
    }
    measured := []float64{1.22, 1.78, 2.25, 2.86, 3.18, 3.78}

    fit, err := ols.FitStandardized(context.Background(), train, measured)
    if err != nil {
        fmt.Println("fit:", err)
        return
    }
    beta, intercept := fit.Model.Coefficients()
    fmt.Printf("gain=%.3f V/bar, drift=%.3f V/C, rank=%d\n",
        beta[0], beta[1], fit.Rank)

    heldout, err := matrix.NewDense(1, 2)
    if err != nil {
        fmt.Println("allocate holdout:", err)
        return
    }
    if err = heldout.Fill([]float64{12, 26}); err != nil {
        fmt.Println("holdout matrix:", err)
        return
    }
    forecast, err := fit.Model.Predict(context.Background(), heldout)
    if err != nil {
        fmt.Println("predict:", err)
        return
    }
    fmt.Printf("intercept=%.3f V; forecast=%.3f V\n", intercept, forecast[0])
}
```

The returned `beta` is a detached copy in **original feature units**: volts
per bar and volts per degree Celsius. The returned intercept is volts.
Repeated inference reads the frozen model and allocates a new output slice;
mutating `beta` after the call cannot change later predictions.

<a id="173-choosing-a-regression-entry-point"></a>

### 20.3. Choosing a regression entry point

| Need | Public API | Important limitation |
| --- | --- | --- |
| Unscaled affine calibration | `ols.FitDefault` | Centered design still uses explicit intercept |
| Scaled multi-factor regression | `ols.FitStandardized` | Train population scales only; returned coefficients are physical |
| Mandatory zero output at zero inputs | `ols.FitThroughOrigin` | No hidden centering; intercept **exactly zero** |
| Zero-origin with unequal feature scales | `ols.FitThroughOriginStandardized` | Scale-only transform; no intercept drift |
| Custom relative rank selection | `ols.Fit(ctx,x,y,ols.Options{...})` | Rank tolerance is not Ridge regularization |

Unlike `matrix.SolveLeastSquares`, `ols` automates the statistical design and
original-unit parameter mapping. Unlike `stats.FitStandardizer`, it fits
coefficients against a separate `y` vector. The returned SSE is the **sum** of
squared training residuals, not a confidence interval or an out-of-sample
score; `ConditionEstimate` is the QR `kappa_1(R)` for the transformed design,
not a statement about the raw input matrix's `kappa_2`.

For full mathematics, error precedence, rank counterexamples, numerical
limits, and five operational `// Output:` examples, continue to
[`OLS.md`](OLS.md), [`ols/doc.go`](../ml/ols/doc.go), and
[`ols/example_test.go`](../ml/ols/example_test.go).

---

<a id="11d-ridge-foundations-correlated-factors-wide-matrices-and-numerical-preconditioning"></a>

<a id="tutorial-ridge-foundations-correlated-factors-wide-matrices-and-numerical-preconditioning"></a>

<a id="18-ridge-foundations-correlated-factors-wide-matrices-and-numerical-preconditioning"></a>

## 21. Ridge Foundations: Correlated Factors, Wide Matrices and Numerical Preconditioning

`ridge` is appropriate when a linear response depends on **related or redundant predictors** and the application explicitly accepts the bias introduced by L2 shrinkage to reduce coefficient instability. It does not make time-series observations independent, remove leakage, or select a regularization strength automatically. Unlike `ols`, it admits a wide `n × p` feature matrix with `p>n`, provided the *augmented* QR problem is numerically accepted.

<a id="181-what-is-being-minimized"></a>

### 21.1. What is being minimized?

![Normalized ridge objective](https://latex.codecogs.com/svg.image?%5Cfrac%7B%5Cmathrm%7BSSE%7D%7D%7B2n%7D%2B%5Cfrac%7B%5Clambda%7D%7B2%7D%5C%7C%5Ctheta%5C%7C_2%5E2)

Here `n` is the number of training observations, `theta` is the **optimization-coordinate** slope vector, and `Lambda` is finite and strictly positive. The free intercept is never penalized. The extra `p` penalty rows of the canonical least-squares system implement exactly this objective:

```text
  original observations                         p penalty rows
  ┌─────────────────────────────────┐          ┌────────────────────────┐
  │ ones | (X - trainMean)/scale    │          │ zero | sqrt(nλ) * I_p  │
  └─────────────────────────────────┘          └────────────────────────┘
                 n × (p+1)                               p × (p+1)

  with a free intercept:
    A = [1, Z; 0, sqrt(nλ) * I_p]
    yAug = [observed y; zero_p]
    SSE(A*c,yAug) = SSE(original observations) + nλ||theta||²
```

If `NoIntercept=true`, there is **no column of ones**, the physical intercept is exactly zero and the preprocessing is **scale-only** (`x/scale`, never `(x-mean)/scale`). The population standard deviation uses `DDOF=0`; constant training columns are retained with scale one. Calling `ridge.Fit` with `Lambda=0` is always `ErrInvalidOption`, not a request to route into the OLS package.

<a id="182-why-is-a-safe-penalty-weight-not-enough"></a>

### 21.2. Why is a safe penalty weight not enough?

With two observations `X=[1,2]`, `y=[1,2]`, `NoIntercept=true`, and `Lambda=1e100`, the **correct** coefficient is `5/(5+2*Lambda)≈2.5e-100` - exceptionally small but nonzero. Forming `sqrt(n*Lambda)` through the naive floating multiplication can overflow at high Lambda, but even `sqrt(n)*sqrt(Lambda)` alone does not eliminate Householder cancellation: original observation rows placed before a much larger penalty row can lose the tiny `Qᵀ*y` projection and produce `-0`.

The fitted QR input is an *exactly equivalent system* that performs three deterministic operations:

1. Place all `p` **zero-response penalty rows first**, followed by the real observation rows (an orthogonal row permutation).
2. Put penalized slope columns **before** the optional unpenalized intercept column.
3. Divide each slope column by its maximum absolute augmented entry, and divide the intercept by `sqrt(n)`. Undo these positive column divisors **after** the solve.

The independent ordinary least-squares minimization remains `matrix.SolveLeastSquares`; no Gram matrix, OLS fallback, or hidden increase in Lambda is introduced. The trained penalty is computed from recovered `theta`, **not** the temporary QR coordinates `gamma` or public physical-unit slopes after `Standardize=true`.

```text
Canonical A_aug, y_aug                 Stable QR representation
───────────────────────              ───────────────────────────
 original y rows                      p penalty rows, RHS zero
 p diagonal penalty rows    ────>     n original rows, RHS y
 intercept column first               slopes first; intercept last
 raw column magnitudes                positive column equilibration

       matrix.SolveLeastSquares(ctx, A_QR, y_QR, options)
                               │
                    gamma_j / divisor_j
                               │
                      theta and intercept
                               │
                  beta_j = theta_j / scale_j
                               │
                immutable Model + SSE + Penalty + Objective
```

Very small Lambda can still fail the **numerical** rank cutoff, and extremely disparate features can lose representability even under preconditioning. That must return the appropriate sentinel; the package does not invent a stronger numerical guarantee than the QR backend supports. See [`RIDGE.md`](RIDGE.md#2-proving-the-augmented-least-squares-equivalence) for the proof.

<a id="183-a-runnable-correlated-factor-stress-scenario"></a>

### 21.3. A runnable correlated-factor stress scenario

The following synthetic data contain two perfectly duplicated factor columns. Plain OLS would not identify separate slopes, whereas positive-Lambda Ridge has a unique accepted regularized solution. The heldout observation is not used when fitting feature scales.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/numeric/matrix"
    "github.com/lvlath/go/ml/ridge"
)

func main() {
    x, err := matrix.NewDense(6, 3)
    if err != nil { fmt.Println("allocate:", err); return }
    // Feature columns: correlated demand indexes, and capacity utilization (%).
    if err = x.Fill([]float64{
        -2, -2, 38,
        -1, -1, 45,
         0,  0, 51,
         1,  1, 56,
         2,  2, 64,
         3,  3, 70,
    }); err != nil { fmt.Println("training:", err); return }
    responses := []float64{80, 83, 87, 91, 95, 99} // Demand, MWh.

    fit, err := ridge.FitStandardized(context.Background(), x, responses, 0.2)
    if err != nil { fmt.Println("fit:", err); return }

    upcoming, err := matrix.NewDense(2, 3)
    if err != nil { fmt.Println("allocate future:", err); return }
    if err = upcoming.Fill([]float64{4, 4, 73, -3, -3, 35}); err != nil {
        fmt.Println("future:", err)
        return
    }
    predicted, err := fit.Model.Predict(context.Background(), upcoming)
    if err != nil { fmt.Println("predict:", err); return }
    slopes, _ := fit.Model.Coefficients()
    fmt.Printf("features=%d scenarios=%d monotone=%t\n",
        len(slopes), len(predicted), predicted[0] > predicted[1])
    fmt.Printf("SSE=%.2f penalty=%.2f objective=%.2f\n",
        fit.ResidualSumSquares, fit.Penalty, fit.Objective)
}
```

This intentionally prints its diagnostics rather than treating them as calibrated confidence intervals. In an actual deployment, a separate chronological holdout or a live sensor validation program is required; the six training samples alone cannot support an accuracy claim.

<a id="184-ols-ridge-and-numerical-matrix-qr-are-not-interchangeable"></a>

### 21.4. OLS, Ridge and numerical matrix QR are not interchangeable

| Question | `ols` | `ridge` | `matrix.SolveLeastSquares` |
| --- | --- | --- | --- |
| Objective | Minimize original-unit SSE | Minimize `SSE/(2n) + Lambda*norm(theta)^2/2` | Minimize RHS residual for a supplied matrix |
| Penalty strength | None | Finite, strictly positive, caller-chosen | No automatic penalty |
| Duplicated predictors | Rejected by full-rank QR | Accepted if augmented numerical rank passes | Depends on supplied design rank |
| `p>n` original features | Rejected by shape for an OLS fit | Allowed after p penalty rows | Original wide QR input rejected |
| Intercept | Optional and unpenalized by nature | Optional and explicitly unpenalized | Caller must construct any intercept |
| Physical Model | Frozen original-unit slopes | Frozen original-unit slopes | Generic solution Matrix |
| Model diagnostics | SSE and QR condition estimate | SSE, slope Penalty, normalized Objective | Rank, original-coordinate residuals, condition estimate |

Both regression packages use `stats` population scaling and `matrix` QR; neither performs automatic cross-validation or IID statistical inference. An internal shared helper should be introduced only when its numeric, ownership and error contracts are provably identical, not simply because the public signatures look similar.

For six executable examples with real decision workflows (chronological macro holdout, optical spectroscopy, seasonal AR(12), strict-origin detector, single-standard insufficiency and extreme-Lambda shrinkage), read [`ridge/example_test.go`](../ml/ridge/example_test.go). The independent multi-factor command-line experiment is [`examples/ridge/main.go`](../examples/ridge/main.go).

---

<a id="11e-pca-foundations-certified-covariance-factors-and-frozen-inference"></a>

<a id="tutorial-pca-foundations-certified-covariance-factors-and-frozen-inference"></a>

<a id="19-pca-foundations-certified-covariance-factors-and-frozen-inference"></a>

## 22. PCA Foundations: Certified Covariance Factors and Frozen Inference

`stats` tells us what each feature's population spread is; `matrix` forms the covariance and supplies a symmetric eigensolver; `pca` turns those primitives into an **immutable fitted orthogonal transform**, freezes a two-part covariance center, and checks whether its scaled eigenspectrum can be trusted.

<a id="191-two-frozen-origins-not-one-rounded-mean"></a>

### 22.1. Two frozen origins, not one rounded mean

Training observations form `X` with `n>=2` rows and `d>=1` features. With
`Standardize=true`, `stats.FitStandardizer` fits population deviations
(`DDOF=0`, `stats.RejectConstant`) and produces the prepared matrix `A`.
Without standardization `A=X`. The covariance then centers these **prepared
binary64 observations**, not the unrounded hypothetical real-number values:

$$
A=(X-\mu_{\mathrm{stats}})\oslash s,\quad
c=\mathrm{mean}_{train}(A),\quad
U=A-c,\quad C=\frac{1}{n-1}U^\mathsf{T}U.
$$

`pca.Model` freezes `muStats`, `s`, and the distinct covariance center `c` as
an anchor plus high/low mean displacement. An ordinary rounded float64 mean
cannot represent `base+g/2` for two adjacent values `base=2^450` and
`base+g`; naive `x-roundedMean` gives scores `[0,g]` instead of the
correct `[-g/2,+g/2]`. The composite center fixes this without changing
`matrix.Covariance` or refitting on a future batch.

New observations always use `Z=(Anew-c)*Vk`. Reconstruction first adds `c`
and only then reverses population scaling. The covariance denominator remains
`n-1` regardless of the fitted scale's `DDOF=0` convention.

<a id="192-rank-verification-and-two-different-failure-causes"></a>

### 22.2. Rank, verification, and two different failure causes

`CovarianceEigen` uses `matrix.Covariance` and `matrix.EigenSym`. Before computing a row-sum infinity norm or invoking Jacobi, it scales the covariance by an exact binary exponent `E` so that `Cs=Ldexp(C,-E)` has bounded entries. Jacobi receives a checked `50*d*d` default rotation budget and a norm-scaled absolute pivot threshold in the scaled coordinates. The adapter then independently verifies orthonormality and `Cs*v=lambdaScaled*v` against the **original scaled snapshot**, restores eigenvalues with `Ldexp(lambdaScaled,E)`, and never forms the potentially overflowing scale `2^E` as a float. When the solver exhausts rotations, `ErrNotConverged` retains `matrix.ErrMatrixEigenFailed`; when it returns an inaccurate eigenbasis, `ErrNumerical` refuses publication. Materially negative eigenvalues are never blindly clipped, and `ThinSVD` immediately returns `ErrUnsupportedSolver`.

Numerical rank counts `lambda > tau*lambdaMax`, where `tau=epsilon*max(n,d)` by default. `Components=0` selects that rank; a positive request exceeding rank fails. PCA covariance conditioning can be substantially worse than a direct SVD: never loosen tolerances to force high-condition data into an apparently full-rank result.

<a id="193-what-the-result-means"></a>

### 22.3. What the result means

`FitResult.Model` privately owns population means/scales, composite covariance centers and the `d×k` loading matrix; its public diagnostic slices are detached. `Model.Components()` returns a **copy**, not a writable model view. `Model.Transform(ctx,holdout)` gives `holdoutRows×k` scores; `InverseTransform` and `Reconstruct` return original-unit approximations.

`ExplainedVarianceRatio[i]` divides retained eigenvalue `i` by the **complete** accepted spectrum. The returned ratios do not automatically sum to one when dimensions are discarded. `ReconstructionResidual` is the **training Frobenius norm in prepared coordinates**, not a forecast score or an industrial alarm threshold:

$$
\lVert U-UV_kV_k^\mathsf{T}\rVert_F^2\approx(n-1)\sum_{j>k}\lambda_j.
$$

Repeated-eigenvalue eigenspaces have nonunique bases. Compare `Vk*Vk^T` across implementations if `k` retains the **whole** repeated subspace; comparing individual loading signs is not a valid cross-solver oracle.

<a id="194-a-complete-frozen-inference-example"></a>

### 22.4. A complete frozen-inference example

The deliberately rank-one training rows below represent three temperature-related sensor channels whose calibrated signals move together. This is a **small ownership-law example**, not a substitute for the full industrial and financial scenarios linked below.

```go
package main

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/ml/pca"
)

func main() {
	ctx := context.Background()
	train, err := matrix.NewDense(5, 3)
	if err != nil {
		fmt.Println("allocate:", err)
		return
	}
	if err = train.Fill([]float64{
		20, 30, 40,
		22, 32, 42,
		24, 34, 44,
		26, 36, 46,
		28, 38, 48,
	}); err != nil {
		fmt.Println("training:", err)
		return
	}

	fit, err := pca.FitWithComponents(ctx, train, 1)
	if err != nil {
		fmt.Println("fit:", err)
		return
	}

	holdout, err := matrix.NewDense(1, 3)
	if err != nil {
		fmt.Println("allocate holdout:", err)
		return
	}
	if err = holdout.Fill([]float64{32, 42, 52}); err != nil {
		fmt.Println("holdout:", err)
		return
	}
	scores, err := fit.Model.Transform(ctx, holdout)
	if err != nil {
		fmt.Println("transform:", err)
		return
	}
	reconstructed, err := fit.Model.InverseTransform(ctx, scores)
	if err != nil {
		fmt.Println("inverse:", err)
		return
	}
	score, err := scores.At(0, 0)
	if err != nil {
		fmt.Println("score:", err)
		return
	}
	restored, err := reconstructed.At(0, 0)
	if err != nil {
		fmt.Println("restored:", err)
		return
	}
	fmt.Printf("rank=%d scores=%dx%d restored=%dx%d\n",
		fit.Rank, scores.Rows(), scores.Cols(),
		reconstructed.Rows(), reconstructed.Cols())
	fmt.Printf("heldout-offset-preserved=%t recovered-channel=%t\n",
		math.Abs(score) > 1, math.Abs(restored-32) < 1e-8)
	// Output:
	// rank=1 scores=1x1 restored=1x3
	// heldout-offset-preserved=true recovered-channel=true
}
```

A one-row holdout batch does not have its own learned center: the nonzero score retains the displacement from the **training** mean. Output values are tested through stable invariants rather than fragile signs or exact floating-point digits.

<a id="195-an-operational-pipeline-fault-review-without-leakage"></a>

### 22.5. An operational pipeline: fault review without leakage

```text
healthy train  -> pca.FitWithComponents(k=2) -> frozen Model
healthy calibrate -> Model.Reconstruct -> calibrate SPE threshold
heldout normal -> Model.Reconstruct -> residual <= threshold?
heldout suspect -> Model.Reconstruct -> residual > threshold? -> maintenance review
```

When all vibration sensors use mm/s RMS, squared reconstruction errors have consistent `(mm/s)^2` units. Mixed pH, temperature and conductivity readings **do not** have a meaningful unweighted raw SPE; use separate calibrated physical-channel checks or justified dimensionless weighting. PCA identifies deviation from a learned subspace, not its physical root cause or safe machine-action policy.

The complete executable stories in [`pca/example_test.go`](../ml/pca/example_test.go) show chronological bond-curve holdout and rate stress, turbine SPE threshold calibration, 12-lead ECG clean-reference RMSE, electrical-feeder compression and mixed-unit water treatment. The runnable CLI scenario is [`examples/pca/main.go`](../examples/pca/main.go). The full public contract and failure taxonomy are in [`PCA.md`](PCA.md).

---

<a id="11t-lstm-foundations-frozen-ifgo-inference-and-masked-streaming"></a>

<a id="tutorial-lstm-foundations-frozen-ifgo-inference-and-masked-streaming"></a>

<a id="20-lstm-foundations-frozen-ifgo-inference-and-masked-streaming"></a>

## 23. LSTM Foundations: Frozen IFGO Inference and Masked Streaming

`github.com/lvlath/go/ml/lstm` runs **one frozen, single-layer, forward LSTM**
on previously imported `float64` weights. It is the low-level inference
counterpart to training frameworks: the package evaluates recurrent features
without training weights, choosing network architecture, fitting a normalizer,
or producing a calibrated classification or forecast. Model selection belongs
to the caller; a simple ARIMA, HMM or static regression baseline may be more
appropriate for many workloads.

<a id="201-the-contract-starts-with-the-weight-layout"></a>

### 23.1. The contract starts with the weight layout

A `Weights` value contains `Input[4H,D]`, `Recurrent[4H,H]`, a single
already-combined `Bias[4H]` and `Hidden=H>=1`. Four contiguous H-row blocks
are **i, f, g, o**, matching PyTorch's `weight_ih_l0`, `weight_hh_l0` and
`bias_ih_l0+bias_hh_l0`. `Import` checks finiteness and shapes, snapshots
all weights and returns an immutable Model with a canonical SHA-256 ID.

```text
row block       gate              activation
[0, H)          input (i)         sigmoid
[H, 2H)         forget (f)        sigmoid
[2H, 3H)        candidate (g)     tanh
[3H, 4H)        output (o)        sigmoid

Current features x[t] --------+----> [Wx + Uh + b] ----> i, f, g, o
Previous hidden h[t-1] -------+                            |
Previous cell   c[t-1] ------------------------------------+
                                                           |
                              c[t] = f*c[t-1] + i*g        |
                              h[t] = o*tanh(c[t]) <--------+
```

The affine expression must be validated **before** sigmoid/tanh are
considered: an overflowed dot product is `ErrOverflow`, not a legitimately
saturated gate. Normal arithmetic uses fixed-order compensated reductions;
extreme finite products and near-`MaxFloat64` boundaries use exact-rational
classification to avoid hiding mathematically unrepresentable values.

<a id="202-rectangular-batches-do-not-imply-equal-length-sessions"></a>

### 23.2. Rectangular batches do not imply equal-length sessions

The input is a flat batch-first `Tensor3` with `[B,T,D]` geometry and offset
`(b*T+t)*D+d`. `lengths=nil` activates every timestep. Otherwise a B-element
mask marks each row's valid prefix; all later cells are padding. Padding
**never advances** either hidden or cell state. When the caller requests a
sequence, the masked positions are **exactly zero**, not the final hidden
feature repeated. All input values, including padded cells, must be finite.

`Result.Final` holds **both** `[B,H]` state matrices and a `ModelID` matching
the model. `InferFinal` suppresses the `Sequence` allocation;
`InferSequence` emits `[B,T,H]`; `InferDefault` uses all timesteps and
zero initial state. Each of these calls is a wrapper over the same `Infer`.
The returned matrices and slices are detached and independently caller-owned.

For a stream, pass the first result to `InferChunk`. If a session has global
valid length `L`, chunk start `s` and chunk width `C`, the local mask is
`min(C, max(0, L-s))`, computed separately for each batch row. Keeping the
same transitions in chronological order gives bitwise full/chunk equality
of the Go kernel's hidden and cell states for identical backend/inputs.
A PyTorch CPU reference is instead tested at an explicit numeric tolerance:
there is **no** universal bitwise guarantee across backend implementations.

<a id="203-runnable-two-pump-sensor-packet-replay"></a>

### 23.3. Runnable two-pump sensor-packet replay

Two independent pumps upload four normalized vibration samples each, but
only three readings from pump A and one from pump B have passed the external
sampling-quality gate. The model coefficients are synthetic and illustrate
*state evolution*, not calibrated fault probabilities. The program runs one
rectangular batch, then the same data as two chunks (`T=2+2`), comparing
both hidden **and** cell states at the binary64 bit level.

```go
package main

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/ml/lstm"
	"github.com/lvlath/go/numeric/matrix"
)

func main() {
	inputWeights, err := matrix.NewDense(4, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	if err = inputWeights.Fill([]float64{0.10, -0.20, 0.40, 0.05}); err != nil {
		fmt.Println(err)
		return
	}
	recurrentWeights, err := matrix.NewDense(4, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	if err := recurrentWeights.Fill([]float64{0.02, 0.01, -0.03, 0.04}); err != nil {
		fmt.Println(err)
		return
	}
	model, err := lstm.Import(lstm.Weights{
		Input: inputWeights, Recurrent: recurrentWeights,
		Bias: []float64{0.03, 0.08, 0.05, 0.01}, Hidden: 1,
	})
	if err != nil {
		fmt.Println(err)
		return
	}

	ctx := context.Background()
	fullInput := lstm.Tensor3{
		Batch: 2, Time: 4, Features: 1,
		Data: []float64{0.10, 0.15, 0.20, 0, 0.34, 0, 0, 0},
	}
	full, err := model.InferSequence(ctx, fullInput, []int{3, 1}, nil)
	if err != nil {
		fmt.Println(err)
		return
	}

	// Batch-first chunk arrays contain both pump rows in their own time order.
	first, err := model.InferFinal(ctx, lstm.Tensor3{
		Data: []float64{0.10, 0.15, 0.34, 0}, Batch: 2, Time: 2, Features: 1,
	}, []int{2, 1}, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	last, err := model.InferChunk(ctx, lstm.Tensor3{
		Data: []float64{0.20, 0, 0, 0}, Batch: 2, Time: 2, Features: 1,
	}, []int{1, 0}, first, lstm.Options{})
	if err != nil {
		fmt.Println(err)
		return
	}

	sameBits := true
	for pump := 0; pump < 2; pump++ {
		for _, pair := range [][2]matrix.Matrix{
			{full.Final.Hidden, last.Final.Hidden},
			{full.Final.Cell, last.Final.Cell},
		} {
			a, errA := pair[0].At(pump, 0)
			b, errB := pair[1].At(pump, 0)
			if errA != nil || errB != nil {
				fmt.Println("state read failed")
				return
			}
			sameBits = sameBits && math.Float64bits(a) == math.Float64bits(b)
		}
	}
	fmt.Println("padding zero:", full.Sequence.Data[3] == 0 &&
		full.Sequence.Data[5] == 0 && full.Sequence.Data[6] == 0 && full.Sequence.Data[7] == 0)
	fmt.Println("stream matches batch:", sameBits)
	// Output:
	// padding zero: true
	// stream matches batch: true
}
```

This example deliberately does not interpret an LSTM hidden dimension as a
fault score. The **application** owns fixed training-time normalization,
units, sampling cadence, source cursor, authenticated artifact provenance,
training/holdout split, supervised head, alert threshold and operational
escalation. See [`lstm/example_test.go`](../ml/lstm/example_test.go) for six
scenario-driven executable examples, including a four-device masked
telemetry batch. Run them with `go test ./lstm -run Example -v` from the
module root.

<a id="204-inference-failure-and-ownership-are-part-of-the-result-law"></a>

### 23.4. Inference failure and ownership are part of the result law

The validation order is context, model, tensor dimensions, checked Data
length, local mask, initial state ID/shape/finite values, full input
finiteness (including padding), then computation. `ErrNilInput`,
`ErrShape`, `ErrInvalidOption`, `ErrStateVersion`, `ErrNonFinite` and
`ErrOverflow` are separate `errors.Is` classes. Cancellation returns
`ctx.Err()`. A failed call returns **nil Result**, never a partial state.
`Result.IsNil()` only identifies a nil pointer and does not replace the
error check.

One immutable `*lstm.Model` can serve concurrent independent calls because
`Infer` uses separate per-call workspaces. The caller must not mutate
inputs or a prior `Final` while another call reads them. Import snapshots
weights so later edits to source `matrix.Matrix` or Bias cannot affect
future inference or `Model.ID`. The ID binds numerical parameters, but does
not authenticate a model file or its training provenance.

For the exact ABI, numerical overflow rules, step-by-step streaming
invariants, error precedence table, external `torch.float64` oracle and
performance/benchmark bounds, continue to [`LSTM.md`](LSTM.md),
[`lstm/doc.go`](../ml/lstm/doc.go) and the
[LSTM FAQ](FAQ_%26_TIPS.md#13s-lstm-faq-ifgo-inference-masking-and-streaming-replay).

---

<a id="11i-rng-foundations-version-pinned-stochastic-streams"></a>

<a id="tutorial-rng-foundations-version-pinned-stochastic-streams"></a>

<a id="21-rng-foundations-version-pinned-stochastic-streams"></a>

## 24. RNG Foundations: Version-Pinned Stochastic Streams

`rng` is the small, deterministic **source of numerical draws**, not a simulator
or cryptographic key generator. It replaces ad hoc local PRNGs when an
application needs repeatable paths under a stable algorithm revision. The
public `RNG` interface intentionally has only `Uint64`, `UniformOpen` and
`Normal`; a `Factory` creates distinct mutable streams for logical trials.

<a id="211-the-identity-of-a-random-experiment"></a>

### 24.1. The identity of a random experiment

The exact replay identity is more than a single seed:

```text
RNG algorithm version
       + experiment seed
       + logical sample/trajectory pathID
       + ordered draw calls (Uint64 / UniformOpen / Normal)
       + physical model parameters and input revision
       + deterministic output reduction order
       = reproducible numerical experiment (within platform math limits)
```

The canonical version is
`pcg-dxsm128-sha256le-u52-boxmuller-v1`. A factory is immutable, including
its nil receiver, and safe for concurrent use. A returned stream is **mutable
and single-owner**. Using worker indexes as `pathID` would bind random samples
to a scheduling decision instead of a logical trial and is therefore wrong.

<a id="212-what-happens-to-each-draw"></a>

### 24.2. What happens to each draw?

```text
(seed, logical pathID)
        |
SHA256("lvlath/rng/pcg-dxsm-v1" || LE64(seed) || LE64(pathID))
        |
  128-bit starting state
        |
 S'=(S*M+C) mod 2^128       <-- state is advanced BEFORE output
        |
     DXSM 64-bit output
        |
        +---------------------------+
        |                           |
     Uint64()                 UniformOpen()
     raw word                 top 52 bits, exact midpoint
        |                           |
        |                  [2^-53, 1-2^-53] inside (0,1)
        |                           |
        |                  Normal() on cache miss:
        |                       2 open uniforms
        |                       cosine returned, sine saved
        |                  Normal() on cache hit:
        |                       sine returned, 0 raw words
        +---------------------------+
```

A 53-bit midpoint conversion is unsafe: the largest code can round to `1.0`.
The specified 52-bit conversion exactly excludes both endpoints. `Normal`
retains its spare even if `Uint64()` or `UniformOpen()` runs in between.

<a id="213-a-complete-replayable-multi-sensor-example"></a>

### 24.3. A complete replayable multi-sensor example

A predictive-maintenance service precomputes 256 synthetic measurement errors
for each of six sensor channels. The output is owned by the caller and can be
replayed with a different worker schedule without renumbering channels.

```go
package main

import (
    "fmt"
    "math"

    "github.com/lvlath/go/stochastic/rng"
)

func main() {
    const channels, samples = 6, 256
    factory := rng.NewFactory()
    histories := make([][]float64, channels)
    identical := true

    for channel := 0; channel < channels; channel++ {
        histories[channel] = make([]float64, samples)
        factory.FillNormal(0, uint64(channel), histories[channel])

        // This replay owns a fresh stream with the identical logical pathID.
        stream := factory.Stream(0, uint64(channel))
        for _, value := range histories[channel] {
            expected := stream.Normal()
            identical = identical &&
                math.Float64bits(value) == math.Float64bits(expected)
        }
    }

    fmt.Println("channel histories:", len(histories))
    fmt.Println("bitwise batch/stream replay:", identical)
    // Output:
    // channel histories: 6
    // bitwise batch/stream replay: true
}
```

The batch wrapper starts a **fresh stream per call**. For continuing a long
path across chunks, retain a single `RNG` and call `Normal()` directly; an
odd-sized `FillNormal` would otherwise discard the pending spare at its end.

<a id="214-parallel-monte-carlo-without-accidental-nondeterminism"></a>

### 24.4. Parallel Monte Carlo without accidental nondeterminism

The `rng` package supplies streams but does **not** schedule paths or reduce
simulation payoffs. A manually orchestrated GBM experiment must assign stable
logical path IDs, retain outcomes by ID, join workers and reduce in ascending
path order; worker-local or completion-order floating sums are not reproducible.
For ordinary independent-path ensembles, prefer `montecarlo.Run`, which already
implements bounded scheduling and that canonical reduction boundary.

For reproducible bounded-parallel orchestration, continue to the [Monte Carlo driver](#23-monte-carlo-foundations-path-indexed-simulation-ordered-reduction-and-bounded-parallelism) and the five executable [`montecarlo` examples](../stochastic/montecarlo/example_test.go). `montecarlo.Run` implements the fixed path-ID reduction order rather than requiring callers to assemble their own queue.

The application owns GBM parameters, dividends, discretization and option
valuation; `rng` owns only draw generation. The executable
[`rng/example_test.go`](../stochastic/rng/example_test.go) additionally exercises
fulfillment demand stress, latency-block resampling, industrial sensor
faults, Gaussian spare interleaving, and caller-owned vector fills.

<a id="215-what-rng-intentionally-does-not-claim"></a>

### 24.5. What `rng` intentionally does not claim

* No **cryptographic security**: SHA-256 initializes PCG but does not secure its output.
* No proof that SHA-derived streams are mathematically independent or non-overlapping.
* No last-bit portability promise for `math.Log`, `math.Sin`, `math.Cos` or derived normals across platforms.
* No `Result`, `Options`, `Snapshot`, reseed or bounded-integer sampling API in this revision.
* No assumption that already-released bootstrap index sequences can be replaced without an explicit consumer version and golden-vector migration.

For the complete 128-bit arithmetic derivation, SHA-256 byte layout, exact
endpoint proof, call-consumption table and benchmarks, read [`RNG.md`](RNG.md)
and [`rng/doc.go`](../stochastic/rng/doc.go).

---

<a id="11h-bootstrap-foundations-reproducible-dependent-data-index-ensembles"></a>

<a id="tutorial-bootstrap-foundations-reproducible-dependent-data-index-ensembles"></a>

<a id="22-bootstrap-foundations-reproducible-dependent-data-index-ensembles"></a>

## 25. Bootstrap Foundations: Reproducible Dependent-Data Index Ensembles

`bootstrap` helps estimate how a **downstream statistic** might vary when
observations are resampled under an explicitly chosen dependence-preserving
block law. Its own result is strictly an index matrix: it neither gathers
source values nor performs statistical inference. This distinction is vital in
risk management, serially dependent regression and industrial telemetry.

<a id="221-why-iid-shuffling-is-often-inappropriate"></a>

### 25.1. Why IID shuffling is often inappropriate

Suppose a service's latency is high for several adjacent minutes during an
incident. Independently resampling individual readings discards that temporal
clustering. A block sampler instead chooses a **start position** and copies a
run of consecutive original observations, keeping short-range adjacency
inside each selected block.

```text
Original incident latency (ms):
  time:     0  1  2  3  4  5  6  7  8  9 10 11
  latency: 14 13 16 15 48 52 49 46 17 15 14 16
                         ^ sustained incident ^

Moving blocks, B=4, one valid index replicate:
  [4,5,6,7 | 0,1,2,3 | 8,9,10,11]
   incident  ordinary   recovery

Reconstruct readings outside bootstrap with sampled[i] = source[index[i]].
```

The precise selection rules differ:

| Mode | Start positions | Within-block motion | What B means |
| --- | --- | --- | --- |
| `MovingBlocks` | `0 .. rows-B` | Increment without wrap | Fixed block size |
| `CircularBlocks` | `0 .. rows-1` | Increment with wrap | Fixed block size |
| `StationaryBlocks` | Initial uniform, then exact restart decisions | Continue cyclically unless restarting | **Mean** geometric run length |

Stationary restarts occur with exact probability `1/B` using
`UniformInteger(B)==0`, not approximate floating-point thresholds. At `B=1`,
all three modes are the same IID-index mechanism and consume the same
replicate-local random words. There is no implicit IID shuffle for `B>1`.

<a id="222-a-complete-public-api-example"></a>

### 25.2. A complete public API example

This example models an hourly anomaly-screening workflow over already validated
continuous readings. It gathers candidate traces outside `bootstrap` and
compares their peak values with an independently fixed engineering limit.
The code deliberately prints stable structural facts instead of depending
on an unpinned PRNG's exact numeric samples.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/stochastic/bootstrap"
)

func main() {
    // Historical vibration in g, with six contiguous elevated observations.
    historical := []float64{
        0.29, 0.31, 0.28, 0.33, 0.30, 0.32,
        0.62, 0.71, 0.76, 0.70, 0.65, 0.61,
        0.31, 0.29, 0.33, 0.30, 0.32, 0.28,
    }
    plan := bootstrap.Plan{
        Kind: bootstrap.MovingBlocks,
        Length: len(historical), BlockLength: 6,
        Replicates: 40, Seed: 0,
    }
    result, err := bootstrap.SampleIndices(context.Background(), len(historical), plan)
    if err != nil {
        // A non-nil result on cancellation may contain only completed rows.
        fmt.Println("resampling:", err)
        return
    }

    peaks := make([]float64, result.Completed)
    for replicate, indices := range result.Indices {
        // This calculation is application-owned, never performed by bootstrap.
        for _, source := range indices {
            if historical[source] > peaks[replicate] {
                peaks[replicate] = historical[source]
            }
        }
    }
    fmt.Printf("histories=%d, peaks=%d, indexed-only=%t\n",
        result.Completed, len(peaks), result.RNG != "")
    // Output: histories=40, peaks=40, indexed-only=true
}
```

**Why it matters:** the result is an ordered and detached `[][]int`. The
same index row can also be used for paired sensor channels, `(X,y)` regression
rows, or a return-plus-hedge vector **without misaligning observations**.
The application must decide whether those measurements can legitimately
be interpreted as equally spaced and jointly sampled.

<a id="223-reproducibility-and-bounded-memory"></a>

### 25.3. Reproducibility and bounded memory

The output row at replicate `r` is generated by the bootstrap package's
versioned replicate-local RNG using `Seed` and the **logical** replicate index.
Its index path does not depend on worker scheduling. `Seed=0` is valid.
`Result.RNG` identifies the actual generator and block-index mapping revision;
store it with the complete `Plan` and source-data provenance. The standalone
`rng.Factory.Stream` contract described next does not, by itself, establish
that an existing bootstrap implementation has migrated to that backend.
An unsuffixed seed alone is insufficient for long-term replay.

Integer selection uses rejection sampling to avoid modulo bias. In particular,
`word % bound` alone is not a uniformly unbiased map for nonpower-of-two
bounds; rejecting words below `2^64 % bound` first restores equal counts.
The rejected-draw loop also checks for context cancellation.

The size of the index matrix is bounded by `MaxResultBytes` (256 MiB),
including outer slice headers. The facade checks native-`int` multiplication
for overflow **before** checking this budget. An overflow returns
`bootstrap.ErrOverflow`; a representable excessive request returns
`bootstrap.ErrBudget`. Neither branch allocates the requested matrix.

<a id="224-interrupted-execution-is-not-a-smaller-successful-ensemble"></a>

### 25.4. Interrupted execution is not a smaller successful ensemble

```text
Requested:  R=4, L=1000
                    
replicate 0:  [1000 committed indices] ------ published
replicate 1:  [1000 committed indices] ------ published
replicate 2:  [prefix ... cancellation] ----- discarded
replicate 3:  not started

returned result.Completed = 2
len(result.Indices)    = 2
returned error         = context.Canceled (errors.Is)
```

After computation has started, cancellation returns the **complete prefix
plus the native context error**. Before computation starts, invalid options
or a pre-canceled context return a nil result. `Result.IsNil()` is a
reflect-free pointer-presence check through `core.Nilable`, **not** a
substitute for `err == nil`.

<a id="225-choosing-the-right-downstream-analysis"></a>

### 25.5. Choosing the right downstream analysis

```text
series.Validate (exact sample cadence / no future data)
          |
training-only source window
          |
bootstrap.SampleIndices (index paths, no statistics)
          |
          +---- gather paired matrix rows + y ----> ols/ridge fit per replicate
          |
          +---- gather training returns ---------> caller VaR/ES estimator
          |
          +---- gather sensor channels ----------> caller alarm threshold review
          |
          +---- gather residual windows ---------> caller ACF investigation
```

`acf.ComputeDefault` describes the ACF of the resampled window but does not
make it a valid Ljung-Box *null* simulation. Block resampling preserves some
dependence; it does not automatically impose zero autocorrelation. Likewise,
OLS/Ridge pairs-bootstrap distributions are not Newey-West HAC estimates.
Do not let resampling cross a chronological train/test boundary.

For proofs of stationary index laws, exact integer mapping, resource admission,
error precedence, replay identity and complete reference implementations,
read [`BOOTSTRAP.md`](BOOTSTRAP.md), [`../bootstrap/doc.go`](../stochastic/bootstrap/doc.go)
and the five executable examples in [`../bootstrap/example_test.go`](../stochastic/bootstrap/example_test.go).

---

<a id="11o-monte-carlo-foundations-path-indexed-simulation-ordered-reduction-and-bounded-parallelism"></a>

<a id="tutorial-monte-carlo-foundations-path-indexed-simulation-ordered-reduction-and-bounded-parallelism"></a>

<a id="23-monte-carlo-foundations-path-indexed-simulation-ordered-reduction-and-bounded-parallelism"></a>

## 26. Monte Carlo Foundations: Path-Indexed Simulation, Ordered Reduction and Bounded Parallelism

`montecarlo` is the bridge from one version-pinned `rng` stream to a **reproducible ensemble of independent model outcomes**. Its job is to execute the caller's fixed-dimensional `Sampler`, not to invent an asset model, a random physical process, or a risk threshold. Every returned feature is an application-defined numeric quantity: a payoff in USD, an outage count, a crack length in millimetres, or a fault indicator.

<a id="231-model-stream-execution-and-statistics-are-separate-responsibilities"></a>

### 26.1. Model, stream, execution, and statistics are separate responsibilities

```text
application calibration / fixed model parameters
                       |
                       v
                Sampler.Sample
                   ^       ^
      pathID = i --+       +-- rng.Factory.Stream(seed,i)
                       |
             one finite vector [x0,...,xd-1]
                       |
        bounded workers (completion order arbitrary)
                       |
        coordinator waits for nextReduce = i
                       |
      stats.Moments.Update in pathID then feature order
                       |
      Result: Completed / Mean / SampleVariance / SE
              optional Samples and Quantiles
```

The sampler must be deterministic for a given `(pathID, RNG draw sequence)` and safe for simultaneous `Sample` calls when `Workers>1`. The driver constructs a fresh `rng.RNG` for **every logical path**, not every worker, and records `Result.Seed` plus `Result.RNG` (the factory's version string). Never share one mutable RNG across workers, consult global counters for draw selection, or consume wall-clock time as implicit entropy.

The same full successful run is bitwise reproducible on a single platform/backend for `Workers=1,2,4,8` when the sampler satisfies that contract. A change in the *number of completed paths before cancellation* is allowed: it depends on execution timing, not the mathematical full-run sequence.

<a id="232-the-bounded-window-prevents-a-slow-first-path-from-exhausting-memory"></a>

### 26.2. The bounded window prevents a slow first path from exhausting memory

The worker pool accepts only logical IDs in a window tied to the first not-yet-reduced ID:

![Bounded Monte Carlo dispatch](https://latex.codecogs.com/svg.image?%5Cmathrm%7BnextReduce%7D%5Cle%20i%3C%5Cmin%5Cleft%28N%2C%5Cmathrm%7BnextReduce%7D%2B2W%5Cright%29)

`W=min(Paths,max(1,Workers))`. If path 0 stalls, then `nextReduce` stays zero, so at most `2W` IDs can be dispatched regardless of a million requested paths. Completed later outcomes occupy a bounded reorder buffer; **none** may enter the statistics until every lower ID has been committed.

This is different from creating one goroutine or one queued work item for every path. It also explains why the coordinator, not workers, owns all mutable `stats.Moments` states. Parallel partial sums would change floating-point grouping and undermine worker-count parity.

<a id="233-know-which-uncertainty-and-which-memory-policy-you-asked-for"></a>

### 26.3. Know which uncertainty and which memory policy you asked for

For `n=Completed>=2`, a feature's returned statistics are:

![Sample variance and Monte Carlo SE](https://latex.codecogs.com/svg.image?s%5E2%3D%5Cfrac%7B%5Csum_i%28x_i-%5Cbar%7Bx%7D%29%5E2%7D%7Bn-1%7D%2C%5Cqquad%5Cmathrm%7BSE%7D%28%5Cbar%7Bx%7D%29%3D%5Csqrt%7Bs%5E2%2Fn%7D)

`SampleVariance` is the **sample variance of individual simulated outcomes**. `MeanStandardError` is the **Monte Carlo sampling error of their mean** under independent paths. Neither measures uncertainty from incorrect model dynamics, poor calibration, or future parameter drift. The implementation delegates to `stats.Moments` for numerically protected central moments, then computes the standard error without a premature underflowing division.

Exact empirical quantiles use the sorted observations of **every path**: `h=(n-1)*p`, with linear interpolation between adjacent order statistics. They require O(`Paths*d`) stored values even when the public `Samples` field is nil. Set `RetainSamples` only when your consumer needs individual paths; otherwise prefer mean-only operation or accept the explicit exact-quantile memory cost.

| Regime | Public output | Main memory behavior |
| :--- | :--- | :--- |
| `Estimate` / `EstimateParallel` | Mean, sample variance, SE | No full path matrix; O(`d + W*d`) driver memory |
| `RunWithQuantiles(...,levels,...)` | Same moments plus `q × d` quantiles | One private `Paths × d` buffer, a `Paths` scratch column and quantile output |
| `RunWithSamples(...)` | A `Completed × d` matrix | One budget-checked dense backing; a partial prefix retains its original backing allocation |

`MaxSamplesBytes=0` selects a **64 MiB optional-buffer budget**, not an RSS limit. Budget rejection and size overflow happen before `Sample` and return nil results. The limit excludes sampler allocations, worker stacks and moment state. See [`MONTECARLO.md`](MONTECARLO.md#7-memory-budget-and-honest-complexity) for the exact byte formula.

<a id="234-a-five-asset-basket-option-real-modeling-responsibilities-stay-in-the-sampler"></a>

### 26.4. A five-asset basket option: real modeling responsibilities stay in the Sampler

The following complete program evaluates a **one-year European call on a weighted basket of five uncorrelated assets** under a deliberately specified risk-neutral geometric Brownian model. Spots, weights, volatilities, strike and interest rate are illustrative, not live quotes or validated market calibration. The driver knows none of those assumptions; it sees only `[discountedPayoff,exerciseIndicator]`.

```go
package main

import (
    "context"
    "fmt"
    "math"

    "github.com/lvlath/go/stochastic/montecarlo"
    "github.com/lvlath/go/stochastic/rng"
)

type basketCall struct {
    spots        [5]float64
    weights      [5]float64
    volatilities [5]float64
    rate         float64
    maturity     float64
    strike       float64
}

func (basketCall) Dimension() int { return 2 }

func (m basketCall) Sample(ctx context.Context, _ uint64, random rng.RNG) ([]float64, error) {
    if err := ctx.Err(); err != nil {
        return nil, err
    }
    basket := 0.0
    for asset := range m.spots {
        sigma := m.volatilities[asset]
        terminal := m.spots[asset] * math.Exp(
            (m.rate-0.5*sigma*sigma)*m.maturity+
                sigma*math.Sqrt(m.maturity)*random.Normal(),
        )
        basket += m.weights[asset] * terminal
    }
    payoff := math.Max(basket-m.strike, 0)
    exercised := 0.0
    if payoff > 0 {
        exercised = 1
    }
    return []float64{math.Exp(-m.rate*m.maturity) * payoff, exercised}, nil
}

func main() {
    model := basketCall{
        spots:        [5]float64{128, 96, 141, 83, 115},
        weights:      [5]float64{0.25, 0.20, 0.20, 0.20, 0.15},
        volatilities: [5]float64{0.22, 0.18, 0.26, 0.16, 0.21},
        rate:         0.035,
        maturity:     1,
        strike:       115,
    }
    result, err := montecarlo.EstimateParallel(
        context.Background(), 60_000, 20261118, 4, model,
    )
    if err != nil {
        fmt.Println("pricing failed:", err)
        return
    }
    if !result.Complete {
        fmt.Println("pricing run incomplete")
        return
    }

    // 1.96*SE is an approximate normal-sampling half-width, conditional on
    // the assumed model and sufficient independent simulation precision.
    approximateHalfWidth := 1.96 * result.MeanStandardError[0]
    fmt.Printf("basket value=%.2f USD; approx MC half-width=%.2f USD; exercised=%.1f%%\n",
        result.Mean[0], approximateHalfWidth, 100*result.Mean[1])
}
```

This example returns two different observables in one path, thus keeping payoff and exercise-frequency estimators on the **same underlying scenarios**. The model must supply correct correlations if assets are not independent: the driver does not invent them. For an output-checked, version-anchored option fixture, see [`../montecarlo/example_test.go`](../stochastic/montecarlo/example_test.go).

<a id="235-partial-prefixes-are-auditable-but-are-not-completed-experiments"></a>

### 26.5. Partial prefixes are auditable but are not completed experiments

When a context is canceled or any `Sample` returns an error, the driver stops issuing new paths, cancels its child context, drains accepted work and returns a **contiguous committed prefix** `[0,Completed)`. Results for higher IDs beyond the first missing path are never merged. `Quantiles` is nil on every failed run, even when the prefix contains enough observations to compute an empirical statistic separately. For fewer than two committed paths the three moment vectors are nil.

```go
result, err := montecarlo.Run(ctx, plan, sampler)
if err != nil {
    // result == nil: validation/admission failed before any sampling.
    // result != nil: an execution may have published an auditable prefix.
    // Handle both branches explicitly; do not treat partial data as success.
    return err
}
if !result.Complete {
    return montecarlo.ErrDomain // Fail closed in this illustrative caller policy.
}
// Consume result.Mean and optional result.Quantiles or result.Samples.
```

The snippet belongs inside a function returning `error` with `ctx`, `plan` and `sampler` supplied by the application. `Completed==Requested` is not itself a success certificate: final moment materialization or quantile generation can fail after all paths were reduced. In that case `Complete=false`, `err!=nil`, and quantiles are not published.

The driver does **not** recover panics inside sampler workers. An uncaught worker panic has normal Go process-terminating behavior, not a `Result` with an error. An uncooperative sampler that ignores the cancellation context can prevent graceful shutdown. These are explicit application safety boundaries.

For full invariants, per-file GoDoc, precise error precedence, numeric sign-safe interpolation and benchmark regimes, continue to [`MONTECARLO.md`](MONTECARLO.md), [`../montecarlo/doc.go`](../stochastic/montecarlo/doc.go) and the [Monte Carlo FAQ](FAQ_%26_TIPS.md#13n-monte-carlo-faq-replay-scheduling-numerics-and-partial-results).

---

<a id="11p-gbm-foundations-exact-lognormal-paths-and-explicit-time-units"></a>

<a id="tutorial-gbm-foundations-exact-lognormal-paths-and-explicit-time-units"></a>

<a id="24-gbm-foundations-exact-lognormal-paths-and-explicit-time-units"></a>

## 27. GBM Foundations: Exact Lognormal Paths and Explicit Time Units

`github.com/lvlath/go/stochastic/gbm` solves a focused stochastic-modeling problem: given a **positive initial value**, fixed proportional drift and volatility, an explicit elapsed-time grid and a path-owned Gaussian stream, produce one **complete positive-price trajectory** or a rigorously delimited prefix plus an error. It is a model sampler rather than a market-price estimator or a Monte Carlo driver.

<a id="241-what-exact-in-distribution-means"></a>

### 27.1. What “exact-in-distribution” means

A geometric Brownian motion follows `dS = mu*S*dt + sigma*S*dW`. Its log-price has the exact conditional transition

$$
  \Delta\log S = \mu\,\Delta t
      -\frac12\left(\sigma\sqrt{\Delta t}\right)^2
      +\sigma\sqrt{\Delta t}\,Z, \qquad Z\sim N(0,1).
$$

![GBM lognormal increment](https://latex.codecogs.com/svg.image?%5Cdisplaystyle%20%5CDelta%5Clog%20S%3D%5Cmu%5CDelta%20t-%5Cfrac12%28%5Csigma%5Csqrt%7B%5CDelta%20t%7D%29%5E2%2B%5Csigma%5Csqrt%7B%5CDelta%20t%7DZ)

This uses the exact law at specified endpoints; **unlike Euler-Maruyama**, it does not approximate the SDE with a price-level Euler step. It still uses rounded floating arithmetic and the particular normal distribution delivered by the RNG. It also does not know what the continuous trajectory did between sampled timestamps, which matters for continuously monitored barriers.

**Why the logarithmic state matters:** a naive `S * math.Exp(increment)` can overflow at the exponential while the final product is representable. Likewise, forming `sigma*sigma` before multiplying by a tiny interval can overflow even though `sigma*sqrt(dt)` is finite. The canonical kernel accumulates log growth relative to the unchanged initial price and forms its drift, diffusion scale and Itô correction in fixed-precision wide arithmetic. Only a positive finite final `float64` price may be published; positive subnormals remain valid, while a rounded zero or infinity is `ErrOverflow`.

<a id="242-physical-units-are-part-of-the-data-contract"></a>

### 27.2. Physical units are part of the data contract

Use exactly one of `TimeYears`, `TimeDays` or `TimeSeconds` **in both** `gbm.Parameters` and `gbm.TimeGrid`. `Drift` is per unit, `Volatility` per square root of that unit, and the grid must begin at zero and increase strictly. A single `[0]` is valid. No implicit year-to-second, 252-session, weekend or exchange-calendar conversion occurs.

If a caller changes annual coefficients to seconds with a chosen `secondsPerYear=C`, it must set `muSeconds=muYears/C` and `sigmaSeconds=sigmaYears/sqrt(C)` and convert all elapsed timestamps to seconds. The package never selects `C`. Unlike `series`, GBM receives **floating elapsed time** rather than `int64` nanosecond timestamps and has no cadence/gap detector. Establish data integrity before conversion when it matters.

<a id="243-choose-a-facade-deliberately"></a>

### 27.3. Choose a facade deliberately

| Need | API | Distinct contract |
| :--- | :--- | :--- |
| Entire irregular scenario | `gbm.Simulate(ctx,p,grid,random)` | Canonical full path, partial-result/error handling |
| Explicit scalar parameters and grid | `gbm.SimulatePath(ctx,s0,mu,sigma,unit,times,random)` | Creates typed carriers; no hidden unit/default |
| Endpoint-dependent payoff | `gbm.SimulateTerminal(ctx,p,T,random)` | `[0,T]` or `[0]` when `T=0` |
| Replayable stand-alone path | `gbm.SimulateSeeded(ctx,p,grid,seed,pathID)` | New path-ID-addressed RNG stream |

No wrapper adds a second numerical algorithm or silently reinterprets `mu`, `sigma`, time units or errors. For Monte Carlo, **use the stream the driver passes into `Sampler.Sample`**; do not create a new stream inside the sampler through `SimulateSeeded`.

<a id="244-runnable-example-nonuniform-scenario-checkpoints"></a>

### 27.4. Runnable example: nonuniform scenario checkpoints

This synthetic five-checkpoint price model uses a **year-based** irregular grid for a quarterly-style risk report with an event-specific intermediate observation. It illustrates replay and successful result interpretation, not a fitted forecast.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/stochastic/gbm"
)

func main() {
    params := gbm.Parameters{
        Initial: 100,
        Drift: 0.03,
        Volatility: 0.22,
        Unit: gbm.TimeYears,
    }
    grid := gbm.TimeGrid{
        Values: []float64{0, 0.05, 0.25, 0.75, 1.0},
        Unit: gbm.TimeYears,
    }
    result, err := gbm.SimulateSeeded(context.Background(), params, grid, 20261118, 17)
    if err != nil {
        fmt.Println("simulation:", err)
        return
    }
    if result == nil || !result.Complete {
        fmt.Println("incomplete scenario")
        return
    }
    fmt.Printf("points=%d complete=%t initial=%.0f horizon=%.2f years\n",
        len(result.Values), result.Complete, result.Values[0], result.Times[len(result.Times)-1])
    // Output:
    // points=5 complete=true initial=100 horizon=1.00 years
}
```

The two result slices are **detached from the grid and from each other**. The underlying time-step scan order and Gaussian draw order are the ascending input indices. Each positive-volatility step consumes **exactly one** `RNG.Normal()` call; with zero volatility the same path becomes deterministic and consumes **zero**, even though a non-nil RNG remains mandatory.

<a id="245-partial-results-errors-and-monte-carlo-integration"></a>

### 27.5. Partial results, errors and Monte Carlo integration

An input error returns `nil, error`; a pre-canceled context also returns nil. After valid preflight, the simulator commits time zero. A cancellation observed before a later step, a nonfinite normal draw or an unrepresentable next price returns a **non-nil completed prefix**, `Complete=false`, and the corresponding context or sentinel error. Failed steps do not appear in either slice; lengths remain equal. Cancellation is checked at step boundaries, not forcibly inside `Normal`.

```text
Inputs                 GBM path                         Consumer
---------              -----------------------------    ---------------------------
valid p, grid, RNG --> [initial + ordered increments] --> check error and Complete
                                  |
                         runtime interruption
                                  |
                         valid prefix + error --------> diagnose only;
                                                           never price at maturity
```

`Result.IsNil()` reports pointer absence through `core.Nilable`; it is **not** a substitute for checking `Complete`. Classify sentinels with `errors.Is`, not string comparison: `ErrInvalidOption`, `ErrNilInput`, `ErrEmptyInput`, `ErrOrder`, `ErrNonFinite`, `ErrDomain`, `ErrOverflow` and the original context errors have distinct meanings.

A `montecarlo.Sampler` must turn each complete GBM trajectory into one fixed-size, finite payoff vector and return an **error** instead of a truncated sample. For a dividend-adjusted risk-neutral call, choose `Drift=r-q` in `TimeYears`, simulate a terminal endpoint with the supplied RNG, then discount `max(S(T)-K,0)` by `exp(-r*T)` in the caller's code. The Itô correction is already inside GBM: do not subtract `sigma²/2` from `r-q` a second time. The Monte Carlo driver then supplies per-path RNGs and an ordered aggregator; it does not calibrate the option model.

For the implementation derivation, complete validation precedence, overflow/subnormal policy, a standalone irregular-tick scenario, a complete `montecarlo.Sampler`, and five audited executable examples, continue to [`GBM.md`](GBM.md), [`../gbm/doc.go`](../stochastic/gbm/doc.go), [`../gbm/example_test.go`](../stochastic/gbm/example_test.go) and [`../examples/gbm/main.go`](../examples/gbm/main.go).

---

<a id="11q-jump-diffusion-foundations-discrete-jumps-compensated-drift-and-replay"></a>

<a id="tutorial-jump-diffusion-foundations-discrete-jumps-compensated-drift-and-replay"></a>

<a id="25-jump-diffusion-foundations-discrete-jumps-compensated-drift-and-replay"></a>

## 28. Jump Diffusion Foundations: Discrete Jumps, Compensated Drift and Replay

`github.com/lvlath/go/stochastic/jumpdiffusion` extends the **fixed-grid GBM scenario
model** with an independent compound Poisson process: each elapsed interval
has a discrete event count, and each event multiplies the price by the
exponential of a Gaussian *log jump*. It is a modeling alternative to `gbm`,
not a replacement for `rng` or `montecarlo`, and it does not infer parameters
from observed data. The package is explicitly **experimental** until a
validated scenario need and calibration policy justify its use.

<a id="251-model-a-discontinuity-without-inventing-event-timestamps"></a>

### 28.1. Model a discontinuity without inventing event timestamps

For elapsed interval `dt`, let `N~Poisson(lambda*dt)` be the jump count and
`Y_j~Normal(m,s^2)` the log-multiplier marks. The aggregate is sampled as

$$
  J_N=Nm+\sqrt N\,sZ_J,\qquad J_0=0.
$$

This identity avoids a loop of `N` Gaussian calls while preserving the
conditional distribution at the next **grid observation**. The returned
`Times` do *not* contain individual event times or reveal intrastep extrema:
a simulated 90-day terminal value cannot certify continuous-barrier
survival. A flash-crash study should therefore choose and document a grid
whose resolution suits the actual question.

```text
                         caller's declared model
               GBM coefficients + lambda, m, s, convention
                                |
                    observation interval dt
                                |
               +----------------+-----------------+
               |                                  |
       diffusion Normal                     discrete Poisson N
       (only if sigma>0)                   (inversion or PTRS)
               |                                  |
               |                           conditional log jump
               |                         Nm + sqrt(N)*s*Z_J
               +----------------+-----------------+
                                |
                    candidate wide log growth
                                |
                  positive finite price check
                                |
                   detached completed prefix
```

<a id="252-why-the-drift-compensator-matters"></a>

### 28.2. Why the drift compensator matters

A log-jump mean is not a price-jump expectation:

$$
  k=\mathbb E[e^Y-1]=\mathrm{expm1}(m+s^2/2).
$$

![Jump-drift compensation](https://latex.codecogs.com/svg.image?%5Cdisplaystyle%20k%3D%5Coperatorname%7Bexpm1%7D%28m%2Bs%5E2%2F2%29)

With `Convention=jumpdiffusion.Compensated` (the zero-value convention),
the per-interval log increment is

$$
  \Delta\log S=(\mu-\sigma^2/2-\lambda k)dt
     +\sigma\sqrt{dt}Z+J_N.
$$

The Poisson exponential moment is `exp(lambda*k*t)`; it cancels the
compensator's `exp(-lambda*k*t)` contribution, giving the mathematical
identity **`E[S(t)]=S0*exp(mu*t)`**. In the explicitly selected
`Uncompensated` mode, the expected growth becomes
`S0*exp((mu+lambda*k)*t)`. Neither convention chooses a risk-neutral
pricing measure or guarantees empirical calibration.

<a id="253-choose-an-honest-poisson-regime-and-time-unit"></a>

### 28.3. Choose an honest Poisson regime and time unit

For `a=lambda*dt`:

| Domain | What the generator does |
| :--- | :--- |
| `a=0` | Count zero without Poisson entropy |
| `0<a<30` | Product inversion, one open uniform per attempt |
| `30<=a<=2^40` | Hörmann PTRS, two open uniforms per attempt |
| `a>2^40` | `ErrDomain` before sampling the interval |

PTRS never substitutes a Gaussian count. Each interval has an attempt
budget of `2^20`; an exhausted budget is `ErrBudget`, with only previously
completed points returned. The accepted count fits `[0,2^53-1]`.
Changing the algorithm threshold or the RNG draw order is a replay-breaking
change, even if two implementations sample the same mathematical law.

`Intensity` is **per `Diffusion.Unit`**. For `TimeYears`, `lambda=2`
means two expected events per year. For `TimeSeconds`, `lambda=50`
means 50 per second. If you convert years to days or seconds, transform
**drift**, **volatility**, **intensity** and **grid timestamps** together.
The library never assumes a trading calendar.

<a id="254-runnable-scenario-replay-a-jump-aware-collateral-checkpoint"></a>

### 28.4. Runnable scenario: replay a jump-aware collateral checkpoint

A risk team wants to replay a synthetic mark under a rare-gap model,
inspect a quarter-end price and retain the exact input times for audit.
The example uses explicit year fractions and a fixed `(seed,pathID)`;
its result is a **modeled scenario**, not a measured risk probability.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/stochastic/gbm"
    "github.com/lvlath/go/stochastic/jumpdiffusion"
)

func main() {
    model := jumpdiffusion.Parameters{
        Diffusion: gbm.Parameters{
            Initial: 60_000, Drift: 0.03, Volatility: 0.65,
            Unit: gbm.TimeYears,
        },
        Intensity: 2, LogJumpMean: -0.20, LogJumpStdDev: 0.10,
        Convention: jumpdiffusion.Compensated,
    }
    grid := gbm.TimeGrid{
        Values: []float64{0, 1.0 / 365, 7.0 / 365, 30.0 / 365, 90.0 / 365},
        Unit:   gbm.TimeYears,
    }
    path, err := jumpdiffusion.SimulateSeeded(
        context.Background(), model, grid, 2026, 17,
    )
    if err != nil {
        fmt.Println("simulation:", err)
        return
    }
    if path == nil || !path.Complete {
        fmt.Println("incomplete risk scenario")
        return
    }
    fmt.Printf("checkpoints=%d initial=%.0f elapsed-days=%.0f\n",
        len(path.Values), path.Values[0], 365*path.Times[len(path.Times)-1],
    )
    // Output:
    // checkpoints=5 initial=60000 elapsed-days=90
}
```

The five independently checked `jumpdiffusion/example_test.go` scenarios
also demonstrate a preselected collateral flash crash, jump-sensitive
call/put Monte Carlo valuations, a high-intensity PTRS event-flow model,
path-ID audit replay and a credit-event reserve. A deterministic scripted
crash fixture is useful for **stress attribution**, not for estimating crash
frequency.

<a id="255-treat-failures-and-ownership-as-part-of-the-stochastic-model"></a>

### 28.5. Treat failures and ownership as part of the stochastic model

`Simulate` and its wrappers `SimulatePath`, `SimulateTerminal`,
`SimulateSeeded` and `SimulateTerminalSeeded` return detached
`*jumpdiffusion.Result{Times,Values,Complete}`. The nil-safe
`Result.IsNil()` is a pointer-absence check, not evidence of success.
Invalid input returns `nil,error`. After a valid preflight, an interval
cancellation, numeric failure, or `ErrBudget` returns **only completed
observations**, `Complete=false` and the original classified error. Entropy
spent on an abandoned interval is not rolled back.

At `Intensity=0`, the facade **delegates directly to `gbm.Simulate`** for
bitwise output and draw-sequence parity. Otherwise, the per-step calls are
`Normal(diffusion)` if `sigma>0`, Poisson `UniformOpen`, and
`Normal(jump)` if `N>0 && s>0`; one mutable stream belongs to exactly one
path/goroutine. A `montecarlo.Sampler` must use the RNG it receives and
return an error on an incomplete trajectory, never a truncated terminal
payoff. Fixed seed and path ID are not enough for long-term replay without
recording model/grid coefficients and RNG/kernel version.

Continue with [`JUMPDIFFUSION.md`](JUMPDIFFUSION.md) for the independent
Poisson acceptance equations, full error precedence, numeric bounds,
benchmark regimes and licensing attribution, or the
[Jump Diffusion FAQ](FAQ_%26_TIPS.md#13p-jump-diffusion-faq-merton-compensation-poisson-counts-and-replay)
for operational troubleshooting. The original GBM laws remain in
[`GBM.md`](GBM.md).

<a id="11f-hmm-foundations-causal-hidden-state-filtering-and-independent-sequence-learning"></a>

<a id="tutorial-hmm-foundations-causal-hidden-state-filtering-and-independent-sequence-learning"></a>

<a id="26-hmm-foundations-causal-hidden-state-filtering-and-independent-sequence-learning"></a>

## 29. HMM Foundations: Causal Hidden-State Filtering and Independent-Sequence Learning

A Hidden Markov Model models an unobservable regime (`state`) through observable, time-ordered signals. It does **not** infer the state label from a single classification threshold: the posterior combines a **prior**, a **transition law**, and the likelihood or density of what was actually observed.

<a id="261-hidden-state-vs-observed-data"></a>

### 29.1. Hidden state vs observed data

```text
Hidden regime:    idle ----warmup----active----active----active
                    |        |         |         |         |
Observed signal:   low     medium     high      high      high
                    ^        ^         ^         ^         ^
                  x[0]     x[1]      x[2]      x[3]      x[4]
```

A factory may record motor power and vibration without observing “warm-up” directly. A web analytics system may record browsing/comparison/checkout events without knowing the user's intent. A market monitor may observe returns and a volatility proxy without having an observable “stress regime” flag. These are **model hypotheses** about latent states, not ground-truth labels.

The typed HMM package offers two distinct emission families:

| Family | Input | Model parameters | Domain |
| :--- | :--- | :--- | :--- |
| `CategoricalModel` | `[]uint32` symbol IDs | `K×A` row-stochastic `Emission` | Fixed alphabet `0..A-1`; an event category is not a sensor magnitude |
| `GaussianModel` | `matrix.Matrix`, rows=time, columns=features | `K×D` means and diagonal variances | Finite feature values; positive variances in squared units |

Both share `Common{Prior:[]float64, Transition:matrix.Matrix}`, where `Transition[i,j]` means **current state `i` → next state `j`**, not the reverse. `NewCategorical`/`NewGaussian` copy parameters and freeze their `ModelID`. No HMM constructor randomly initializes probabilities.

<a id="262-four-different-questions-not-four-names-for-the-same-output"></a>

### 29.2. Four different questions, not four names for the same output

```mermaid
flowchart LR
    x[Time-ordered observations] --> a[Filter / FilterStep]
    a --> live[Current regime probability; causal]
    x --> s[Smooth]
    s --> audit[Retrospective posterior; future allowed]
    x --> v[Decode]
    v --> path[Most likely joint state path]
    train[Independent sequences] --> em[FitCategorical / FitGaussian]
    em --> fixed[New immutable model and diagnostics]
```

**Causality law:** `FilterStep` only consumes the previous `FilterState` and the current observation. Appending future observations cannot change the already computed filtered prefix. `Smooth` reads future evidence and **may change** the first-step posterior. Viterbi maximizes the probability of one entire path; taking the highest smoothed state separately at each time is not equivalent and may choose impossible transitions.

The kernels use `LogSumExp`, rather than multiplying thousands of small probabilities. A zero emission/transition has internal log mass `-Inf`; if *all* current categorical paths are impossible, `ErrImpossibleSequence` is returned. A diagonal-Gaussian emission is a **density**, so its log score can be positive; variance is in feature², and arithmetic range failures are `ErrOverflow`.

<a id="263-causality-example-the-incident-is-understood-differently-after-more-evidence"></a>

### 29.3. Causality example: the incident is understood differently after more evidence

The following deterministic synthetic two-regime equipment model has **absorbing states**. Symbol `0` indicates a normal measurement and symbol `1` an alarm. After the first normal measurement, the causal probability of a normal regime is 0.9. Three later alarms make the **retrospective** first-step probability of normal operation much lower; the historical live decision is unchanged.

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/econometrics/hmm"
	"github.com/lvlath/go/numeric/matrix"
)

func makeRowMatrix(rows [][]float64) (matrix.Matrix, error) {
	m, err := matrix.NewZeros(len(rows), len(rows[0]))
	if err != nil {
		return nil, err
	}
	for i, row := range rows {
		for j, value := range row {
			if err = m.Set(i, j, value); err != nil {
				return nil, err
			}
		}
	}
	return m, nil
}

func main() {
	a, err := makeRowMatrix([][]float64{{1, 0}, {0, 1}})
	if err != nil {
		fmt.Println(err)
		return
	}
	b, err := makeRowMatrix([][]float64{{0.9, 0.1}, {0.1, 0.9}})
	if err != nil {
		fmt.Println(err)
		return
	}
	model, err := hmm.NewCategorical(hmm.CategoricalSpec{
		Common:   hmm.Common{Prior: []float64{0.5, 0.5}, Transition: a},
		Emission: b,
	})
	if err != nil {
		fmt.Println(err)
		return
	}

	record := []uint32{0, 1, 1, 1}
	live, err := model.FilterWithHistory(context.Background(), record)
	if err != nil {
		fmt.Println(err)
		return
	}
	reviewed, err := model.Smooth(context.Background(), record)
	if err != nil {
		fmt.Println(err)
		return
	}
	liveNormal, err := live.Posterior.At(0, 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	reviewedNormal, err := reviewed.Posterior.At(0, 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("initial live normal=%.1f; after review normal<0.02=%t\n",
		liveNormal, reviewedNormal < 0.02)
	// Output: initial live normal=0.9; after review normal<0.02=true
}
```

This example demonstrates **why a smoother must not be backfilled into a real-time risk dashboard as if it were available at the old timestamp**. The retrospective result is useful for incident reconstruction, not for proving what an operator knew at the time.

<a id="264-training-separate-machines-or-user-sessions"></a>

### 29.4. Training separate machines or user sessions

For an application training on independent runs, use `hmm.FitCategorical(ctx, sessions, initial, opts)` or `hmm.FitGaussian(ctx, batches, initial, opts)`. Every inner sequence draws its first state from `Prior`; there is **no** transition from the end of one record into the next. The E-step accumulates `gamma` at the first observation of each record, and `xi` only inside that record. The regularization parameter `Pseudocount=lambda` means symmetric Dirichlet `alpha=1+lambda`; convergence is measured by **penalized** log likelihood, not raw likelihood.

```text
Session A: view → compare → checkout  |END|
Session B: view → compare             |END|
          ^                            ^
        Prior draw                   Prior draw

Forbidden fabricated transition: checkout(A) → view(B)
```

`FitOptions{}` uses 100 EM steps, relative objective tolerance `1e-6`, no Dirichlet pseudocount and Gaussian `VarianceFloor=1e-8` feature². `FitGaussian` requires the supplied *initial* variance to be at least the floor. Failure due to iteration exhaustion (`ErrNotConverged`) or an objective decrease (`ErrNumerical`) can include the **last accepted model** for diagnostics; neither is convergence. Other invalid-input/cancellation failures return nil results.

<a id="265-a-safe-operational-pipeline"></a>

### 29.5. A safe operational pipeline

```text
    series.Validate timestamps ----> gap policy, no invented observations
               |
    series transforms + Valid mask --> choose usable causal features
               |
    stats fitted on TRAINING only --> frozen means/scales where needed
               |
    categorically encode OR create a finite T×D matrix
               |
    hmm.NewCategorical / hmm.NewGaussian  ----> immutable ModelID
               |
      +--------+----------------------+-------------------+
      |                               |                   |
      v                               v                   v
FilterStep for live                 Smooth for          Decode for joint
alerts (no future)                 incident review     historical path
      |
 archive snapshot together with model ID; do not edit its shared slice
```

PCA may supply **frozen** train-only features before Gaussian HMM if the application's dimensionality model warrants it; do not fit a fresh PCA basis on each observation. SAX symbols can be categorical observations only with a **stable encoder** and a clear window-end timestamp, and cannot retroactively justify earlier decisions. Full-covariance Gaussian modeling, semantically fixed state labels, threshold calibration and state serialization belong outside the current HMM API.

### Numerical correctness is not the same as staying in the logarithmic domain

A log-domain algorithm can still lose its posterior if it forms `-5e15 + log(0.7)` and later subtracts a rounded `-5e15` normalizer. `hmm` first removes a common Gaussian emission offset, then applies the small predictive log scores in that local frame. This keeps restored causal checkpoints normalized within `1e-12`. `Smooth` and the EM transition responsibilities use compatible local scaling, but remain **noncausal** by definition.

For Viterbi, an unrepresentable *score* is not a structurally impossible *path*; `ErrOverflow` and `ErrImpossibleSequence` must remain separate. For Gaussian EM, weighted population variance is measured around the **new** mean in a second old-model responsibility pass, not by subtracting raw squared moments. `Pseudocount` rows also use scaled normalization rather than evaluating `total + columns*lambda` in an overflowing register.

To see these choices in a practical scenario, run `go run ./examples/hmm`. It consumes fifteen synthetic, chronological order-book samples and emits only causal stress-incident transitions. For offline retrospective ECG and independently trained sensor-fleet demonstrations, run `go test -run '^Example' ./hmm`.

For the complete log-domain derivation, memory and error tables, MAP-EM objective, and runnable scenarios see [`HMM.md`](HMM.md), [`hmm/doc.go`](../econometrics/hmm/doc.go), and [`hmm/example_test.go`](../econometrics/hmm/example_test.go).

---

<a id="11s-arima-foundations-conditional-likelihood-differencing-and-anchored-forecasts"></a>

<a id="tutorial-arima-foundations-conditional-likelihood-differencing-and-anchored-forecasts"></a>

<a id="27-arima-foundations-conditional-likelihood-differencing-and-anchored-forecasts"></a>

## 30. ARIMA Foundations: Conditional Likelihood, Differencing and Anchored Forecasts

`github.com/lvlath/go/econometrics/arima` provides an auditable **conditional mean**
forecasting baseline for one scalar series with a fixed nonseasonal order.
It is an estimation-and-forecasting tool, not a simulator, volatility
filter, seasonality detector or missing-timestamp repair system.

<a id="271-fix-the-data-origin-and-the-statistical-estimand"></a>

### 30.1. Fix the data origin and the statistical estimand

ARIMA takes differences before applying the ARMA recurrence:

![ARIMA differenced-space recurrence](https://latex.codecogs.com/svg.image?y_t%3D%5CDelta%5Ed%20x_t%3Dc%2B%5Csum_%7Bi%3D1%7D%5Ep%5Cphi_i%20y_%7Bt-i%7D%2B%5Cvarepsilon_t%2B%5Csum_%7Bj%3D1%7D%5Eq%5Ctheta_j%5Cvarepsilon_%7Bt-j%7D)

`Order{AR:p,Difference:d,MA:q}` accepts `p,q=0..8` and `d=0..2`.
`Order{}` is **white noise**, not a search for the best order. Its drift
`c` is the intercept *after* differencing. In stationary differenced
coordinates, `E[y]=c/(1-sum(phi))`; with autoregressive terms,
`c` is therefore not the long-run per-period increase.

Conditional Gaussian fitting sets `b=max(p,q)` initial innovations to
zero, excludes these from SSE and uses `EffectiveN=(n-d)-b`. It requires
`EffectiveN > p+q+I(IncludeDrift)+1` to estimate the remaining terms.
Unlike exact diffuse Kalman fitting, this estimand assumes the specified
conditioning history and a profiled innovation variance `SSE/EffectiveN`.

<a id="272-two-historic-coordinates-are-needed-after-second-differencing"></a>

### 30.2. Two historic coordinates are needed after second differencing

```text
last known level x[n-1]
       |
       +--> d=1: add the future predicted first differences
       |
       +--> d=2: retain x[n-1]-x[n-2] as last known slope
                    |
                    +--> add predicted second difference to slope
                    +--> add updated slope to level

Example: [1, 3, 6], d=2, future accelerations [0, 0, 0]
         slope=3, next levels [9, 12, 15]
```

The forecast's `history` is the **only current origin**; the immutable
`Model` does not carry a live history cursor. It recomputes conditional
historical innovations before forecasting. Previously observed MA shocks
may contribute to short horizons; future expected innovations are zero.
Never integrate from zero or append previous forecasts as if they were
*observed* innovations.

<a id="273-predict-a-level-and-its-marginal-innovation-uncertainty"></a>

### 30.3. Predict a level and its marginal innovation uncertainty

The stationary ARMA impulse response has `psi[0]=1` and
`psi[j]=theta[j]+sum(phi_i*psi[j-i])`. After `d` cumulative integrations,
the level-response coefficients `Psi[j]` give
`sigmaSquared*sum_{j=0}^{h-1}Psi[j]^2`. For a zero-drift random walk with
`sigmaSquared=2`, three forecast variances are `[2,4,6]`; for a twice
integrated unit-variance white noise they are `[1,5,14]`.

This variance does **not** incorporate uncertainty about estimated
coefficients, shocks from omitted covariates or operational tail calibration.
The kernel uses `O(H)` horizon memory, not a dense `H x H` covariance.

<a id="274-runnable-service-queue-forecast-drift-is-measured-in-ticketsday"></a>

### 30.4. Runnable service-queue forecast: drift is measured in tickets/day

The fixture is a regularly sampled, illustrative daily backlog. Its model
is an explicitly drift-enabled integrated white noise, so fitting is
analytical and the public result still exposes the full variance trajectory.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/econometrics/arima"
)

func main() {
    backlog := []float64{
        200, 204, 207, 211, 215, 218, 222,
        225, 229, 233, 236, 240, 244,
    }
    fit, err := arima.FitIntegrated(context.Background(), backlog, 1, true)
    if err != nil {
        fmt.Println("fit:", err)
        return
    }
    forecast, err := fit.Model.Forecast(context.Background(), backlog, 3)
    if err != nil {
        fmt.Println("forecast:", err)
        return
    }
    fmt.Printf("drift=%.2f tickets/day; day+3=%.1f; variance=%.2f\n",
        fit.Model.Parameters().Drift, forecast.Mean[2], forecast.Variance[2])
    // Output: drift=3.67 tickets/day; day+3=255.0; variance=0.67
}
```

This is a **planning baseline**, not a guarantee of backlog counts or staff
needs. A production service must validate daily cadence (no silent weekend
slots), reserve future decisions for a chronological holdout, and decide
externally how to act on forecast uncertainty.

<a id="275-validation-identity-and-release-discipline"></a>

### 30.5. Validation, identity and release discipline

`FitWithDrift`, `FitWithoutDrift`, `FitARMA` and `FitIntegrated` only
select policies over `Fit`; `ForecastNext` delegates to `Forecast(H=1)`.
`New` validates supplied parameters through strict AR/MA Schur conditions
and never clips a unit root. An uninitialized model cannot forecast.
`Parameters()` returns detached arrays; `Model.ID()` is a versioned
SHA-256 fingerprint, **not** data provenance or a digital signature.

Fitting uses deterministic bounded L-BFGS when `p+q>0`. An exhausted
solver may return the last accepted model **with** `ErrNotConverged`, which
is a failed deployment gate; cancellation returns no partial result.
A valid immutable model supports concurrent independent forecasting
against stable histories. `FitResult.IsNil()` checks only pointer presence.

For a complete error table, conditional likelihood derivation, independent
AR(1)/MA(1)/integrated oracles, tested operational examples and complexity,
continue to [`ARIMA.md`](ARIMA.md), [`arima/doc.go`](../econometrics/arima/doc.go),
[`arima/example_test.go`](../econometrics/arima/example_test.go) and
[`examples/arima/main.go`](../examples/arima/main.go).

---

<a id="11r-gjr-garch-foundations-causal-leverage-variance-forecasts-and-auditable-qmle"></a>

<a id="tutorial-gjr-garch-foundations-causal-leverage-variance-forecasts-and-auditable-qmle"></a>

<a id="28-gjr-garch-foundations-causal-leverage-variance-forecasts-and-auditable-qmle"></a>

## 31. GJR-GARCH Foundations: Causal Leverage, Variance Forecasts and Auditable QMLE

`github.com/lvlath/go/econometrics/gjrgarch` answers a different question from the price-path
simulators: **given returns observed so far, what variance should be assigned
to the next return, and how strongly does a negative shock change it?**
The immutable model is a stationary GJR-GARCH(1,1) conditional-variance model.
It does not generate price paths, select a trading position, or establish a tail
probability from a Gaussian QMLE fit.

<a id="281-the-information-boundary-is-the-algorithm"></a>

### 31.1. The information boundary is the algorithm

Let `r[t]` be the return observed at index `t`, `epsilon[t]=r[t]-Mean`, and
`h[t]` the variance assigned **before** observing `r[t]`. Then

![GJR-GARCH causal variance recursion](https://latex.codecogs.com/svg.image?h_%7Bt%2B1%7D%3D%5Comega%2B%28%5Calpha%2B%5Cgamma%5Cmathbf%7B1%7D_%7B%5C%7B%5Cepsilon_t%3C0%5C%7D%7D%29%5Cepsilon_t%5E2%2B%5Cbeta%20h_t)

For symmetric standardized innovations, `rho=Alpha+Beta+Gamma/2` is less than
one, and `Omega/(1-rho)` is the stationary unconditional variance. The negative
shock coefficient `Alpha+Gamma` must be nonnegative, **but Gamma itself may be
negative**. That allows the model to represent reversed asymmetry without
invalidating variance nonnegativity.

```text
past information                     new information
----------------                     ---------------
return[0], h[0] -> State(epsilon[0], h[0], Steps=1)
                         |            return[1] arrives
                         v                   |
                 compute h[1]                |
                 from epsilon[0], h[0]       |
                         |                   v
                         +------------> record epsilon[1]
                                        State(epsilon[1], h[1], Steps=2)
```

`Filter(returns, initialVariance)` returns `[h[0],...,h[T-1]]` with its first
entry **exactly the supplied** `initialVariance`. `Step(state, newReturn)`
computes the new variance from the *old* state first; the incoming return
cannot change the variance assigned to itself. `ModelID` prevents replaying a
stored state under different parameter bits or a different model policy.
`InitialState` is the explicit, valid first-observation constructor: the zero
`State` is not a valid starting point.

<a id="282-three-forecasting-quantities-that-must-not-be-confused"></a>

### 31.2. Three forecasting quantities that must not be confused

| Quantity | Public API | Interpretation |
| --- | --- | --- |
| First next variance | `Model.ForecastNextVariance(state)` | Exact conditional variance after the latest **known** shock |
| `H` future expected variances | `Model.ForecastVariance(state, H)` | One known-shock transition, then `Omega+rho*h` for future unknown shocks |
| Expected-variance implied volatility | `Model.ForecastVolatility(state, H)` | `sqrt(E[h])`, **not** `E[sqrt(h)]` and not a VaR distribution |

The forecast long-run level is `Omega/(1-rho)`; convergence can be very slow
when persistence approaches one. Forecasting is **not** future conditioning:
horizons two and later integrate over future symmetric innovations instead of
inventing their signs. `H >= 1` and a valid model-bound posterior are required.

<a id="283-runnable-equity-risk-workflow-prices-causal-state-asymmetric-stress"></a>

### 31.3. Runnable equity-risk workflow: prices, causal state, asymmetric stress

A risk service first converts positive, ordered closing prices into valid log
returns, rejecting the invalid warmup mask entry. It then maintains the same
return frequency throughout filtering and forecasting. The following prices
are a deterministic *illustrative fixture*, not historical market quotations.

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/econometrics/gjrgarch"
	"github.com/lvlath/go/timeseries/series"
)

func main() {
	closes := []float64{
		100, 100.8, 101.6, 100.4, 99.2, 98.1, 96.5, 95.0, 97.1,
		98.4, 96.2, 94.7, 92.0, 94.4, 95.3, 96.1, 94.5, 95.8, 97.2,
	}
	transformed, err := series.LogReturns(closes)
	if err != nil {
		fmt.Println("prices invalid:", err)
		return
	}
	returns := make([]float64, 0, len(closes)-1)
	for i, v := range transformed.Values {
		if transformed.Valid[i] {
			returns = append(returns, v)
		}
	}

	m, err := gjrgarch.New(gjrgarch.Parameters{
		Mean: 0, Omega: 0.00002, Alpha: 0.08, Gamma: 0.15, Beta: 0.72,
	})
	if err != nil {
		fmt.Println("model invalid:", err)
		return
	}
	variances, err := m.FilterStationary(context.Background(), returns)
	if err != nil {
		fmt.Println("filter failed:", err)
		return
	}
	state, err := m.InitialState(returns[len(returns)-1], variances[len(variances)-1])
	if err != nil {
		fmt.Println("state invalid:", err)
		return
	}
	curve, err := m.ForecastVariance(state, 10)
	if err != nil {
		fmt.Println("forecast failed:", err)
		return
	}

	// Compare signs at precisely the same previous conditional variance.
	down, err := m.InitialState(-0.03, state.LastVariance)
	if err != nil {
		fmt.Println(err)
		return
	}
	up, err := m.InitialState(0.03, state.LastVariance)
	if err != nil {
		fmt.Println(err)
		return
	}
	hDown, err := m.ForecastNextVariance(down)
	if err != nil {
		fmt.Println(err)
		return
	}
	hUp, err := m.ForecastNextVariance(up)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("returns=%d horizon=%d first_positive=%t down_gt_up=%t\n",
		len(returns), len(curve), curve[0] > 0, hDown > hUp)
	// Output:
	// returns=18 horizon=10 first_positive=true down_gt_up=true
}
```

The GJR model is not a market-data ingestion system: the caller must establish
trading-calendar continuity, units, timestamp order, and missing-bar policy
*before* passing returns. A half-hour gap represented as one adjacent return
must not silently masquerade as a five-minute observation.

<a id="284-training-is-a-separate-explicitly-constrained-operation"></a>

### 31.4. Training is a separate, explicitly constrained operation

`Fit(ctx, returns, Options{Initial:...})` deterministically optimizes the
**negative average** Gaussian quasi-log-likelihood. `Initial` has **no**
implicit default. Its objective begins with candidate-dependent
`h[0]=Omega/(1-rho)`; analytic derivatives include that initial condition.
The `VarianceFloor` rejects infeasible candidates and is never a clamp of
computed `h[t]`. The bounded Projected BFGS solver uses active-set KKT
projection through `matrix.SolveLeastSquares`, and 20 Armijo halvings.

`FitResult` contains a model, convergence history and **total** log-likelihood.
A result can coexist with `ErrNotConverged` (or late context cancellation):
**non-nil is not success**. Publish a new model to a production risk service
only after `err == nil`, `Diagnostics.Converged == true`, and independent
out-of-sample and residual checks. `EvaluateGaussianQMLE` evaluates one fixed
candidate's objective and five-coordinate analytic gradient; it is not a
holdout-continuation scorer because its variance initialization resets.

For an out-of-sample log-score, take the **last training** `State`; at each
held-out step, obtain `ForecastNextVariance(state)` *before* calling
`Step(state, observed)`. Compare this strictly chronological density loss with
symmetric GARCH (`Gamma=0`) and simpler risk baselines. Gaussian QMLE does not
certify parametric 99% VaR/ES or regulatory margin coverage by itself.

Continue with [`GJRGARCH.md`](GJRGARCH.md) for the numeric KKT constraints,
analytic gradient, error precedence and deployment checklist, and the
[GJR-GARCH FAQ](FAQ_%26_TIPS.md#13q-gjr-garch-faq-causal-variance-leverage-qmle-and-model-release)
for operational troubleshooting. Five operational examples and a full
prices-to-returns runner are in [`gjrgarch/example_test.go`](../econometrics/gjrgarch/example_test.go)
and [`examples/gjrgarch/main.go`](../examples/gjrgarch/main.go).

---

<a id="11w-ema-foundations-exact-levels-readiness-and-replay"></a>

<a id="tutorial-ema-foundations-exact-levels-readiness-and-replay"></a>

<a id="29-ema-foundations-exact-levels-readiness-and-replay"></a>

## 32. EMA Foundations: Exact Levels, Readiness, and Replay

An exponential moving average is a stateful level estimate. It answers
"what is the smoothed level of the observations accepted so far?" It does not
answer "what is the next observation?", "is this excursion statistically
significant?", or "should an action be taken?" Those questions require separate
models or policies. A signed sensor residual is as valid an EMA input as a
positive quote; both must be finite.

<a id="291-choose-the-seed-before-consuming-readiness"></a>

### 32.1. Choose the seed before consuming readiness

| Choice | Batch | Stream | First valid output |
| :--- | :--- | :--- | :--- |
| Exact mean of the first P observations | `ema.ComputeSMA(ctx, x, p)` | `ema.NewSMA(p)` | Original index P-1 |
| First represented observation | `ema.ComputeFirst(ctx, x, p)` | `ema.NewFirst(p)` | Original index 0 |
| Explicit policy object | `ema.Compute(ctx, x, opts)` | `ema.New(opts)` | Determined by `opts.Seed` |

Every successful batch has `len(Values)==len(Valid)==len(x)`. Incomplete SMA
positions are `+0/false`; valid numerical zeros are `+0/true`. Empty input is
successful with a non-nil result and non-nil empty arrays. `Result.IsNil()` checks
pointer presence only. It is not an empty-history, shape, or readiness predicate.

The period must satisfy `1 <= P < MaxInt`; no default is applied. `Options{}` is
invalid. P is an observation count, not a duration. A gap in a one-second feed
requires an explicit upstream decision: silently dropping a missing interval
changes the recurrence's meaning in physical time.

<a id="292-one-numerical-law-not-three-almost-equal-formulas"></a>

### 32.2. One numerical law, not three almost-equal formulas

The first SMA output is the exact sum of the represented first P values divided
by P and rounded once. Later outputs in both modes use:

![Sequential exact affine EMA](https://latex.codecogs.com/svg.image?E_t%3D%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7B%28P-1%29E_%7Bt-1%7D%2B2x_t%7D%7BP%2B1%7D%5Cright%29)

Here `previous` is the **already rounded** preceding output. The kernel does
not round alpha first, expand the entire history into one rational expression,
or form `x-previous`. Exact integer units of `2^-1074` preserve cancellation:
`[1e308,1,-1e308]` seeded at P3 ends at RN64(1/3), while P3 First on equal
opposite MaxFloat64 values ends at +0 without overflow. P1 directly selects the
current input; its only bit-identity exception is canonicalization of -0 to +0.

With P3 and `[1,2,3,4]`, SMA yields `[0,0,2,3]` and `[F,F,T,T]`; First yields
`[1,1.5,2.25,3.125]` with all positions valid. These seed modes represent different
histories, not different correctness levels. Keep one policy across comparisons.

<a id="293-build-smooth-and-consume-a-previous-baseline-diagnostic"></a>

### 32.3. Build, smooth, and consume a previous-baseline diagnostic

This complete program uses twenty synthetic completed-interval latency readings.
It marks a sustained change relative to the preceding baseline, while checking
every streamed output against the batch facade. The 15 ms / three-interval rule
is deliberately application-owned and illustrative, not an EMA parameter, a
statistical confidence claim, or an operational recommendation.

```go
package main

import (
	"context"
	"fmt"
	"math"

	"github.com/lvlath/go/indicators/ema"
)

// main flags a sustained latency change against the previous EMA level.
// It verifies streaming parity while keeping the diagnostic threshold outside EMA.
// Implementation:
//   - Stage 1: prepare completed intervals and an immediately ready reference.
//   - Stage 2: score each observation against the previously accepted level.
//   - Stage 3: consume the new level and verify every step against batch output.
//
// Behavior highlights:
//   - The current observation cannot dilute its own previous-baseline residual.
//
// Inputs:
//   - Twenty synthetic interval means in milliseconds, all at the same cadence.
//
// Returns:
//   - A deterministic review marker and a batch/stream parity summary.
//
// Errors:
//   - Any constructor, batch, or Push error stops consumption immediately.
//
// Determinism:
//   - Original interval order and exact bit/mask comparisons determine output.
//
// Complexity:
//   - Time O(n*W), space O(n+W) including the reference result, W=34.
//
// Notes:
//   - The fixture threshold is not a calibrated incident probability or SLA.
//
// AI-Hints:
//   - Do not calculate this residual using the already updated EMA value.
func main() {
	const period = 7             // Choose the smoothing horizon in accepted interval observations.
	const reviewDeltaMS = 15.0   // An illustrative caller policy, not an EMA default.
	const sustainedIntervals = 3 // Require consecutive excursions in this fixture.
	latencyMS := []float64{      // Completed intervals; no partial interval is admitted.
		48, 50, 49, 51, 48, 50, 49, 51, 50, 48,
		49, 51, 80, 84, 88, 92, 52, 50, 49, 48,
	}
	ctx := context.Background()                                // Reuse context rather than allocating per observation.
	reference, err := ema.ComputeFirst(ctx, latencyMS, period) // Independent batch facade.
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	stream, err := ema.NewFirst(period) // Cold-start behavior is explicit and immediate.
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	previous := ema.Value{} // No historical baseline exists before the first observation.
	consecutive := 0        // Diagnostic state belongs to the application, not the stream.
	identical := true       // Compare every accepted output, not merely the final scalar.
	for i, measurement := range latencyMS {
		value, err := stream.Push(ctx, measurement) // An error does not advance any local policy state.
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if previous.Valid && measurement-previous.Value > reviewDeltaMS {
			consecutive++ // Use the cached level from before the current Push.
		} else {
			consecutive = 0 // A normal interval breaks the sustained excursion run.
		}
		if consecutive == sustainedIntervals { // Emit once at the beginning of a review run.
			fmt.Printf("review-start-index=%d consecutive=%d\n", i, consecutive)
		}
		identical = identical && value.Valid == reference.Valid[i] &&
			math.Float64bits(value.Value) == math.Float64bits(reference.Values[i])
		previous = value // Only now publish the baseline for the next observation.
	}
	fmt.Printf("observations=%d first-ready=0 batch-parity=%t\n", len(latencyMS), identical)
	// Output:
	// review-start-index=14 consecutive=3
	// observations=20 first-ready=0 batch-parity=true
}
```

The residual subtracts the cached **previous** level, even though the current
Push has already succeeded. This preserves a causal pre-observation reference
without adding Snapshot or serialization to every iteration. The subtraction is
safe for this bounded fixture; a general adapter accepting arbitrary opposite
extremes must validate its own derived arithmetic independently of EMA.

<a id="294-a-checkpoint-is-more-than-the-visible-level"></a>

### 32.4. A checkpoint is more than the visible level

```text
Caller: validate identity, cadence, availability, ordering, and event uniqueness
                              |
                    finite accepted observations
                              |
                   EMA state + readiness mask
                              |
         authenticated envelope: Snapshot + last accepted source offset
                              |
                 New(same local Options) -> Restore
                              |
            skip replay duplicates; continue from the next source event
```

During SMA warmup, `Snapshot.Current` must remain +0. The real unfinished state
is the exact `SeedSum` decimal integer in `2^-1074` units. Replacing it with a
floating-point running mean loses information and breaks exact continuation.
The v1 identifier is `ema/affine-rn/v1`; mature and First states require
`SeedSum="0"`. The string grammar is canonical ASCII `0|-?[1-9][0-9]*`, at most
660 bytes, and its magnitude is bounded by Count times the maximum input units.

Construct the target with expected local options before Restore. Schema,
configuration, numeric, or phase mismatches return `ErrStateVersion` and leave
the old target untouched. A snapshot can rewind a stream; it does not enforce
monotonic source offsets or authenticate history. Typed lossless serialization,
external authentication, and atomic source-offset persistence remain essential.
See the [complete failover program](EMA.md#7-complete-checkpoint-and-replay-program).

<a id="295-error-and-ownership-boundaries-are-part-of-the-pipeline"></a>

### 32.5. Error and ownership boundaries are part of the pipeline

Compute validates context, options, output capacity, then all finite inputs
before the calculation pass. Any error returns a nil result. Push validates
context before receiver state and input, computes a private candidate, and checks
context again before commit. A failed Push returns `Value{}, err` without changing
Count. A successful warmup returns `Value{}, nil` **and does increment Count**.

Nil Push/Restore receivers return `ErrNilInput` after any earlier Push context
failure; Stream{} is not constructed and returns `ErrStateVersion`. Reset is a
no-op for nil/zero streams; Snapshot returns Snapshot{} for either. Classify
errors with `errors.Is`; do not compare diagnostic text. Count exhaustion at
MaxUint64 is `ErrOverflow`, never unsigned wraparound.

A result owns its arrays, but copying Result by value shares slice backing
storage. A stream has one owner; concurrent mutation or Snapshot during mutation
needs external synchronization. Independent streams and batches may run in
parallel with stable caller inputs.

<a id="296-place-ema-correctly-in-the-ecosystem"></a>

### 32.6. Place EMA correctly in the ecosystem

`series` can validate timestamps before EMA; EMA has no series import and does
not fill gaps. `stats` normalization is optional caller preprocessing, not a
hidden step. RSI uses Wilder smoothing and MACD has its own published rounding
and seed behavior; neither is silently delegated to this package. An EMA
centerline can be paired with an independently ready width series, but EMA alone
is not a Keltner channel, ATR, forecast, anomaly probability, or safety controller.
Use [Keltner](KELTNER.md) for the public EMA/Wilder ATR composition and its joint mask.

With W=34 words, Push uses O(W) time and fixed storage, with no internal heap
allocation, including seed completion. Compute uses two linear scans and O(n)
output arrays. Snapshot/JSON/logging and arbitrary Context implementations have
separate costs. Full proofs, resource boundaries, and verification commands are
in [EMA.md](EMA.md); operational failure modes are in the
[EMA FAQ](FAQ_%26_TIPS.md#13v-ema-faq-exact-smoothing-seeds-and-checkpoints).

---

<a id="11j-rsi-foundations-causal-wilder-momentum-and-recoverable-streaming"></a>

<a id="tutorial-rsi-foundations-causal-wilder-momentum-and-recoverable-streaming"></a>

<a id="30-rsi-foundations-causal-wilder-momentum-and-recoverable-streaming"></a>

## 33. RSI Foundations: Causal Wilder Momentum and Recoverable Streaming

`rsi` is a **causal scalar oscillator** over an already selected, chronologically
ordered, finite-positive price series. It retains two smoothed price-change
magnitudes, not a history of market bars. The caller determines what a close
means (daily settlement, minute-bar mark, or explicitly sampled quote midpoint),
validates source continuity, and selects a separate stream for each instrument
and period.

<a id="301-rsi-is-not-a-return-correlation-or-trading-signal"></a>

### 33.1. RSI is not a return, correlation or trading signal

| Question | Use | Key difference |
| --- | --- | --- |
| What was the most recent relative or logarithmic change? | `series.SimpleReturns` / `LogReturns` | One-step transformation, with the series domain and index mask |
| How strong have smoothed upward price changes been relative to downward ones? | `rsi.Compute` / `Stream.Push` | Wilder gain/loss recurrence after an explicit seed |
| What fixed-window lag pattern does the whole sample contain? | `acf.ComputeDefault` | Retrospective centered autocorrelation; not a causal online prefix |
| What hidden regime is supported by observations so far? | `hmm` filtering | Requires an externally configured probabilistic model; RSI is not one |

There are no RSI trading levels or automatic decisions in `rsi`. A downstream
risk or factor model can consume its numbers, but the model must separately
establish validation, calibration, holdout and decision policy.

<a id="302-from-a-price-to-a-fully-seeded-feature"></a>

### 33.2. From a price to a fully seeded feature

The first close is the **baseline**. For each later close, calculate one signed
difference, split it into a nonnegative gain and a nonnegative loss, and update
the two running averages in original input order. During the first `P` changes,
use the increasing divisor `1,2,...,P`; for all later changes use the fixed
Wilder divisor `P`.

```text
Accepted closing prices:    p0      p1      p2    ...    pP      p(P+1)
Price changes:              -       d1      d2    ...    dP      d(P+1)
Seed updates:               -       /1      /2    ...    /P      -
Wilder smoothing:           -        -       -    ...     -       /P
Validity:                   F        F       F    ...     T        T
Batch indexes:              0        1       2    ...     P       P+1
```

A `Result` always holds both `Values` and `Valid`, each with the input length.
**`Values[i]==0` does not prove RSI zero**; if `Valid[i]==false`, that zero
means only that the sample is still warming up. On a completely flat **valid**
window, RSI is 50; a strictly falling valid history may genuinely return 0.

The internal RSI conversion uses `min(avgGain,avgLoss)/max(avgGain,avgLoss)`
so it never needs a possibly overflowing sum or the unbounded `gain/loss`
quotient. A nonfinite arithmetic result is an `ErrOverflow`, never an
artificially clamped 0 or 100. See the [mathematical derivation](RSI.md#2-mathematics-price-changes-seed-and-wilder-smoothing).

<a id="303-one-process-batch-factor-preparation-and-the-live-recurrence"></a>

### 33.3. One process: batch factor preparation and the live recurrence

The following executable example uses **synthetic, deterministic** US-dollar
price marks for a monitoring pipeline. It checks the readiness count, then
compares every online result bitwise with the separately invoked batch facade
for the *same ordered input*. This tests cross-mode parity, not independent
mathematical correctness. The values do not claim to be
historical exchange prints or trading performance.

```go
package main

import (
	"fmt"
	"math"

	"github.com/lvlath/go/indicators/rsi"
)

func main() {
	closes := []float64{
		42120, 42185, 42210, 42165, 42270, 42330, 42305,
		42410, 42370, 42480, 42540, 42490, 42575, 42520,
		42610, 42695, 42620, 42730, 42705, 42800, 42750,
	}
	const period = 7

	batch, err := rsi.ComputePeriod(closes, period)
	if err != nil {
		fmt.Println("batch:", err)
		return
	}
	live, err := rsi.NewPeriod(period)
	if err != nil {
		fmt.Println("stream:", err)
		return
	}

	validCount := 0
	bitwise := true
	for i, closeD := range closes {
		value, valid, err := live.Push(closeD)
		if err != nil {
			fmt.Println("push:", err)
			return
		}
		if valid {
			validCount++
		}
		if valid != batch.Valid[i] || math.Float64bits(value) != math.Float64bits(batch.Values[i]) {
			bitwise = false
		}
	}
	last := len(closes) - 1
	fmt.Printf("closes=%d valid=%d last-ready=%t parity=%t\n",
		len(closes), validCount, batch.Valid[last], bitwise)
}
```

```text
closes=21 valid=14 last-ready=true parity=true
```

`ComputeDefault` selects `P=14`; `ComputePeriod` selects an explicit period;
`Latest` projects the **last** element of the full `Compute` result. In
particular, `Latest` is **O(n) time and O(n) temporary memory**, not a
constant-space historical streaming shortcut. A long-running feed should
initialize a `Stream` once and call `Push` in its one owner goroutine.

<a id="304-distinguish-an-invalid-quote-from-an-unseen-quote"></a>

### 33.4. Distinguish an invalid quote from an unseen quote

```text
accepted close A ──> accepted close B ──> invalid close (0 / NaN)
       |                     |                      |
       |                     |                  ErrDomain / ErrNonFinite
       |                     |                  state NOT changed
       |                     └─────────────────────────┐
       |                                               v
       |                                       next valid close C
       |                                       delta uses B, not bad quote

accepted sequence 101, 102, 104 (103 missing):
       upstream knows a gap ──> Stream.Reset() ──> next close becomes baseline
```

`Push` errors are transactional. They do not advance the accepted-price
counter, change `previous`, or alter either gain/loss average. A missing
sequence index or timestamp is a separate application-level continuity
failure: the package cannot recognize it from floating prices and will not
interpolate or guess. `series.Validate` can check a known timestamp cadence;
the caller decides whether to reject the window, segment it, or reset the
stream. A valid stream has no internal clock or source-sequence counter.

<a id="305-checkpoint-the-numeric-state-not-the-exchange-position"></a>

### 33.5. Checkpoint the numeric state, not the exchange position

```text
primary:  NewPeriod(P) -> Push ... -> Snapshot()
                                      |
                            serialized [Algorithm,
                             Config, Count,
                             FloatState, IntState]
                                      |
                             external MAC/signature
                                      |
standby: authenticate -> NewPeriod(P) -> Restore(snapshot)
                                      |
                        next UNSEEN close -> Push
```

The snapshot version is `rsi/wilder/v1`; `FloatState` is exactly
`[previous,avgGain,avgLoss]`; `IntState` has length zero. Its `Config`
fingerprint hashes the algorithm identifier and normalized period in
little-endian order. It is **not** an authentication code for `Count` or
`FloatState`. Use an external authenticated transport or MAC, a
binary64-preserving serialization, and separately persisted feed offsets.
`Restore` rejects malformed or mismatched state with `ErrStateVersion` without
mutating the destination; the schema cannot prove the historical origin of a
well-formed checkpoint. Reset preserves the configured period but starts
warmup anew.

<a id="306-complexity-ownership-and-test-criteria"></a>

### 33.6. Complexity, ownership and test criteria

- `Compute` is O(n) time and O(n) detached output; `Latest` has the same
  transient complexity through delegation. No batch error publishes a partial
  `Result`.
- `Push` takes O(1) time and O(1) private state with **zero heap allocations
  per step after `New`**, including warmup and rejection. Snapshot copies
  three float scalars into a detached slice and thus allocates outside the hot
  path.
- A mutable Stream belongs to one goroutine; `Snapshot`, `Restore`, `Reset`
  and `Push` cannot race with each other. Different streams are independent.
- Test a rational reference for small inputs, every batch/stream prefix,
  exact warmup masks, rollback on bad prices, checkpoint transfer at phase
  boundaries, and independently measured allocation regimes. An input/output
  pair agreeing with a second copy of the same algorithm is **not** an
  independent mathematical oracle.

Read [`RSI.md`](RSI.md) for numeric proofs, API and sentinel tables, and
[`../rsi/doc.go`](../indicators/rsi/doc.go) for the binding package charter. Six
executable, operational examples are in
[`../rsi/example_test.go`](../indicators/rsi/example_test.go), covering multi-period
factors, collateral marks, flat FX marks, authenticated failover,
order-book gaps and instrument warmup.

---

<a id="11k-macd-foundations-sma-seeded-ema-signed-momentum-and-checkpoint-replay"></a>

<a id="tutorial-macd-foundations-sma-seeded-ema-signed-momentum-and-checkpoint-replay"></a>

<a id="31-macd-foundations-sma-seeded-ema-signed-momentum-and-checkpoint-replay"></a>

## 34. MACD Foundations: SMA-Seeded EMA, Signed Momentum and Checkpoint Replay

`macd` turns one **ordered series of finite positive closes** into three causal,
index-aligned features: the difference of fast and slow price EMAs (`Line`),
an EMA of that signed difference (`Signal`), and their signed separation
(`Histogram`). It does not discover timestamp gaps, label observations,
calibrate crossover thresholds or place orders. It stores no price history in
its streaming recurrence.

<a id="311-choose-the-mathematical-question-before-the-indicator"></a>

### 34.1. Choose the mathematical question before the indicator

| Question | Appropriate package | Distinguishing law |
| --- | --- | --- |
| What is the adjacent return or log return? | `series.SimpleReturns` / `LogReturns` | One-step relative change with an explicit warmup mask |
| What is the balance of smoothed positive and negative price changes? | `rsi.ComputePeriod` | Wilder gain/loss averages, coefficient `1/P` after the seed |
| How far apart are two price trends, and how is their separation changing? | `macd.Compute` / `Stream.Push` | SMA-seeded Appel EMA with coefficient `2/(P+1)`, plus signed Signal and Histogram |
| Is a completed window serially dependent at some sample lag? | `acf.ComputeDefault` | Retrospective window statistic, not a streaming causal feature |
| What hidden regime is supported by evidence so far? | `hmm` filtering | Requires an independently fitted and validated probabilistic model |

The default MACD periods are 12/26/9. Each zero `Options` field independently
selects its default; after normalization require `1<=Fast<Slow` and
`Signal>=1`. The integer periods represent **observation counts**, not
seconds. One-minute and daily bars must never share a live Stream, even when
the periods match. MACD does not use RSI's Wilder coefficient.

<a id="312-derive-the-three-readiness-boundaries-do-not-guess-them"></a>

### 34.2. Derive the three readiness boundaries, do not guess them

For every EMA period `P`, collect the **first P observations of that EMA's
own input sequence**, and use their arithmetic mean as its initial seed.
Only after the seed is ready should the standard EMA recurrence begin:

![MACD EMA definition](https://latex.codecogs.com/svg.image?E_%7BP-1%7D%3D%5Cfrac%7B1%7D%7BP%7D%5Csum_%7Bi%3D0%7D%5E%7BP-1%7Dx_i%2C%5Cquad%20E_t%3D%5Cfrac%7BP-1%7D%7BP%2B1%7DE_%7Bt-1%7D%2B%5Cfrac%7B2%7D%7BP%2B1%7Dx_t)

Fast and Slow both start at the **first close**, not at different offsets.
The first valid MACD Line appears only when Slow has consumed `Slow`
prices. Signal begins its *own* SMA seed **there**, using the first `Signal`
*valid* Line observations. This gives the zero-based first-valid indexes:

![MACD first valid indices](https://latex.codecogs.com/svg.image?i_%7BLine%7D%3DP_%7BSlow%7D-1%2C%5Cqquad%20i_%7BSignal%7D%3Di_%7BHistogram%7D%3DP_%7BSlow%7D%2BP_%7BSignal%7D-2)

```text
Default MACD(12,26,9):
  close index                 0 .......... 11 .......... 25 ....... 33 ..... 47
  fast price EMA seed         |---12 samples---|
  slow price EMA seed         |-------------26 samples-------------|
  Line.Valid                  false through 24  | true from 25 onward
  signal EMA seed                                        |--9 Lines--|
  Signal.Valid                false through 32           | true from 33 onward
  Histogram.Valid             same as Signal.Valid
  Count after processing i    i+1 (only accepted closes count)
```

Every `Series` retains the same length as the input close history and has
both `Values` and `Valid`. An unready slot contains numeric `+0` and
`Valid=false`. A **valid** histogram can also be exactly zero: when
`Signal=1`, Signal equals Line and Histogram is identically zero *after*
the Line becomes ready. Never drop or blindly treat the warmup zeros as
real feature rows. The same rule applies to `Point.SignalValid`; a separate
`HistogramValid` field does not exist.

<a id="313-numeric-safety-is-distinct-from-indicator-sign"></a>

### 34.3. Numeric safety is distinct from indicator sign

Input closes must be **finite and strictly positive**. However, Line,
Signal and Histogram are **signed**; rejecting a negative Signal would
silently corrupt a valid downward-price phase. A direct seed sum can overflow
for many near-`MaxFloat64` prices even though their average is finite,
so the implementation uses a constant-state online mean. The later
signed Signal EMA avoids a potentially overflowing `sample-old` subtraction
when the operands have opposite signs by using a weighted convex combination.
This is finite-precision numerical protection, **not** an arbitrary-precision
or universally correctly rounded mean.

The canonical batch `Compute` and the streaming `Stream.Push` execute the same
recurrence, in the same order. For the **same binary64 inputs, normalized
options and execution environment**, every result value and validity mask
matches bitwise. This does not establish cross-toolchain last-bit portability
or the correctness of the recurrence by itself; the independent rational
fixtures in [`MACD.md`](MACD.md) establish the latter.

<a id="314-executable-batchstream-parity-and-warmup-failover"></a>

### 34.4. Executable batch/stream parity and warmup failover

This fixed **synthetic** 48-bar scenario includes a rising price trend,
a drawdown and a recovery. The batch is computed once. A primary stream
processes the first 29 bars, snapshots **after Line is ready but before
Signal is ready**, and an independent standby resumes from bar 29. Both
continued streams are compared bitwise with the batch; none of these
operations proves profitability or a market forecasting advantage.

```go
package main

import (
    "fmt"
    "math"

    "github.com/lvlath/go/indicators/macd"
)

func main() {
    // Synthetic 48-bar close history: rising trend, drawdown, and recovery.
    closes := make([]float64, 48)
    for index := range closes {
        switch {
        case index < 26:
            closes[index] = 100 + 0.4*float64(index)
        case index < 36:
            closes[index] = 110 - 0.5*float64(index-25)
        default:
            closes[index] = 104.5 + 0.3*float64(index-35)
        }
    }

    batch, err := macd.ComputeDefault(closes)
    if err != nil {
        fmt.Println("batch:", err)
        return
    }
    primary, err := macd.NewDefault()
    if err != nil {
        fmt.Println("primary:", err)
        return
    }
    matchesBatch := func(index int, point macd.Point) bool {
        return point.LineValid == batch.Line.Valid[index] &&
            point.SignalValid == batch.Signal.Valid[index] &&
            math.Float64bits(point.Line) == math.Float64bits(batch.Line.Values[index]) &&
            math.Float64bits(point.Signal) == math.Float64bits(batch.Signal.Values[index]) &&
            math.Float64bits(point.Histogram) == math.Float64bits(batch.Histogram.Values[index])
    }

    sameBits := true
    for index, closest := range closes[:29] {
        point, pushErr := primary.Push(closest)
        if pushErr != nil {
            fmt.Println("primary push:", pushErr)
            return
        }
        sameBits = sameBits && matchesBatch(index, point)
    }

    // The checkpoint is taken after Line readiness and during Signal warmup.
    standby, err := macd.NewDefault()
    if err != nil {
        fmt.Println("standby:", err)
        return
    }
    if err = standby.Restore(primary.Snapshot()); err != nil {
        fmt.Println("restore:", err)
        return
    }
    for index := 29; index < len(closes); index++ {
        first, pushErr := primary.Push(closes[index])
        if pushErr != nil {
            fmt.Println("primary push:", pushErr)
            return
        }
        second, pushErr := standby.Push(closes[index])
        if pushErr != nil {
            fmt.Println("standby push:", pushErr)
            return
        }
        sameBits = sameBits && matchesBatch(index, first) &&
            first.LineValid == second.LineValid &&
            first.SignalValid == second.SignalValid &&
            math.Float64bits(first.Line) == math.Float64bits(second.Line) &&
            math.Float64bits(first.Signal) == math.Float64bits(second.Signal) &&
            math.Float64bits(first.Histogram) == math.Float64bits(second.Histogram)
    }

    firstLine, firstSignal, readyHistogram := -1, -1, 0
    for index := range closes {
        if firstLine < 0 && batch.Line.Valid[index] {
            firstLine = index
        }
        if batch.Signal.Valid[index] {
            readyHistogram++
            if firstSignal < 0 {
                firstSignal = index
            }
        }
    }
    fmt.Printf("line-index=%d signal-index=%d histogram-rows=%d replay=%t\n",
        firstLine, firstSignal, readyHistogram, sameBits)
    // Output:
    // line-index=25 signal-index=33 histogram-rows=15 replay=true
}
```

```text
line-index=25 signal-index=33 histogram-rows=15 replay=true
```

For online feature consumption, check `SignalValid` before using Histogram,
and require the *previous* point to have been valid before testing for a
zero-line crossover. A newly valid signal is not itself a crossover. The
choice of strict signs, hysteresis, noise threshold or execution policy
belongs to the caller, **not** `macd`.

<a id="315-transactional-failures-offsets-and-checkpoint-trust"></a>

### 34.5. Transactional failures, offsets and checkpoint trust

```text
Validated ordered feed, with external instrument/cadence/offset
                   |
           Stream.Push(close)
                   |
           validate one close
                   |
         candidate Fast / Slow
                   |
           Line, then Signal
                   |
      All means and outputs valid?
               /       \
              no        yes
              |          |
     ErrOverflow;       commit whole Stream
     state unchanged    then publish Point

Active source offset K ── authenticate [Snapshot + offset K+1] ──> Standby
                                                                     |
                                                New(same Options), Restore
                                                                     |
                                                 first UNSEEN close (K+1)
```

A failed `Push` leaves **every** counter and mean unchanged; a rejected
`Restore` does not partially replace any state. Invalid closes are not
substitutes for missing bars. `Snapshot.Config` is the SHA-256 identity of
`"macd/sma-ema/v2"` and normalized period integers encoded little-endian;
it does **not authenticate `Count` or the six state values**. Persist the
source offset separately, authenticate the whole record using application
security, and avoid routing `uint64` offsets through lossy JSON/JavaScript
number conversions. `Reset` starts a new history with the **same periods**;
it is not gap interpolation.

For `Fast=1`, the current close is copied exactly into the fast EMA. For
`Signal=1`, Signal is bitwise identical to Line and Histogram is numerically
zero, not an invalid warmup value. The v2 executor rejects v1 checkpoints
through `ErrStateVersion`. Rebuild the original accepted prefix using the
same normalized options; see [MACD migration](MACD.md#migration-from-v1-to-v2)
before switching persisted artifacts or standby workers.

<a id="316-error-ownership-and-performance-boundaries"></a>

### 34.6. Error, ownership and performance boundaries

| Situation | Public contract |
| --- | --- |
| Invalid periods, including `Fast>=Slow` | `ErrInvalidOption` before price access |
| Nil batch vs allocated empty batch | `ErrNilInput` vs `ErrEmptyInput` |
| Nonfinite input anywhere vs finite nonpositive input | Whole-array `ErrNonFinite` scan precedes the `ErrDomain` scan |
| Unrepresentable arithmetic | `ErrOverflow`; batch result nil, streaming state unchanged |
| Nil vs zero-value Stream for `Push`/`Restore` | `ErrNilInput` vs `ErrStateVersion`; no panic |
| Malformed/incompatible Snapshot | `ErrStateVersion`, with the destination unchanged |
| Result/Series | Six independently allocated, caller-owned slices on success; `Result.IsNil()` checks pointer presence only |
| `Compute` | O(n) time and O(n) additional result memory |
| `Push` | O(1) time and state, with no heap allocations in the successful hot path |
| `Snapshot` | Two detached three-element slices; copying and serialization are outside the allocation-free `Push` promise |

`Stream` is mutable and belongs to one goroutine; `Snapshot`, `Reset`, `Restore`
and `Push` must not race with each other. Independent results may be read
concurrently while callers leave them unchanged. The caller must validate
sampling cadence and missing data upstream, e.g. with an explicit
`series.Validate` policy; `macd` does not import a timing framework.

For mathematical oracle tables, stable signed arithmetic, exact snapshot
layout and testing gates, continue to [`MACD.md`](MACD.md) and
[`macd/doc.go`](../indicators/macd/doc.go). Realistic deterministic usage pipelines
are in [`macd/example_test.go`](../indicators/macd/example_test.go).


---

<a id="11x-atr-foundations-exact-ranges-and-replay"></a>

<a id="tutorial-atr-foundations-exact-ranges-and-replay"></a>

<a id="32-atr-foundations-exact-ranges-and-replay"></a>

## 35. ATR Foundations: Exact Ranges and Replay

### Start with the measured quantity

EMA describes a smoothed **level**. ATR describes a smoothed **range**, measured
in the same units as H/L/C, not a percent, variance, or probability. A signed
spread can cross zero and still have a valid nonnegative ATR. Negative prices
are not an error; inconsistent candle geometry is.

At the first bar there is no earlier close: TR is `RN64(H-L)`. Subsequently,
TR includes the distance from the previous accepted close to the current
interval. For H=[10,13,12], L=[8,11,10], C=[9,12,11], TR is [2,4,2]. With P=2,
ATR is [0,3,2.5] and Valid is [false,true,true]. The first zero is unavailable;
a ready zero on a flat history is a real measurement.

### Select policy without inventing defaults

| Usage | Surface | Meaning |
| --- | --- | --- |
| Explicit configuration | `Compute(ctx,h,l,c,Options{Period:p})`, `New(Options{Period:p})` | No implicit default. |
| Explicit count | `ComputePeriod(ctx,h,l,c,p)`, `NewPeriod(p)` | Same canonical computation. |
| Explicit ATR14 convenience | `ComputeDefault(ctx,h,l,c)`, `NewDefault()` | `DefaultPeriod=14`, not a calendar interval. |

All positive int periods are valid, including MaxInt. No period-sized buffer is
retained. The seed is an exact mean of P already-rounded TR values. Every mature
step rounds the exact rational `((P-1)*previousATR+TR)/P` once. An EMA coefficient,
a rounded alpha, and a rolling mean are not interchangeable implementations.

### Close the ingestion loop

```text
source instrument + revision + next event
                    |
              admit closed bar
                    |
        Push -> error? ---- yes ---> quarantine; keep state and cursor
                    |
                    no
                    |
         consume TR / ATR / Valid
                    |
       persist Snapshot + next cursor atomically
```

An index is an accepted observation, not elapsed time. The caller checks order,
bar finality, missing records, and adjustment conventions. Do not use a rejected
bar's close as the next reference. A historical correction is not a new event:
restore a checkpoint before the correction and replay the corrected suffix.

For a pre-event expansion review, compare TR[t] against a **previously ready**
ATR[t-1]; using ATR[t] lets the shock modify its own baseline. This is a consumer
choice, not a library option. A valid zero or a nonrepresentable multiplier
requires a separate policy; no default trade or alert rule is implied.

### Transfer exact continuation, not a displayed mean

At Count=5/P=14, Current is +0 but SeedSum is generally nonzero. Saving only the
printed ATR loses all five warmup observations. Snapshot v1 preserves that exact
unsigned integer in 2^-1074 units, PreviousClose, Count, and complete Options.
Restore accepts only a constructed stream with matching configuration and valid
phase fields. It is atomic but not concurrent; one stream has one owner.

A valid state is not authenticated history. Save source identity, revision, and
next offset with the state; protect the storage envelope externally. Keep Count
as an integer across serialization rather than routing it through an untyped
binary64 JSON number. Repeated delivery and repeated observed prices are distinct:
the caller rejects duplicate event identities, not equal price values.

### Run a complete observed-data pipeline

The source fixture is a pinned twenty-record vendor demo capture, not a live
market query or independently verified exchange tape. Its first ATR14 is ready
on 2026-11-12; examples also include separately labeled synthetic signed and flat
stress histories. The standalone report checks bounded input, date order, typed
checkpoint transfer after five bars, and suffix bit parity. Read the source
provenance and full programs in [ATR.md](ATR.md#7-practical-use).

With W=34 fixed limbs, Push uses O(W) work and fixed storage, with zero internal
heap allocation. Compute performs one domain-validation scan and one numerical
scan, owns O(n) output, and returns nil on every error. The Result's IsNil method
checks pointer presence, not warmup. `atr` imports no EMA, stats, series, or core;
those packages can participate only in an explicit application composition.

See [ATR troubleshooting](FAQ_%26_TIPS.md#13w-atr-faq-signed-candles-readiness-and-replay)
for nil inputs, wrong candles, range overflow, checkpoint bounds, and zero ranges.

---

<a id="11af-bbands-foundations-exact-dispersion-and-independent-masks"></a>

<a id="tutorial-bbands-foundations-exact-dispersion-and-independent-masks"></a>

<a id="33-bbands-foundations-exact-dispersion-and-independent-masks"></a>

## 36. BBands Foundations: Exact Dispersion and Independent Masks

Bollinger Bands describe the dispersion of an already admitted scalar history
around its current-inclusive arithmetic mean. They are not an EMA, a Wilder
range, a prior-only extrema channel or a forecast. `bbands` accepts all finite
signed binary64 observations, including zero and subnormals. Period P counts
observations, not elapsed time. Choose the estimator and positive multiplier
explicitly; `ComputeClassic` selects P=20, k=2 and DDOF=0.

For each complete window `[i-P+1,i]`, let mu be its arithmetic mean, sigma the
square root of the centered squared sum divided by P-DDOF, and h=k*sigma.
The level channels are mu, mu+h and mu-h. PercentB is `0.5+(x[i]-mu)/(2*h)`
when exact sigma>0; Bandwidth is `2*h/mu` when exact mu>0. The ratios are
unitless fractions, calculated before publication of the levels. A published
PercentB of 1 is a rounded comparison, not a proof of exact boundary equality.

| Consumer needs | Required mask |
| --- | --- |
| Three level channels | `Valid` |
| Relative position, including below 0 and above 1 | `PercentBValid` |
| Relative width, including a defined zero | `BandwidthValid` |
| All five features in one model row | All three, intersected at the same original index |

### A complete signed-feature example

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/lvlath/go/indicators/bbands"
)

func main() {
    // Signed, already aligned observations in one unit; a controlled replay.
    x := []float64{-1, 0, 1, 2, 2, 2}
    r, err := bbands.ComputePopulation(context.Background(), x, 3, 2)
    if err != nil {
        log.Fatal(err)
    }
    for i := range x {
        if !r.Valid[i] {
            continue // The three level channels are still warming up.
        }
        fmt.Printf("i=%d center=%.1f", i, r.Middle[i])
        if r.PercentBValid[i] {
            fmt.Printf(" position=%.3f", r.PercentB[i])
        } else {
            fmt.Print(" position=NA")
        }
        if r.BandwidthValid[i] {
            fmt.Printf(" width=%.3f\n", r.Bandwidth[i])
        } else {
            fmt.Println(" width=NA")
        }
    }
}
```

```text
i=2 center=0.0 position=0.806 width=NA
i=3 center=1.0 position=0.806 width=3.266
i=4 center=1.7 position=0.677 width=1.131
i=5 center=2.0 position=NA width=0.000
```

At index 2 the exact mean is zero, not a missing center. Position remains
available, but the width ratio does not. At index 5 the window is constant:
all bands are ready and the positive mean admits a valid zero width, while
PercentB is undefined. This is why neither an all-purpose mask nor a zero-value
check is correct. `IsNil` checks pointer presence, not readiness.

### Causal composition and source admission

```text
admitted ordered source (units, revisions, available timestamps, gap policy)
   |-- BBANDS[t]: current-inclusive level / position / width + three masks
   |-- DONCHIAN[t]: prior-only range when explicitly selected
   `-- ATR: gap-aware range, independent readiness
                      |
                      v
       caller joins by original index and required masks
                      |
                      v
       frozen train-only transform / research review / external decision
```

Arrows are caller-side data composition, not Go imports. Do not compare a
current close against a current-inclusive band and call it a threshold fixed
before that close. To detect compression, compare a ready width to an external
reference made from strictly preceding ready observations. A later expansion
may be recorded only after its own observation becomes available. A missing
width must not be filled with zero or removed from time without an explicit
admission policy. To feed downstream matrix models, preserve the original row
indices when intersecting masks, and fit scaling only on the training split.

Each successful row depends only on its own full window. Whole-batch validation
still rejects NaN/Inf anywhere, even after an otherwise valid prefix. A revised
observation affects windows that include it; recompute those windows using the
same explicit P/DDOF/k and admitted history. No Stream or Snapshot is exposed.

### Numerical policy and resource envelope

Exact centered dyadic moments preserve the sign of the true mean and detect
zero dispersion without rounded variance or displayed width. For example,
`[1e16,1e16,1e16+2]` with P=3, k=0.1 and DDOF=0 has three coinciding displayed
bands but PercentB=7.571068 (rounded here for illustration). Compact reversible
integer grids and the universal 2^-1074 lattice use the same formula. Each
output is independently rounded nearest-even; a defined exact value outside
finite binary64 range fails the entire batch. No clamp, epsilon or raw-moment
subtraction is permitted. False payloads are +0; a defined rounded zero is
still valid. Nil/empty input is a successful empty result after validation.
Oversized P returns all warmup, without allocating P-sized storage.

The direct window kernel costs O(n+W*P) bounded-width operations,
W=max(0,n-P+1), with O(n) detached output and bounded numeric scratch. The
Classic preset is linear in n because P is fixed; there is no incremental
rolling recurrence or allocation-free guarantee. Check errors before masks,
use `errors.Is` for sentinels, and do not mutate shared input during a call.

The [five executable examples](../indicators/bbands/example_test.go) cover synthetic
compression, two-sided excursion review, a fixed historical EIA WTI/Brent
basis with separate flat controls, high-offset counter precision and a
synthetic p99 latency report comparing DDOF policies. None proves a trading
edge, future coverage or service reliability. See [BBANDS.md](BBANDS.md) and
[BBands FAQ](FAQ_%26_TIPS.md#13ae-bbands-faq-exact-dispersion-and-independent-masks).
Run `go test ./bbands -run '^Example' -count=1 -v` for the checked outputs.

---

<a id="11ag-keltner-foundations-composed-volatility-and-joint-readiness"></a>

<a id="tutorial-keltner-foundations-composed-volatility-and-joint-readiness"></a>

<a id="34-keltner-foundations-composed-volatility-and-joint-readiness"></a>

## 37. Keltner Foundations: Composed Volatility and Joint Readiness

<a id="341-choose-the-mathematical-object"></a>

### 37.1. Choose the mathematical object

`keltner` measures the envelope of a causal EMA(close) baseline plus/minus
k times Wilder ATR. It is not arithmetic rolling dispersion (`bbands`), a
rolling observed extrema range (`donchian`), a forecast or a strategy.
The independent P and Q count observations. `ComputeClassic` is an explicit
20/10/2/SMA preset; use `ComputeSMA` or `ComputeFirst` for other policies.
`Options{}` does not select defaults.

```text
admitted H/L/C (same history, units, source revision)
  close -> ema.Compute(P, seed) ------ E, E.Valid --+
  H/L/C -> atr.Compute(Q) ------------ A, A.Valid --+--> keltner: intersection + FMA
                                                       |
  close -> bbands.Compute(P, DDOF, k) ------------------+--> caller joins band masks
                                                           and interprets containment
```

The first two arrows represent actual composition inside Keltner; the BBands
join is caller-side only, not a production import. `series` can validate the
clock grid before these operations but no indicator repairs a missing bar.

<a id="342-warmup-is-a-law-not-a-plotting-choice"></a>

### 37.2. Warmup is a law, not a plotting choice

With `SeedFirst`, EMA is ready at 0; with `SeedSMA`, it is ready at P-1.
ATR is ready at Q-1. Joint readiness starts at their maximum, if that index
exists. Even a ready EMA must not leak its value into a masked Keltner row.

This complete signed-spread program isolates the independent seed behavior.
The first policy has P=5, Q=2, First; the second changes only the seed to SMA.
Both run on the same four finite closed bars, including a price gap.

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/lvlath/go/indicators/keltner"
)

func main() {
    high := []float64{-2, -2, -1, 0}
    low := []float64{-2, -2, -1, 0}
    closes := []float64{-2, -2, -1, 0}
    ctx := context.Background()
    first, err := keltner.ComputeFirst(ctx, high, low, closes, 5, 2, 2)
    if err != nil {
        log.Fatal(err)
    }
    sma, err := keltner.ComputeSMA(ctx, high, low, closes, 5, 2, 2)
    if err != nil {
        log.Fatal(err)
    }
    for i := range closes {
        fmt.Printf("index=%d first-ready=%t sma-ready=%t\n", i, first.Valid[i], sma.Valid[i])
    }
}
```

```text
index=0 first-ready=false sma-ready=false
index=1 first-ready=true sma-ready=false
index=2 first-ready=true sma-ready=false
index=3 first-ready=true sma-ready=false
```

At index 1 the First-seeded channel has three valid values of -2 and zero
width; the SMA-seeded channel remains unknown. At index 2 a flat intrabar
range still has nonzero TR because the preceding close differs. Do not drop
the unknown row or infer a missing value from numeric zero.

<a id="343-arithmetic-and-failure-boundaries"></a>

### 37.3. Arithmetic and failure boundaries

The dependencies publish their correctly rounded sequential values E and A.
Keltner copies E and computes `math.FMA(k,A,E)` and `math.FMA(-k,A,E)` once per
ready bar. There is no separately rounded product or reconstructed ATR.
Both rounded bands must be finite; a required TR can overflow before any
Keltner row is ready. All errors return nil. Check `errors.Is` for Keltner
categories; dependency overflow also retains the dependency cause.

Periods require 1<=P<MaxInt and Q>=1, multiplier finite positive. All-empty
nil/empty H/L/C succeeds after options admission; a nil channel with nonempty
history fails. Context/options/shape/capacity precede the whole-history finite
pass, then geometry; even masked bars are validated. Four detached slices
preserve indices. Time O(n), output O(n), intermediate workspace O(n);
25*n output bytes plus 26*n dependency slice bytes before overhead.

<a id="344-three-applications-three-distinct-information-sets"></a>

### 37.4. Three applications, three distinct information sets

- **Price-risk review:** compare today's closed observation to yesterday's ready
  upper band. Require three adjacent ready rows for a new crossing with a rising
  current centerline. Today's band itself is only a post-close reference.
- **Multi-horizon monitoring:** compare each policy's displayed width to its own
  prior ready width. The historical BTC-USD example reports expansion followed
  by cooling for 10/10/1.5 and 20/20/2. Finite displayed subtraction can lose
  true width; use ATR when its component is the feature you need.
- **Consolidation audit:** compute BBands independently; require both Valid
  masks, strictly inside displayed Keltner bands, and adjacent known true-to-false
  states for release. Unknown is not false; equality is not strict containment.

<a id="345-reproducible-replay-and-next-steps"></a>

### 37.5. Reproducible replay and next steps

Persist policy, original history origin and source revision with any exported
features. A historical correction can change every later recursive level or
range; a suffix-only calculation reseeds and need not match the original.
Successful prefixes before correction remain unchanged. Keltner has no Stream
or Snapshot. Errors never expose a partially computed prefix.

Read [KELTNER.md](KELTNER.md) for the exact formulas, API and numerical
boundaries; [the FAQ](FAQ_%26_TIPS.md#13af-keltner-faq-joint-readiness-rounding-and-causality) diagnoses common
failures. Run all five [examples](../indicators/keltner/example_test.go), which include
one historical fixture and four engineered stress scenarios, plus the
[standalone audit](../examples/keltner/main.go):

```sh
go test ./keltner -run '^Example' -count=1 -v
go run ./examples/keltner
```

---

<a id="11y-donchian-foundations-observed-ranges-and-information-sets"></a>

<a id="tutorial-donchian-foundations-observed-ranges-and-information-sets"></a>

<a id="35-donchian-foundations-observed-ranges-and-information-sets"></a>

## 38. Donchian Foundations: Observed Ranges and Information Sets

### Start with the boundary, not a trading rule

EMA smooths a level; ATR smooths a gap-aware range; Donchian selects observed
highs/lows over exactly P observations and reports their nearest-even midpoint.
It supplies no prediction interval, probability, position, order, or fill.
The caller owns time ordering, bar finality, aligned closes, and source revisions.

The most important option is the range's information set:

| Intent | Call | Window at row t | First ready |
| --- | --- | --- | --- |
| Draw a finalized-bar overlay | `donchian.ComputeIncludeCurrent(ctx,h,l,p)` | `[t-p+1,t]` | `p-1` |
| Compare with a preceding range | `donchian.ComputeExcludeCurrent(ctx,h,l,p)` | `[t-p,t-1]` | `p` |
| Use a stored policy value | `donchian.Compute(ctx,h,l,opts)` | Explicit `opts.ExcludeCurrent` | According to mode |

Neither wrapper has an implicit default period or an independent numerical kernel.
`Options{}` is invalid; every positive int period, including MaxInt, is admitted.
A period counts supplied observations, not calendar days or elapsed sessions.

### Watch what the current bar changes

The following complete program uses synthetic bounded candles to isolate the
information-set choice. Closes are finite and inside the corresponding candles;
Donchian validates only H/L, so the application must establish that close contract.

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/indicators/donchian"
)

func main() {
	const period = 3 // An explicit observation count, not a default.
	high := []float64{12, 14, 13, 50, 16}
	low := []float64{9, 10, 11, 12, 12}
	closed := []float64{11, 13, 12, 45, 15}
	ctx := context.Background()

	// The overlay deliberately includes the current finalized observation.
	overlay, err := donchian.ComputeIncludeCurrent(ctx, high, low, period)
	if err != nil {
		fmt.Println("overlay error:", err)
		return
	}
	// The comparison baseline excludes that same observation.
	prior, err := donchian.ComputeExcludeCurrent(ctx, high, low, period)
	if err != nil {
		fmt.Println("prior error:", err)
		return
	}
	for i, ready := range prior.Valid {
		if !ready || !overlay.Valid[i] {
			continue // Preserve alignment; never treat warmup as an observed zero.
		}
		fmt.Printf("bar=%d prior-upper=%.0f current-upper=%.0f close=%.0f above-prior=%t\n",
			i, prior.Upper[i], overlay.Upper[i], closed[i], closed[i] > prior.Upper[i])
	}
}
```

Output:

```text
bar=3 prior-upper=14 current-upper=50 close=45 above-prior=true
bar=4 prior-upper=50 current-upper=50 close=15 above-prior=false
```

At row 3 the current high becomes 50. The current-inclusive overlay therefore
moves to 50, while the preceding upper remains 14. Include-current is not
inherently noncausal after bar finality; it simply answers a different question.
For a consistent candle, close<=high<=inclusive Upper, so a strict upper breakout
against that inclusive boundary cannot occur. A comparison against the prior
range still does not imply execution at the known signal close.

### Admit data before consuming aligned output

`Result` owns Upper, Middle, Lower, and Valid of input length. A false mask means
all three numeric payloads are +0 and unavailable. A true mask may legitimately
accompany three zeros. `IsNil()` checks only pointer presence. Empty H/L, including
nil/empty combinations, succeed with non-nil empty channels after validation.

Context precedes options, shape, a complete finiteness scan, then the first bad
finite high<low candle. A nil/nonempty mismatch matches both ErrShape and ErrNilInput;
a later NaN outranks an earlier finite geometry failure. Even the final excluded
bar and wholly masked histories are validated. A failed batch returns nil, not
a partly trustworthy prefix. Numeric prefix causality is not partial-result admission.

Negative finite prices are valid. Upper/Lower retain selected input bits; latest
indices win equal extrema, including signed-zero ties. The exact-zero midpoint
is +0; negative nonzero means may round to -0. Do not use an epsilon to reinterpret
a mask, tie, shape mismatch, or sentinel category.

### Compose without shifting the meaning of a baseline

For a pre-bar normalized excursion, combine `channel.Valid[t]` from exclude-current
with a previously ready ATR at `t-1`, not automatically ATR at `t`. Both computations
must use the same source, row mapping, and units. Check t>0, both masks, a finite
positive scale, representable subtraction, and a finite quotient. ATR[t] includes
the current shock and therefore defines a different post-bar feature.

For a 10/50 width comparison, require both channel masks and a finite positive
slow width. Finite extrema and Middle do not guarantee finite Upper-Lower. A
flat range is not a missing bar and does not justify an arbitrary epsilon divisor.
For signed spreads, aggregate synchronized A-B observations, not differences of
independently timed leg extrema. See [Donchian composition](DONCHIAN.md#composition-revision-and-batch-boundaries).

### Keep batch boundaries and memory visible

Two monotonic deques give O(n) total work: each index enters and leaves each queue
at most once. One insertion can still remove O(P) candidates; the bound per bar is
amortized. Workspace is O(min(P,n)); wholly masked histories allocate no rings,
but the four owning outputs still require O(n) storage. This is not a zero-allocation API.

The three price channels are disjoint, capacity-limited views of one packed array.
Keeping only one channel retains that array; copying Result by value is shallow.
Independent calls on stable input are safe, but mutation requires caller coordination.
A chronological suffix needs preceding context (P-1 bars for include, P for exclude)
when computed independently. There is no Stream, Snapshot, or automatic overlap.

### Run the existing scenario suite

```sh
go test ./donchian -run '^Example' -count=1 -v
```

The five [executable examples](../indicators/donchian/example_test.go) cover a current-range
report, a prior-20 event audit, a 10/50 compression monitor, a synthetic negative
spread, and rejected-feed quarantine. The [fixture source](../indicators/donchian/test_helper_test.go)
labels the frozen vendor demo and synthetic data separately; examples do not make
live requests. Follow [DONCHIAN.md](DONCHIAN.md) for the midpoint proof, exact error
table, memory bounds, correction horizon, and complete verification commands, or
[Donchian FAQ](FAQ_%26_TIPS.md#13x-donchian-faq-windows-errors-and-range-safety) for troubleshooting.

---

<a id="11l-mfi-foundations-volume-weighted-typical-price-compensated-windows-and-recoverable-streams"></a>

<a id="tutorial-mfi-foundations-volume-weighted-typical-price-compensated-windows-and-recoverable-streams"></a>

<a id="36-mfi-foundations-volume-weighted-typical-price-compensated-windows-and-recoverable-streams"></a>

## 39. MFI Foundations: Volume-Weighted Typical Price, Compensated Windows and Recoverable Streams

`mfi` converts one instrument's aligned OHLCV candles into a **causal,
volume-weighted directional money-flow feature**. Its mathematical purpose is
narrow: measure the recent share of money flow assigned to rising versus falling
**typical prices**. It does not estimate aggressive orders, identify investors,
model market impact or issue trading recommendations.

<a id="361-mfi-rsi-and-macd-answer-different-questions"></a>

### 39.1. MFI, RSI and MACD answer different questions

| Question | Indicator and input | Numerical output |
| --- | --- | --- |
| How do recent positive/negative **closing-price changes** compare? | `rsi`, positive finite closes | Wilder-smoothed oscillator plus one readiness mask |
| How far apart are two smoothed **price trends**? | `macd`, positive finite closes | Signed Line, Signal and Histogram with distinct masks |
| Which **typical-price directions** received more *current traded volume*? | `mfi`, valid positive OHLC + nonnegative Volume | Bounded MFI `[0,100]` plus one readiness mask |

Different inputs imply different meaning. The volume unit must stay coherent
inside one instrument's MFI history. The library never infers whether a trade
was buyer- or seller-initiated from an OHLCV candle.

<a id="362-a-candle-is-not-a-transition"></a>

### 39.2. A candle is not a transition

For `t >= 1`, define the typical price and two directional contributions:

![MFI typical price](https://latex.codecogs.com/svg.image?TP_t%3D%5Cfrac%7BH_t%2BL_t%2BC_t%7D%7B3%7D)

![MFI positive flow](https://latex.codecogs.com/svg.image?F_t%5E%7B%2B%7D%3DTP_tV_t%5Ccdot%5Cmathbf%7B1%7D%5Cleft%5BTP_t%3ETP_%7Bt-1%7D%5Cright%5D)

![MFI negative flow](https://latex.codecogs.com/svg.image?F_t%5E%7B-%7D%3DTP_tV_t%5Ccdot%5Cmathbf%7B1%7D%5Cleft%5BTP_t%3CTP_%7Bt-1%7D%5Cright%5D)

The first candle only initializes `previousTypical`. From bar 1 onward,
every accepted candle creates **one slot**: positive flow, negative flow, or
zero on both sides. Even an authentic zero-volume candle or an unchanged
price occupies a slot and updates the previous typical price.

For an explicit period `P`, the output is valid after **P transitions**, at
zero-based bar index `P`:

![MFI formula](https://latex.codecogs.com/svg.image?MFI_t%3D100%5Cfrac%7BP_t%7D%7BP_t%2BN_t%7D)

```text
P=2; typical prices 1, 2, 1, 3; volume=1 throughout

bar index:      0           1            2            3
transition:    seed        +2           -1           +3
ring:          empty       [+2]         [+2,-1]      [-1,+3]
Valid:         false       false        true         true
Values:        0           0            66.666...    75
```

When both rolling sums are zero, MFI is exactly 50; positive-only is 100,
negative-only is 0. Validity and the numeric value are separate axes. A genuine
zero MFI is possible; a zero during warmup is a placeholder, not a signal.

<a id="363-one-computation-for-batch-and-stream"></a>

### 39.3. One computation for batch and stream

`Compute(Bars,Options)` validates the five-column shape before any element read,
creates one `Stream` and calls `Push` in ascending bar order. `ComputeCandles`
adapts existing `[]Bar` rows into five columns, then uses exactly the same
facade. `ComputeDefault` and `ComputePeriod` select a period; `Latest` returns
the last value and validity bit from a **full** batch evaluation.

A simple end-to-end example uses an ordered series of eight realistic synthetic
candles. It explicitly verifies batch/stream parity and the warmup boundary:

```go
package main

import (
    "fmt"
    "math"

    "github.com/lvlath/go/indicators/mfi"
)

func main() {
    rows := []mfi.Bar{
        {Open: 100, High: 101, Low: 99, Close: 100, Volume: 120},
        {Open: 100, High: 103, Low: 99.5, Close: 102, Volume: 170},
        {Open: 102, High: 102, Low: 99, Close: 100, Volume: 0},
        {Open: 100, High: 100.5, Low: 97, Close: 98, Volume: 200},
        {Open: 98, High: 101, Low: 97.5, Close: 100, Volume: 150},
        {Open: 100, High: 104, Low: 99, Close: 103, Volume: 240},
        {Open: 103, High: 103, Low: 101, Close: 102, Volume: 0},
        {Open: 102, High: 105, Low: 101, Close: 104, Volume: 180},
    }

    const period = 3
    batch, err := mfi.ComputeCandles(rows, mfi.Options{Period: period})
    if err != nil {
        fmt.Println("batch:", err)
        return
    }
    stream, err := mfi.NewPeriod(period)
    if err != nil {
        fmt.Println("stream:", err)
        return
    }
    same := true
    ready := 0
    for i, bar := range rows {
        value, valid, pushErr := stream.Push(bar)
        if pushErr != nil {
            fmt.Println("push:", pushErr)
            return
        }
        same = same && valid == batch.Valid[i] &&
            math.Float64bits(value) == math.Float64bits(batch.Values[i])
        if valid {
            ready++
        }
    }
    fmt.Printf("bars=%d ready=%d first-valid=%t parity=%t last=%.2f\n",
        len(rows), ready, batch.Valid[period], same, batch.Values[len(rows)-1])
    // Output: bars=8 ready=5 first-valid=true parity=true last=100.00
}
```

This data has two **observed** zero-volume candles. They are not missing
records. The complete pipeline and fixed `// Output:` expected text are
maintained by the package examples in [`../mfi/example_test.go`](../indicators/mfi/example_test.go).

<a id="364-how-numerical-stability-affects-operational-behavior"></a>

### 39.4. How numerical stability affects operational behavior

Avoid calculating `(High+Low+Close)/3` by first adding three near-maximum
float64 prices: their total can overflow even though their average is finite.
The kernel uses a High-anchored convex mean. It also avoids dividing a large
positive total by an almost-zero negative total to form a money ratio; the
smaller effective sum is divided by the larger before computing a bounded
percentage. **Raw money flow and each signed rolling sum must remain finite**.

The ring retains separate positive and negative contributions and Neumaier
compensated accumulators. Every `P` classified transitions, sums are replayed
from the candidate ring in oldest-to-newest order. Negative incremental drift
permits one emergency replay per epoch, not arbitrary clipping. Hence `Push`
has amortized `O(1)` time and no successful hot-path allocation, but a
**scheduled rebase is `O(P)`** and may affect gateway tail latency.

`DefaultPeriod=14` and `MaxPeriod=1<<20` bound memory. The two float64 rings
consume 16 MiB at the maximum period, excluding metadata. Values outside the
limit return `ErrInvalidOption` before allocating the rings.

<a id="365-separate-feed-integrity-numeric-state-and-checkpoint-trust"></a>

### 39.5. Separate feed integrity, numeric state and checkpoint trust

```text
Exchange candle + source offset + timestamp
              |
     timestamp/sequence validation (caller or series)
              |
      mfi.Stream.Push (only complete observed candles)
              |
      value + valid             Snapshot
              |                     |
      feature store         external MAC/signature
                                    |
                          persistent checkpoint + feed offset
                                    |
                         standby Verify -> Restore -> resume
```

An authentic zero-volume bar must be pushed; a *missing* candle must be
handled as a feed gap. If continuity is required, call `Reset` and begin a new
`P+1`-bar warmup. The `mfi` package does not create missing bars, resample a
calendar or store the original market-data timestamp.

`Snapshot` returns detached copies of physical ring slots, the previous
typical price, both Neumaier sums/corrections, cursor, epoch flag and Count.
`Restore` validates all of them before committing. `Snapshot.Config` is only
SHA-256 of public algorithm identity and period: **it is not a signature of
the checkpoint state**. Authenticate the full serialized checkpoint and track
the exchange offset externally to prevent replaying a bar twice after failover.

A `Stream` is mutable and single-owner, with no implicit locks. A failed `Push`
returns `(0,false,error)` and leaves state unchanged; on batch failure,
`Compute` returns a nil `*Result`. `Result.IsNil()` checks pointer presence,
not whether all warmup flags are false.

<a id="366-choosing-features-without-leakage"></a>

### 39.6. Choosing features without leakage

A safe MFI research pipeline preserves index alignment and source provenance:

```text
    OHLCV + timestamps (one coherent volume unit)
                |
      validate known grid and source sequence
                |
  MFI(14)    RSI(14)    MACD(12,26,9)
    |           |             |
 Values+Valid  Values+Valid  three Values+Valid pairs
    +-----------+-------------+
                |
       caller selects only fully valid timestamps
                |
         chronological train/holdout split
                |
        optional stats / OLS / ridge / PCA work
```

No package automatically fills time gaps or transforms an unready feature
value into a real zero. Policies for portfolio screening, thresholds, model
training and trade decisions remain external to `mfi`.

For rigorous equations, validation precedence (including the first failing
bar), numeric bounds, restore ABI and independent oracle tests, continue to
[`MFI.md`](MFI.md) and [`../mfi/doc.go`](../indicators/mfi/doc.go). For five runnable
operational stories see [`../mfi/example_test.go`](../indicators/mfi/example_test.go)
and `go run ./examples/mfi`.

---

<a id="11m-obv-foundations-cumulative-signed-volume-and-checkpointed-streams"></a>

<a id="tutorial-obv-foundations-cumulative-signed-volume-and-checkpointed-streams"></a>

<a id="37-obv-foundations-cumulative-signed-volume-and-checkpointed-streams"></a>

## 40. OBV Foundations: Cumulative Signed Volume and Checkpointed Streams

**On-Balance Volume (OBV)** answers a narrower question than the neighboring
price/volume indicators: *what is the cumulative amount of volume attached
to upward closing-price transitions, minus the volume attached to downward
transitions, since the selected series origin?* It does not use an EMA, moving
window, typical-price average, or a buyer/seller identity model.

<a id="371-an-observation-is-not-an-automatically-signed-trade"></a>

### 40.1. An observation is not an automatically signed trade

Given accepted closes `C[i]` and contemporaneous base volumes `V[i]`, the
first output is always positive zero. Only later bars are classified:

![OBV signed contribution](https://latex.codecogs.com/svg.image?OBV_0%3D0%2C%5Cqquad%20OBV_t%3DOBV_%7Bt-1%7D%2B%5Cbegin%7Bcases%7D%2BV_t%26C_t%3EC_%7Bt-1%7D%5C%5C-V_t%26C_t%3CC_%7Bt-1%7D%5C%5C0%26C_t%3DC_%7Bt-1%7D%5Cend%7Bcases%7D)

The very first candle has no previous close. Its volume is validated but
**never added**. There is no warmup mask: every successful `Valid[i]` is true.
A zero at index zero is a legitimate cumulative origin, and another zero may
reflect perfectly balanced contributions after cancellation.

| Close | Current volume | State transition | Output |
| ---: | ---: | --- | ---: |
| 100 | 700 | Seed only | 0 |
| 102 | 400 | Add +400 | 400 |
| 102 | 900 | Equal close: add zero, advance Count | 400 |
| 101 | 120 | Subtract -120 | 280 |
| 103 | 0 | Zero volume, update previous close | 280 |

The final example is subtle: after the last zero-volume candle, the next
close must be compared against `103`, not `101`. Dropping a real candle would
change future signs. The package compares closes as `float64` with **no
price epsilon**; upstream exchange metadata must determine whether a tick
really occurred or a data feed contains a gap.

<a id="372-the-strict-ohlcv-boundary-still-matters"></a>

### 40.2. The strict OHLCV boundary still matters

`obv.Compute(obv.Bars)` consumes five non-nil, positive-length, equal-length
columns and validates every Open/High/Low/Close/Volume field before calculating.
`obv.ComputeCandles([]obv.Bar)` accepts a non-nil row-oriented feed without
transposing it. Both require finite, strictly positive prices, finite
nonnegative volume, and `Low <= Open,Close <= High`. A malformed Open is
rejected even though the recurrence only reads Close and Volume.

Validation precedes arithmetic: Nil → Empty → Shape → earliest bad candle
(NonFinite before Domain within that candle) → Overflow. A failing batch
returns a **nil** result with a sentinel that callers classify using
`errors.Is`. The result arrays are detached and are not retained as views
into input columns. Do not mutate input buffers concurrently with either
batch facade.

<a id="373-why-an-ordinary-running-float64-sum-loses-information"></a>

### 40.3. Why an ordinary running float64 sum loses information

Suppose the accepted signed contributions are `+1e16`, `+1`, `-1e16`.
Ordinary `float64` accumulation loses the `+1` when the high component is
`1e16`, so the final value becomes zero. The `obv` engine retains a
Neumaier low-order **compensation** and publishes `sum+compensation`.
The mathematically expected result is `1` and the test verifies it against
an independent oracle.

This is improved binary64 arithmetic, **not** exact decimal or big-number
arithmetic. An unrepresentable accepted total or an exhausted observation
counter returns `ErrOverflow`. `Push` first computes the entire candidate
locally and leaves all prior state unchanged on any error, including a late
OHLCV validation failure. The exceptional cancellation-first rebase attempts
to avoid declaring overflow solely because an intermediate addition was too
large; it does not make the total unbounded.

<a id="374-a-feed-monitoring-pipeline-with-explicit-consumers"></a>

### 40.4. A feed-monitoring pipeline with explicit consumers

The sample below calculates a fixed four-bar market record and validates the
same observation order through streaming. The consumer can use a positive OBV
as an **investigation feature**, but neither this example nor the package
claims predictive accuracy or institutional participant identification.

```go
package main

import (
    "fmt"
    "math"

    "github.com/lvlath/go/indicators/obv"
)

func main() {
    session := []obv.Bar{
        {Open: 100, High: 101, Low: 99, Close: 100, Volume: 700},
        {Open: 100, High: 103, Low: 100, Close: 102, Volume: 400},
        {Open: 102, High: 102, Low: 101, Close: 102, Volume: 900},
        {Open: 102, High: 102, Low: 100, Close: 101, Volume: 120},
    }
    result, err := obv.ComputeCandles(session)
    if err != nil {
        fmt.Println("invalid input:", err)
        return
    }
    stream := obv.New()
    exactParity := true
    for index, candle := range session {
        value, valid, pushErr := stream.Push(candle)
        if pushErr != nil {
            fmt.Println("stream rejected candle:", pushErr)
            return
        }
        exactParity = exactParity && valid == result.Valid[index] &&
            math.Float64bits(value) == math.Float64bits(result.Values[index])
    }
    fmt.Printf("values=%v parity=%t\n", result.Values, exactParity)
    // Output: values=[0 400 400 280] parity=true
}
```

This is an independently checkable fixture; for production, upstream services
must establish contiguous source offsets, trustworthy OHLC geometry and a
stable volume unit. Positive affine transforms of prices preserve OBV only
when float64 rounding preserves all close comparisons.

<a id="375-handoff-without-inventing-checkpoint-authentication"></a>

### 40.5. Handoff without inventing checkpoint authentication

`Stream` contains last accepted close, sum, compensation and accepted Count.
`Snapshot` exposes `FloatState=[previousClose,sum,compensation]`, an empty
`IntState`, `Algorithm="obv/neumaier/v1"` and a `Config` SHA-256 of that
**fixed public algorithm string**. `Restore` validates schema and numeric
relations before atomically replacing the destination. This preserves
bit-equivalent continuation after an accepted snapshot.

However, a fixed public hash cannot authenticate mutable state. Your service
must authenticate the full checkpoint-plus-source-offset payload, enforce
replay protection, and resume at the next *unprocessed* bar. If the data feed
has a verified gap, explicitly `Reset()` and start a new epoch; do not fake
a zero-volume observation. One stream belongs to one goroutine, so detached
checkpoints rather than shared pointer mutation are the handoff boundary.

```text
upstream OHLCV feed --validate timestamps and units--> OBV Stream.Push
       |                                                  |
       | explicit gap policy                              +--> Values/Valid
       +--> Reset/new epoch                               |
                                                          +--> Snapshot
                                                               + external feed cursor
                                                               + application MAC/signature
                                                               --> standby Restore
```

<a id="376-combine-factors-without-leaking-future-observations"></a>

### 40.6. Combine factors without leaking future observations

Use the same **explicitly aligned chronological index** if pairing OBV with
`rsi`, `macd`, `mfi`, `series` or fitted models. Do not treat an invalid
RSI/MACD/MFI warmup placeholder as a real zero simply because OBV is valid
from index zero. Define split boundaries before training, and derive any
future label only from a historical training region where that label truly
exists. Indicator packages never make the prediction or trading decision.

For the detailed number model, error table, ABI, trust boundary and independent
oracles, continue to [`OBV.md`](OBV.md) and [`../obv/doc.go`](../indicators/obv/doc.go).
The five operational examples in [`../obv/example_test.go`](../indicators/obv/example_test.go)
cover a bounded price corridor, 100-instrument screening, resumed processing,
corrupt candle rejection and an explicit session reset. Run the independent
feed-offset illustration using `go run ./examples/obv`.

---

<a id="11n-ad-foundations-close-location-volume-and-deterministic-replay"></a>

<a id="tutorial-ad-foundations-close-location-volume-and-deterministic-replay"></a>

<a id="38-ad-foundations-close-location-volume-and-deterministic-replay"></a>

## 41. AD Foundations: Close-Location Volume and Deterministic Replay

**Chaikin Accumulation/Distribution (A/D)** converts one accepted OHLCV candle
into a signed fraction of its own volume. It addresses a different question
from `obv`: *where did this candle close relative to its own high/low range?*
`obv` instead asks whether today's close is above or below the previous close.
`mfi` compares typical prices over a fixed number of transitions and publishes
a bounded ratio with a warmup period.

<a id="381-why-the-first-candle-matters"></a>

### 41.1. Why the first candle matters

For `Low <= Close <= High`, define `left=Close-Low`, `right=High-Close`
and `spread=High-Low`. The close-location multiplier is `(left-right)/spread`
when the spread is positive, and **zero** for a valid flat candle. The
contribution is `multiplier*Volume`. A/D adds it to the running compensated
balance, starting from zero **before** the first candle:

![Chaikin A/D first-bar recurrence](https://latex.codecogs.com/svg.image?A_0%3Dm_0V_0%2C%5Cqquad%20A_t%3D%5Csum_%7Bi%3D0%7D%5Etm_iV_i)

| Accepted candle | Multiplier | Volume | Cumulative A/D |
| --- | ---: | ---: | ---: |
| `High=2, Low=1, Close=2` | `+1` | 3 | **3** (already on bar zero) |
| `High=2, Low=1, Close=1` | `-1` | 2 | **1** |
| `Open=High=Low=Close=1` | `0` | 100 | **1** |
| `High=2, Low=1, Close=1.5` | `0` | 100 | **1** |

All four observations have `Valid=true`, including the flat and midpoint
candles. There is no period, artificial zero seed, or invalid warmup prefix.
The cumulative balance is measured in **base-volume units**, and its sign
or level is not a direct count of active buying participants.

<a id="382-a-stable-multiplier-not-a-safe-looking-algebraic-shortcut"></a>

### 41.2. A stable multiplier, not a safe-looking algebraic shortcut

Never evaluate `2*Close-High-Low` at large price offsets: doubling a finite
price near `math.MaxFloat64` can overflow when the true multiplier is
perfectly finite. For positive validated OHLC, `left`, `right` and `spread`
are all finite and nonnegative, with `left,right <= spread`. The distance
formula gives a bounded `[-1,1]` multiplier without an epsilon clamp. A flat
candle returns zero **before** division.

For signed contributions `(+1e16,+1,-1e16)`, a plain `sum += delta` loses
the middle unit. The `ad` engine retains a Neumaier correction and publishes
`sum+compensation`; the example's terminal result is exactly `1`. In rare
intermediate-overflow cases, a cancellation-first rebase is attempted, but a
state that cannot be represented by the fixed recurrence returns
`ad.ErrOverflow`, not `+Inf` or a usable partial result. This is improved
floating-point arithmetic, not an unlimited-precision sum.

<a id="383-batch-and-streaming-on-a-realistic-shaped-feed"></a>

### 41.3. Batch and streaming on a realistic-shaped feed

The following eight **illustrative**, fixed intraday OHLCV records use one
share-volume unit and deliberately include upper closes, lower closes, a
flat candle, and a midpoint candle. A research consumer can observe a
positive cumulative A/D while the closing price falls; it must apply its
own separate analysis before interpreting that mismatch.

```go
package main

import (
    "fmt"
    "math"

    "github.com/lvlath/go/indicators/ad"
)

func main() {
    candles := []ad.Bar{
        {Open: 100, High: 102, Low: 98, Close: 102, Volume: 1200},
        {Open: 101, High: 103, Low: 99, Close: 100, Volume: 800},
        {Open: 100, High: 103, Low: 99, Close: 103, Volume: 900},
        {Open: 103, High: 104, Low: 100, Close: 101, Volume: 600},
        {Open: 101, High: 101, Low: 101, Close: 101, Volume: 150},
        {Open: 101, High: 102, Low: 98, Close: 100, Volume: 500},
        {Open: 100, High: 101, Low: 97, Close: 97, Volume: 750},
        {Open: 98, High: 102, Low: 96, Close: 99, Volume: 1800},
    }

    batch, err := ad.ComputeCandles(candles)
    if err != nil {
        fmt.Println("invalid feed:", err)
        return
    }
    stream := ad.New()
    bitwiseEqual := true
    for i, bar := range candles {
        online, valid, pushErr := stream.Push(bar)
        if pushErr != nil {
            fmt.Println("push failed:", pushErr)
            return
        }
        bitwiseEqual = bitwiseEqual && valid == batch.Valid[i] &&
            math.Float64bits(online) == math.Float64bits(batch.Values[i])
    }
    last := len(batch.Values) - 1
    fmt.Printf("first=%.0f last=%.0f close-change=%.0f parity=%t\n",
        batch.Values[0], batch.Values[last],
        candles[last].Close-candles[0].Close, bitwiseEqual)

    // Output:
    // first=1200 last=650 close-change=-3 parity=true
}
```

`Compute(Bars)` works on five aligned non-nil columns; `ComputeCandles([]Bar)`
processes rows directly, without five temporary transposition slices. Both
return detached `Values`/`Valid` arrays. `Latest` and `LatestCandles` are
honest **O(n) time and O(n) memory** projections of complete batch results;
for an allocation-free latest value, retain the last `Stream.Push` return.
`Result.IsNil()` reports whether the result **pointer** is nil, not whether
a balance is zero.

<a id="384-strict-rejection-stream-ownership-and-failover"></a>

### 41.4. Strict rejection, stream ownership and failover

The batch error order is **Nil -> Empty -> Shape -> any NonFinite -> any
Domain -> arithmetic**. The finiteness and geometry passes each cover the
entire input, so a later NaN outranks an earlier bad Open or Close. In
`Push`, nil receiver, current-bar finiteness, geometry and then arithmetic
are checked. On error, `Push` returns `(0,false,error)` and changes no
state; a failed batch returns nil, with no usable prefix. Use `errors.Is`
with `ad.ErrDomain`, `ad.ErrNonFinite` or `ad.ErrOverflow`, never inspect
error strings.

Snapshot v1 contains `Count`, `FloatState=[sum,compensation]`, empty
`IntState`, `Algorithm="ad/chaikin-neumaier/v1"`, and a fixed SHA-256 `Config`
of that **public algorithm identifier**. It has no previous close, unlike
OBV. The two float coordinates must be retained separately for bit-identical
continuation; `Restore` checks their finiteness, effective total and version
before committing. `Config` proves **schema compatibility only**, not that
a checkpoint has been authenticated. Bind an external feed offset,
instrument, base-volume unit and epoch into your service's authenticated
checkpoint and resume only from the next unprocessed bar.

```text
   ordered OHLCV + timestamps + base-unit metadata
                        |
              caller validates cadence
                        |
                  ad.Stream.Push
                        |
          value + true / error-atomic state
                        |
                detached Snapshot
                        |
       external authentication + source offset
                        |
           standby.Restore -> next source bar
```

A verified missing candle is not an observed zero-volume candle. The caller
must decide whether to reject, replay, or start a new cumulative epoch using
`Reset`; A/D does not interpolate missing bars. A `Stream` has no locks and
requires single-goroutine ownership or external synchronization. Independent
streams can run concurrently on stable input data.

To continue: read [`AD.md`](AD.md) for the numeric proof, sentinel precedence,
checkpoint ABI, complexity and test oracles, or
[`../ad/example_test.go`](../indicators/ad/example_test.go) for six executable
operational stories. For adjacent but mathematically different indicators,
see [`OBV.md`](OBV.md) and [`MFI.md`](MFI.md).

---

<a id="11z-vwap-foundations-exact-weights-explicit-anchors-and-replay"></a>

<a id="tutorial-vwap-foundations-exact-weights-explicit-anchors-and-replay"></a>

<a id="39-vwap-foundations-exact-weights-explicit-anchors-and-replay"></a>

## 42. VWAP Foundations: Exact Weights, Explicit Anchors, and Replay

### Choose the observation universe before calculating a mean

VWAP answers "what is the volume-weighted price of these admitted observations
since this explicit origin?" It does not choose an origin from later prices,
validate a trading calendar, or recover within-bar trade prices from a close.
Use one compatible instrument/price/weight unit per segment. For executions,
keep the market tape and own fills separate; for paired spreads, use synchronous
paired prices and corresponding completed matched quantities.

| Need | API | What remains explicit |
| --- | --- | --- |
| Whole segmented history | `vwap.Compute(ctx,p,v,reset,opts)` | Price definition, weights, and every reset flag |
| Same history with the only current policy | `vwap.ComputeDefault(ctx,p,v,reset)` | The first reset is still mandatory |
| Streaming observations | `vwap.New(opts)` / `vwap.NewDefault()` then `Push` | Context, current record, reset decision |
| Restart the unread suffix | `Snapshot` / `Restore` on a constructed stream | Source cursor/revision, units, authentication, and atomic persistence |

`Options{}` has no fields. Default wrappers only delegate and cannot infer
session boundaries. There is no rolling-period option. Session VWAP and AVWAP
use identical arithmetic under different caller-supplied origins.

### Readiness follows positive weight, not the number of observations

| Accepted row | Before any positive segment weight | After positive segment weight |
| --- | --- | --- |
| Zero volume, no reset | +0/false; Count increases | Previous output bits/true; Count increases |
| Positive volume, no reset | Becomes ready immediately | Exact sums and rounded mean update |
| Explicit reset | Clear the old segment before this row; readiness depends on this row's weight | Same rule; the old ready mean is not carried into the new segment |

A fresh/reset stream must receive reset=true before its first successful
observation. All prices are finite, even at zero weight; signed finite prices
are legal. Failed input commits neither Count nor the reset. An empty batch is
successful with non-nil empty channels, while `IsNil()` checks only pointer
presence. Error, readiness, and numerical zero are three different questions.

### Exact arithmetic does not mean an exact market-data reconstruction

The processor retains exact represented-binary64 volume sums and price-volume
products, then rounds each prefix ratio once to nearest-even. It avoids false
`1e308*1e308` overflow and preserves the unit residual in
`[1e308,1,-1e308]` with unit weights. A nonnegative-weight mean is bounded by the
prices with positive weight; the sign of a price does not invalidate that proof.
Exact zero is +0; legitimate negative nonzero underflow may produce -0.

These guarantees start **after** the adapter's price conversion. Close-volume
or HLC3-volume averages remain bar-price proxies. A correct benchmark does not
certify data completeness, choose an execution action, or quantify all trading
costs. [VWAP.md](VWAP.md) supplies the integer-unit proof and rounding details.

### Complete workflow: checkpoint, rejected reset, valid retry

The following twelve-record tape has two explicit session origins. It saves a
checkpoint after five accepted source records, restores a new stream, rejects
one deliberately corrupt reset, retries the valid record, and checks **every**
resumed output bit and mask against the batch route. Source offset and segment
Count diverge after the second reset. All tape data are engineered, not exchange
history. The in-memory JSON round trip does not implement durable storage.

```go
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/market/vwap"
)

// main replays two admitted sessions across a typed checkpoint and a rejected reset.
// The next source offset is separate from the observation count of the active segment.
// Implementation:
//   - Stage 1: build a twelve-row tape and compute its independent batch route.
//   - Stage 2: save a stream and source offset together, then restore a new instance.
//   - Stage 3: reject one corrupt reset, retry valid data, and compare every suffix bit.
//
// Behavior highlights:
//   - Zero-volume records survive replay and a failed reset preserves the old segment.
//
// Inputs:
//   - Engineered observations; session boundaries have already been admitted by the caller.
//
// Returns:
//   - Deterministic continuation diagnostics and the final segment benchmark.
//
// Errors:
//   - Construction, JSON, Restore, and Push failures are checked before publication.
//
// Determinism:
//   - Fixed source order, errors.Is classification, and Float64bits comparisons.
//
// Complexity:
//   - O(n*L+D*L) time and O(n+L+D) space, L=67, D<=1300; batch output is retained.
//
// Notes:
//   - The in-memory envelope is not durable atomic storage or an authentication layer.
//
// AI-Hints:
//   - Advance the source offset only after success and persist it atomically with state.
//   - Use Push with reset=true, not Reset followed by a fallible Push, for rollback.
func main() {
	// The two session origins are explicit, including their zero-volume opening records.
	price := []float64{100, 101, 102, 99, 104, 103, 98, 97, 101, 99, 100, 103}
	volume := []float64{0, 0, 4, 2, 2, 0, 0, 3, 1, 4, 0, 2}
	reset := []bool{true, false, false, false, false, false, true, false, false, false, false, false}
	const checkpointRows = 5 // Source position, not a VWAP period or a reset cadence option.
	ctx := context.Background()
	// Keep the batch artifact to check each resumed output, not only its printed value.
	batch, err := vwap.ComputeDefault(ctx, price, volume, reset)
	if err != nil {
		fmt.Println("batch:", err)
		return
	}
	stream, err := vwap.NewDefault()
	if err != nil {
		fmt.Println("construct:", err)
		return
	}
	// Process exactly the accepted prefix represented by the saved source offset.
	for i := 0; i < checkpointRows; i++ {
		if _, err = stream.Push(ctx, price[i], volume[i], reset[i]); err != nil {
			fmt.Println("prefix:", err)
			return
		}
	}
	// Keep transport position outside Snapshot; a later segment reset changes Count.
	type checkpoint struct {
		State      vwap.Snapshot // Exact arithmetic continuation, not a trade-history certificate.
		NextOffset int           // Next index in this bounded, immutable application tape.
	}
	saved := checkpoint{State: stream.Snapshot(), NextOffset: checkpointRows}
	encoded, err := json.Marshal(saved) // Typed serialization preserves uint64 Count and sum strings.
	if err != nil {
		fmt.Println("encode:", err)
		return
	}
	var loaded checkpoint
	if err = json.Unmarshal(encoded, &loaded); err != nil {
		fmt.Println("decode:", err)
		return
	}
	// Validate even application metadata before indexing the source tape.
	if loaded.NextOffset < 0 || loaded.NextOffset > len(price) {
		fmt.Println("invalid source offset")
		return
	}
	resumed, err := vwap.NewDefault()
	if err != nil {
		fmt.Println("construct resumed:", err)
		return
	}
	if err = resumed.Restore(loaded.State); err != nil {
		fmt.Println("restore:", err)
		return
	}
	fmt.Printf("checkpoint next=%d segment-count=%d\n", loaded.NextOffset, loaded.State.Count)
	// Record the first resumed position before advancing the envelope's cursor.
	firstResumed := loaded.NextOffset
	var current vwap.Value
	for i := firstResumed; i < len(price); i++ {
		if reset[i] {
			// Deliberate corruption demonstrates error atomicity; it is not a market observation.
			before := resumed.Snapshot()
			rejected, rejectedErr := resumed.Push(ctx, math.NaN(), volume[i], true)
			intact := errors.Is(rejectedErr, vwap.ErrNonFinite) && rejected == (vwap.Value{}) && resumed.Snapshot() == before
			if !intact {
				fmt.Println("reset rollback failed")
				return
			}
			fmt.Printf("reset row=%d rejected; previous segment intact=true\n", i)
		}
		// Retry the actual admitted record; only this success advances the source offset.
		current, err = resumed.Push(ctx, price[i], volume[i], reset[i])
		if err != nil {
			fmt.Println("suffix:", err)
			return
		}
		if current.Valid != batch.Valid[i] || math.Float64bits(current.Value) != math.Float64bits(batch.Values[i]) {
			fmt.Println("batch/stream mismatch")
			return
		}
		loaded.NextOffset = i + 1
	}
	// Refresh the envelope only after the accepted suffix; durable commit remains external.
	loaded.State = resumed.Snapshot()
	fmt.Printf("next=%d segment-count=%d VWAP=%.6f ready=%t\n",
		loaded.NextOffset, loaded.State.Count, current.Value, current.Valid)
	fmt.Printf("checked suffix rows=%d bit-parity=true\n", len(price)-firstResumed)
}
```

Output:

```text
checkpoint next=5 segment-count=5
reset row=6 rejected; previous segment intact=true
next=12 segment-count=6 VWAP=99.400000 ready=true
checked suffix rows=7 bit-parity=true
```

### Preserve the source boundary as carefully as the numerical boundary

Persist source identity, revision, next offset, anchor policy, and the typed
Snapshot atomically. Do not advance the cursor or consume a pending anchor on a
failed Push. Snapshot stores exact strings, not a rounded mean; Count is uint64
and must not be decoded through float64. Restore validates structure, not
history authenticity, and must target a stream constructed with New/NewDefault.

A separate `Reset()` is unconditional. `Reset(); Push(badRow)` loses the old
segment even though the Push is rejected. Transactional reset-plus-observation
is exactly `Push(ctx, price, volume, true)`.

A known event timestamp is not necessarily its delivery/availability timestamp.
Anchor a live feature only using currently available information; backfilling a
past anchor after an event confirmation is a different retrospective artifact.
The package has no timestamps and cannot prove this application policy.

### Compose with levels and ranges without contaminating the information set

VWAP is current-inclusive after each accepted row. A pre-observation comparison
uses an already available previous prefix **from the intended segment**, not an
accidentally carried previous session value. Combining with a prior Donchian
boundary or ATR scale requires matching row identities, source revisions, units,
and readiness. Check denominator domain and finite subtraction/division outside
the package; a ready signed or zero mean is not a valid positive-price bps divisor.

Independent batch chunks restart their history and require independent first
anchors. Continue through Stream or matching Snapshot plus the unread suffix.
A price/weight correction can change the rest of its segment; replay from before
the correction. An unchanged next reset isolates later values. Revised reset
flags or event availability require rebuilding that segmentation too.

### Keep errors, complexity, and verification explicit

Compute checks context, shape, first anchor, then rows in increasing index order.
Within a row nonfinite input precedes negative volume; an earlier finite negative
weight beats a later NaN. This differs from Donchian's global nonfinite scan.
Every error returns nil, not a valid prefix. Push returns Value{} without mutation
on any error. Numeric prefix causality is not partial-result publication.

With L=67 fixed limbs, Push has O(L) work and no internal heap allocation;
Compute uses two linear scans, O(n*L) time, O(n) owning output and O(L) workspace.
Snapshot/Restore have bounded O(D*L) work, D<=1300. Serialization, logging and
allocating custom contexts are separate; fixed storage is not a hard real-time
or out-of-memory guarantee.

Run the five [actual examples](../market/vwap/example_test.go) with
`go test ./vwap -run '^Example' -count=1 -v`. The frozen IBM vendor-demo bar proxy
is labeled separately from the four engineered execution/availability/recovery/
spread scenarios. [The guide](VWAP.md#verification-commands-and-integration)
contains the Go-only per-file coverage gate and complete verification commands;
[the FAQ](FAQ_%26_TIPS.md#13y-vwap-faq-anchors-exact-means-and-continuation)
addresses first anchors, zero weights, rollback and checkpoint trust.

---

<a id="11ai-cvd-foundations-classified-flow-and-completeness"></a>

<a id="tutorial-cvd-foundations-classified-flow-and-completeness"></a>

<a id="40-cvd-foundations-classified-flow-and-completeness"></a>

## 43. CVD Foundations: Classified Flow and Completeness

<a id="401-admit-a-causal-execution-tape"></a>

### 43.1. Admit a causal execution tape

Retain venue, instrument, integer quantity unit, classifier version, sequence IDs,
availability cutoff and the calendar-defined segment origins. Normalize sides
upstream. Exchange aggressor labels, causal BBO classification, tick rules and
signed interval proxies are distinct sources, not interchangeable observations.
A missing execution is not an Unknown(0) record. Preserve missing-sequence
evidence outside CVD.

<a id="402-compute-and-inspect-the-aligned-channels"></a>

### 43.2. Compute and inspect the aligned channels

For an admitted segment, Buy contributes +V, Sell contributes -V, and tracked
Unknown contributes zero to the signed prefix and V to a separate unsigned
prefix. Reset clears both prefixes **before** the current record. A positive
unknown quantity makes Complete false until the next reset; Valid remains true
on successful computation. No warmup or future observations are needed.

```go
trades := []cvd.Trade{
    {Side: cvd.Buy, Volume: 5},
    {Side: cvd.Sell, Volume: 3},
    {Side: cvd.Unknown, Volume: 2},
    {Side: cvd.Buy, Volume: 1},
    {Side: cvd.Sell, Volume: 4},
}
reset := []bool{true, false, false, false, true}
r, err := cvd.ComputeTracked(ctx, trades, reset, cvd.ExchangeAggressor)
if err != nil { return err }
fmt.Println(r.Cumulative, r.UnknownVolume, r.Complete, r.Valid)
// Cumulative:    [5 2 2 3 -4]
// UnknownVolume: [0 0 2 2 0]
// Complete:      [true true false false true]
// Valid:         [true true true true true]
```

This fragment assumes an active context, an error-returning caller and imports
`fmt` and `github.com/lvlath/go/market/cvd`. Use `ComputeStrict` to reject all Unknown
records (including zero quantity), or `Compute` for explicit Options. All three
require Method and actual reset flags.

<a id="403-compose-without-changing-the-measurement"></a>

### 43.3. Compose without changing the measurement

- Combine a common admitted execution population with VolumeProfile (where volume
  traded) and VWAP (volume-weighted price), not by equating their quantities.
- Compare prices and CVD at already observed highs; a rising price with falling
  CVD warrants quote/depth research, but does not prove absorption.
- Reconcile session endpoints against a separately day-anchored run only for
  disjoint comparable segments. Downstream addition/subtraction may require
  wider arithmetic even when every individual output fits int64.
- Gate downstream release using Valid, Complete, provenance and an external
  ingestion manifest. Complete cannot detect absent trades or wrong labels.

<a id="404-respect-exact-domains-and-recovery-boundaries"></a>

### 43.4. Respect exact domains and recovery boundaries

Sell(2^63) maps to MinInt64; Buy(2^63) is rejected. Every mandatory signed delta,
signed prefix and unsigned unknown prefix must fit. A later compensating trade
or reset cannot repair an overflowing prefix. All errors and cancellation return
nil, never a partial artifact. Empty equal-length slices produce non-nil empty
channels after option validation. Recompute corrected history from its actual
reset; arbitrary chunking inside a segment changes the question.

Time O(n), output O(n) (26 bytes of channel payload per record), auxiliary O(1).
See [CVD guide](CVD.md), [five checked scenarios](../market/cvd/example_test.go),
[standalone audit](../examples/cvd/main.go) and
[CVD FAQ](FAQ_%26_TIPS.md#13ah-cvd-faq-anchored-flow-and-provenance).

---

<a id="11ah-volumeprofile-foundations-exact-executed-volume-and-value-area"></a>

<a id="tutorial-volumeprofile-foundations-exact-executed-volume-and-value-area"></a>

<a id="41-volumeprofile-foundations-exact-executed-volume-and-value-area"></a>

## 44. VolumeProfile Foundations: Exact Executed Volume and Value Area

<a id="411-admit-the-execution-population"></a>

### 44.1. Admit the execution population

Fix venue, instrument, tick and lot units, half-open observation interval, source coverage and availability cutoff. Choose a grid without later information. A missing feed interval is not proof of zero executions. VolumeProfile is horizontal executed volume, not VWAP, order-book liquidity, a candle proxy or a return metric.

<a id="412-interpret-exact-bins"></a>

### 44.2. Interpret exact bins

For origin a, width w and B bins, a trade belongs to bin k exactly when a+k*w <= price < a+(k+1)*w. The exclusive upper endpoint must fit int64, but the signed span need not. All prices are checked before any volume arithmetic, including zero-lot trades. Checked uint64 sums preserve exact totals.

```go
opts := volumeprofile.Options{MinTick: 0, TicksPerBin: 1, Bins: 4, ValueAreaBPS: 7000}
trades := []volumeprofile.Trade{
    {PriceTick: 0, VolumeLots: 1}, {PriceTick: 1, VolumeLots: 4},
    {PriceTick: 2, VolumeLots: 3}, {PriceTick: 3, VolumeLots: 2},
}
r, err := volumeprofile.Compute(ctx, trades, opts)
if err != nil { return err }
if r.Valid {
    lo, _, err := opts.BinBounds(r.VAL)
    if err != nil { return err }
    _, hi, err := opts.BinBounds(r.VAH)
    if err != nil { return err }
    fmt.Printf("POC=%d VA=[%d,%d) lots=%d\n", r.POC, lo, hi, r.TotalVolume)
}
```

In an error-returning function with context and fmt available, this prints `POC=1 VA=[1,3) lots=10`. Coverage is seven lots. POC ties prefer the lowest index; the VA includes one adjacent bin per step, left on equal volume even when both are empty. At 10000 BPS, the process can stop before empty tails.

<a id="413-compare-and-compose-reports"></a>

### 44.3. Compare and compose reports

Use `Compute70Percent` or `ComputeFullVolume` for named policies and `Compute` for arbitrary BPS. Check `Valid` before decoding: zero total has `ReasonNoVolume`, allocated zero bins and -1 indices. Do not average POC or VA indices across sessions. Pool disjoint compatible executions or checked bin volumes, then compute the composite with the same grid. Retain original source identity and cutoff; the result alone cannot establish data completeness or forecast price movements.

The batch kernel is O(n+B) time and O(B) memory (B<=65536); cancellation and errors publish no partial result. See [VOLUMEPROFILE.md](VOLUMEPROFILE.md), [checked scenarios](../market/volumeprofile/example_test.go), [standalone audit](../examples/volumeprofile/main.go) and [FAQ](FAQ_%26_TIPS.md#13ag-volumeprofile-faq-exact-grid-and-value-area).

---

<a id="11aa-sessionlevels-foundations-previous-completed-session-levels"></a>

<a id="tutorial-sessionlevels-foundations-previous-completed-session-levels"></a>

<a id="42-sessionlevels-foundations-previous-completed-session-levels"></a>

## 45. SessionLevels Foundations: Previous Completed Session Levels

A prior-day high is the maximum of the *previous completed trading day*, not
the maximum of the previous P minutes. A prior-week close is the last observed
close in that completed week, not the maximum or a settlement-price substitute.
The current session's values cannot change its own reference.

### Manifest before mathematics

Supply `Session{Start, End, Complete}` descriptors over aligned finite H/L/C
slices, with `low <= close <= high`. `Start` is inclusive, `End` exclusive.
Cover `[0,n)` exactly, without gaps, overlaps, empty ranges or early incomplete
sessions. `Complete` is the caller's assertion of finality and accepted coverage.
A structurally valid manifest cannot prove exchange holidays, DST, trading halts,
corporate-action consistency or missing-minute coverage. Resolve those upstream.

```text
rows             0,1       2,3       4,5    |  6,7       8
week             W0 (complete)              |  W1 (incomplete)
day              D0        D1        D2     |  D3        D4 (live)
weekly reference masked    masked    masked |  W0        W0
daily reference  masked    D0        D1     |  D2        D3
```

The first day and first week are masked independently. Separate calls on the
same rows with different manifests are the correct way to obtain both scales.
`ComputeDefault`, `ComputeDaily`, and `ComputeWeekly` are thin wrappers over
`Compute(ctx,h,l,c,sessions,Options{})`. None infers a calendar or accepts a
period parameter. There is no stream or snapshot.

### Complete example: a multi-horizon opening-risk feature

Use an engineered tape with a shortened three-day week followed by one complete
day and a one-bar live day. Each aggregate is admitted by an external coverage
policy. The example intentionally uses the same input row domain for both calls;
no cross-frequency alignment is hidden. These are reproducible teaching values,
not exchange-audited historical prices. The consumer reports whether a finalized
close is strictly above both ready reference highs.

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/lvlath/go/market/sessionlevels"
)

func main() {
	ctx := context.Background()
	// Engineered observations: two admitted aggregated H/L/C bars per day,
	// except the final live day, which currently has one finalized bar.
	high := []float64{102, 104, 105, 106, 107, 108, 109, 111, 112}
	low := []float64{99, 100, 101, 103, 104, 105, 106, 107, 109}
	closePrices := []float64{101, 103, 104, 105, 106, 107, 108, 110, 111}

	// The caller has accepted a shortened three-day trading week. Day and
	// week partitions refer to exactly the same observed rows, not clock bins.
	daySessions := []sessionlevels.Session{
		{Start: 0, End: 2, Complete: true},
		{Start: 2, End: 4, Complete: true},
		{Start: 4, End: 6, Complete: true},
		{Start: 6, End: 8, Complete: true},
		{Start: 8, End: 9, Complete: false},
	}
	weekSessions := []sessionlevels.Session{
		{Start: 0, End: 6, Complete: true},
		{Start: 6, End: 9, Complete: false},
	}

	// Both facades delegate to the same kernel; only the partition differs.
	daily, err := sessionlevels.ComputeDaily(ctx, high, low, closePrices, daySessions)
	if err != nil {
		log.Fatal(err)
	}
	weekly, err := sessionlevels.ComputeWeekly(ctx, high, low, closePrices, weekSessions)
	if err != nil {
		log.Fatal(err)
	}

	// Preserve source indices and require both readiness masks. A comparison
	// with a finalized close describes an observation, not an assumed fill.
	for i := range closePrices {
		if !daily.Valid[i] || !weekly.Valid[i] {
			continue
		}
		fmt.Printf("row=%d day=(%.0f %.0f %.0f) week=(%.0f %.0f %.0f) above-both=%t\n",
			i, daily.PreviousHigh[i], daily.PreviousLow[i], daily.PreviousClose[i],
			weekly.PreviousHigh[i], weekly.PreviousLow[i], weekly.PreviousClose[i],
			closePrices[i] > daily.PreviousHigh[i] && closePrices[i] > weekly.PreviousHigh[i])
	}
}
```

Output:

```text
row=6 day=(108 104 107) week=(108 99 107) above-both=false
row=7 day=(108 104 107) week=(108 99 107) above-both=true
row=8 day=(111 106 110) week=(108 99 107) above-both=false
```

The prior week stays at 108/99/107 through all three rows. The prior day changes
only at the next day boundary (row 8), where the new PDH is 111. At row 8 the
close equals PDH, so strict `above-both` is false. Both features can be ready
while the current day and current week are incomplete. Row 6 closes exactly at
the two prior highs, so no strict exceedance is reported.

### Causality, replay and error admission

The kernel writes the preceding summary before updating private current extrema.
At a completed End it commits the selected maximum high, minimum low and final
close for the next interval. Earliest equal extrema retain their exact bits,
including signed zero; masked payloads are +0, but ready zero remains valid.
Time is O(n+s), owning output O(n), auxiliary state O(1) for n bars and s sessions.

Any nil H/L/C slice returns `ErrNilInput`; three non-nil empty slices and no
sessions succeed. After context and shape, `ErrSession` precedes prices, and
`ErrNonFinite` anywhere precedes a remembered finite `ErrBar`. A failed or
canceled call returns no partial result. `IsNil` checks only the result pointer.
Independent successful results own separate channels; a shallow Result copy
still shares those channels.

To replay inside a session, clip its End and mark it incomplete. Include a full
preceding session if the first requested output needs a ready reference; a batch
beginning with only current-session bars is correctly masked. A valid price
correction with fixed segmentation can affect only the immediately following
session's levels. Changed segmentation or source revisions require re-admission
and explicit recomputation. Store the selected calendar policy, row mapping and
as-of availability with the result, not in its numerical fields.

For a threshold before bar i, ensure the predecessor summary was actually
available by that time. A close comparison is observable only after its bar
finalizes. Donchian's prior P bars, VWAP's current-inclusive weighted prefix and
ATR's prior ready scale are distinct features; combine them only with aligned
units, masks and availability. Do not interpret a threshold crossing as a
trade or divide by a zero level without an independent consumer policy.

For the proof, exact error precedence and resource accounting, see
[SESSIONLEVELS.md](SESSIONLEVELS.md). Diagnose manifest and replay failures in the
[SessionLevels FAQ](FAQ_%26_TIPS.md#13z-sessionlevels-faq-manifests-readiness-and-causality).

---

<a id="11aj-fvg-foundations-causal-events-and-exact-width"></a>

<a id="tutorial-fvg-foundations-causal-events-and-exact-width"></a>

<a id="43-fvg-foundations-causal-events-and-exact-width"></a>

## 46. FVG Foundations: Causal Events and Exact Width

Use [`fvg`](../market/fvg/doc.go) when the question is whether the first and third
closed-bar ranges of a three-bar window are strictly disjoint by a specified
absolute amount. Unlike an aligned indicator channel, FVG returns a sparse
appearance-event ledger. It does not track open zones, orders or subsequent fills.

<a id="431-establish-the-observed-information-set"></a>

### 46.1. Establish the observed information set

Use one instrument, one unit system and one versioned continuous sequence of
finalized high/low bars. Caller-owned timestamps, source coverage and actual
availability determine whether a bar can be used. `series` can help inspect
cadence; do not compress its missing slots into neighboring observed bars.
Choose a fixed finite nonnegative `MinimumWidth` in native price units before
scanning. A tick or bps policy needs an external conversion and a preknown
reference. Negative prices and signed zero are allowed; nil slices are not.

<a id="432-separate-strict-geometry-from-the-exact-threshold"></a>

### 46.2. Separate strict geometry from the exact threshold

```text
first i-2                middle i-1                third i
high = 10                high = 13                 high = 14
low  =  8                low  =  9                 low  = 12
         [10 ................. 12]  <- zone, first high to third low
                                                   close -> ConfirmedAt=2
```

`low[i] > high[i-2]` defines a bullish candidate, `high[i] < low[i-2]` a
bearish one. The exact represented-input difference must be at least the
threshold; touching is never a gap. The middle bar must be valid but is not an
impulse filter. The canonical comparator rejects `1 - 2^-54 < 1` even though
rounded subtraction gives one, and accepts finite extreme endpoints when their
mathematical difference exceeds MaxFloat64. Do not reconstruct an acceptance
rule from a displayed width. See [FVG mathematics](FVG.md#3-mathematics-and-exact-width-decisions).

<a id="433-build-a-versioned-event-archive-not-a-dense-readiness-channel"></a>

### 46.3. Build a versioned event archive, not a dense readiness channel

<!-- executable: tutorial-fvg -->
```go
package main

import (
    "context"
    "fmt"
    "slices"

    "github.com/lvlath/go/market/fvg"
)

func main() {
    ctx := context.Background()
    high := []float64{10, 13, 14, 13, 11, 9}
    low := []float64{8, 9, 12, 11, 9, 7}
    opts := fvg.Options{MinimumWidth: 2}
    // Use only the bars admitted by the decision cutoff.
    early, err := fvg.DetectResult(ctx, high[:3], low[:3], opts)
    if err != nil {
        fmt.Println("error:", err)
        return
    }
    // Later archive replay adds events, not edits to earlier events.
    full, err := fvg.DetectResult(ctx, high, low, opts)
    if err != nil {
        fmt.Println("error:", err)
        return
    }
    prior := make([]fvg.Gap, 0)
    for _, event := range full.Gaps {
        if event.ConfirmedAt < early.BarCount {
            prior = append(prior, event)
        }
    }
    fmt.Printf("early=%d full=%d historical-preserved=%t\n",
        len(early.Gaps), len(full.Gaps), slices.Equal(prior, early.Gaps))
    for _, event := range full.Gaps {
        fmt.Printf("confirmed=%d direction=%d zone=[%.0f,%.0f]\n",
            event.ConfirmedAt, event.Direction, event.Lower, event.Upper)
    }
}
```

Expected output:

```text
early=1 full=2 historical-preserved=true
confirmed=2 direction=1 zone=[10,12]
confirmed=5 direction=2 zone=[9,11]
```

The later low crosses the first zone, but the event stays in the archive. The
example uses exact small integer fixture prices; it does not prove economic
performance. `Detect` is canonical; `DetectDefault` uses zero minimum;
`DetectWithMinimumWidth` selects an absolute cutoff. `DetectBullish` and
`DetectBearish` preserve all validation and select one stable subsequence.
`DetectResult` records all admitted bars and the supplied policy. `IsNil` checks
pointer absence; `Clone` separates event storage. A successful empty slice is
non-nil; every error returns nil. Even short histories validate all bars.

<a id="434-partition-safely-and-join-independent-features"></a>

### 46.4. Partition safely and join independent features

```text
admitted continuous closed H/L, one policy and data version
     |                         | caller-side prior reference / ready ATR
     v                         v
  fvg.Detect       ->       as-of feature join at ConfirmedAt
     |                         |
     +-------> immutable versioned event ledger
                                  |
                                  v
                  later crossing outcomes (separate research data)
```

For core `[s,e)`, scan `[max(0,s-2),e)` and rebase First, Middle, ConfirmedAt
by that base. Keep confirmations in `[s,e)` and merge in core order after all
workers succeed. Two preceding bars suffice for successful replay parity;
per-chunk error ordering need not equal global error ordering. No Stream or
Snapshot is implemented. A revised historical price affects the candidates at
its own index and two indices later if the grid and options remain unchanged;
revalidate the relevant windows and publish a new data version.

Caller-side joins with prior Donchian/session levels or a ready ATR must obey
actual availability. A current-bar ATR cannot be a pre-bar threshold. CVD and
VolumeProfile require their own coverage and units; geometry does not certify
liquidity. FVG has no production imports of these packages.

<a id="435-keep-outcomes-errors-and-resources-explicit"></a>

### 46.5. Keep outcomes, errors and resources explicit

On future bars strictly after confirmation, a bullish touch can be `low<=Upper`
and full crossing `low<=Lower`; for bearish use `high>=Lower` and `high>=Upper`.
Declare horizon and expiry policy before observation. Keep incomplete windows
censored rather than calling them unfilled failures; do not infer an executed
order from an OHLC crossing. The checked `futureFill` example uses a complete-
window rule, which marks every incomplete horizon censored. In a time-to-event
study, already observed crossings remain observed. Use chronological holdout
with no labels spanning the split and account for overlapping observations.

Error order: context, options, shape, nil slices, global nonfinite prices, then
geometry; use `errors.Is`. Cancellation polls every 1024 records per phase and
before publication. All failures return nil. Time O(n), O(g+1) result memory
and O(1) other workspace; directional projections temporarily retain all `g`
events. Input mutation during calls is unsupported. Read
[FVG guide](FVG.md), [five checked examples](../market/fvg/example_test.go),
[standalone session audit](../examples/execution_tape_audit.go) and [FVG FAQ](FAQ_%26_TIPS.md#13ai-fvg-faq-confirmation-width-and-replay).

---

</details>

<a id="doubleturn-foundations"></a>

## 47. DoubleTurn Foundations: Geometry, Crossing and Replay

Begin with [pivots](PIVOTS.md): a local extremum at i becomes available only
when its full strict window ends at i+Right. Its Index is a location, not a
release time. A double turn adds a second causality gate. Three consecutive
pivot emissions A,B,C must alternate as Peak/Trough/Peak or its dual; their
endpoint mismatch and relative neckline depth must pass exact thresholds.
They become a candidate at C.KnownAt, not a breakout. The next eligible strict
crossing must be later than that coordinate and within MaxWait.

```text
 Physical extrema            Confirmation / decision coordinates
 ┌────────┐  ┌────────┐  ┌────────┐
 │ A=105  │  │ B=92   │  │ C=104  │
 │ i=6    │  │ i=12   │  │ i=18   │
 └───┬────┘  └───┬────┘  └───┬────┘
     ▼           ▼           ▼
  known=11    known=17    known=23
                              │
                              ▼
                   j=23       j=24       j=25
                   close=94   close=92   close=91
                   candidate  touch      BREAK
                              ────── neck=92 ──────
```

This timeline uses 5/5 shoulders from the daily example. The close at j=23
is 94, at j=24 it equals the neckline 92, and neither emits an event. The next close at 25 is 91, and the old candidate is consumed exactly
once. Time bounds use index differences, not wall-clock intervals. A newer
qualifying triple may replace an older candidate; a nonqualifying triple does
not. The old candidate is evaluated first on each valid bar.

### Build an event ledger without compressing the grid

The engineered fixture below represents one USD-like close stream with two
independent valid runs separated by a genuinely unavailable observation at
index 11. NaN under the false flag is ignored. The second pattern is available
at geometry index 17 and crosses at 19. We keep source row identities and
inspect both directions from a single canonical ledger.

<!-- executable: tutorial-doubleturn -->
```go
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/market/doubleturn"
	"github.com/lvlath/go/timeseries/pivots"
)

func run() error {
	closes := []float64{99, 101, 104, 110, 100, 96, 104, 109.4, 102, 96, 95,
		math.NaN(), 100, 99, 96, 104, 96.3, 100, 104, 105}
	valid := make([]bool, len(closes))
	for i := range valid {
		valid[i] = i != 11 // Preserve the unavailable slot, not a shortened series.
	}
	opts := doubleturn.Options{
		Pivots:        pivots.Options{Left: 1, Right: 1},
		MinSeparation: 2, MaxSeparation: 8, MaxWait: 4,
		Tolerance: .01, MinDepth: .05,
	}
	result, err := doubleturn.DetectResult(context.Background(), closes, valid, opts)
	if err != nil {
		return err
	}
	for _, e := range result.Events {
		j := e.BreakAt // Join only at the original crossing coordinate.
		if !valid[j] || !valid[j-1] || e.BreakClose != closes[j] || j <= e.GeometryKnownAt {
			return fmt.Errorf("unavailable decision at %d", j)
		}
		fmt.Printf("kind=%d row=%d geometry=%d close=%.2f\n", e.Candidate.Kind, j, e.GeometryKnownAt, e.BreakClose)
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
kind=1 row=10 geometry=8 close=95.00
kind=2 row=19 geometry=17 close=105.00
```

`DetectTops` and `DetectBottoms` are stable post-detection projections, not
independent one-direction search engines. If both directions are needed, keep
the single Result. An empty result is successful, not an error and not a
claim that every bar had adequate history. All failures return nil; use
`errors.Is` and keep the full admission domain, including prices outside a
potential pattern. `Result.IsNil` tests pointer presence only.

### Continue, compose and evaluate

For continuous chunks use `New(opts)`, then `Push(price, valid)` for each
original slot. `Snapshot` records the nested pivot tail and Next, previous
close, recent FIFO and active candidate. Restore into an independent stream
with identical options. A masked bar clears both detectors; a rejected Push
leaves both unchanged and must not be silently counted as a gap. A finite
lookback or last W-1 closes alone cannot recover an old pending candidate.
Persist source revision, time grid, options and event cursor alongside the
complete authenticated checkpoint.

Caller-side joining with prior levels, ATR or volume features requires common
instrument, units and original index; actual availability is the maximum of
required source release times. A breakout event is not a fill or a forecast.
Use later matured targets, unchanged parameters and paired held-out evaluation
rather than treating event counts as realized trades. For complete exact
inequalities, error precedence, replay example and resource bounds, see
[DOUBLETURN.md](DOUBLETURN.md). Run
`go test ./doubleturn -run '^Example' -count=1` and
`go run ./examples/verify.go -only structure -repeat`.

---

<a id="candleshape-foundations"></a>

## 48. CandleShape Foundations: Closed OHLC Morphology and Causal Cohorts

A candle has four observed prices, not a probability distribution. The body
measures the Open-to-Close movement relative to the candle's own range; shadows
measure excursions outside the body. Use [CandleShape](CANDLESHAPE.md) for this
one-bar geometry, ATR for a preceding-close-aware range, Pivots for confirmed
extrema, and DoubleTurn for later strict neckline events. None infers a trade.

### Geometry and readiness

For A=min(Open,Close), B=max(Open,Close), exact R=High-Low>0:

$$
\mathrm{Body}=\mathrm{RN}_{64}((B-A)/R),\quad
\mathrm{Upper}=\mathrm{RN}_{64}((H-B)/R),\quad
\mathrm{Lower}=\mathrm{RN}_{64}((A-L)/R).
$$

![Lower-shadow fraction](https://latex.codecogs.com/svg.image?%5Cmathrm%7BLower%7D%3D%5Cfrac%7B%5Cmin%28O%2CC%29-L%7D%7BH-L%7D)

Each ratio is independently rounded to nearest binary64, ties to even. The
exact fallback handles an unrepresentable range without computing an infinite
denominator. Finite signed prices and subnormals are allowed. Direction is
the original Open/Close comparison, even when Body rounds to positive zero.

| Valid | Defined | Meaning | Decision |
| --- | --- | --- | --- |
| false | false | Masked observation | Keep slot; do not read prices |
| true | false | Verified flat bar | Count as present; exclude from morphology |
| true | true | Positive exact range | Eligible for caller rule |

No warm-up or preceding observation is needed. A measurable doji has
DirectionUnchanged; a nonzero movement may have an underflowed body. Check
the error before interpreting flags. Use Describe/DescribeOHLC for one bar,
Series/SeriesOHLC for an owning slice, or Analyze/AnalyzeOHLC for a nilable
Result with At and Clone. No options or stream are needed.

### A complete causal replay with a market-data gap

An offline feature service replays 12 engineered close events of one instrument
in one quote unit. Flag candidate bars at close t and compare two fixed next-close
predictions only after the next slot is available. These values are authored for
teaching, not historical exchange observations. Thresholds belong to the caller.
The program separately counts feed presence, measurable features, selected
observations, missing targets and pending targets.

<!-- executable: tutorial-candleshape -->
```go
package main

import (
	"context"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/market/candleshape"
)

func run() error {
	// Columns share the original 12-slot grid; slot 3 is missing.
	open := []float64{100, 101, 105, math.NaN(), 104, 104, 105, 102, 102, 108, 107, 108}
	high := []float64{103, 106, 106, math.Inf(1), 104, 106, 106, 103, 109, 109, 110, 109}
	low := []float64{90, 100, 95, 999, 104, 100, 101, 93, 101, 99, 106, 99}
	closePrice := []float64{101, 105, 104, math.NaN(), 104, 105, 102, 102, 108, 107, 108, 108}
	valid := []bool{true, true, true, false, true, true, true, true, true, true, true, true}
	const minLower, maxBody = 0.60, 0.25
	const baseline, alternative = 0.0, 2.0 // Fixed predictions in quote units.

	// No transposition or reads of the masked row; publication is atomic.
	result, err := candleshape.AnalyzeOHLC(context.Background(), open, high, low, closePrice, valid)
	if err != nil {
		return err
	}
	var missing, flat, measurable, candidates, matured, gaps, pending int
	var lossBase, lossAlt float64
	for t, shape := range result.Shapes {
		if !shape.Valid {
			missing++
			continue
		}
		if !shape.Defined {
			flat++
			continue
		}
		measurable++
		// Selection uses only the measured shape of the current close.
		if shape.Lower < minLower || shape.Body > maxBody {
			continue
		}
		candidates++
		// Separate label admission: do not score an unavailable t+1.
		if t+1 == result.Len() {
			pending++
			fmt.Printf("candidate=%d label=pending\n", t)
			continue
		}
		if !valid[t+1] {
			gaps++
			fmt.Printf("candidate=%d label=missing\n", t)
			continue
		}
		// This bounded fixture uses price deltas; real labels need their own numeric admission.
		actual := closePrice[t+1] - closePrice[t]
		lossBase += math.Abs(actual - baseline)
		lossAlt += math.Abs(actual - alternative)
		matured++
		fmt.Printf("candidate=%d label_at=%d delta=%+.0f\n", t, t+1, actual)
	}
	fmt.Printf("slots=%d missing=%d flat=%d measurable=%d candidates=%d\n", result.Len(), missing, flat, measurable, candidates)
	fmt.Printf("matured=%d gaps=%d pending=%d\n", matured, gaps, pending)
	if result.Len() == 0 || measurable == 0 || matured == 0 {
		return fmt.Errorf("insufficient admitted evidence")
	}
	fmt.Printf("morphology-coverage=%.2f%% candidate-coverage=%.2f%%\n", 100*float64(measurable)/float64(result.Len()), 100*float64(candidates)/float64(measurable))
	fmt.Printf("paired MAE baseline=%.2f alternative=%.2f\n", lossBase/float64(matured), lossAlt/float64(matured))
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
```

```text
candidate=0 label_at=1 delta=+4
candidate=2 label=missing
candidate=5 label_at=6 delta=-3
candidate=7 label_at=8 delta=+6
candidate=9 label_at=10 delta=+1
candidate=11 label=pending
slots=12 missing=1 flat=1 measurable=10 candidates=6
matured=4 gaps=1 pending=1
morphology-coverage=83.33% candidate-coverage=60.00%
paired MAE baseline=3.50 alternative=3.00
```

Ten of twelve slots have a measurable shape; six satisfy the candidate rule.
Only four of those six have an admitted one-step label. Both predictors use
exactly the same four cases. The alternative's MAE is smaller by 0.50 quote
units on this engineered fixture, not proof of statistical significance or
market performance. A flat next bar can supply a valid close label: label
admission and morphology eligibility differ. Do not replace a missing next
slot with the next available observation, or score a pending target as zero.

### Connect morphology to structural events and alignment

```text
   Final OHLC / original grid / release metadata
           │              │              │
           ▼              ▼              ▼
      CandleShape       Pivots       DoubleTurn
      dense shapes      KnownAt       BreakAt
           │              │              │
           └──────────────┼──────────────┘
                          ▼
                caller admission and join
                          │
             ┌────────────┴───────────┐
             ▼                        ▼
       complete feature windows   matured paired labels
       dtw.Align / AlignMatrix      coverage + MAE
```

This is application data flow, not imports. DoubleTurn consumes positive
closes and actually uses Pivots; CandleShape calls neither detector. A
morphology condition can be joined to a structural alert only at the latest
actual availability of the required inputs. A pivot location is not its
KnownAt; a double-turn geometry event is not BreakAt. Keep both the event
index and the index whose shape is tested (e.g. breakout-bar shape versus an
earlier pivot-bar shape). The union of required inputs determines timing.

For scalar DTW prepare an explicit channel such as Lower; for multivariate
DTW pack contiguous admitted `[Body,Upper,Lower]` rows into a matrix and use
`dtw.AlignMatrix`. Choose cost, reference bank, window and frozen training
split first. Because the exact fractions sum to one, using all three is a
metric weighting choice rather than three independent features. Missing or
flat slots cannot be silently compressed into adjacent samples. DTW returns
an alignment, not a forecast; a separate predictor must use eligible
reference outcomes. Compare matched matured cases and report each arm's
coverage. See the [research protocol](CANDLESHAPE.md#62-preregistered-comparison-dtw-with-and-without-morphology)
and [DTW guide](DTW.md). The runnable replay above uses two fixed forecasts,
not a fitted DTW predictor or a claimed cross-package backtest.

### Ownership, replay and verification

AnalyzeOHLC publishes a detached slice in a Result without a second row
buffer. Len counts all slots; At copies a row and reports ErrNilResult or
ErrIndex for bad queries, not for missing observations. Clone detaches current
rows, preserving even caller edits and nil versus empty. Inputs must remain
read-only during calls; result mutation during reads/cloning is unsupported.
Recompute changed morphology rows into a new result revision; neighboring
stateful features may need different replay boundaries. Successful chunks
concatenate without carry or overlap. Cancellation or a rejected present row
returns nil batch output; empty aligned success is non-nil. Scalar time and
space are O(1) for binary64. Batch time/output are O(n), auxiliary O(1);
columns avoid transposition and exact fallback has a larger fixed cost.

See the six [package examples](../market/candleshape/example_test.go),
[standalone audit](../examples/market_structure_surveillance.go),
[FAQ](FAQ_%26_TIPS.md#candleshape-faq) and [full guide](CANDLESHAPE.md).
Run `go test ./candleshape -run '^Example' -count=1` and
`go run ./examples/verify.go -only structure -repeat` from the module root.

---

<a id="11ab-drawdown-foundations-sampled-equity-risk-and-recovery"></a>

<a id="tutorial-drawdown-foundations-sampled-equity-risk-and-recovery"></a>

<a id="44-drawdown-foundations-sampled-equity-risk-and-recovery"></a>

## 49. Drawdown Foundations: Sampled Equity Risk and Recovery

A gain from the initial mark does not prove small risk along the path. At each
observation the reference is the maximum of the supplied equity prefix, not the
initial balance. `drawdown.Compute` returns the owning relative-depth profile and
one exact maximum episode. Use a pre-admitted cashflow-adjusted NAV in consistent
units if measuring investment performance; do not infer cashflows from balance changes.

Consider the following cashflow-neutral USD NAV marks. The second correction
occurs after recovery of the first and is smaller. The final loss is not the MDD.

```go
package main

import (
    "context"
    "fmt"
    "log"

    "github.com/lvlath/go/evaluation/drawdown"
)

func main() {
    equity := []float64{100000, 110000, 120000, 105000, 90000, 112000,
        120000, 125000, 130000, 127000, 117000, 123500}
    result, err := drawdown.Compute(context.Background(), equity)
    if err != nil {
        log.Fatal(err)
    }
    // One canonical result suffices when both historical and current risk are needed.
    fmt.Printf("MDD=%.1f%% current=%.1f%%\n", 100*result.Maximum,
        100*result.Depth[len(result.Depth)-1])
    fmt.Printf("peak=%d trough=%d recovery=%d\n", result.PeakIndex,
        result.TroughIndex, result.RecoveryIndex)
    if result.RecoveryIndex >= 0 && result.TroughIndex != 0 {
        fmt.Printf("peak-to-recovery=%d observation intervals\n",
            result.RecoveryIndex-result.PeakIndex)
    }
}
```

```text
MDD=25.0% current=5.0%
peak=2 trough=4 recovery=6
peak-to-recovery=4 observation intervals
```

**Interpretation.** `Depth` is a positive fraction, including valid +0 with no
warmup. Maximum is the depth at the exact-ratio-selected trough. Exact ties keep
the earliest trough and earliest equal peak; different ratios may round to the
same depth. A rounded 100% loss does not prove zero equity. A valid `RecoveryIndex`
of -1 means recovery was not observed, whereas a no-drawdown witness is 0/0/0.

`ComputeMaximum` and `ComputeCurrentDepth` return scalar projections of the same
batch. They preserve the validation order and O(n) transient output, not a
constant-memory or streaming mode. Check err before using a scalar; +0 on error
is not a measurement. Use the complete `Compute` result when both are needed.

For a live decision at observation t, supply only the admitted prefix through t.
The Depth prefix is invariant under extension; final Maximum and RecoveryIndex
are retrospective and may change. Repeatedly recomputing every prefix costs
quadratic total work. After a source correction, recompute the affected history
from an appropriate admitted origin; the running peak cannot be reconstructed
from an arbitrary later chunk. No calendar, cashflow adjustment, risk limit or
intrabar interpolation is inferred.

See [DRAWDOWN.md](DRAWDOWN.md) for the exact rounding proof and
[the five executable scenarios](../evaluation/drawdown/example_test.go) for NAV accounting,
backtest reporting, trailing review, stress recovery and precision certification.

---

<a id="11ac-sharpe-foundations-excess-returns-and-annualization"></a>

<a id="tutorial-sharpe-foundations-excess-returns-and-annualization"></a>

<a id="45-sharpe-foundations-excess-returns-and-annualization"></a>

## 50. Sharpe Foundations: Excess Returns and Annualization

An investment committee comparing two completed return histories needs matched
funding returns, identical interval conventions, and the same DDOF policy.
Sharpe describes mean excess return divided by total excess-return standard
deviation; it does not measure the worst capital loss or certify a strategy.

```text
admitted period returns + matched funding -> sharpe.Compute
    -> Value, Valid, Reason, Count
    -> Annualized, AnnualizedValid (only when explicitly requested)
admitted NAV -> drawdown.Compute -> independent path-dependent risk evidence
```

These are caller-side data flows, not Go dependencies. Prepare simple returns
from levels through `series` when appropriate; preserve its validity and index
alignment before pairing the funding series. Convert annual percentage quotes
using an explicit accrual or compounded-index convention. Do not pass prices,
log returns, annual quotes or missing funding rows as if they were simple returns.

### Complete example: a six-month evaluation report

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/evaluation/sharpe"
)

func main() {
    returns := []float64{0.012, -0.008, 0.016, 0.006, -0.011, 0.013}
    funding := []float64{0.0032, 0.0031, 0.0032, 0.0031, 0.0030, 0.0029}
    result, err := sharpe.ComputeSample(context.Background(), returns, funding, 12)
    if err != nil {
        fmt.Println("failed:", err)
        return
    }
    if !result.Valid {
        fmt.Printf("n=%d score=NA (%s)\n", result.Count, result.Reason)
        return
    }
    fmt.Printf("n=%d per-period=%.4f\n", result.Count, result.Value)
    if result.AnnualizedValid {
        fmt.Printf("annual=%.4f convention=%s\n", result.Annualized, sharpe.AnnualizationIIDScaling)
    }
}
```

`ComputeDefault` selects population variance and K=0; `ComputePopulation`
selects population variance with explicit K; `ComputeSample` selects sample
variance with explicit K. All call the same `Compute` kernel. n<2 and exact
constant excess yield non-error undefined results, never NaN or infinity.
Validate all inputs even for these short/constant histories. Check errors before
status, and never use the zero payload to rank an undefined estimate.

The kernel decodes exact binary64 operands in a common integer scale, accumulates
centered moments and rounds each requested signed root directly to binary64.
In particular, extreme opposite excesses can cancel exactly in the mean and a
large common offset cannot erase true variance. Annualization uses the unrounded
ratio and sqrt(K), not the published Value. K is a reporting convention, not a
calendar or rate conversion; preserve `iid_scaling_assumed` alongside options.
No serial-dependence adjustment, stream or snapshot is supplied.

Use [the guide](SHARPE.md) for the exact rounding proof and
[the five examples](../evaluation/sharpe/example_test.go) for daily cost review, manager
ranking, stale/control data, onboarding and estimator-policy comparison.
The monthly scenario uses historical 2025 FEDFUNDS quotes as a documented simple
proxy; investment returns and daily SOFR-like funding are illustrative.

---

<a id="11ad-sortino-foundations-target-relative-downside-risk"></a>

<a id="tutorial-sortino-foundations-target-relative-downside-risk"></a>

<a id="46-sortino-foundations-target-relative-downside-risk"></a>

## 51. Sortino Foundations: Target-Relative Downside Risk

Sortino asks a different question from Sharpe: how much mean excess return did
we obtain per unit of observed shortfall below a minimum acceptable return
(MAR)? Positive excess contributes to the mean but not the downside square.
It is not an intrabar loss, a quantile, or a tail probability.

```text
admitted chronological NAV / prices -> series.SimpleReturns -> aligned valid returns
admitted period targets (same period IDs and units) --------> sortino.Compute
                                                               |
                                             defined score or explicit NA reason
                                                               |
                                    separate reporting gate and risk committee
```

The arrows show caller-side composition, not Go package imports. If using
`series.SimpleReturns`, preserve the length-aligned `Values` and `Valid` arrays:
index zero is a warmup cell, not a return. For later indices, pair every valid
value with its exact matching target interval; do not compress gaps into a
new adjacent return. Adjust net/gross costs, cashflows, calendars and as-of
availability outside the metric.

### The denominator is a lower moment, not a loss-only standard deviation

For `e[i]=returns[i]-target[i]` the denominator is the square root of the
sum of squared negative excesses divided by **all n**. For excess
`[-1, 0, 0, 3]`, mean is 0.5 and downside is sqrt(1/4)=0.5, hence S=1.
Dividing only by the one loss instead would give S=0.5. No Bessel correction,
centering or threshold epsilon is permitted. A singleton negative excess is
already a mathematically valid score of -1; this says nothing about whether
there is enough evidence for a published investment report.

### Run a matched-period report

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/evaluation/sortino"
)

func main() {
    // Illustrative monthly simple returns with a matched variable MAR.
    returns := []float64{0.01, -0.02, 0.015, 0.007, 0.012, -0.006,
        0.009, 0.005, 0.018, -0.004, 0.011, 0.008}
    target := []float64{0.003, 0.003, 0.004, 0.004, 0.004, 0.003,
        0.003, 0.003, 0.004, 0.004, 0.003, 0.003}
    const monthsPerYear = 12
    result, err := sortino.ComputeWithAnnualization(context.Background(), returns, target, monthsPerYear)
    if err != nil {
        fmt.Println("failed:", err)
        return
    }
    if !result.Valid {
        fmt.Printf("n=%d score=NA (%s)\n", result.Count, result.Reason)
        return
    }
    fmt.Printf("n=%d per-period=%.4f\n", result.Count, result.Value)
    if result.AnnualizedValid {
        fmt.Printf("annual=%.4f K=%d convention=%s\n", result.Annualized, monthsPerYear, sortino.AnnualizationIIDScaling)
    }
}
```

`ComputeDefault` chooses K=0; `ComputeWithAnnualization` accepts the caller's
finite K>=0; `Compute` accepts `Options`. All three invoke the same kernel.
Empty history returns `insufficient`; absence of negative exact excess returns
`zero_downside`. Both results have +0 payloads and false flags, not an error.
A mean of zero with a positive downside is instead defined. An input error or
an exact requested magnitude beyond MaxFloat64 returns nil Result. In particular,
annual overflow does not publish the base result as partial success.

Annualization rounds the exact ratio multiplied by sqrt(K), not the already
rounded `Value`. It is a conditional reporting convention, not the lower moment
of compounded multi-period returns, even if period returns are IID. Do not infer
calendar frequency, assume a missing target is zero, or compare ratios across
incompatible mandates. Exact dyadic accumulation preserves very wide cancelling
excesses; the kernel needs O(n) bounded-width steps and O(1) auxiliary storage.

### Interpret the observed score with its mandate

| Decision question | Metric and boundary |
| --- | --- |
| Total variability around mean excess | `sharpe`; explicit DDOF and funding convention |
| Lower moment relative to MAR | `sortino`; all n periods and matched target |
| Loss from an attained NAV peak | `drawdown`; chronological path and recovery evidence |

In the [equal-mean scenario](../evaluation/sortino/example_test.go), both synthetic ledgers
have the same 620 bp aggregate arithmetic excess. Four distributed shortfalls
produce a score of 1.7593; one concentrated shortfall produces 0.8949. Shortfall
frequency alone is not a substitute for magnitude. The floating-inflation
scenario uses 13 BLS CPI-U levels from Dec 2023 through Dec 2024 to construct
12 monthly targets; portfolio returns are illustrative and the CPI audit is
retrospective. A realized CPI release is not an ex-ante trading signal. Preserve
Count, target definition, period IDs, data revision, K and eligibility policy.
Never rank an undefined score or approve a strategy solely from Sortino.

Read [SORTINO.md](SORTINO.md) for proofs, exact rounding, error precedence and
all five executable scenarios; see [Sortino FAQ](FAQ_%26_TIPS.md#13ac-sortino-faq-full-count-downside-and-reporting)
and run `go run ./examples/sortino` for the offline review workflow.

---

<a id="11ae-profit-factor-foundations-exact-realized-trade-performance"></a>

<a id="tutorial-profit-factor-foundations-exact-realized-trade-performance"></a>

<a id="47-profit-factor-foundations-exact-realized-trade-performance"></a>

## 52. Profit Factor Foundations: Exact Realized Trade Performance

Profit Factor compares the sum of winning closed-cycle net PnL with the
absolute sum of losing closed-cycle net PnL. It is not a price indicator,
return volatility measure or equity-path risk metric. Group fills, settle
fees/funding and admit one signed int64 per completed cycle in the same currency
and fixed unit outside the algorithm. Keep open marks in the NAV workflow.

```text
settled ledger -> complete cycles + common units -> profitfactor.Compute
                                                    |-- exact P / L and counts
                                                    `-- rounded PF or NA reason
```

For P=sum(positive net PnL), L=sum(abs(negative net PnL)), PF is P/L only if
L>0. The magnitude is formed after widening, so MinInt64 is safe; exact big.Int
sums and big.Rat.Float64 avoid machine overflow and double rounding. For nil or
empty data the reason is `no_trades`; for a nonempty loss-free journal it is
`no_losses`. Both are successful undefined reports (+0, Valid=false); loss-only
has valid +0. Error results are always nil.

```go
report, err := profitfactor.Compute(ctx, []int64{200, -100, 0}) // USD cents
if err != nil {
    return err
}
if report.Valid {
    fmt.Printf("PF=%.2f P=%s L=%s\n", report.Value, report.GrossProfitUnits, report.GrossLossUnits)
} else {
    fmt.Println("PF unavailable:", report.Reason)
}
```

This fragment assumes an error-returning function with context, fmt and
`github.com/lvlath/go/evaluation/profitfactor` imported. It prints PF=2.00 P=200 L=100.
For a complete runnable program use `go run ./examples/profitfactor`.

Compare disjoint cohorts using their exact monetary evidence. In the 10,000-cycle
example, the candidate wins 70% of cycles but PF=0.7545; the incumbent wins 40%
with PF=1.2308. The pooled PF=0.9845 is calculated from pooled trades, not averaged
ratios. A loss-free cohort contributes its exact profit to the pooled numerator.
For an exact break-even decision compare parsed P and L, because rounded PF=1 can
hide a small signed monetary difference. Minimum sample count, timestamps,
source revision, cost policy and release eligibility remain caller metadata.

Read [PROFITFACTOR.md](PROFITFACTOR.md), [five checked examples](../evaluation/profitfactor/example_test.go)
and [Profit Factor FAQ](FAQ_%26_TIPS.md#13ad-profit-factor-faq-exact-money-and-undefined-states).
Use chronological admitted NAV for drawdown and matched period returns for Sharpe/Sortino.


---

<a id="pairedloss-foundations"></a>

## 53. PairedLoss Foundations: Matched Targets, Exact Gain and Replay

Forecast validation is not a join by array length alone. Freeze model and baseline predictions at the same decision cutoff, join on profile, decision ID, horizon and target version, and expose an actual only once its label matures. Record all scheduled slots, including outages. A valid zero baseline is an explicit comparator, not an imputed missing prediction.

On each pair the exact signed difference is `abs(baseline-actual)-abs(model-actual)`. Mean it only after exact accumulation; both MAEs use the very same pairs. `Coverage=PairedCount/ActualCount`, not divided by Scheduled. Coverage and loss definition are independent. A positive Gain with low coverage can still fail a separately specified evaluation gate.

The following complete program compares a candidate against zero, preserves unavailable model output and restores a transactional chunk. Input returns are illustrative scalar values, not historical exchange data.

<!-- executable: tutorial-pairedloss-replay -->

```go
package main

import (
    "bytes"
    "context"
    "fmt"

    "github.com/lvlath/go/evaluation/pairedloss"
)

func main() {
    ctx := context.Background()
    rows := []pairedloss.Row{
        {Actual: 1, Model: 0.5, ActualValid: true, ModelValid: true, BaselineValid: true},
        {Actual: -1, Model: -0.5, ActualValid: true, ModelValid: true, BaselineValid: true},
        {Actual: 2, Model: 9, ActualValid: true, BaselineValid: true},
    }
    report, err := pairedloss.ScoreRows(ctx, rows)
    if err != nil { fmt.Println(err); return }
    var first, resumed, serial pairedloss.Accumulator
    if err = first.AddRows(ctx, rows[:1]); err != nil { fmt.Println(err); return }
    checkpoint, err := first.MarshalBinary()
    if err != nil { fmt.Println(err); return }
    if err = resumed.UnmarshalBinary(checkpoint); err != nil { fmt.Println(err); return }
    if err = resumed.AddRows(ctx, rows[1:]); err != nil { fmt.Println(err); return }
    if err = serial.AddRows(ctx, rows); err != nil { fmt.Println(err); return }
    a, err := resumed.MarshalBinary()
    if err != nil { fmt.Println(err); return }
    b, err := serial.MarshalBinary()
    if err != nil { fmt.Println(err); return }
    summary, err := resumed.Summary()
    if err != nil { fmt.Println(err); return }
    fmt.Printf("pairs=%d/%d coverage=%.3f gain=%.1f\n", report.PairedCount, report.ActualCount, report.Coverage, report.Gain)
    fmt.Printf("trace=%v mask=%v\n", report.RowDelta, report.Paired)
    fmt.Printf("checkpoint=%d bytes summary=%t replay=%t\n", len(a), summary == report.Summary, bytes.Equal(a,b))
}
```

Expected:

```text
pairs=2/3 coverage=0.667 gain=0.5
trace=[0.5 0.5 0] mask=[true true false]
checkpoint=586 bytes summary=true replay=true
```

When the caller needs only scalar metrics use `Summarize`/`SummarizeRows` (no trace). They can succeed even when a particular RowDelta would round infinite. Use `AddRows` for resumable chunks; it changes no committed state on an error. Merge only disjoint folds with matching target identity, horizon and units. A durable external envelope must bind the PLL1 frame to source revision and cursor; restore alone does not authenticate the source. Keep old v10 publications immutable and explicitly record the new exact rounding convention.

For uncertainty retain `RowDelta` and `Paired` by fold, choose only full contiguous eligible blocks, and fix the block policy before evaluation. Bootstrap generates indices, not a confidence claim; average rounded row deltas need not equal exact Gain. For mean-shift monitoring a separately calibrated CUSUM can consume a caller-selected loss grid; keep its missing slots and earlier baseline. Neither procedure turns forecast skill into PnL or individual forecast confidence.

Read [PAIREDLOSS.md](PAIREDLOSS.md), [PairedLoss FAQ](FAQ_%26_TIPS.md#pairedloss-faq) and the [five examples](../evaluation/pairedloss/example_test.go). Run the self-checking [forecast audit](../examples/forecast_quality_monitor.go) via `go run ./examples/forecast_quality_monitor.go`.

---

<a id="walkforward-foundations"></a>

## 54. WalkForward Foundations: Causal Admission, Purge and Label Maturity

A timestamp split answers where a forecast belongs, not whether its target can
be used to fit or evaluate a model. WalkForward distinguishes these questions
for the original scheduled rows. It is a chronological admission operation,
not a fit, a loss metric or an optimizer of fold boundaries.

### 54.1. Precommit the information boundary

Suppose the three half-open issue periods are `[0,10)`, `[12,20)` and `[21,30)`.
The gaps reserve deployment time. Two forecasts issued at tick 2 can share a
training role even if their maximum risks differ:

| Key | Exclusive risk end | Final label availability | Role | Reason | Issue / Score |
| ---: | ---: | ---: | --- | --- | --- |
| 0 | 10 | 10 | Train | Accepted | true / true |
| 1 | 11 | 5 | Train | Overlap | true / false |

In the second row, the early label does not justify admission of a risk window
that crosses TrainEnd. If one instead retained only rapidly resolved outcomes,
the training cohort would become dependent on future outcomes. A label
finalized at 11 also cannot borrow time from the embargo ending at 12.

### 54.2. Build and inspect a chronological audit

This complete, small engineered program runs the real public API twice. It
first establishes an issue projection without labels and then opens a separate
retrospective snapshot. This is an offline replay, not proof of historical
source authenticity. The larger executable examples cover model fitting and
calibration as well as the independent reason gates.

<!-- executable: tutorial-walkforward-admission -->
```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/lvlath/go/evaluation/walkforward"
)

func main() {
    w := walkforward.Window{Start: 0, TrainEnd: 10,
        CalibrationStart: 12, CalibrationEnd: 20,
        TestStart: 21, TestEnd: 30, MaxRows: 5}
    rows := []walkforward.Observation{
        {Issue: 2, Key: 0, HorizonEnd: 10, FeaturesReady: true, FeaturesAt: 2},
        {Issue: 2, Key: 1, HorizonEnd: 11, FeaturesReady: true, FeaturesAt: 2},
        {Issue: 10, HorizonEnd: 11, FeaturesReady: true, FeaturesAt: 10},
        {Issue: 12, HorizonEnd: 13, FeaturesReady: true, FeaturesAt: 12},
        {Issue: 21, HorizonEnd: 30, FeaturesReady: true, FeaturesAt: 21},
    }
    ctx := context.Background()
    issued, err := walkforward.Split(ctx, rows, w)
    if err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
    // In an actual application issue-time decisions and forecasts are persisted
    // before any outcomes. Here we preserve the issue-only artifact for replay.
    final := append([]walkforward.Observation(nil), rows...)
    for i, at := range []int64{10, 5, 11, 13, 29} {
        final[i].LabelReady, final[i].LabelAt = true, at
    }
    audited, err := walkforward.Split(ctx, final, w)
    if err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
    for i, a := range audited.Rows {
        if a.Role != issued.Rows[i].Role || a.CanIssue != issued.Rows[i].CanIssue {
            fmt.Fprintln(os.Stderr, "outcome changed issuance")
            os.Exit(1)
        }
        fmt.Printf("%d/%d role=%d issue=%t score=%t reason=%d\n",
            rows[i].Issue, rows[i].Key, a.Role, a.CanIssue, a.CanScore, a.Reason)
    }
}
```

Expected stdout:

```text
2/0 role=1 issue=true score=true reason=1
2/1 role=1 issue=true score=false reason=6
10/0 role=0 issue=false score=false reason=3
12/0 role=2 issue=true score=true reason=1
21/0 role=3 issue=true score=true reason=1
```

Notice that issue eligibility does not imply score eligibility. Do not feed
`CanScore` or retrospective `Reason` into feature construction. Use only
Role and CanIssue in the original decision path.

### 54.3. Fit, calibrate and evaluate in distinct phases

Fit supervised transformations and model parameters only on Train/CanScore
at TrainEnd. Freeze predictions in Calibration; at CalibrationEnd fit the
calibrator on Calibration/CanScore and the matching frozen predictions.
Test uses those frozen artifacts. The fixed calendar and separate label
registry must predate any Test inspection; no tuning using Test labels.

For expanding or rolling releases, call `Split` with the next registered
Window. A new fold may include formerly held-out history as training, but
creates a new model identity and never rewrites prior forecasts. Do not treat
overlapping targets or repeated folds as independent observations.

### 54.4. Compose with evidence and matched losses

An adapter can combine `asof` decision-time evidence and `series` grid checks
with `walkforward` admission. Preserve the latest actual feature availability,
predeclared risk end, final target version and original scheduled indices.
Pass Test/CanScore targets with independently valid model and baseline
forecasts to `pairedloss`; retain every scheduled Test position, including
invalid ones. Distinguish pair coverage among admitted targets from coverage
of all scheduled decisions. No package certifies execution or investment
outcomes; no direct import between these independent admission/loss packages
is required.

The engineered [pressure audit](../examples/causal_split_audit.go) retains 10
Test slots, seven issue opportunities and four matched mature targets. It
checks candidate MAE 1.25 kPa, baseline MAE 2.75 kPa and Gain 1.50 kPa, with one
eligible two-slot block starting at minute 18. It does not compact gaps or
claim a confidence interval from these four pairs.

```sh
go test -run '^ExampleSplit_' -v ./evaluation/walkforward
go run ./examples/causal_split_audit.go
go run ./examples/verify.go -only causal_split -repeat -race
```

Read the [full mathematical guide](WALKFORWARD.md), [package charter](../evaluation/walkforward/doc.go),
[examples](../evaluation/walkforward/example_test.go) and [FAQ](FAQ_%26_TIPS.md#walkforward-faq).
The package accepts signed logical ticks, uses two linear passes, and returns
one detached four-byte admission per source row on supported gc targets.

---

<a id="forecastscore-foundations"></a>

## 55. ForecastScore Foundations: Paired Binary Probabilities and Reliability

### 55.1. Choose the score that matches the target

Use `forecastscore.ScoreBinary` for two probabilities of **one binary event**,
not for point forecasts of a continuous response. [PairedLoss](PAIREDLOSS.md)
measures matched absolute error; ForecastScore measures Brier, exact signed
Gain and independent reliability histograms. They can use the same binary
labels without importing one another. First use [WalkForward](WALKFORWARD.md)
for chronological admission, then align original target IDs and their versions.

The complete [fixed-cohort program](FORECASTSCORE.md#6-complete-executable-usage-frozen-reference-and-zero-stress-audit)
uses a historical prior of 1/4, a missing reference, and an immature label.
It reports four scheduled rows, three known targets and two pairs. Its Brier
values are 0.0625 (candidate), 0.3125 (prior), and 0.5000 (zero stress); the
candidate Gain is 0.2500 or 0.4375 respectively. This is an engineered exact
witness, not evidence of production model quality.

### 55.2. Preserve the comparison cohort

Keep all scheduled Test rows and set `EventValid` from the final target
admission, not from a future feature or an issue-time decision. `ModelValid`
and `BaselineValid` independently describe the frozen forecast ledger. Each
available probability must be valid even outside the three-way intersection.
Never turn a missing forecast into a valid zero. Freeze a historical reference
before test; run a separate explicit stress reference with unchanged masks.

```go
historical, err := forecastscore.ScoreBinary(ctx, rows, bins)
if err != nil {
    return err
}
stressRows := append([]forecastscore.BinaryRow(nil), rows...)
for i := range stressRows {
    if stressRows[i].BaselineValid {
        stressRows[i].Baseline = 0
    }
}
stress, err := forecastscore.ScoreBinary(ctx, stressRows, bins)
if err != nil {
    return err
}
if !historical.Defined || !stress.Defined || !slices.Equal(historical.Included, stress.Included) {
    return fmt.Errorf("undefined or changed comparison cohort")
}
```

This fragment belongs in a caller returning `error`; the linked full program
supplies the imports and data. Report `Paired/Rows` and `Paired/Targets` only
with positive denominators. Equal paired counts do not certify equal IDs.
`IsNil` is pointer identity; `Defined` is common-cohort availability.

### 55.3. Read the two kinds of evidence separately

For common rows $I$, Brier is the average squared error and signed Gain is the
baseline-minus-model difference of exact squared sums divided by $|I|$.
Calibration bins are independent between sides. The exact index is
$\min(b-1,\lfloor bp\rfloor)$, using the represented binary64 value. At ten
bins, literal `0.3` is in bin 2, not bin 3. Do not reconstruct ECE from rounded
bin means or Gain from rounded Brier values.

One bin can hide opposite calibration residuals; ECE depends on the declared
partition while Brier does not. With forecasts `[0,0.5,0.5,1]`, constant
reference 0.5 and outcomes `[0,1,0,1]`, both two-bin ECE values are zero but
Brier is 1/8 versus 1/4. Keep bin occupancy visible. A rare-event zero stress
forecast has Brier equal to prevalence, but cannot rank observations. Never
fit the reference from the test frequency or select bins to optimize test ECE.

### 55.4. Run an end-to-end audit

The [binary forecast audit](../examples/binary_forecast_audit.go) uses real
WalkForward, ForecastScore and PairedLoss APIs. It checks that changed future
labels do not change earlier issued probabilities, freezes a 1/8 training
reference, retains 16 test slots, and verifies the 11 pairs (3 events) with
independent arithmetic. Candidate/prior Brier is 0.066051/0.220170; paired MAE
is 0.215909/0.329545, while both ECE values are 0.147727. These are synthetic
fixtures, not production performance claims.

```bash
go test ./evaluation/forecastscore -run '^ExampleScoreBinary_' -v
go run ./examples/binary_forecast_audit.go
go run ./examples/verify.go -only binary_forecast -repeat -race
```

For disjoint comparable periods replay the original rows rather than averaging
rounded reports. Even weighted exact fold ECE cannot reconstruct pooled ECE
because opposite residuals can cancel within a common bin. Preserve folds
separately for block evaluation. See [FORECASTSCORE.md](FORECASTSCORE.md), the
[external examples](../evaluation/forecastscore/example_test.go) and [FAQ](FAQ_%26_TIPS.md#forecastscore-faq).

---

<a id="firstpassage-foundations"></a>

## 56. FirstPassage Foundations: Sampled Competing Events and Causal Evidence

Use [FirstPassage](FIRSTPASSAGE.md) when a target event and a stop event compete on a fixed, sampled episode. This is a labeler, not a price simulator or survival estimator. Choose the predicates, cadence, units and inclusive risk End before observing the outcome.

Suppose a deployment is sampled at ticks 110 and 120. Tick 110 establishes no event but its proof arrives at 145. Tick 120 establishes a target and its proof arrives at 120. At cutoff 144, omit the unavailable earlier row: the episode is Pending. At cutoff 145, both rows are admissible and the target has At=120, KnownAt=145. The earlier evidence is needed to prove the target was first.

```go
// ctx is the caller's context; rows145 is the supplied snapshot at cutoff 145.
r, err := firstpassage.EvaluateAt(ctx, rows145, window, 145)
if err != nil {
    return err
}
won, knownAt, valid := r.BinaryLabel()
// Carry won and knownAt only when valid; retain r.Outcome for the audit.
```

Do not give the 144 evaluation the full 145 snapshot: future rows are rejected, not silently filtered. A missing grid tick is Pending; a supplied invalid observation is Censored; target and stop together are Ambiguous. None is a negative label. StopFirst and a fully observed event-free Timeout are valid negatives.

For a WalkForward record, use the original episode start as Issue and convert inclusive End to exclusive HorizonEnd with a checked End+1. Do not use the early event tick as the risk end. Use `knownAt` as LabelAt only if the projection is valid, then apply WalkForward's own temporal and risk checks before a common-cohort ForecastScore audit. Report six outcome counts and bounds on the unresolved population separately from admitted Brier scores.

Run the five package-local examples in `evaluation/firstpassage/example_test.go`, or the standalone [sampled event audit](../examples/sampled_event_audit.go) with `go run ./examples/sampled_event_audit.go` from the repository root. See the [guide](FIRSTPASSAGE.md) and [FAQ](FAQ_%26_TIPS.md#firstpassage-faq) for signed-grid arithmetic and error precedence.

---

<a id="12-algorithm-selection-guide"></a>

<a id="tutorial-algorithm-selection-guide"></a>

<a id="48-algorithm-selection-guide"></a>

<a id="54-algorithm-selection-guide"></a>

<a id="55-algorithm-selection-guide"></a>

<a id="56-algorithm-selection-guide"></a>

## 57. Algorithm Selection Guide

### If the input is a graph

| Problem | Package | Main output |
| :--- | :--- | :--- |
| Reachability by hop count | `bfs` | BFS `Result` with depth, parent, visited/order state. |
| Weak components | `bfs` | component artifact and deterministic membership. |
| DFS forest / finish order | `dfs` | DFS `Result` with finish-order semantics. |
| Cycle witness | `dfs` | deterministic witness, not exhaustive enumeration. |
| Topological execution order | `dfs` | DAG order or cycle error. |
| Weighted route from one source | `dijkstra.Dijkstra` | all known distances, `+Inf` unreachable, optional predecessor tracking |
| One weighted target / consistent A* | `dijkstra.Search` family | one original-cost `PathResult` and ordered original `EdgeIDs` |
| Runtime weighted walls/cutoffs | `dijkstra` | `+Inf` publication without mutating topology. |
| Strict connected backbone | `mst.Kruskal` / `mst.Prim` | Exact full-vertex MST `Result`. |
| Component-wise backbones | `mst` with forest policy | Explicit exact minimum spanning forest. |
| Connect only required graph terminals | `mst.SteinerTree` | KMB approximate original-edge `SteinerResult` on nonnegative graph. |
| Cover every edge in a selected tree | `mst.SteinerWalk` | Closed/fixed-end `WalkResult` with repeated original EdgeIDs and actual passage cost. |
| Max throughput | `flow` | max-flow value and residual graph. |
| Grid/lattice topology | `gridgraph` | generated graph world. |
| Dense topology artifacts | `matrix` | adjacency, incidence, degree vector, metric closure. |
| Complete tour over graph-derived costs | `tsp.SolveGraph` | TSP `Result` after graph-to-matrix adaptation. |
| Reproducible fixture graph | `builder` | deterministic generated graph. |

### If the input is numeric data

| Problem | Package | Main output |
| :--- | :--- | :--- |
| Dense algebra | `matrix` | matrix result with shape/error policy. |
| Stable mean and population/sample variance | `stats.Summarize` | detached `Summary`, exact binary-input mean and scaled variance. |
| Streaming/partitioned moments | `stats.Moments` | error-atomic Welford updates and Chan merges. |
| Training-only feature scaling | `stats.FitStandardizer` | immutable model and detached fit metadata. |
| Numeric cleaning | `matrix` | sanitized matrix. |
| Matrix-native normalization | `matrix` | matrix-specific transforms under their own contract. |
| Covariance/correlation | `matrix` | stable sample moments and direct Pearson coefficients. |
| Fitted PCA subspace and reconstruction | `pca.FitWithComponents` / `Model.Reconstruct` | Frozen orthogonal basis, strict eigenpair gate, original-unit reconstruction. |
| Square linear solve with pivoting | `matrix.FactorLU` | reusable factor, `P*A=L*U`, exact residual diagnostics. |
| Tall full-column-rank least squares | `matrix.SolveLeastSquares` / `FactorQR` | Householder QR; numerical rank and `kappa_1(R)` measurement. |
| Regularized regression for collinear/wide features | `ridge.Fit` / `ridge.FitStandardized` | Positive-Lambda slope shrinkage, unpenalized intercept, frozen original-unit coefficients. |
| Binary event probability with explicit prior anchoring | `logistic.Fit` / `FitL2` | Positive slope L2, verified stationarity, stable logit and frozen inference. |
| Nonlinear binary event probability | `gbdt.Fit` / `FitRows` | Train-only observed thresholds, second-order leaves, frozen inference. |
| Exact monotone calibration of a frozen binary score | `isotonic.Fit` / `Predict` | Separate calibration cohort, exact support and explicit gap/boundary policies. |
| Expand a frozen regression forecast | `conformal.Fit` / `Apply` | Separate mature calibration rows, exact alpha and explicit unavailable rank. |
| Match confirmed price/feature extrema | `divergence.Match` | Complete delivery groups, unique leftward pairing, per-kind reset and strict geometry. |
| Smooth unconstrained objective with analytic gradient | `lbfgs.Minimize` | Explicit Plan, bounded correction history and computed gradient stationarity; compare with a specialized solver where applicable. |
| Fitted regression for future physical inputs | `ols.Fit` / `ols.FitStandardized` | Immutable Model, original-unit coefficients, training SSE, no refit. |
| Symmetric positive-definite system | `matrix.FactorCholesky` | accepted symmetric midpoint, SPD check, reusable solves. |
| Symmetric spectral analysis | `matrix` | eigenvalues/eigenvectors. |
| Exact nanosecond cadence checks | `series.Validate` | sample count + ordered gap metadata. |
| Dependent-data resampling index ensembles | `bootstrap.SampleIndices` | Detached Moving/Circular/Stationary `[][]int`, replay ID, partial completion law. |
| Causal lag/difference/returns | `series` | length-preserving values + validity mask. |
| Fractional equal-duration scalar compression | `paa.Transform` / `paa.TransformRange` | Detached PAA means, exact rational intervals, original window length. |
| Fixed-alphabet symbolic window encoding | `sax.Encode` / `sax.Encoder.Encode` | Detached symbol word, policy identity and optional transformed PAA. |
| Compatible Euclidean symbolic lower bound | `sax.Encoder.Mindist` / `sax.MindistValues` | Lower-bound dissimilarity in the selected transformed space, never a general DTW bound. |
| Direct sample ACF by integer lag | `acf.ComputeDefault` / `acf.Compute` | One fitted window, explicit denominator convention and pair counts; not causal streaming. |
| Partial autocorrelation and AR-order screening | `pacf.ComputeCentered` / `pacf.ComputeAtLag` | Common-n Durbin-Levinson and in-window prediction variances; no automatic model selection. |
| Smooth a finite signed level with explicit seed/readiness | `ema.ComputeSMA` / `ComputeFirst` | Owning aligned Values/Valid; stream continuation through NewSMA/NewFirst. |
| Observed range including or excluding the current bar | `donchian.ComputeIncludeCurrent` / `ComputeExcludeCurrent` | Exact selected extrema, nearest-even midpoint, shared readiness; no default period or Stream. |
| Arithmetic rolling mean/std and two independent ratios | `bbands.Compute` / `ComputeClassic` | Current-inclusive levels, unclamped position and positive-center relative width; three masks. |
| EMA trend and gap-aware ATR envelope | `keltner.Compute` / `ComputeSMA` / `ComputeFirst` / `ComputeClassic` | Joint mask, detached Middle/Upper/Lower, current-inclusive bands. |
| Exact price-volume mean within explicit segments | `vwap.ComputeDefault` / `NewDefault` / `Stream.Push` | Owning Values/Valid, positive-weight readiness, exact products and recoverable state; no rolling period. |
| Fixed previous completed trading day/week H/L/close | `sessionlevels.ComputeDaily` / `ComputeWeekly` | Explicit partitions, one mask, exact selected extrema and final close; no calendar or stream. |
| Observed equity/NAV loss from running peak | `drawdown.Compute` / `ComputeMaximum` / `ComputeCurrentDepth` | Owning exact-rounded Depth and maximum witness; no warmup, no intrabar model. |
| Mean excess return relative to total variability | `sharpe.Compute` / `ComputeSample` / `ComputePopulation` | Detached ratio with independent flags and optional explicit IID scaling. |
| Mean excess relative to a target downside moment | `sortino.Compute` / `ComputeDefault` / `ComputeWithAnnualization` | Full-count downside, explicit MAR, independent flags and optional scaling. |
| Realized completed-cycle profit versus absolute loss | `profitfactor.Compute` | Exact decimal sums, nearest-even ratio, counts and explicit undefined reasons. |
| Fixed-grid executed-volume distribution | `volumeprofile.Compute` / `Compute70Percent` / `ComputeFullVolume` | Exact integer bins and contiguous VA; source coverage and cutoff external. |
| Admitted displayed quote depth | `orderbook.Analyze` / `AnalyzeL1` / `Counts` / `Metrics` | Full immutable sides, explicit K, exact rational features; external L1/L2 availability and sequence. |
| Static visible-depth feasibility | `sweep.Compute` / `ComputeBuyBudget` / `ComputeSellLimit` | Full ranks; independent integer participation, exact nominal and rational prices; explicit shortfall and stop, not actual fills. |
| Confirmed execution attribution | `impact.Measure` / `MeasureAt` / `MeasureExact` | Exact filled and matched populations, event/availability deadlines, nil-aware exact rationals; no causal inference. |
| Classified signed execution-flow prefixes | `cvd.Compute` / `ComputeStrict` / `ComputeTracked` | Exact anchored CVD, separate unknown volume and completeness; explicit Method. |
| Confirmed three-bar price intervals | `fvg.Detect` / `DetectResult` / `DetectBullish` / `DetectBearish` | Sparse causal events, original boundaries, exact width threshold; no lifecycle tracking. |
| Strict local extrema on an original grid | `pivots.DetectResult` / `New` | Strict complete windows, Index and KnownAt, masked continuation. |
| Confirmed double-turn neckline events | `doubleturn.DetectResult` / `DetectTops` / `DetectBottoms` / `New` | Exact geometry, later strict crossing, original BreakAt and versioned state. |
| Closed OHLC body/shadow morphology | `candleshape.Describe` / `SeriesOHLC` / `AnalyzeOHLC` | Independent exact-input ratios, original direction, separate Valid and Defined, no warm-up. |
| Causal two-sided mean-shift evidence | `cusum.Analyze` / `Detect` / `Stream.PushBatch` | Frozen baseline, exact rounding, absolute events, dual reset and transactional continuation. |
| Matched forecast loss and coverage | `pairedloss.Score` / `Summarize` / `Accumulator.AddRows` | Exact common-pair Gain, trace or fixed state, atomic replay. |
| Causal chronological admission | `walkforward.Split` | Explicit Train/Calibration/Test periods; fixed-risk purge, separate issuance and final-label masks. |
| Paired binary probability score and reliability | `forecastscore.ScoreBinary` | Explicit masks and bin count, exact Brier Gain and ECE; batch only. |
| Causal Wilder price-strength oscillator | `rsi.ComputePeriod` / `rsi.NewPeriod` | Aligned Values+Valid or single-owner zero-allocation stream with explicit Reset. |
| SMA-seeded MACD and trend separation | `macd.ComputeDefault` / `macd.NewDefault` | Three aligned signed outputs; independently gated Line and Signal/Histogram; zero-allocation Push. |
| Volume-weighted OHLCV price direction and rolling MFI | `mfi.ComputeDefault` / `mfi.NewDefault` | Finite `[0,100]` feature, one Valid mask, compensated ring and versioned snapshots. |
| Cumulative volume signed by close direction | `obv.ComputeCandles` / `obv.New` | Valid-first-bar zero, Neumaier state, unbounded finite balance and externally protected snapshots. |
| Cumulative volume weighted by close position | `ad.ComputeCandles` / `ad.New` | Valid first-bar contribution, bounded multiplier, Neumaier and external replay trust. |
| Reproducible stochastic simulation paths | `rng.NewFactory().Stream` / `rng.NewStream` | Pinned PCG-DXSM, logical path IDs, one goroutine owner per stream. |
| Independent Monte Carlo paths and exact outcome quantiles | `montecarlo.Run` / `RunWithQuantiles` | Path-indexed RNG streams, ordered vector sample moments, bounded worker window and explicit memory admission. |
| Exact-in-distribution GBM on a chosen time grid | `gbm.Simulate` / `gbm.SimulateSeeded` | Detached strictly positive prices, explicit years/days/seconds and complete/prefix status. |
| Causal asymmetric return variance and bounded forecast | `gjrgarch.FilterStationary` / `Step` / `ForecastVariance` | One-shock next variance, then stationary expected-variance curve; no price path or VaR guarantee. |
| Exact observed variation and readiness | `rv.Compute` / `ComputeLast` | Independent root, BPV and positive excess; preserve every scheduled row. |
| Causal conditional state estimation | `kalman.Start` / `Step` | Immutable state; full R, explicit masks and Joseph covariance. |
| Fixed-order nonseasonal conditional mean and level forecast | `arima.Fit` / `Model.Forecast` | Schur-stable ARMA, anchored d=1/2 levels, marginal innovation-only variance. |
| Frozen neural recurrent features with unequal session lengths | `lstm.Import` / `Model.InferSequence` / `Model.InferChunk` | Immutable IFGO model, exact-zero padding and detached ModelID-tagged Hidden/Cell state. |
| Deterministic constrained Gaussian volatility QMLE | `gjrgarch.Fit` / `EvaluateGaussianQMLE` | Explicit Initial, hard variance floor, analytic score and nonconvergence candidate policy. |
| Compensated Poisson-jump price paths over GBM | `jumpdiffusion.Simulate` / `SimulateSeeded` | Exact-in-distribution grid endpoints; bounded Poisson and complete-prefix policy. |
| Complete fixed index windows | `series.WindowRanges` | ordered half-open sample-index intervals. |
| Hidden-state streaming causal filtering | `hmm.FilterStep` / `FilterDefault` | P(z_t given observations through t), no future-sample leakage. |
| Retrospective hidden-state attribution | `hmm.Smooth` / `hmm.Decode` | Full-sequence state marginals vs one optimal joint path; different contracts. |
| Independent categorical/Gaussian sequence training | `hmm.FitCategorical` / `hmm.FitGaussian` | MAP Baum-Welch with no cross-sequence transitions and explicit convergence diagnostics. |
| Scalar sequence alignment | `dtw.Align` | DTW `Result` with distance/reachability. |
| Inclusive-limit scalar alignment | `dtw.AlignBounded` | Exact/above-limit/unreachable status. |
| Globally exact window top-K | `dtw.Search` | Sorted fixed-length squared-DTW matches. |
| Precomputed local-cost alignment | `dtw.AlignCostMatrix` | DTW over caller-owned finite cost surface. |
| Multivariate time-series alignment | `dtw.AlignMatrix` | squared-L2 row-cost alignment result. |
| Complete route matrix optimization | `tsp.SolveMatrix` | tour, cost, exactness/timeout/ratio metadata. |

### If the goal is documentation or testing

| Goal | Package/file |
| :--- | :--- |
| Reproducible generated graphs | `builder` |
| Grid pathfinding fixtures | `gridgraph` |
| Package API contract | `{package}/doc.go` |
| Theory, diagrams, recipes | `docs/{PACKAGE}.md` |
| Contribution discipline | `CONTRIBUTING.md` |
| Engineering standard | `docs/lvlath_UES.md` |

---

<a id="13-professional-best-practices"></a>

<a id="tutorial-professional-best-practices"></a>

<a id="49-professional-best-practices"></a>

<a id="55-professional-best-practices"></a>

<a id="56-professional-best-practices"></a>

<a id="57-professional-best-practices"></a>

## 58. Professional Best Practices

<a id="491-start-from-the-objective-not-the-function-name"></a>

<a id="551-start-from-the-objective-not-the-function-name"></a>

<a id="561-start-from-the-objective-not-the-function-name"></a>

### 57.1. Start from the objective, not the function name

```text
min hops                                  -> bfs
post-order / cycle / DAG order            -> dfs
min non-negative route cost               -> dijkstra
min acyclic full backbone cost            -> mst.Kruskal / mst.Prim
approx terminal-only backbone             -> mst.SteinerTree
cover all edges of a given tree           -> mst.SteinerWalk
max feasible throughput                   -> flow
all-pairs distances                       -> matrix metric closure
previous-bar high/low range               -> donchian.ComputeExcludeCurrent (not an inclusive overlay)
current-inclusive dispersion and position -> bbands.Compute / ComputePopulation / ComputeSample / ComputeClassic
composed EMA and Wilder ATR volatility    -> keltner.Compute / ComputeSMA / ComputeFirst / ComputeClassic
explicit-origin price-volume mean         -> vwap.ComputeDefault / Stream.Push (not a rolling estimator)
previous completed session H/L/close      -> sessionlevels.ComputeDefault / ComputeDaily / ComputeWeekly
sampled NAV risk and recovery             -> drawdown.Compute (not raw cashflow balance or OHLC)
risk-adjusted excess-return evaluation    -> sharpe.ComputeSample (explicit K; no inferred calendar)
target-relative downside evaluation       -> sortino.ComputeDefault / ComputeWithAnnualization (explicit MAR and K)
closed-cycle monetary performance         -> profitfactor.Compute (not prices, returns or open marks)
fixed-grid executed-volume distribution   -> volumeprofile.Compute (not OHLCV or book depth)
classified execution flow                 -> cvd.Compute (preclassified sides, explicit reset)
confirmed three-bar intervals             -> fvg.Detect / DetectResult (closed H/L, exact width, no future fills)
strict swings and confirmed double turns  -> pivots.DetectResult / doubleturn.DetectResult (KnownAt vs BreakAt)
closed OHLC geometry                      -> candleshape.Describe / AnalyzeOHLC (Valid and Defined; independent ratios)
sequential mean-shift monitoring          -> cusum.Analyze / Detect / Stream.PushBatch (frozen baseline; no backdating)
admit chronological forecast cohorts      -> walkforward.Split (fixed risk, separate issue and score masks)
compare matched matured forecasts         -> pairedloss.Score / Summarize / AddRows (exact common-pair losses)
audit aligned binary probabilities        -> forecastscore.ScoreBinary (Brier, Gain, ECE, masks)
dense topology/covariance                 -> matrix
streaming mean/variance                   -> stats.Moments / stats.Summarize
train-only standardization                -> stats.FitStandardizer
frozen orthogonal compression             -> pca.FitWithComponents
exact timestamp grid / causal arrays      -> series
symbolic Euclidean screening              -> sax
fixed-window sample autocorrelation       -> acf.ComputeDefault / acf.Compute
causal volume-weighted OHLCV flow         -> mfi.ComputeDefault / mfi.NewDefault
cumulative signed close-to-close flow     -> obv.ComputeCandles / obv.New
cumulative candle close-location flow     -> ad.ComputeCandles / ad.New
time-warped sequence similarity           -> dtw
causal asymmetric volatility              -> gjrgarch.Filter / Step / ForecastVariance
frozen IFGO recurrent features            -> lstm.Import / Model.InferSequence / InferChunk
constrained Gaussian QMLE                 -> gjrgarch.Fit (explicit Initial, release gate)
closed tour cost                          -> tsp
```

<a id="492-model-graph-capabilities-honestly"></a>

<a id="552-model-graph-capabilities-honestly"></a>

<a id="562-model-graph-capabilities-honestly"></a>

### 57.2. Model graph capabilities honestly

Do not enable options “just in case.” A directed weighted multi-edge graph is not more correct than a simple graph; it is a different domain model.

<a id="493-keep-topology-stable-while-algorithms-run"></a>

<a id="553-keep-topology-stable-while-algorithms-run"></a>

<a id="563-keep-topology-stable-while-algorithms-run"></a>

### 57.3. Keep topology stable while algorithms run

`core` protects storage. Algorithm meaning still assumes the topology is not being changed underneath the run. Clone, freeze, or synchronize if reproducibility matters.

<a id="494-prefer-policy-over-destructive-graph-edits"></a>

<a id="554-prefer-policy-over-destructive-graph-edits"></a>

<a id="564-prefer-policy-over-destructive-graph-edits"></a>

### 57.4. Prefer policy over destructive graph edits

* Use filters, wall thresholds, max-distance cutoffs, forest mode, metric closure, matrix options, DTW windows, and TSP time limits instead of rewriting input data to simulate one run.
* Use Dijkstra finite wall thresholds for degraded links; do not encode a failed link as a `+Inf` graph-edge weight.

<a id="495-preserve-result-meaning"></a>

<a id="555-preserve-result-meaning"></a>

<a id="565-preserve-result-meaning"></a>

### 57.5. Preserve result meaning

Do not collapse rich result artifacts into anonymous tuples. Inspect the fields that matter:

* BFS: `Depth`, `Parent`, `Visited`, `Order`;
* DFS: finish `Order` and cycle/topology state;
* Dijkstra: known/unreachable/path-tracked states;
* MST/MSF: `Mode`, `ComponentCount`, `ComponentRoots`;
* Graph Steiner: selected `Terminals`, `Vertices`, original `Edges`, unique `TotalWeight`;
* Tree walk: ordered `Vertices` and repeated `EdgeIDs`, distinct `NetworkWeight` and `Distance`;
* Flow: residual graph;
* DTW: `Reachable`, `PathTracked`, `MemoryMode`;
* Stats: `Summary.Count/Mean/Variance`, `ScaleFitResult.Model`, detached metadata and constant flags;
* PCA: `FitResult.Model`, sorted retained eigenvalues and full-trace variance ratios, numerical `Rank`, prepared-space `ReconstructionResidual`;
* TSP: `Exact`, `Optimal`, `TimedOut`, `ApproximationRatio`.

<a id="496-separate-numeric-domains-explicitly"></a>

<a id="556-separate-numeric-domains-explicitly"></a>

<a id="566-separate-numeric-domains-explicitly"></a>

### 57.6. Separate numeric domains explicitly

The same `float64` value can have different meanings in different package domains.

* `core.Graph` edge weights must be finite.
* Dijkstra accepts finite non-negative edge weights.
* Dijkstra may publish `+Inf` for a known unreachable vertex.
* Dijkstra options may use `+Inf` to mean “unlimited”.
* Matrix policies may use `+Inf` for absence or unreachable pairs.
* Arithmetic overflow must remain an error, not an unreachable sentinel.
* Stats rejects nonfinite observations and unrepresentable final statistics with distinct errors; `M2` may exceed binary64 range internally.

Never transfer a sentinel from one domain into another implicitly.

<a id="497-sanitize-before-statistics-and-spectral-workflows"></a>

<a id="557-sanitize-before-statistics-and-spectral-workflows"></a>

<a id="567-sanitize-before-statistics-and-spectral-workflows"></a>

### 57.7. Sanitize before statistics and spectral workflows

Raw telemetry can contain `NaN`, `Inf`, spikes, and unit-scale drift. Clean or reject them at a deliberate input-policy boundary. Use `stats.FitStandardizer` **only on training data** when fitted feature coordinates must be reused for heldout analysis or multivariate DTW; distinguish this from matrix-specific one-batch normalization and covariance/correlation.

<a id="498-preserve-zero-weight-edges-deliberately"></a>

<a id="558-preserve-zero-weight-edges-deliberately"></a>

<a id="568-preserve-zero-weight-edges-deliberately"></a>

### 57.8. Preserve zero-weight edges deliberately

A zero-cost replication or transfer edge is real topology. Use zero-preserving matrix policy when absence must be distinguishable from finite zero.

<a id="499-be-honest-about-exactness-and-guarantees"></a>

<a id="559-be-honest-about-exactness-and-guarantees"></a>

<a id="569-be-honest-about-exactness-and-guarantees"></a>

### 57.9. Be honest about exactness and guarantees

* Prim/Kruskal MST is exact for its full-vertex finite-weight domain.
* KMB graph Steiner is a polynomial-time approximation for finite nonnegative edges, not an exact optimality certificate.
* `SteinerWalk` is optimal for covering the given tree with fixed endpoints, not necessarily for routes allowed to leave it.
* Dijkstra is exact for non-negative single-source routing.
* Flow algorithms solve max-flow under capacity semantics.
* Held-Karp / completed Branch-and-Bound are exact TSP regimes.
* Branch-and-Bound with timeout may return a feasible incumbent, not proof.
* Christofides’ `1.5` ratio requires metric input and exact Blossom matching.
* 2-opt/3-opt are improvements, not optimality certificates.
* DTW distance is not generally a metric.
* Stats mean is correctly rounded from the exact binary-input sum, but its compensated Welford/Chan variance is approximate; no universal `M2` error certificate is implied.
* PCA cannot certify a direct-SVD numerical rank or holdout predictive accuracy from a covariance eigenspectrum alone.

<a id="4910-make-examples-deterministic-and-inspectable"></a>

<a id="5510-make-examples-deterministic-and-inspectable"></a>

<a id="5610-make-examples-deterministic-and-inspectable"></a>

### 57.10. Make examples deterministic and inspectable

Avoid unstable map printing, time-flaky cancellation, hidden random seeds, and helper-heavy examples that obscure public calls. A good example shows:

```text
build input -> choose policy -> run algorithm -> inspect result fields
```

<a id="4911-benchmark-the-shape-you-claim"></a>

<a id="5511-benchmark-the-shape-you-claim"></a>

<a id="5611-benchmark-the-shape-you-claim"></a>

### 57.11. Benchmark the shape you claim

Sparse graph traversal, dense matrix kernels, flow residual pressure, DTW full-matrix mode, TSP exact search, and local search are different regimes. Benchmark them separately and name the regime clearly.


<a id="4912-reproduce-a-full-stochastic-experiment-not-merely-its-seed"></a>

<a id="5512-reproduce-a-full-stochastic-experiment-not-merely-its-seed"></a>

<a id="5612-reproduce-a-full-stochastic-experiment-not-merely-its-seed"></a>

### 57.12. Reproduce a full stochastic experiment, not merely its seed

For Monte Carlo, pin the model revision, model parameter values and units, base seed, and the returned RNG revision. Keep path IDs independent of worker IDs and require complete success before treating quantiles as an ensemble summary. Remember that sampling standard error is **not** model uncertainty and that a quantiles-only run still materializes raw observations internally. See [`MONTECARLO.md`](MONTECARLO.md).

<a id="4913-preserve-gbm-physical-dimensions-and-completion-semantics"></a>

<a id="5513-preserve-gbm-physical-dimensions-and-completion-semantics"></a>

<a id="5613-preserve-gbm-physical-dimensions-and-completion-semantics"></a>

### 57.13. Preserve GBM physical dimensions and completion semantics

Use an explicit identical `TimeUnit` in `gbm.Parameters` and `gbm.TimeGrid`, rebasing timestamps to elapsed time starting at zero. On any time-unit conversion, change both `mu` (in inverse time) and `sigma` (in inverse square-root time) in caller code. Keep one `rng.RNG` per logical scenario; never treat a non-nil incomplete `*gbm.Result` as a valid maturity payoff. The exact-distribution endpoint law is not a guarantee of market-model accuracy or continuous-barrier monitoring. See [`GBM.md`](GBM.md) and [GBM FAQ](FAQ_%26_TIPS.md#13o-gbm-faq-exact-lognormal-steps-units-overflow-and-complete-paths).

<a id="4914-separate-jump-model-assumptions-poisson-entropy-and-calibration"></a>

<a id="5514-separate-jump-model-assumptions-poisson-entropy-and-calibration"></a>

<a id="5614-separate-jump-model-assumptions-poisson-entropy-and-calibration"></a>

### 57.14. Separate jump-model assumptions, Poisson entropy, and calibration

A Merton jump-diffusion step preserves its *mathematical* mean through the
explicit `lambda*expm1(m+s^2/2)` drift compensator, not by adjusting
sampled outcomes after the fact. Preserve the `Intensity==0` direct GBM
parity path, the ordered diffusion-Poisson-jump draw protocol, the Poisson
upper mean/count limits, and `Complete=false` on runtime errors. A reproducible
Monte Carlo result is still conditional on the supplied jump intensity and
log-mark distribution: estimate and validate parameters in a **separate
modeling process** before using any result for business decisions.

See [`JUMPDIFFUSION.md`](JUMPDIFFUSION.md) and its
[FAQ](FAQ_%26_TIPS.md#13p-jump-diffusion-faq-merton-compensation-poisson-counts-and-replay).

<a id="4915-never-confuse-causal-return-variance-with-a-validated-risk-quantile"></a>

<a id="5515-never-confuse-causal-return-variance-with-a-validated-risk-quantile"></a>

<a id="5615-never-confuse-causal-return-variance-with-a-validated-risk-quantile"></a>

### 57.15. Never confuse causal return variance with a validated risk quantile

A GJR model assigns each conditional variance using only an earlier innovation.
For a first held-out observation, continue from the **last training** `State`,
call `ForecastNextVariance` before `Step`, and only then score the realized
return. Never reset to stationary h[0] in the middle of a live holdout.
`FitResult.Model` can exist alongside `ErrNotConverged`, so require both nil
error and the convergence flag, then independent predictive/residual validation.
An expected-variance curve and Gaussian quasi-likelihood are **not** approved
VaR/ES or margin requirements. See [`GJRGARCH.md`](GJRGARCH.md).

<a id="4916-keep-conditional-arima-fitting-integration-and-evaluation-separate"></a>

<a id="5516-keep-conditional-arima-fitting-integration-and-evaluation-separate"></a>

<a id="5616-keep-conditional-arima-fitting-integration-and-evaluation-separate"></a>

### 57.16. Keep conditional ARIMA fitting, integration and evaluation separate

Choose `(p,d,q)` and the drift interpretation explicitly. Check the
conditional burn-in and strict Schur stability in the fitted model, preserve
the original historical level/slope anchors during multi-horizon inference,
and evaluate on a frozen chronological holdout. Treat `ErrNotConverged` as a
failed deployment gate even when a candidate model exists. A marginal
innovation variance cannot replace heldout error calibration or data-lineage
controls. See [`ARIMA.md`](ARIMA.md) and the [ARIMA FAQ](FAQ_%26_TIPS.md#13r-arima-faq-conditional-gaussian-fit-schur-constraints-and-anchored-forecasts).

<a id="4917-preserve-lstm-weight-abi-masks-and-model-provenance"></a>

<a id="5517-preserve-lstm-weight-abi-masks-and-model-provenance"></a>

<a id="5617-preserve-lstm-weight-abi-masks-and-model-provenance"></a>

### 57.17. Preserve LSTM weight ABI, masks, and model provenance

For a live LSTM feature pipeline, record the trained architecture and IFGO
weight mapping, feature order and training-only scaling, explicit input
cadence, valid-prefix lengths, numerical ModelID, and source cursor for each
checkpoint. Never use the last padded output in place of `Final.Hidden`;
never turn a computed affine overflow into a saturated sigmoid. An immutable
model can handle independent concurrent calls, but caller-owned inputs and
previous state must stay stable until each call completes. A ModelID checks
parameter equality, not checkpoint authenticity or model approval.

For examples and the exact error law, read [`LSTM.md`](LSTM.md) and the
[LSTM FAQ](FAQ_%26_TIPS.md#13s-lstm-faq-ifgo-inference-masking-and-streaming-replay).

<a id="4918-keep-weighted-price-origin-and-checkpoint-provenance-separate"></a>

<a id="5518-keep-weighted-price-origin-and-checkpoint-provenance-separate"></a>

<a id="5618-keep-weighted-price-origin-and-checkpoint-provenance-separate"></a>

### 57.18. Keep weighted-price origin and checkpoint provenance separate

For VWAP, the first reset is part of the input law; positive cumulative volume
controls readiness, not the observation count. Publish a reset only after its row
is accepted, retain exact sums for restart, and save the external source cursor
atomically with state. Explicit flags do not prove historical availability and
a structurally valid snapshot does not authenticate trades. See
[VWAP foundations](#39-vwap-foundations-exact-weights-explicit-anchors-and-replay).

<a id="4919-keep-previous-session-finality-and-availability-separate"></a>

<a id="5519-keep-previous-session-finality-and-availability-separate"></a>

<a id="5619-keep-previous-session-finality-and-availability-separate"></a>

### 57.19. Keep previous-session finality and availability separate

Do not infer completeness from array length or mark a left-truncated predecessor
complete. Admit calendar coverage and as-of data before computing, use each
manifest's own Valid mask, and keep output indices and policy metadata together.
`sessionlevels` has no continuation state: replay admitted partitions and replace
artifacts only after success. A previous level known before a bar does not make a
comparison with that bar's eventual close available early. See
[SessionLevels foundations](#42-sessionlevels-foundations-previous-completed-session-levels).

### Audit observed equity without future leakage

Admit currency, NAV adjustment, source marks and availability before computing.
Read the exact witness from the returned Result, not a rounded-depth argmax.
When recovery is absent, retain the report cutoff instead of inventing a duration.
Use current Depth for an as-of rounded threshold and final Maximum for a
historical audit; neither supplies a trade, a risk-model approval or execution evidence.

### Audit risk-adjusted performance without calendar or availability bias

Check aligned return and funding observations, fees, coverage, time units and
source revision before evaluating a common retrospective horizon. Preserve the
independent validity flags and machine reason; request K only under an explicit
scaling convention, record DDOF/K, and review serial dependence and drawdown
separately. A complete result cannot prove that its observations were available
at an earlier decision time. Recompute the admitted window after a correction.

### Preserve volatility-feature availability and revisions

For BBands, retain independent band, PercentB and Bandwidth masks, the original
observation indices, units and explicit estimator. Never reconstruct width
from rounded bands or substitute a rounded zero for missing data. Recompute
admitted windows after source corrections. Keep prior-only reference rules and
model-release evidence outside the kernel.

For Keltner, keep the single joint mask, P/Q/k/seed, original origin and
revision. Use prior ready bands for earlier thresholds. Never interpret
unknown containment as a release, and replay recursive features after correction.

### Preserve confirmed-event identity and later outcome separation

FVG emits a sparse event ledger rather than a per-bar readiness mask. Use
closed-bar ConfirmedAt plus actual source availability and a versioned market
key. Keep fixed absolute options, original endpoints and two preceding bars for
chunk replay. Never delete events using a future crossing or classify incomplete
horizons as failures; evaluate later outcomes under a separate frozen policy.
See [FVG foundations](#43-fvg-foundations-causal-events-and-exact-width).

For doubleturn, gate at BreakAt after geometry confirmation; retain every
consecutive pivot, the full two-kind candidate competition and original gap
positions. Replay corrections from a trusted checkpoint and retain outcome
censoring separately. See [DoubleTurn foundations](#doubleturn-foundations).

For CandleShape, preserve source grid, quote units and final OHLC availability.
Separate presence, defined geometry and exact direction. No arithmetic
checkpoint is needed, but later joins and outcome labels need provenance.
Use a matched cohort, not a reduced denominator hidden by a filter. See
[CandleShape foundations](#candleshape-foundations).

For CUSUM preserve the complete publication grid including gaps, a frozen
calibration and source identity, the exact v1 state and committed output cursor.
Do not derive the continuation from an alarm, issue labels before maturity,
or publish a rejected chunk. See [CUSUM foundations](#cusum-foundations).

<a id="14-where-to-go-next"></a>

<a id="tutorial-where-to-go-next"></a>

<a id="50-where-to-go-next"></a>

<a id="56-where-to-go-next"></a>

<a id="57-where-to-go-next"></a>

<a id="58-where-to-go-next"></a>

## 59. Where To Go Next

Use this tutorial as the entry point, then move into package-specific material:

> For sequential mean-shift monitoring and transactional continuation:
>
>   [`CUSUM.md`](CUSUM.md) → [`cusum/example_test.go`](../timeseries/cusum/example_test.go) → [CUSUM FAQ](FAQ_%26_TIPS.md#cusum-faq)
>   [`PAIREDLOSS.md`](PAIREDLOSS.md) → [`pairedloss/example_test.go`](../evaluation/pairedloss/example_test.go) → [PairedLoss FAQ](FAQ_%26_TIPS.md#pairedloss-faq)
>   [`WALKFORWARD.md`](WALKFORWARD.md) → [`walkforward/example_test.go`](../evaluation/walkforward/example_test.go) → [WalkForward FAQ](FAQ_%26_TIPS.md#walkforward-faq)
>   [`FORECASTSCORE.md`](FORECASTSCORE.md) → [`forecastscore/example_test.go`](../evaluation/forecastscore/example_test.go) → [ForecastScore FAQ](FAQ_%26_TIPS.md#forecastscore-faq)
>   [`FIRSTPASSAGE.md`](FIRSTPASSAGE.md) → [`firstpassage/example_test.go`](../evaluation/firstpassage/example_test.go) → [FirstPassage FAQ](FAQ_%26_TIPS.md#firstpassage-faq)

> For sampled capital risk and exact recovery evidence:
>
>   [`DRAWDOWN.md`](DRAWDOWN.md) -> [`drawdown/example_test.go`](../evaluation/drawdown/example_test.go) -> [Drawdown FAQ](FAQ_%26_TIPS.md#13aa-drawdown-faq-exact-witness-and-nav-boundaries)

> For matched excess-return performance and conditional annualization:
>
>   [`SHARPE.md`](SHARPE.md) -> [`sharpe/example_test.go`](../evaluation/sharpe/example_test.go) -> [Sharpe FAQ](FAQ_%26_TIPS.md#13ab-sharpe-faq-undefined-scores-and-scaling)

> For target-relative downside performance and mandate review:
>
>   [`SORTINO.md`](SORTINO.md) -> [`sortino/example_test.go`](../evaluation/sortino/example_test.go) -> [Sortino FAQ](FAQ_%26_TIPS.md#13ac-sortino-faq-full-count-downside-and-reporting)

> For realized monetary performance and exact ledger reconciliation:
>
>   [`PROFITFACTOR.md`](PROFITFACTOR.md) -> [`profitfactor/example_test.go`](../evaluation/profitfactor/example_test.go) -> [Profit Factor FAQ](FAQ_%26_TIPS.md#13ad-profit-factor-faq-exact-money-and-undefined-states)
>   [`VOLUMEPROFILE.md`](VOLUMEPROFILE.md) -> [`volumeprofile/example_test.go`](../market/volumeprofile/example_test.go) -> [VolumeProfile FAQ](FAQ_%26_TIPS.md#13ag-volumeprofile-faq-exact-grid-and-value-area)
>   [`CVD.md`](CVD.md) -> [`cvd/example_test.go`](../market/cvd/example_test.go) -> [CVD FAQ](FAQ_%26_TIPS.md#13ah-cvd-faq-anchored-flow-and-provenance)

> For causal structural price events and reproducible archival replay:
>
>   [`FVG.md`](FVG.md) -> [`fvg/example_test.go`](../market/fvg/example_test.go) -> [FVG FAQ](FAQ_%26_TIPS.md#13ai-fvg-faq-confirmation-width-and-replay)

> For confirmed double turns, strict later crossings and restart-safe close feeds:
>
>   [`DOUBLETURN.md`](DOUBLETURN.md) → [`doubleturn/example_test.go`](../market/doubleturn/example_test.go) → [DoubleTurn FAQ](FAQ_%26_TIPS.md#doubleturn-faq)

> For closed OHLC shape, exact direction and causal feature cohorts:
>
>   [`CANDLESHAPE.md`](CANDLESHAPE.md) → [`candleshape/example_test.go`](../market/candleshape/example_test.go) → [CandleShape FAQ](FAQ_%26_TIPS.md#candleshape-faq)

> For previous completed trading-day/week references:
>
>   [`SESSIONLEVELS.md`](SESSIONLEVELS.md) -> [`sessionlevels/example_test.go`](../market/sessionlevels/example_test.go) -> [SessionLevels FAQ](FAQ_%26_TIPS.md#13z-sessionlevels-faq-manifests-readiness-and-causality)

> For exact weighted-price benchmarks and recoverable source-bound streams:
>
>   [`VWAP.md`](VWAP.md) -> [`vwap/example_test.go`](../market/vwap/example_test.go) -> [VWAP FAQ](FAQ_%26_TIPS.md#13y-vwap-faq-anchors-exact-means-and-continuation)

> For exact rolling dispersion and independent relative features:
>
>   [`BBANDS.md`](BBANDS.md) -> [`bbands/example_test.go`](../indicators/bbands/example_test.go) -> [BBands FAQ](FAQ_%26_TIPS.md#13ae-bbands-faq-exact-dispersion-and-independent-masks)

> For EMA/Wilder ATR bands, joint readiness and caller containment:
>
>   [`KELTNER.md`](KELTNER.md) -> [`keltner/example_test.go`](../indicators/keltner/example_test.go) -> [Keltner FAQ](FAQ_%26_TIPS.md#13af-keltner-faq-joint-readiness-rounding-and-causality)

> For observed ranges and previous-bar comparisons:
>
>   [`SERIES.md`](SERIES.md) -> [`DONCHIAN.md`](DONCHIAN.md) -> [`donchian/example_test.go`](../indicators/donchian/example_test.go) -> [Donchian FAQ](FAQ_%26_TIPS.md#13x-donchian-faq-windows-errors-and-range-safety)

> If you are running reproducible stochastic engineering or risk experiments:
>
>   [`RNG.md`](RNG.md) -> [`GBM.md`](GBM.md) (continuous model) or [`JUMPDIFFUSION.md`](JUMPDIFFUSION.md) (jump model) -> [`MONTECARLO.md`](MONTECARLO.md) -> [`../gbm/example_test.go`](../stochastic/gbm/example_test.go) / [`../jumpdiffusion/example_test.go`](../stochastic/jumpdiffusion/example_test.go)

> If you are building a causal market-volatility or model-risk pipeline:
>
>   [`SERIES.md`](SERIES.md) -> [`GJRGARCH.md`](GJRGARCH.md) ->
>   [`gjrgarch/example_test.go`](../econometrics/gjrgarch/example_test.go) ->
>   [GJR-GARCH FAQ](FAQ_%26_TIPS.md#13q-gjr-garch-faq-causal-variance-leverage-qmle-and-model-release)
>
> If you are modeling topology first:
>
>    [`CORE.md`](CORE.md) -> [`BFS.md`](BFS.md) -> [`DFS.md`](DFS.md) -> [`DIJKSTRA.md`](DIJKSTRA.md)

> If you are doing routing/optimization:
>
>   [`DIJKSTRA.md`](DIJKSTRA.md) -> [`MST.md`](MST.md) -> [`FLOW.md`](FLOW.md) -> [`MATCH.md`](MATCH.md) -> [`TSP.md`](TSP.md)

> If you are validating telemetry or preparing causal features:
>
>   [`SERIES.md`](SERIES.md) -> [`STATS.md`](STATS.md) -> [`stats/example_test.go`](../numeric/stats/example_test.go) -> [`DTW.md`](DTW.md)
>
> If you are fitting latent factors to multivariate observations:
>
>   [`MATRICES.md`](MATRICES.md) -> [`STATS.md`](STATS.md) -> [`PCA.md`](PCA.md) -> [`pca/example_test.go`](../ml/pca/example_test.go)

> If you are building replayable candle-volume features:
>
>   [`SERIES.md`](SERIES.md) -> [`AD.md`](AD.md) -> [`OBV.md`](OBV.md) -> [`MFI.md`](MFI.md)

> If you are doing numeric graph analytics:
>
>   [`CORE.md`](CORE.md) -> [`MATRICES.md`](MATRICES.md) -> [`STATS.md`](STATS.md) -> examples/matrix_*.go

> If you are doing sequence comparison:
>
>   [`SERIES.md`](SERIES.md) -> [`PAA.md`](PAA.md) -> [`STATS.md`](STATS.md) -> [`DTW.md`](DTW.md) -> [`DTW_SEARCH.md`](DTW_SEARCH.md)

> If you are contributing:
>
>   [`lvlath_UES.md`](lvlath_UES.md) -> [`CONTRIBUTING.md`](../CONTRIBUTING.md) -> package doc.go -> tests/examples

---

<a id="lbfgs-foundations"></a>

## 60. LBFGS Foundations: Fixed Objectives, Strong Wolfe and Stationary Parameters

### 60.1. Choose the mathematical operation

Use `ml/ols` for full-rank ordinary regression and `ml/ridge` for positive-Lambda linear L2 regression. Choose `optim/lbfgs` when the problem is a fixed smooth scalar objective with an analytic gradient and no explicit constraints. A stationary saddle can satisfy its stopping law. The solver does not create a model, scale features, choose penalties, or fit on your behalf without the supplied callback.

### 60.2. A nonlinear physical model: cooling after shutdown

Suppose a controlled enclosure cools toward an independently measured ambient temperature of 20 C. A single-regime model uses $T(t)=20+A\exp(-t/\tau)$, with amplitude $A>0$ in degrees C and time constant $\tau>0$ in minutes. The callback is expressed in unconstrained coordinates $A=20e^{z_0}$ and $\tau=10e^{z_1}$, so the solver never clips physical parameters. The twelve earlier bench measurements are the training cohort; the four later rows are verification only. The data are engineered offline, not live equipment evidence.

| Minutes | Measured C (train) | Minutes | Measured C (train) |
| ---: | ---: | ---: | ---: |
| 0 | 44.02 | 12 | 32.30 |
| 2 | 41.45 | 14 | 31.05 |
| 4 | 39.24 | 16 | 29.87 |
| 6 | 37.19 | 18 | 28.85 |
| 8 | 35.40 | 20 | 27.93 |
| 10 | 33.80 | 22 | 27.09 |

With normalized residual $r_i=(T(t_i)-T_i)/20$, use

$$
f(z)=\frac{1}{2n}\sum_i r_i^2,
\quad g_0=\frac{1}{n}\sum_i r_i\frac{Ae^{-t_i/\tau}}{20},
\quad g_1=\frac{1}{n}\sum_i r_i\frac{Ae^{-t_i/\tau}}{20}\frac{t_i}{\tau}.
$$

The second gradient follows the chain rule for log-time, not the derivative with respect to physical $\tau$. In every callback write both coordinates, compute the value with the same denominator, and use the same fixed rows. The complete executable source is [`ExampleMinimize_thermalRelaxation`](../optim/lbfgs/example_test.go). Run:

```sh
go test ./optim/lbfgs -run '^ExampleMinimize_thermalRelaxation$' -count=1 -v
```

Expected scenario output:

```text
train=12 holdout=4 ambient=20.0 C
amplitude=23.998 C time-constant=18.031 min
holdout RMSE before=3.645 C after=0.015 C
stationary=true screen=true
```

The independent held-out rows are at minutes 24, 28, 32 and 36. The illustrative 0.15 C acceptance screen belongs to the caller. This one-regime fit does not establish a physical safety limit or validated behavior outside the observed conditions. A separate scalar oracle can eliminate amplitude analytically for each time constant and minimize the profiled residual loss; see [the guide](LBFGS.md#lbfgs-examples).

### 60.3. Select budgets and understand the search

`Plan{History: 8, MaxIterations: 200, MaxEvaluations: 2001, MaxTrials: 40, GradInfTol: 1e-10, C1: 1e-4, C2: 0.9, MaxStep: 64}` is the example's explicit plan, not a default. `History` controls memory and inverse-Hessian approximation; `C1` and `C2` control trial acceptance, not the stopping norm. The optimizer starts from a unit step; bracket expands then zoom bisects oriented endpoints. It must satisfy both decrease and strong curvature. The global evaluation gate precedes the local trial gate. Cached rounded endpoints consume a candidate but not a callback. Only a committed accepted step increments `Iterations`; a nonpositive rounded correction may be skipped without altering the ring.

### 60.4. Consume the result without inventing a model

Read `Point()` only after nil error; it and `Gradient()` return separate copies. On every failure the result is nil; `IsNil()` detects pointer presence only. Check a fixed independent validation cohort in physical units. A fresh solve may start from previous coefficients, but the curvature ring is not transferred. Do not use a smaller parameter change as a success test or interpret `ErrLineSearch` as a converged point.

### 60.5. Compare with an independent solver

For a small well-conditioned origin-constrained ridge objective use a shared matrix and explicit positive Lambda. `ridge.FitThroughOrigin` and a caller callback to LBFGS must use the same uncentered SSE/(2n) + Lambda*||w||^2/2, then compare both with independent normal equations. Run the registered composite scenario:

```sh
go run ./examples/verify.go -only optimizer_regression -repeat -race
```

The arrows are caller-side data flow; LBFGS has no graph or matrix dependency. The full [LBFGS guide](LBFGS.md), [FAQ](FAQ_%26_TIPS.md#lbfgs-faq) and [package charter](../optim/lbfgs/doc.go) describe numeric fallbacks, failure precedence, counters, ownership and exact resource limits.

<a id="logistic-foundations"></a>

## 61. Logistic Foundations: Regularized Binary Probabilities and Matured Holdout

### 61.1. Select a single target and freeze the feature schema

Use `ml/logistic` for a binary outcome, not a continuous response. For example, a three-second displayed-liquidity research probe asks whether a fixed notional was collected within a defined horizon. A later positive net return is a different target. One row represents one admitted episode; do not turn unavailable observations into zeros. Freeze the feature order, units and transforms before evaluation. With time-dependent data, [WalkForward](WALKFORWARD.md) owns chronological admission; the application supplies source availability, target identity and feature preparation.

### 61.2. Choose the prior and regularization explicitly

For `n` real rows, `a=BalancedPriorMass`, `lambda=L2`, and a natural logit `z=b+x^Tw`, the fit minimizes

$$
J=\frac{\sum_i\ell(z_i,y_i)+a\ell(b,1/2)}{n}+\frac{\lambda}{2}\|w\|^2.
$$

`L2` must be in `[1e-12,1e6]`; `a` is zero or in `[1e-9,1e6]`. The zero Plan is invalid. The balanced term is two zero-feature pseudo-rows of weight `a/2` each, not two observed events. It anchors the intercept, which never receives a slope penalty. With all four labels zero and zero features, `a=1` gives a finite probability 0.1; without a prior there is no finite intercept. `FitL2` deliberately selects zero prior and returns `ErrSingleClass` in that case.

Do not use `n+a` as the loss denominator. It is valid only in the analytical initial probability `(k+a/2)/(n+a)`. The initial slopes are zero; for general features both intercept and slopes are subsequently optimized. Read the [derivation and edge cases](LOGISTIC.md#2-statistical-contract).

### 61.3. Run the model and consume its artifacts

The canonical API is `logistic.Fit(ctx, data, plan)`, where `Data.X` is row-major, `Data.Y` contains binary uint8 labels and no column of ones is supplied. `FitResult.Model` is immutable, and `Coefficients()` copies `[b,w0,...]`. Check errors before using `GradientInf`, `SingleClass` or `StrictlySeparatedAtFit`. A finite stationary fit is not an out-of-sample calibration certificate. `Predict` returns both `Logit` and `Probability`; `PredictProbability` is its error-preserving projection. Nil and zero receivers reject inference with `ErrNilModel` after context admission. A zero returned with an error is not a probability.

The fixed L-BFGS profile uses history 8, at most 200 accepted steps and 2001 callbacks, at most 40 candidates per search and inclusive gradient infinity tolerance `1e-8`. The objective and all derivatives are recomputed independently at the accepted point before publication. A solver error retains its underlying cause through `errors.Is`. No partial model is returned. See [solver and memory](LOGISTIC.md#6-solver-verification-and-memory) for the complete profile and complexity.

### 61.4. A matured execution holdout, not a training-loss demonstration

The complete runnable source is [`ExampleFit_maturedExecutionHoldout`](../ml/logistic/example_test.go). The engineered data contain 22 historical probes, of which 20 labels are available at the fit cutoff of 100 logical seconds. The two others are not training zeros. Eight later probes have outcomes available at a separate scoring cut of 160. The features are `visibleNotional/100 - 1` and `spreadTicks/4`, fixed before looking at the later labels. Choose `L2=0.05`, `BalancedPriorMass=1`, then save all eight probabilities before scoring. The training-frequency baseline is 10/20. Brier compares the same rows for both models.

$$
\operatorname{Brier}=\frac{1}{N}\sum_{i=1}^N(p_i-y_i)^2.
$$

```sh
go test ./ml/logistic -run '^ExampleFit_maturedExecutionHoldout$' -count=1 -v
```

```text
train=10/20 pending=2 baseline=0.500 single_class=false
holdout=8 brier_model=0.121667 brier_baseline=0.250000
threshold=0.60 selected=3 observed_hits=3 weights_unchanged=true
```

The threshold is a predeclared caller choice, not an estimated optimal threshold. Even a lower score on this engineered fixture cannot establish predictive skill or a trading policy. In a real research adapter, preserve forecast identity, score only independently available labels and use [ForecastScore](FORECASTSCORE.md) with `ModelValid`, `BaselineValid`, `EventValid` and the returned common `Included` mask. Its `ScoreBinary` call does not train or recalibrate the model.

### 61.5. Freeze scaling and separate calibration from scoring

The [dispatch example](../ml/logistic/example_test.go) fits population means and scales on historical shifts only, zeros columns with scale at most `1e-12`, clips features to `[-5,5]`, and applies the same policy to later shifts. This is a caller-side compatibility policy, not hidden logistic scaling or logit clipping. The standardizer in `numeric/stats` has an explicit exact-constant policy; its unit-scale constant transforms novel values rather than forcing them to zero. Verify equivalence before migrating a legacy adapter.

```text
  Mature train features and labels ──► frozen scaler + logistic.Model
                                                     │
  Later features in the same basis ─────────────────► Predict
                                                     │
  Later matured common labels ──────────────────────► forecastscore
```

Use the independent [isotonic calibration package](ISOTONIC.md) on a later disjoint calibration window before final scoring. Logistic does not perform calibration internally. The [isotonic tutorial](#isotonic-foundations) explains the four-window protocol; see [LOGISTIC.md](LOGISTIC.md#8-temporal-composition-and-independent-evaluation) and the [FAQ](FAQ_%26_TIPS.md#logistic-faq).

### 61.6. Verification and practical numerical limits

At `z=40,y=1`, `sigmoid(z)-1` rounds to zero but `-sigmoid(-z)` is about `-4.248e-18`. Keep the stable analytic derivative and the unclipped logit. For `z=1000,y=0` the loss is 1000. The ordinary path uses compensated sums; exceptional arithmetic replays affected scalar expressions with rational operands. It does not create a dense Hessian. Ordinary training costs `O(E*n*d+I*m*d+n*d)` with `m=8`, plus exceptional variable-precision work; prediction is O(d). The package tests include the separated-slope bisection, independent Newton comparisons, finite differences, extreme-range and ownership cases. Run `go test -race ./ml/logistic` before changing the fit or prediction contract.

<a id="gbdt-foundations"></a>

## 62. GBDT Foundations: Train-only Quantiles and Frozen Binary Trees

### 62.1. Choose the target and the competitor

Use one binary outcome per admitted observation. For execution availability, fix the requested amount, decision time, maximum horizon, source and success threshold before observing outcomes; an unavailable outcome is not a negative label. `walkforward.Split` supplies independent issue and score admission. Use the same features, mature training labels and later scoring indices for logistic and GBDT. The linear penalty and the tree leaf penalty have different normalization, so choose them separately inside chronological training windows.

### 62.2. Understand the kernel

Sort a detached training column by value and original row. Choose one-based ranks ceil(b*n/Bins), remove equal cuts and the maximum. Only observed values can become thresholds. Start with z=log(n1/n0); at each round compute g=sigmoid(z) for y=0 or -sigmoid(-z) for y=1, and h=sigmoid(z)*sigmoid(-z). Sum in original row order with Neumaier compensation. The parent sum is independent; scan left prefixes ascending and right suffixes descending, never parent-minus-left.

The leaf has weight -G/(H+Lambda). Compare half the children's squared-gradient scores minus half the parent score. Gain must be strictly greater than MinGain; both child counts must meet MinLeaf. Exact ties choose the smaller feature index, then smaller threshold. Stable preorder is root, left, right. Replay each tree with the raw threshold and multiply its leaf weight by LearnRate exactly once. See the [derivation and golden example](GBDT.md#mathematics).

### 62.3. Execute a complete scenario

```sh
go test ./ml/gbdt -run '^ExampleFit_executionAvailability$' -count=1 -v
go test ./ml/gbdt -run '^Example' -count=1 -v
```

The [example suite](../ml/gbdt/example_test.go) uses separate engineered training and later observations. It covers quote-quality refresh, execution availability, redundant sensor disagreement, workload extremes and a previously constant operating mode. For the execution case, 24 training episodes and six later probes yield five known outcomes; compare Brier on those five, but report decisions and unknown admissions on all six. The training-frequency baseline is 13/24. Thresholding a probability is a caller-owned policy, not a classifier option.

### 62.4. Audit the immutable artifact

Call `FitRows(ctx,x,y,cols,plan)` to avoid duplicating Rows. `Predict(ctx,m,x,rows)` is the canonical batch operation; `m.PredictRow` returns one margin and probability in slices. Use `FeatureCount`, `RoundCount`, `NodeCount` and `Node` for structural inspection. Copying a Model shares read-only state; mutating X, Y, Loss or TreeNodes after Fit cannot alter its trees. Appending an extreme holdout row cannot change preceding forecasts or fitted thresholds. A finite forecast outside the training envelope is not evidence of calibrated extrapolation.

### 62.5. Verification and resource discipline

`MaxCells` bounds both fit and prediction input; `MaxNodes` admits the full requested tree reservation even for constant data. The aggregate portable byte ceiling is separate. No parameter is automatically reduced. Preparation sorts d columns in O(d*n*log(n)); complete Fit is O(d*(n*log(n)+B)+T*(n*d*D+2^D*d*B)). Predict includes all feature checks, O(1+rows*(d+T*D)). Symmetric XOR can stop at a single leaf because the first gain is zero. No implicit missing-value fill, test early stopping or model serialization exists.

```sh
go test ./ml/gbdt -count=1
go test -race ./ml/gbdt -count=1
go test ./ml/gbdt -run '^TestExhaustiveOrderedBinaryOracle$' -count=1 -parallel=4 -timeout=10m -args -gbdt.exhaustive
```

The extended test covers the complete finite ordered binary feature domain through 6x3, not all floats. The routine suite retains ordered matrices through 4x3, row-multiset oracles through 6x3, independent multi-round tests and cancellation/ownership checks. Use [the full guide](GBDT.md) for error precedence, budgets and integration.

---

<a id="isotonic-foundations"></a>

## 63. Isotonic Foundations: Exact Weighted Calibration of Frozen Scores

### Separate the mathematical jobs

A classifier ranks or estimates a binary event from features; isotonic fits a nondecreasing map of one frozen scalar score. Fit on disjoint matured outcomes. For a secondary classifier pipeline use four chronological cohorts: primary training, additional classifier training on frozen primary predictions, isotonic calibration, final evaluation. Choose the target, horizon, maturity rule and `Linear`/`Clamp` profile before the final outcomes are known.

### Understand a pooled plateau

For scores 1, 2, 3, 4 with exact node fractions 0/2, 2/3, 0/1, 1/1, PAVA merges scores 2 and 3 into 2/4. The fit is constant on the entire inclusive interval [2,3]. A query at 2.5 has one supporting block; at 3.5, StepLeft returns 0.5 and Linear returns 0.75, with two supporting indices. Distinct rational rates that round to one float64 remain distinct blocks; equal exact fractions merge.

```go
rows := []isotonic.Observation{
    {Score: 2, Label: 1, Count: 2}, {Score: 1, Label: 0, Count: 2},
    {Score: 2, Label: 0, Count: 1}, {Score: 3, Label: 0, Count: 1},
    {Score: 4, Label: 1, Count: 1},
}
model, err := isotonic.Fit(ctx, rows)
if err != nil { return err }
p, err := model.PredictLinear(3.5, isotonic.Reject)
if err != nil { return err }
fmt.Println(p.Probability, p.LowerBlock, p.UpperBlock) // 0.75 1 2
```

This is a fragment for an error-returning caller with `context`, `fmt` and `github.com/lvlath/go/ml/isotonic`; the [package examples](../ml/isotonic/example_test.go) are complete executable sources. `Blocks()` copies all exact statistics and `IsNil()` tests pointer presence, not readiness.

### Evaluate on untouched observations

In the [rare-event shipment example](../ml/isotonic/example_test.go), 1,200 calibration outcomes produce five plateaus. A later 1,200-outcome cohort contains 30 events. The frozen frequency, raw probabilities and calibrated probabilities yield Brier 0.024378, 0.027283 and 0.024217 respectively; strict log loss is 0.116961, 0.136709 and 0.113889 nats. Four hundred later outcomes use clamped scores. These engineered observations illustrate diagnostic mechanics, not statistical evidence of benefit. `forecastscore.ScoreBinary` reports common-cohort Brier/Gain/ECE; evaluate strict log loss separately, with +Inf for contradicted zero or one. Never clip to hide this failure.

```sh
go test ./ml/isotonic -run '^Example' -count=1 -v
go test -race ./ml/isotonic -count=1
```

See [ISOTONIC.md](ISOTONIC.md) for exact arithmetic, errors, limits and ownership, and the [FAQ](FAQ_%26_TIPS.md#isotonic-faq) for range shift and one-plateau diagnostics.

---

<a id="competingrisk-foundations"></a>

## 64. CompetingRisk Foundations: Cohort Incidence and Right Censoring

Use [CompetingRisk](COMPETINGRISK.md) when mutually exclusive events compete within a cohort. Establish one subject per planned episode, a common normalized origin, a fixed horizon and an inclusive censor time. Both event increments use the same pre-event survival and risk set; censors leave afterward. A cohort CIF is neither a binary label nor an individualized prediction.

### 64.1. Estimate once; query within support

```go
// Imports: context, fmt, github.com/lvlath/go/evaluation/competingrisk.
rows := []competingrisk.Subject{
    {Duration: 1, Cause: competingrisk.First},
    {Duration: 1, Cause: competingrisk.Censor},
    {Duration: 2, Cause: competingrisk.Second},
    {Duration: 3, Cause: competingrisk.First},
    {Duration: 4, Cause: competingrisk.Censor},
}
curve, err := competingrisk.Estimate(context.Background(), rows, len(rows))
if err != nil { return err }
point, ok := curve.At(4)
if !ok { return fmt.Errorf("unsupported cohort horizon") }
fmt.Printf("%.6f %.6f %.6f\n", point.FirstCIF, point.SecondCIF, point.Survival)
// 0.466667 0.266667 0.266667
```

The raw first-event proportion is 2/5, not 7/15. At the last censor no subjects remain under observation, yet event-free survival is positive. Never allocate that mass to a cause. A query at 5 is unavailable. For repeated queries retain the curve; EstimateAt and EstimateFinal are one-shot projections, not more efficient partial fits.

### 64.2. Compose with causal admission

`firstpassage.Evaluate` labels each path; its Confirmed count is in normalized ticks. Convert a predeclared inclusive endpoint to checked End+1 for WalkForward. Keep the complete scheduled denominator, apply calendar maturity before admitting outcomes, and do not restrict the CIF cohort to CanScore: right-censored subjects have no valid binary label but contribute risk time. Timeout becomes administrative censoring at H; a confirmed loss uses the last known tick. Pending stays separate, and Ambiguous requires separate all-first/all-second sensitivity scenarios. These scenarios are not confidence intervals.

Use the [five package examples](../evaluation/competingrisk/example_test.go) for reliability, job completion, deadline, observation loss and symmetry. Run the [event cohort audit](../examples/event_cohort.go) with `go run ./examples/verify.go -only event_cohort -repeat -race`. Its engineered candle, quote-position and decision-availability cohorts are deliberately separate; changing regime rankings under uncertainty blocks automatic deployment. See the [FAQ](FAQ_%26_TIPS.md#competingrisk-faq).

---

<a id="tailrisk-foundations"></a>

## 65. TailRisk Foundations: Exact Empirical VaR and ES

### 65.1. Prepare one comparable cohort

`evaluation/tailrisk` consumes signed integer losses: positive is loss, negative is profit, zero is an observed outcome. Declare currency/unit, horizon, source cutoff and inclusion policy first. For a PnL ledger, reject `math.MinInt64` before negation; the loss kernel itself admits all int64 values. Complete capital periods and closed cycles answer different questions; keep them separate. Profit Factor operates on the original net PnL, while drawdown operates on chronological equity. Do not sort the ledger itself.

### 65.2. Interpret atomic mass before rounding

For reduced level $a/b$, ascending rank $r=\lceil na/b\rceil$ and boundary $v$, count $m$ strict losses and $c$ ties. With exact strict sum $S$,

$$
T=n(b-a),\qquad B=T-bm,\qquad ES=\frac{bS+Bv}{T}.
$$

At `5/8` on `[1,2,3,10]`, rank 3 selects VaR 3; one complete loss 10 and half a loss 3 give ES 23/3. On `[0,0,10,10]` at `3/4`, no observation strictly exceeds VaR, yet the exact ES is 10. `TailMass` and `BoundaryMass` count subobservations with denominator b. At 95% and N=71 the tail is 3.55 observations; at N=2 it is 0.10.

### 65.3. Choose the API and consume the evidence

`Compute` accepts arbitrary exact confidence; `Compute95` and `Compute99` are full-report presets. `ComputeVaR` returns `(int64, bool, error)` and `ComputeRoundedES` returns `(float64, bool, error)`; each runs the complete kernel and discards the remaining witnesses. Use a full report if both metrics or exact comparisons are required. Check err, then Defined; a measured zero is not an empty cohort.

In the [micro-USDT example](../evaluation/tailrisk/example_test.go), exact ES `8400007/6` exceeds the integer limit `1400001`, even though six-decimal currency display is `1.400001`. Decode the exact fraction with `big.Rat.SetString` and compare in the original integer unit. Never compare exact thresholds against rounded ES or clamp MaxInt64.

### 65.4. Run practical examples and integrate

The five examples cover matched hospital stock policies, insurance exposure zeros, two signed PnL books, exact monetary limits and confidence-level mass screening. The standalone closed-cycle audit checks profit factor, tail evidence and chronological drawdown independently, with a separate full-period cohort.

```sh
go test ./evaluation/tailrisk -run '^Example' -count=1 -v
go run ./examples/verify.go -only closed_cycle_risk -repeat -race
```

The kernel is deterministic, retrospective and batch-only. It uses two private int64 arrays (16n payload bytes) and bounded exact arithmetic; O(n log n) time. Report open or unresolved outcomes, cohort completeness and effective tail mass independently. Do not pool incompatible horizons or average period-level VaR/ES. See [TAILRISK.md](TAILRISK.md) and [TailRisk FAQ](FAQ_%26_TIPS.md#tailrisk-faq).

---

<a id="rv-foundations"></a>

## 66. RV Foundations: Exact Observed Variation and Causal Readiness

### 66.1. Choose a scheduled return grid

For twelve five-minute returns ending at t, the measured feature covers the previous hour. Usually thirteen adjacent closes are needed. Use natural-log returns in decimal fractions; the missing price at k invalidates both returns ending at k and k+1. A valid reset starts a fresh history. Preserve scheduled timestamps and the Gap/Warmup/Ready distinction: zero volatility in a complete flat window is real evidence.

### 66.2. Read exact variation, not a rounded proxy

For a complete window, A is the sum of squares, C the sum of W-1 internal adjacent absolute products, B=c*C with c exactly `0x1.921fb54442d18p+0`, and J=max(0,A-B). There is no finite-sample correction or annualization. A, sqrt(A), B and J round independently. The exact sums use 2^-2148 units; the root is bracketed using exact powers of two and compared with the squared midpoint. A finite published A can be zero despite a positive root. B may exceed A; never clamp it.

With W=3, [1,-2,0,3] gives A=5, B=2c, then A=13, B=0. The square of 1 and its pair with -2 both leave. The new zero-times-three pair adds nothing. The arithmetic is exact even when a binary64 product would underflow.

### 66.3. Compute once and consume the original coordinates

Use `rv.Compute(ctx, rows, rv.Options{CadenceNS: cadence, Window: 12})`. Check err before any access, then inspect `result.At(i)` or `result.Last()` in O(1). They return detached scalar points. For one-off projections use ComputeAt or ComputeLast; both still validate and compute the entire supplied grid, not just the requested coordinate. A final Gap or Warmup is not an invitation to search backward for a stale result. See [RV.md](RV.md) for the complete runnable example and proof.

The recovery example uses 37 synthetic closing prices: one outage suppresses two returns, the dashboard withholds risk at count 11, and the first new complete hour publishes 14.88 basis points. This is a readiness decision, not a trade.

### 66.4. Evaluate a forecast on mature outcomes

Keep conditional GJR-GARCH variance separate from observed RV. For a decision at t the next-hour target uses returns in (t,t+60m], not the feature ending at t. Freeze forecasts before joining matured targets; compare baseline, baseline+RV and baseline+RV+PositiveExcess on common eligible rows with independent time blocks. Source availability is not implied by EndNS. The composite scenario uses series, rv and pairedloss; it reports a negative persistence gain on its synthetic fixture, not a promised improvement.

```sh
go test ./econometrics/rv -run '^Example' -count=1 -v
go run ./examples/verify.go -only realized_regime -repeat -race
```

See the [guide](RV.md), [FAQ](FAQ_%26_TIPS.md#rv-faq) and [charter](../econometrics/rv/doc.go). The batch kernel has O(n) time with bounded arithmetic and up to 52 exact root bisections per ready row, O(n) output and no W-sized history. Benchmark the intended workload; insufficient common history or unresolved availability blocks any claim of economic usefulness.

---

<a id="kalman-foundations"></a>

## 67. Kalman Foundations: Causal State Estimation and Missing Observations

### 67.1. Choose the state and units

A scalar beta is a coefficient, not a price forecast; a navigation state can be position and velocity. Initialize the completed posterior with `Start` (or `StartScalar` with a positive variance). Define F, Shift, G, H and full R at each scheduled step in compatible physical units. G is a process factor, not Q itself. Keep the time and availability policy outside the filter.

### 67.2. Predict, then condition only on available channels

The prior uses F and Q=GG^T. Select true Valid coordinates in ascending order; compress both axes of R. A missing channel never becomes a zero measurement or large artificial variance. Even with an empty mask, full R and all numeric fields are validated, and the prior is returned as the posterior. The innovation solve is delegated to MATRIX; the posterior uses Joseph form and is checked for SPD without diagonal jitter.

For a scalar prior with mean 1, variance 3, H=1 and R=1, an observed zero produces mean 0.25 and variance 0.75; the same zero with Valid=false leaves mean 1 and variance 3. `StepScalar` is the scalar Frame adapter, not a different solver.

### 67.3. Commit or retry

Check errors before consuming `Result`. Use `Prior` and `Posterior` for the new index; `Advance` projects only the posterior without reducing computation. An error returns nil and the committed previous state remains available. A detached Snapshot is sufficient for numeric continuation only; validate external mathematics version, units, session, source revision/offset and parameter digest before restoring it with Start.

### 67.4. Exercise causal use cases

The package examples compare dynamic and frozen exposure, GNSS outages, correlated sensors against a diagonal counterfactual, checkpoint recovery and covariance quarantine. The composite scenario fits origin-constrained OLS on the training prefix and scores both beta values on a common matured cohort. BTC(t+1) is not available to beta(t); it only participates in the later residual. Report coverage, turnover and costs separately from RMS. No trade is authorized by the filter.

```sh
go test ./econometrics/kalman -run '^ExampleStep_' -count=1 -v
go run ./examples/verify.go -only causal_beta -repeat -race
```

See [KALMAN.md](KALMAN.md), [FAQ](FAQ_%26_TIPS.md#kalman-faq) and [charter](../econometrics/kalman/doc.go). Ordinary work is cubic in bounded matrix dimensions; exact range replay and MATRIX workspace are separate. No total RSS or latency guarantee follows from the float64 payload ceiling.

---

<a id="conformal-foundations"></a>

## 68. Conformal Foundations: Exact Ranks and Outward Regression Intervals

### 68.1. Separate prediction, calibration and decisions

Train and optionally tune a regression before calibration. Freeze weights, preprocessing, target units and horizon; use a disjoint mature calibration cohort and publish test bounds before observing their targets. `walkforward.Split` provides chronological admission, not exchangeability. `conformal` expands regression bounds, whereas isotonic calibrates binary scores. The caller owns model identity, label readiness and the evaluation policy.

### 68.2. Choose an exact nominal error and check feasibility

For point forecasts use equal endpoints; for quantile forecasts retain their original interval. The score is nonnegative: max(0,l-y,y-u). Calculate only the violated side, so a target inside a wide interval never forces an irrelevant subtraction. The rank is exact, not a percentile interpolation:

$$
k=\left\lceil(n+1)(1-\alpha)\right\rceil.
$$

For four calibration targets -2, 0, 1, -1 at base point zero, sorted scores are 0, 1, 1, 2. Alpha 2/5 selects rank 3 and radius 1; 1/5 selects rank 4 and radius 2; 1/10 selects rank 5, unavailable. Use `Plan.Rank` before acquisition; rank feasibility requires (n+1)*Num>=Den, not merely a large-looking sample.

### 68.3. Apply a frozen model

In an error-returning function with an active `ctx`, import `github.com/lvlath/go/ml/conformal` and call:

```go
rows := []conformal.Example{{Target: -2}, {Target: 0}, {Target: 1}, {Target: -1}}
plan := conformal.Plan{Alpha: conformal.Fraction{Num: 2, Den: 5}, MaxRows: 4}
fit, err := conformal.Fit(ctx, rows, plan)
if err != nil { return err }
b, ok, err := conformal.ApplyPoint(ctx, fit.Model, 3)
if err != nil { return err }
if ok { fmt.Println(b.Lower, b.Upper) } // 2 4
```

The fragment uses `fmt` and `context` in its enclosing function. The complete program is in [CONFORMAL.md](CONFORMAL.md). For many predictions use `Apply`, and inspect its error and `Finite` before using `At`. Finite zero radius preserves existing bounds; unavailable radius is inactive. TwoSum and a conditional outward Nextafter prevent inward rounding, including 1+2^-54. Unrepresentable arithmetic is ErrNumeric, never abstention.

### 68.4. Audit width and coverage separately

Compare issued point, fixed-width and calibrated bounds on the same mature cohort. Report scheduled, issued, scored, missing and refused counts; report coverage before and after selection with its denominator, mean width and p90 width. In the engineered cold-chain example, interval coverage improves from 2/12 to 10/12 and inspections increase from one to five; one threshold event still goes unflagged. This is a decision-policy illustration, not safety certification or a conditional guarantee. Marginal coverage requires exchangeability, and neither temporal splitting nor a correct rank proves it on a selected week or trade subset.

```sh
go test ./ml/conformal -run '^Example' -count=1 -v
go test -race ./ml/conformal -count=1
```

See [CONFORMAL.md](CONFORMAL.md), [FAQ](FAQ_%26_TIPS.md#conformal-faq), [charter](../ml/conformal/doc.go) and [executable examples](../ml/conformal/example_test.go). Replay Fit with identical immutable calibration input and Plan; changing the model or target definition requires new calibration.

<a id="divergence-foundations"></a>

## 69. Divergence Foundations: Confirmed Extrema and Actual Availability

A new price high with a weaker feature high is a geometric observation, not a prediction. First choose one valid session, a common original row axis, independent confirmation shoulders and actual delivery semantics. RSI warmup or a gap must not be compacted into adjacency. The detector supplies Index and mathematical KnownAt; the caller attaches AvailableAt with `Index < KnownAt <= AvailableAt`.

### 69.1. Match only the information already present

At each price, choose the latest unused feature of the same extremum kind with `feature.Index <= price.Index`, `lag <= MaxLag` and `feature.AvailableAt <= price.AvailableAt`. Equal delivery includes the complete eligible group. Retire the selected and all earlier same-kind features. A missing match resets only its kind; a new successful pair replaces the old anchor even without a signal or beyond MaxSpan. Both differences must be finite; Peak needs strictly positive price and strictly negative feature moves beyond their separate thresholds, Trough the reverse.

For the hand-checkable [golden fixture](DIVERGENCE.md#7-hand-checkable-executable-example), the first pair is available at 6, a Bearish witness at 12, price 14 is unmatched at 16 (feature delivery 17), and price 19 starts a new anchor at 21. Setting the feature threshold to exactly 5 removes the only event. The algorithm uses two monotone cursors, O(p+f) time and O(1) auxiliary space, plus O(min(p,f)) ledger capacity.

### 69.2. Read the complete artifact before projecting

Given an active context and validated price/feature Point slices, import `github.com/lvlath/go/indicators/divergence`. In an error-returning function:

```go
opts := divergence.Options{MaxLag: 2, MaxSpan: 8, MinPriceMove: 1, MinFeatureMove: 2, MaxPoints: 256}
result, err := divergence.Match(ctx, price, feature, opts)
if err != nil {
    return err
}
fmt.Printf("pairs=%d misses=%d events=%d\n", len(result.Pairs), result.Unmatched, len(result.Events))
if event, ok := result.LatestEvent(); ok {
    fmt.Printf("latest historical evidence at row %d\n", event.KnownAt)
}
```

The caller selects these example parameters for its units and budget. `At` and `LatestEvent` are nil-safe value queries; the latter does not recompute. `MatchEvents` and `MatchLatestEvent` still execute full Match. For publication, consume all Events of the completed delivery group, not just the last one. Never emit an already recorded event again because a new batch finished. Match returns nil on error and non-nil empty ledgers on success; IsNil is not freshness.

### 69.3. Compose and verify the real pipeline

```sh
go test ./indicators/divergence -run '^Example' -count=1 -v
go run ./examples/verify.go -only confirmed_extrema -repeat -race
```

The standalone scenario computes aligned Wilder RSI, obtains two masked pivot ledgers, checks direct complete windows, compares exact-index pairs and tests first readiness before/at/after delivery. Delaying one feature changes the engineered result from 31 pairs and 5 witnesses to 30 pairs and 3 witnesses. This is lost causal evidence, not a measured trading loss. Keep the full schedule, independent outcomes and costs; compare baseline, feature sampling at price indices, and confirmed matching on common episodes. See [guide and adapter protocol](DIVERGENCE.md), [FAQ](FAQ_%26_TIPS.md#divergence-faq), [charter](../indicators/divergence/doc.go) and [six examples](../indicators/divergence/example_test.go).

---

**lvlath** teaches algorithms through contracts: every graph option, traversal field, numeric policy, and matrix cell should have a reason you can explain.

For exact exponential levels, follow [EMA foundations](#29-ema-foundations-exact-levels-readiness-and-replay),
then [EMA.md](EMA.md) for arithmetic and checkpoint details, and
[EMA FAQ](FAQ_%26_TIPS.md#13v-ema-faq-exact-smoothing-seeds-and-checkpoints) for
operational mistakes. Run the real scenarios with `go test ./ema -run Example -count=1`.
