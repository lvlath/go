<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  File: docs/FAQ_&_TIPS.md
  Package reference: divergence, conformal, rv, lbfgs, impact, firstpassage, competingrisk, tailrisk, sweep, orderbook, forecastscore, walkforward, asof, pairedloss, cusum, candleshape, doubleturn, pivots, fvg, cvd, volumeprofile, keltner, bbands, profitfactor, sortino, sharpe, drawdown, sessionlevels, vwap, donchian, atr, ema, core, matrix, series, stats, paa, sax, ols, ridge, pca, hmm, rsi, macd, mfi, obv, ad, montecarlo, gbm, jumpdiffusion, gjrgarch, arima, lstm, pacf, tfsax and the wider lvlath package family
  lvlath - FAQ & Tips

  Purpose:
    This document is the practical troubleshooting and best-practices guide for
    lvlath users and contributors. It explains common mistakes, package-selection
    decisions, deterministic behavior, error classification, graph/matrix semantics,
    testing practices, causal time-series contracts, benchmark pitfalls,
    and documentation synchronization rules.
    It is aligned with the lvlath Universal Engineering Standard (UES).

  Contract status:
    This file is guidance, not a replacement for package doc.go contracts. When in
    doubt, package doc.go and current source code are authoritative. This document
    must not mention fictional APIs or stronger guarantees than the implemented
    packages provide.

  Scope:
    - Package selection and algorithm-choice guidance.
    - Common troubleshooting for core, bfs, dfs, dijkstra, matrix, flow, dtw, tsp,
      gridgraph, builder, series, stats, sax, and examples.
    - Testing, benchmarking, documentation, and contribution best practices.
    - Certified PCA covariance factors, leakage-safe reconstruction and spectral diagnostics.
    - Causal hidden-state filtering versus future-conditioned smoothing and MAP-EM training.
    - Fixed-window ACF estimator conventions, numeric safeguards, pair-count diagnostics, and noncausal provenance.
    - Reproducible block-bootstrap indices, unbiased random integers, partial row publication, and resource admission.
    - Exact affine EMA levels, SMA/First readiness, bounded seed continuation and atomic replay.
    - Donchian current/prior windows, shared readiness, finite midpoint, derived-width safety and batch correction boundaries.
    - Exact current-inclusive Bollinger Bands, independent position/width masks, strict range and causal feature admission.
    - Composed EMA/Wilder ATR Keltner bands, joint readiness, fused rounding and caller-side containment.
    - Exact anchored VWAP, positive-weight readiness, rejected-reset rollback and authenticated source-bound continuation.
    - Previous completed session levels, manifest admission, independent day/week readiness, exact selection and causal correction replay.
    - Sampled equity drawdown, exact rational witness ordering, rounded thresholds and censored recovery.
    - Exact excess-return Sharpe, undefined statuses, independent annualization and matched rate conversion.
    - Exact full-count Sortino, variable MAR, undefined downside, independent rounding and minimum-history policy.
    - Exact realized Profit Factor, closed-cycle accounting, undefined states and pooled monetary reports.
    - Exact fixed-grid executed-volume aggregation, deterministic POC/VA, source coverage and safe tick decoding.
    - Causal three-bar FVG events, exact width decisions, confirmation timing, chunk replay and separate censored outcomes.
    - Strict confirmed pivots, exact double-turn geometry, later neckline crossing, candidate priority and authenticated continuation.
    - Correctly rounded closed OHLC morphology, missing/flat distinction, subnormal direction, nilable results and causal cohort admission.
    - Two-sided CUSUM exact rounding, frozen baseline, dual resets, gap isolation, absolute indices and transactional chunk continuation.
    - Exact paired forecast evaluation, independent availability, summary/trace overflow and PLL1 atomic continuation.
    - Wilder RSI warmup masks, deterministic batch/stream semantics, state rollback and checkpoint boundaries.
    - MACD SMA-seeded EMAs, signed features, three readiness masks, checkpoint identity and hot-path ownership.
    - MFI fixed-transition OHLCV windows, zero-volume retention, compensated rebasing and checkpoint authentication.
    - OBV first-bar zero, cumulative Neumaier correction, zero-volume continuity and checkpoint trust boundaries.
    - Chaikin A/D bounded multiplier, first-bar contribution, global batch error precedence and checkpoint replay integrity.
    - Monte Carlo per-path RNG replay, 2W scheduling bounds, stable moments, exact quantiles, byte admission and interruption prefixes.
    - GBM exact-in-distribution lognormal paths, explicit time units, safe wide-number increments, and complete-prefix semantics.
    - Merton jump diffusion with compensated drift, bounded exact Poisson kernels, stable RNG order, and complete-prefix safety.
    - GJR-GARCH causal state, asymmetric shock coefficients, stationary forecast, Gaussian QMLE and explicit nonconvergence.
    - Fixed-order conditional Gaussian ARIMA, Schur roots, burn-in, anchored integration and marginal innovation variance.
    - Frozen PyTorch IFGO LSTM weights, exact-zero batch masking, ModelID-bound streaming state and numeric overflow classification.
    - Common-n Durbin-Levinson PACF, prediction-error variance, stable centering, nilable results and AR-order diagnostic boundaries.
    - Economy SVD dimensions, independent column scaling, rank versus truncation, diagnostic nonconvergence and PCA solver boundaries.
    - Research-only TFSAX exact-DTW/SAX comparisons, leakage-safe evidence, NA metrics, optional Go-native JSON audit and strict non-admission.

  License:
    lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->

# FAQ & Tips

> Practical engineering guidance for using and evolving **lvlath** without breaking contracts.

This file answers the questions that usually appear after reading `README.md` and `docs/TUTORIAL.md`: which package should I use, what does this result field mean, why does this error happen, why is `+Inf` intentional, why did a traversal skip something, and how should I test or benchmark a contract-sensitive algorithm?

For formal package contracts, read `{package}/doc.go`. For theory, diagrams, and algorithm walkthroughs, read `docs/{PACKAGE}.md`.

---

## Table of Contents

**Getting started**

- [1. Choosing the right package](#faq-choosing-the-right-package)
  - [OrderBook FAQ: snapshot admission and depth features](#orderbook-faq)
  - [Sweep FAQ: exact visible-depth feasibility](#sweep-faq)
  - [Impact FAQ: confirmed fills and horizon attribution](#impact-faq)

**Graph**

- [2. Core graph modeling](#faq-core-graph-modeling)
- [3. BFS FAQ](#faq-bfs-faq)
- [4. DFS FAQ](#faq-dfs-faq)
- [5. Dijkstra FAQ](#faq-dijkstra-faq)
- [6. MST FAQ](#faq-mst-faq)
- [7. Flow FAQ](#faq-flow-faq)
- [8. Match FAQ](#faq-match-faq)
- [9. TSP FAQ](#faq-tsp-faq)
- [10. Builder and gridgraph tips](#faq-builder-and-gridgraph-tips)

**Numeric**

- [11. Matrix FAQ](#faq-matrix-faq)
- [12. Stats FAQ](#faq-stats-faq)
  - [Information FAQ: discrete distribution shift](#information-faq)

**Time, features and alignment**

- [13. Series FAQ](#faq-series-faq)
  - [ASOF: decision-time evidence and revision FAQ](#faq-asof-decision-clock)
- [14. ACF FAQ - estimators, scaled numerics and fixed windows](#faq-acf-faq---estimators-scaled-numerics-and-fixed-windows)
- [15. PACF FAQ - covariance, recurrence and safe interpretation](#faq-pacf-faq---covariance-recurrence-and-safe-interpretation)
- [16. PAA FAQ](#faq-paa-faq)
- [17. SAX FAQ](#faq-sax-faq)
- [18. DTW FAQ](#faq-dtw-faq)
- [19. TFSAX FAQ - research-only DTW retrieval and reproducible evidence](#faq-tfsax-faq---research-only-dtw-retrieval-and-reproducible-evidence)
- [20. Pivots FAQ: Confirmation, Strict Ties and Replay](#pivots-faq)
- [21. CUSUM FAQ: Exact Mean-Shift Evidence, Gaps and Atomic Replay](#cusum-faq)

**Fitted models and recurrent inference**

- [22. OLS FAQ](#faq-ols-faq)
- [23. Ridge FAQ](#faq-ridge-faq)
- [24. PCA FAQ](#faq-pca-faq)
- [25. LSTM FAQ: IFGO Inference, Masking and Streaming Replay](#faq-lstm-faq-ifgo-inference-masking-and-streaming-replay)

**Stochastic computation and resampling**

- [26. RNG FAQ: replay, ownership and numeric safety](#faq-rng-faq-replay-ownership-and-numeric-safety)
- [27. Bootstrap FAQ - dependent-data blocks, replay, and safe partial results](#faq-bootstrap-faq---dependent-data-blocks-replay-and-safe-partial-results)
- [28. Monte Carlo FAQ: Replay, Scheduling, Numerics and Partial Results](#faq-monte-carlo-faq-replay-scheduling-numerics-and-partial-results)
- [29. GBM FAQ: Exact Lognormal Steps, Units, Overflow and Complete Paths](#faq-gbm-faq-exact-lognormal-steps-units-overflow-and-complete-paths)
- [30. Jump Diffusion FAQ: Merton Compensation, Poisson Counts and Replay](#faq-jump-diffusion-faq-merton-compensation-poisson-counts-and-replay)

**Hidden regimes and econometrics**

- [31. HMM FAQ - causal regimes, smoothing, decoding and EM](#faq-hmm-faq---causal-regimes-smoothing-decoding-and-em)
- [32. ARIMA FAQ: Conditional Gaussian Fit, Schur Constraints and Anchored Forecasts](#faq-arima-faq-conditional-gaussian-fit-schur-constraints-and-anchored-forecasts)
- [33. GJR-GARCH FAQ: Causal Variance, Leverage, QMLE and Model Release](#faq-gjr-garch-faq-causal-variance-leverage-qmle-and-model-release)

**Trend, momentum, range and candle volume**

- [34. EMA FAQ: Exact Smoothing, Seeds, and Checkpoints](#faq-ema-faq-exact-smoothing-seeds-and-checkpoints)
- [35. RSI FAQ: Wilder streaming, readiness and checkpoints](#faq-rsi-faq-wilder-streaming-readiness-and-checkpoints)
- [36. MACD FAQ - SMA seeding, signed values, batch/stream replay and feature safety](#faq-macd-faq---sma-seeding-signed-values-batchstream-replay-and-feature-safety)
- [37. ATR FAQ: Signed Candles, Readiness, and Replay](#faq-atr-faq-signed-candles-readiness-and-replay)
- [38. BBands FAQ: Exact Dispersion and Independent Masks](#faq-bbands-faq-exact-dispersion-and-independent-masks)
- [39. Keltner FAQ: Joint Readiness, Rounding and Causality](#faq-keltner-faq-joint-readiness-rounding-and-causality)
- [40. Donchian FAQ: Windows, Errors, and Range Safety](#faq-donchian-faq-windows-errors-and-range-safety)
- [41. MFI FAQ: Volume-weighted transitions, compensated windows and authenticated replay](#faq-mfi-faq-volume-weighted-transitions-compensated-windows-and-authenticated-replay)
- [42. OBV FAQ: cumulative signed volume and replay safety](#faq-obv-faq-cumulative-signed-volume-and-replay-safety)
- [43. AD FAQ: Close-Location Volume, Precision and Checkpoint Safety](#faq-ad-faq-close-location-volume-precision-and-checkpoint-safety)

**Market structure and execution evidence**

- [44. VWAP FAQ: Anchors, Exact Means, and Continuation](#faq-vwap-faq-anchors-exact-means-and-continuation)
- [45. CVD FAQ: Anchored Flow and Provenance](#faq-cvd-faq-anchored-flow-and-provenance)
- [46. VolumeProfile FAQ: Exact Grid and Value Area](#faq-volumeprofile-faq-exact-grid-and-value-area)
- [47. SessionLevels FAQ: Manifests, Readiness, and Causality](#faq-sessionlevels-faq-manifests-readiness-and-causality)
- [48. FVG FAQ: Confirmation, Width and Replay](#faq-fvg-faq-confirmation-width-and-replay)
- [49. DoubleTurn FAQ: Confirmation, Crossing and Checkpoints](#doubleturn-faq)
- [50. CandleShape FAQ: Exact Ratios, Masks and Causal Features](#candleshape-faq)

**Evaluation: risk, realized performance and forecast quality**

- [51. Drawdown FAQ: Exact Witness and NAV Boundaries](#faq-drawdown-faq-exact-witness-and-nav-boundaries)
- [52. Sharpe FAQ: Undefined Scores and Scaling](#faq-sharpe-faq-undefined-scores-and-scaling)
- [53. Sortino FAQ: Full-Count Downside and Reporting](#faq-sortino-faq-full-count-downside-and-reporting)
- [54. Profit Factor FAQ: Exact Money and Undefined States](#faq-profit-factor-faq-exact-money-and-undefined-states)
- [55. PairedLoss FAQ: Matched Cohorts, Exact Gain and Checkpoints](#pairedloss-faq)
- [56. WalkForward FAQ: Decision Evidence, Purge and Mature Targets](#walkforward-faq)
- [57. ForecastScore FAQ: Exact Gain, Reliability and Common Coverage](#forecastscore-faq)
- [58. FirstPassage FAQ: Competing Events, Missing Evidence and Label Maturity](#firstpassage-faq)

**Engineering and recipes**

- [59. Errors and diagnostics](#faq-errors-and-diagnostics)
- [60. Determinism and concurrency](#faq-determinism-and-concurrency)
- [61. Testing tips](#faq-testing-tips)
- [62. Benchmark tips](#faq-benchmark-tips)
- [63. Documentation tips](#faq-documentation-tips)
- [64. Quick recipes](#faq-quick-recipes)

**Continuous numerical optimization**

- [65. LBFGS FAQ: Gradient, Search, Budgets and Ownership](#lbfgs-faq)

**Binary probability modeling**

- [66. Logistic FAQ: Prior, Stable Gradients and Frozen Probabilities](#logistic-faq)
- [67. GBDT FAQ: Leakage, Numerical Tails and Exact Split Ordering](#gbdt-faq)
- [68. Isotonic FAQ: Exact Plateaus, Range Policies and Held-Out Evidence](#isotonic-faq)
- [69. CompetingRisk FAQ: Cohort Support and Right Censoring](#competingrisk-faq)
- [70. TailRisk FAQ: Exact Boundary Mass and Safe Reporting](#tailrisk-faq)

**Observed econometrics**

- [71. RV FAQ: Exact Rounding, Gaps and Observed Risk](#rv-faq)
- [72. Kalman FAQ: Masks, Conditioning, Joseph Form and Replay](#kalman-faq)

**Regression uncertainty**

- [73. Conformal FAQ: Exact Ranks, Bounds and Abstention](#conformal-faq)
- [74. Divergence FAQ: Causal Correspondence and Complete Delivery Groups](#divergence-faq)

---

<a id="faq-choosing-the-right-package"></a>

## 1. Choosing the right package

### Package navigation by responsibility

The [complete index](README.md) maps all 73 packages to eleven families. The [physical layout](PACKAGE_LAYOUT.md) is the current family import tree; import the owning package under its family directory. Cross-family composition is legitimate; it does not establish a Go import direction or a universal pipeline.

| Start with the question | Composition map | First contract boundary to verify |
| --- | --- | --- |
| Hops, weighted paths, flows, connecting or touring sites? | [Graph + Numeric](PACKAGE_COMPOSITION.md#1-graph--numeric-topology-and-optimization) | Topology, weight vs capacity, missing arc policy, desired witness. |
| Dependence, compression or alignment of observations? | [Time series](PACKAGE_COMPOSITION.md#2-time-series-observations-to-representation-and-retrieval) | Original grid, masks, window, representation, distance/cost. |
| Fit or use a model? | [Numeric + Machine Learning](PACKAGE_COMPOSITION.md#3-numeric--machine-learning) | Training/holdout split, frozen coordinates, target and units. |
| Predict one binary event? | [Logistic](LOGISTIC.md) | Mature labels, explicit prior and L2, stable logit and common held-out probability cohort. |
| Test nonlinear binary interactions? | [GBDT](GBDT.md) | Explicit plan, observed train cuts, independent chronological comparison. |
| Calibrate an existing scalar binary score? | [Isotonic](ISOTONIC.md) | Separate mature calibration cohort, exact plateaus, explicit range policy. |
| Expand a frozen point or interval regression forecast? | [Conformal](CONFORMAL.md) | Separate mature calibration cohort, exact rank, outward bounds and explicit abstention. |
| Minimize a fixed smooth scalar loss? | [Numeric + Machine Learning](PACKAGE_COMPOSITION.md#3-numeric--machine-learning) · [LBFGS](LBFGS.md) | Same point for value/gradient, explicit Plan, coordinate scaling and independent holdout. |
| Regime, conditional variance or scenario distribution? | [Stochastic + Econometrics](PACKAGE_COMPOSITION.md#4-stochastic--econometrics) | Causal vs retrospective inference, model parameters, time units and logical RNG streams. |
| Price/range channels or measured execution quantities? | [Indicators + Market](PACKAGE_COMPOSITION.md#5-indicators--market-measured-levels-and-execution-evidence) | Finality, readiness, anchor, session and source/classification policy. |
| Geometry, confirmed turn, gap or sequential alarm? | [Structural events](PACKAGE_COMPOSITION.md#6-structural-events--sequential-change-monitoring) | Original indices, KnownAt/BreakAt/ConfirmedAt and actual release; frozen CUSUM baseline. |
| Confirmed price/feature disagreement? | [Divergence](DIVERGENCE.md) | Actual availability, same-kind unique leftward features, strict thresholds, misses and complete groups. |
| Realized outcomes or forecast quality? | [Evaluation](PACKAGE_COMPOSITION.md#7-evaluation-realized-outcomes-and-forecast-quality) | Accounting policy or common matured target, independent masks, disjoint evaluation state. |

### How to diagnose a composition failure

```text
    Input + caller policy
              │
              ▼
    ┌───────────────────────┐    rejected ──► inspect err / domain / resource limit
    │ Owning package API    │
    └───────────┬───────────┘
                ▼
    successful result + readiness / completeness / witness
                │
                ▼
    ┌───────────────────────┐    incompatible ──► align or reject; never fill silently
    │ Caller artifact join  │
    └───────────┬───────────┘
                ▼
    Next admitted API or independent report
```

Do not confuse a nil error with readiness, a structural checkpoint with authentication, an incomplete incumbent with an optimum, or an approximate research ranking with an exact nearest-neighbor certificate. The individual package FAQs below explain their own result/error laws; the maps explain how admitted artifacts may be joined.

<a id="composition-questions"></a>

#### When can I combine outputs from different indicators?

Match instrument, venue, timeframe and observation index. Then intersect the readiness masks promised by the respective APIs. Preserve zeros marked valid. A previous-window range can be ready before the current bar closes, while its close or volume becomes final later. Record the latest availability time among the inputs to each decision. See the [previous-range example](TUTORIAL.md#previous-range-example).

#### Can identical OHLCV bars imply different volume profiles or trade directions?

Yes. Distinct trade sequences can share the same bar extrema and total volume. Record which classified volumes or price allocations the caller supplied. When data are approximated, identify the approximation in the result. The [CVD](../cvd/doc.go) and [volume-profile](../volumeprofile/doc.go) contracts specify accepted inputs.

#### Which outputs should a forecast-quality report use?

For an explicitly scheduled chronological experiment, first use [WalkForward](WALKFORWARD.md) to establish issue-time and final-target masks; neither a fast outcome nor a long embargo extends its period cutoff.
Compare a model and its baseline at exactly the same decision and target times. For example, score each forecast of next-close return by its absolute error once the target matures. Use [PairedLoss](PAIREDLOSS.md) to report independent counts, matched MAEs, exact Gain and coverage. Keep the original mask for downstream blocks. To monitor sustained deterioration, feed an aligned matured-loss grid into [CUSUM](CUSUM.md) with a frozen earlier baseline; an alarm is not a replacement for the paired evaluation. For a simulated portfolio, build equity, return and closed-trade series from its execution ledger, then select [drawdown](../evaluation/drawdown/doc.go), [Sharpe](../evaluation/sharpe/doc.go), [Sortino](../evaluation/sortino/doc.go) or [profit factor](../evaluation/profitfactor/doc.go) according to their input contract.

Use [ForecastScore](FORECASTSCORE.md) instead for paired probabilities of a binary target. Keep exact Brier Gain and independent reliability evidence separate from MAE, ranking and realized performance.

<a id="orderbook-faq"></a>

### OrderBook FAQ: snapshot admission and depth features

**Why do M and WeightedMid not change when K changes?** Both are best-quote statistics. Only I(K) uses the checked prefix sums. WeightedMid=(a*u+b*v)/(u+v) with opposite-side best lots; it is not a learned Markov micro-price. Never substitute K-prefix lots for u,v.

**Can I pass a bookTicker or a zero-volume delta as L2?** No. Pass a real quote pair via `AnalyzeL1`; K>1 requires a separately synchronized L2 source. Apply deletion deltas before admission, and mark a missing side or unsynchronized sequence unavailable. The package never reconstructs source data.

**Why does an invalid tail fail at K=1?** K selects a feature, not the storage extent. Every row is checked before any prefix sum; a late ErrVolume outranks an early potential ErrOverflow. A consumer can read every admitted rank, so malformed tails cannot be hidden.

**Do Counts or IsNil prove readiness?** Counts returns both full side lengths only on successful access; check its error. IsNil checks only receiver pointer identity. A non-nil zero result returns ErrUninitialized from all data accessors. Counts and rank reads are allocation-free on success; there is no need to calculate Metrics just to iterate ranks.

**Can I reuse feed buffers and mutate the returned rationals?** Yes after Analyze returns; the snapshot owns its full arrays. Every Metrics invocation owns fresh rationals. Assigning the Metrics struct shares its pointers, so call Metrics again for independent mutation. Concurrent readers may not overwrite the shared SnapshotResult object.

**Does a valid snapshot guarantee enough liquidity for execution?** No. The prefix sum guarantee covers only K, not arbitrary full-side sums or notional products. Use checked arithmetic and separately identify displayed, simulated and confirmed quantities. Keep source completeness, event/availability clocks and missing observations in the caller. See [the guide](ORDERBOOK.md) and [the tutorial](TUTORIAL.md#orderbook-snapshot-workflow).

<a id="sweep-faq"></a>

### Sweep FAQ: exact visible-depth feasibility

**Why can a K=1 snapshot yield several parts?** K is the orderbook feature aggregation prefix, not a truncation. `sweep.Compute` reads full matching-side ranks from the admitted immutable snapshot. A buy uses ascending asks; a sell uses descending bids.

**Why do 99 and 199 lots at 1% produce one available lot, not two?** The law floors each rank independently: floor(99/100)=0 and floor(199/100)=1. Aggregating first changes the economic model. A finer lot grid changes the integer quantity; 1% of 199 whole XRP gives 1 XRP, while 1% of 1990 tenth-XRP lots gives 1.9 XRP.

**Why does zero budget not mean unlimited, and why can the stop be PriceLimit?** `UseBudget=true` activates affordability even when BudgetTickLots=0. At an inspected rank, the price limit is tested first, then the whole-lot affordability gate, then participation. If a full last rank exactly spends the budget and the request is still unmet, EndOfBook wins because there is no next rank. Filled wins immediately when the target is met.

**Why not use the first emitted part as the reference price?** A better original quote may round to zero available lots. CostFromBest measures adverse average price relative to original rank zero; it is VWAP-bestAsk for Buy and bestBid-VWAP for Sell. Do not add the spread again. Notional is exact up to 127 bits, so do not narrow it to uint64 without an explicit bound, such as an enabled purchase budget.

**Does IsNil mean I can safely use VWAP?** No. It tests pointer identity only. After a successful Compute, Taken=0 implies nil VWAP and CostFromBest, nil Parts and a non-nil zero Notional. A non-nil zero Result is not a successful witness. For positive parts, `Part(i)` takes a slice position; its Rank is the original book index. Copying Result by value shares its slice and exact-number pointers.

**Which facade should I use?** All facades accept positive whole lots and explicit participation. `ComputeBuy`/`ComputeSell` set direction only, `ComputeBuyLimit`/`ComputeSellLimit` enable inclusive price bounds, `ComputeBuyBudget` enables a buy budget, and `ComputeBuyBudgetLimit` enables both gates. Persist or decode a full Request with Compute; all errors and stop semantics are identical. A sell's minimum total proceeds is a caller-side result criterion, not a budget.

**Can I reuse the same snapshot for successive simulated orders?** Independent alternatives are safe; sequential consumption is not automatic. Track used capacity with source identity and preserve remaining inventory and money in the caller. Never post a modeled Part to the confirmed-fill ledger. The [guide](SWEEP.md) and [tutorial](TUTORIAL.md#sweep-visible-depth-workflow) explain the exact witness and unit conversion.

<a id="impact-faq"></a>

### Impact FAQ: confirmed fills and horizon attribution

**Does positive Cost mean a bad execution?** It means the execution price is adverse relative to the decision midpoint for that side, in ticks per lot. It is a price component, not total implementation shortfall or a judgment of route quality. Positive Markout favors the executing side, not its counterparty.

**Why does CostAll differ from CostMatched?** All confirmed lots contribute to CostAll; only MatchedLots contribute to CostMatched, MoveMatched and MarkoutMatched. The exact identity uses the matched denominator. Report coverage separately; do not delete Missing or Pending or replace nil horizon values by zero.

**Can a late confirmation use a later quote?** No. The confirmation must be known by CutNS; the quote must be known by DueNS. Quote age is measured from its event, with equality admitted. `MeasureExact` requires zero age; `MeasureAt` does not filter future fills or clear premature marks. Rebuild the input snapshot before a new cut or horizon.

**What happens on malformed or absent data?** Nil ledger returns ErrNilInput; explicit empty ledger succeeds with full residual and nil averages. A present stale/future quote fails with ErrClock, invalid prices or mark presence with ErrQuote; no partial report escapes. `At` returns fresh rationals, but direct writes to public Rows are caller mutation. `IsNil` only tests pointer identity.

**Can Sweep output substitute for confirmations?** No. Keep venue fill IDs, clocks, grid, revision, fees and attempt denominator in the application. A cumulative order update cannot reconstruct per-fill prices and times. Use [the guide](IMPACT.md), [tutorial](TUTORIAL.md#impact-confirmed-execution-workflow) and [book execution audit](../examples/book_execution.go) for an explicitly synthetic comparison.

### Q1.1. I have a graph. Which package should I start with?

Start with the question, not the algorithm name.

| Question | Use | Reason |
| :--- | :--- | :--- |
| “How many hops away is this vertex?” | `bfs` | BFS minimizes edge count. |
| “Which vertices are in the same weak island?” | `bfs.Components` | Weak membership ignores direction for component grouping. |
| “What is a deterministic deep traversal?” | `dfs` | DFS gives post-order and forest-style structure. |
| “Does this graph contain a cycle?” | `dfs.DetectCycles` | Returns deterministic witness cycles. |
| “What order can I execute a DAG?” | `dfs.TopologicalSort` | Topological order is a directed acyclic graph contract. |
| “What is the cheapest route by weight?” | `dijkstra` | Dijkstra minimizes non-negative total cost. |
| “What is the cheapest connected backbone?” | `mst` | MST solves minimum connected spanning structure. |
| “What is the maximum throughput?” | `flow` | Flow solves capacity-constrained source-to-sink movement. |
| “How do I turn graph topology into numeric features?” | `matrix` | Adjacency, incidence, degree vector, metric closure, algebra. |
| “How do I inspect singular directions of a rectangular dataset?” | `matrix.SVDDefault` | Direct economy Jacobi; numerical rank and full singular modes without normal equations. |
| “How do I model a grid map?” | `gridgraph` | Generates lattice topology instead of manual wiring. |
| “How do I build repeatable fixtures?” | `builder` | Deterministic graph/data generation. |
| “How do I compress a fixed-size scalar time-series window?” | `paa` | Exact fractional PAA averages with rational boundaries and no dropped tail. |
| “How do I encode a fixed-length symbolic signature?” | `sax` | Fractional PAA + right-bin quantization, compatible Euclidean MINDIST. |
| “How do I audit exact DTW recall versus a SAX heuristic without claiming a TFSAX encoder?” | `tfsax` research gate | Separate exact full scan, TopM SAX ranking and strict-ID family metrics; not production TFSAX. |
| “How do I align two time series?” | `dtw` | Dynamic Time Warping handles local timing drift. |
| “How do I compute robust moments or merge workers?” | `stats` | Welford/Chan moments, exact mean sum, scaled M2. |
| “How do I normalize heldout features without refit?” | `stats` | Immutable fitted model over matrix columns. |
| “How do I estimate linear factor coefficients and reuse them?” | `ols` | Full-rank QR, original-unit beta/intercept, immutable prediction. |
| “How do I fit correlated or wide linear factors with explicit L2 shrinkage?” | `ridge` | Augmented QR, positive Lambda, unpenalized intercept and frozen physical predictions. |
| How do I estimate one binary event probability? | `logistic.Fit` / `FitL2` | Explicit prior, slope-only L2 and verified finite logit; evaluate a later matured cohort. |
| How do I compare nonlinear binary forecasts? | `gbdt.Fit` / `FitRows` | Freeze train-only cuts, tune on inner folds, score common mature rows. |
| How do I fit a monotone calibration map? | `isotonic.Fit` / `Predict` | Exact integer counts, explicit continuation and disjoint test. |
| How do I calibrate a regression interval? | `conformal.Fit` / `Apply` | Exact fractional error, mature calibration cohort separate from training, no narrowing. |
| How do I match confirmed extrema causally? | `divergence.Match` | Original rows, real delivery, no feature reuse, per-kind chain reset. |
| “How do I minimize a general smooth loss with a known analytic gradient?” | `lbfgs` | Explicit Plan, strong Wolfe, no partial result; not a statistical model or constrained solver. |
| “What serial dependence or cycle repeats at a fixed sample-index lag?” | `acf` | One full-window mean, explicit denominator, exact pair counts. |
| “Which autoregressive lag adds linear dependence after shorter lags are removed?” | `pacf.ComputeCentered` | Durbin-Levinson common-n PACF with order-wise prediction variances. |
| "How do I smooth a signed finite level and preserve exact warmup through restart?" | `ema.ComputeSMA` / `ComputeFirst` / `NewSMA` / `NewFirst` | Exact affine updates, explicit readiness and bounded Snapshot/Restore. |
| "How do I measure gap-aware ranges for signed candle prices?" | `atr.ComputePeriod` / `NewPeriod` | Exact TR, Wilder ATR, independent readiness and exact seed continuation. |
| "How do I compare a close against preceding observed highs and lows?" | `donchian.ComputeExcludeCurrent` | Explicit prior window; owning Upper/Middle/Lower and one mask; no execution assumptions. |
| "How do I measure rolling dispersion and the current relative position?" | `bbands.Compute` / `ComputeClassic` | Exact centered bands, independent PercentB/Bandwidth masks and no clamp. |
| "How do I combine a smoothed trend and gap-aware range?" | `keltner.Compute` / `ComputeSMA` / `ComputeFirst` / `ComputeClassic` | Public EMA and ATR, joint readiness and fused bands. |
| "How do I calculate an exact price-volume mean from explicit session/news origins?" | `vwap.ComputeDefault` / `NewDefault` | Exact binary-input weights/products, positive-weight readiness, transactional reset and bounded continuation. |
| "How do I compare against a previous completed trading day or week?" | `sessionlevels.ComputeDaily` / `ComputeWeekly` | Caller-prepared intervals, exact prior H/L/last close and shared readiness. |
| "How large was the observed equity loss from its peak, and when did it recover?" | `drawdown.Compute` | Correctly rounded profile and exact witness, no inferred cashflows. |
| "How does average excess return compare with total variability?" | `sharpe.Compute` / `ComputeSample` / `ComputePopulation` | Exact-input ratio, separate undefined states and explicit IID annualization. |
| "How does average excess return compare with target-relative downside?" | `sortino.Compute` / `ComputeDefault` / `ComputeWithAnnualization` | Full-count lower moment, explicit MAR, negative singleton and independent scaling. |
| "How do I compare realized winning and losing monetary outcomes?" | `profitfactor.Compute` | Exact closed-cycle net PnL totals and ratio with explicit undefined reasons. |
| "How large is the exact adverse empirical tail?" | `tailrisk.Compute` | Signed integer losses, rational confidence, exact VaR/ES and atomic boundary mass. See [guide](TAILRISK.md). |
| "Where did recorded execution volume trade?" | `volumeprofile.Compute` | Exact fixed-grid lots, deterministic POC/VA and explicit undefined state. |
| "How do I admit a two-sided displayed quote and compute depth features?" | `orderbook.Analyze` / `AnalyzeL1` / `Counts` / `Metrics` | Full validated ranks, explicit K, exact rationals; source availability external. |
| "How much of a request fits one admitted visible book?" | `sweep.Compute` / `ComputeBuyBudget` / `ComputeSellLimit` | Exact modeled parts, original-best deterioration, remaining lots and stop; no order placement or liquidity reservation. |
| "How costly were confirmed fills relative to the decision and horizon?" | `impact.Measure` / `MeasureAt` / `MeasureExact` | Separate all-filled and matched means, exact temporal witnesses and coverage. |
| "How do I audit classified buy/sell flow over explicit periods?" | `cvd.Compute` / `ComputeStrict` / `ComputeTracked` | Exact signed prefixes, independent unknown volume and provenance; no classifier. |
| "How do I archive a three-bar gap without future-fill leakage?" | `fvg.Detect` / `DetectResult` | Exact threshold, original endpoints, closed-bar confirmation and stable event ledger. |
| "How do I obtain strict swings on a masked scalar series?" | `pivots.DetectResult` / `New` | Separate Index and KnownAt; strict window and v1 replay. |
| "How do I detect a double top or bottom without premature alerts?" | `doubleturn.DetectResult` / `DetectTops` / `DetectBottoms` | Consecutive strict pivots, exact geometry, later strict neckline crossing and detached state. |
| "How do I measure a closed candle's body and shadows across price scales?" | `candleshape.Describe` / `SeriesOHLC` / `AnalyzeOHLC` | Independent nearest-even ratios; exact direction, missing/flat distinction and no history. |
| "How do I monitor sustained deviations in a scalar stream or matured forecast losses?" | `cusum.Analyze` / `Detect` / `Stream.PushBatch` | Frozen normalization, exact two-stage rounding, sparse crossing events and complete transactional continuation. |
| "How do I prevent temporal leakage and early-stop selection bias?" | `walkforward.Split` | Independent Role/CanIssue and retrospective CanScore; predeclared risk and final label within the same cutoff. |
| "How do I compare candidate and baseline forecasts after labels mature?" | `pairedloss.Score` / `Summarize` / `Accumulator.AddRows` | Exact common-pair loss, coverage and transactional replay. |
| "How do I compare binary probability forecasts and audit calibration?" | `forecastscore.ScoreBinary` | Exact paired Brier Gain, independent reliability bins and ECE, explicit coverage. |
| "Which sampled event came first, and when was the label provable?" | `firstpassage.Evaluate` / `EvaluateAt` | Six outcomes, explicit unresolved evidence, exact signed grid and prefix maturity. |
| How do I estimate both competing event incidences? | `competingrisk.Estimate` | Fixed cohort, shared risk, explicit right censoring and support. |
| “How strong are smoothed up/down changes in an ordered positive price feed?” | `rsi.ComputePeriod` / `Stream.Push` | Wilder oscillator with a validity mask or zero-allocation, single-owner recurrence. |
| “How do fast and slow price trends diverge and how does that separation change?” | `macd.ComputeDefault` / `NewDefault` | SMA-seeded EMA, three signed aligned series, independent readiness masks and replayable Stream. |
| “How much rising versus falling typical-price flow occurred over the most recent candles?” | `mfi.ComputeDefault` / `NewDefault` | Volume-weighted last-P-transition MFI, warmup mask, compensated rolling ring and detached checkpoint. |
| “What signed volume has accumulated since a chosen session origin?” | `obv.ComputeCandles` / `New` | Closing-price direction, seed zero, Neumaier compensation, transactional replayable stream. |
| “How does close location inside each candle weight cumulative volume?” | `ad.ComputeCandles` / `New` | Chaikin multiplier times current base volume, first-bar inclusion, Neumaier and snapshot replay. |
| “How do I build deterministic Monte Carlo, GBM or sensor-noise paths?” | `rng.Factory.Stream` | Pinned PCG-DXSM, logical path IDs and cached normals; not a cryptographic PRNG. |
| “How do I execute many independent stochastic paths with identical full-run statistics across worker counts?” | `montecarlo.Run` / `EstimateParallel` | Per-path RNG, ordered `stats.Moments`, bounded 2W dispatch and strict error/prefix law. |
| “How do I sample positive GBM prices at irregular explicit times?” | `gbm.Simulate` / `SimulateSeeded` | Exact-in-distribution lognormal endpoints, no implicit annualization, complete or valid prefix. |
| “How do I simulate compensated Poisson jump risk over GBM?” | `jumpdiffusion.Simulate` | Discrete Poisson counts and aggregated normal log jumps; experimental scenario model. |
| “How does a negative return shock change the next conditional variance?” | `gjrgarch` | Immutable asymmetric variance, causal `Step`/`Filter`, first-shock forecast and constrained QMLE. |
| “How much realized variation was measured in a complete return window?” | `rv` | Exact A, independent root, BPV and positive excess; explicit readiness. |
| How do I update a linear hidden state when measurements are missing? | `kalman` | Prior, posterior, compressed innovations, explicit masks and full SPD admission. |
| “How do I estimate and forecast fixed-order nonseasonal ARIMA levels?” | `arima.Fit` / `Model.Forecast` | Conditional Gaussian estimand, strict Schur roots, anchored levels and marginal innovation variance. |
| “How do I extract recurrent features from a frozen network over variable-length sessions?” | `lstm.Import` / `Model.InferSequence` | Immutable IFGO weights, length-masked `[B,T,D]`, zero padding, detached `Final`. |
| “How do I build dependent-data bootstrap index ensembles?” | `bootstrap.SampleIndices` | Moving/Circular/Stationary blocks, replay ID and only complete rows. |
| “How do I infer a hidden operating regime from time-ordered observations?” | `hmm` | Typed causal filtering, smoothing, Viterbi, and independent-sequence EM. |
| “How do I reduce multivariate dimensions without a response variable?” | `pca` | Validated covariance spectrum and a frozen loadings model for holdout inference. |
| “How do I pair an ordered even subset at minimum total cost?” | `match.Perfect` | Exact weighted Blossom, detached original-index pairs; explicit Greedy is weaker. |
| “How do I visit all cities in a route?” | `tsp` | Tour construction/improvement/exact-small-instance routing. |

### Q1.2. How do I avoid using the wrong algorithm?

Keep this mental table:

```text
minimize hops                          -> BFS
inspect depth structure                -> DFS
prove/locate cycle                     -> DFS cycle witness
order DAG tasks                        -> DFS topological sort
minimize weighted cost                 -> Dijkstra
connect all cheaply                    -> MST
maximize throughput                    -> Flow
compute all-pairs costs                -> Matrix metric closure
inspect rectangular singular modes     -> Matrix SVDDefault (not pseudoinverse/PCA Fit)
validate grid/causal features          -> Series
stream/merge stable moments            -> Stats
fit training-only scaling              -> Stats
fit full-rank linear factors           -> OLS (pivoted QR, no refit)
fit correlated/wide factors            -> Ridge (positive Lambda, unpenalized intercept)
compress latent features               -> PCA (train-only covariance basis; no target)
infer hidden temporal regime           -> HMM FilterStep (causal; no future observations)
detect fixed-window serial dependence  -> ACF ComputeDefault (not causal)
screen partial AR lag dependence       -> PACF ComputeCentered (common-n, not causal)
smooth a causal signed level           -> EMA ComputeSMA / ComputeFirst / Stream.Push
measure gap-aware candle ranges        -> ATR ComputePeriod / Stream.Push (not EMA or NATR)
select an observed prior-bar range     -> DONCHIAN ComputeExcludeCurrent (not a smoothed range)
measure rolling SMA/std dispersion     -> BBANDS Compute / ComputeClassic (current-inclusive; independent masks)
compose EMA and Wilder ATR bands       -> KELTNER Compute / ComputeSMA / ComputeFirst / ComputeClassic
compute explicit-origin weighted price -> VWAP ComputeDefault / Stream.Push (not rolling, HLC3 or a calendar)
fixed previous session H/L/last close  -> SESSIONLEVELS ComputeDefault / ComputeDaily / ComputeWeekly
sampled equity risk / witness          -> DRAWDOWN Compute / ComputeMaximum / ComputeCurrentDepth
risk-adjusted excess-return report     -> SHARPE Compute / ComputeSample / ComputePopulation (explicit K)
target-relative downside report        -> SORTINO Compute / ComputeDefault / ComputeWithAnnualization (explicit MAR, K)
closed-cycle monetary performance      -> profitfactor.Compute (one settled net amount per cycle)
fixed-grid executed volume             -> volumeprofile.Compute (integer ticks/lots)
classified execution flow              -> cvd.Compute (explicit method, resets and completeness)
confirmed price-gap intervals          -> fvg.Detect / DetectResult (closed H/L; exact threshold, no fill state)
confirmed double-turn breakouts        -> doubleturn.DetectResult / DetectTops / DetectBottoms (strict later crossing)
closed OHLC body and shadows           -> candleshape.Describe / AnalyzeOHLC (exact ratio rounding, two flags)
sequential mean-shift alarms           -> cusum.Analyze / Detect / Stream.PushBatch (frozen baseline, dual reset, absolute index)
causal chronological cohort admission  -> walkforward.Split (fixed risk / issue and score masks)
paired forecast evaluation             -> pairedloss.Score / Summarize / AddRows (same cohort; exact Gain)
paired binary probability evaluation   -> forecastscore.ScoreBinary (Brier / Gain / ECE)
sampled competing event labeling       -> firstpassage.Evaluate / EvaluateAt (Outcome / KnownAt)
confirmed execution attribution        -> impact.Measure (CostAll / matched move and markout)
compute causal Wilder price strength   -> RSI ComputePeriod / Stream.Push
compute signed trend-separation factor -> MACD ComputeDefault / Stream.Push
compute volume-weighted OHLCV flow     -> MFI ComputeDefault / Stream.Push
compute cumulative signed volume       -> OBV ComputeCandles / Stream.Push (no warmup)
compute candle close-location flow     -> AD ComputeCandles / Stream.Push (first bar contributes)
drive independent stochastic trials    -> MONTECARLO Run / EstimateParallel (ordered vector moments)
simulate exact lognormal GBM paths     -> GBM Simulate / SimulateSeeded (explicit time units, positive prices)
simulate compensated Merton jumps      -> JUMPDIFFUSION Simulate / SimulateSeeded (no calibration)
measure causal asymmetric variance     -> GJRGARCH Filter/Step / ForecastVariance (no price simulation)
fit a fixed-order conditional mean     -> ARIMA Fit / Model.Forecast (not exact diffuse MLE)
extract frozen recurrent embeddings    -> LSTM Import / Model.InferSequence (not training)
replay a recurrent telemetry stream    -> LSTM Model.InferChunk with local lengths and Final state
fit conditional Gaussian QMLE          -> GJRGARCH Fit with explicit Initial (check convergence)
compute exact empirical path quantiles -> MONTECARLO RunWithQuantiles (budgeted raw storage)
draw dependent-data index replicates   -> BOOTSTRAP SampleIndices (no statistic or CI)
retrospective regime audit             -> HMM Smooth / Decode (future-conditioned)
encode symbolic SAX words              -> SAX
audit SAX shortlist versus exact DTW   -> TFSAX research adapter (NOT production encoder)
align time-warped signals              -> DTW
build a closed tour                    -> TSP
```

The most common mistake is using BFS on a weighted routing problem. BFS answers “fewest edges,” not “cheapest total weight.” Use `core.UnweightedView(g)` for a deliberate hop projection; keep the weighted source for Dijkstra.

---

### Q1.3. My input is a time series: should I start with `series` or `dtw`?

Use `series` when the immediate question concerns exact integer-nanosecond
cadence, missing whole grid slots, lagged observations, finite differences,
relative/logarithmic returns, or complete sample-index windows. Its transforms
**preserve the length** of the supplied array and publish a `Valid` mask.

Use `dtw` when you need to compare patterns despite permitted local timing
stretching under a specified alignment cost and window. It does not replace
exact-grid checking. These packages are independent: an application may choose
to validate a series first, but neither package implicitly resamples or fills
gaps for the other. See [`SERIES.md`](SERIES.md) and [Series FAQ](#13-series-faq).

---

<a id="faq-core-graph-modeling"></a>

## 2. Core graph modeling

### Q2.1. Why does graph construction use options?

Graph options define the mathematical universe of the graph.

```go
g, err := core.NewGraph(
    core.WithDirected(true),
    core.WithWeighted(),
    core.WithLoops(),
)
```

This is not syntax decoration. It means:

* edges are directed by default;
* non-zero weights are legal;
* self-loops are legal;
* the graph will reject operations that violate other capability rules.

### Q2.2. Should I call `AddVertex` before `AddEdge`?

Usually no. `AddEdge` can create endpoints as part of graph construction. For examples and fixtures, prefer direct edge construction when vertices exist only because edges mention them.

Check every insertion, including static examples (in an error-returning function):

```go
if _, err := g.AddEdge("gateway", "auth", 0); err != nil { return err }
if _, err := g.AddEdge("auth", "profile", 0); err != nil { return err }
```

Use explicit `AddVertex` when an isolated vertex matters:

```go
_ = g.AddVertex("isolated-zone")
```

### Q2.3. Why must even fixture construction check `AddEdge` errors?

An unchecked insertion can silently change the graph fixture and invalidate the result. Handle setup failures in production, tests, benchmarks and examples. In an error-returning setup function:

```go
if _, err := g.AddEdge("A", "B", 1); err != nil { return err }
```

Use an explicitly weighted graph for nonzero weights; use a zero-weight hop topology for BFS.

### Q2.4. Why are deterministic graph surfaces important?

Many valid graph answers are not unique. Without stable ordering, the same graph can produce different but still valid BFS paths, DFS orders, equal-cost Dijkstra witnesses, or MST edge orders.

`lvlath` treats order as a contract. If a package returns ordered output, the source of that order should be documented.

### Q2.5. Should I mutate a graph while an algorithm is running?

No, not if you need reproducible results. `core` protects its internal storage, but algorithm packages generally read progressively rather than snapshotting the full graph. Concurrent topology mutation can change what the algorithm sees.

Use a clone/view or run algorithms against stable topology.

---

<a id="faq-bfs-faq"></a>

## 3. BFS FAQ

### Q3.1. Why does BFS reject weighted graphs?

Because BFS computes hop distance:

```text
dist(s, v) = minimum number of edges from s to v
```

If weights represent latency, distance, cost, or risk, BFS is the wrong algorithm. Use `dijkstra` for non-negative weighted costs.

When you intentionally want hop distance over a weighted topology, use an unweighted view rather than rewriting the original graph.

### Q3.2. What is the difference between `Visited` and `Order`?

In BFS:

```text
Visited = discovered and enqueued
Order   = dequeued and processed
```

On a successful full traversal they are often close, but on cancellation or hook failure they can differ. A vertex may be discovered and queued but not yet processed.

This distinction is intentional and useful for diagnostics.

### Q3.3. Why does `PathTo` return one path, not all shortest paths?

BFS records one deterministic parent tree. `PathTo(dst)` reconstructs one shortest-hop witness from that tree. It does not enumerate all shortest paths.

If your domain needs all shortest paths, that is a different algorithmic surface and should not be inferred from `bfs.Result.Parent`.

### Q3.4. Why did BFS skip some nodes?

Common causes:

1. The graph is directed and the relation does not point outward from the current vertex.
2. `WithMaxDepth` stopped expansion at the boundary.
3. `WithFilterNeighbor` rejected the relation.
4. Traversal was canceled or a hook returned an error.
5. The target is in a different weak component.

Check `Depth`, `Visited`, `Order`, and `Skipped` according to the package contract.

### Q3.5. How should I test BFS cancellation?

Use deterministic cancellation from a hook. Avoid timeouts in tests and examples.

Good pattern:

```go
ctx, cancel := context.WithCancel(context.Background())
defer cancel()

res, err := bfs.BFS(
    g,
    "gateway",
    bfs.WithContext(ctx),
    bfs.WithOnVisit(func(id string, depth int) error {
        if id == "ledger" {
            cancel()
        }
    return nil
    }),
)

_ = res
_ = err
```

Then assert partial-result fields exactly as the BFS contract defines.

---

<a id="faq-dfs-faq"></a>

## 4. DFS FAQ

### Q4.1. Why is `dfs.Result.Order` not the order I expected?

Because returned DFS order is finish order, not discovery order.

```text
Discovery: vertex is entered.
Finish:    all reachable descendants from that vertex are completed.
Order:     appended on finish.
```

For a tree:

```text
       A
      / \
     B   C
    / \
   D   E
```

Discovery might be:

```text
A, B, D, E, C
```

Finish order is:

```text
D, E, B, C, A
```

Use an `OnVisit` hook if you need discovery order.

### Q4.2. Why does DFS clear or invalidate order on partial failure?

A partial finish order can be mathematically misleading. DFS may have entered vertices whose descendants were not fully explored. Package docs define which fields remain safe on partial results.

Do not treat partial DFS `Order` as a valid topological or post-order artifact.

### Q4.3. Does cycle detection return all cycles?

No, unless a package explicitly documents exhaustive enumeration. Cycle detection generally returns deterministic witness cycles: enough to prove cyclicity and locate a loop.

This avoids pretending that expensive exhaustive simple-cycle enumeration is a cheap default.

### Q4.4. Why does topological sort require a directed graph?

Topological order is defined over directed acyclic graphs. For an edge `u -> v`, `u` must appear before `v`. Undirected relations do not define this dependency direction.

If your graph contains undirected edges, decide whether they represent missing direction, bidirectional dependency, or a different problem.

---

<a id="faq-dijkstra-faq"></a>

## 5. Dijkstra FAQ

### Q5.1. When should I use Dijkstra?

Use `lvlath/dijkstra` when the mathematical objective is a minimum accumulated
cost from one source and every graph-edge weight is finite and non-negative.

Good domains include:

* physical route distance;
* network latency;
* monetary or energy cost;
* non-negative risk scores;
* service radius and budget limits;
* deterministic route witnesses.

Do not use Dijkstra when finite negative edge weights are part of the model.
Negative weights violate the finalization argument on which the algorithm relies.

Also do not store `NaN`, `+Inf`, or `-Inf` as `core.Graph` edge weights.
Graph-edge weights belong to the finite storage domain.

`+Inf` is used elsewhere:

* in `Result.Distances`, as known-but-unreachable;
* in `MaxDistance`, as “no cutoff”;
* in `InfEdgeThreshold`, as “no finite edge is blocked”.

Those meanings do not make `+Inf` a valid graph-edge weight.

### Q5.2. What is the difference between unknown and unreachable?

Target-domain state and path-tracking state are separate axes.

| Target state | Meaning | `DistanceTo` | `HasPathTo` |
| :--- | :--- | :--- | :--- |
| Empty target ID | Invalid query input | `ErrEmptyTargetID` | `ErrEmptyTargetID` |
| Unknown target | Absent from `Distances` | `ErrTargetNotFound` | `ErrTargetNotFound` |
| Known reachable | Finite distance | finite value, nil | true, nil |
| Known unreachable | Present with `+Inf` | `+Inf`, nil | false, nil |

`PathTo` additionally depends on witness state:

| Witness state | `PathTo` result |
| :--- | :--- |
| `Prev == nil` | `ErrPathTrackingDisabled` |
| Known target with `+Inf`, tracking enabled | `ErrNoPath` |
| Valid source-anchored predecessor chain | deterministic path |
| Broken, cyclic, or out-of-domain predecessor chain | `ErrNoPath` |

Do not collapse these cases into one generic “route failed” state.

### Q5.3. Why does Dijkstra publish `+Inf`?

`+Inf` is the canonical **result-domain** value for a vertex that is known to the
result but unreachable under the effective topology and traversal policy.

Use:

```go
cost, err := result.DistanceTo(targetID)
if err != nil {
    // Handle empty or unknown target.
}

if math.IsInf(cost, 1) {
    // The target is known but unreachable under the active policy.
}
```

This `+Inf` is created by the algorithm's result model. It is not copied from an
infinite graph-edge weight.

### Q5.4. Why did `PathTo` fail even though `DistanceTo` worked?

A distance and a path witness require different stored information.

`DistanceTo` reads only `Distances`.

`PathTo` additionally requires:

1. a non-nil `Prev` map;
2. a finite target distance;
3. a predecessor chain that reaches `SourceID`;
4. every predecessor to remain inside `Distances`;
5. no repeated predecessor vertex.

Typical outcomes:

* `ErrPathTrackingDisabled`:
  the run did not enable path tracking;
* `ErrNoPath`:
  the target is unreachable or the stored predecessor chain is invalid;
* `ErrTargetNotFound`:
  the target is not part of the result domain.

Use `WithPathTracking()` when retaining a full `Result`, or use
`ShortestPathTo(...)` when the consumer needs one path and its distance.

### Q5.5. How do wall thresholds and maximum-distance cutoffs differ?

They operate at different mathematical levels.

```text
InfEdgeThreshold:
  edge-local policy

  skip one finite edge when:
    edge.Weight >= threshold

  Typical meaning:
    degraded link, blocked road, prohibited transfer, excessive local risk

MaxDistance:
  path-global policy

  skip a candidate route when:
    accumulatedDistance > max

  Typical meaning:
    service radius, total budget, SLA boundary, search horizon
```

Both policies are inclusive at their boundary:

* `weight == InfEdgeThreshold` is blocked;
* `distance == MaxDistance` is admissible.

Neither policy mutates graph topology.

Positive infinity disables the corresponding finite restriction:

* `MaxDistance = +Inf` means no accumulated-distance cutoff;
* `InfEdgeThreshold = +Inf` means no valid finite edge is blocked.

### Q5.6. Why is equal-cost path selection stable?

The package combines three deterministic laws:

1. relations are consumed in `core.Graph.Neighbors(u)` order;
2. heap entries are ordered by `(candidateDistance, vertexID)`;
3. predecessor state changes only on strict improvement.

Therefore:

```text
candidate < current:
  update distance and predecessor

candidate == current:
  preserve the existing predecessor
```

The package returns one deterministic witness, not all equal-cost shortest paths.

Stability assumes the same graph state, source, package version, and options.
Concurrent graph mutation is outside the reproducibility contract.

### Q5.7. What does `ErrDistanceOverflow` mean?

`ErrDistanceOverflow` means that:

* the current finalized distance was finite;
* the edge weight was finite;
* but their sum exceeded the representable finite `float64` range.

Example:

```text
currentDistance = math.MaxFloat64
edgeWeight      = math.MaxFloat64
candidate       = +Inf
```

This is arithmetic overflow, not ordinary unreachability.

The package therefore returns:

```text
nil Result + ErrDistanceOverflow
```

It does not publish the overflowed route as a `+Inf` unreachable result.

A finite `MaxDistance` may safely reject an already out-of-policy candidate before
performing the overflowing addition.

### Q5.8. Can I mutate `Result.Distances` or `Result.Prev`?

Yes. Published result maps are caller-owned.

However, mutation changes the meaning of that `Result`.

Safe patterns:

* read the result without mutation;
* call `Clone()` before creating an independently mutable variant;
* keep result mutation synchronized if shared across goroutines.

`PathTo` defensively rejects:

* broken chains;
* predecessor cycles;
* predecessors absent from `Distances`.

It returns `ErrNoPath` rather than returning a partial witness or looping forever.

### Q5.9. Does `DistanceTo(...)` stop Dijkstra when the target is reached?

No.

The convenience wrapper:

```go
dijkstra.DistanceTo(graph, sourceID, targetID, options...)
```

runs the same canonical single-source Dijkstra computation and then performs an
O(1) target lookup on the completed `Result`.

It is a point-query convenience API, not a target-directed early-exit kernel.

Use it to reduce caller boilerplate, not as a different asymptotic algorithm.

---

<a id="9-mst-faq"></a>

<a id="faq-mst-faq"></a>

## 6. MST FAQ

### Q6.1. Why does MST reject my graph?

MST is defined for weighted, undirected graph connectivity. The package intentionally rejects graph models that would change the mathematical problem.

Common causes:

* nil graph input;
* graph is unweighted;
* graph is directed;
* graph has directed edge-level overrides;
* graph is empty;
* graph is disconnected in strict tree mode;
* an edge weight is `NaN`, `+Inf`, or `-Inf`;
* Prim was requested without a required root in strict mode;
* Prim root does not exist.

MST is not a shortest-path algorithm. It does not answer “how do I travel from A to B?” It answers:

> Which finite-cost acyclic backbone connects all vertices with minimum total selected edge weight?

### Q6.2. Why does MST require a weighted undirected graph?

Because MST optimizes a finite edge-cost backbone over undirected connectivity.

```text
Required:
  weighted graph policy
  undirected graph policy
  finite edge weights

Rejected:
  unweighted graph
  directed graph
  directed edge-level overrides
  NaN / +Inf / -Inf weights
```

Negative finite weights are valid for MST. Unlike Dijkstra, MST does not require non-negative weights. It only needs a finite ordering of candidate edges.

Self-loops are ignored because they cannot connect two components. Parallel edges are allowed because the lighter useful candidate may be selected.

### Q6.3. Why does strict MST fail on disconnected graphs instead of returning a forest?

Because strict MST and minimum spanning forest are different publication contracts.

```text
Strict MST:
  expects one connected component.
  selected edges = |V| - 1.
  disconnected graph => ErrDisconnected.

Explicit MSF:
  enabled with WithForest().
  computes one MST per connected component.
  selected edges = |V| - componentCount.
```

The package must not silently downgrade strict tree semantics into forest semantics. If you want a forest, request it explicitly.

This matters in production: a disconnected network is often an incident, not a successful smaller tree.

### Q6.4. Kruskal or Prim?

Use either under the shared MST contract, but choose based on how you want to reason about the graph.

```text
Kruskal:
  Think globally.
  Sort all finite candidate edges by weight.
  Add the next safe edge if it joins two different components.

  Best mental model:
    "Build the cheapest backbone from a sorted edge ledger."

Prim:
  Think from a root/frontier.
  Start at one vertex.
  Repeatedly take the cheapest edge leaving the grown tree.

  Best mental model:
    "Grow one connected service area from a chosen root."
```

Current complexity contract:

```text
Kruskal:
  O(E log E + E*α(V)) time
  O(E + V) space

Prim:
  O(E log E) time
  O(E + V) space
```

Do not document Prim as `O(E log V)` unless the implementation changes to a vertex-key decrease-key policy.

### Q6.5. What does `mst.Result` actually guarantee?

`mst.Result` is the canonical result artifact.

It tells you:

```text
Algorithm:
  Kruskal or Prim.

Mode:
  strict tree or explicit forest.

Root:
  meaningful for Prim; deterministic component root in forest contexts.

Edges:
  detached selected edge values.

TotalWeight:
  sum of selected finite edge weights.

VertexCount:
  number of vertices in the validated snapshot.

ComponentCount:
  1 for strict MST success, >1 for explicit forest.

ComponentRoots:
  deterministic public roots for components.
```

The result does not retain live `*core.Edge` pointers into the source graph. Mutating the graph after the call must not mutate the published result.

### Q6.6. Why does MST snapshot the graph?

The package snapshots vertices and edges before kernel execution so the result can publish detached selected edges and stable metadata. This protects result ownership, but it is not a transaction against concurrent graph writers.

Do not mutate the graph while snapshot construction is happening.

### Q6.7. Why are `NaN` and infinities rejected instead of treated as walls?

Because MST needs a total finite ordering of candidate edges. Infinities are not MST wall semantics in this package.

Use another package or preprocess your graph if you need wall/unreachable semantics. For MST:

```text
finite negative weight: accepted
finite zero weight:     accepted
finite positive weight: accepted
NaN:                    rejected
+Inf / -Inf:            rejected
```

---

<a id="faq-flow-faq"></a>

## 7. Flow FAQ

### Q7.1. Which max-flow algorithm should I choose?

| Algorithm | Use when | Notes |
| :--- | :--- | :--- |
| Ford-Fulkerson | Small or educational integral-capacity networks. | Simple but can be slow depending on augmenting paths. |
| Edmonds-Karp | You want a simple polynomial guarantee. | Uses BFS shortest augmenting paths. |
| Dinic | Larger or denser networks. | Builds level graphs and blocking flows; usually faster in practice. |

### Q7.2. Why did repeated flow runs give different-looking residual states?

Max-flow algorithms modify residual capacity state. If you need independent runs, rebuild or clone the input network according to the package’s documented ownership/residual behavior.

Do not reuse a mutated residual graph as if it were the original capacity graph.

### Q7.3. Are edge weights capacities or costs?

In `flow`, weights represent capacities. In `dijkstra`, weights represent costs. In MST, weights represent connection cost. The same numeric field can mean different domain quantities depending on the algorithm.

Name variables accordingly in examples:

```go
capacityGraph, _ := core.NewGraph(core.WithDirected(true), core.WithWeighted())
```

### Q7.4. What is a residual graph?

A residual graph represents what capacity remains after current flow and where flow could be canceled or rerouted.

```text
Original capacity: u -> v = 10
Current flow:      u -> v = 6
Residual forward:  u -> v = 4
Residual reverse:  v -> u = 6
```

Residual state is part of the algorithm result, not just debug output.

---

<a id="10a-match-faq"></a>

<a id="faq-match-faq"></a>

## 8. Match FAQ

### Q8.1. When should I call `match.Perfect` rather than `tsp.SolveMatrix`?

Use `match` to partition an even explicitly selected set of vertices into
**disjoint pairs**: fleet handoff assignments, redundancy pairing or radio
relay maintenance. Use `tsp` to construct a **closed cycle visiting every
vertex**. Neither result is interchangeable. The TSP Christofides adapter
uses `match` internally only after selecting odd MST degrees.

### Q8.2. Does Blossom ever run Greedy when its numerical search fails?

**No.** The selected `match.Blossom` policy either returns a verified complete
minimum-weight pairing or an `errors.Is`-classified failure. No time-budget,
graph-size or dual-failure fallback exists. `match.Greedy` is a separate,
explicitly chosen last-remaining-pivot heuristic and always publishes
`Result.Optimal=false`, even when it happens to find the optimum.

### Q8.3. Does `vertices` contain local positions or original matrix indices?

**Original matrix indices.** Do not sort the supplied list before calling
`Perfect`: the order controls the local Blossom problem and Greedy's scan and
tie policy. Every output `Pair` contains original indices, with `U<V`, and
the final pair slice is sorted by ascending U for consumers. The publication
sort never changes the numerical search order.

### Q8.4. How are empty and malformed subsets handled?

An empty selection is a valid zero-cost matching and does not read the matrix.
It is not an alias for all vertices. An odd-size subset returns
`match.ErrOddVertices` before matrix access. A nonempty even subset requires a
valid complete finite symmetric source matrix, including **unselected rows**;
duplicate or out-of-range selected indices fail validation. A failed request
publishes no half matching and no partially initialized Result.

### Q8.5. Are matching cost, TSP cost and approximation ratio equivalent?

No. `match.Result.Cost` is a checked **unrounded** sum of selected source-edge
weights. `tsp.Result.Cost` is a published **closed-tour** cost and applies its
own rounding convention. A successful exact Blossom pairing can support the
Christofides 1.5 theorem *only if the TSP input is also metric*. Greedy pairs
have no general such ratio, even if the graph is symmetric and complete.

### Q8.6. Are large finite penalties the same as prohibited assignments?

No. The package accepts finite nonnegative weights only; large penalties still
represent allowed pairs. A `+Inf` value is invalid for this complete matching
contract. The application must independently validate real-world safety,
radio range, regulatory eligibility and scheduling constraints instead of
interpreting a low matching score as an authorization.

### Q8.7. Can I reuse `match.Result` or share the matrix across goroutines?

The Result owns detached pairs and supports `IsNil` and `Clone`; changing
caller-owned `Pairs` can make them inconsistent with the already published
`Cost`. Independent solver calls may read stable shared data, but concurrent
mutation of the source matrix is unsupported. The public facade is not a
multi-pass atomic snapshot of arbitrary mutable matrix backends.

Read [`MATCH.md`](MATCH.md), [`../match/doc.go`](../graph/match/doc.go), and executable
[`../match/example_test.go`](../graph/match/example_test.go) for the exact API.

---

<a id="10-tsp-faq"></a>

<a id="faq-tsp-faq"></a>

## 9. TSP FAQ

### Q9.1. Why does TSP reject my matrix?

Final TSP kernels require a complete, finite, square distance model.

Common validation failures:

* matrix is nil;
* matrix is not square;
* `n < 2`;
* diagonal is not approximately zero;
* a finite weight is negative;
* a cell is `NaN`;
* a cell is `-Inf`;
* a `+Inf` missing edge remains after optional metric closure;
* selected algorithm requires symmetry but the matrix is asymmetric;
* `StartVertex` is out of range;
* IDs do not match matrix size.

TSP is matrix-backed in the current contract. Graph input is adapted at the facade boundary; solver kernels operate on matrix indices.

### Q9.2. Should I use `SolveMatrix` or `SolveGraph`?

Use `SolveMatrix` when your true domain is already a distance/cost matrix.

Use `SolveGraph` when your source object is a `core.Graph` and you want the package to adapt it into the matrix-solving boundary.

```text
SolveMatrix:
  canonical matrix facade.
  Best for routing matrices, metric closure output, distance tables,
  warehouse/city/inspection cost surfaces.

SolveGraph:
  graph adapter facade.
  Best when topology starts as core.Graph.
  After adaptation, solver semantics are matrix semantics.
```

Do not send `core.Graph` into internal solver thinking. TSP kernels solve over matrix coordinates.

### Q9.3. Christofides, ExactHeldKarp, BranchAndBound, TwoOptOnly, or ThreeOptOnly?

Choose by contract strength and runtime regime.

| Algorithm | Use when | Result meaning |
| :--- | :--- | :--- |
| `ExactHeldKarp` | Small guarded instances where proof of optimality matters. | Exact optimal result if accepted and completed. |
| `BranchAndBound` | Exact search with pruning, good incumbents, and optional time budget. | Exact only when completed; time limit may return incumbent + `ErrTimeLimit`. |
| `Christofides` | Symmetric complete metric TSP where an approximation certificate matters. | `1.5` ratio only with exact `BlossomMatch`. |
| `TwoOptOnly` | You have a feasible tour and want deterministic local improvement. | Heuristic local optimum via segment reversal, charging all reversed arcs for ATSP. |
| `ThreeOptOnly` | Symmetric local search where deeper neighborhood is worth more time. | Heuristic local optimum; no global certificate. |

Mental model:

```text
Need proof and n is small:
  ExactHeldKarp.

Need exact search with pruning / timeout governance:
  BranchAndBound.

Need scalable symmetric metric approximation:
  Christofides + BlossomMatch.

Need fast deterministic improvement:
  TwoOptOnly.

Need stronger local search and can pay more:
  ThreeOptOnly.
```

Do not hide exact-to-heuristic fallback. If a caller selects exactness, failure or timeout must remain visible.

### Q9.4. What is the Blossom vs Greedy matching law in Christofides?

Christofides needs a minimum-weight perfect matching over odd-degree MST vertices.

```text
BlossomMatch:
  exact MWPM.
  Supports publishing the formal 1.5 approximation ratio.

GreedyMatch:
  deterministic weaker matching.
  Useful when explicitly selected.
  Does not publish the Christofides 1.5 ratio.
```

Never describe Greedy matching as preserving the Christofides proof. It may be useful engineering policy, but it is not the same theorem.

`DefaultOptions()` selects **BlossomMatch**, not GreedyMatch. The caller must
still establish triangle inequality for a formal metric approximation bound;
selecting Blossom is not itself a test of the metric law.

### Q9.5. Why does TSP need a complete distance matrix?

A TSP tour must be able to move from every selected vertex to the next vertex in the cycle. Missing edges break that assumption.

If your source graph is sparse, first decide what missing edges mean:

```text
Missing edge means truly impossible:
  TSP should reject or fail validation.

Missing edge means indirect travel is allowed:
  apply metric closure before final solving.
```

When `RunMetricClosure` is enabled, `+Inf` can act as a missing-edge sentinel before closure. Final solver kernels must still receive a complete finite matrix.

### Q9.6. Why do approximation guarantees require metric assumptions?

Christofides’ shortcut step relies on triangle inequality. Shortcutting an Eulerian circuit is safe only because a direct edge is no more expensive than the path it replaces.

```text
Metric requirement:
  c(a,c) <= c(a,b) + c(b,c)

If this fails:
  shortcutting may increase cost unpredictably.
  the 1.5 guarantee does not apply.
```

The package should not publish an approximation ratio unless the selected algorithm and matching policy justify it.

### Q9.7. What does `tsp.Result` tell me beyond `Tour` and `Cost`?

`tsp.Result` is the result contract. Use it instead of inferring behavior from the selected options.

Important fields:

```text
Tour:
  closed vertex-index cycle.

Cost:
  stabilized directed cycle cost.

Algorithm:
  selected algorithm after option finalization.

Exact:
  whether the algorithm is exact by design.

Optimal:
  whether this specific result is certified optimal.

TimedOut:
  whether a governed time limit stopped the search.

ApproximationRatio:
  formal ratio when valid; otherwise 0.

MetricClosureApplied:
  whether +Inf closure preparation was used.

IDs:
  detached labels aligned with matrix order.
```

Low cost is not proof of optimality. Read `Optimal`.

### Q9.8. How should I handle Branch-and-Bound time limits?

Branch-and-Bound is exact only when the search completes. With a time limit, it may return a feasible incumbent together with `ErrTimeLimit`.

Correct handling:

```go
res, err := tsp.SolveMatrix(dist, ids, opts)
if errors.Is(err, tsp.ErrTimeLimit) {
    // res may contain the best incumbent found so far.
    // It is feasible, but not certified optimal.
    if res != nil && res.TimedOut && !res.Optimal {
        // Decide whether the incumbent is acceptable for your application.
    }
}
```

Do not discard the result automatically, and do not mark it optimal.

### Q9.9. What is different about ATSP local search?

In ATSP, direction matters:

$$ 
c(u,v) \ne c(v,u) 
$$

That changes the legal move cost. Symmetric 2-opt reverses a segment and only its two boundary connections contribute to the delta. **Directed 2-opt also reverses the segment**, but explicitly charges every internal reversed arc. This preserves one Hamiltonian cycle. The former two-arc directed tail swap would split one cycle into two subtours and is not the implemented method. Directed 3-opt is separately restricted and does not implement full arbitrary ATSP 3-opt.

With large finite weights, the final local-search cost is recomputed on the published tour; it must not be inferred solely from accumulated approximate `cost += delta` updates. An asymmetric tour must not be mirrored merely for visually canonical orientation.

Do not document ATSP local search as if it were the symmetric TSP move set.

### Q9.10. Why are costs rounded/stabilized?

TSP compares many candidate tours and local-search moves. Tiny floating-point drift can create meaningless observable differences.

The package stabilizes published costs so deterministic output does not depend on irrelevant last-bit noise. This does not mean invalid numeric input is tolerated: `NaN`, `-Inf`, negative finite weights, and unresolved final `+Inf` remain validation failures.

---

<a id="14-builder-and-gridgraph-tips"></a>

<a id="faq-builder-and-gridgraph-tips"></a>

## 10. Builder and gridgraph tips

### Q10.1. When should I use `builder`?

Use `builder` when you need reproducible graph shapes for:

* examples;
* tests;
* benchmarks;
* algorithm demonstrations;
* golden outputs.

Builder-generated fixtures should encode meaningful topology, not hide arbitrary setup.

### Q10.2. When should I use `gridgraph`?

Use `gridgraph` when your domain is naturally a lattice:

* grid maps;
* pathfinding demos;
* obstacle experiments;
* 4-neighbor/8-neighbor movement;
* teaching BFS/Dijkstra visually.

Do not manually wire large grids unless the example is specifically about low-level graph construction.

### Q10.3. How should random fixtures be handled?

Use fixed seeds and document the shape.

Bad:

```go
rand.Seed(time.Now().UnixNano())
```

Good:

```go
const seed = 42
```

Reproducibility is part of the benchmark/test contract.

---

<a id="6-matrix-faq"></a>

<a id="faq-matrix-faq"></a>

## 11. Matrix FAQ

### Q11.1. Why not just use `[][]float64`?

Because `[][]float64` scatters row allocations and carries no contract for shape, numeric policy, ownership, views, graph semantics, or error classification.

`matrix.Dense` uses row-major storage:

```text
offset(i, j) = i * cols + j
```

That gives predictable memory layout and lets kernels implement fast paths while preserving the safe `Matrix` interface.

### Q11.2. Why does `NewDense(0, n)` succeed?

Zero-shape matrices are valid structural results.

```text
0×0: empty matrix
0×N: no rows, N columns
N×0: N rows, no columns
```

They are useful in feature extraction, empty graph transforms, and degenerate pipeline stages. `At(0,0)` should still fail with an out-of-range error because there is no addressable cell.

### Q11.3. Why does matrix code reject `NaN` or `Inf`?

By default, dirty floats are rejected because they poison downstream algebra and statistics. `+Inf` is allowed only under explicit distance/absence policy, such as metric closure or allow-inf distance modes.

For telemetry or external data, sanitize first:

```go
clean, err := matrix.ReplaceInfNaN(raw, 0)
if err != nil {
return err
}
clean, err = matrix.Clip(clean, 0, 100)
if err != nil {
return err
}
```

### Q11.4. Why did my zero-weight edge disappear?

Classic adjacency often uses `0` as “no edge.” That conflicts with real zero-weight edges.

If a finite zero is a real edge, use a matrix policy that preserves zero weights. In zero-preserving weighted adjacency, absence is represented by `+Inf`.

```go
opts, err := matrix.NewMatrixOptions(
matrix.WithDirected(),
matrix.WithWeighted(),
matrix.WithPreserveZeroWeights(),
)
```

### Q11.5. What is the difference between adjacency and incidence?

```text
Adjacency: V × V
  cell means relation from vertex i to vertex j.
  Good for dense lookup, degree-like row scans, matrix algebra.

Incidence: V × E
  column means one edge identity.
  Good when edge identity, signs, loops, or structural edge participation matter.
```

Do not use dense adjacency as an edge ledger when parallel-edge identity matters.

### Q11.6. Why can’t I export metric closure back to a graph?

Metric closure is not original topology. It stores shortest-path distances.

```text
Original edge A -> C may not exist.
Metric closure D[A,C] may be finite through A -> B -> C.
```

Exporting that as an edge would invent topology. Refusal is correct.

### Q11.7. When should I use `View` vs `Induced`?

Use `View` when you intentionally want shared storage:

```text
View.Set writes into the base Dense.
```

Use `Induced` when the submatrix needs independent lifetime or safe mutation.

`View` now satisfies the `Matrix` interface through `Clone()`: the **view itself** still aliases its parent for `At`/`Set`; `Clone()` publishes a detached owning matrix containing only the selected window. Never infer that simply assigning a View to `matrix.Matrix` snapshots its source.

### Q11.8. Why does covariance require at least two rows, even with no features?

`Covariance` and `Correlation` are **sample** statistics with denominator `rows-1`. Their canonical validation rejects every `rows<2` matrix with `ErrDimensionMismatch`, including `1×0` and `0×0`. A `2×0` (or taller, zero-column) input produces an owning `0×0` result and empty means/deviation slices. This fixes validation precedence before the zero-feature fast path; it does not change the `NewDense` zero-shape law.

### Q11.9. Why does `Covariance([1e308,1e308])` not overflow?

A raw floating sum overflows **before** division, even though the mean `1e308` and variance zero are representable. `matrix.Covariance` uses scaled, compensated centering. Likewise, `[-1e154,0,1e154]` has finite sample variance near `1e308`, although the Gram sum before dividing by `n-1` could overflow. **Only a truly unrepresentable final output is an `ErrOverflow`**, never a successful `+Inf` covariance.

The implementation keeps one upper-triangle accumulator and writes its value into both symmetric positions, preserving bit-identical symmetry. Exceptional cross-moment cancellation is recovered from the original exact binary64 inputs using a `math/big` path. There is no universal correctly-rounded guarantee for every finite input, so numerical oracles remain important.

### Q11.10. Can `Correlation` succeed when `Covariance` fails?

Yes. Correlation is dimensionless and is computed from **normalized centered moments**, not by dividing a materialized covariance matrix. Two perfectly anticorrelated channels of magnitude `1e200` have Pearson coefficient `-1`, even if the covariance exceeds finite binary64. Their standard deviations may still be representable. For a constant feature, the entire correlation row and column-including the diagonal-is exactly zero; for nonconstant features the diagonal is one.

### Q11.11. Does `CenterColumns` always return a detached matrix?

For an input containing addressable elements, yes: it publishes a new owning Dense and detached means. For valid zero-element shapes, the historical no-op policy returns the **original Matrix instance**; only the means slice is fresh. The same aliasing exception applies to `NormalizeRowsL2`. Do not mutate the return as though it were independent when `Rows()==0 || Cols()==0`.

The centered cells may use more accurate internal mean information than the rounded public means. Recomputing `x - means[j]` in your application can lose an ULP-scale deviation.

### Q11.12. How do `ErrNaNInf` and `ErrOverflow` differ?

`ErrNaNInf` means a finite-only operation received invalid **input data**. `ErrOverflow` means the required arithmetic result or diagnostic could not be published as finite binary64. Neither means "missing edge" or "unreachable graph vertex". The `NormalizeRowsL2` error for a truly overflowing norm matches `ErrOverflow` and, for compatibility, the historical `ErrNaNInf` classification under `errors.Is`; do not apply that joined classification to unrelated operations.

### Q11.13. Which solver should I use: LU, QR or Cholesky?

| Input problem | API | Refusal instead of fallback |
| :--- | :--- | :--- |
| Square, full-rank linear system | `FactorLU` → `Solve` | `ErrRankDeficient` (exact singular LU also matches `ErrSingular`) |
| Tall, full-column-rank least squares | `FactorQR` → `Solve` or `SolveLeastSquares` | `ErrBadShape` for wide; `ErrRankDeficient` for deficient |
| Symmetric positive-definite system | `FactorCholesky` → `Solve` | `ErrAsymmetry` vs `ErrNotPositiveDefinite` |

`LUDecompose` is historical **unpivoted** LU; a zero first pivot may reject a solvable square matrix. Historical `QRDecompose` returns a square-only `A≈QᵀR` convention. Neither should be mistaken for the new reusable factor structs. New QR stores compact Householder reflectors, chooses stable original-column pivots and **does not** form normal equations or a full `Q` in `Solve`.

### Q11.14. How do I interpret `FactorOptions`?

`RankTolerance==0` chooses relative `2^-52*max(rows,cols)`; a positive finite value sets the relative pivoted-diagonal cutoff. Exact equality with the threshold counts as deficiency. `ConditionLimit==0` disables *hard rejection*, not condition measurement; a positive finite value must be at least one. Only an estimate **strictly larger** than the limit triggers `ErrIllConditioned`.

These are numerical policies, not a way to make duplicate predictors independent. Never weaken rank tolerance until a singular model merely happens to return coefficients.

### Q11.15. What does `ConditionEstimate` measure?

For LU and Cholesky it measures `kappa_1(A)` of the accepted system; for QR it measures `kappa_1(R)` of the triangular factor. It computes matrix 1-norms and solves each unit basis RHS to estimate the inverse 1-norm, with **O(n³)** additional work. It is not a diagonal ratio, an exact algebraic certificate, or `kappa_2`.

`ResidualNorms[k]` is the original-coordinate Euclidean norm of `A*x_k-b_k`, computed using an exact binary-input accumulation and a high-precision final square root. For Cholesky with accepted asymmetry it uses the **accepted symmetric midpoint** rather than the raw matrix. A small residual alone does not certify small coefficient error when the system is ill-conditioned.

### Q11.16. Can I share a factor between goroutines?

Yes, a successfully constructed `LUFactor`, `QRFactor`, or `CholeskyFactor` retains private immutable factor data. Each `Solve` invocation owns its workspace and output, so concurrent solves are safe **when RHS inputs are stable throughout each call**. You must not mutate input `Dense` buffers or overlapping `View`s during reads. An immutable factor does not turn `Dense.Set` into a goroutine-safe operation.

Cancellation is cooperative: pass a non-nil context, and on cancellation expect no partial `SolveResult`. A nil context is `ErrInvalidOption`.

### Q11.17. Why does QR use more time or memory than I expected?

The QR constructor recomputes the trailing norms on each pivot; it is *not* a literal LAPACK `DGEQP3` norm-downdate implementation. It also computes `ConditionEstimate` by basis solves (`O(n³)`) before publishing the factor. `Solve` computes high-precision original-coordinate residuals, adding multi-precision work on top of the triangular solves. Benchmark factor construction and repeated solutions **separately**; consider factor reuse rather than recomputing the same calibration model.

### Q11.18. Does a failed Cholesky imply a symmetric matrix is unusable?

Not necessarily. First distinguish `ErrAsymmetry` (the pairwise symmetry contract failed) from `ErrNotPositiveDefinite` (a nonpositive Cholesky pivot). Tolerances `absTol, relTol` only permit *small asymmetry*, not a shift of negative eigenvalues. If the physical matrix is indefinite, changing to a different solver is an explicit modeling decision; do not silently add diagonal jitter or hide the failure.

For mathematics, zero-shape tables, pseudocode, and real calibration examples, read [`MATRICES.md`](MATRICES.md#1011-reusable-factorizations-different-problems-different-contracts).

### Q11.19. Does `matrix` implement SVD now, or is it still a future capability?

Yes. `matrix.SVD(ctx,A,SVDOptions{})` is a direct **economy SVD** using cyclic
one-sided Jacobi rotations, with `SVDDefault`, `SVDWithTolerance` and
`SVDWithMaxIterations` as thin facades. It is separate from the reusable
LU/QR/Cholesky solve API. `FactorQR` does **not** fall back to SVD on a wide
or rank-deficient system, and `SVD` does not itself solve `A*x=b`.
See the [complete SVD chapter](MATRICES.md#1016-rectangular-economy-svd-direct-singular-mode-analysis).

### Q11.20. What does *economy* mean for a tall or wide matrix?

For `A[m,n]`, `k=min(m,n)`, with `U[m,k]`, `SingularValues[k]`, and `VT[k,n]`.
The working orientation is tall: wide matrices use the SVD of `A^T` and
exchange the roles of its left/right factors. For a `5 x 18` matrix, expect
`U[5,5]` and `VT[5,18]`, **not** `VT[18,18]`. Working and output storage is
`O((m+n)*k)` and nominal time is `O((sweeps+1)*max(m,n)*k^2)`;
expensive convergence and completion work is not free just because a matrix is wide.

### Q11.21. Is numerical `Rank` the number of published nonzero singular values?

Not necessarily. It is a **relative numerical rank**: the count of modes with
`s[i]/s[0] > max(m,n)*2^-52` (`Rank=0` if `s[0]==0`). Small nonzero singular
values and their vectors remain in the *full economy* result, even below the
cutoff. A caller-defined rank-`r` compression explicitly chooses the first
`r` modes; it does not mutate `Rank` or retroactively zero unused values.
For `diag(1,1e-12)`, both modes are retained. Do not infer exact algebraic
rank or predictive importance solely from this threshold.

### Q11.22. Which SVD options control convergence? Can I set zero sweeps?

`MaxIterations=0` means the **default of 100 complete sweeps**, not an
explicit zero-work mode. `Tolerance=0` means `8*2^-52`; positive tolerance
must be finite and strictly less than 1. Negative sweeps, NaN/infinite or
out-of-range tolerance return `ErrInvalidOption`. Tolerance measures normalized
cross-column correlation, **not** singular-value truncation or an absolute
Frobenius residual bound. Already orthogonal matrices can succeed after
**zero completed sweeps** even with a positive configured budget.

### Q11.23. Why does `ErrNotConverged` sometimes return a result and sometimes nil?

On exhaustion of a **completed full-sweep budget**, the algorithm returns a
finite *diagnostic* `SVDResult` with `Converged=false` alongside
`ErrNotConverged`. Its left factors may remain nonorthogonal: **do not** use it
for PCA, inverse problems, compression decisions, or rank certification.
An unresolved orthonormal-basis completion can also report `ErrNotConverged`,
but returns **nil**. Cancellation returns nil with `ctx.Err()`; invalid data
and true output overflow return nil with their own sentinel. First branch on
`err`, then inspect diagnostic metadata only when explicitly supported.
`result.IsNil()` only checks whether the pointer is nil, not convergence.

```go
result, err := matrix.SVDDefault(ctx, observations)
if errors.Is(err, matrix.ErrNotConverged) {
    // A non-nil result is diagnostic only; never consume its U/VT as a model.
    return err
}
if err != nil {
    return err
}
_ = result.Rank // Safe to use only after the successful error check.
```

The snippet assumes an existing `ctx context.Context`, finite `observations
matrix.Matrix`, and imports `errors` and `github.com/lvlath/go/numeric/matrix`.

### Q11.24. Why not compute singular values through `EigenSym(A^T*A)`?

Forming normal equations squares the effective conditioning and can erase
small directions before the eigensolver sees them. `matrix.SVD` rotates
columns of `A` (or `A^T` when wide) directly; it never constructs the Gram
matrix. This restriction applies to **SVD and least-squares solvers**; it does
not mean `matrix.Covariance` must stop computing sample covariance when
covariance itself is the requested statistical result.

### Q11.25. How do extreme magnitudes affect singular values?

The working representation stores independent binary exponents per column.
This avoids global-scale underflow for independent modes such as
`diag(1e308,1e-300)` and permits representable subnormals. It does **not**
guarantee convergence for every finite input: extreme coupled columns may
require a right singular-vector coefficient smaller than the smallest
representable `float64`, and some exactly low-rank inputs can stagnate due
to roundoff. An unrepresentable *output* singular value is `ErrOverflow`; a
stalled correlation reduction is `ErrNotConverged`. Neither is a successful
zero mode or a justified reason to loosen tolerance silently.

### Q11.26. Can I compare individual `U` columns between repeated runs or libraries?

The canonical sign convention chooses the first maximum-absolute row in each
`U` column and flips the corresponding `VT` row. It removes a sign ambiguity,
not the arbitrary orientation of a **repeated singular subspace**. For equal
or clustered singular values, compare singular values, scaled reconstruction
and the orthogonal projector of a *complete* retained degenerate subspace.
Also check `U^T*U ~= I` and `VT*VT^T ~= I`; no arbitrary literal vector
comparison is a mathematical oracle in this setting.

### Q11.27. Is `SVD` a drop-in replacement for `pca.ThinSVD`?

No. `matrix.SVD` is implemented, but the current `pca` package still rejects
`pca.ThinSVD` with `ErrUnsupportedSolver`; it uses the `CovarianceEigen`
path unless a future explicit integration changes the PCA contract. In
particular, `SVD` does not learn and retain PCA's fitted training center or
apply it to holdout observations. If you need to center a training matrix
before standalone SVD, consume the **actual centered output** from
`CenterColumns`; reconstructing it from rounded published means can lose
sub-ULP differences. Do not relabel uncentered singular energy as PCA's
explained variance.

### Q11.28. Is SVD thread-safe, and where are the realistic examples?

Concurrent read-only `SVD` calls are independent: the API snapshots inputs and
uses per-call workspaces. Concurrent mutation of a `Dense` or its `View`
during a read is unsupported. A successful result owns its `U`, `VT` and
singular values; callers may mutate it without changing another result.
The five executable scenarios live in `matrix/example_test.go`: turbine
telemetry, multi-asset return compression, RF calibration, warehouse demand,
and wide-range metrology. The scenarios use deterministic synthetic data,
not live market or plant feeds.
Use `go test ./matrix -run 'ExampleSVD_' -count=1` and the independent SVD
fixtures before relying on a deployment-specific accuracy threshold.

---

<a id="faq-stats-faq"></a>

## 12. Stats FAQ

### Q12.1. When should I use `stats` instead of statistics already present in `matrix`?

Use `stats` for **stable scalar streaming moments**, **mergeable partitions**, and **a fitted standardizer reused on heldout data**. `matrix` remains responsible for dense storage, graph adapters, covariance/correlation and its own documented algebraic transformations. A matrix normalization routine that computes parameters on its current input is not necessarily an immutable train-only preprocessing model.

```text
Need an ordered scalar batch mean/variance?    -> stats.Summarize
Need ongoing or partitioned scalar reduction?  -> stats.Moments
Need frozen per-column training scaling?       -> stats.FitStandardizer
Need covariance or matrix algebra?             -> matrix
Need timestamp cadence / Valid masks?          -> series
Need fractional length reduction, not warping? -> paa
Need timing alignment, not scaling?            -> dtw
```

The packages complement one another. `stats` imports `matrix` and the `core.Nilable` contract; `matrix` does not import `stats`.

### Q12.2. Why not compute variance as `mean(x*x) - mean(x)*mean(x)`?

That identity is exact in real arithmetic but numerically unstable for high-offset, low-spread data. The two terms can become equal after binary64 rounding, and their difference becomes zero even when the true variance is positive.

`stats` uses Welford updates and Chan merges, both based on centered residuals. The `M2` state has a compensated significand and independent exponent, so large intermediate squares do not require a `float64` representation. The final mean is calculated separately from an exact binary-input sum; **variance remains an approximate floating-point quantity**.

For `[1e12+1, 1e12+2, 1e12+3]`, sample variance (`ddof=1`) is 1. See [the Welford/Chan derivations](STATS.md#4-mathematics-welford-and-chan).

### Q12.3. Can `Summary` succeed when the internal `M2` is larger than `math.MaxFloat64`?

Yes. With `[-1e154,0,1e154]`, the unnormalized `M2` is around `2e308`, but after dividing by `3-1` the sample variance is around `1e308`, which is representable. `Summary` keeps the moment scaled until the division.

**Do not confuse avoidable intermediate overflow with final overflow.** If the requested published variance itself cannot be represented as finite binary64, `ErrOverflow` is the correct result. `Update`/`Merge` are not required to reject an intermediate scaled `M2` just because a plain float64 representation would overflow.

### Q12.4. Is the mean exact? Is the variance exact?

The mean is rounded once from the exact sum of the original finite binary64 observations, divided by their exact count. This is stronger than simply compensating an ordinary `float64` sum. For `[1e154,1,-1e154]`, the correct mean rounds from `1/3` instead of disappearing to zero.

Variance uses compensated scaled Welford/Chan arithmetic. It is *not* an arbitrary-precision rational central moment; output error depends on the input magnitudes and update/merge grouping. Independent `big.Rat`-based test oracles help establish practical accuracy on adversarial inputs, but they do not constitute a universal error theorem.

### Q12.5. How should I choose between `ddof=0` and `ddof=1`?

`ddof=0` divides the unnormalized central moment by `n` (population variance). `ddof=1` divides by `n-1` (sample variance) and requires at least two samples. The package does not infer which statistical interpretation fits your domain.

Call `stats.SummarizePopulation(values)` for the first convention or
`stats.SummarizeSample(values)` for the second. Both wrappers select the
corresponding fixed `ddof` and delegate to the same Welford kernel.

`Summary` rejects a count no larger than `ddof` with `ErrInsufficientSamples`. An unsupported `ddof` produces `ErrInvalidOption` before even inspecting a nil slice or nil receiver.

### Q12.6. Are `Moments.Update` and `Moments.Merge` safe to call concurrently?

Not on the same accumulator. They are **transactional on a returned error**, not synchronized mutators. Use one `Moments` per goroutine, finish all updates, then merge in a fixed order after the workers stop. Do not mutate the source during `Merge`.

An empty source is a no-op. Merging into an empty destination copies the source's complete state by value. `m.Merge(m)` is rejected with `ErrInvalidOption`, even for an empty receiver. Count overflow is checked before the merge and leaves both states unchanged.

### Q12.7. Can changing the order of partitions change the answer?

For the *exact binary sum* used by the final mean, partition grouping does not lose the original input bits. But the compensated floating-point `M2` is not bitwise associative; different update or merge trees can produce slightly different variance approximations.

Keep partition contents, in-partition order, and merge-tree order deterministic if you need reproducible results. Do not force bit-for-bit variance equality between independent groupings unless the specific dataset warrants it.

### Q12.8. Why does `FitStandardizer` reject a constant column by default?

`ScaleOptions{}` means `DDOF=0` and `ConstantPolicy=RejectConstant`. A zero internal `M2` yields `ErrZeroVariance`; division by a fitted scale of zero is undefined.

If retaining the feature is intentional, use `stats.UnitScaleConstant`. The fit then preserves its training mean, assigns scale exactly one, and marks `Constant[j]=true`. For training `[5,5,5]` and heldout `[7]`, the standardized value is **2**, not forced zero. An epsilon such as `1e-5` is *not* used to declare features constant.

### Q12.9. Why can `Summary.Variance` be zero while a training feature is not constant?

A positive but very small variance can underflow when it is converted to the public `float64` field. The fitter does **not** classify a feature by that rounded field. Instead it checks its scaled internal `M2` for zero and computes the standard deviation in the scaled domain.

This matters twice: a tiny positive variance should not be relabeled constant, and a variance greater than `MaxFloat64` can still have a finite square root that is a valid fitted scale. Do not compute fitting parameters by first calling `Summary()` and then taking `math.Sqrt` of the public variance.

### Q12.10. Can I reuse a `Standardizer` on test data or across goroutines?

Yes: that is the intended inference model. Fit only on training rows, persist your application-level feature order and split provenance, and call `fit.Model.Transform(heldout)` without refitting.

The model's private means/scales are immutable after successful fit. Separate concurrent `Transform` or `InverseTransform` calls use independent output matrices. **Input matrices must remain unchanged during each call**: inference scans each input twice and is not a snapshot transaction.

### Q12.11. What happens if the training and inference dimensions differ?

Fit requires at least one row and one column; `rows <= DDOF` is `ErrInsufficientSamples` after input finite checks. For inference the **column count must equal the fitted feature count** or `ErrShape` is returned. A `0×d` inference batch is legal when `d` matches training and returns a detached `0×d` dense matrix; a `0×d` *training* input yields `ErrEmptyInput`.

The interface may carry a typed-nil matrix pointer. `stats` uses `matrix.ValidateNotNil`, relying on the `core.Nilable` convention for supported types. Custom pointer-backed Matrix types should provide `IsNil()`; reflection is not needed.

### Q12.12. Why use `math.FMA` in `InverseTransform`?

The intended inverse is `z*scale + trainingMean`. A separate product `z*scale` may overflow even when the final sum would be finite after cancellation with the mean. `math.FMA` performs the combined operation with one final rounding and can preserve that finite result.

This is not a guarantee that every `InverseTransform(Transform(x))` is bit-identical to `x`. Fitted parameters and forward transformations are still rounded. True unrepresentable output values correctly produce `ErrOverflow`.

### Q12.13. Which error wins if options, input data, and sample count are all wrong?

Precedence is operation-specific. `Summarize` checks `ddof`, nil, and empty slice before scanning observations; data are scanned before `Summary` detects insufficient count. `FitStandardizer` checks options, matrix presence/shape, and empty extent before reading all training cells; finite checks precede sample-count sufficiency. A first encountered `Matrix.At` error can precede a nonfinite cell at a later coordinate.

`Transform` and `InverseTransform` validate the model, input presence, and feature count, then check all input cells before computing output. On any error, no partial matrix is returned. Always branch with `errors.Is`; matrix-origin errors are preserved through wrapping. Consult the [complete precedence table](STATS.md#8-validation-order-and-sentinel-error-law).

### Q12.14. Can I pass `series.TransformResult.Values` directly into `stats.Summarize`?

Only if **every position you pass is a valid observation** under your chosen causal and timestamp policy. `series` deliberately stores zero placeholders in invalid warmup positions, with `Valid[i] == false`; a computed zero with `Valid[i] == true` is different. `stats` accepts finite numeric values and does not inspect `Valid` or timestamp gaps.

Filter or segment the data explicitly. The same applies to `series.WindowRanges`: they are sample-index partitions, not a promise that a timestamp gap was repaired. See the [complete mask-aware usage scenario](STATS.md#12-complete-runnable-go-scenarios).

### Q12.15. What do the `IsNil()` methods check?

`(*stats.Summary).IsNil`, `(*stats.ScaleFitResult).IsNil`, and `(*stats.Standardizer).IsNil` implement `core.Nilable` by checking whether the receiver pointer itself is nil. They do **not** validate sample count, fitted state, or contents. A non-nil `&stats.Standardizer{}` is still unfitted; calling `Transform` on it returns `ErrNilInput`.

### Q12.16. How should I test and benchmark the numeric contract?

Use independent rational oracles on the exact original binary64 input values for large offsets, cancellation, subnormals, and true final overflow. Test `Update` and `Merge` error atomicity, `MaxUint64` count overflow, constant holdout deviations, input/result aliasing, 0-row inference, and concurrent inference on one model. Keep all tests in `package stats_test` and use `errors.Is`, not string parsing.

Benchmark `Update`, `Merge`, `FitStandardizer`, and `Transform` as **separate** regimes; preparation belongs outside `b.N`. Include realistic feature dimensions and report toolchain, CPU, allocations, and actual workload shape. `Update`'s hot loop may avoid heap allocation, while final mean materialization and owning matrix outputs legitimately allocate.

For derivations, runnable examples, data-flow diagrams, and file boundaries, read [`STATS.md`](STATS.md), [`stats/doc.go`](../numeric/stats/doc.go), and [`stats/example_test.go`](../numeric/stats/example_test.go).

<a id="information-faq"></a>

### Q12.17. When should I choose information rather than stats or CUSUM?

Use `information.JensenShannon` for two aligned discrete count distributions under one dictionary; `stats` for scalar moments or fitted scaling; `cusum` for chronological mean-shift evidence relative to a frozen baseline. Different window masses are legal. JS is measured in nats, is symmetric, and does not supply a p-value, a signed shift, or a detection timestamp.

### Q12.18. Why do proportional counts give exactly zero but a rare change can remain positive?

Both sides have independently positive exact totals <= `information.MaxTotal` (2^53). The kernel compares exact two-word `a_i*B` and `b_i*A` before conversion, then uses the wide absolute difference and sum. A unit difference must not be erased by subtracting rounded probabilities. One-sided zero masses are legal; an all-zero side is `ErrEmptyMass` after both exact scans. No `log(0)`, smoothing, clipping or entropy subtraction is used in the production path.

### Q12.19. How do I inspect a maximum or classify a failed comparison?

`JSResult.IsNil()` is only a nil-pointer test. `Contribution(i)` returns `(+0,false)` for absent bins. `MaxContribution()` returns `(-1,+0,false)` for an absent recorded coordinate; a successful all-zero trace returns `(0,+0,true)`. It does not recompute a maximum after caller mutation. `JensenShannonNats` returns a scalar zero on error, which is not a measurement. Check `errors.Is`: nil context, cancellation, shape, budget, exact left/right counts, empty masses, then numeric failure. Canonical errors publish no result. The explicit bin limit is not a physical memory guarantee.

### Q12.20. Can I compare reordered bins or learn new bin edges on the current window?

Only compare a common frozen schema, units and bin identity. A one-sided permutation cannot be detected by counts. A simultaneous permutation preserves mapped contributions but can move the first maximum and alter the last rounding bits of the total. Common category merging cannot increase exact JS; it can also hide an actionable shift. A symmetric contribution is not a signed change; use original counts and independently normalized shares.

### Q12.21. Can JS trigger retraining when it crosses a fixed constant?

Not by itself. Use `asof` and explicit caller masks to count all scheduled availability statuses separately from features on common-ready slot classes. Use `forecastscore` on matured common outcomes (including zero forecasts) and chronological `cusum` with its original gap mask. Compare false alarms, missed changes and delay against a simple refusal-rate baseline on independent holdout periods. A threshold selected on calibration data cannot be validated on that same sample. Missing provenance or inadequate occupancy permits descriptive reporting only.

See [INFORMATION.md](INFORMATION.md), [five executable examples](../numeric/information/example_test.go), [tutorial](TUTORIAL.md#information-foundations) and the [shift monitor](../examples/shift_monitor.go) for the implemented contract and numerical evidence.

---

<a id="11-series-faq"></a>

<a id="faq-series-faq"></a>

## 13. Series FAQ

### Q13.1. Does `series.Validate` infer cadence from timestamps?

No. `GridOptions{}` or `GridOptions{CadenceNS: 0}` validates strict order
and representable positive timestamp differences only. It deliberately does
**not** derive a frequency, reconstruct a calendar, or report missing slots.

For positive `CadenceNS = c`, every adjacent interval `d` must satisfy
`d > 0`, `d <= math.MaxInt64`, and `d % c == 0`. `AllowGaps` changes only
what happens to **whole** missing slots; it cannot permit a nonmultiple.

```text
[0, 10, 20], cadence 0  -> order-only success
[0, 10, 20], cadence 10 -> exact-grid success
[0, 10, 30], cadence 10 -> one gap if AllowGaps=true
[0, 10, 25], cadence 10 -> ErrGap even if AllowGaps=true
```

### Q13.2. Does a reported `Gap` insert a missing observation?

No. `Gap{AfterIndex: i, MissingCount: m}` reports `m` absent lattice
slots between supplied observations `i` and `i+1`. The returned
`ValidationResult.Samples` counts **only supplied pairs**, and the original
`[]float64` remains unchanged. `ValidationResult.Gaps` is a detached,
non-nil slice on success, even when empty.

If a model requires uninterrupted sampling, use `AllowGaps: false` or handle
reported gaps explicitly before calling it. Calling `Lag` or `SimpleReturns`
on the original array uses adjacent **supplied indices**, including pairs
separated by a timestamp gap.

### Q13.3. Why is a returned zero insufficient to tell whether a result exists?

All transforms preserve input length. Positions lacking history contain
`Values[i] == 0` and `Valid[i] == false`; valid computations can also
legitimately produce zero. These cases are different:

```text
values = [2, 2, 4]
Difference(values, 1)
  Values = [0, 0, 2]
  Valid  = [false, true, true]
              ^
         valid zero difference
```

Keep the two result slices together. A mask is not a NaN fill, a timestamp
gap report, or a reason to mutate observations. Both slices are detached
from caller input.

### Q13.4. How do the domains of simple and log returns differ?

`SimpleReturns` computes the adjacent relative change
`x[i]/x[i-1] - 1`, requiring only **used previous denominators** to be
nonzero. Negative finite values are allowed mathematically; a zero in the
last position is permitted because no successor uses it as a denominator.
A singleton zero is also accepted and produces one invalid warmup cell.

`LogReturns` computes `ln(x[i]) - ln(x[i-1])` and requires **all** input
values to be strictly positive, even for a singleton. It therefore rejects
zero, negative zero, and negative observations with `ErrDomain`.
Both operations reject NaN and infinity with `ErrNonFinite` before domain
checks and return nil results on errors.

### Q13.5. Why does `LogReturns` not compute `math.Log(curr/prev)`?

The intermediate ratio can overflow or underflow when both operands are
valid, finite, strictly positive `float64` values. For `prev=1e-300` and
`curr=1e300`, the ratio overflows but the correct log difference is finite.

`LogReturns` uses the difference of logarithms for distant positive pairs,
and a stable `math.Log1p` relative-change path for nearby values. The latter
also avoids losing a very small nonzero change when two separately rounded
logarithms would be equal. This improves numerical behavior without claiming
exact real-number arithmetic or introducing an epsilon validity threshold.

### Q13.6. What errors should I expect, and which one takes precedence?

`series` owns `ErrInvalidOption`, `ErrNilInput`, `ErrEmptyInput`,
`ErrShape`, `ErrNonFinite`, `ErrOrder`, `ErrGap`, `ErrDomain`, and
`ErrOverflow`. Classify through `errors.Is`.

`Validate` checks options first, then nil inputs, mismatched lengths,
equally empty inputs, and **all** nonfinite observations before walking
consecutive timestamps. Timestamp pairs are then checked in index order:
strict order, signed delta representability, exact cadence, and gap policy.

For `Lag`/`Difference`, lag validation precedes nil/empty/finite checks.
`SimpleReturns` checks all denominators before computing any pair;
`LogReturns` checks the entire positive domain first. Hence a domain error
takes precedence over an arithmetic overflow elsewhere in that call.
There is no error-producing partial result or silent fallback.

### Q13.7. What does `ErrOverflow` mean when all inputs are finite?

It can describe an unrepresentable **result** rather than invalid input:

* Signed timestamps `math.MinInt64 -> 0` are ordered, but their difference
  exceeds `math.MaxInt64` nanoseconds.
* A finite difference such as `math.MaxFloat64 - (-math.MaxFloat64)`
  overflows float64.
* Extreme simple returns can overflow division from a small nonzero base.
* `WindowRanges` can count a mathematically valid number of windows whose
  required `[]Range` byte size is not representable as a Go `int`.

This does not mean `series` guarantees that all representable allocations
will succeed under an operating-system memory limit. It checks arithmetic,
not available RAM.

### Q13.8. Are these operations causal and safe to call concurrently?

Each transform at index `i` reads only elements at indices at most `i`,
so appending future observations cannot change a successful output prefix
**when both original and extended calls succeed**. For example, appending
after a final zero can make a subsequent `SimpleReturns` fail because that
zero becomes a denominator; the package then publishes no partial result.

Independent calls can use the same input concurrently **if the caller never
mutates it during those calls**. Returned gap, values, mask, and range
slices are caller-owned, detached memory. Concurrent writes to the same
result must be externally synchronized. There is no mutable streaming
accumulator or implicit snapshot isolation.

### Q13.9. Are `WindowRanges` outputs durations or sample positions?

Sample positions only. `WindowRanges(8,3,2)` yields `[0,3)`, `[2,5)`,
`[4,7)`, all complete and half-open; there is no trailing partial range.
`WindowRanges(0,3,1)` returns a **non-nil empty** slice. Stride larger
than width is valid and emits separated windows. To interpret indices in
clock time, the application must separately inspect or validate timestamps.

### Q13.10. Can I pipe the output directly into DTW, statistics, or a model?

Only after checking domain requirements of the downstream consumer.
`series` has no dependency on `dtw` or `matrix` and does not build a model.
If a transform has warmup cells, a downstream algorithm must not consume
those zero placeholders as genuine data. Likewise, a grid validated with
`AllowGaps: true` is not automatically a uniformly sampled sequence.

For the full proofs, numeric examples, error tables, and tested workflows,
read [`SERIES.md`](SERIES.md), [`series/doc.go`](../timeseries/series/doc.go), and
[`series/example_test.go`](../timeseries/series/example_test.go).

<a id="faq-asof-decision-clock"></a>

### Q13.11. When should I use ASOF instead of series or DTW?

Use [asof](ASOF.md) when the information set is governed by delivery times and
revisions. It selects one original observation per decision when eligible
evidence exists. Series validates or transforms already ordered values; DTW
compares sequences under a warping cost. Neither replaces the availability
filter. A single ASOF call is one source/session; normalize clocks and establish
source/revision identity in the caller.

### Q13.12. Why did a late correction lose, or an invalid revision block my price?

Delivery order is (AvailableNS, EventNS, Revision). The winner maximizes
(EventNS, Revision, AvailableNS) among eligible rows. A late older event loses
even if its revision number is large. A higher invalid revision of the winning
event wins and is classified Invalid, even when stale. Do not prefilter invalid
rows or fall back to prior values. Identical event/revision retransmissions must
have identical validity and payload; the adapter is responsible for that law.

### Q13.13. Why is a freshly received row Stale? Can I disable freshness?

Age is DecisionNS minus EventNS, never minus AvailableNS. A valid winner at
exactly MaxAgeNS is Ready. MaxAgeNS=0 requires event, availability and decision
times to coincide for Ready; MaxInt64 admits every representable age but still
cannot make invalid or missing evidence usable. Use JoinExact for the zero-age
policy and retain explicit positive count limits.

### Q13.14. What is the difference between IsNil, At, and Ready?

IsNil tests pointer absence, including typed nil inside core.Nilable. An
allocated zero value and a successful empty result are not nil. At returns a
copy and true for any existing query position, including Missing. Only
Status==Ready admits payload access. Consumed counts all eligible deliveries
at the last cutoff, not just ready rows or the full validated input length.

### Q13.15. Can I skip future rows, sort the input, or call JoinAt for every decision?

No. Join validates the complete input, including future suffixes and empty
queries. Invalid order produces ErrOrder, not a sorted copy. For one cutoff
JoinAt delegates to the canonical call; for many chronological decisions use
Join once to retain O(n+q) time rather than O(nq) repeated admission.
All facades return nil on errors or observed cancellation and preserve
errors.Is identities, including a distinct context cause. See [ASOF](ASOF.md)
for exact precedence, memory bounds and an independent scan oracle.

### Q13.16. How do I compose readiness with returns and future labels?

Retain original scheduled coordinates and the payload identity for each
witness. Compute returns only on contiguous ready runs; never bridge a
Missing, Invalid or Stale cell. A valid zero still needs domain admission before
a division or logarithm. The latest required input and transformation
availability determines feature release time. Label maturity is a distinct
evaluation gate; ASOF alone does not establish it. See the [decision-clock
scenario](../examples/decision_clock.go) and [tutorial](TUTORIAL.md#tutorial-asof-decision-clock).

---

<a id="13f-acf-faq---estimators-scaled-numerics-and-fixed-windows"></a>

<a id="faq-acf-faq---estimators-scaled-numerics-and-fixed-windows"></a>

## 14. ACF FAQ - estimators, scaled numerics and fixed windows

#### Q14.1. What exactly does `acf` compute, and which public facade should I select?

`acf` computes the sample autocorrelation of one **fixed, uniformly indexed**
finite `[]float64` window for every lag `k` from zero through inclusive
`maxLag`. It does not interpret timestamps or infer missing samples. The
canonical API is `acf.Compute(values,maxLag,opts)`; use
`acf.ComputeDefault` for centered `CommonDenominator`,
`acf.ComputeLagAdjusted` for centered pair-count correction,
`acf.ComputeUncentered` for raw common-denominator second moments, and
`acf.ComputeUncenteredLagAdjusted` when both raw origin and pair adjustment
are explicitly required. All shortcuts delegate to `Compute`.

#### Q14.2. Why are `CommonDenominator` and `LagAdjusted` not interchangeable?

With `c_i=x_i-mean` centered **once over the full window** (or `c_i=x_i` under
`NoCenter`), define `S_k=sum(c_i*c_(i-k), i=k..n-1)`. Common gives
`r_k=S_k/S_0`; adjusted gives `r_k=n/(n-k)*S_k/S_0`. The correction does not
merely improve precision; it changes the estimator. A downstream method that
needs Toeplitz PSD in exact arithmetic must select **common**, not infer the
convention from magnitude or silently substitute adjusted coefficients.

#### Q14.3. Can a valid sample autocorrelation really be less than -1 or greater than 1?

**Yes for `LagAdjusted`.** Centered `[1,2,3]` has `S_0=2`, `S_2=-1` and one
lag-two pair, giving `CommonDenominator=-0.5` but `LagAdjusted=-1.5`.
Clamping to `-1` would publish an answer to a *different* mathematical
question. For an adjusted Toeplitz matrix with diagonal 1 and lag-two
entries `-1.5`, the 3-by-3 eigenvalues include `-0.5`; it is not PSD.
The common estimator has a Gram/sum-of-squares PSD proof in **exact
arithmetic**, not a universal binary64 PSD certificate.

#### Q14.4. Why does the kernel fit only one mean, not one mean per lag?

Every `S_k` uses the **same** window-wide centered deviations. Pairwise
re-fitting changes the input coordinate system at each lag, breaking the
common Gram structure and producing another estimator. Late lags have fewer
products (`PairCounts[k]=n-k`), but the fitted mean and zero-lag energy remain
the **full-window** quantities. Setting `NoCenter=true` is the only public
switch that intentionally changes the origin.

#### Q14.5. Is `NoCenter` an option to suppress errors for constant signals?

No. It selects **raw second moments around a meaningful physical zero**.
For `[2,2,2]`, centered ACF has zero energy and returns `ErrZeroVariance`;
uncentered common produces `[1,2/3,1/3]`, uncentered adjusted `[1,1,1]`.
An uncentered `[0,0,0]` still has zero second moment and fails. A
successful `NoCenter` result always has `Mean=0` **as mode metadata**, even
if the actual signal offset is nonzero. Raw and centered ACFs should not be
substituted for one another in a residual diagnostics pipeline.

#### Q14.6. How do I interpret the lag-zero coefficient and `PairCounts`?

`Values[0]` is **exactly `1.0`** on every successful call, including
`maxLag=0`. `PairCounts[0]==n`; every later count is `n-k`. These are the
number of actually multiplied pairs, *not* confidence limits, IID degrees of
freedom or a guarantee of independent observations. The last permissible
lag uses one pair, often making adjusted estimates volatile. Select a
physically defensible maximum lag and inspect counts before drawing an
operational conclusion.

#### Q14.7. Why does `acf.ComputeDefault([]float64{1},0)` fail while the uncentered call succeeds?

A singleton has zero **centered** variation by construction; the
normalized covariance ratio is undefined and produces `ErrZeroVariance`.
A nonzero singleton `[]float64{1}` with `NoCenter=true` has positive raw
second moment and returns `Values=[1]`, `PairCounts=[1]`, `Mean=0`. An
all-zero singleton fails in both modes. `maxLag=0` does not bypass input
finiteness or zero-energy validation.

#### Q14.8. What is the exact error precedence, including simultaneously invalid input and options?

Options are checked before data: invalid `Denominator` or negative `maxLag`
return `ErrInvalidOption`, even with a nil slice. The subsequent order is
**nil** (`ErrNilInput`) → **non-nil empty** (`ErrEmptyInput`) →
`maxLag>=n` (`ErrInvalidOption`) → **any nonfinite sample**
(`ErrNonFinite`) → **zero moment** (`ErrZeroVariance`) →
**unrepresentable result** (`ErrOverflow`). All failures return a nil result;
no partial coefficients or missing-value repair are published. Always test
with `errors.Is(err, acf.ErrXxx)`, not string parsing. See the full table in
[`ACF.md`](ACF.md#6-validation-sentinel-errors-and-degenerate-inputs).

#### Q14.9. How do inputs around `1e154` or `1e308` avoid false overflow?

The kernel does **not** first accumulate raw `sum(c_i*c_i)` or `sum(x_i)`.
It chooses an overflow-aware midpoint, scales deviations, computes one
compensated global mean shift, rescales, and forms compensated signed lag
dots. `math.FMA` reconstructs the reported mean with one final rounding,
including a tested subnormal boundary case. This prevents specific
avoidable intermediate failures; it is **not** a guarantee that every
possible binary64 coefficient is correctly rounded. A genuinely
unrepresentable public output is classified with `ErrOverflow`.

#### Q14.10. Why does subtracting `Result.Mean` from my huge-offset samples not reproduce ACF's internal deviations?

`Result.Mean` is one rounded binary64 scalar. The direct kernel preserves a
scaled global mean shift before that final rounding. Computing
`values[i]-result.Mean` afresh can erase small representable differences or
change the last bits. The public result is the computed `Values`, not a
promise that its internal workspace can be reconstructed from metadata.
Use `stats` separately if your application needs an independent moment
summary with its own specified numeric guarantees.

#### Q14.11. Is ACF translation/scale/reversal invariant? Can I append new samples without changing earlier lags?

In **exact arithmetic**, both conventions are invariant to sequence
reversal and nonzero common scaling; centered ACF is also translation
invariant. Uncentered ACF is **not** translation invariant because it uses
raw second moments. Finite `float64` operations only approximate these
identities when transformed observations remain representable. Appending
new data changes the entire fitted window, generally its center, its
`S_0`, and earlier coefficients. Unlike `series.Lag` or `hmm.FilterStep`,
ACF has **no causal prefix-invariance promise**.

#### Q14.12. How do I use it after `series.Difference`, `series.LogReturns` or timestamp validation?

First establish a complete and equally spaced grid (for example with
`series.Validate` under a strict cadence policy). Then handle invalid
warmups using `TransformResult.Valid`; do not treat placeholder zeros as
observed values. If gaps exist, reject or segment into intact fixed
windows-blindly filtering invalid positions can create false adjacency.
Finally, compute ACF over the selected window. The resulting coefficients
are retrospective diagnostics and may be useful for **training-window
model selection**, not as leakage-free historical online features.

#### Q14.13. May I mutate or share `Result.Values` and `PairCounts` across goroutines?

The slices are detached from input and kernel scratch and belong to the
caller. `Result.Clone()` creates independent copies of both slices.
`(*Result).IsNil()` safely checks the receiver pointer, including typed nil
behind `core.Nilable`; `&acf.Result{}` is **not nil**, but is not thereby a
valid completed result. Independent `Compute` calls are safe over stable
read-only input; concurrent caller mutation of any input or unsynchronized
reads/writes of a shared returned `Result` are unsupported.

#### Q14.14. Is ACF a substitute for `stats`, `dtw`, HMM filtering, PACF, or spectral density?

No. `stats` computes moments and reusable training scalers; `series` checks
grids and produces causal masks; `dtw` aligns *two* sequences under time
warping; `acf` examines one fixed sequence at integer lags. HMM
`FilterStep` produces a genuinely causal posterior using observations
through the current time only. PACF is implemented in the separate
`pacf` package, with biased common-`n` covariance and Durbin-Levinson;
`acf` does **not** provide it. Ljung-Box tests, confidence bands,
FFT/spectral density and stationarity inference are **not** provided by
either package. See [`PACF.md`](PACF.md).

#### Q14.15. How expensive are late lags, and how do I benchmark the real operation?

With `n` samples and inclusive maximum lag `m`, the direct algorithm costs
`O(n*(m+1))` time and `O(n+m)` additional memory. It computes
`n+sum(n-k,k=1..m)` dot-product terms. There is **no FFT fallback**.
A request for `m=n-1` at `n=100000` implies billions of pair products;
constrain the horizon to the domain question and measure `ns/op`, `B/op`,
and `allocs/op` using the shipped benchmarks on the actual Go toolchain.
Do not publish a universal performance speedup from one host or compare
benchmarks measured on different CPUs/toolchains.

#### Q14.16. What is a realistic, testable end-to-end ACF use case?

Compare six hours of one-minute retry-count telemetry from an incident window
and a fixed healthy reference. Both samples must share an explicit cadence,
window length and preprocessing policy. `acf.ComputeDefault(window,45)`
returns lag coefficients and actual pair counts; compare a suspected
15-minute recurrence, then *investigate* rather than claiming a diagnosed
root cause. Run [`examples/acf/main.go`](../examples/acf/main.go) with
`go run ./examples/acf`. The six independent executable examples in
[`acf/example_test.go`](../timeseries/acf/example_test.go) also cover refrigerated
loads, volatility amplitudes, pitch, vibration impacts, calibration, and
standby current. All fixtures are synthetic and the review thresholds are
illustrative, not p-values.

---

<a id="13t-pacf-faq---covariance-recurrence-and-safe-interpretation"></a>

<a id="faq-pacf-faq---covariance-recurrence-and-safe-interpretation"></a>

## 15. PACF FAQ - covariance, recurrence and safe interpretation

### Q15.1. How is PACF different from ordinary ACF?

`acf` reports ordinary normalized lagged cross-products; `pacf` reports
reflection coefficients from the Durbin-Levinson solution of the
Yule-Walker equations. At lag one the two estimands agree **mathematically**
when both use the same full-window centering and common denominator. At
lag `m>1`, PACF accounts for the shorter intermediate lags rather than
reporting the ordinary correlation with `x[t-m]`.

### Q15.2. Why is `n` mandatory, rather than `n-k`?

For `c[t]=x[t]-mean` (or `x[t]` in raw mode), every covariance uses
`gamma[k]=sum(c[t]*c[t-k],t=k..n-1)/n`. The resulting Toeplitz sequence
has an exact-arithmetic Gram/sum-of-squares representation and is PSD;
using `n-k` loses that general guarantee. `acf.CommonDenominator` is the
compatible convention; **never** feed `acf.LagAdjusted` results into a
PACF computation. `pacf.Compute` directly consumes the original samples;
it does not accept a precomputed ACF vector or a denominator policy.

### Q15.3. Does `Options{}` automatically center or choose a lag horizon?

Neither. `pacf.Options{}` means `MaxLag=0` and `Center=false`, so it
computes only **uncentered lag zero**. Explicitly call
`ComputeCentered(ctx, samples, L)` to fit one whole-window mean, or
`ComputeUncentered(ctx, samples, L)` to use raw second moments about the
physical zero. Both require `0<=L<len(samples)`; `L` is inclusive.

The zero-value policy differs deliberately from `acf.Options{}`, where
`NoCenter=false` means centered ACF. Do not mirror the neighboring
package's Go options by positional intuition.

### Q15.4. Why can an uncentered constant succeed when the centered constant fails?

The series `[1,1]` has centered deviations `[0,0]` and thus no positive
lag-zero covariance: `ErrZeroVariance`. Under **raw** moments, however,
`gamma=[1,1/2]`, `Values=[1,1/2]`, and
`PredictionVariance=[1,3/4]` for `MaxLag=1`. Likewise,
`[2]`, `Center=false`, `MaxLag=0` returns variance `4`.
An all-zero raw window is still invalid. Neither case calls for an
implicit epsilon or an automatic centering-mode change.

### Q15.5. Why did `ErrSingular` occur if biased covariance is Toeplitz PSD?

PSD is an **exact-real-arithmetic** statement; the actual recurrence
works on rounded binary64 covariances and may lose usable positive
prediction variance in an ill-conditioned or very high-order system.
The kernel rejects `abs(kappa)>=1` or nonpositive next variance; it does
not repair the output by clamping to an artificial epsilon. A different
`MaxLag`, sound preprocessing, or a separately designed estimator may
answer a different scientific question; none is a silent fallback.

### Q15.6. When is a failure `ErrZeroVariance`, `ErrSingular`, or `ErrOverflow`?

| Error | Meaning | Typical stage |
| :--- | :--- | :--- |
| `ErrZeroVariance` | Selected centered energy or raw second moment is zero | Whole-window preparation / lag zero |
| `ErrSingular` | Recursion cannot keep `abs(kappa)<1` and positive next variance | Durbin-Levinson order step |
| `ErrOverflow` | Required arithmetic, workspace byte product, or public physical variance cannot be represented | Admission, products, scale restoration |
| `ErrNonFinite` | Caller provided NaN or infinity | Input validation |

All are stable sentinels: classify with `errors.Is`, not message text.
A nil context returns `ErrInvalidOption`; a previously canceled context
returns `ctx.Err()` **before** nil/empty input or shape checks. Context,
input presence, shape, finiteness, and computation have a documented
priority. On any error the result is **nil**, even if many lower lags had
already been computed privately.

### Q15.7. Does `PredictionVariance` measure forecast uncertainty or a p-value?

No. `V[m]` is the *in-window* one-step linear prediction-error variance
from the order-`m` Yule-Walker projection in **squared input units**;
`V[0]=gamma[0]`. The order increment satisfies
`V[m]/V[m-1] = 1 - kappa[m]^2` in exact arithmetic. This is not a
confidence band, a calibrated risk interval, a held-out MSE, or a
stationarity test. PACF does not estimate AR/ARIMA parameters.

### Q15.8. Does a theoretical AR(2) guarantee zero sample PACF above lag two?

The *population* PACF of a stationary AR(2) process cuts off above lag
two. A **finite random training sample** has sampling fluctuations at
higher lags; therefore a printed nonzero `Values[3]` is not necessarily a
bug. Candidate AR order selection requires an explicitly chosen screening
policy, separate fitted-model evaluation, and chronological holdout.
A heuristic such as `3/sqrt(n)` is not a package-provided significance
test or a universal guarantee.

### Q15.9. Can I calculate just one high lag in O(n) time?

`ComputeAtLag(ctx,values,lag,center)` is a **projection wrapper**.
It computes all covariances and all Durbin-Levinson orders through `lag`,
then returns the one coefficient. Its cost is
`O(n*(lag+1)+lag^2)` time and `O(lag+1)` memory, not O(n) generally.
For multiple lag queries, call `ComputeCentered` or `Compute` once and
index `result.Values`; repeatedly invoking the point query repeats work.
The complete implementation costs `O(n*(L+1)+L^2)` time and `O(L+1)`
additional memory, including both output slices.

### Q15.10. Are `Result` slices independent, and is `IsNil()` interface-safe?

Yes. On success `Values` and `PredictionVariance` are independently
allocated, do not alias the input or one another, and belong to the
caller. `Clone()` deep-copies both while preserving `Count`; a nil
receiver returns nil. A typed-nil `*pacf.Result` satisfies `core.Nilable`
structurally and has `IsNil()==true`; an allocated zero-value `Result`
is **not nil** but is not a valid completed computation.
Independent `Compute` calls may share an immutable sample slice, not a
slice being concurrently mutated; exported Result fields need caller
synchronization under concurrent mutation.

### Q15.11. Can an extreme scale or a large offset change the calculation?

The kernel uses one bounded centering origin, normalized deviations,
Neumaier-compensated reductions, FMA coefficient updates and a
`Frexp`/`Ldexp` physical-variance restoration to reduce premature
cancellation/overflow. It does **not** promise arbitrary precision.
Centered PACF is mathematically translation invariant if representable
shifts preserve the distinctions between samples. Under nonzero scaling,
PACF is mathematically unchanged and physical `V[m]` scales by the square
of the scale, **when the output remains representable**. Uncentered PACF
is generally *not* invariant under adding a constant.

### Q15.12. What is a useful PACF production workflow?

For residual telemetry or candidate AR modeling, use this sequence:

```text
validate chronological sampling / missing intervals upstream (series)
    -> freeze one complete training window and its centering policy
    -> pacf.ComputeCentered(ctx, training, L)
    -> inspect Values and in-window PredictionVariance
    -> select *candidate* model orders under an application policy
    -> fit models independently and assess future holdout residuals
    -> diagnose the holdout residual PACF without feeding future data into training
```

`pacf` is not a causal streaming state or a replacement for `arima.Fit`.
Its outputs have no automatic statistical significance classification.
For runnable realistic synthetic workflows see
[`pacf/example_test.go`](../timeseries/pacf/example_test.go) and
[`examples/pacf/main.go`](../examples/pacf/main.go); for the proof and
numerical contract see [`PACF.md`](PACF.md).

---

<a id="13-paa-faq"></a>

<a id="faq-paa-faq"></a>

## 16. PAA FAQ

### Q16.1. When should I use `paa` instead of `series`, `stats`, or `dtw`?

`series` validates the exact time grid and can produce complete sample-index windows or length-preserving causal features. `paa` **compresses** one finite, uniformly sampled scalar series to `w` equal-duration averages, preserving the entire step-function domain. `stats` calculates global moments and fitted feature scaling; `dtw` aligns sequences under a warping policy. None of them implicitly repairs gaps for another package.

### Q16.2. What goes wrong with `floor(n/w)` or padding zeros?

With `values=[0,2,4,6,8]`, `w=2`, the correct means are `[1.6,6.4]`; their exact rational boundaries are `[0/2,5/2)` and `[5/2,10/2)`. A floor-block implementation would lose the last sample or misassign the fractional middle cell. Padding would invent measurements. `paa.Transform` distributes each crossing sample according to the exact integer overlap of its source interval with each output cell.

### Q16.3. Why are `Segment` coordinates rational and local to the selected window?

The coordinates describe **sample-time positions**, not rounded index ranges or real timestamps. `Segment{LeftNumerator,RightNumerator,Denominator}` keeps `Denominator=w` unsimplified, so equality and indexing are deterministic even for fractional boundaries. `TransformRange(values,start,end,w)` delegates to `Transform(values[start:end],w)` and reports geometry relative to `start`; its `OriginalLength` is `end-start`.

Do not add `start` to the numerator without multiplying it by the denominator. Absolute coordinates are `(start*w+numerator)/w`; check additional integer operations before using them on huge indices.

### Q16.4. Should I use `Transform` or `Means`?

Use `Transform` when original length, exact segment coordinates or downstream SAX distances matter. Use `Means` only when the consumer already knows the geometry and wants a caller-owned `[]float64` vector. `Means` projects `Result.Values` from the canonical implementation; its temporary `Segments` allocation is not removed. There are no optional modes that secretly change the math.

### Q16.5. Can I safely call `TransformRange` with untrusted indices?

Yes, it checks the half-open interval before forming a slice: nonpositive `w` produces `ErrInvalidOption` first; then come `ErrNilInput`, `ErrEmptyInput`, and only then invalid bounds (`start<0`, `start>=end`, `end>len(values)`) or excessive segment counts. Only values inside the accepted window are checked for `ErrNonFinite`. All failures return a nil result; classify through `errors.Is`.

```go
result, err := paa.TransformRange(samples, start, end, segments)
if errors.Is(err, paa.ErrInvalidOption) {
    // Reject malformed count or half-open indices before slicing.
}
_ = result
```

### Q16.6. Why does `[1e308,1e308]` not overflow? Is the mean only approximate?

The kernel records the original finite IEEE-754 values as exact binary mantissas and integer overlap weights in two fixed-width sign accumulators. It cancels signs exactly, divides by `n`, then rounds **once** to nearest-even binary64. The mean stays in the convex hull of the contributing samples, even if a naive unscaled sum would overflow. At the subnormal/normal transition, both the quotient's discarded bits and its nonzero division remainder affect rounding. This is stronger than ordinary Kahan/Neumaier compensation.

The exact real weighted-conservation identity holds mathematically; recomputing an integral from separately rounded output means may still introduce a small floating-point discrepancy. For testing, compare against independent exact `math/big.Rat` references rather than against overflow-prone test-side float sums.

### Q16.7. Is `w=n` a view? Can I mutate results or call it concurrently?

No view is published. `w=n` returns a detached **bit-preserving** identity, including `-0`. Both result slices are caller-owned, and one call retains no input. Calls on shared immutable inputs are safe concurrently; simultaneous caller mutation of the source is unsupported. Changing an earlier result must not change future calls.

### Q16.8. Does PAA alone guarantee `LB_PAA <= DTW` or SAX `MINDIST` correctness?

No. With matched series lengths and segment grids, Jensen's inequality gives a scaled Euclidean lower bound for exact PAA averages. SAX quantization and `MINDIST` need their own proof and compatible breakpoints; general DTW lower bounds depend on the precise warping/window constraints. Do not treat generic PAA compression as a certified DTW pruning rule.

### Q16.9. How should I verify and benchmark it?

Use external `package paa_test` tests, `errors.Is`, exact rational overlap oracles, bitwise rounding comparisons, fractional `n%w!=0` fixtures, and detached output checks. Benchmark global mean (`w=1`), small fixed `w`, identity (`w=n`), checked subranges and the `Means` projection separately. For the complete contract, examples, arithmetic proof and pitfalls, see [`PAA.md`](PAA.md), [`paa/doc.go`](../timeseries/paa/doc.go) and [`paa/example_test.go`](../timeseries/paa/example_test.go).

---

<details>
<summary>Browse questions on sequence models, indicators, volume and risk measures</summary>

<a id="13a-sax-faq"></a>

<a id="faq-sax-faq"></a>

## 17. SAX FAQ

### Q17.1. What can SAX answer that `paa` cannot?

`paa.Transform` returns real-valued equal-duration fractional averages and exact rational interval geometry. `sax` takes those averages, maps them into an alphabet of 2-256 bins and returns a `Result` containing `Symbols`, source geometry, normalization metadata and `EncodingID`. It also computes a compatible **Euclidean MINDIST lower-bound dissimilarity**. SAX is useful when you need stable symbolic signatures and coarse ranking; PAA is useful when you need the actual aggregate values and geometry. Neither package builds a search index or repairs timestamps.

### Q17.2. Should I choose `ZPopulation` or `Raw`?

Use `ZPopulation` for **relative shape** when removing each window's offset and amplitude is appropriate. Every window is fitted independently with the population divisor `n`, so it is not a reusable training-only `stats.Standardizer` and it erases absolute level changes. Use `Raw` when physical units (CPU percentage, millihertz deviation, temperature or return basis points) and amplitude matter. If you choose Raw Gaussian bins, remember their standard-normal thresholds may not fit the input units; calibrated custom breakpoints are usually clearer.

### Q17.3. Why did a constant input produce `ErrZeroVariance`?

`DefaultOptions` chooses `ZPopulation` and `RejectConstant`. A constant window has population `sigma=0`; Z-score division would be undefined, so `Encoder.Encode` returns nil with `ErrZeroVariance`. Set `opts.ConstantPolicy=sax.ZeroWord` only if a constant shape should be represented. Then `Mean` retains the original constant level, `StdDev=0`, `Degenerate=true` and the normalized vector consists of zero coordinates. **ZeroWord is not symbol code zero:** with a Gaussian two-symbol alphabet, zero belongs to right bin `1`. Raw accepts constant inputs without the zero-variance policy.

### Q17.4. Why does a nonconstant tiny-spread input return `ErrOverflow` instead of `ZeroWord`?

The implementation distinguishes **all observations exactly identical** from nonconstant observations whose positive sigma cannot be published as finite nonzero binary64. Reclassifying such a window as constant would silently lose information and violate the public `Degenerate` contract. The stable normalization path returns `ErrOverflow` rather than a false zero-variance result; do not add an arbitrary epsilon to turn the failure into a successful ZeroWord.

### Q17.5. Why does equality to a custom breakpoint go to the right bin?

The bins are `(-Inf,b0), [b0,b1), ... [b_(a-2),+Inf)`. Hence a value `v==b[k]` belongs to bin `k+1`; the last tail is still encoded. The kernel searches for the **first breakpoint strictly greater than** `v`, equivalent to counting boundaries `<=v`.

```text
Breakpoints [0,1], input [-1,0,0.5,1,2], n=w=5, Raw:
Symbols = [0,1,1,2,2]
```

### Q17.6. Can two words with the same `BreakpointID` be compared?

Not necessarily. `BreakpointID` is audit text, not a mathematical identifier. `EncodingID` is a canonical SHA-256 of `Segments`, `Alphabet`, normalization/constant policy, normalization/table version and actual breakpoint binary64 bits (with `-0.0` canonicalized to `+0.0`). `Mindist` requires both result IDs to agree with its encoder and verifies the source lengths and shapes separately. Two arrays both labeled `"custom"` but containing different thresholds produce incompatible IDs (`ErrIncompatible`). Changing `ReturnPAA` or the audit label alone does not change the identity.

### Q17.7. Does `EncodingID` authenticate a stored Result?

No. `Result.EncodingID` and `Result.Symbols` are exported writable fields. The hash establishes **configuration compatibility** under honest construction, not authenticity of an untrusted record. `Mindist` validates accessible dimensions, symbols, finite numeric metadata and optional PAA consistency; it cannot prove that a hand-built word represents particular original observations. Authenticate or sign persisted data in the application if your threat model requires it.

### Q17.8. Why did `Mindist` return `ErrIncompatible`, `ErrShape`, or `ErrNonFinite`?

These errors protect different boundaries. `ErrShape` rejects malformed slice lengths, out-of-range symbol codes or contradictory fit/PAA metadata. `ErrNonFinite` rejects publicly modified NaN or infinity in PAA/mean/stddev. `ErrIncompatible` rejects mismatched original source lengths, segmentation, alphabet, EncodingID or normalization version (as well as missing identity metadata). Result structure is validated **before** compatible-policy comparison, so a malformed hand-built Result may report `ErrShape` even when its ID is also mismatched. Classify through `errors.Is`, not text matching.

### Q17.9. Is MINDIST a true metric? Does zero mean the series match?

Neither. With thresholds `[0,1]`, the gap of bins `(0,1)` is `0`, `(1,2)` is `0`, yet `(0,2)` is `1`. Therefore distinct symbolic words can have zero dissimilarity and triangle inequality can fail. Even a zero MINDIST with identical words does not prove identical PAA averages, raw windows, or DTW alignments. Treat MINDIST as a **lower-bound dissimilarity**, not an ordinary metric suitable for metric-tree assumptions.

### Q17.10. Can SAX MINDIST safely prune DTW candidates?

**No.** `Q=[0,0,1]`, `C=[0,1,1]`, `w=3`, `a=3`, thresholds `[0.25,0.75]` produce words `[0,0,2]` and `[0,2,2]`, so Euclidean MINDIST is `0.5`; an unrestricted DTW path matches equal values and has **zero** cost. A positive MINDIST does not certify rejection under nonlinear warping. Use SAX to build an explicitly **approximate** candidate shortlist, then calculate DTW on those original windows and measure `Recall@K` against exhaustive DTW. For globally exact fixed-length DTW search, study `dtw.Search` and its DTW-specific machine certificates.

### Q17.11. Does the Euclidean lower bound remain a certified floating-point cutoff?

The inequality `MINDIST <= D_PAA <= D_2` follows in **exact arithmetic** for compatible transformed windows with fractional segment weighting `n/w`. Implemented `float64` normalizations, PAA values and norm calculations can round; the package does not publish a directed-downward machine certificate. If correctness depends on excluding every candidate below a Euclidean cutoff, derive and verify conservative numerical error bounds separately. A casual `epsilon` does not supply that proof.

### Q17.12. What data does `ReturnPAA=true` return? Can I mutate it?

It returns a detached slice of **transformed** PAA means. Under `Raw`, these are physical-unit averages; under `ZPopulation`, they are means of window-local Z coordinates. Mutating that slice or `Symbols` changes your Result but never the immutable Encoder or another successful result. Do not mutate the same result concurrently with `Encoder.Mindist`, because the package does not snapshot publicly writable Results. `ReturnPAA` does not affect Symbols or EncodingID; it can increase validation work when the PAA slice is present.

### Q17.13. How do I choose a facade for a production monitoring pipeline?

Use `sax.EncodeGaussian(values,w,a)` for an occasional normalized Gaussian word, `sax.EncodeRaw(values,w,a)` when supplied values are already in appropriate Raw units, and `sax.EncodeRawWithBreakpoints(values,w,boundaries,label)` for an occasional domain-calibrated word. Use `NewEncoder(opts)` once followed by repeated `encoder.Encode(window)` for many windows; this avoids repeatedly cloning/hashing the same mathematical configuration. `sax.MindistValues(left,right,opts)` is a one-shot pair comparison that encodes both sides on each call; it does **not** retain words or build an index.

### Q17.14. How do I connect `series`, SAX and DTW safely?

Validate cadence and gaps with `series.Validate` first if you have timestamps, choose complete sample-index windows with `series.WindowRanges`, and explicitly reject or segment windows crossing missing timestamp slots. `sax.Encode` neither checks timestamps nor consumes `series.TransformResult.Valid` masks; a warmup placeholder zero must not be mistaken for a genuine sample. Encode windows of equal length with one compatible policy and retain the original observations if DTW refinement is required. Ranking a SAX shortlist followed by exact per-candidate `dtw.Align` is only **approximate global retrieval**. For error tables, proofs and five executable synthetic scenarios see [`SAX.md`](SAX.md), [`sax/doc.go`](../timeseries/sax/doc.go) and [`sax/example_test.go`](../timeseries/sax/example_test.go).

---

<a id="8-dtw-faq"></a>

<a id="faq-dtw-faq"></a>

## 18. DTW FAQ

### Q18.1. Which DTW facade should I use: `Align`, `AlignCostMatrix`, or `AlignMatrix`?

Use the facade that matches the shape of your domain data.

| Input shape | Use | Why |
| :--- | :--- | :--- |
| `[]float64` vs `[]float64` | `dtw.Align` | Scalar signal alignment: price impulse, temperature, amplitude, trend score. |
| precomputed local-cost matrix | `dtw.AlignCostMatrix` | Another model already computed frame-to-frame costs. |
| time-step × feature matrices | `dtw.AlignMatrix` | Multivariate alignment: OHLC candles, sensor vectors, gesture features. |
| old tuple-style code | `dtw.DTW` | Compatibility wrapper. New code should prefer canonical `Result` facades. |

`AlignMatrix` uses squared L2 row distance:

$$ 
c(i,j)=|X_i-Y_j|_2^2 
$$

That is powerful but also dangerous if feature scales are not comparable. Normalize or standardize outside DTW when one feature would otherwise dominate the local-cost surface.

### Q18.2. Why is DTW slow on long sequences?

Classic DTW is dynamic programming over an `n × m` grid.

```text
Scalar Align:
  Time:  O(n*m)
  Memory distance-only: O(m) rolling rows
  Memory with path/accumulated matrix: O(n*m)

AlignMatrix:
  Local-cost construction: O(n*m*d)
  DP recurrence:           O(n*m)
```

A window can restrict admissible cells, but do not oversell it as a universal complexity fix. The general `Align` DP still scans `O(n*m)` cells, while fixed-length `Search` runs a true band-only scorer with `O(L*b)` worst-case DP work per candidate, `b=min(L,2r+1)` or `L` unconstrained. Certification may reduce evaluated windows but does not guarantee universal speedup.

Use a smaller window when domain knowledge says the alignment should stay near the diagonal. Use distance-only mode when you do not need a path or diagnostic matrices.

### Q18.3. Why does `WithWindow(0)` not mean “no window”?

Because the window has three distinct meanings:

```text
WithWindow(-1):
  no Sakoe-Chiba constraint.

WithWindow(0):
  strict diagonal alignment only.
  No temporal warping.

WithWindow(w), w > 0:
  allow cells where |i-j| <= w.
```

This is one of the easiest DTW mistakes. `0` is not “unlimited”; it is “no warping”.

### Q18.4. Why can’t I recover a path in rolling-row mode?

Path reconstruction needs predecessor history. Rolling rows intentionally discard most accumulated state to reduce memory.

Use:

```go
res, err := dtw.Align(
	a,
	b,
	dtw.WithReturnPath(true),
	dtw.WithMemoryMode(dtw.FullMatrix),
)
```

Rules of thumb:

* distance-only scan → rolling rows;
* explain one alignment → `FullMatrix` + `WithReturnPath(true)`;
* debug DP behavior → add `WithReturnAccumulated(true)`;
* inspect feature/cost scaling → add `WithReturnLocalCost(true)`.

A path is one deterministic optimal path, not all optimal paths. Backtracking tie-break is diagonal first, then vertical/up, then horizontal/left.

### Q18.5. Why did DTW return `Reachable=false` or `+Inf` distance?

`+Inf` in a successful final `Result` means the endpoint is structurally unreachable. An internal reachable prefix may also overflow, but **final optimal overflow returns `ErrOverflow`**, joined with `ErrNaNInf`; it is never silently published as unreachable.

Common causes:

* window too narrow;
* strict diagonal mode for unequal or phase-shifted sequences;
* local-cost matrix shape and the selected window admit no endpoint-to-endpoint route;
* path requested but policy makes the endpoint unreachable;
* the endpoint lies outside the admissible window (penalty changes costs, not structural reachability).

A good debugging progression:

```text
1. Run with WithWindow(-1).
2. Verify the distance is finite.
3. Enable WithReturnPath(true) only when you need explanation.
4. Tighten the window gradually.
5. Add WithReturnAccumulated(true) if you need to see where reachability breaks.
```

### Q18.6. Why does DTW reject `NaN`, `Inf`, or negative costs?

DTW separates local costs from accumulated reachability states.

Valid local costs:

```text
finite
non-negative
not NaN
not +Inf
not -Inf
```

`+Inf` is prohibited in caller-provided local costs. A full accumulated artifact may represent structural absence or an overflowing reachable intermediate prefix with `+Inf`; final overflow is a classified error. `AlignCostMatrix` therefore rejects `NaN`, infinities, and negative costs. `AlignMatrix` validates finite matrix inputs. `Align` validates scalar inputs by default.

### Q18.7. Should I normalize time-series data before DTW?

Usually yes.

DTW aligns timing; it does not magically fix feature scale. For scalar series, normalize when amplitude scale is not the signal you want to measure. For `AlignMatrix`, normalize columns/features before alignment when dimensions have different units. Use a `stats.Standardizer` fitted on training data when the **same fixed scaling** should be applied to both sequences; DTW does not fit its own scaler.

Examples:

```text
Good DTW inputs:
  normalized amplitude contours
  standardized sensor features
  log-cost surfaces from probabilistic models
  domain-weighted local-cost matrices

Risky DTW inputs:
  raw heterogeneous features
  probabilities treated as distances
  one huge-scale feature mixed with small-scale features
```

If a classifier gives probabilities, consider converting them to costs intentionally, for example with `-log(p)`, instead of passing probabilities directly as distances.

### Q18.8. What is the correct way to read `Result`?

Think of `dtw.Result` as an alignment artifact, not just a number.

Important fields and meaning:

```text
Distance:
  accumulated DTW cost.

Reachable:
  whether the final cell can be reached under active policy.

PathTracked:
  whether path tracking was requested.

Path:
  deterministic path only when tracking was requested and result is reachable.

Window / SlopePenalty / MemoryMode:
  policy that actually ran.

Accumulated:
  optional DP matrix artifact.

LocalCost:
  optional local-cost matrix artifact.
```

Use `PathOrError` when you need to distinguish nil result, unreachable result, and path-not-tracked state.

### Q18.9. When should I use `AlignBounded` instead of `Align`?

Use `AlignBounded(ctx,a,b,limit,opts...)` when the caller needs an explicit
inclusive cutoff classification. `BoundExact` has a finite exact Distance;
`BoundAboveLimit` sets Distance to `NaN` and publishes a certified LowerBound
above limit; `BoundUnreachable` uses `+Inf` for both fields. The current
bounded API still performs the full canonical recurrence. It rejects
unpublishable local/accumulated matrix artifacts rather than silently ignoring
those options. A final overflow remains an error, not a cutoff.

### Q18.10. Is `Search` a globally exact subsequence search?

`Search` is **globally exact over fixed-length candidate windows** of length
`len(query)` at admitted stride-aligned starts. It is *not* open-boundary
subsequence DTW. Scoring uses squared local differences, no callback, and no
slope penalty. ExcludedStarts are half-open **start-index** ranges, not sample
overlap exclusions. A complete result is sorted by `(SquaredDistance,Start,End)`.
A partial result ranks only completed candidates and is not globally certified.

### Q18.11. Can LB_Keogh be used to discard candidates near a cutoff?

Only with a numerical certificate tied to the scorer. The public
`LBKeoghSquared` is a rounded diagnostic; comparing its value directly with
cutoff is not safe in general. `Search` builds its own radius-matched envelope,
proves finite local-domain and diagonal-path representability, accumulates a
monotone machine bound, and prunes only on **strictly greater** than cutoff.
Uncertain cases are evaluated normally. A tight MaxWorkingBytes can disable
optional pruning without changing the exact mathematical result.

### Q18.12. What do `CandidatesCompleted`, `CandidatesPruned` and `CellsVisited` mean?

`CandidatesCompleted` counts windows with fully scored finite DTW objectives.
`CandidatesPruned` counts candidates excluded with a valid machine certificate.
`CellsVisited` counts only actual DP cells evaluated, including incomplete
work before a budget or cancellation error. On complete search,
`CandidatesCompleted+CandidatesPruned=CandidatesTotal`; worker scheduling may
change these performance counters but not the final sorted Hits.

---

<a id="13u-tfsax-faq---research-only-dtw-retrieval-and-reproducible-evidence"></a>

<a id="faq-tfsax-faq---research-only-dtw-retrieval-and-reproducible-evidence"></a>

## 19. TFSAX FAQ - research-only DTW retrieval and reproducible evidence

### Q19.1. Is `tfsax` a finished symbolic time-series encoder?

No. `github.com/lvlath/go/timeseries/tfsax` contains real deterministic **research infrastructure**, including an exact absolute-cost DTW oracle, a standard SAX heuristic index, synthetic stress families, metrics and validation gates. It does not contain a source-backed mathematical TFSAX encoder, a `Fit` or `Encode` implementation for a proposed new representation, a certified symbolic-DTW lower bound, or a complete four-arm benchmark. `Run` therefore returns errors matching `ErrUndefinedRepresentation` and `ErrUncertifiedBound` for an otherwise validated experiment. A user-supplied `Definition.Approved` flag cannot supply proof or executable code.

### Q19.2. Are external protocol or definition files required?

No. Neither `protocol.json` nor `definition.json` is checked in or required by the current Go library. Construct `Protocol`, `Definition` and `Thresholds` directly with `DefaultProtocol`, `UnresolvedDefinition` and struct literals. `DigestJSON`, `ParseProtocol` and `WriteJSON` use Go's standard-library `encoding/json` only at explicit optional I/O boundaries.

The existing JSON field tags and serialization helpers preserve research record and digest compatibility. Do not remove them as part of file cleanup; that would require a separate versioned record migration. Normal in-memory exact and SAX searches require no external record files.

### Q19.3. If the package is research-only, what can I safely call today?

Use `ExactDTW` for one pair, `ScanExact` for exhaustive TopK, `PrepareSAXIndex` + `SAXIndex.Search` for repeated **heuristic** shortlists, or `RunAvailableComparison` for exactly two measured branches. `ScanExactUnbounded` selects window `-1`; `ScanExactDiagonal` selects window `0`. The one-shot `ScanSAXWithOptions` includes index construction, unlike a warmed prepared index. Results are independent of the caller's source buffers; in particular, prepared index construction clones its corpus.

```go
// In a function with ctx context.Context and independently prepared corpus/query:
exact, err := tfsax.ScanExact(ctx, corpus, query, 4)
if err != nil { return err }
heuristic, err := tfsax.ScanSAXWithOptions(ctx, corpus, query,
    tfsax.SAXSearchOptions{Window: 4, Shortlist: 12, Segments: 8, Alphabet: 8})
if err != nil { return err }
recall := tfsax.RecallAtK(heuristic.Candidates, exact.Candidates)
_ = recall // Report as an empirical metric; do not change heuristic.Exact.
```

This snippet requires `import "github.com/lvlath/go/timeseries/tfsax"` and the stated local variables; for a full compilable pipeline, see [`TFSAX.md`](TFSAX.md#41-fully-in-memory-no-files-no-marshaling-executable-go-example) and `tfsax/example_test.go`.

### Q19.4. Why is SAX MINDIST **not** a DTW lower bound?

`SAXIndex` ranks using the existing `sax.Encoder.Mindist`, which is a compatible **Euclidean** lower-bound dissimilarity. DTW can repeat samples along a nonlinear warping path and achieve a smaller cost. For example, `q=[0,0,1,1]` and `c=[0,1,1,1]` align at unrestricted absolute-cost DTW zero while their direct pointwise difference is positive. Using that pointwise difference or an arbitrary positive Euclidean SAX bound as an exact-DTW pruning certificate could discard a true match. Rank and refine; never claim certified exclusion from MINDIST.

### Q19.5. But isn't LB_Keogh an established DTW bound?

The envelope inequality can be justified **in real arithmetic** under explicit local-cost, endpoint and radius assumptions. The package's `LBKeoghAbsolute` is a **float64 diagnostic**, not a machine-safe pruning certificate. A single `math.Nextafter` adjustment and exhaustive short-alphabet tests do not establish safety against every floating-point rounding and overflow case of the exact scorer. Consequently `ScanLBConservative` refuses with `ErrUncertifiedBound`. Exact pruning must be separately proved with a numerically safe comparison protocol.

### Q19.6. What do `Complete`, `Exact`, `Examined` and `Pruned` mean?

`Complete=true` means the **requested procedure** finished. `Diagnostics.Exact=true` means it has a mathematical guarantee of returning the exact TopK over the complete frozen corpus. A complete full scan has both true; a complete heuristic shortlist has `Exact=false`, even if observed recall is one. `Examined` counts full-DTW evaluations; `Pruned` counts skipped refinements, regardless of whether they were proven safe. The returned `Candidates` slice is detached, tie-broken by `(DTW distance, smallest numeric CandidateID)`. `IsNil()` tests only receiver pointer presence, not candidate count or completeness.

### Q19.7. What if all exact candidates are unreachable, or TopK exceeds available matches?

`ScanExact` returns only reachable IDs; a successful full scan can have fewer than TopK with `Complete=true`. `RecallAtK(got, want)` and `MissedBest(got, want)` return `MetricValue{Applicable:false}` for an empty exact truth set, not a fake perfect score. Note that **equal-length finite windows always have an admissible diagonal DTW path** for any nonnegative band, so a test of an all-unreachable corpus cannot simply pretend equal-length windows become unreachable because the band is tight. Keep the mathematical preconditions honest.

### Q19.8. How do I protect calibration from time leakage?

Freeze raw chronological intervals **before** sliding windows. Call `ValidateSplit` for ordered, separated Train/Calibration/Test intervals, `purge >= full window support width`, gap at least `purge+horizon+embargo`, and `FitIDs ⊆ TrainIDs`. Call `ValidateWindowRecords` to bind each ID to exactly one declared raw support interval and a checked `LabelEnd`, both inside its original partition. Neither function authenticates a dishonest timestamp importer or a global scaler fitted previously on heldout observations: external data provenance and fitted-model history are still required.

### Q19.9. Are repeated seeds sufficient for a publishable benchmark?

No. Persist `GeneratorVersion`, `rng.Factory.Version()`, independent corpus/query seeds and logical paths, source timestamps, corpus digest, query digest, DTW policy, SAX segments/alphabet, implementation revision, toolchain and hardware. `CorpusHash` commits to *ordered* IDs and exact binary64 bits; `QueriesHash` sorts query IDs. Neither cryptographically authenticates external provenance. Do not benchmark queries copied verbatim from the indexed corpus except in explicitly labeled known-match functional tests.

### Q19.10. Can I trust `SAXIndex.IndexBytes()` as actual memory usage?

No. It counts serialized CandidateID and SAX symbol payload only, not copied raw windows, object headers, allocator overhead or resident memory. The package retains **both** private SAX words and detached raw windows needed for exact DTW refinement. For a comparison against SAX, measure actual index build allocations, retained memory and query allocations under the same corpus. Benchmark preparation and warmup separately; do not claim speedup from a one-shot `ScanSAX` build versus an already warmed exact scan.

### Q19.11. What must a successful research gate prove?

A complete independently specified representation; independent reference encoder; certified bound if pruning is claimed; train-only fitted coordinates; actual four-arm results against one DTW oracle; zero false exclusions in certified exact mode; strict Recall@K at least 0.99 on **each predeclared** non-adversarial family; missed-best rate at most 0.01; median query latency at least twice as fast with measured index memory at most twice the SAX baseline. Report all adversarial and worst-case families. The current package has **not** met the definition and four-arm evidence requirements. A negative report means *not admitted on existing evidence*, not a proof that all future representations fail.

See the [complete TFSAX reference](TFSAX.md), [SAX](SAX.md), [DTW search](DTW_SEARCH.md), and [`tfsax/doc.go`](../timeseries/tfsax/doc.go).

---

<a id="pivots-faq"></a>

## 20. Pivots FAQ: Confirmation, Strict Ties and Replay

### Q20.1. Why is a peak shown at an earlier index than the alert?

Index identifies the extremum; KnownAt=Index+Right identifies the mathematical confirmation slot. Actual source availability can be later. Join other features and decisions only after all required inputs are available.

### Q20.2. Why does a flat plateau or missing right shoulder produce no event?

A strict extremum must exceed (or be below) every other member of the full window. Equal competing values suppress it. False masks consume original indices and clear the suffix; no gap compression or artificial flush is permitted.

### Q20.3. Can I use a pivot as a completed DoubleTurn or a trading fill?

No. DoubleTurn requires consecutive confirmed geometry, then a strictly later neckline crossing; CandleShape measures one finalized bar without predicting the next. A pivot alone proves neither. Keep event identity, availability and application policy separate.

### Q20.4. How do I recover after a checkpoint or a failed chunk?

Use the owning stream's documented v1 state, with compatible options, cursor and valid suffix. Bind source identity and output cursor externally. Compare batch and scalar/restart ledgers against an independent window scan, including ties, gaps and short history. Read [PIVOTS.md](PIVOTS.md) and the [structure surveillance program](../examples/market_structure_surveillance.go).

---

<a id="cusum-faq"></a>

## 21. CUSUM FAQ: Exact Mean-Shift Evidence, Gaps and Atomic Replay

<a id="q19a1-should-i-choose-cusum-hmm-pivots-doubleturn-or-candleshape"></a>

### Q21.1. Should I choose CUSUM, HMM, Pivots, DoubleTurn or CandleShape?

Use CUSUM for a sequential mean-deviation alarm against an explicit fixed
baseline. HMM filtering computes a posterior under a fitted transition/emission
model; pivots confirms strict local extrema; doubleturn detects a later strict
neckline crossing; candleshape measures one closed bar. DTW aligns complete
windows. CUSUM does not estimate the shift onset, infer a latent regime,
classify a candle pattern or produce a trade action. It can be an independent
diagnostic input after aligning actual availability.

<a id="q19a2-what-units-and-parameter-values-should-i-choose"></a>

### Q21.2. What units and parameter values should I choose?

Center and Scale must be in the same units as x; Scale is finite and strictly
positive. Allowance k >= 0 and Threshold h > 0 are dimensionless and finite.
`Options{}` is invalid, and no default baseline or automatic calibration is
supplied. Use prior admitted training observations, with explicit estimator
and cutoff; never fit using the monitored holdout. Under an independent
unit-variance Gaussian shift model k=delta/2 is a likelihood-ratio motivation,
not a universal setting. Threshold h is an evidence level, not a p-value.
Measure false alarms, censored run length, shift delay and coverage with the
actual reset policy. Changing options starts a new stream.

<a id="q19a3-why-is-a-finite-difference-not-enough-to-certify-normalization"></a>

### Q21.3. Why is a finite difference not enough to certify normalization?

`(x-Center)/Scale` must round once from the exact represented-input quotient.
A direct intermediate subtraction may overflow or round inexactly. With
x=MaxFloat64, Center=-MaxFloat64 and Scale=MaxFloat64, the answer is 2.
Dividing x and Center separately is not equivalent because it introduces two
roundings. CUSUM uses certified direct operations or fixed 35-word exact
magnitudes, quotient remainder and nearest-even rounding. Underflow to zero
is allowed; only an infinite rounded z is a normalization ErrRange. See
[the fixed-width proof](CUSUM.md#exact-arithmetic-design).

<a id="q19a4-can-i-replace-the-recurrence-by-sequential-additions-kahan-summation-or-a-tolerance"></a>

### Q21.4. Can I replace the recurrence by sequential additions, Kahan summation or a tolerance?

No. The contract rounds z first and then each complete expression P+z-k and
N-z-k once, using the previous stored binary64 sums. Two rounded additions,
extra persistent compensation or a tolerance at h changes the ABI and may
create a different event/reset sequence. Only a certified exact intermediate
may be reused. A negative candidate is clipped to +0 without an overflow
failure; infinite nonnegative candidates fail before threshold comparison.
Both accumulators are reset after either event; `Score` is the rounded
pre-reset candidate, not clamped to h. Per-step correct rounding is not an
unrounded sum over the entire history.

<a id="q19a5-why-does-a-missing-observation-reset-the-detector-and-can-i-remove-it"></a>

### Q21.5. Why does a missing observation reset the detector, and can I remove it?

A false mask consumes one absolute index, ignores arbitrary payload including
NaN/Inf and resets both accumulators. It emits nothing. A measured zero with
true mask participates in the normal recurrence; it is not a reset or a
missing record. Compacting gaps changes index identity and evidence history.
A true non-finite row is ErrValue and remains unconsumed. A nil mask admits
all rows; a non-nil mask must match length even if empty. CUSUM does not infer
sessions, timestamps or missing intervals. If source data have irregular gaps,
construct the explicit grid and mask externally.

<a id="q19a6-why-do-i-get-no-events-even-when-finalpositive-is-nonzero"></a>

### Q21.6. Why do I get no events even when Final.Positive is nonzero?

An event occurs only when a rounded candidate reaches or exceeds h. Subthreshold
evidence remains in `Result.Final`; it is not published as an event. Silence
may mean no sustained shift was detected, a high threshold, or resets due to
missing slots. It is not proof of stationarity. `Analyze`, `AnalyzeStandardized`
and `PushBatch` produce a non-nil `*Result` with a non-nil empty Events on
successful silence; `Detect` returns a non-nil empty slice. Any error returns
nil batch output. `Result.IsNil` checks pointer presence, not validity or event
count. `Clone` independently copies the event slice and Final.

<a id="q19a7-what-is-the-difference-between-push-and-pushbatch-after-a-late-error"></a>

### Q21.7. What is the difference between Push and PushBatch after a late error?

Scalar Push commits one slot at a time; earlier successful calls remain
committed. On failure it returns zero Event, false and error without changing
Next or either sum. PushBatch scans a private state copy and publishes nothing
until the whole chunk passes, including the final context check. A late valid
NaN rejects even events computed on earlier rows of that chunk. Fix the bad
row and retry the full rejected chunk, not just the last row. No partial output
or hidden event log is retained. See [the complete retry program](CUSUM.md#61-atomic-chunk-retry-and-continuation).

<a id="q19a8-why-was-an-edited-checkpoint-rejected-can-both-sums-be-positive"></a>

### Q21.8. Why was an edited checkpoint rejected? Can both sums be positive?

State version must be 1, saved Options valid, Next nonnegative, both sums
finite and in [0,h), and both zero if Next=0. Both positive is legitimate
(e.g. k=0,h=4,z=[2,-1] produces P=N=1). Signed zeros are canonicalized.
Restore compares canonical saved options with those of its configured
receiver. NewFromState checks structural invariants against the saved
options themselves, not an independently expected configuration. A damaged
state yields ErrState, not ErrOption. A nil or zero Stream cannot be initialized
with Restore; use New or NewFromState. Snapshot on that receiver is State{}
(version 0), not a valid checkpoint.

<a id="q19a9-why-can-nextmaxint64-be-restored-but-not-pushed"></a>

### Q21.9. Why can Next==MaxInt64 be restored but not pushed?

It represents an exhausted but structurally valid counter. Both valid rows and
gaps would require an unrepresentable next index, so Push returns ErrRange
before payload inspection. A zero-length admitted PushBatch consumes no slot
and can succeed. Preserve exact int64 indices through storage; JSON decoding
into float64 or JavaScript Number can lose high integer bits. Store float
fields with binary64 bits or round-trip precision. Check source, calibration,
ABI and committed output cursor in an authenticated caller-owned envelope.
Transactionality of numerical state is not exactly-once delivery or history
authentication.

<a id="q19a10-which-error-wins-and-is-cancellation-an-atomic-failure"></a>

### Q21.10. Which error wins, and is cancellation an atomic failure?

Fresh batch: nil/already canceled context, then invalid options, then shape,
then row failures in ascending order. PushBatch checks context, receiver, shape
and then rows. Each row checks index capacity before mask/payload, and both
candidate ranges before crossing. Context is polled at admission, every 256
rows and before publication, including empty input. It is cooperative; a row
error between polls is not superseded by a future context check. All failures
return nil batch output; failed PushBatch does not mutate its receiver. Use
errors.Is for ErrInput, ErrOption, ErrShape, ErrValue, ErrRange, ErrState and
context errors. See [the error table](CUSUM.md#4-admission-errors-and-publication).

<a id="q19a11-how-do-i-combine-cusum-with-returns-forecast-errors-and-confirmed-price-features"></a>

### Q21.11. How do I combine CUSUM with returns, forecast errors and confirmed price features?

`series.LogReturns` accepts finite positive contiguous prices, no mask input.
Preserve Values/Valid, compute runs independently across missing quotes and
reinsert unavailable return slots in the grid. Freeze scale/center on earlier
training data in matching units; avoid an ATR in raw price units for fractional
returns. A forecast issued at i with a horizon H contributes a loss only when
its target actually matures, possibly later than i+H. An absolute-error Up alarm
can indicate deterioration but does not prove concept drift. Join CUSUM at
Event.Index mapped to publication time, morphology at finalized OHLC, pivots
at KnownAt and doubleturn at BreakAt. Intersect compatible cohorts and report
paired held-out losses separately from alarm metrics. See [the tutorial](TUTORIAL.md#cusum-foundations).

<a id="q19a12-what-must-i-benchmark-and-verify"></a>

### Q21.12. What must I benchmark and verify?

Separate ordinary scalar, gap, exact-wide and dense-event batch regimes;
include allocation counts for a million-row silent/frequent/complex-scale
batch. O(1) scalar time/workspace is for fixed binary64, not a constant cycle
count. Successful Push has no internal heap allocation; `Detect` can be
allocation-free on silence, while structured results have a header and emitted
events require O(e) storage. Benchmark storage/serialization separately. Test
rational rounding at both stages, extrema/subnormals/ties, dual resets,
absolute indices, all split points, rollback, source ownership, cancellation,
nilability and future-suffix invariance through the public API. Measure >=92%
statement coverage per instrumented production file and overall; declarations
are N/A. Run `go test -race ./cusum`, vet, the pinned linter, five checked
examples and `go run ./examples/verify.go -only quality -repeat`. See
[verification commands](CUSUM.md#complexity-and-verification).

---

<a id="13b-ols-faq"></a>

<a id="faq-ols-faq"></a>

<a id="20-ols-faq"></a>

## 22. OLS FAQ

<a id="q201-why-do-i-need-ols-if-matrixsolveleastsquares-already-exists"></a>

### Q22.1. Why do I need `ols` if `matrix.SolveLeastSquares` already exists?

`matrix` solves a **given** rectangular linear system using pivoted QR.
`ols` defines the regression model around that solver: intercept semantics,
training-only feature scaling, rank gate, back-conversion to physical
coefficients, independent training SSE and a frozen `Model.Predict` API.

Use `stats` when you need moments or a stand-alone fitted feature transform,
`matrix` for general linear systems or reusable QR factors, and `ols` when a
response vector must be explained by a stable linear factor model. These
packages do not silently substitute for one another.

<a id="q202-why-does-fitdefault-center-features-even-though-standardize-is-false"></a>

### Q22.2. Why does `FitDefault` center features even though Standardize is false?

The explicit intercept basis is `design=[ones, x-trainingMean]` with unit
scales; this is a numerically useful *change of coordinates*, not a change of
the class of affine models. `ols` restores the physical intercept via
`b=thetaIntercept-sum(trainingMean[j]*beta[j])`. Disabling `Standardize`
disables population scaling but **does not disable intercept centering**.

When `NoIntercept=true`, centering is completely forbidden. With
`Standardize=true` the design is `x/trainScale` and the returned intercept is
exactly positive zero. This prevents the hidden-constant defect of fitting
`x-mean` while publicly advertising an origin-constrained model.

<a id="q203-why-did-predict-return-2999999999999999-for-an-exact-line"></a>

### Q22.3. Why did `Predict` return `2.999999999999999` for an exact line?

Because Householder QR, coefficient back-conversion and FMA calculations
round in IEEE-754 `float64`. A few ULPs of error are normal; the exact
mathematical line `y=1+2*x` does not imply bit-identical computed predictions.

For a fixture with expected value `3`, write a scale-aware check such as:

```go
const tolerance = 1e-12
if math.Abs(predicted[0]-3) > tolerance*math.Max(1, math.Abs(3)) {
    t.Fatalf("prediction %.17g not close to 3", predicted[0])
}
```

The test snippet assumes an existing `predicted` slice, `t *testing.T`, and
`math` import. **Do not round internal coefficients**, weaken the QR solver,
or alter an exact `NoIntercept`/rank/ownership assertion to placate a bad
float-equality test.

<a id="q204-why-does-a-constant-or-duplicate-feature-return-errrankdeficient"></a>

### Q22.4. Why does a constant or duplicate feature return `ErrRankDeficient`?

OLS v0.1 requires **full numerical column rank**. Duplicate predictors do
not identify separate coefficients; a constant predictor alongside an
intercept duplicates the ones column. `stats.UnitScaleConstant` sets scale
one for a constant predictor but does not erase the column, so the QR solver
correctly rejects the deficient design.

Fix the **caller feature schema** deliberately, then refit if appropriate.
Do not silently drop a predictor, introduce a pseudoinverse, or reduce the
rank tolerance until a dependent model produces coefficients. A nonzero
constant *without* an intercept can be a valid rank-one predictor.

<a id="q205-why-are-conditionestimate-and-residualsumsquares-not-p-values"></a>

### Q22.5. Why are `ConditionEstimate` and `ResidualSumSquares` not p-values?

`ConditionEstimate` measures the induced 1-norm condition estimate
`kappa_1(R)` of the **transformed QR triangular factor**; standardizing
features changes that diagnostic. It is not the spectral condition of raw X,
a coefficient error bound, or proof of statistical independence.

`ResidualSumSquares` is `sum((y_i-Predict(x_i))²)` on **training data** in
response units squared, not an RMS error, holdout score, or significance
test. Financial and industrial data may be autocorrelated or
heteroskedastic; OLS intentionally does not invent IID Gaussian t/F tests,
p-values, or confidence intervals.

<a id="q206-can-i-standardize-test-data-again-before-calling-predict"></a>

### Q22.6. Can I standardize test data again before calling `Predict`?

No. `FitStandardized` learned training means and population scales
(`DDOF=0`) once. It then converted slopes and intercept back to physical
units. `Model.Predict` already expects the **original feature units** and
the exact training column order. Independently normalizing or refitting on
test data changes the model and leaks future information into inference.

A 0-row inference matrix with the trained number of columns is valid and
returns a **non-nil empty** prediction slice; a different feature count is
`ErrShape`. Input matrices must remain unchanged during each prediction.

<a id="q207-can-i-mutate-fitresultmodel-a-coefficient-slice-or-input-matrix"></a>

### Q22.7. Can I mutate `FitResult.Model`, a coefficient slice, or input matrix?

The exported `FitResult` fields are caller-owned metadata. Replacing
`result.Model` does not mutate the previously retained `*ols.Model`.
`Coefficients()` returns a detached slope slice; editing it cannot affect
predictions. `Predict()` returns a new output slice per call. On the other
hand, mutating a passed `matrix.Dense` or a write-through `matrix.View`
while a `Fit`/`Predict` call is reading it is unsupported; an immutable
Model is not a snapshot transaction over caller data.

`(*ols.FitResult).IsNil()` checks the receiver pointer only. A non-nil
zero-value result is still present; check the error returned by `Fit` to
establish training success. Nil `Model.Predict` returns `ErrNilInput`, while
nil `Model.Coefficients` returns `(nil,0)` because it has no error result.

<a id="q208-what-happens-if-all-inputs-are-finite-but-sse-overflows"></a>

### Q22.8. What happens if all inputs are finite but SSE overflows?

An individual residual near `1e200` is finite, but its square may exceed
`math.MaxFloat64`. `ols` uses a scaled sum-of-squares accumulator so it does
not falsely overflow on intermediate squaring; if the **required final SSE**
cannot be represented, Fit returns `nil, ErrOverflow`. Failing Fit never
publishes a partial model, and a canceled Predict never publishes a partial
prediction slice.

<a id="q209-what-is-the-public-validation-and-cancellation-order"></a>

### Q22.9. What is the public validation and cancellation order?

`Fit`: context → RankTolerance → nil/typed-nil → shape/count → finite input
cells → QR rank → coefficient/SSE computation. A canceled context takes
precedence over invalid options, and invalid options precede data reads.
Use `errors.Is(err, ols.ErrRankDeficient)`, not string comparisons;
wrapped QR/stats roots remain available to `errors.Is`. Cancellation is
cooperative, including after the non-context-taking stats fitter returns.

<a id="q2010-which-realistic-regression-scenarios-are-included"></a>

### Q22.10. Which realistic regression scenarios are included?

Five executable `// Output:` examples cover a 24-month CAPM beta and alpha
with a stress scenario, a 24-point industrial sensor calibration, a strict
zero-origin two-channel charging model, rank-deficient duplicate telemetry
with caller-driven schema correction, and a chronological six-day holdout
for energy-load forecasting. Their data are **synthetic**, not live feeds.
See [`OLS.md`](OLS.md), [`ols/doc.go`](../ml/ols/doc.go), and
[`ols/example_test.go`](../ml/ols/example_test.go) for the proofs and real API.

---

<a id="13c-ridge-faq"></a>

<a id="faq-ridge-faq"></a>

<a id="21-ridge-faq"></a>

## 23. Ridge FAQ

<a id="q211-when-should-i-use-ridge-rather-than-ols-or-a-raw-matrix-qr-solve"></a>

### Q23.1. When should I use `ridge` rather than `ols` or a raw matrix QR solve?

Use `ols` when the unregularized linear factor model is identifiable under its full-column-rank contract. Use `ridge` when your **explicit modeling decision** is to control slope magnitude and accept shrinkage bias, especially with duplicated/correlated predictors or `p>n`. Use `matrix.SolveLeastSquares` for a general rectangular least-squares system that already has its design and RHS and does not need a regression-specific training transform or public objective diagnostics.

The canonical Ridge objective is **`SSE/(2*n) + Lambda/2*sum(theta_j²)`**. `Lambda` must be finite and strictly positive. `Lambda=0` returns `ridge.ErrInvalidOption`; it does not invoke OLS. The package does not choose Lambda, cross-validate, compute p-values or provide a statistical uncertainty model.

<a id="q212-which-api-fits-my-data-and-what-does-the-lambda-argument-mean"></a>

### Q23.2. Which API fits my data, and what does the Lambda argument mean?

| Need | Call | Important contract |
| --- | --- | --- |
| Affine, original feature units | `ridge.FitWithLambda(ctx,X,y,lambda)` | Penalize only physical slopes; intercept is free |
| Affine, population-scaled predictors | `ridge.FitStandardized(ctx,X,y,lambda)` | Penalize optimization slopes theta; return physical beta |
| Physical zero-origin calibration | `ridge.FitThroughOrigin(ctx,X,y,lambda)` | Intercept exactly +0; no centering |
| Zero-origin with balanced predictors | `ridge.FitThroughOriginStandardized(ctx,X,y,lambda)` | Scale-only, no implicit offset |
| Custom relative QR cutoff | `ridge.Fit(ctx,X,y,ridge.Options{Lambda: ..., RankTolerance: ...})` | Positive Lambda remains mandatory |

These are wrappers over the one canonical `Fit`. None performs automatic hyperparameter selection or changes the penalty when a solve fails. In particular, a standardized `theta` and the physical `beta` differ: `theta_j=beta_j*trainingScale_j`. Therefore the same numeric Lambda does not define an equivalent objective with `Standardize=true` versus false.

<a id="q213-why-is-the-intercept-never-penalized"></a>

### Q23.3. Why is the intercept never penalized?

The affine model is `y≈b+X*beta`. An intercept represents the output level when the selected feature reference is zero. Shrinking it with L2 would incorrectly pull that level toward zero. Ridge therefore creates **exactly p penalty rows**, with zeros in the intercept column, and puts `sqrt(n*Lambda)` only on slope diagonals. An original constant feature is **not the same as an intercept**: its slope remains penalized, and the explicit unpenalized intercept can absorb the constant level.

At `X=[-1,1]`, `y=[4,4]`, with any finite positive Lambda, the optimal intercept is `4`, both residuals vanish, and the slope is zero. This is a useful oracle for catching accidental intercept penalization.

<a id="q214-why-must-nointercept--standardize-be-scale-only"></a>

### Q23.4. Why must `NoIntercept + Standardize` be scale-only?

Centering would change the physical prediction law. If `z=(x-mean)/scale` and an apparently zero-intercept model fits `theta*z`, then in original units the output is `x*(theta/scale) - mean*(theta/scale)`: **the second term is a hidden intercept**. The origin-constrained mode must instead use `z=x/scale`, ensuring that `Predict([0,...,0])` returns exactly positive zero. The population scales (`DDOF=0`, `stats.UnitScaleConstant`) are learned only on training rows and are never fitted again during inference.

<a id="q215-why-can-a-correct-huge-lambda-coefficient-become--0-in-naive-qr"></a>

### Q23.5. Why can a correct huge-Lambda coefficient become `-0` in naive QR?

A safe `sqrt(n)*sqrt(Lambda)` prevents intermediate multiplication overflow, but it does **not** prevent loss of precision during `Qᵀ*y` in Householder QR. With `NoIntercept=true`, `X=[1,2]`, `y=[1,2]`, and `Lambda=1e100`, the exact optimum is `5/(5+2e100) ≈ 2.5e-100`. This is a representable, nonzero coefficient. If the augmented matrix is fed to QR in the naive row order `[1,2,sqrt(2*Lambda)]ᵀ`, subtracting large RHS components during a reflector can destroy the tiny projection, producing `-0`.

`ridge` protects this by constructing the canonical augmented model, then passing a **mathematically equivalent QR representation** that moves the *zero-response penalty rows first*, places slope columns before the optional intercept, and equilibrates columns by strictly positive divisors. If `P` is a row permutation, `C` a column permutation and `D` positive diagonal, the solver sees `P*A*C*D^-1` and `P*yAug`; the recovered canonical coefficients are `C*D^-1*gamma`. This is preconditioning, **not** a silent change of Lambda. Full mathematics and the independent oracles are documented in [`RIDGE.md`](RIDGE.md#21-why-the-qr-representation-needs-its-own-coordinate-system).

<a id="q216-does-strict-lambda0-guarantee-the-numerical-qr-solver-will-always-succeed"></a>

### Q23.6. Does strict Lambda>0 guarantee the numerical QR solver will always succeed?

No. The penalty establishes positive definiteness of the **exact slope Hessian**. With an intercept and at least one row, the exact augmented matrix has full column rank. But float64 can still underflow an extremely small penalty contribution or fail the QR relative rank cutoff. `RankTolerance=0` selects the `matrix` solver's dimension-dependent automatic cutoff; positive tolerances are relative to the pivoted QR diagonal of the *equilibrated* system. A numerical rank failure returns `ErrRankDeficient` (also matching `matrix.ErrRankDeficient` when reported by that dependency). Never decrease tolerance or increase Lambda automatically to make a test pass.

<a id="q217-can-ridge-fit-pn-or-duplicated-columns"></a>

### Q23.7. Can Ridge fit `p>n` or duplicated columns?

Yes, when the augmented QR rank is accepted. The original `n × p` matrix may be wide or have repeated columns; the additional `p` diagonal penalty rows make the regularized slope problem algebraically identifiable. `ridge` does **not** drop duplicates, expose a pseudoinverse, or change into OLS. For perfectly duplicated inputs and equal penalty weights, the exact optimum assigns equal slopes in the matching symmetric coordinates. Unit-scale constant features remain present and penalized, not silently discarded.

<a id="q218-how-should-i-interpret-residualsumsquares-penalty-and-objective"></a>

### Q23.8. How should I interpret `ResidualSumSquares`, `Penalty`, and `Objective`?

`ResidualSumSquares` is **unscaled** original-unit training SSE. `Penalty` is the already-normalized term `Lambda*sum(theta_j²)/2` in training optimization coordinates; it never includes the intercept. `Objective` equals `ResidualSumSquares/(2*n) + Penalty`. With `Standardize=false`, `theta=beta`; otherwise use the learned training scales to interpret the implicit penalty. The public `Coefficients()` method returns original-unit beta, so recomputing penalty from its output after standardized training is generally **wrong**.

A low training Objective is not a cross-validated loss, holdout MAE, confidence interval, or portfolio-risk guarantee. For a performance claim, measure an independent, suitably ordered validation dataset with exactly the same frozen model and feature schema.

<a id="q219-how-do-i-choose-lambda-without-leaking-future-information"></a>

### Q23.9. How do I choose Lambda without leaking future information?

This package deliberately has no automatic selection policy. In financial, industrial and temporal settings, define training/validation splits **in time order** and choose Lambda using a separate application-controlled sweep. Fit population means/scales only on the candidate's training fold; compute validation error using physical heldout features and the fitted `Model.Predict`. For the final model, refit on the intended training period with the selected explicit Lambda, then test once on untouched evaluation data. A good result for a synthetic fixture is not evidence of performance on live measurements.

<a id="q2110-what-do-empty-batches-nil-receivers-and-typed-nils-mean"></a>

### Q23.10. What do empty batches, nil receivers, and typed nils mean?

A successful fit returns a non-nil `*ridge.FitResult` implementing `core.Nilable`. `(*FitResult)(nil).IsNil()` is true, including behind an interface; `(&FitResult{}).IsNil()` is false because this tests pointer **presence**, not training success. Nil `(*Model).Coefficients()` returns `(nil,0)`, while nil or unfitted `Model.Predict` returns `ErrNilInput`. `Predict` accepts a detached, non-nil empty result for a `0 × trainedFeatureCount` matrix; an incompatible feature width returns `ErrShape`. A nil context produces `ErrInvalidOption`; cancellation preserves `ctx.Err()`.

<a id="q2111-what-is-the-failure-order-and-can-an-output-be-partially-returned"></a>

### Q23.11. What is the failure order, and can an output be partially returned?

`Fit`: context → Lambda and rank options → nil/typed-nil → shape/checked allocation → entire input finiteness → transformation/QR rank → physical coefficients/SSE/Penalty/Objective. `Predict`: context → model/matrix presence → shape/size → *all* input finiteness → row calculation. `ErrNonFinite` means an invalid source observation; `ErrOverflow` means unrepresentable derived arithmetic or size. Matrix/stats root causes remain available via `errors.Is` when wrapped.

Both APIs return **nil output on error**, not partially filled results. Neither retains or mutates caller-owned training matrices. Do not mutate a matrix during either training or inference; successful Model inference can be called concurrently with stable inputs and independent per-call buffers.

<a id="q2112-what-real-world-scenarios-and-numeric-oracles-are-executable"></a>

### Q23.12. What real-world scenarios and numeric oracles are executable?

Six deterministic `// Output:` examples model a chronological multi-factor portfolio holdout plus macro stress tests, 64-channel optical spectroscopy trained on only ten mixtures, AR(12) monthly energy demand against a seasonal-naive baseline, strict-zero dosimetry with an illustrative alarm threshold, the inability to identify 32 channel sensitivities from a single observation, and nonzero extreme-Lambda coefficients. All data are **synthetic engineering fixtures**, not market feeds or certified safety measurements. The independent test suite also checks correlated factors, wide systems, large Lambda with and without intercept, `Lambda=math.MaxFloat64`, original-unit predictions, and `core.Nilable`.

For the precise contract, see [`RIDGE.md`](RIDGE.md), [`ridge/doc.go`](../ml/ridge/doc.go), [`ridge/example_test.go`](../ml/ridge/example_test.go), and the runnable [`examples/ridge/main.go`](../examples/ridge/main.go) scenario.

---

<a id="13d-pca-faq"></a>

<a id="faq-pca-faq"></a>

<a id="22-pca-faq"></a>

## 24. PCA FAQ

<a id="q221-why-does-pca-reject-thinsvd-instead-of-silently-running-the-covariance-solver"></a>

### Q24.1. Why does PCA reject `ThinSVD` instead of silently running the covariance solver?

`ThinSVD` is a reserved, **unimplemented PCA solver selection**. `pca.Fit` returns `ErrUnsupportedSolver` before reading matrix data, even though `matrix.SVD` is now available as a separate decomposition API. A covariance eigensolver squares the conditioning burden and cannot be relabeled direct SVD. Use `CovarianceEigen` only when its numeric acceptance and validation requirements are appropriate; there is no hidden fallback or automatic PCA integration.

<a id="q222-how-are-components0-and-ranktolerance0-interpreted"></a>

### Q24.2. How are `Components=0` and `RankTolerance=0` interpreted?

`Components=0` retains all **detected numerical-rank** directions. `RankTolerance=0` selects `epsilon*max(n,d)` relative to the **covariance eigenvalue spectrum**. If a caller explicitly requests more directions than the detected rank, the result is nil with `ErrRankDeficient`. A smaller threshold does not magically restore information lost when forming covariance.

<a id="q223-does-the-results-explained-variance-ratio-sum-to-one"></a>

### Q24.3. Does the result's explained-variance ratio sum to one?

Only when the retained eigenvalues account for the full accepted nonnegative covariance trace, within floating-point rounding. The denominator always uses the **complete accepted spectrum**. For `k<rank`, a positive omitted tail means the sum of published ratios is below one. Do not renormalize truncated ratios or treat high training variance retention as proven holdout reconstruction quality.

<a id="q224-why-do-i-get-errnotconverged-or-errnumerical-for-apparently-simple-data"></a>

### Q24.4. Why do I get `ErrNotConverged` or `ErrNumerical` for apparently simple data?

These errors describe **different** failures. `ErrNotConverged` means Jacobi exhausted the configured rotation budget; `errors.Is(err,matrix.ErrMatrixEigenFailed)` also remains true. `ErrNumerical` means the returned covariance/eigenpairs fail PSD, symmetry, orthogonality or equation-residual acceptance. A very loose `EigenTolerance` can let Jacobi stop prematurely but **cannot** relax the independent PCA publication check. Never suppress either error or clip all negative eigenvalues.

<a id="q225-why-does-transform-not-center-each-incoming-test-batch"></a>

### Q24.5. Why does Transform not center each incoming test batch?

Re-centering changes the coordinate origin and introduces holdout leakage. `Model.Transform(ctx,x)` uses **only** the fitted population parameters (if enabled) plus the independent frozen two-part covariance center in prepared coordinates. A single out-of-range observation must retain a nonzero score rather than being translated to zero because its one-row batch mean equals itself.

<a id="q226-is-components-a-writable-view-is-fitresultisnil-a-fit-status-check"></a>

### Q24.6. Is `Components()` a writable view? Is `FitResult.IsNil()` a fit-status check?

No. `Components()` returns a detached `d×k` matrix whose mutation cannot change the fitted model. `FitResult.IsNil()` satisfies `core.Nilable`: a nil receiver is absent, while `&pca.FitResult{}` is present but unfitted. Check `Fit`'s error and the `Model` returned on success. Concurrent read-only inference on the same fitted model is safe because each call owns its workspace; caller mutation of input matrices during calls is not.

<a id="q227-how-do-i-use-pca-for-industrial-spe-or-hotelling-t²-alerts"></a>

### Q24.7. How do I use PCA for industrial SPE or Hotelling T² alerts?

Compute residuals from the frozen model, then independently calibrate a domain-specific threshold using **healthy validation data excluded from Fit**. Equal physical units permit an unweighted physical-unit SPE; mixed units require justified scaling or a single-channel diagnostic. The current `pca` package **does not** publish `SPE`, `T²`, threshold fitting, Nelson-Siegel estimation, anomaly root-cause attribution or automatic safety decisions. Do not mistake a demonstration's calibrated engineering threshold for a certified alarm limit.

<a id="q228-how-should-i-interpret-repeated-eigenvalues-very-high-condition-numbers-or-rotation-limits"></a>

### Q24.8. How should I interpret repeated eigenvalues, very high condition numbers, or rotation limits?

Signs are canonicalized by the first maximum-absolute coordinate, but repeated eigenspaces permit rotations of the entire basis. Compare projectors only across **completely retained** degenerate subspaces. Covariance rank is more fragile than direct SVD for nearly dependent features; do not force a full-rank result with a smaller tolerance. `MaxRotations=0` means checked `50*d*d` Jacobi rotations, not sweeps. The underlying `matrix.EigenSym` has no context-aware internal cancellation hook.

<a id="q229-can-i-use-pca-with-constant-features-or-interpret-all-zero-rank-outputs-as-valid"></a>

### Q24.9. Can I use PCA with constant features, or interpret all zero-rank outputs as valid?

Without standardization, a constant feature is allowed if other columns provide positive total covariance variance; its centered contribution vanishes. With `Standardize=true`, `stats.RejectConstant` rejects **any exactly constant training column** through `ErrZeroVariance`, rather than silently removing it. A constant *entire* training batch is also `ErrZeroVariance`. A nonzero spectrum can still have no eigenvalue above an excessively high user rank cutoff: this is `ErrRankDeficient`, not an acceptable zero-column fitted Model. No successful Fit publishes a `Model` with `k=0`.

<a id="q2210-how-should-i-select-k-and-compare-alternative-pca-models-without-leakage"></a>

### Q24.10. How should I select k and compare alternative PCA models without leakage?

Fix the chronological/entity partition first. Fit means, scales and eigenvectors on **training rows**; choose `k`, rank policy and application-specific thresholds using only training and designated calibration/validation data, then keep an untouched final holdout for reporting. A high in-sample `ExplainedVarianceRatio` is not proof of good holdout reconstruction, anomaly detection recall or future yield-curve forecasting. Compare model variants in the same feature units and against a training-only baseline.

<a id="q2211-how-does-physical-residual-energy-differ-from-the-models-training-residual"></a>

### Q24.11. How does physical residual energy differ from the model's training residual?

`FitResult.ReconstructionResidual` is a **single Frobenius norm over all training rows in prepared coordinates**, not a per-observation SPE. `Model.Reconstruct(ctx,observations)` returns **original-unit** approximations. For a standardized model, summing raw squared differences between original and reconstructed columns produces a **physical-unit weighted mixture**, not automatically the standardized training objective. `Model` intentionally exposes no public scale snapshot; if a downstream score needs a dimensionless metric, define and freeze a separate, audited weighting policy. For equal-unit sensor channels an original-unit SPE is meaningful once calibrated separately.

<a id="q2212-does-a-pca-yield-curve-factor-represent-nelsonsiegel-level-slope-or-curvature"></a>

### Q24.12. Does a PCA yield-curve factor represent Nelson-Siegel level, slope, or curvature?

Not automatically. PCA eigenvectors diagonalize **sample covariance** for the selected maturities and observation window. Their signs are fixed for display, but economically named level/slope/curvature interpretations require inspecting maturity loadings and checking stability on holdout curves. Nelson-Siegel uses a separate parametric yield-curve model, which `pca` does not fit; PCA scores also do not predict tomorrow's yields.

<a id="q2213-what-must-i-validate-before-admitting-pca-to-a-production-analytics-pipeline"></a>

### Q24.13. What must I validate before admitting PCA to a production analytics pipeline?

Use the exact repository toolchain; check `go test ./pca -count=1`, `go test -race ./pca`, `go test ./...`, `go vet ./...`, and `golangci-lint run`. Independently test extreme covariance construction, residual identities, repeated-subspace projectors, holdout-only evaluation, and numeric error classification through `errors.Is`. Benchmark **real** dependencies, not a compatibility stand-in. See [`PCA.md`](PCA.md) for the full API and [`pca/example_test.go`](../ml/pca/example_test.go) for executable workflows.

<a id="q2214-why-can-an-accurate-covariance-still-produce-incorrectly-centered-scores"></a>

### Q24.14. Why can an accurate covariance still produce incorrectly centered scores?

A single `float64` mean cannot always encode the training origin used by
`matrix.Covariance` to accumulate stable moments. For `base=2^450` and
`next=Nextafter(base,+Inf)`, the exact center is `base+g/2` where `g=next-base`.
Correct one-component scores are `[-g/2,+g/2]`; naive subtraction of a rounded
mean instead produces `[0,g]`. The fitted PCA model stores a first-row anchor
and high/low exact binary mean displacement **of the prepared training matrix**,
separately from the original-unit population-standardizer parameters.
`Transform`, `InverseTransform`, and the training residual use that frozen origin;
there is no refit or recentering on a future batch. This stabilizes the model
coordinate system, not the underlying covariance eigensolver's approximation.

<a id="q2215-why-does-an-overflowing-raw-infinity-norm-not-imply-pca-overflow"></a>

### Q24.15. Why does an overflowing raw infinity norm not imply PCA overflow?

The raw absolute row sum of covariance entries is an internal scale diagnostic,
not a published PCA eigenvalue. A rank-one covariance can have a finite leading
eigenvalue near `1.608e308` even though one absolute row sum exceeds
`MaxFloat64`. PCA validates the original covariance, scales every entry by
an exact binary exponent, computes the norm and Jacobi decomposition in bounded
coordinates, and restores each eigenvalue with `math.Ldexp`. It still returns
`ErrOverflow` for a genuinely unrepresentable required eigenvalue. This
correction does not weaken PSD acceptance, rank selection, eigenpair equations,
or the `ErrUnsupportedSolver` policy for `ThinSVD`.

---

<a id="13s-lstm-faq-ifgo-inference-masking-and-streaming-replay"></a>

<a id="faq-lstm-faq-ifgo-inference-masking-and-streaming-replay"></a>

<a id="23-lstm-faq-ifgo-inference-masking-and-streaming-replay"></a>

## 25. LSTM FAQ: IFGO Inference, Masking and Streaming Replay

<a id="q231-when-should-i-use-lstm-and-what-is-it-actually-predicting"></a>

### Q25.1. When should I use `lstm`, and what is it actually predicting?

Use `lstm` to compute **deterministic hidden features** from a single frozen,
previously trained, one-direction LSTM layer. The package does **not** train
an LSTM, supply its parameters, decode event categories, estimate failure
probabilities, or predict future values by itself. A supervised output head,
loss function, calibration, feature normalization, and decision thresholds
are separate application responsibilities.

Choose the simpler contract when possible: `arima` for an explicit fixed-order
conditional mean forecast, `gjrgarch` for asymmetric conditional variance,
`hmm` for typed probabilistic regimes, `pca` for static orthogonal projection,
or `dtw` to align two existing sequences. LSTM is appropriate only when a
trained recurrent representation has established value on a chronological
holdout under the correct feature schema.

<a id="q232-which-gate-order-can-be-passed-to-import"></a>

### Q25.2. Which gate order can be passed to `Import`?

**Exactly `i, f, g, o`**, the PyTorch single-layer gate order:

```text
Input [4H,D]       Recurrent [4H,H]      Bias [4H]
rows [0,H)     -> input gate  i -> sigmoid
rows [H,2H)    -> forget gate f -> sigmoid
rows [2H,3H)   -> candidate   g -> tanh
rows [3H,4H)   -> output gate o -> sigmoid
```

Some exported neural formats use another order. Do not pass them unchanged:
a shape-compatible gate permutation can produce plausible but mathematically
wrong hidden vectors with no validation error. The external exporter must
translate and independently verify its exact ABI before numerical import.

<a id="q233-why-is-there-only-one-bias-not-pytorchs-two-bias-vectors"></a>

### Q25.3. Why is there only one `Bias`, not PyTorch's two bias vectors?

`Weights.Bias` holds an **already-combined** `4H`-vector:

`Bias[k] = bias_ih_l0[k] + bias_hh_l0[k]`.

`lstm` does not perform this translation, distinguish two bias sources, or
import PyTorch checkpoint objects. Even when one source bias is zero, supply
the full nonnil `Bias` array. A missing Bias is `ErrNilInput`; an incorrectly
sized nonnil Bias is `ErrShape`. The combined vector is copied and checked
for NaN/Inf during `Import`.

<a id="q234-what-is-the-correct-shape-of-tensor3-and-state"></a>

### Q25.4. What is the correct shape of `Tensor3` and `State`?

Input `Tensor3` is **batch-first** `[B,T,D]`, and its flat address is
`(b*T+t)*D+d`. A returned sequence has `[B,T,H]`. `Final.Hidden` and
`Final.Cell` each have shape `[B,H]`, tagged with `Final.ModelID`.

PyTorch's single-layer batched initial/final hidden-state tensors have
`[1,B,H]` shape; a trusted external adapter must remove the leading layer
dimension when building a Go `State`. It must not transpose batch and hidden
axes. `B>=1`, `D>=1`, and `T>=0`; feature count `D` must equal the imported
model's width. A zero-time tensor is valid and can have nil Data.

<a id="q235-what-does-lengthsnil-mean-can-i-infer-lengths-from-zero-filled-padding"></a>

### Q25.5. What does `lengths=nil` mean? Can I infer lengths from zero-filled padding?

`lengths=nil` means **all `T` steps in every batch row are valid**. A nonnil
mask has exactly `B` entries, and each `lengths[b]` is an integer in
`[0,T]`. The package never guesses a valid prefix from zero-valued samples:
zero is a legitimate temperature deviation, vibration component, or other
physical feature after calibration.

Supply explicit lengths when rows end early. A mask with wrong length or
out-of-range entries returns `ErrInvalidOption`, not a best-effort result.

<a id="q236-why-are-padded-resultsequence-cells-zero-instead-of-the-last-hidden-state"></a>

### Q25.6. Why are padded `Result.Sequence` cells zero instead of the last hidden state?

Padding is a **non-observation**, not an extra recurrent transition.
For `t>=lengths[b]`, both `h` and `c` remain unchanged; the optional
`Sequence.Data` entries are exactly positive zero. Repeating the last hidden
value would falsely turn missing time slots into valid step outputs.

Use `Result.Final.Hidden` and `.Cell` when you need the state after the last
valid step. Do not read the last row of `Sequence` as the final state when a
batch contains padding. `ReturnSequence=false` gives an entirely zero-valued
`Tensor3`, while Final is still published.

<a id="q237-why-does-a-nan-in-masked-padding-reject-the-entire-batch"></a>

### Q25.7. Why does a NaN in masked padding reject the entire batch?

Input validation covers **every element of `input.Data`**, not just active
steps. The mask changes the recurrence, not the validity of the supplied
payload. An invalid masked sample must not remain silently stored in an
otherwise successful inference record. `NaN`, `+Inf`, or `-Inf` in any
position returns `nil, ErrNonFinite`, even when that row's length is zero.

Fix data ingestion and source-quality gates upstream; do not use masking as
an excuse to accept corrupt serialized numeric payloads.

<a id="q238-what-happens-when-t0-or-one-row-has-lengthsb0"></a>

### Q25.8. What happens when `T=0` or one row has `lengths[b]=0`?

No gate step runs for that row. Both hidden and cell states remain equal to
its supplied initial state (or all zeros when `initial==nil`). For `T=0`,
`Sequence` has zero data length even when `ReturnSequence=true`, with tensor
shape `[B,0,H]`. For positive `T` but a zero-length row, its entire sequence
slice is exactly zero.

The **full input** still must pass dimensional, mask, and numeric validation.
A zero-time call does not authorize a wrong ModelID or malformed state.

<a id="q239-how-do-i-split-a-session-into-chunks-without-changing-its-result"></a>

### Q25.9. How do I split a session into chunks without changing its result?

Pass a successfully completed result to the next call:

```go
first, err := model.InferFinal(ctx, firstChunk, firstLocalLengths, nil)
if err != nil { return err }
next, err := model.InferChunk(ctx, secondChunk, secondLocalLengths, first, lstm.Options{})
if err != nil { return err }
_ = next.Final
```

This excerpt assumes variables are in scope and the containing function
returns `error`. `InferChunk` requires nonnil `previous` and uses **both**
`previous.Final.Hidden` and `previous.Final.Cell`; it does not reset the cell.

For global valid length `L`, chunk start `s`, and chunk width `C`, calculate
`localLength = min(C, max(0, L-s))` for **each** batch row. Reusing global
lengths on later chunks is incorrect. The same Go kernel with identical
ordered valid observations, ModelID and initial state yields **bit-identical**
full versus chunked hidden/cell values; independent PyTorch backends are a
separate numerical comparison, not this replay contract.

<a id="q2310-what-makes-a-checkpoint-compatible-with-a-model"></a>

### Q25.10. What makes a checkpoint compatible with a Model?

`State.ModelID` must exactly equal `model.ID()`. The fingerprint hashes a
version tag, D/H dimensions, and all normalized binary64 weight and bias
words in canonical row-major order. Imported negative zero is normalized to
positive zero for storage and hashing. A different ID yields
`ErrStateVersion` **before** the initial matrices are inspected.

A SHA-256 identity is not a digital signature or a provenance guarantee.
For production restart, authenticate the complete model artifact, fixed
feature schema, normalization policy, checkpoint content and external
source-offset mapping. Neither `ModelID` nor `InferChunk` authenticates a
transport stream.

<a id="q2311-does-an-overflowing-affine-combination-simply-saturate-sigmoid-to-1"></a>

### Q25.11. Does an overflowing affine combination simply saturate sigmoid to 1?

**No.** `sigmoid(1000)` may legitimately round to one for finite input;
`sigmoid(+Inf)` following an overflowed `Wx+Uh+b` is not a correct
inference step. The kernel uses fixed-order compensated reductions and
checks exceptional high-magnitude sums with exact rational arithmetic.
An exact magnitude above the largest finite binary64 returns `ErrOverflow`,
including a near-limit sum that would round back to a finite MaxFloat64.

Do not catch and replace `ErrOverflow` with zeros, 1s, or a fabricated
probability. Reassess the feature scales, imported weights and model
conditioning, and reject the failed inference atomically.

<a id="q2312-is-the-package-guaranteed-bitwise-identical-to-pytorch-cpu-double"></a>

### Q25.12. Is the package guaranteed bitwise identical to PyTorch CPU double?

No universal cross-framework bitwise guarantee is made. The weight layout
and mathematical recurrence match PyTorch's supported single-layer IFGO
configuration; different CPU kernels, summation orders and transcendental
implementations can legitimately differ in low bits. The included
`pytorch_golden_test.go` anchors a **specific synthetic reference** from
PyTorch **2.10.0+cpu**, `torch.float64`, single-layer, unidirectional,
`batch_first=true`, `.eval()`, deterministic algorithms enabled and MKLDNN
disabled, with **absolute tolerance `1e-12`** on a small conditioned batch.

A version/hash mismatch is not fixed by silently increasing test tolerance.
Keep the source fixture, architecture and backend recorded, and treat new
exports as a reviewed compatibility event.

<a id="q2313-why-is-there-no-python-export-script-or-parser-in-the-go-package"></a>

### Q25.13. Why is there no Python export script or parser in the Go package?

No Python runtime, checkpoint loader or PyTorch package is needed to run
or test `lstm`. The external reference data are **frozen Go literals**
with recorded generation environment; a separately implemented scalar
oracle in `package lstm_test` independently checks LSTM arithmetic.

To deploy another trained model, create a trusted, explicit adapter outside
the package that validates architecture, converts gate order/biases and
provides finite `matrix.Matrix` and `[]float64` values. Do **not** deserialize
arbitrary pickle data inside numerical inference or treat a file name as
weight identity.

<a id="q2314-what-do-errnilinput-errshape-errinvalidoption-errstateversion-errnonfinite-and-erroverflow-mean"></a>

### Q25.14. What do `ErrNilInput`, `ErrShape`, `ErrInvalidOption`, `ErrStateVersion`, `ErrNonFinite`, and `ErrOverflow` mean?

| Sentinel | Typical failure |
| :--- | :--- |
| `ErrNilInput` | Nil model, absent required weights/initial matrices, or nil Data with positive expected count |
| `ErrShape` | Wrong `[B,T,D]`/`[B,H]`/weights geometry, wrong Data length, or overflowing element-count product |
| `ErrInvalidOption` | Nil context, invalid mask size or per-row valid lengths |
| `ErrStateVersion` | Initial state has the wrong canonical ModelID |
| `ErrNonFinite` | A supplied weight, hidden/cell value, or input element (including padding) is NaN/Inf |
| `ErrOverflow` | Finite arithmetic operands produce an unrepresentable affine/cell/hidden outcome |

Callers must use `errors.Is`, not string comparisons. Context cancellation
returns `ctx.Err()`; a pre-canceled context is checked before input geometry.
Initial ModelID/shape/finiteness checks precede the full Data finite scan.
A failure returns **nil Result**; there is no usable partial batch or stream.
Lower-level `Matrix.At` read errors retain their own identity alongside
`ErrShape` via `errors.Join`.

<a id="q2315-what-does-resultisnil-actually-guarantee"></a>

### Q25.15. What does `(*Result).IsNil()` actually guarantee?

It implements the `core.Nilable` convention using only `return r==nil`.
It is safe on a typed-nil `*Result`, and does **not** inspect whether
`Final.Hidden`/`.Cell` exist or whether numerical output is valid. Infer
errors return nil result, but an independently constructed `&lstm.Result{}`
will report `IsNil()==false` and is not a successful computation artifact.
Always inspect the returned `error` before using results.

<a id="q2316-can-one-imported-model-serve-many-goroutines"></a>

### Q25.16. Can one imported Model serve many goroutines?

Yes: `Import` deeply copies the weights, and `Infer` allocates its own
workspace per call, without mutable global caches or locks. Concurrent
read-only inference against stable, caller-owned inputs and initial states
is supported. It is **not** safe for the caller to write an input slice,
state matrix, or previous `Result.Final` while a goroutine is reading it.
Successful results are detached; later caller-side mutations cannot change
the Model or future calls. A model fingerprint does not implement a lock.

<a id="q2317-why-is-returnsequencefalse-not-a-zero-allocation-call"></a>

### Q25.17. Why is `ReturnSequence=false` not a zero-allocation call?

It avoids the optional `[B,T,H]` output buffer but still creates detached
`[B,H]` hidden and cell matrices and per-call working state. There are no
regular **per-timestep** heap allocations in the recurrent kernel; there
can be allocations per invocation, and exceptional exact-rational overflow
rescue also allocates. Import copies weights once via `Matrix.At`; the hot
loop reads private contiguous slices instead of dispatching matrix methods.

Measure your own workload with `go test -run '^$' -bench BenchmarkInfer -benchmem ./lstm`;
use realistic B/T/D/H and compare both sequence policies. Avoid concluding
"zero allocations" from a single favorable benchmark shape.

<a id="q2318-how-should-i-connect-lstm-to-series-stats-and-other-models"></a>

### Q25.18. How should I connect LSTM to `series`, `stats` and other models?

Validate timestamp spacing and choose complete windows using `series`
*before* forming the row-major tensor. Fit feature scaling on the training
split only (for example with the immutable `stats` standardizer) and reuse
**exactly that** feature order, units and transformation on holdout/live
observations. LSTM accepts only finite numeric vectors; it does not inspect
`series.Valid`, auto-handle missing grid slots, or fit a Standardizer.

Keep the downstream trained head and alarm policy external. Compare against
ARIMA/HMM/linear baselines on chronological holdout, and audit false alarms
before taking automated production action. For the complete bridge, read
[`LSTM.md`](LSTM.md), the [Tutorial LSTM walkthrough](TUTORIAL.md#11t-lstm-foundations-frozen-ifgo-inference-and-masked-streaming)
and [`lstm/example_test.go`](../ml/lstm/example_test.go).

---

<a id="13h-rng-faq-replay-ownership-and-numeric-safety"></a>

<a id="faq-rng-faq-replay-ownership-and-numeric-safety"></a>

<a id="24-rng-faq-replay-ownership-and-numeric-safety"></a>

## 26. RNG FAQ: replay, ownership and numeric safety

<a id="q241-why-does-lvlath-need-a-dedicated-rng-package"></a>

### Q26.1. Why does lvlath need a dedicated `rng` package?

A simulation using an unpinned standard-library or process-global PRNG may
change when a toolchain changes, or when a different number of worker goroutines
consumes values in a different order. `rng` fixes the integer recurrence,
SHA-derived initial state and transformation/consumption rules behind an immutable
factory. The goal is reproducible **numerical experiments**, not random secrets.

<a id="q242-what-do-seed-and-pathid-mean-and-can-i-use-zero"></a>

### Q26.2. What do `seed` and `pathID` mean, and can I use zero?

Both are unrestricted `uint64`. `seed=0` is a fully valid, reproducible seed.
`pathID` is the logical trajectory, bootstrap replication, sensor session or
Monte Carlo sample number. It must **not** be a goroutine ID, physical worker
slot or CPU number; those are scheduler details, not experiment identity.

```go
factory := rng.NewFactory()
first := factory.Stream(0, 42)
replay := factory.Stream(0, 42)
fmt.Println(first.Uint64() == replay.Uint64()) // true
```

<a id="q243-is-factory-thread-safe-is-rng-thread-safe"></a>

### Q26.3. Is `Factory` thread-safe? Is `RNG` thread-safe?

`Factory` is stateless and safe for simultaneous calls, including a nil or
zero-value receiver. Each returned stream is an independent **mutable**
object; concurrent calls on the same stream are unsupported. Use one stream
per logical trial and write each trial's result to a disjoint output index.

<a id="q244-what-does-version-actually-protect"></a>

### Q26.4. What does `Version()` actually protect?

It returns `pcg-dxsm128-sha256le-u52-boxmuller-v1` and identifies the
pinned raw state recurrence, seed encoding, 52-bit uniform conversion and
cosine-first cached Box-Muller protocol. Persist this alongside the seed,
logical path mapping, input dataset revision, model parameters and reduction
order. A bare seed is insufficient for a long-term reproducibility record.

<a id="q245-does-sha-256-guarantee-independent-or-disjoint-streams"></a>

### Q26.5. Does SHA-256 guarantee independent or disjoint streams?

No. SHA-256 derives reproducible starting states from a fixed 38-byte
preimage, but independent/disjoint PCG subsequences are not mathematically
certified by hashing. Statistical acceptance and model assumptions belong to
the consuming experiment.

<a id="q246-why-exactly-52-bits-for-uniformopen"></a>

### Q26.6. Why exactly 52 bits for `UniformOpen`?

The 52-bit midpoint conversion has the **exact** interval
`[2^-53,1-2^-53]` in binary64. It therefore never returns `0` or `1`.
Using the analogous 53-bit midpoint conversion can round the maximum code to
**exactly `1.0`**. `UniformOpenFromUint64(0)` and
`UniformOpenFromUint64(^uint64(0))` expose the two endpoint cases to black-box
tests without inventing test-only production hooks.

<a id="q247-can-i-call-uint64-between-two-normal-calls"></a>

### Q26.7. Can I call `Uint64()` between two `Normal()` calls?

Yes, and its effect is defined. On the first `Normal`, two uniforms are
consumed and the sine half is cached. An intervening `Uint64()` consumes one
raw word but **does not** invalidate the spare. The next `Normal` returns the
cached sine, consuming zero raw words. Thus `Normal -> Uint64 -> Normal`
consumes precisely **three** raw draws. `UniformOpen` interleaving has the
same cache-preservation rule.

<a id="q248-why-does-fillnormal-not-continue-the-previous-batch"></a>

### Q26.8. Why does `FillNormal` not continue the previous batch?

Every `FillNormal(seed,pathID,dst)` creates a **new** stream, fills its caller-
owned buffer, and then discards that temporary state. For an odd length, the
unused second normal from the final pair disappears with the stream. To
continue across chunks, retain one `RNG` and call `Normal()` repeatedly.
`FillUint64` and `FillUniformOpen` follow the same fresh-stream-per-call rule.

<a id="q249-what-does-factoryisnil-mean-where-is-rngresult"></a>

### Q26.9. What does `Factory.IsNil()` mean? Where is `rng.Result`?

`Factory.IsNil()` reports whether the pointer is nil. A nil factory is still
fully functional because Stream/Version do not dereference it. The private
stream supports optional `IsNil()` without adding it to the three-method
`RNG` interface, keeping custom stream implementations compatible. The
package produces mutable streams, **not** a successful/partial `Result`
artifact; inventing `Result` or Options would violate the narrow ABI.

<a id="q2410-are-the-rng-outputs-cryptographically-secure"></a>

### Q26.10. Are the RNG outputs cryptographically secure?

No. PCG-DXSM is for fast deterministic numerical draws; SHA-256 for state
derivation does not make the resulting PCG bitstream secure. Use
`crypto/rand` directly for keys, salts, tokens and security-sensitive
randomness in an appropriate application layer.

<a id="q2411-does-an-unchanged-path-guarantee-a-bit-identical-final-monte-carlo-price"></a>

### Q26.11. Does an unchanged path guarantee a bit-identical final Monte Carlo price?

Not by itself. If workers add partial float64 totals in completion order,
non-associativity can change the last bits. Publish `payoffs[path]` into a
disjoint slot, join workers, then reduce by ascending path index. Also keep
model parameters, draw-call order and the platform's math implementation in
scope: normal transcendental last bits are not universally portable.

<a id="q2412-can-i-sample-arbitrary-block-starts-using-uint64n"></a>

### Q26.12. Can I sample arbitrary block starts using `Uint64()%n`?

Not if unbiased integer sampling is required. Modulo is biased when `n` does
not divide `2^64`. The RNG examples use a **32-element** population, where
masking the low five bits is exactly unbiased. For arbitrary lengths, use a
correctly tested rejection sampler; the existing `bootstrap` package already
owns its own index and replay contract. `rng` does not introduce a separate
bounded-integer API in this revision.

<a id="q2413-does-this-package-already-change-bootstrapsampleindices"></a>

### Q26.13. Does this package already change `bootstrap.SampleIndices`?

No consumer migration is implied by delivering `rng`. The existing bootstrap
contract has index laws, cancellation semantics and a published `Result.RNG`
replay identifier. Changing its stream provider requires a **separate**
source-level compatibility audit and golden-vector decision; silently changing
its historical replicated indices would be a breaking change.

<a id="q2414-how-do-i-validate-the-package-efficiently"></a>

### Q26.14. How do I validate the package efficiently?

Use fixed goldens for SHA/state/raw words; independent `math/big.Int` unsigned
128-bit arithmetic; direct forced endpoint values; exact Box-Muller
consumption/cache tests; fixed indexed path-order permutations; the race
detector on simultaneous **factory** usage; and allocation tests on a single
stream's draw loop. A million-value fixed-seed moment smoke is useful but
cannot certify the distribution or cryptographic strength.

```bash
go test ./rng -count=1
go test ./rng -race -count=1
go test ./rng -cover -count=1
go test -run '^$' -bench . -benchmem ./rng
```

For full code, six executable operational examples and mathematical proofs,
see [`RNG.md`](RNG.md), [`rng/doc.go`](../stochastic/rng/doc.go) and
[`rng/example_test.go`](../stochastic/rng/example_test.go).

---

<a id="13g-bootstrap-faq---dependent-data-blocks-replay-and-safe-partial-results"></a>

<a id="faq-bootstrap-faq---dependent-data-blocks-replay-and-safe-partial-results"></a>

<a id="25-bootstrap-faq---dependent-data-blocks-replay-and-safe-partial-results"></a>

## 27. Bootstrap FAQ - dependent-data blocks, replay, and safe partial results

<a id="q251-what-does-bootstrap-return-and-why-only-indices"></a>

### Q27.1. What does `bootstrap` return, and why only indices?

`bootstrap.SampleIndices(ctx, rows, plan)` returns `*bootstrap.Result` with
`Indices [][]int`, `Completed int` and `RNG AlgorithmID`. Every index
points to one observation position in the **same original, caller-owned
window**. The package does not receive a data slice, matrix or estimator.
This prevents hidden copying of market data, value normalization or
model fitting during sampling. Clients gather their chosen aligned rows
and compute statistics in a separate stage.

<a id="q252-which-block-mode-should-i-choose"></a>

### Q27.2. Which block mode should I choose?

- `MovingBlocks`: one uniform start in `0..rows-B` for each fixed block,
  then strictly consecutive indices **without wrap**. Choose when the
  physical end of the original history must not connect to its beginning.
- `CircularBlocks`: one uniform start in `0..rows-1` for each fixed block;
  within the block, `rows-1` continues to 0. Choose when a cyclic-boundary
  approximation is defensible for your data.
- `StationaryBlocks`: initial uniform index, then for each next index a
  new uniform start with probability `1/B`, or cyclic continuation with
  probability `1-1/B`. `B` is the **mean** geometric length, not a maximum.

All modes validate `1<=B<=rows` and use the same 256-MiB result budget.
Changing `Kind` changes the probability law; there is no implicit fallback.

<a id="q253-does-blocklength1-always-mean-iid-sampling"></a>

### Q27.3. Does `BlockLength=1` always mean IID sampling?

Yes. The three modes sample one uniformly chosen original index for each
output position when `B=1`. Given the same RNG factory, `Seed`, and logical
replicate ID, the emitted rows are identical because the stationary kernel
skips its otherwise redundant Bernoulli trial. For `B>1`, do not replace
blocks with IID draws: the time-dependence objective would be lost.

<a id="q254-can-the-output-row-be-longer-than-the-available-history"></a>

### Q27.4. Can the output row be longer than the available history?

Yes. `Length` controls the requested number of **output indices**, while
`rows` controls the allowable source index domain. Multiple independently
selected blocks can repeat original observations. Every returned position
still satisfies `0<=index<rows`. Huge lengths must pass checked output-size
and budget validation before allocation.

<a id="q255-why-is-raw-uint64--bound-forbidden"></a>

### Q27.5. Why is raw `uint64 % bound` forbidden?

For a uniform 8-bit source with 256 possible words and bound=3, naive
modulo counts the residues 86/85/85 times. Rejection discards exactly
`256 % 3 = 1` word, yielding equal 85/85/85 accepted counts.
For 64-bit words the adapter computes `threshold=(-b)%b` in unsigned
arithmetic, rejects `word<threshold`, and only then evaluates `word%b`.
The accepted count is an exact multiple of `b`; no floating-point
probability is involved. A `word%b` *after* rejection is correct.

<a id="q256-can-a-uint64-accepted-remainder-overflow-native-int"></a>

### Q27.6. Can a `uint64` accepted remainder overflow native `int`?

Under the validated public contract, no: `1<=bound<=MaxInt`, so
`0<=word%uint64(bound)<bound<=MaxInt`. The adapter nevertheless performs an
**explicit native-range guard** before narrowing. This protects the
conversion boundary and makes its safety condition auditable independently
of the unsigned-mapping proof. `ErrOverflow` normally classifies the
separate output-byte arithmetic before sampling.

<a id="q257-is-seed0-allowed-how-do-i-replay-a-particular-ensemble"></a>

### Q27.7. Is `Seed=0` allowed? How do I replay a particular ensemble?

Zero is an ordinary reproducible seed. Each replicate `r` obtains the
separate logical stream `Factory.Stream(Seed,uint64(r))`, not a stream
assigned by goroutine or execution order. Persist `rows`, the entire
`Plan`, `Result.RNG`, the original dataset revision and split provenance.
A replay requires the same RNG factory version and bootstrap mapping
revision; a seed alone is not enough.

<a id="q258-if-i-increase-replicates-do-earlier-rows-change"></a>

### Q27.8. If I increase `Replicates`, do earlier rows change?

No. With the same `rows`, `Length`, `BlockLength`, `Kind`, `Seed`, and accepted
RNG revision, increasing `Replicates` from 2 to 5 must preserve the **exact
first two rows**. This is stronger than merely preserving distributional
properties: it is byte-for-byte integer equality. Separate invocations
can run concurrently because each facade owns its result and streams.

<a id="q259-can-i-split-a-large-ensemble-into-independent-calls"></a>

### Q27.9. Can I split a large ensemble into independent calls?

Not with the current API while claiming exactly the same path IDs.
Every call begins at replicate `r=0`. Two calls with identical `Seed`
repeat the same streams; changing the seed creates a *different* ensemble,
not logical replicates `r=N..2N-1` from the original Plan. A true chunking
contract would require an explicit replicate offset; none exists here.

<a id="q2510-why-does-sampleindices-sometimes-return-both-result-and-error"></a>

### Q27.10. Why does `SampleIndices` sometimes return both Result and error?

Only **completed** replicate rows are published. If context cancellation
interrupts replicate `r`, its partially written row is discarded; the result
retains exactly `r` complete rows and `Completed==len(Indices)`, together
with `context.Canceled` or `context.DeadlineExceeded`. Cancellation after
all rows have committed can still return the full Result **and an error**
if observed at the final context gate. Never report a non-nil Result as
full success without checking `err`.

<a id="q2511-what-if-cancellation-occurs-before-the-first-result-row"></a>

### Q27.11. What if cancellation occurs before the first result row?

Two distinct cases are intentional. An already-canceled context at API
admission returns `(nil,ctx.Err())`, as does any invalid plan (with its
corresponding error). Once computation has begun, cancellation before a
complete first row returns a **non-nil `Result`** with `Completed=0` and
`Indices` a **non-nil empty slice**, plus the native context error.
Tests trigger these transitions by deterministic context polling, never
by fragile sleeps or timing assumptions.

<a id="q2512-what-is-checked-by-the-256-mib-resource-ceiling"></a>

### Q27.12. What is checked by the 256-MiB resource ceiling?

`MaxResultBytes` is the logical sum of `Replicates * Length * sizeof(int)`
and `Replicates * sizeof([]int)` (row headers on the native architecture).
Integer arithmetic is checked for overflow **before** the budget comparison.
`ErrOverflow` means an unrepresentable size; `ErrBudget` means a
representable size exceeds 256 MiB. The ceiling does not include all Go
heap metadata or guarantee that an admitted allocation survives system OOM.
No panic/recover-based OOM recovery is provided.

<a id="q2513-why-are-some-block-transitions-discontinuous"></a>

### Q27.13. Why are some block transitions discontinuous?

Every new Moving/Circular block starts independently. A large jump at a
boundary is legal; within one fixed block, Moving is strictly consecutive,
while Circular advances through the ring. A stationary restart may appear
to be a smooth continuation, so detecting boundaries by examining indices
alone is unsound. Tests must use the known fixed block boundaries or
independent transition-law oracles, not visual guesses.

<a id="q2514-does-stationaryblocks-make-my-original-data-stationary"></a>

### Q27.14. Does `StationaryBlocks` make my original data stationary?

No. The **resampling index chain** has a uniform invariant distribution
when started uniformly, and its transition kernel is time-homogeneous.
The original observations may still contain trends, structural breaks,
calendar effects and long memory. Index-process stationarity neither
proves those assumptions away nor guarantees a valid confidence interval
for an arbitrary source process or estimator.

<a id="q2515-can-i-use-the-result-directly-with-ols-or-ridge"></a>

### Q27.15. Can I use the result directly with OLS or Ridge?

Use each returned index to gather the **same source row** from the feature
matrix X and response y. Then fit a new model per replicate outside
`bootstrap` if a pairs-bootstrap analysis is appropriate. Independent
resampling of X and y destroys their joint relationship. Block bootstrap
is not Newey-West HAC covariance; residual bootstrap and pairs bootstrap
are also distinct inferential procedures requiring explicit assumptions.

<a id="q2516-can-i-bootstrap-a-series-with-timestamp-gaps"></a>

### Q27.16. Can I bootstrap a `series` with timestamp gaps?

Only after **explicitly** deciding what adjacency means. `series.Validate`
reports missing time-grid slots but does not interpolate them. The bootstrap
kernel sees contiguous *supplied indices*, not elapsed time. If adjacent
indices are separated by missing timestamps, bootstrap blocks may not be
contiguous in clock time. Reject, segment or repair the grid in application
code under a justified policy before resampling.

<a id="q2517-can-i-obtain-ljung-box-null-p-values-by-simply-bootstrapping-acf"></a>

### Q27.17. Can I obtain Ljung-Box null p-values by simply bootstrapping ACF?

No. Block resampling an autocorrelated window tends to preserve some of its
serial dependence; it does not enforce the null hypothesis of zero
autocorrelation. `acf.ComputeDefault` evaluates fixed-window coefficients
and is not a hypothesis-test engine. An empirical null generator must be
separately specified and validated for that hypothesis and data model.

<a id="q2518-what-should-i-do-after-a-sampling-error"></a>

### Q27.18. What should I do after a sampling error?

Use `errors.Is(err, bootstrap.ErrInvalidOption)`, `ErrOverflow`, `ErrBudget`,
`context.Canceled` or `context.DeadlineExceeded`, as appropriate. An invalid
request is always a nil result; cancellation after computation starts can
carry complete prefix rows. Decide explicitly whether your application can
use a partial ensemble. Do **not** silently retry with shorter blocks,
truncate input data or change the RNG seed, since each alters the experiment.

<a id="q2519-what-are-the-useful-executables-and-documentation-sources"></a>

### Q27.19. What are the useful executables and documentation sources?

`bootstrap/example_test.go` provides five real-world synthetic pipelines:
portfolio 99% VaR / fractional-tail ES, paired dependent regression, turbine
vibration threshold calibration, deterministic regulatory replay and budget
admission. `go run ./examples/bootstrap` performs a standalone portfolio
review with source-risk estimates and replay metadata.
For the exact laws and all limitations, read [`BOOTSTRAP.md`](BOOTSTRAP.md)
and [`../bootstrap/doc.go`](../stochastic/bootstrap/doc.go). These examples do not claim
to be live financial or certified industrial measurements.

---

<a id="13n-monte-carlo-faq-replay-scheduling-numerics-and-partial-results"></a>

<a id="faq-monte-carlo-faq-replay-scheduling-numerics-and-partial-results"></a>

<a id="26-monte-carlo-faq-replay-scheduling-numerics-and-partial-results"></a>

## 28. Monte Carlo FAQ: Replay, Scheduling, Numerics and Partial Results

<a id="q261-when-should-i-use-montecarlo-instead-of-rng-bootstrap-or-stats"></a>

### Q28.1. When should I use `montecarlo` instead of `rng`, `bootstrap` or `stats`?

Use `rng` when you need a **single version-pinned mutable stream** and will write your own execution orchestration. Use `montecarlo` when you need to execute **many independent model paths** with bounded parallelism, canonical path-ordered summaries and optional exact quantiles. Use `bootstrap` when you want **block-resampled index rows from an existing dependent sequence**; it does not sample a financial/physical model or estimate your statistic. Use `stats` for scalar moments that your application updates directly, not for a versioned trial scheduler.

```text
rng.Factory.Stream(seed,pathID) -> one stream per logical path
           |
caller Sampler + montecarlo.Run -> ordered vector moments / exact quantiles

bootstrap.SampleIndices -> existing-data index replicates (different objective)
stats.Moments            -> caller-controlled scalar updates / merges (no driver)
```

See [`RNG.md`](RNG.md), [`BOOTSTRAP.md`](BOOTSTRAP.md), [`STATS.md`](STATS.md) and [`MONTECARLO.md`](MONTECARLO.md).

<a id="q262-what-is-the-canonical-api-and-what-do-the-convenience-wrappers-change"></a>

### Q28.2. What is the canonical API, and what do the convenience wrappers change?

`montecarlo.Run(ctx,plan,sampler)` is canonical. `Estimate(ctx,paths,seed,sampler)` selects serial mean-only execution. `EstimateParallel(ctx,paths,seed,workers,sampler)` selects mean-only parallel execution. `RunWithQuantiles(ctx,plan,levels,sampler)` **replaces** `plan.Quantiles` with its `levels` argument; it does not combine old and new levels. `RunWithSamples(ctx,plan,sampler)` enables `RetainSamples`. Every wrapper delegates to `Run`, preserving validation, errors, memory policy and result semantics.

<a id="q263-how-should-i-implement-sampler-without-breaking-replay"></a>

### Q28.3. How should I implement `Sampler` without breaking replay?

Implement the two-method interface:

```go
type Sampler interface {
    Dimension() int
    Sample(ctx context.Context, pathID uint64, random rng.RNG) ([]float64, error)
}
```

Keep the output dimension constant and positive, and return precisely that many finite components on every successful call. Treat `random` as exclusively owned by that one path invocation. Use only explicitly fixed model parameters, `pathID` and the passed stream for stochastic decisions. Avoid global `math/rand`, mutable shared draw counters, worker-derived seeds, externally changing state and clock-dependent branches.

A sampler used with `Workers>1` must support concurrent `Sample` calls. If the model needs mutable state, move it to path-local variables or synchronize and prove that the state cannot affect draw sequences.

<a id="q264-why-is-the-rng-stream-constructed-per-path-rather-than-per-worker"></a>

### Q28.4. Why is the RNG stream constructed per path rather than per worker?

Worker scheduling is nondeterministic. Deriving streams from worker slot numbers changes which random words a path receives when you change parallelism. The driver uses `rng.Factory.Stream(Plan.Seed,pathID)` for **every** issued logical path. Persist `Result.RNG` (the factory's version), base seed, model parameters and model revision if you need replay across deployments.

<a id="q265-what-exactly-is-bitwise-invariant-across-workers1248"></a>

### Q28.5. What exactly is bitwise invariant across `Workers=1,2,4,8`?

For **complete successful runs** with the same deterministic concurrency-safe sampler, seed, path count, platform and underlying implementation: retained path values, every feature's mean/variance/SE, and requested empirical quantiles are bitwise reproducible. The coordinator uses path IDs in ascending order for every `stats.Moments.Update`; workers never merge partial moments. This is not a cross-platform floating-point equivalence guarantee, and partial-run `Completed` can vary with timing.

<a id="q266-what-prevents-an-oom-if-path-zero-runs-much-slower-than-every-other-path"></a>

### Q28.6. What prevents an OOM if path zero runs much slower than every other path?

The dispatcher issues only IDs `i` satisfying `nextReduce <= i < nextReduce+2W`, with the upper end capped by `Paths` and `W=min(Paths,max(1,Workers))`. If path zero has not reduced, `nextReduce` cannot advance and the pool cannot issue path 8 at `W=4`. Accepted outcomes and the pending reorder map remain `O(W*d)` in addition to application model costs. There is no Paths-sized job queue or one goroutine per path.

<a id="q267-can-i-compute-variance-independently-in-every-worker-and-merge-it-later"></a>

### Q28.7. Can I compute variance independently in every worker and merge it later?

Not while preserving this contract. Although `stats.Moments.Merge` is valid for intentionally partitioned statistics, different worker counts induce different merge trees and floating-point rounding. `montecarlo` deliberately reduces through one coordinator in **ascending `pathID` and feature index**. Worker-local accumulation would violate complete-run bitwise worker-count parity.

<a id="q268-what-do-mean-samplevariance-and-meanstandarderror-each-mean"></a>

### Q28.8. What do `Mean`, `SampleVariance`, and `MeanStandardError` each mean?

- `Mean[j]`: arithmetic sample mean of outcome coordinate `j` across `Completed` committed paths.
- `SampleVariance[j]`: Bessel-corrected **sample** variance with denominator `Completed-1`, not population variance.
- `MeanStandardError[j]`: `sqrt(SampleVariance[j])/sqrt(Completed)`, measuring Monte Carlo sampling precision of the **estimated mean**, assuming independent trials.

The last value does **not** measure variability of a physical payoff itself, uncertainty in model assumptions or a validated forecast error bound. Use the sample standard deviation `sqrt(SampleVariance[j])` if your question concerns spread of the simulated outcomes.

<a id="q269-why-use-statsmoments-rather-than-meanxx-meanxmeanx"></a>

### Q28.9. Why use `stats.Moments` rather than `mean(x*x)-mean(x)*mean(x)`?

Raw second-moment subtraction loses small variance at large mean offsets; squaring large finite numbers can also overflow before the final variance is divided by `n-1`. The existing `stats.Moments` kernel uses compensated scaled Welford updates and its independently protected mean. A constant `math.MaxFloat64` input can have finite mean `MaxFloat64` and exact zero variance. Variance is still a floating-point approximation, not an unlimited-precision rational quantity.

<a id="q2610-why-can-a-finite-variance-produce-a-nonzero-se-when-variancen-underflows-to-zero"></a>

### Q28.10. Why can a finite variance produce a nonzero SE when `variance/n` underflows to zero?

The driver evaluates `sqrt(variance)/sqrt(n)` instead of computing `sqrt(variance/n)` in that order. The two expressions are mathematically equal, but dividing a tiny subnormal variance by large `n` may round to zero **before** square root, even though the actual standard error is representable. This ordering avoids that preventable intermediate underflow; it is not a guarantee of correct rounding in every binary64 case.

<a id="q2611-are-quantiles-exact-and-must-the-levels-be-sorted"></a>

### Q28.11. Are `Quantiles` exact, and must the levels be sorted?

They are exact **empirical order-statistic quantiles** over every simulated sample, without histogram approximation or reservoir subsampling. Interpolation is still performed in binary64. The caller must provide strictly increasing, distinct, finite levels in `[0,1]`; duplicates, descending values, `NaN`, infinities and out-of-range probabilities are `ErrInvalidOption`. The driver never silently sorts levels. `QuantileLevels` is a detached copy on execution results.

<a id="q2612-why-not-use-afb-a-for-all-interpolated-quantiles"></a>

### Q28.12. Why not use `a+f*(b-a)` for all interpolated quantiles?

For opposite-sign values `a=-math.MaxFloat64`, `b=+math.MaxFloat64`, `(b-a)` overflows, even though `Q(0.5)=0` is representable. For opposite signs the kernel uses `(1-f)*a+f*b`; for same signs it can safely use the bounded difference form. Exact `p=0` and `p=1` endpoints preserve observed extremes. This avoids the specific overflowing subtraction but does not turn float64 into arbitrary precision.

<a id="q2613-why-can-a-run-fail-even-though-the-requested-median-is-representable"></a>

### Q28.13. Why can a run fail even though the requested median is representable?

`Run` must publish **all required moments** on complete success. For observations `[-MaxFloat64,+MaxFloat64]`, the type-7 median is zero, but sample variance is not representable as finite binary64. The run returns `ErrOverflow`, `Complete=false` and no quantile matrix; it must not masquerade as a successful partial set of statistics.

<a id="q2614-why-did-retainsamplesfalse-still-trigger-errbudget"></a>

### Q28.14. Why did `RetainSamples=false` still trigger `ErrBudget`?

A request for exact quantiles requires storing all `Paths*d` values even when the public `Samples` matrix is omitted. The checked optional-buffer budget accounts for one raw sample backing, one `Paths`-length sort column when quantiles exist, and a `q*d` quantile output:

![Monte Carlo budget](https://latex.codecogs.com/svg.image?B%3D8Nd%5Cmathbf%7B1%7D_%7B%5Cmathrm%7Bretain%7D%5Clor%20q%3E0%7D%2B8N%5Cmathbf%7B1%7D_%7Bq%3E0%7D%2B8qd)

`MaxSamplesBytes=0` selects the default **64 MiB**, not unlimited memory. The limit is about these buffers, not process RSS or allocations within the sampler. Check for `ErrBudget` before increasing a ceiling or dropping exact quantiles intentionally.

<a id="q2615-is-the-memory-ceiling-a-guarantee-that-run-cannot-run-out-of-ram"></a>

### Q28.15. Is the memory ceiling a guarantee that `Run` cannot run out of RAM?

No. It checks optional raw/sort/quantile buffer arithmetic **before the first sampler call** and protects against impossible sizes. It excludes sampler-managed arrays, per-path RNG/returned vectors, `stats.Moments`, channel/map metadata, goroutine stacks and runtime overhead. Even representable admitted `make` calls may fail at the OS/runtime level. Total application memory planning remains the caller's responsibility.

<a id="q2616-how-does-a-partial-result-preserve-an-exact-prefix"></a>

### Q28.16. How does a partial result preserve an exact prefix?

`Completed=k` means exactly IDs `[0,k)` were accepted and reduced in that order. A successful later path `k+2` is never counted if path `k` failed or did not finish. A terminal sampler/context error stops future dispatch; the coordinator drains accepted jobs and can still reduce earlier successes as their gaps close. The exact `k` after cancellation depends on timing. Never interpret it as “the number of successful outcomes anywhere in the window.”

<a id="q2617-are-the-moment-vectors-and-quantiles-always-available-after-cancellation"></a>

### Q28.17. Are the moment vectors and quantiles always available after cancellation?

`Quantiles` is **nil on any unsuccessful run**, even if `Completed>=2`. For `Completed<2`, `Mean`, `SampleVariance` and `MeanStandardError` are nil. With `Completed>=2`, a successful final summary may describe that exact prefix; but if materializing required numeric statistics fails, the vectors can remain nil. Consumers must inspect `err`, `Complete`, `Completed` and field presence instead of guessing.

<a id="q2618-can-completedrequested-occur-when-completefalse"></a>

### Q28.18. Can `Completed==Requested` occur when `Complete==false`?

Yes. All path vectors may have been reduced before a final `stats.Moments.Summary(1)` reports an unrepresentable variance, or context may cancel during final quantile sorting. `Completed` means *paths reduced*, not *all requested statistics published*. The only successful full experiment is `err==nil && result!=nil && result.Complete`.

<a id="q2619-what-exactly-is-samples-and-is-it-detached-from-the-sampler"></a>

### Q28.19. What exactly is `Samples`, and is it detached from the sampler?

On a complete retained run, `Samples` is a `matrix.Matrix` backed by an owning `*matrix.Dense` with rows in path-ID order. On an interrupted retained run with `Completed>0`, it is a private `matrix.Matrix` prefix view exposing exactly `Completed × d`; its originally allocated full `Paths × d` Dense backing remains retained, but inaccessible rows cannot be queried through the view. `Samples.Clone()` produces an independently owned compact matrix for those visible rows. The driver copies returned sampler slices before publication, so result matrices and vectors do not alias a sampler's output buffer.

<a id="q2620-can-my-sampler-reuse-the-same-float64-buffer-across-concurrent-paths"></a>

### Q28.20. Can my sampler reuse the same `[]float64` buffer across concurrent paths?

Only with a genuinely race-free ownership protocol. The worker copies the returned slice *after* `Sample` returns. If another goroutine mutates that same backing array while the worker copies, it is a race and the resulting vector may be corrupted. Returning a fresh per-path slice is the simplest safe approach; a model may use a pool only if its transfer and reuse policy prevents overlapping read/write access.

<a id="q2621-does-resultisnil-tell-me-that-the-experiment-was-completed"></a>

### Q28.21. Does `Result.IsNil()` tell me that the experiment was completed?

No. The method implements the `core.Nilable` convention and returns `true` **only** for a nil `*Result` receiver. A non-nil partial or numerically failed result is still non-nil. `Complete` and `err` are the separate success protocol. The result's public slices and matrices are caller-owned and must not be mutated concurrently without synchronization.

<a id="q2622-what-are-the-exact-validation-and-runtime-error-classes"></a>

### Q28.22. What are the exact validation and runtime error classes?

Preflight order: `ctx` presence/pre-cancellation -> `Paths`/`Workers`/`Quantiles` -> sampler presence (including `IsNil()` if exposed) -> positive `Dimension()` -> checked integer sizes and budget -> sampling. Classify with `errors.Is`: `ErrInvalidOption`, `ErrNilInput`, `ErrOverflow`, `ErrBudget` before work; `ErrShape`/`ErrNonFinite` for invalid successful sample vectors; `ErrDomain`/`ErrOverflow` for dependency/statistic failures; original context and user-sampler causes are preserved. Competing runtime error causes are first-*observed*, not ordered by path ID.

<a id="q2623-what-happens-if-my-samplersample-panics"></a>

### Q28.23. What happens if my `Sampler.Sample` panics?

A panic is not swallowed, returned as `ErrDomain`, converted to a zero vector, or automatically propagated to the `Run` caller's goroutine. `Sample` executes inside a worker goroutine and the package uses neither `recover()` nor `panic()` nor `reflect`. An unhandled sampler panic has the normal Go process-terminating semantics. It does **not** guarantee orderly pool cleanup. Return an error for recoverable model failures; if you need to isolate untrusted panic-prone simulation code, use a supervised separate process.

<a id="q2624-can-cancellation-forcibly-stop-a-slow-or-blocked-sampler"></a>

### Q28.24. Can cancellation forcibly stop a slow or blocked sampler?

No. The driver cancels its child context, stops issuing new work, drains accepted outcomes and waits for its workers. A sampler that never checks `ctx.Done()` or never returns can prevent `Run` from returning. A timeout on the **caller context** is a cooperative cancellation request, not a Go goroutine-kill primitive. Structure long path simulations to check `ctx.Err()` at meaningful stages.

<a id="q2625-how-do-i-compute-var-and-expected-shortfall-correctly"></a>

### Q28.25. How do I compute VaR and Expected Shortfall correctly?

For a sampler returning **signed losses**, request the desired high quantile such as `0.99` through `RunWithQuantiles` and interpret it in the same loss units as the sampler. A quantile is **not** Expected Shortfall. One exact empirical tail calculation can replay the same per-path streams with a second sampler that returns `[lossIfInTail,tailIndicator]` under an explicit `loss>=VaR` tie convention; `mean(tailLoss)/mean(tailIndicator)` is then the conditional tail mean if the count is nonzero. That two-pass pipeline is demonstrated in [`../montecarlo/example_test.go`](../stochastic/montecarlo/example_test.go). Its statistical validity still depends on the chosen loss model and the simulation ensemble.

<a id="q2626-how-should-i-benchmark-and-verify-a-production-monte-carlo-integration"></a>

### Q28.26. How should I benchmark and verify a production Monte Carlo integration?

Test analytical oracles for means, Bessel variance, SE and type-7 quantiles; full-success bit parity for workers 1/2/4/8; a blocked path-zero barrier verifying the `2W` issue limit; cancellation with strict prefix/quantiles-nil semantics; budget/overflow checks **before Sample**; wrong shape/nonfinite/error wrapping; and detached ownership. Use only external `package montecarlo_test` tests, `errors.Is`, race checks, `go vet`, and the repository `golangci-lint`. Bench separately with dimension `1` versus `32`, paths `1,000` versus `100,000`, workers `1` versus `4`, and mean-only/retained/quantiles modes. Report `allocs/op` and real model work; avoid treating timing-based cancellations as deterministic unit-test oracles. See [`MONTECARLO.md`](MONTECARLO.md#13-verification-and-benchmark-regimes).

---

<a id="13o-gbm-faq-exact-lognormal-steps-units-overflow-and-complete-paths"></a>

<a id="faq-gbm-faq-exact-lognormal-steps-units-overflow-and-complete-paths"></a>

<a id="27-gbm-faq-exact-lognormal-steps-units-overflow-and-complete-paths"></a>

## 29. GBM FAQ: Exact Lognormal Steps, Units, Overflow and Complete Paths

<a id="q271-when-should-i-choose-gbm-rather-than-rng-or-montecarlo"></a>

### Q29.1. When should I choose `gbm` rather than `rng` or `montecarlo`?

Use `rng` to obtain reproducible normal draws, `gbm` to transform those draws into one **positive scalar geometric Brownian motion path**, and `montecarlo` to run and summarize many independent paths. `gbm.Simulate` owns the model transition, not parameter estimation, dividend calendars, instrument-specific payouts, parallel scheduling or statistical confidence intervals. For a complete cross-package example, see [GBM's Monte Carlo bridge](GBM.md#10-monte-carlo-option-pricing-bridge).

<a id="q272-is-the-simulated-process-really-exact-or-is-this-eulermaruyama"></a>

### Q29.2. Is the simulated process really exact, or is this Euler-Maruyama?

The requested endpoints use **exact-in-distribution conditional lognormal transitions** for constant `mu` and `sigma`:

$$
\Delta\log S=(\mu-\sigma^2/2)\Delta t+\sigma\sqrt{\Delta t}\,Z.
$$

![GBM conditional lognormal transition](https://latex.codecogs.com/svg.image?%5Cdisplaystyle%20%5CDelta%5Clog%20S%3D%28%5Cmu-%5Csigma%5E2%2F2%29%5CDelta%20t%2B%5Csigma%5Csqrt%7B%5CDelta%20t%7DZ)

There is no Euler-Maruyama time-discretization bias for these endpoints. There *is* finite-precision arithmetic error, RNG approximation, and model risk. Simulating only discrete endpoints also says nothing about a continuous-time barrier crossing between them.

<a id="q273-is-timeyears-the-automatic-default-when-unit-is-omitted"></a>

### Q29.3. Is `TimeYears` the automatic default when `Unit` is omitted?

`TimeYears` has enum value zero, so a zero-valued `TimeUnit` happens to identify years. **This is not permission to forget units.** Set `Unit` explicitly in both `Parameters` and `TimeGrid`, especially in multi-source applications. Invalid enums or mismatched units are `ErrInvalidOption`; GBM does not infer seconds from a small timestamp or infer years from a large drift.

<a id="q274-why-cant-i-combine-annual-drift-with-second-based-grid-timestamps"></a>

### Q29.4. Why can't I combine annual drift with second-based grid timestamps?

The drift has units `1/Unit`, while volatility has units `1/sqrt(Unit)`. Applying annual coefficients to seconds silently multiplies modeled growth and variance by the wrong time scale. `Parameters.Unit != TimeGrid.Unit` is therefore rejected before any normal draw. There is no hidden 252-session, 365-day or 365.25-day conversion.

<a id="q275-how-do-i-deliberately-convert-annual-parameters-to-seconds"></a>

### Q29.5. How do I deliberately convert annual parameters to seconds?

Choose and document a calendar convention in **caller code**. If `secondsPerYear` expresses that convention, use

```go
const secondsPerYear = 365.25 * 24 * 60 * 60
secondsDrift := annualDrift / secondsPerYear
secondsVolatility := annualVolatility / math.Sqrt(secondsPerYear)
// Use TimeSeconds for both parameters and the elapsed-second grid.
```

Both coefficients must be converted. Dividing volatility by `secondsPerYear` instead of its square root changes the diffusion distribution. The library never chooses this constant.

<a id="q276-are-unix-timestamps-or-arbitrary-nonuniform-grids-valid"></a>

### Q29.6. Are Unix timestamps or arbitrary nonuniform grids valid?

Irregular spacing is valid; **epoch timestamps are not directly suitable** because the first grid entry must be numerically zero. Rebase observations to elapsed time and use a consistent unit, such as seconds since the first tick. Every later value must be finite and strictly greater than its predecessor. `gbm` does not sort, resample, interpolate or create missing observations. A large `int64` nanosecond feed should be checked and carefully converted before use; adjacent distinct integers can collapse to equal float64 timestamps.

<a id="q277-why-is-0-a-valid-grid"></a>

### Q29.7. Why is `[0]` a valid grid?

It represents a request for the known initial observation only. On success, the result contains exactly `Times=[0]`, `Values=[Initial]`, `Complete=true`, and **zero** `Normal()` calls even when `Volatility>0`. The argument `random` must still pass non-nil validation. `SimulateTerminal(..., horizon=0, ...)` is the corresponding wrapper.

<a id="q278-why-does-zero-volatility-still-require-a-non-nil-rng"></a>

### Q29.8. Why does zero volatility still require a non-nil RNG?

The canonical public validation law does not change with model parameters. A missing generator is `ErrNilInput` for both deterministic and stochastic paths. Once validated, `sigma==0` follows the analytic `Initial*exp(mu*t)` path and does not call `Normal`, `UniformOpen` or `Uint64`. This both saves entropy and makes draw-count replay straightforward.

<a id="q279-how-many-gaussian-draws-will-a-stochastic-path-consume"></a>

### Q29.9. How many Gaussian draws will a stochastic path consume?

A successful `n`-timestamp path with `sigma>0` calls `random.Normal()` exactly `n-1` times in increasing step order. A step that produces a nonfinite draw or unrepresentable price may consume its own draw but is excluded from the published result. Cancellation detected before a step consumes no draw for that step. The underlying pinned RNG's *raw word* consumption is different because Box-Muller caches a spare Gaussian variate.

<a id="q2710-why-not-compute-s--expincrement-directly"></a>

### Q29.10. Why not compute `S * exp(increment)` directly?

Because the intermediate `exp(increment)` can overflow even when `S * exp(increment)` is mathematically representable. For example, a very small `Initial=1e-300` and a log increase of about `1000` yield a finite positive result despite `math.Exp(1000)` being infinite. The implementation accumulates log growth relative to the unchanged starting value and converts to a `float64` price only when publishing a complete step.

<a id="q2711-why-can-sigmasigmadt-also-fail-for-valid-inputs"></a>

### Q29.11. Why can `sigma*sigma*dt` also fail for valid inputs?

For `sigma=1e160` and `dt=1e-320`, the direct `sigma*sigma` intermediate exceeds `MaxFloat64` even though `sigma*sqrt(dt)` is approximately one. The GBM kernel computes the interval and its square root in extended-exponent arithmetic, then constructs the Itô correction from the scale. An **actually unrepresentable output** remains `ErrOverflow`; the method does not promise exact-real arithmetic or unlimited exponents.

<a id="q2712-are-positive-subnormal-prices-permitted"></a>

### Q29.12. Are positive subnormal prices permitted?

Yes. All **strictly positive, finite** float64 values, including subnormals, are valid published prices. If a computed new price rounds to exactly zero or infinity, the step fails with `ErrOverflow`. The package never substitutes `math.SmallestNonzeroFloat64` or an arbitrary epsilon as a fabricated price floor.

<a id="q2713-is-resultvalueslen-1-always-the-requested-terminal-price"></a>

### Q29.13. Is `Result.Values[len-1]` always the requested terminal price?

Only when `err==nil`, `result!=nil` and `result.Complete==true`. A runtime failure returns only the completed prefix, including time zero, with `Times` and `Values` of equal length. **The failed time step is not included**, so the last published value may be an earlier observation. In particular, do not price a maturity payoff or estimate full-horizon risk from an incomplete prefix.

<a id="q2714-does-gbm-return-a-partial-result-for-invalid-inputs"></a>

### Q29.14. Does GBM return a partial result for invalid inputs?

No. Nil context, units mismatch, nil/empty grid, duplicate times, nonfinite coefficients and physical-domain errors fail **preflight** with a nil `*Result`. Only failures **after** preflight may return a non-nil prefix: cancellation observed before a step, nonfinite `Normal()` or an unrepresentable computed price. `Complete=false` accompanies the runtime error; there is no successful incomplete simulation.

<a id="q2715-can-cancellation-interrupt-randomnormal-immediately"></a>

### Q29.15. Can cancellation interrupt `random.Normal()` immediately?

No. `gbm` checks `ctx.Err()` before each new step; the `rng.RNG.Normal` interface itself takes no context. A cancellation occurring during `Normal` or numeric arithmetic is normally noticed at a later iteration boundary, not forcibly in the middle of an operation. A cancellation that arrives after the last step's check can coexist with a complete result. Pre-canceled contexts instead return `nil, ctx.Err()` before any simulation work.

<a id="q2716-which-error-wins-when-several-inputs-are-invalid"></a>

### Q29.16. Which error wins when several inputs are invalid?

The order is **context → units → RNG presence → grid presence/length → origin and ascending timestamp scan → parameter finiteness → parameter domain → runtime**. In the timestamp scan, each point is checked for NaN/Inf before strict order. Consequently a nonfinite grid point is `ErrNonFinite`, a finite duplicate is `ErrOrder`, and a unit mismatch wins before either. For the exact validation matrix, see [`GBM.md`](GBM.md#5-validation-and-error-precedence).

<a id="q2717-should-i-compare-err--gbmerroverflow"></a>

### Q29.17. Should I compare `err == gbm.ErrOverflow`?

No. Sentinels are classified through `errors.Is`, which remains correct when an adapter wraps the error:

```go
if errors.Is(err, gbm.ErrOverflow) {
    // Discard the failed endpoint; retain the completed prefix only if useful.
}
if errors.Is(err, context.Canceled) {
    // Preserve the calling operation's cancellation classification.
}
```

Do not branch on `err.Error()` or string fragments. The package defines distinct `ErrInvalidOption`, `ErrNilInput`, `ErrEmptyInput`, `ErrOrder`, `ErrNonFinite`, `ErrDomain` and `ErrOverflow` sentinels.

<a id="q2718-which-of-the-four-public-facades-should-i-use"></a>

### Q29.18. Which of the four public facades should I use?

| Goal | API |
| :--- | :--- |
| Full, explicitly modeled path | `gbm.Simulate(ctx,p,grid,stream)` |
| Scalar parameters with elapsed times | `gbm.SimulatePath(ctx,initial,mu,sigma,unit,times,stream)` |
| Terminal-only payoff | `gbm.SimulateTerminal(ctx,p,horizon,stream)` |
| One replayable standalone scenario | `gbm.SimulateSeeded(ctx,p,grid,seed,pathID)` |

`SimulateTerminal` still returns `*Result`, not a bare price. `SimulateSeeded` is **not** appropriate for creating a new RNG inside `montecarlo.Sampler.Sample`, because the driver already provides the logical path's stream.

<a id="q2719-how-do-i-bridge-a-gbm-path-into-montecarlosampler-safely"></a>

### Q29.19. How do I bridge a GBM path into `montecarlo.Sampler` safely?

Implement `Dimension() int` and `Sample(ctx,pathID,random)` in your application. Pass the **supplied** `random rng.RNG` to `gbm.SimulateTerminal` or `Simulate`. Return the GBM error unchanged; guard `result==nil || !result.Complete` before constructing a payoff; validate the resulting payoff as finite. Then `montecarlo.Run` can reduce full-horizon samples by path ID. Do not convert `Complete=false` into a successful row. A [complete, runnable call-pricing sampler](GBM.md#10-monte-carlo-option-pricing-bridge) shows the interface.

<a id="q2720-can-a-terminal-only-simulation-price-an-asian-or-barrier-option"></a>

### Q29.20. Can a terminal-only simulation price an Asian or barrier option?

Not when the payoff depends on intermediate values. `SimulateTerminal` returns `[S0,S(T)]` for positive `T`; it cannot describe observed path extrema or averages. Use an explicit time grid for discretely monitored payoffs. **Even then**, a GBM endpoint grid does not certify that a continuous barrier was never crossed between two observations. Continuous monitoring requires additional bridge mathematics outside this package.

<a id="q2721-does-this-package-turn-exchange-sessions-or-nanosecond-series-grids-into-gbm-time"></a>

### Q29.21. Does this package turn exchange sessions or nanosecond `series` grids into GBM time?

No. `series.Validate` uses signed integer nanoseconds and optional cadence checks; GBM uses elapsed `float64` timestamps and **three explicit unit labels**. When composing them, the caller is responsible for checking source integrity, choosing a time origin, converting to elapsed years/days/seconds, and ensuring strict ordering survives floating conversion. There is no automatic trading calendar, interpolation or 252-session annualization.

<a id="q2722-what-drift-should-i-supply-for-a-risk-neutral-dividend-paying-call"></a>

### Q29.22. What drift should I supply for a risk-neutral dividend-paying call?

Under a **caller-chosen** constant-rate risk-neutral model, use `Parameters.Drift=r-q` where `r` is the interest rate and `q` the continuous dividend yield, both per chosen time unit. The transition already subtracts `sigma²/2` in **log coordinates**. Double-subtracting it from the input drift is wrong. Discount a terminal call payoff externally by `exp(-r*T)`. The package neither decides whether the measure is risk-neutral nor fits the model.

<a id="q2723-does-a-simulated-gbm-path-prove-future-market-prices-are-lognormal"></a>

### Q29.23. Does a simulated GBM path prove future market prices are lognormal?

No. Many observed series exhibit jumps, stochastic volatility, leverage effects, serial dependence, calendar discontinuities or changes in regime. GBM is useful as an explicit baseline or scenario generator, not a universal market model. Calibrate and backtest outside GBM; distinguish estimation uncertainty, Monte Carlo sampling error, market-model risk and liquidity/transaction-cost effects.

<a id="q2724-are-timegrid-inputs-and-returned-slices-independent"></a>

### Q29.24. Are `TimeGrid` inputs and returned slices independent?

The caller owns the input `TimeGrid.Values`, which is borrowed read-only during the operation; GBM does not retain or modify it. `Result.Times` and `Result.Values` are detached caller-owned slices, including on runtime failure. Each simulation has its own numeric workspace. Different goroutines may share a stable grid and copied model values but **must not share the same mutable `rng.RNG` concurrently**. Concurrent mutation of an input slice while it is read is unsupported.

<a id="q2725-is-resultisnil-equivalent-to-complete"></a>

### Q29.25. Is `Result.IsNil()` equivalent to `Complete`?

No. `(*Result)(nil).IsNil()` returns true; a non-nil incomplete Result returns false. `IsNil` implements `core.Nilable` pointer-presence semantics, not mathematical success, valid-horizon status, ownership, or a price-domain check. Always inspect **both** the returned error and `Complete`.

<a id="q2726-how-do-i-make-standalone-path-replay-stable"></a>

### Q29.26. How do I make standalone path replay stable?

Use `gbm.SimulateSeeded` or one explicit `rng.Factory.Stream(seed,pathID)` for each logical path. Persist the same model coefficients and units, ordered grid, base seed, logical path ID, RNG revision (`Factory.Version()`) and GBM implementation version when strict audit replay matters. Never derive path ID from a worker slot or reseed after partial failure expecting the prior stream's advanced state to roll back. Identical results across Go/math backends are not promised to the last bit.

<a id="q2727-what-do-meaningful-gbm-tests-and-benchmarks-measure"></a>

### Q29.27. What do meaningful GBM tests and benchmarks measure?

Use independent `sigma=0` analytic solutions, zero-shock Itô-correction oracles, controlled `Normal` sequences, irregular grids, zero-RNG consumption, exact prefix lengths, all sentinel precedence families, positive subnormal boundaries, extreme sigma/tiny-dt cancellation, ownership isolation and Monte Carlo worker 1/4 replay. Keep tests in `package gbm_test` through public API. Benchmark grid lengths **100 and 10,000** with `sigma=0` and `sigma>0`, after prebuilding fixtures; record allocations as well as time. A fixed-precision `math/big` square root has meaningful constant cost even though path complexity is `O(n)`. See [GBM verification](GBM.md#12-testing-benchmarking-and-limitations).

---

<a id="13p-jump-diffusion-faq-merton-compensation-poisson-counts-and-replay"></a>

<a id="faq-jump-diffusion-faq-merton-compensation-poisson-counts-and-replay"></a>

<a id="28-jump-diffusion-faq-merton-compensation-poisson-counts-and-replay"></a>

## 30. Jump Diffusion FAQ: Merton Compensation, Poisson Counts and Replay

<a id="q281-when-should-i-use-jumpdiffusion-instead-of-gbm"></a>

### Q30.1. When should I use `jumpdiffusion` instead of `gbm`?

Use `gbm` when a continuous lognormal diffusion with constant drift and
volatility is the actual assumed model. Use `jumpdiffusion` when you
**explicitly** want independent Poisson arrival counts with lognormally
multiplicative discontinuities at observation-grid endpoints. Both return
positive-price `Result` paths; jumpdiffusion is still **experimental** as a
modeling component and does not calibrate itself to observed crash tails.
The diffusion uses `gbm.Parameters`, not a duplicate parameter type.

<a id="q282-does-this-model-actually-simulate-the-times-of-individual-jumps"></a>

### Q30.2. Does this model actually simulate the times of individual jumps?

No. For `a=lambda*dt`, it draws the integer count `N~Poisson(a)` and one
aggregate normal log jump `N*m+sqrt(N)*s*Z` when needed. The returned
`Times` are **only the requested grid timestamps**. A path may hide a jump
and subsequent recovery inside an interval. Continuous-barrier probability,
intrastep extrema, order-book dynamics and event-by-event sequences need a
different simulator.

<a id="q283-why-is-logjumpmean-not-the-drift-compensator"></a>

### Q30.3. Why is `LogJumpMean` not the drift compensator?

`m=E[Y]` is the mean of the *logarithm* of one price multiplier. The price
jumps by `e^Y`, so its expected **relative arithmetic** jump is
`k=E[e^Y-1]=expm1(m+s^2/2)`. Setting `k=m` biases the expected price, even
if the error looks small on one sample. At `s>0`, Jensen's inequality already
shows why the extra `s^2/2` matters. `math.Expm1` preserves precision when
the exponent is near zero.

<a id="q284-what-exactly-do-compensated-and-uncompensated-mean"></a>

### Q30.4. What exactly do Compensated and Uncompensated mean?

`Compensated` (zero-value enum) subtracts `lambda*k` from the proportional
drift before the Itô `sigma^2/2` correction. The mathematical expected price
is `S0*exp(mu*t)`. `Uncompensated` does not subtract the jump mean and yields
`S0*exp((mu+lambda*k)*t)` when the expectations exist. Both simulate the
same sampled jump/normal sequences for identical RNG states; the deterministic
drift differs. **Neither setting chooses a real-world versus risk-neutral
probability measure automatically.**

<a id="q285-can-i-put-r-q-into-diffusiondrift-and-directly-price-an-option"></a>

### Q30.5. Can I put `r-q` into `Diffusion.Drift` and directly price an option?

Only if you have **separately selected and justified** a risk-neutral jump
measure consistent with the model. Under that assumption, compensated
`Diffusion.Drift=r-q` preserves the desired discounted stock expectation.
The caller still computes the contractual payoff and discounts it by
`exp(-r*T)`; `jumpdiffusion` does not price options or fit a volatility smile.
See the checked `ExampleSimulateTerminal_optionPricing` for a caller-owned
`montecarlo.Sampler` and a put-call-parity diagnostic.

<a id="q286-why-not-replace-a-large-poisson-count-by-a-gaussian-approximation"></a>

### Q30.6. Why not replace a large Poisson count by a Gaussian approximation?

Because `N` is an **integer random variable**. Rounded normals change low
count probabilities and the compound-jump distribution, and can destroy tail
risk comparisons. The package uses product inversion at `0<a<30` and
Hörmann PTRS at `30<=a<=2^40`. There is **no Gaussian fallback**.

<a id="q287-why-does-the-poisson-algorithm-switch-at-a30"></a>

### Q30.7. Why does the Poisson algorithm switch at `a=30`?

For small means, product inversion typically takes `O(a+1)` open uniforms;
for large means, this is wasteful. PTRS proposes a count with transformed
rejection and a squeeze test, using two open uniforms per attempt with
bounded expected work in the intended regime. The threshold is a
**versioned reproducibility boundary**: different branches consume different
RNG sequences. A statistical distribution check does not prove byte-level
sequence parity across the boundary.

<a id="q288-can-the-rejection-loop-hang-indefinitely-on-a-bad-rng"></a>

### Q30.8. Can the rejection loop hang indefinitely on a bad RNG?

No. Both methods are bounded by `2^20` attempts **per interval**, with a
context check on each attempt. Exhaustion returns `ErrBudget` and the already
completed path prefix. `UniformOpen` values must be finite and strictly in
`(0,1)`; out-of-range endpoints return `ErrDomain`, while NaN/Inf returns
`ErrNonFinite`. A custom RNG that blocks inside its method cannot be forcibly
interrupted by a Go context - this is a limitation of the external interface.

<a id="q289-what-are-the-mean-and-count-limits"></a>

### Q30.9. What are the mean and count limits?

The per-interval Poisson mean is restricted to `0<=lambda*dt<=2^40`.
An accepted count must be at most `2^53-1`, so it converts to a float64
integer without loss of integer precision. Too large an interval mean is
`ErrDomain` **before entropy consumption for that interval**. Values are
checked per interval, not only for the model's total horizon.

<a id="q2810-why-is-lambdadt-evaluated-with-extended-precision"></a>

### Q30.10. Why is `lambda*dt` evaluated with extended precision?

Subtracting two large but distinct finite timestamps and then multiplying
by a very small intensity can lose a positive result in binary64. The
kernel forms the exact-input interval and product with a 2304-bit workspace
before the `2^40` range check. If the positive product cannot survive its
required float64 representation (rounds to zero), the simulator returns
`ErrOverflow`; it does **not** pretend the model had `lambda=0`.

<a id="q2811-what-happens-when-intensity0"></a>

### Q30.11. What happens when `Intensity=0`?

After validating both jump coefficients (`m` and `s` still must be finite,
and `s>=0`), `Simulate` calls **`gbm.Simulate` directly**. This preserves
GBM floating-point bits and its RNG consumption on the same starting stream.
There are zero Poisson uniforms and zero jump normals. The result is a new
`jumpdiffusion.Result` wrapper over the detached GBM path, not the same
`*gbm.Result` pointer.

<a id="q2812-when-do-stochastic-draws-occur-exactly"></a>

### Q30.12. When do stochastic draws occur, exactly?

For each positive-intensity admitted step: `Normal()` for diffusion only if
`sigma>0`; then `UniformOpen()` attempts for Poisson; then **one** jump
`Normal()` only if `N>0 && s>0`. When `sigma=0` or `s=0`, its corresponding
normal call is skipped. One-point `[0]` grids consume no interval draws.
Because `rng` may cache a Box-Muller normal, **method order**, not just the
normal count, is part of replay identity.

<a id="q2813-why-does-the-package-not-generate-n-gaussian-jump-draws"></a>

### Q30.13. Why does the package not generate `N` Gaussian jump draws?

The sum of `N` independent `Normal(m,s^2)` marks is conditionally
`Normal(N*m,N*s^2)`. The implementation uses `N*m+sqrt(N)*s*Z` for
`N>0`, so cost does not scale with the realized count. If `s=0` it
produces exactly `N*m` with **no jump normal draw**. This preserves the
fixed-grid *distribution*, not the path of individually timestamped marks.

<a id="q2814-is-s0-m0-really-a-no-jump-simulation"></a>

### Q30.14. Is `s=0, m=0` really a no-jump simulation?

The sampled count still exists and consumes Poisson uniforms for every
positive-intensity interval, but its price multiplier is exactly one. With
`sigma=0`, the price is the deterministic drift trajectory, independent of
the realized counts. Do **not** remove those count draws as an optimization:
it would change the documented RNG consumption protocol. To suppress all
jump entropy, use **`Intensity=0`**, which delegates to GBM.

<a id="q2815-which-of-the-five-facades-should-i-use"></a>

### Q30.15. Which of the five facades should I use?

| Need | Public method |
| :--- | :--- |
| An explicit irregular-grid path | `Simulate(ctx,p,grid,random)` |
| Timestamps already in the model unit | `SimulatePath(ctx,p,times,random)` |
| A single positive expiry or zero-horizon mark | `SimulateTerminal(ctx,p,T,random)` |
| Reproducible stand-alone full path | `SimulateSeeded(ctx,p,grid,seed,pathID)` |
| Reproducible stand-alone maturity | `SimulateTerminalSeeded(ctx,p,T,seed,pathID)` |

All return the canonical `*Result` with `Times`, `Values` and `Complete`.
There is no alternate solver or automatic policy selection in the wrappers.

<a id="q2816-what-physical-time-unit-is-intensity-in"></a>

### Q30.16. What physical time unit is `Intensity` in?

It is **expected jumps per `Diffusion.Unit`**. If the grid is in seconds,
`Intensity=50` means 50 expected arrivals *per second*. If the grid is in
years, `Intensity=2` means 2 expected arrivals *per model year*.
`Diffusion.Drift` scales as inverse time and `Volatility` as inverse square
root time. The package never assumes 252 trading days, 365 calendar days or
an exchange schedule; choose a conversion externally and apply it to the
grid, drift, volatility **and** intensity.

<a id="q2817-why-can-valid-finite-jump-parameters-still-cause-erroverflow"></a>

### Q30.17. Why can valid finite jump parameters still cause `ErrOverflow`?

A finite `m,s` can make `exp(m+s^2/2)-1` unrepresentable as a finite
float64. `Compensated` computes and validates `k` before simulation and
returns a nil result with `ErrOverflow`. Wide arithmetic avoids premature
`s*s` overflow, but cannot make an unrepresentable *final* compensator
valid. `Uncompensated` skips this calculation; a simulated price may still
fail at its publication boundary.

<a id="q2818-why-is-a-positive-subnormal-price-accepted-but-zero-rejected"></a>

### Q30.18. Why is a positive subnormal price accepted but zero rejected?

The model starts at `S0>0`; a strictly positive subnormal is still a valid
binary64 price. Zero is not. `jumpdiffusion` accumulates anchored log growth
in extended arithmetic and publishes only finite `price>0`. If the rounded
candidate becomes `0` or infinity, it returns `ErrOverflow` with the
previously completed prefix. There is **no epsilon clamp** and no
`S_previous*exp(increment)` intermediate that can overflow unnecessarily.

<a id="q2819-what-is-an-incomplete-result-and-can-i-price-with-its-last-value"></a>

### Q30.19. What is an incomplete `Result`, and can I price with its last value?

No. A runtime failure publishes the completed pairs only, with
`len(Times)==len(Values)>=1`, `Complete=false` and non-nil error.
The unfinished interval and its candidate timestamp are absent. An
invalid input or pre-canceled context instead returns **nil result**.
`Result.IsNil()` is pointer identity, not a completed-horizon check.
A `montecarlo.Sampler` must reject a failed/incomplete path, not use its
last completed mark as if it were the requested expiry.

<a id="q2820-what-error-category-takes-precedence-for-invalid-inputs"></a>

### Q30.20. What error category takes precedence for invalid inputs?

Nil context, pre-canceled context, unit/convention mismatch, RNG/grid
presence, grid origin/order and nonfinite timestamps, parameter finiteness,
physical domain, then compensator arithmetic. Timestamps are scanned in
ascending order; a first-index error is not overridden by a different error
at a later index. `ErrBudget` and runtime `ErrDomain`/`ErrOverflow` carry
completed prefixes. Use `errors.Is`, never error-string matching. Zero
intensity preserves relevant underlying `gbm` sentinels through `errors.Is`.

<a id="q2821-how-should-i-implement-montecarlosampler-correctly"></a>

### Q30.21. How should I implement `montecarlo.Sampler` correctly?

Use the path-specific `rng.RNG` supplied by `Sampler.Sample`; call
`SimulateTerminal` or `Simulate` with an immutable model; check **both**
`err` and `Complete`; then return one new fixed-length finite payoff vector.
Do not create `SimulateSeeded` inside the Sampler: the driver already keys
streams by `(Seed,pathID)`. Store seed, path ID semantics, RNG version,
model coefficients and grid for replay; scheduler worker IDs are not path IDs.

<a id="q2822-is-a-modeled-flash-crash-frequency-a-validated-real-world-probability"></a>

### Q30.22. Is a modeled flash crash frequency a validated real-world probability?

No. A fixed-seed stress scenario describes **outcomes under chosen parameters**.
Confidence intervals or Monte Carlo standard errors measure sampling error,
not errors in jump arrival assumptions, jump magnitudes, market volatility,
liquidity, clustering or calibration. The model has independent homogeneous
Poisson arrivals and Gaussian log-jump sizes, not self-exciting arrival rates.

<a id="q2823-does-the-package-require-numpy-or-python"></a>

### Q30.23. Does the package require NumPy or Python?

**No.** The Go implementation only calls methods of `rng.RNG` and Go
standard-library numerics. `poisson.go` cites the published PTRS parameterization
cross-checked against the NumPy 2.2.0 source, but neither NumPy nor Python is
linked, imported or installed to run the model. `THIRD_PARTY_NOTICES.txt` records
source attribution and the NumPy BSD-3-Clause notice, **not** a dependency.
Do not remove it without a provenance/licensing review of the adapted PTRS
source. See [`JUMPDIFFUSION.md`](JUMPDIFFUSION.md#13-algorithm-provenance-and-license-notices).

<a id="q2824-what-tests-protect-the-mathematical-contract"></a>

### Q30.24. What tests protect the mathematical contract?

The external-package suite covers JD01-JD08, fixed-seed compensated moment
checks, independent Poisson frequencies, exact count/draw-order fixtures,
large-mean acceptance thresholds, partial publication, numerical underflow,
context cancellation, result ownership and `core.Nilable`. `bench_test.go`
measures 100/10,000 intervals at per-step means 0.1/50. A passing statistical
test **cannot prove** distributional correctness by itself; independent
acceptance oracles and algebraic expectation identities are also necessary.

For exact formulas, sample code and the complete error matrix, see
[`docs/JUMPDIFFUSION.md`](JUMPDIFFUSION.md),
[`jumpdiffusion/doc.go`](../stochastic/jumpdiffusion/doc.go),
[`jumpdiffusion/example_test.go`](../stochastic/jumpdiffusion/example_test.go)
and [`GBM FAQ`](#27-gbm-faq-exact-lognormal-steps-units-overflow-and-complete-paths).

<a id="13e-hmm-faq---causal-regimes-smoothing-decoding-and-em"></a>

<a id="faq-hmm-faq---causal-regimes-smoothing-decoding-and-em"></a>

<a id="29-hmm-faq---causal-regimes-smoothing-decoding-and-em"></a>

## 31. HMM FAQ - causal regimes, smoothing, decoding and EM

<a id="q291-when-do-i-use-filterstep-filterwithhistory-smooth-or-decode"></a>

#### Q31.1. When do I use `FilterStep`, `FilterWithHistory`, `Smooth` or `Decode`?

They return different mathematical objects. `FilterStep(ctx,prev,x)` returns the causal `P(z_t|x_0:t)` for one new observation and a detachable `FilterState`. `FilterWithHistory` returns those same *causal* distributions at each time, `Smooth` returns `P(z_t|x_0:T-1)` using **future** observations, and `Decode` returns the maximum-joint-probability sequence of states. Viterbi is not the per-row argmax of smoothed probabilities. For online alerts and historically faithful backtests, only the **causal** APIs are appropriate.

<a id="q292-can-adding-tomorrows-observation-change-todays-posterior"></a>

#### Q31.2. Can adding tomorrow's observation change today's posterior?

For a successful causal filter, **no**. At time `t` the recursion reads only the previous normalized log posterior, fixed transition parameters and the current emission score. Appending future observations leaves all preceding filtered rows unchanged (subject to the original and appended calls both succeeding). Smoothing intentionally *can* revise them; in an absorbing two-state model, an initial reassuring event can later be reclassified after successive alarms. See [`HMM.md`](HMM.md#4-causal-forward-and-stateful-replay).

<a id="q293-why-does-loglikelihood-remain-finite-on-100000-small-probability-observations"></a>

#### Q31.3. Why does `LogLikelihood` remain finite on 100,000 small-probability observations?

The package never multiplies hundreds of raw probabilities together. It works in log space and normalizes each Forward step with `LogSumExp`. `LogSumExp(all -Inf)` returns exactly `-Inf` and is classified as `ErrImpossibleSequence` if no categorical state can produce an observation. Gaussian log densities are **not** probabilities and can be positive. Finite inputs that lead to an unrepresentable log-density or total yield `ErrOverflow`, not `ErrImpossibleSequence`.

<a id="q294-what-are-the-accepted-categorical-and-gaussian-shapes"></a>

#### Q31.4. What are the accepted categorical and Gaussian shapes?

Categorical construction requires `Prior[K]`, `Transition[K,K]` and `Emission[K,A]` where `K,A>=1`; observations are `[]uint32` with each symbol `<A`. Gaussian construction requires `Prior[K]`, `Transition[K,K]`, `Means[K,D]`, and `Variances[K,D]` with `D>=1`, finite means and strictly positive finite variances. Gaussian observations are `matrix.Matrix` with **T rows, D columns**. Inputs with missing values, unknown symbols, NaN and infinities are rejected. A numeric signal cannot be used directly as a categorical index without a stable encoder.

<a id="q295-why-does-a-model-with-zero-transitions-or-emissions-fail-at-runtime"></a>

#### Q31.5. Why does a model with zero transitions or emissions fail at runtime?

Exact zero probabilities are legal and remain zero after constructor validation. If at some step every hidden state has zero possible path mass, the sequence is **impossible under the chosen model**, not numerically too small. `Filter`, `Smooth` and `Decode` return nil result plus `ErrImpossibleSequence`; they do not synthesize tiny epsilon mass or a `NaN` posterior. For Gaussian densities with positive variances, the mathematical support is the whole real feature space; nonrepresentable arithmetic is an overflow problem instead.

<a id="q296-why-is-a-previous-filterstate-rejected-after-retraining"></a>

#### Q31.6. Why is a previous `FilterState` rejected after retraining?

`FilterState.ModelID` is a SHA-256 digest of normalized parameters, emission family, dimensions and algorithm revision. `FilterStep` checks the ID, K log posterior elements, `Steps>=1`, finite accumulated log evidence, and log normalization within `1e-12`. Retraining changes parameters and normally changes the ID. **Never** fix an `ErrStateVersion` by editing the public string: initialize a new filter or explicitly migrate the application state under an external, mathematically justified policy. Copying a Go struct does **not** deep-copy its `LogPosterior` slice; call `append([]float64(nil), old.LogPosterior...)` when an independent editable copy is required.

<a id="q297-what-does-pseudocount-do-in-baumwelch"></a>

#### Q31.7. What does `Pseudocount` do in Baum-Welch?

`Pseudocount=lambda>=0` corresponds to symmetric Dirichlet MAP prior `alpha=1+lambda` over prior/transition rows and categorical emission rows. Its optimization target is **data log likelihood plus `lambda * sum(log(simplex cell))`**. With `lambda=0`, the penalty is disabled completely, including exact zero cells. Gaussian means and variances are not Dirichlet-regularized. Never test only whether raw log likelihood increases when `lambda>0`; the objective used for convergence has changed.

<a id="q298-why-cant-i-merge-independent-training-sessions-into-one-long-series"></a>

#### Q31.8. Why can't I merge independent training sessions into one long series?

With independent sequences, each one gets its **own** initial hidden state drawn from Prior. Prior counts sum `gamma_0` over **every** sequence; transition counts sum `xi_t` over **only** `t<T_s-1` inside that sequence. Concatenating sessions invents transitions across boundaries and changes the statistical model. Two independent length-one sessions provide exactly zero observed within-sequence transitions, though both contribute prior and emission responsibilities.

<a id="q299-why-does-fitgaussian-reject-a-positive-initial-variance-below-the-floor"></a>

#### Q31.9. Why does `FitGaussian` reject a positive initial variance below the floor?

`NewGaussian` accepts any strictly positive finite diagonal variance. `FitGaussian` additionally requires **initial variance >= effective `VarianceFloor`**, which defaults to `1e-8` in *feature²* units. The constrained M-step uses `max(empiricalVariance,VarianceFloor)`-it does not add the floor as noise. If the seed is outside the constrained feasible domain, it is `ErrInvalidOption`, not a silently repaired start. Scaling training features changes the physical interpretation of the variance floor; freeze preprocessing units first.

<a id="q2910-what-happens-to-a-dead-hidden-state-with-zero-posterior-occupancy"></a>

#### Q31.10. What happens to a dead hidden state with zero posterior occupancy?

No state is deleted or randomly reseeded. With `lambda=0`, a categorical emission row or transition row with no expected counts keeps its previous values. Gaussian means and variances for a zero-occupancy state remain unchanged. With `lambda>0`, zero-count categorical/transition simplexes are normalized from the pseudocount and become uniform. `Diagnostics.Occupancy` reports final posterior expected visits; its length remains K.

<a id="q2911-does-an-em-error-always-mean-a-nil-model"></a>

#### Q31.11. Does an EM error always mean a nil model?

**No.** Invalid options, invalid input, impossible observations or context cancellation return nil. `ErrNotConverged` means the iteration budget was exhausted and returns the **last accepted immutable model** with `Converged=false`; `ErrNumerical` on objective decline returns the last accepted model for diagnosis. Neither constitutes a successful fit. A lower candidate is **never accepted**. An objective decline of at most two binary64 ULPs that also meets the caller's convergence threshold classifies the previously accepted model as numerically stationary; no declining score is appended. Larger declines still produce `ErrNumerical`. Callers must never silently accept a degraded model. Use `errors.Is` and inspect `Diagnostics.Objective`, `Iterations`, `Converged`, and `Occupancy`.

<a id="q2912-what-does-isnil-test-and-is-an-empty-result-valid"></a>

#### Q31.12. What does `IsNil()` test, and is an empty result valid?

`FilterResult`, `SmoothResult`, `DecodeResult`, `CategoricalFitResult`, and `GaussianFitResult` each implement `core.Nilable`. Their `IsNil()` checks **only whether the receiver pointer is nil**, including typed nil held in an interface. A non-nil zero-valued result is not necessarily a valid inference artifact. A successful `FilterResult` may intentionally have `Posterior==nil` when `ReturnHistory=false`; check `Last` instead. Do not treat a nil history matrix as a failed filter.

<a id="q2913-how-are-input-matrices-validated-without-reflect"></a>

#### Q31.13. How are input matrices validated without `reflect`?

Supported pointer-backed lvlath matrix types implement the nil-safe `IsNil()` convention. The HMM checks the interface for nil, optionally calls `IsNil`, validates dimensions and finite cells via `Matrix.At`, then copies values into private row-major buffers. A custom pointer-backed matrix must implement `IsNil()` to make its typed-nil discoverable without reflection. `*matrix.Dense` is useful for efficient reads, but the O(TK²) transition hot path already operates on private flat parameters and does not access another package's unexported backing slice.

<a id="q2914-is-immutable-model-inference-safe-from-multiple-goroutines"></a>

#### Q31.14. Is immutable model inference safe from multiple goroutines?

Independent `Filter`, `Smooth`, `Decode`, and `FilterStep` calls use per-call workspaces and do not mutate fitted parameters. They are safe concurrently **only while caller-owned input matrices/slices remain unchanged**. Public `FilterState.LogPosterior`, histories, and diagnostics are mutable by their owners and require synchronization if shared for writes. There is no snapshot isolation across concurrent `matrix.Set` calls and no public mutable streaming accumulator.

<a id="q2915-how-much-memory-do-long-sequences-use"></a>

#### Q31.15. How much memory do long sequences use?

Categorical `FilterDefault` requires O(K) live workspace plus immutable model; `FilterWithHistory` returns a T×K matrix. `Smooth` uses O(TK) messages and a detached T×K result; Viterbi stores T×K predecessor indexes. EM additionally materializes `(T_s-1)*K²` pair responsibilities for one sequence at a time. Gaussian batch inference also copies T×D observation cells on input validation. These are **peak live space**, not a promise of zero per-observation allocations: current batch filtering still creates per-step snapshots. Memory budgets are caller-owned even when integer allocation products are checked.

<a id="q2916-where-can-i-see-practical-executable-scenarios-and-independent-proofs"></a>

#### Q31.16. Where can I see practical, executable scenarios and independent proofs?

[`hmm/example_test.go`](../econometrics/hmm/example_test.go) exercises clickstream intent, live market regime monitoring, retrospective incident interpretation, industrial state decoding, and independent-session EM. [`examples/hmm`](../examples/hmm) (when installed) shows a standalone synthetic streaming regime scenario. The `hmm_test` suite checks exact tiny hidden-path enumeration, prefix invariance, state detachment, long-sequence log evidence, Viterbi ties, MAP objective behavior and concurrent inference. The worked formulas and decision boundaries are in [`HMM.md`](HMM.md). Real deployments must separately validate regime semantics, policy thresholds and out-of-sample calibration.

<a id="q2917-why-can-a-normalized-log-posterior-fail-after-a-very-large-gaussian-observation"></a>

#### Q31.17. Why can a normalized log posterior fail after a very large Gaussian observation?

When all states share an emission score near `-5e15`, calculating `log(p)+emission` in raw coordinates may erase the small `log(p)` distinctions. Subtracting a rounded full likelihood then fails to recover them: even equal states can sum to `0.7357` instead of `1`. The current Forward kernel removes the common emission **before** prediction is added, normalizes locally, and accumulates log evidence separately. `FilterStep` retains the original strict `1e-12` state normalization rule; do not increase that threshold to hide a damaged checkpoint.

<a id="q2918-how-can-x-mean-overflow-when-the-gaussian-log-density-is-finite"></a>

#### Q31.18. How can `x-mean` overflow when the Gaussian log density is finite?

For `x=+1.1e308`, `mean=-1.1e308`, `variance=MaxFloat64`, the physical difference is too large for float64, but the standardized residual is finite. The kernel uses direct subtraction whenever it is finite, otherwise `x/sqrt(variance)-mean/sqrt(variance)`; it then calculates the negative half-square in a safe order. A genuinely unrepresentable complete density still returns `ErrOverflow`.

<a id="q2919-why-must-viterbi-differentiate-an-impossible-path-from-log-score-overflow"></a>

#### Q31.19. Why must Viterbi differentiate an impossible path from log-score overflow?

A categorical zero transition makes a path **structurally impossible**. Two finite Gaussian log densities can instead add to less than `-MaxFloat64` while the hidden trajectory remains mathematically supported. Viterbi tracks reachability independently of score, with exceptional wide arithmetic for overflowed candidates. If its winning supported path has an unrepresentable final cost, expect `ErrOverflow`, not `ErrImpossibleSequence`. A losing overflowed branch is not allowed to corrupt a finite winner.

<a id="q2920-why-is-integer-safe-rowscols-still-insufficient-for-a-matrix-buffer"></a>

#### Q31.20. Why is integer-safe `rows*cols` still insufficient for a matrix buffer?

A Go slice also needs addressable **bytes**. For `float64` the checked bound is `rows*cols <= MaxInt/8`; for Viterbi backpointers it is `MaxInt/(IntSize/8)`. Custom virtual matrices with enormous declared shapes are rejected with `ErrOverflow` before their first `At()` read. This prevents the arithmetic `makeslice` panic, but it cannot guarantee available physical memory for every representable buffer.

<a id="q2921-how-does-the-gaussian-m-step-avoid-cancellation-at-1e81"></a>

#### Q31.21. How does the Gaussian M-step avoid cancellation at `1e8±1`?

The E-step computes responsibilities under the same immutable old model in two deterministic passes. The first pass obtains a weighted new mean using compensated scaled differences; the second evaluates squared deviations **around that new mean**, normalized before summing. Therefore `[1e8-1,1e8+1]` has fitted population variance `1`, and `[-1e154,0,1e154]` can produce the finite population variance about `6.67e307`. A changed scalar feature scale requires a consistent external preprocessing policy and a corresponding squared-unit `VarianceFloor`.

<a id="q2922-does-pseudocount1e308-necessarily-make-categorical-em-invalid"></a>

#### Q31.22. Does `Pseudocount=1e308` necessarily make categorical EM invalid?

No. A 2-symbol row with finite expected counts `[1,1]` and a symmetric Dirichlet pseudocount `1e308` still has exact probabilities `[0.5,0.5]`. The package scales counts and lambda before summation rather than computing the overflowing raw denominator `total+2*lambda`. An *actually* unrepresentable penalized objective is a separate numerical failure; it is not grounds for manufacturing a zero-probability row.

---

<a id="13r-arima-faq-conditional-gaussian-fit-schur-constraints-and-anchored-forecasts"></a>

<a id="faq-arima-faq-conditional-gaussian-fit-schur-constraints-and-anchored-forecasts"></a>

<a id="30-arima-faq-conditional-gaussian-fit-schur-constraints-and-anchored-forecasts"></a>

## 32. ARIMA FAQ: Conditional Gaussian Fit, Schur Constraints and Anchored Forecasts

<a id="q301-when-is-arima-preferable-to-acf-gjr-garch-gbm-or-hmm"></a>

### Q32.1. When is ARIMA preferable to ACF, GJR-GARCH, GBM or HMM?

Use `arima` for an explicitly chosen fixed-order **conditional mean model**
for a single, uniformly sampled scalar series, with future level predictions
and marginal Gaussian innovation variances. `acf` measures retrospective
fixed-window correlations; it does not fit an ARIMA model. `gjrgarch` models
causal conditional **variance** of returns, including asymmetric shocks;
ARIMA's single innovation variance is constant under the fitted model.
`gbm` and `jumpdiffusion` generate different assumed price-path laws;
`hmm` models latent regime probabilities. Do not turn any of these into a
joint pipeline without stating the additional modeling assumption.

<a id="q302-which-data-and-orders-are-allowed"></a>

### Q32.2. Which data and orders are allowed?

`Order{AR:p,Difference:d,MA:q}` requires `0<=p,q<=8`, `0<=d<=2`, with
`Order{}` an ordinary white-noise model. All data must be finite and in
ascending **sample** order. Time units, exact spacing and missing dates are
not encoded by `[]float64`: validate those separately (for example via
`series.Validate`) and reject/segment gaps before using ARIMA.

After differencing, `N=n-d`, the conditioning span is `b=max(p,q)`, and
`EffectiveN=N-b`. Fitting requires the **strict** threshold
`EffectiveN > p+q+I(IncludeDrift)+1`. A separately constructed model can
forecast from `n>=d+b+1` levels even when that is too short to estimate
all of its coefficients from scratch.

<a id="q303-does-drift-mean-unconditional-level-growth"></a>

### Q32.3. Does `Drift` mean unconditional level growth?

No. It is the literal intercept `c` in
`y[t]=c+sum(phi_i*y[t-i])+epsilon[t]+sum(theta_j*epsilon[t-j])`, where
`y=Delta^d x`. In stationary differenced coordinates,
`E[y]=c/(1-sum(phi))`. Thus an AR(1) with `phi=0.5,c=1` has stationary
expected increment `2`, **not** `1`, when `d=1`. With `d=2`, a nonzero
intercept can represent an average acceleration, not a constant trend.

`FitWithoutDrift` fixes `c=0`; `FitWithDrift` fits it. `New` does neither:
it validates explicitly supplied `Parameters.Drift` without an inclusion flag.

<a id="q304-why-does-arima-not-have-an-exact-kalman-log-likelihood"></a>

### Q32.4. Why does ARIMA not have an exact Kalman log likelihood?

This package implements **conditional Gaussian** likelihood with
`b=max(p,q)`. It sets `epsilon[t]=0` for `t<b`, uses those samples only
as conditioning lag values, and forms SSE solely from `t>=b`.
`InnovationVariance=SSE/EffectiveN` is the profiled MLE denominator, not
`n`, `n-1` or a sample-variance degrees-of-freedom correction.
The reported objective is the **negative total** conditional Gaussian
log likelihood; `FitResult.LogLikelihood` has the opposite sign.

Exact diffuse state-space/Kalman MLE would use a different likelihood
initialization and is **not** a hidden fallback. Comparisons with
statsmodels/R require matching this conditioning, MA sign and drift
convention first.

<a id="q305-why-does-a-constant-series-fail-instead-of-producing-zero-variance"></a>

### Q32.5. Why does a constant series fail instead of producing zero variance?

Exactly zero effective SSE would require `log(0)` in a profiled Gaussian
likelihood and a nonpositive innovation variance. This version has no
separate deterministic zero-noise model. It returns `ErrSingular` instead
of inventing a variance floor or marking an undefined objective as success.
For caller-supplied `New` parameters, `InnovationVariance` must be finite
and strictly positive.

<a id="q306-what-happens-to-an-arma-root-at-exactly-one"></a>

### Q32.6. What happens to an AR/MA root at exactly one?

`New` checks the AR polynomial `1-sum(phi_i*z^i)` and MA polynomial
`1+sum(theta_j*z^j)` using a Schur step-down recurrence. Every reflection
coefficient must satisfy **strictly** `abs(k)<1`; equality is invalid.
For AR(1), `phi=1` gives `ErrNonStationary`; for MA(1), `theta=1` gives
`ErrNonInvertible`. The solver uses `k=tanh(u)` but rejects a candidate
rounded to exactly +/-1 rather than silently clipping it.
The MA check uses **negative** theta as its stable-polynomial coefficients;
reversing this sign would change the model.

<a id="q307-where-do-the-integration-anchors-come-from"></a>

### Q32.7. Where do the integration anchors come from?

From the original observed `history` passed to *this particular* Forecast
call. For `d=1`, the first predicted level adds the predicted difference
to `history[n-1]`. For `d=2`, first accumulate against the last **observed
slope** `history[n-1]-history[n-2]`, then against the last actual level.

```text
history = [1, 3, 6], d=2, future second differences = [0, 0, 0]
last level = 6; last slope = 6-3 = 3
future levels = [9, 12, 15]
```

Do not initialize either anchor at zero. Do not pass pre-differenced data
to a model that still specifies `Difference>0`.

<a id="q308-how-is-the-ma-part-forecast-when-future-errors-are-unknown"></a>

### Q32.8. How is the MA part forecast when future errors are unknown?

`Forecast` recomputes historical conditional residuals using the same
burn-in as `Fit`. A historical innovation at index `t` can enter a future
MA term while its lag remains within `q`. **All future innovations are set
to conditional mean zero**, not recycled from the most recently observed
error. For `theta=+0.5`, `history=[0,2]` and `b=1`, we obtain
`epsilon[0]=0`, `epsilon[1]=2`, and the first two predicted means `[1,0]`.
The sign of the first forecast is a useful independent test.

<a id="q309-why-are-integrated-forecast-variances-increasing"></a>

### Q32.9. Why are integrated forecast variances increasing?

The stationary ARMA impulse response satisfies `psi[0]=1` and
`psi[j]=theta[j]+sum(phi_i*psi[j-i])`; apply one cumulative sum for `d=1`
or two for `d=2` to obtain `Psi[j]`. The marginal horizon-h variance is
`sigmaSquared*sum_{j=0}^{h-1}Psi[j]^2`. For a random walk with
`sigmaSquared=2`, the first three values are `[2,4,6]`; for a twice
integrated unit-variance white noise they are `[1,5,14]`.

These are **innovation-only marginal** uncertainties. There is no
`H x H` forecast covariance, estimated-parameter uncertainty, joint
simultaneous-horizon band or tail-risk calibration guarantee.

<a id="q3010-which-convenience-wrapper-should-i-select"></a>

### Q32.10. Which convenience wrapper should I select?

| Purpose | Canonical facade |
| --- | --- |
| Fixed `(p,d,q)` and custom solver controls | `arima.Fit(ctx, values, arima.Options{...})` |
| Explicit differenced-space intercept | `arima.FitWithDrift(ctx, values, order)` |
| Explicitly zero intercept | `arima.FitWithoutDrift(ctx, values, order)` |
| Stationary ARMA with `d=0` | `arima.FitARMA(ctx, values, p, q, includeDrift)` |
| Integrated white noise (with optional drift) | `arima.FitIntegrated(ctx, values, d, includeDrift)` |
| One-step level **and variance** | `model.ForecastNext(ctx, history)` |
| Several horizons | `model.Forecast(ctx, history, horizon)` |

Wrappers preserve the result type and error classes; none invents an
alternative likelihood or silently chooses a model order.

<a id="q3011-what-does-errnotconverged-publish"></a>

### Q32.11. What does `ErrNotConverged` publish?

A **last accepted** `FitResult` with `Diagnostics.Converged=false` and
`ErrNotConverged`. It may be inspected for model development, but is not a
successful deployment candidate. `Diagnostics.Iterations` counts accepted
L-BFGS steps, and `Objective[0]` is the initialized loss (later values are
accepted losses only). A failed search does not publish its rejected trial.
A pre-canceled or subsequently canceled context returns `nil,ctx.Err()`;
there is no cancellation partial result.

Use:

```go
fit, err := arima.Fit(ctx, observed, opts)
if errors.Is(err, arima.ErrNotConverged) {
    // fit can be a diagnostic candidate; do not deploy it automatically.
    return
}
if err != nil || fit == nil || !fit.Diagnostics.Converged {
    return
}
// The application still needs a holdout and model-approval policy.
```

This snippet assumes `ctx`, `observed` and `opts` are already defined;
for a complete runnable pipeline use [`ARIMA.md`](ARIMA.md).

<a id="q3012-what-is-the-error-precedence"></a>

### Q32.12. What is the error precedence?

For `Fit`: context, order/solver options, nil input, empty input,
effective sample length, then nonfinite input and numerical evaluation.
For `Forecast`: context, initialized model and positive horizon, nil/empty
history, minimum length, nonfinite history, allocation admission, then
computation. For `New`: order/parameter lengths, finite scalars, positive
variance, finite coefficient arrays, then Schur stability/invertibility.

A nil context returns `ErrInvalidOption`, while an already canceled context
returns `ctx.Err()` **before** other validation. Use `errors.Is`; no failure
is diagnosed through substrings in error text. `ErrNonFinite` describes
invalid **caller data**; `ErrOverflow` describes invalid **computed data**.

<a id="q3013-are-returned-arrays-detached-and-is-the-model-thread-safe"></a>

### Q32.13. Are returned arrays detached and is the model thread-safe?

Yes. `New` owns copies of input coefficient slices. `Model.Parameters()`
returns new AR/MA slices; returned forecast means/variances and accepted
objective histories are detached. A `Model` is immutable and independent
Forecast calls can execute concurrently with stable caller-owned inputs.
The caller may **not** mutate a history slice during a Forecast call.

`FitResult.IsNil()` and `ForecastResult.IsNil()` test **pointer presence
only**, including when a typed-nil pointer is stored in `core.Nilable`.
They do not test convergence or field completeness.

<a id="q3014-is-modelid-proof-of-source-data-integrity"></a>

### Q32.14. Is `Model.ID()` proof of source-data integrity?

No. It is a deterministic SHA-256 **content identifier** of the model
method/version, order, canonical binary64 parameters, drift and variance.
`+0` and `-0` have identical canonical floating encoding. It does not
include the original training feed, timestamp ledger, data permissions,
authorization or external checkpoint content. Authenticate externally and
keep a separate model registry/source-lineage record. A nil or zero-value
model returns an empty ID; a zero-value model cannot forecast.

<a id="q3015-can-i-append-future-observations-and-still-claim-prefix-causality"></a>

### Q32.15. Can I append future observations and still claim prefix causality?

A forecast at a fixed origin reads only the history supplied to that call.
To evaluate a chronological holdout, fit on a **frozen training prefix**;
for each next observation, call `ForecastNext` on the prefix ending just
*before* it, record the prediction, and only then reveal the observation.
Using the whole dataset before splitting or conditioning on a future
observation invalidates a predictive backtest. A new origin intentionally
has more information and therefore may produce a different forecast.

<a id="q3016-is-the-forecast-computation-linear-in-horizon-memory"></a>

### Q32.16. Is the forecast computation linear in horizon memory?

Yes. The horizon impulse buffer and marginal variance arrays require
`O(H)` space. Historical residual reconstruction adds `O(N)` workspace,
and total forecast time is `O((N+H)*(p+q+d+1))`. The implementation
never forms a dense `H x H` covariance matrix. Avoid interpreting this as
a guaranteed memory limit for arbitrarily large H; allocation-size guards
cannot predict operating-system OOM.

<a id="q3017-what-should-i-check-before-approving-an-arima-baseline"></a>

### Q32.17. What should I check before approving an ARIMA baseline?

Establish cadence and missing-data policy; justify `p,d,q` and drift;
require `err==nil` **and** convergence; test that residual behavior is
adequately modeled on independent chronological holdout data; compare to
a naive persistence or seasonal baseline; inspect stability across
recalibration windows and extreme numerical regimes; evaluate uncertainty
coverage **without** treating innovation variance as full parameter risk;
and record an externally authenticated model/data revision. Application
thresholds, economic consequences and approvals remain outside ARIMA.

**Further reading:** [`ARIMA.md`](ARIMA.md),
[`arima/doc.go`](../econometrics/arima/doc.go),
[`arima/example_test.go`](../econometrics/arima/example_test.go),
[`examples/arima/main.go`](../examples/arima/main.go),
[`ACF.md`](ACF.md) and [`SERIES.md`](SERIES.md).

---

<a id="13q-gjr-garch-faq-causal-variance-leverage-qmle-and-model-release"></a>

<a id="faq-gjr-garch-faq-causal-variance-leverage-qmle-and-model-release"></a>

<a id="31-gjr-garch-faq-causal-variance-leverage-qmle-and-model-release"></a>

## 33. GJR-GARCH FAQ: Causal Variance, Leverage, QMLE and Model Release

<a id="q311-when-should-i-use-gjr-garch-rather-than-gbm-merton-jumps-acf-or-hmm"></a>

### Q33.1. When should I use GJR-GARCH rather than GBM, Merton jumps, ACF or HMM?

Use `gjrgarch` to **measure conditional return variance and its sign-dependent
persistence**. `gbm` and `jumpdiffusion` simulate price-path distributions
under explicitly chosen stochastic assumptions; `acf` measures
*fixed-window* lag correlation and is not a causal volatility filter; `hmm`
models latent states with filtering and future-conditioned smoothing. None of
these packages automatically establishes an empirical GJR fit. Combining them
requires an application-owned modeling assumption, not a hidden adapter.

<a id="q312-why-does-filter-return-the-initial-variance-as-its-first-element"></a>

### Q33.2. Why does `Filter` return the initial variance as its first element?

The contract defines `h[t]` as the variance **assigned to return[t] before
return[t] is observed**. Thus `h[0]=initialVariance`, and its first residual
may influence only `h[1]`. Using `epsilon[0]` inside `h[0]` would leak the
observation into its own risk estimate. Appending a valid future suffix cannot
revise an existing variance prefix when the starting variance is fixed.

<a id="q313-what-is-stored-in-state-and-how-do-i-resume-an-online-filter"></a>

### Q33.3. What is stored in `State` and how do I resume an online filter?

`InitialState(firstReturn,h0)` constructs `State{LastResidual:epsilon[0],
LastVariance:h[0],Steps:1,ModelID:...}`. `Step(previous,nextReturn)` consumes
exactly one later return and creates the next independent value. Copy the
previous `State` and persist the feed's source offset **outside this package**.
On restart, validate the feed offset and model version before continuing.
A zero `State`, mismatched ID, nonfinite variance/residual, `h<=0` or `Steps=0`
returns `ErrStateVersion`; do not invent a posterior from zero-value fields.
The identity is a **model-compatibility hash**, not authentication of a mutable
external checkpoint.

<a id="q314-does-the-current-return-determine-its-own-predicted-variance"></a>

### Q33.4. Does the current return determine its own predicted variance?

**No.** For each call:

```text
old State(epsilon[t],h[t])
    -> h[t+1] = Omega + shock(epsilon[t]) + Beta*h[t]
    -> epsilon[t+1] = nextObservedReturn - Mean
    -> new State(epsilon[t+1],h[t+1])
```

The incoming residual must be recorded only after the next variance is fixed.
`ForecastNextVariance(oldState)` uses the same prior shock without changing
state; it can be queried *before* the next market observation arrives.

<a id="q315-is-a-negative-gamma-invalid-or-a-mistake"></a>

### Q33.5. Is a negative Gamma invalid or a mistake?

Not necessarily. Valid parameters satisfy `Omega>0`, `Alpha>=0`, `Beta>=0`,
`Alpha+Gamma>=0`, and `rho=Alpha+Beta+Gamma/2<1`. Negative `Gamma`
is legitimate when downside shocks produce a **smaller** subsequent conditional
variance response than equal-sized positive shocks. The indicator is strictly
`epsilon<0`, so `+0` and `-0` use the nonnegative-shock coefficient.

<a id="q316-why-is-persistence-alphabetagamma2-instead-of-alphabetagamma"></a>

### Q33.6. Why is persistence `Alpha+Beta+Gamma/2` instead of `Alpha+Beta+Gamma`?

For **symmetric**, unit-variance standardized innovations,
`E[z²*I(z<0)]=1/2`. Only half the asymmetric shock contribution enters
the unconditional second-moment recurrence. The resulting stationary level
is `Omega/(1-rho)`. For skewed innovation distributions the expectation must
be rederived; GJR-GARCH v1 deliberately does not support a skewed likelihood.

<a id="q317-why-is-the-first-forecast-different-from-the-remaining-horizons"></a>

### Q33.7. Why is the first forecast different from the remaining horizons?

The first forecast is based on the **known** last residual: its exact sign and
magnitude are in `State`. Later residuals are unknown. `ForecastVariance`
therefore uses the expected recursion `Omega+rho*h` from the second forecast
onward. `ForecastVolatility` returns `sqrt(E[h])`, not `E[sqrt(h)]` or a
full predictive distribution. A 10-day Gaussian `z*sqrt(sum(forecastVariances))`
is a planning proxy, not a calibrated tail-risk or VaR/ES guarantee.

<a id="q318-does-a-variance-floor-repair-an-otherwise-invalid-fit"></a>

### Q33.8. Does a variance floor repair an otherwise invalid fit?

**No.** `VarianceFloor` is a hard feasibility bound in **squared return
units**. Fit requires `Omega>=VarianceFloor` and nonnegative shock/lag
coefficients; a computed variance below the floor causes candidate rejection.
Clamping the likelihood's `h[t]` after computation would change the objective,
its derivatives, and the stochastic model. `New` has no QMLE floor requirement;
therefore constructing a valid `Model` does **not** prove that the model is a
feasible candidate for a particular Fit policy.

<a id="q319-how-is-qmle-different-from-maximum-likelihood-and-from-the-fit-result"></a>

### Q33.9. How is QMLE different from maximum likelihood and from the fit result?

The Gaussian conditional log-likelihood is used as a **quasi**-likelihood:
innovations need not actually be Gaussian for it to be a useful estimation
criterion under additional assumptions. The objective is *negative average*
log-likelihood, while `FitResult.LogLikelihood` is the **total**, nonnegated
quantity. `Diagnostics.Objective[0]` corresponds to the requested initial
point; later entries correspond only to accepted optimizer moves. A lower
training objective does not certify predictive accuracy or standard errors.

<a id="q3110-why-does-the-initial-variance-affect-the-analytic-gradient"></a>

### Q33.10. Why does the initial variance affect the analytic gradient?

Every evaluated parameter candidate uses `h[0]=Omega/(1-rho)`, not a frozen
variance from the initial solver iterate. Changing `Omega`, `Alpha`, `Gamma`
or `Beta` changes both the current h[0] and every later recurrence. The
analytic score differentiates those dependencies and the explicit
`epsilon[t]=r[t]-Mean` derivative. Dropping the initial derivative may still
produce superficially decreasing objectives, but it is **not** the derivative
of the documented likelihood.

<a id="q3111-can-evaluategaussianqmle-score-held-out-data"></a>

### Q33.11. Can `EvaluateGaussianQMLE` score held-out data?

It evaluates a **fixed candidate** with a fresh stationary `h[0]` and returns
`Objective`, `LogLikelihood`, `Gradient`, and `Observations`; it neither fits
parameters nor continues an earlier posterior. This is useful for an
independently initialized window or numeric-gradient audit, **not** for an
already-live conditional log-score. For a chronological holdout, continue
from the last training State and score each observation using the variance
forecast *before* updating with that same observation. The runnable pipeline
is in [`GJRGARCH.md`](GJRGARCH.md#5-conditional-gaussian-qmle-and-analytic-score).

<a id="q3112-what-if-fit-returns-a-model-together-with-errnotconverged"></a>

### Q33.12. What if `Fit` returns a model together with `ErrNotConverged`?

Keep the prior production model. A non-nil `*FitResult` can be a **diagnostic
candidate**, not an approved replacement. Inspect both `errors.Is(err,
gjrgarch.ErrNotConverged)` and `result.Diagnostics.Converged`; `IsNil()`
checks pointer presence only. A canceled context before initial evaluation
returns `nil,ctx.Err()`; a later cancellation can return the last validated
candidate with `ctx.Err()`. No false success or unmarked fallback is allowed.

<a id="q3113-which-input-errors-take-precedence"></a>

### Q33.13. Which input errors take precedence?

For Fit the order is context, option validation including `Initial`, nil
input, empty input, full nonfinite scan, then numerical computation. A nil
context is `ErrInvalidOption`; a previously canceled context returns its
original context error. `ErrNonFinite` is invalid **caller input**;
`ErrOverflow` is unrepresentable **arithmetic**. A foreign state or invalid
posterior h is `ErrStateVersion`. Classify every branch with `errors.Is`;
never match error-message text.

<a id="q3114-are-models-shareable-and-do-returned-arrays-alias-caller-data"></a>

### Q33.14. Are models shareable, and do returned arrays alias caller data?

`Model` is immutable and safe for independent concurrent read-only inference
with stable inputs. `State` is a copied value; the caller must serialize
updates of its own mutable state variable. Input return slices are not
mutated or retained, but concurrent mutation during a call is unsupported.
`Filter`/forecast slices are detached; `FitResult.Clone()` deep-copies the
mutable diagnostics while sharing the safe immutable model. A successful
`Step` and `ForecastNextVariance` avoid result-slice allocations.

<a id="q3115-what-do-i-need-before-using-a-gjr-estimate-for-collateral-or-var"></a>

### Q33.15. What do I need before using a GJR estimate for collateral or VaR?

Validate a continuous return sampling frequency and mask-aware price
conversion; retain raw source timestamps; choose the economic shock law and
parameter start explicitly; check `err==nil` and convergence; compare with a
symmetric GARCH and fixed-volatility baseline on **strictly held-out** data;
inspect standardized residual dynamics and tails; assess parameter stability
and forecast calibration; obtain independent model-risk approval. GJR's
conditional variance is one input to a risk framework, not its release gate.

**Further reading:** [`GJRGARCH.md`](GJRGARCH.md),
[`gjrgarch/doc.go`](../econometrics/gjrgarch/doc.go),
[`gjrgarch/example_test.go`](../econometrics/gjrgarch/example_test.go) and
[`examples/gjrgarch/main.go`](../examples/gjrgarch/main.go).

---

<a id="13v-ema-faq-exact-smoothing-seeds-and-checkpoints"></a>

<a id="faq-ema-faq-exact-smoothing-seeds-and-checkpoints"></a>

<a id="32-ema-faq-exact-smoothing-seeds-and-checkpoints"></a>

## 34. EMA FAQ: Exact Smoothing, Seeds, and Checkpoints

<a id="q321-which-ema-entry-point-should-i-use"></a>

### Q34.1. Which EMA entry point should I use?

Use `ema.ComputeSMA(ctx, values, period)` for a first-P-mean seed and
`ema.ComputeFirst(ctx, values, period)` for immediate first-observation readiness.
`Compute(ctx, values, Options{Period: p, Seed: seed})` is the canonical batch
facade. `NewSMA`, `NewFirst`, and `New` select the same policies for
`Stream.Push(ctx, value)`. All wrappers delegate without different arithmetic.
There is no `ComputeDefault`, default period, or `WithAlpha` API. `Options{}`
returns `ErrInvalidOption`; period must satisfy `1 <= Period < MaxInt`.

<a id="q322-why-are-the-first-output-values-zero-is-an-empty-history-an-error"></a>

### Q34.2. Why are the first output values zero? Is an empty history an error?

In SMA mode, indexes before `Period-1` contain `+0/false`: the seed is not ready.
A true zero is `+0/true`. Never infer readiness from payload alone. Nil and empty
inputs succeed with a non-nil Result and non-nil empty Values/Valid arrays after
context/options checks. A shorter-than-period SMA history also succeeds, fully
masked. `Result.IsNil()` returns only `r==nil`, including typed-nil interface use.
There is no `ErrInsufficient` or single-input `ErrShape` in EMA.

<a id="q323-does-ema-accept-negative-values--0-and-subnormals"></a>

### Q34.3. Does EMA accept negative values, -0, and subnormals?

Yes. All finite binary64 values are admitted; NaN and either infinity are not.
Negative values can represent signed residuals, power export, or other physical
levels. Every zero output is canonical +0. P1 directly returns the current input
without involving the preceding state; -0 becoming +0 is the explicit bit-identity
exception. Correctly rounded underflow to +0 is successful and can be valid.

<a id="q324-why-does-another-ema-implementation-disagree-by-a-few-bits"></a>

### Q34.4. Why does another EMA implementation disagree by a few bits?

Compare seed, input domain, period, arithmetic order, and zero policy first.
This package uses an exact sum for SMA seeding and one nearest-even rounding of
`((P-1)*previous + 2*x)/(P+1)` at each mature step. `previous` is already rounded.
Rounded alpha, a running seed mean, FMA grouping, or an unrounded entire-history
formula need not match. A matching period number does not imply matching bits.
The private MACD kernel is not silently replaced or imported by EMA.

<a id="q325-why-not-simplify-the-step-to-previous--alphax-previous"></a>

### Q34.5. Why not simplify the step to previous + alpha*(x-previous)?

Because `x-previous` can overflow for equal opposite MaxFloat64 inputs even
when the weighted mean is exactly zero at P3. FMA cannot recover the lost finite
difference. Naively evaluating the affine numerator in float64 can overflow too.
The implementation combines exact binary64 integer units and exact integer
weights; convexity then guarantees a finite result between finite operands.
See the [numerical proof](EMA.md#3-exact-mathematics-and-finite-range-proof).

<a id="q326-is-seedsum-just-debugging-data-why-can-its-string-be-so-long"></a>

### Q34.6. Is SeedSum just debugging data? Why can its string be so long?

No. During incomplete SMA warmup, Current is deliberately +0 and SeedSum is
necessary for continuation. It stores an exact signed integer in units of the
smallest subnormal, `2^-1074`; even ordinary physical values need many decimal
integer digits in those units. `[1e308,1,-1e308]` retains the unit and seeds to
RN64(1/3), not zero. At seed completion the accumulator is cleared and SeedSum
becomes `"0"`; First mode always uses `"0"`.

The format is bounded, not an arbitrary-length rational state: 34 uint64 words,
a 660-byte maximum ASCII string, grammar `0|-?[1-9][0-9]*`, and the magnitude
bound `abs(sum) <= Count*MaxBinary64Units`. `+1`, `-0`, leading zeros, Unicode
digits, whitespace, and exponent notation are rejected.

<a id="q327-why-does-restore-reject-a-snapshot-that-looks-reasonable"></a>

### Q34.7. Why does Restore reject a snapshot that looks reasonable?

Check `Version==1`, `Algorithm=="ema/affine-rn/v1"`, and exact Options equality
with a target already constructed by New. Current must be finite and zero-canonical.
SMA with Count<Period requires Current=+0 and a valid bounded SeedSum. Count zero
requires an empty mathematical state; mature SMA and every First state require
SeedSum="0". Snapshot{} from nil/zero Stream is not an initialized empty snapshot.

Every malformed/incompatible state returns `ErrStateVersion` without changing
the target. Nil Restore returns `ErrNilInput`; Restore on Stream{} returns
`ErrStateVersion`. Saved Options mismatch is not a constructor option error.
Do not change the version label to force acceptance of incompatible arithmetic.

<a id="q328-does-restore-prove-that-the-checkpoint-or-its-source-offset-is-authentic"></a>

### Q34.8. Does Restore prove that the checkpoint or its source offset is authentic?

No. Checks validate necessary schema, phase, finite-value, and magnitude conditions;
they do not reconstruct historical observations or prove provenance. The snapshot
has no instrument ID, time, feed cursor, signature, or authentication tag. Restore
can also intentionally rewind an existing stream. Authenticate an outer envelope
and atomically persist the numeric state with its last accepted source event.
Read the [failover example](../indicators/ema/example_test.go) and
[complete replay program](EMA.md#7-complete-checkpoint-and-replay-program).

<a id="q329-how-should-i-serialize-a-snapshot-without-losing-its-meaning"></a>

### Q34.9. How should I serialize a snapshot without losing its meaning?

Use a typed Snapshot or typed envelope with exact uint64 fields and finite binary64
round trips. Keep SeedSum as a string. Decoding through `map[string]any` converts
JSON numbers to float64 by default and can lose Count bits above 2^53; formatting
Current with a display precision can change continuation. Go's typed codec is
covered by `TestSnapshot_TypedJSONPreservesFiniteBits`; other codecs need their
own bit/count round-trip checks. [JSON decoding semantics](https://pkg.go.dev/encoding/json#Unmarshal).

Apply input-size limits before decoding untrusted messages. Restore rejects an
already supplied oversized string without a new allocation, but cannot undo a
huge allocation performed by your transport. A period outside a 32-bit target's
int range is not made portable by matching the snapshot version.

<a id="q3210-can-i-retry-an-invalid-or-canceled-observation"></a>

### Q34.10. Can I retry an invalid or canceled observation?

Yes. A failed Push returns Value{} and leaves all recurrence fields untouched.
Do not advance your source offset on failure. This complete law-demo contrasts
nonfinite rejection, deterministic cancellation, and one successful retry:

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/indicators/ema"
)

// main retries a rejected observation without consuming a sample twice.
// Invalid input and cancellation are distinct errors with the same rollback guarantee.
// Implementation:
//   - Stage 1: finish a three-observation SMA seed.
//   - Stage 2: reject NaN and a deterministically canceled attempt.
//   - Stage 3: retry with an active context and inspect the accepted count.
//
// Behavior highlights:
//   - Snapshot equality checks all public state fields without reflection.
//
// Inputs:
//   - A small finite sensor fixture plus explicitly invalid attempts.
//
// Returns:
//   - Deterministic error classification, rollback, and final readiness output.
//
// Errors:
//   - Unexpected setup/retry errors are printed before dependent state is read.
//
// Determinism:
//   - Cancellation is explicit, not timeout-based.
//
// Complexity:
//   - Fixed O(W) stream work; snapshots are outside the allocation-sensitive loop.
//
// Notes:
//   - Successful warmup is accepted even though it returns Value{}.
//
// AI-Hints:
//   - Never advance a source offset until Push returns a nil error.
func main() {
	const period = 3            // The fixture has a complete seed before failures are injected.
	ctx := context.Background() // Reuse the same valid context for successful calls.
	stream, err := ema.NewSMA(period)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for _, measurement := range []float64{10, 12, 11} { // Seed equals exactly eleven.
		if _, err := stream.Push(ctx, measurement); err != nil {
			fmt.Println("error:", err)
			return
		}
	}
	before := stream.Snapshot()           // Save state before either unsuccessful attempt.
	_, err = stream.Push(ctx, math.NaN()) // A nonfinite observation is never accepted.
	fmt.Printf("nan-rejected=%t rollback=%t\n", errors.Is(err, ema.ErrNonFinite), before == stream.Snapshot())
	canceled, cancel := context.WithCancel(ctx) // Create deterministic cancellation.
	cancel()                                    // Cancel before Push, without timing assumptions or sleeps.
	_, err = stream.Push(canceled, 13)          // The same intended observation has not been consumed.
	fmt.Printf("cancel-rejected=%t rollback=%t\n", errors.Is(err, context.Canceled), before == stream.Snapshot())
	value, err := stream.Push(ctx, 13) // Retry the observation once with an active context.
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("retry-count=%d value=%.0f ready=%t\n", stream.Snapshot().Count, value.Value, value.Valid)
	// Output:
	// nan-rejected=true rollback=true
	// cancel-rejected=true rollback=true
	// retry-count=4 value=12 ready=true
}
```

Do not generalize the code into silently discarding all errors. A gap or bad
measurement may require pausing the feed or replaying corrected history. A
successful warmup Value{} is different: its nil error means Count did advance.

<a id="q3211-which-error-wins-when-several-things-are-wrong"></a>

### Q34.11. Which error wins when several things are wrong?

Compute: context, options, output-size admission, finite-input scan, calculation.
Push: context, receiver state, finite input, counter capacity, candidate, final
context check, commit. Thus nil context wins even with a nil Push receiver.
After entry, an input error racing cancellation has no fixed ordering beyond
which is detected first. Restore has no context argument. Use `errors.Is`, not
string matching. [Complete error table](EMA.md#4-readiness-values-and-error-precedence).

<a id="q3212-can-cancellation-arrive-after-the-last-check"></a>

### Q34.12. Can cancellation arrive after the last check?

Yes. Checks are cooperative, not a scheduling barrier. A cancellation observed
before publication prevents commit; one arriving after the final check cannot
retroactively revoke success. Compute checks at least every 1024 observations
in each of its two scans and immediately before publishing. Push checks at entry
and just before commit. A custom Context must be a valid implementation; its
own allocations and work are outside EMA's hot-path guarantee.

<a id="q3213-what-does-count-exhaustion-mean-does-reset-change-the-period"></a>

### Q34.13. What does Count exhaustion mean? Does Reset change the period?

Count tracks accepted observations, including SMA warmup. Count==MaxUint64 can
be restored for a mature stream, but another Push returns ErrOverflow rather
than wrapping. Reset clears count/current/seed and keeps Options; it deliberately
starts a new history, not a hidden continuation after overflow. To change period
or seed, construct a new stream and apply the desired history policy explicitly.

<a id="q3214-may-i-share-a-stream-or-copy-a-result"></a>

### Q34.14. May I share a Stream or copy a Result?

One Stream has one owner; concurrent Push/Reset/Restore/Snapshot needs an external
lock. Error atomicity does not mean thread safety. Independent streams/batches
are safe with stable inputs. Each successful Compute owns its arrays, but an
ordinary value-copy of Result shares those arrays. Result.IsNil checks pointer
presence only and says nothing about safe concurrent mutation or readiness.

<a id="q3215-why-did-push-allocate-in-my-service-benchmark"></a>

### Q34.15. Why did Push allocate in my service benchmark?

Separate library work from your caller's work. Preconstruct the stream and fixture,
reuse a context, and exclude JSON, Snapshot, logging, formatting, and transport
from the timer. Internal Push arithmetic is allocation-free, including warmup and
seed completion. Snapshot may allocate a nonzero seed string; a custom Context.Err
can allocate independently. Run `TestStream_ZeroAllocsPush` and the mature,
warmup, and adversarial Push benchmarks on the deployment toolchain.

<a id="q3216-does-period-mean-duration-can-i-correct-or-repeatedly-push-an-open-bar"></a>

### Q34.16. Does period mean duration? Can I correct or repeatedly push an open bar?

Period counts observations. EMA neither resamples time nor recognizes duplicate
sequence IDs or bar revisions. Repeated Push calls are new observations. Admit
only caller-selected available observations, handle gaps explicitly, and keep the
same cadence/units/instrument. Corrected history requires replay from a checkpoint
before the first changed observation, or Reset and a complete recomputation.

<a id="q3217-is-the-returned-level-a-previous-baseline-anomaly-score-or-a-keltner-channel"></a>

### Q34.17. Is the returned level a previous-baseline anomaly score or a Keltner channel?

Neither. Push's returned level includes the current sample. To score against a
prior baseline, retain the previous accepted Value before calling Push and guard
its readiness. Thresholds, raw safety checks, calibration, and actions stay
external. A Keltner centerline still needs a separately defined width calculation
and aligned readiness; this package provides no ATR, bands, or trading decisions.
Use [Keltner](KELTNER.md) for the published EMA/ATR composition.
See the [latency tutorial](TUTORIAL.md#11w-ema-foundations-exact-levels-readiness-and-replay).

<a id="q3218-how-do-i-check-correctness-without-a-loose-floating-tolerance"></a>

### Q34.18. How do I check correctness without a loose floating tolerance?

Use the exact represented inputs in an independent rational oracle, rounding each
seed and affine step separately. Compare bits, masks, errors, and snapshots; test
all restart split points and rejected-operation rollback. Do not demand impossible
bitwise commutation after arbitrary scaling/translation: transform the represented
inputs first and compare to the corresponding oracle. All package tests are in
`package ema_test`, with helpers in `test_helper_test.go`. Detailed commands and
allocation boundaries are in [EMA.md](EMA.md#10-executable-verification-and-benchmarks).

---

<a id="13i-rsi-faq-wilder-streaming-readiness-and-checkpoints"></a>

<a id="faq-rsi-faq-wilder-streaming-readiness-and-checkpoints"></a>

<a id="33-rsi-faq-wilder-streaming-readiness-and-checkpoints"></a>

## 35. RSI FAQ: Wilder streaming, readiness and checkpoints

<a id="q331-when-should-i-use-rsi-instead-of-series-acf-or-stats"></a>

### Q35.1. When should I use `rsi` instead of `series`, `acf` or `stats`?

Use `rsi` for the **relative strength of smoothed positive versus negative
price changes**, computed causally in supplied price order. `series` validates
clock cadence or computes individual causal changes and returns; `acf` estimates
serial correlation over one *entire* supplied window; `stats` summarizes
moments or fits reusable feature scales. None of these is an interchangeable
RSI kernel. Unlike `acf`, future valid prices never revise previously
published RSI values, provided both complete evaluations succeed.

`rsi` has no trading recommendation, fixed 30/70 rule, automatic period
selection, timestamp interpretation or source freshness check.

<a id="q332-why-does-rsi14-need-15-prices-before-its-first-valid-output"></a>

### Q35.2. Why does RSI(14) need 15 prices before its first valid output?

The first price defines the baseline. Each **subsequent** price contributes
one signed difference, and Wilder's initial means require exactly `P`
differences. Therefore the first valid batch index is `P`, or accepted stream
`Count=P+1`. The period is the number of changes, not the number of samples.

```text
P=2, close=[1,2,3,2]
Values=[0,0,100,50]
Valid =[F,F,T,T]
```

A nonempty short history returns successfully with all `Valid=false`. It is
not an `ErrEmptyInput`: only an allocated slice of length zero is empty.

<a id="q333-is-rsi0-always-a-price-collapse-signal"></a>

### Q35.3. Is RSI=0 always a price-collapse signal?

No. `Values[i]==0` with `Valid[i]==false` means **no computed RSI** during
warmup. `Values[i]==0` with `Valid[i]==true` can be a mathematically valid
loss-only result. A flat valid history has neither gains nor losses and returns
Inspect the mask before any chart, feature extraction or downstream
statistical calculation; no NaN warmup marker is used.

<a id="q334-which-api-should-i-call-and-is-latest-o1-memory"></a>

### Q35.4. Which API should I call, and is `Latest` O(1) memory?

| Task | API |
| --- | --- |
| Whole period-configured history | `rsi.Compute(close, rsi.Options{Period:p})` |
| Standard 14-change history | `rsi.ComputeDefault(close)` |
| Explicit period shorthand | `rsi.ComputePeriod(close, p)` |
| Only the latest observation of a complete input history | `rsi.Latest(close, opts)` |
| Stateful processing of an ordered feed | `rsi.New(opts)` / `rsi.NewDefault()` / `rsi.NewPeriod(p)` followed by `Push` |

`Latest` delegates to the complete `Compute`, returning the final value and
validity flag. It therefore costs **O(n) time and O(n) temporary output
memory**. For persistent feeds, `Push` is O(1) time and state, with zero heap
allocations per call after stream construction.

<a id="q335-what-happens-when-period-is-zero-negative-or-extremely-large"></a>

### Q35.5. What happens when `Period` is zero, negative or extremely large?

`Period=0` normalizes to 14; an explicitly positive `Period` is used exactly.
Negative values and any period whose required `Period+1` overflows Go `int`
return `ErrInvalidOption` before the batch examines prices. There is no
arbitrary maximum such as 14/28/1000. A large valid period may require an
impractically long warmup, but is not quietly reduced. Streams with default
and explicit 14 share the same normalized checkpoint `Config`.

<a id="q336-why-does-the-package-not-use-100ggloss-or-clamp-to-0100"></a>

### Q35.6. Why does the package not use `100*g/(g+loss)` or clamp to [0,100]?

The sum `g+loss` can overflow even when the ratio is a finite, valid RSI.
Computing `gain/loss` first can also overflow for a tiny positive loss.
The implementation first handles exact zero combinations and then divides
the **smaller** average by the larger. Each nonzero ratio is at most one,
with denominator between one and two. This avoids avoidable intermediate
overflow without altering Wilder's mathematical objective. A genuinely
nonfinite, negative or invalid internal value is `ErrOverflow`, not a
manufactured boundary RSI. It is never repaired with a clamp or an
application-specific numerical epsilon.

<a id="q337-is-the-initial-arithmetic-mean-exact-in-float64"></a>

### Q35.7. Is the initial arithmetic mean exact in `float64`?

The seed is mathematically the mean of the first P gains and of the first P
losses. The implementation computes it incrementally with divisor `k` at seed
step `k`, avoiding a raw sum of potentially enormous observations. Binary64
rounding can still discard sub-ULP contributions. This is **not** the
exact-binary-input mean algorithm from `stats`, nor is a universal
correctly-rounded mean promised. Changing the seed accumulator would change
observable batch/stream bits and checkpoint continuity.

<a id="q338-are-batch-and-stream-results-bitwise-identical"></a>

### Q35.8. Are batch and stream results bitwise identical?

For the **same valid input sequence**, the same normalized period and the
same floating-point execution environment, yes: both invoke the same private
`stepWilder` transition in ascending order. A batch validates its **entire**
history before producing a result, whereas `Push` validates one price per
call. On a bad batch price, no partial Result is published; on a rejected
stream price, successful earlier steps remain committed. These error-publication
contracts differ intentionally and do not contradict successful-output parity.

Do not expect bitwise identity after changing close representation, running a
different algorithm version/toolchain, resetting only one side, or comparing
under different floating-point environments.

<a id="q339-does-a-rejected-push-corrupt-the-next-delta-or-trigger-a-reset"></a>

### Q35.9. Does a rejected `Push` corrupt the next delta or trigger a reset?

No. `Push` returns an error **without updating** the previous price, Count,
gain mean or loss mean. The next valid price is compared with the **last
accepted** price. Invalid `NaN`/infinity is `ErrNonFinite`; finite `0`, `-0`
and negative prices are `ErrDomain`. A rejected price is not automatically a
missing observation. If the caller *also* knows that a feed sequence or clock
interval was lost, it must handle that discontinuity explicitly, normally by
calling `Reset` and rebuilding the seed.

<a id="q3310-can-i-use-rsi-over-an-irregular-or-timestamped-feed"></a>

### Q35.10. Can I use RSI over an irregular or timestamped feed?

`rsi` accepts only price numbers, in caller-defined sequence order. It has no
timestamp field, bar calendar or gap interpolator. Validate the sampling grid
with `series.Validate` where a known cadence matters; use source sequence IDs
or exchange offsets where relevant. A reported gap is metadata, **not** an
inserted close. If a discontinuity invalidates the intended consecutive-change
interpretation, start a fresh stream with `Reset()` or compute on independently
segmented, validated windows. Never feed manufactured zeros as gaps.

<a id="q3311-which-errors-take-precedence"></a>

### Q35.11. Which errors take precedence?

`Compute`: options → nil history → non-nil empty history → first invalid
price **by ascending index** (per-element nonfinite before domain) →
calculation. The `ComputeDefault`, `ComputePeriod` and `Latest` wrappers
preserve these classifications.

`Push`: nil receiver → uninitialized `Stream{}` → bad price → arithmetic,
including `Count==MaxUint64`. Therefore an invalid price beats counter overflow
in the same call. `Restore`: nil receiver → uninitialized stream → snapshot
version/configuration/structure; all malformed snapshot classes return
`ErrStateVersion`. Classify with `errors.Is`, never error message text.

<a id="q3312-what-exactly-does-a-snapshot-contain"></a>

### Q35.12. What exactly does a Snapshot contain?

`Snapshot.Algorithm` is `"rsi/wilder/v1"`; `Config` is lowercase hex SHA-256 of
those UTF-8 bytes followed by **LE64(normalized period)**. `Count` is the
number of accepted prices, `FloatState` is **exactly**
`[previous,avgGain,avgLoss]`, and `IntState` has length zero. The caller owns
these arrays; mutating them after `Snapshot` does not change the stream, and
`Restore` does not retain them. `Reset` keeps the configured period/config
but clears Count and averages.

The checkpoint does **not** include timestamps, exchange sequence IDs,
bar-price definitions or the complete price history. Persist that provenance
at the application boundary.

<a id="q3313-does-config-make-a-checkpoint-tamper-proof"></a>

### Q35.13. Does `Config` make a checkpoint tamper-proof?

No. It identifies the **algorithm version and normalized period**, not the
mutable Count or mean values. It has no secret key and is not an HMAC.
Authenticate the *entire serialized snapshot* with an application-managed
MAC or signature before trusting externally transported state; also ensure
serialization preserves the exact binary64 bits. The
[`ExampleStream_Snapshot`](../indicators/rsi/example_test.go) demonstrates a deterministic
HMAC-protected transfer with an illustrative key, not production key management.

<a id="q3314-what-does-restore-reject-and-can-it-prove-historical-provenance"></a>

### Q35.14. What does `Restore` reject, and can it prove historical provenance?

It rejects foreign algorithm IDs, mismatched configuration hashes, a
`FloatState` length other than three, nonempty `IntState`, nonfinite or
negative averages, a nonpositive previous price when Count>0, nonzero
state when Count=0, nonzero averages when Count=1, and both averages positive
when Count=2 (one price change cannot be simultaneously positive and
negative). Failure leaves the destination unchanged.

The v1 shape cannot prove the actual previous price history for arbitrary
later counts. `Restore` enforces **necessary structural/numeric invariants**;
it does not authenticate the source or certify that every accepted snapshot
was ever produced by valid historical calls.

<a id="q3315-what-happens-with-nil-zero-value-and-exhausted-streams"></a>

### Q35.15. What happens with nil, zero-value and exhausted streams?

`(*Stream)(nil).Push` and `.Restore` return `ErrNilInput`;
`(&Stream{}).Push` and `.Restore` return `ErrStateVersion`.
`Reset(nil)` is safe, and `Snapshot(nil)` and `Snapshot(&Stream{})` return
`Snapshot{}`, not a valid initialized checkpoint. A properly configured
stream with `Count=MaxUint64` rejects the **next valid** `Push` with
`ErrOverflow` and leaves its state unchanged. `(*Result)(nil).IsNil()`
returns true without reflection or a panic.

<a id="q3316-can-multiple-goroutines-share-a-stream"></a>

### Q35.16. Can multiple goroutines share a Stream?

Not without external synchronization. `Stream` owns private mutable recurrence
state and no internal lock. Its `Push`, `Reset`, `Snapshot` and `Restore`
methods must not race with one another. Give each independent instrument/period
one owned stream and feed it in the authoritative order. Independent streams
can run concurrently. `Compute` may operate concurrently on read-only stable
input arrays, but concurrent mutation of those arrays by the caller is
unsupported. Successful result and snapshot slices are detached and
caller-owned.

<a id="q3317-how-should-i-test-and-benchmark-rsi"></a>

### Q35.17. How should I test and benchmark RSI?

Test independent manual and high-precision reference fixtures, period-one and
flat cases, short warmup, extreme finite prices, all invalid price categories,
per-prefix batch/stream bit identity, rejected-Push rollback, snapshot
boundaries `Count={0,1,P,P+1,P+2}`, `Count=MaxUint64`, aliasing, nilable
receivers and Reset after source gaps. **Parity alone cannot prove correct
mathematics.** Keep tests in external `package rsi_test` and exercise only
`rsi.` exports; do not add test-only production hooks or `reflect`.

Bench separately: batch `n=10^3` and `n=10^6`, `New`, and `Push` after
construction for representative periods and seed/steady/error branches.
`Push` should report **0 B/op and 0 allocs/op**; Snapshot may allocate a
small detached float slice and is deliberately outside the hot path.

```bash
go test ./rsi -count=1 -cover
go test -race ./rsi -count=1
go test ./rsi -run '^$' -bench . -benchmem
go vet ./rsi
```

For exact formulas, error precedence and snapshot ABI, see
[`RSI.md`](RSI.md), [`../rsi/doc.go`](../indicators/rsi/doc.go), and six executable
operational scenarios in [`../rsi/example_test.go`](../indicators/rsi/example_test.go).

---

<a id="13j-macd-faq---sma-seeding-signed-values-batchstream-replay-and-feature-safety"></a>

<a id="faq-macd-faq---sma-seeding-signed-values-batchstream-replay-and-feature-safety"></a>

<a id="34-macd-faq---sma-seeding-signed-values-batchstream-replay-and-feature-safety"></a>

## 36. MACD FAQ - SMA seeding, signed values, batch/stream replay and feature safety

<a id="q341-what-does-a-macd-result-represent"></a>

### Q36.1. What does a MACD Result represent?

`macd.Result` holds three **separate, index-aligned** `Series` values:
`Line = fast price EMA - slow price EMA`, `Signal = EMA(valid Line)`, and
`Histogram = Line - Signal`. Each `Series` has `Values` and `Valid` slices
of the exact input length. It is a descriptive trend-separation feature,
**not** an order signal, volatility model, forecast or confidence interval.
The package does not fetch quotes, select candle boundaries or choose a risk
threshold for a trading engine.

<a id="q342-why-is-the-seed-an-sma-rather-than-the-first-price"></a>

### Q36.2. Why is the seed an SMA rather than the first price?

The first `P` samples of **each EMA's own input sequence** establish an
ordinary arithmetic mean. Only after that does EMA smoothing use the factor
`2/(P+1)`. Fast and Slow both start with the *same first close*; the Signal
seed starts at the **first valid Line**, not the first close. Seeding from
`close[0]` for a period greater than one changes every early value and cannot
be silently substituted as an optimization. `Fast=1` is the legitimate
single-sample special case.

<a id="q343-is-macd-smoothing-the-same-as-rsis-wilder-smoothing"></a>

### Q36.3. Is MACD smoothing the same as RSI's Wilder smoothing?

No. The conventional MACD recurrence uses **`alpha=2/(P+1)`** whereas
`rsi` uses Wilder's **`alpha=1/P`** for its gain/loss averages *after*
its seed. Their inputs also differ: MACD smooths price and signed Line;
RSI smooths the separate nonnegative gain/loss magnitudes of price changes.
Same period integers and the word "EMA" do not make their warmup or numerical
outputs interchangeable. See [MACD mathematics](MACD.md#3-mathematics-and-warmup-proof)
and [RSI mathematics](RSI.md).

<a id="q344-when-does-each-output-become-valid"></a>

### Q36.4. When does each output become valid?

For normalized `(Fast, Slow, Signal)`, the first `Line.Valid=true` is at
**index `Slow-1`**, after `Slow` accepted closes. `Signal.Valid` and
`Histogram.Valid` first become true at **index `Slow+Signal-2`**, after
`Slow+Signal-1` accepted closes. Thus default 12/26/9 needs 26 closes
for Line and **34 closes** for all three outputs. A shorter nonempty batch
is successful, but its unready fields remain `(Values=0, Valid=false)`.

<a id="q345-does-a-zero-histogram-mean-the-signal-is-missing"></a>

### Q36.5. Does a zero histogram mean the signal is missing?

No. An invalid warmup cell is `Histogram.Values[i]==0` **and**
`Histogram.Valid[i]==false`. A fully computed histogram can also be exactly
zero. For `Signal=1`, Signal is bitwise equal to the valid Line and every
valid Histogram is numerically zero; those zeros are **real computed values**,
not missing values. `Fast=1` preserves the current accepted price exactly.
In streaming mode Histogram has no dedicated validity flag:
`Point.SignalValid` is its validity flag. Check this boolean rather than
`Histogram==0` before using a point.

<a id="q346-which-prices-are-legal-and-may-the-indicator-be-negative"></a>

### Q36.6. Which prices are legal, and may the indicator be negative?

All *input closes* must be strictly positive finite `float64` values,
including positive subnormals and very large finite numbers. Zero, negative
zero and negative finite closes are `ErrDomain`; NaN and both infinities are
`ErrNonFinite`. In contrast, `Line`, `Signal` and `Histogram` are signed.
A negative Signal is a normal mathematical state. Do not apply the price
validator to any intermediate or feed signed returns into `Compute` as if
they were closing prices.

<a id="q347-which-validation-error-wins-when-a-batch-has-multiple-bad-prices"></a>

### Q36.7. Which validation error wins when a batch has multiple bad prices?

`Compute` checks options first, then nil input, empty input, **all nonfinite
prices**, and finally **all nonpositive finite prices**. As a result,
`[]float64{-1, 2, math.NaN()}` produces `ErrNonFinite`, even though the
negative price appears earlier. A `Push` validates only its one price after
checking nil/uninitialized receiver state. Both APIs classify errors via
`errors.Is`; neither returns usable partial output on an error.

<a id="q348-can-finite-prices-still-cause-arithmetic-overflow"></a>

### Q36.8. Can finite prices still cause arithmetic overflow?

Yes. `ErrOverflow` is not the same as `ErrNonFinite`: an individually valid
close may contribute to an unrepresentable **derived** Histogram under an
extreme restored state. Line is bounded by the difference of two positive
finite price means. The SMA warmup uses a bounded online mean rather
than summing `P` large prices; signed Signal updates avoid raw subtraction
of opposite-sign large operands. This avoids *avoidable* overflow but does
not promise exact real-number arithmetic. A failed numeric commit gate
rejects the entire `Push` without committing fast, slow,
signal or count.

<a id="q349-why-can-the-same-periods-disagree-with-a-charting-service"></a>

### Q36.9. Why can the same periods disagree with a charting service?

Check the source candle history, price adjustments, first accepted index,
missing-bar decisions and seed convention. Some libraries seed price EMAs
from different offsets or the first price rather than the same initial
SMA windows. Even mathematically equivalent recurrences can differ in the
last binary64 bits because arithmetic order matters. `Compute` and `Push`
in *this* package share one kernel, but their bitwise parity is guaranteed
only for the same input/order/options and floating-point execution
conditions, not for arbitrary external implementations.

<a id="q3410-does-failed-push-partially-advance-the-fast-ema"></a>

### Q36.10. Does failed Push partially advance the fast EMA?

No. A `Push` computes fast, slow, Signal and Histogram in a **private
candidate** and commits only after all checks succeed. Whether failure
comes from the supplied price, total counter, signal calculation or final
histogram, `Point{}` is returned and the existing stream is unchanged.
The caller may correct and resend a price, but must separately guard
source-sequence IDs to prevent a duplicate accepted close.

<a id="q3411-what-exactly-does-snapshot-preserve"></a>

### Q36.11. What exactly does Snapshot preserve?

For an initialized Stream, `Algorithm` is exactly `"macd/sma-ema/v2"`;
`Config` is lowercase SHA-256 of that ASCII version plus LE64-encoded
normalized Fast, Slow and Signal. `Count` counts **accepted closes**.
`FloatState` is the three current fast/slow/signal SMA-or-EMA means;
`IntState` is the three corresponding *saturated seed counts* in that order.
Both slices are detached copies. Snapshot works **during warmup** as well
as after full readiness; no historical prices are needed to continue.
An uninitialized or nil Stream produces a zero Snapshot.

<a id="q3412-does-the-sha-256-config-authenticate-my-checkpoint"></a>

### Q36.12. Does the SHA-256 Config authenticate my checkpoint?

**No.** It fingerprints only algorithm/version/period configuration and
is not an HMAC, digital signature, checksum of the mutable means, or proof
of original prices. `Restore` checks version, config, exact slice lengths,
count/phase consistency, finite values and inactive-state canonical zeros.
A mathematically plausible but forged mean can still pass. Authenticate
the **whole checkpoint plus source offset** in the application and do not
assume `Restore` prevents replay or record replacement by a malicious peer.

<a id="q3413-how-should-i-restart-after-a-crash-or-feed-gap"></a>

### Q36.13. How should I restart after a crash or feed gap?

For failover: create `New` with the **same normalized options**, securely
load the checkpoint, `Restore`, and submit the **first unseen** close after
the separately persisted source offset. Do not repeat the already committed
last close. A missing time slot or new instrument session is different: the
package has no clock or feed-ID validator. Decide upstream whether to
reject the feed, reconstruct explicitly with provenance, or call `Reset`
and wait through a new warmup. Do **not** inject zero or synthetic prices
into MACD as a hidden gap policy.

For migration, v2 rejects all v1 snapshots with `ErrStateVersion`. The old
state may have lost sample bits in a period-one EMA. Replay the original
accepted price prefix, using the same normalized options, and publish a
new v2 checkpoint with the next source offset. A new label or digest is
not a numerical repair. See [MACD migration](MACD.md#migration-from-v1-to-v2).

<a id="q3414-may-several-goroutines-share-one-stream"></a>

### Q36.14. May several goroutines share one Stream?

No. `Stream` has no locks; `Push`, `Reset`, `Restore` and `Snapshot` may not
race with mutation. One logical instrument/cadence/parameter stream has
one owner at a time. Independent Streams and concurrently **read-only**
completed Results are fine while their input/output slices remain stable.
`Push` uses O(1) state and has no heap allocation in its hot path after
construction, but Snapshot allocates two small detached slices; parsing,
network IO, authentication and caller logging are outside the 0-allocation
promise.

<a id="q3415-how-do-i-combine-macd-with-rsi-acf-or-learned-models"></a>

### Q36.15. How do I combine MACD with RSI, ACF or learned models?

Validate timestamp cadence with an explicit `series` policy, construct
**positive closes** without inserting placeholder zeros, then compute MACD
and keep *all* masks. RSI becomes ready on its own (different) schedule;
for a common feature row, require every selected feature to be ready at
that **same original index**. `acf` is retrospective over a *completed*
window and cannot act as an online causal feature without a separate
provenance decision. Fit `stats`, `ols`, `ridge`, `pca` or `hmm` only under
their own training and holdout rules; a causal MACD column does not make
an otherwise leaky pipeline safe.

<a id="q3416-can-i-compare-raw-histograms-across-instruments-or-trade-a-crossover"></a>

### Q36.16. Can I compare raw histograms across instruments or trade a crossover?

MACD values inherit **price units**. A 0.5 histogram on a $10 asset is not
numerically equivalent to 0.5 on a $1,000 asset. Any normalization, spread
filter, latency gate, hysteresis, cross-asset ranking or trading execution
belongs to the caller. A crossover detector must have **two consecutive
valid histograms** and an explicit zero policy; the first valid histogram
is not automatically a sign change. No MACD result certifies future returns.

<a id="q3417-is-resultisnil-a-validity-check"></a>

### Q36.17. Is `Result.IsNil()` a validity check?

No. It implements the `core.Nilable` pointer-presence convention:
`var result *macd.Result; result.IsNil()` is true, while
`(&macd.Result{}).IsNil()` is false. It does not inspect series lengths,
readiness masks or data provenance. On a batch error `Compute` returns
a **nil Result**, not a partially filled object. On successful short
history it returns an allocated Result with unready masks.

<a id="q3418-what-must-macd-tests-and-benchmarks-prove-independently"></a>

### Q36.18. What must MACD tests and benchmarks prove independently?

Verify SMA seeds and warmup against exact-rational oracles, not solely
batch/stream self-comparison. Then test per-index bitwise parity, extreme
finite constants, signed Line/Signal, Signal=1, error precedence, rejected
Push rollback, per-phase Snapshot/Restore, alias isolation, nil receivers,
zero-count canonical state, and invalid hash/version/shape. External tests
belong to `package macd_test` and call public `macd.` symbols only. Benchmark
batch `n=10^3` and `10^6` separately from a steady-state `Push`, with input
setup outside the timer and `b.ReportAllocs()`. Do not claim a full-service
latency bound from one kernel's `ns/op`.

```bash
go test ./macd -count=1 -cover
go test -race ./macd -count=1
go test ./macd -run '^Example' -count=1 -v
go test ./macd -run '^$' -bench . -benchmem
go vet ./macd
golangci-lint run
```

The full mathematical contract and operational workflows are in
[`MACD.md`](MACD.md), [`../macd/doc.go`](../indicators/macd/doc.go), and
[`../macd/example_test.go`](../indicators/macd/example_test.go).

---

<a id="13w-atr-faq-signed-candles-readiness-and-replay"></a>

<a id="faq-atr-faq-signed-candles-readiness-and-replay"></a>

<a id="35-atr-faq-signed-candles-readiness-and-replay"></a>

## 37. ATR FAQ: Signed Candles, Readiness, and Replay

<a id="q351-why-is-the-first-range-not-measured-from-zero-or-todays-close"></a>

### Q37.1. Why is the first range not measured from zero or today's close?

There is no previous observation before the first accepted bar. Its TR is exactly
`RN64(high-low)`. Later bars use the previous **accepted** close. Substituting zero,
open, or current close changes the measurement and can fabricate a gap, especially
for signed prices. Reset intentionally starts a new first-bar calculation.

<a id="q352-does-validfalse-invalidate-both-tr-and-atr"></a>

### Q37.2. Does `Valid=false` invalidate both TR and ATR?

No. TR is always measured on a successful call. `Valid` describes ATR only; ATR
is +0 until index P-1. A short history is successful but unready. Do not erase TR
or drop its row during warmup. Empty input returns a nonnil Result with nonnil
empty channels; `Result.IsNil()` remains only a pointer-presence check.

<a id="q353-why-does-ema-with-a-similar-period-disagree"></a>

### Q37.3. Why does EMA with a similar period disagree?

ATR has an exact mean seed over rounded TR and uses Wilder weights (P-1,1)/P.
EMA's weights and source quantity differ. Even a floating delta update can round
differently from the exact affine rational. Compare TR0, seed, masks, rounding,
and every subsequent represented operand before blaming a different chart.
Period one is exact: ATR and TR have identical bits at every index.

<a id="q354-is-zero-a-missing-period-or-a-ready-flat-range-measurement"></a>

### Q37.4. Is zero a missing period or a ready flat-range measurement?

`Options{Period:0}` is invalid. `ComputeDefault` and `NewDefault` explicitly choose
`DefaultPeriod=14`; they do not change that rule. Conversely, a measured ATR=0
with Valid=true is legitimate. Check the mask first and prohibit division by zero
in the consumer. The package supplies no NATR, risk budget, or position size.

<a id="q355-can-negative-prices-produce-errbar-merely-because-of-their-sign"></a>

### Q37.5. Can negative prices produce `ErrBar` merely because of their sign?

No. All finite signs are allowed. `ErrBar` means low>high or close outside the
interval. NaN/Inf means `ErrNonFinite`, checked before geometry at the same index.
No clamp repairs invalid candles. A valid interval can still produce `ErrOverflow`
when its mandatory TR rounds to infinity; a potentially finite ATR does not hide it.

<a id="q356-which-error-wins-when-several-inputs-are-wrong"></a>

### Q37.6. Which error wins when several inputs are wrong?

Context precedes options and shape. Mixed nil/nonempty channels give ErrNilInput;
other unequal lengths give ErrShape. Then bars are checked in increasing index
order, each for finiteness and geometry, before numerical computation. Thus an
earlier bad candle beats a later NaN, and a later invalid candle can beat an
earlier would-be numerical overflow. Concurrent cancellation returns the first
detected failure rather than promising a race order. Use errors.Is, never text.

<a id="q357-why-does-a-warmup-checkpoint-need-a-long-seedsum-string"></a>

### Q37.7. Why does a warmup checkpoint need a long SeedSum string?

It stores the exact integer sum in units of 2^-1074. A rounded running mean loses
information needed when later values complete the seed. The fixed representation
uses 34 limbs; canonical nonnegative decimal is bounded to 660 bytes and to
Count*MaxBinary64Units. Signs, whitespace, leading zeros, malformed text, wrong
Options, and invalid phases fail Restore without changing state. Limit the
external message before JSON parsing too: Restore cannot undo a decoder allocation.

<a id="q358-does-restore-prove-a-snapshot-came-from-the-claimed-instrument"></a>

### Q37.8. Does Restore prove a snapshot came from the claimed instrument?

No. Version=1 and Algorithm=atr/wilder-rn/v1 identify the continuation law, not
source authenticity. Another finite PreviousClose or plausible seed can describe
a different history. Authenticate the complete envelope outside the library and
persist instrument, adjustment basis, bar duration, revision, and next source
offset atomically with the snapshot. Preserve binary64 values and integer Count
losslessly; JSON decoded through an untyped float can lose large counts.

<a id="q359-how-do-i-handle-rejection-restart-and-historical-correction"></a>

### Q37.9. How do I handle rejection, restart, and historical correction?

A failed Push returns Value{} and changes nothing; retry the corrected current
row without advancing the cursor. A restart restores Snapshot into a constructed
New/NewPeriod/NewDefault stream with matching Options. A correction to an already
accepted historical row requires a checkpoint before that row and replay of the
corrected suffix. Appending the correction cannot undo the old contribution.
One Stream needs one owner or external synchronization.

<a id="q3510-should-i-compare-a-new-range-with-todays-or-yesterdays-atr"></a>

### Q37.10. Should I compare a new range with today's or yesterday's ATR?

That is consumer semantics. A pre-event review uses the previously ready ATR,
so the new shock does not lift its own threshold. A descriptive current-volatility
report can use the updated ATR. Neither is an automatically calibrated probability
or trade signal. The executable monitor uses a stated illustrative multiplier and
explicitly skips normalization of a ready zero.

<a id="q3511-where-are-complete-examples-and-allocation-boundaries"></a>

### Q37.11. Where are complete examples and allocation boundaries?

Run `go test ./atr -run '^Example' -count=1` for six deterministic pipelines.
The [source guide](ATR.md#7-practical-use) distinguishes a pinned vendor demo
capture from synthetic signed and flat stress fixtures. The [standalone replay](../examples/atr/main.go)
reads the bundled CSV from stdin and checks failover after five seed bars.
Push's zero internal heap allocation excludes fixture parsing, JSON, logs, and
allocating custom contexts. Snapshot may allocate its decimal string; fixed
state does not mean hard real-time scheduling or unlimited physical memory.

---

<a id="13ae-bbands-faq-exact-dispersion-and-independent-masks"></a>

<a id="faq-bbands-faq-exact-dispersion-and-independent-masks"></a>

<a id="36-bbands-faq-exact-dispersion-and-independent-masks"></a>

## 38. BBands FAQ: Exact Dispersion and Independent Masks

<a id="q361-which-entry-point-should-i-choose"></a>

### Q38.1. Which entry point should I choose?

Use `bbands.Compute(ctx, x, opts)` for a stored explicit configuration;
`ComputePopulation(ctx,x,P,k)` selects DDOF=0 and `ComputeSample(ctx,x,P,k)`
selects DDOF=1. `ComputeClassic(ctx,x)` explicitly selects P=20, k=2, DDOF=0.
The wrappers return all channels and masks and preserve canonical errors.
`Options{}` is invalid; P>=1, P>DDOF and finite k>0 are required. Sample
variance does not make sense at P=1. No API silently changes the estimator.

<a id="q362-why-is-percentb-valid-when-all-three-bands-coincide"></a>

### Q38.2. Why is PercentB valid when all three bands coincide?

The published bands are rounded independently. At a large origin, a small
nonzero exact width can disappear in their binary64 difference. For
`[1e16,1e16,1e16+2]`, P=3, k=0.1 and DDOF=0, all displayed bands equal 1e16,
yet PercentB is approximately 7.571068 and Bandwidth is about 1.885618e-17.
The exact centered numerator and exact width determine the ratios. Never
subtract the displayed bands or divide by their difference.

<a id="q363-is-percentb-outside-01-a-numerical-error"></a>

### Q38.3. Is PercentB outside [0,1] a numerical error?

No. For positive exact width, PercentB below zero or above one describes an
observation beyond the exact lower or upper band respectively. Do not clamp
it or interpret it as a probability. A value rounded to exactly 0 or 1 can
also hide a tiny excursion; consumers compare at published binary64 resolution.
These are current-inclusive bands, not a prior-bar breakout threshold. Use
an explicit previous-window reference when that information set is required.

<a id="q364-why-are-three-masks-necessary-is-zero-missing"></a>

### Q38.4. Why are three masks necessary? Is zero missing?

| Full-window condition | Valid | PercentBValid | BandwidthValid |
| --- | --- | --- | --- |
| Nonconstant, exact mean positive | true | true | true |
| Constant, exact mean positive | true | false | true |
| Nonconstant, exact mean nonpositive | true | true | false |
| Constant, exact mean nonpositive | true | false | false |

Warmup has all three false. False payload is +0; a valid zero remains valid.
P=1 with DDOF=0 is the constant-window law. A positive exact mean may round to
zero, and positive exact dispersion may have unrepresentable intermediate
variance/std; neither rounded value may be used for the masks. BW is a ratio
(0.04 is 4%); it depends on the origin of the measurement. For signed spreads
with a nonpositive mean, use the absolute bands and independently valid
position rather than inventing a denominator or taking abs(mean).

<a id="q365-what-happens-with-an-oversized-period-invalid-input-or-overflow"></a>

### Q38.5. What happens with an oversized period, invalid input or overflow?

A valid P>len(x) gives all warmup and does not allocate a P-sized buffer.
Nil/empty x is successful after context and options admission, with eight
non-nil empty slices. Every observation is validated, including warmup.
The order is context, options, finite history in ascending order, checked
allocation, compute and final cancellation. Use `errors.Is` with
`ErrNilContext`, `ErrInvalidOption`, `ErrNonFinite`, `ErrOverflow`, or the
context error. All failures return nil, even after successful earlier windows.
An exact defined output outside +/-MaxFloat64 is ErrOverflow even if ordinary
rounding could yield a finite endpoint; an overflowing *intermediate* width
alone is not failure. Undefined ratios are not errors. A rounded nonzero may
underflow to signed zero and remain valid. Polling is cooperative at the
1024-observation stride, window boundaries and final publication; cancellation
and another concurrently discovered failure follow first-observed order.

<a id="q366-how-do-i-use-the-features-in-an-as-of-report-or-model"></a>

### Q38.6. How do I use the features in an as-of report or model?

Admit closed observations, units, timestamps, source revisions and gaps
externally. Intersect the masks required by the model at the original indices;
do not zip independently shortened arrays or treat an unavailable derivative
as a measured zero. Retain P/DDOF/k and the source metadata. Use trailing
strictly preceding ready widths for squeeze references; do not include the
current width in its own strict minimum. No 95% future-price coverage or
execution guarantee follows from two standard deviations. Corrected input
requires recomputing affected windows; there is no Stream or Snapshot.

<a id="q367-how-expensive-is-the-calculation-and-can-i-share-results"></a>

### Q38.7. How expensive is the calculation and can I share results?

With n observations and W=max(0,n-P+1), time is O(n+W*P) bounded-width arithmetic
operations, output is O(n) (43*n raw payload bytes), and scratch is O(1) for
fixed binary64/Go-int widths. The exact integer/rational and interval work has
nontrivial temporary allocations; a fixed Classic period does not imply an
O(n) general rolling engine. Independent calls may read immutable shared input;
results own distinct slices. Shallow copies alias their backing arrays. IsNil
reports pointer presence only. The payload-size check is not OOM recovery.

<a id="q368-how-do-i-reproduce-numerical-evidence"></a>

### Q38.8. How do I reproduce numerical evidence?

Run `go test ./bbands -run '^Example' -count=1 -v`, the external oracle/regression
suite and a fresh coverage profile. Preserve exact signed residual magnitude
before squaring, the independent mask laws and strict output range. Do not
introduce float64 square accumulation, sign-bit truncation or lint suppression
as an optimization. Measure representative P/n pairs with `-benchmem`; B/op is
cumulative allocated bytes per invocation, not peak resident memory. The
[guide](BBANDS.md) explains rounding certification and the five checked examples,
including the historical EIA fixture and separate engineered controls.

---

<a id="13af-keltner-faq-joint-readiness-rounding-and-causality"></a>

<a id="faq-keltner-faq-joint-readiness-rounding-and-causality"></a>

<a id="37-keltner-faq-joint-readiness-rounding-and-causality"></a>

## 39. Keltner FAQ: Joint Readiness, Rounding and Causality

<a id="q371-which-entry-point-and-preset-should-i-choose"></a>

### Q39.1. Which entry point and preset should I choose?

Use `Compute` when storing explicit `Options`. `ComputeSMA` and `ComputeFirst`
select only the seed and accept the caller's two periods and multiplier.
`ComputeClassic` explicitly chooses 20/10/2/SMA, a modern close-based convention,
not the original typical-price formula or a universal platform default.
`Options{}` is invalid; EMA P must be below MaxInt, while ATR Q may equal MaxInt.

<a id="q372-why-is-middle-zero-even-though-ema-has-already-started"></a>

### Q39.2. Why is Middle zero even though EMA has already started?

All bands have one readiness mask: `EMA.Valid && ATR.Valid`. First seed is ready
at index 0 internally, SMA at P-1; ATR at Q-1. Before their maximum the three
payloads are exactly +0 and Valid=false. A ready zero or zero-width plateau is
not missing. Call EMA directly if you independently need its earlier level.
A short successful history can have no ready rows, and First can be ready with
P>n when ATR is ready. `IsNil()` tests pointer presence, not readiness.

<a id="q373-why-does-an-invalid-candle-lose-to-a-later-nan"></a>

### Q39.3. Why does an invalid candle lose to a later NaN?

Context/options/shape/capacity precede a whole-history finite pass and only
then a whole-history geometry pass. Thus a later nonfinite observation wins
over earlier finite `ErrBar`. ATR called directly has per-row precedence;
Keltner has its own documented admission. Empty H/L/C accepts all combinations
of nil and zero-length slices. A nil channel mixed with nonempty history returns
`ErrNilInput`; unequal non-nil lengths give `ErrShape`. Every failure returns nil.

<a id="q374-why-does-overflow-occur-during-warmup"></a>

### Q39.4. Why does overflow occur during warmup?

ATR must compute all required True Ranges, even while Keltner has no ready row.
An unrepresentable rounded TR cannot be skipped; `errors.Is` matches both
`atr.ErrOverflow` and `keltner.ErrOverflow`. On jointly ready rows the two
`math.FMA` operations must return finite bands. An exact result slightly above
MaxFloat64 that rounds to MaxFloat64 succeeds; do not import BBands' strict
exact-range rule. Separately rounding the width changes results at cancellation
and subnormal boundaries. No clamping or partial result is permitted.

<a id="q375-can-i-recover-atr-from-the-bands-or-assume-the-close-is-inside"></a>

### Q39.5. Can I recover ATR from the bands or assume the close is inside?

No exact recovery is guaranteed. `Upper-Lower` is the difference of two
independently rounded outputs; it may be zero with positive ATR, or overflow
with finite endpoints. Guard derived subtraction and denominators and use
`atr.Compute` for the actual range feature, respecting both masks when joining.
Bands are not min/max observations or a probability interval; the close can be
outside. Negative prices are valid, and a flat individual candle after a gap
can have positive TR. Do not normalize by a zero or signed center without an
explicit meaningful policy.

<a id="q376-how-do-i-combine-bbands-and-keltner-to-audit-a-squeeze"></a>

### Q39.6. How do I combine BBands and Keltner to audit a squeeze?

On the same admitted bar and source revision, require `kc.Valid[i]` and
`bb.Valid[i]`. Strict containment is `bb.Lower[i] > kc.Lower[i] &&
bb.Upper[i] < kc.Upper[i]`. Compare published rounded bands, not hypothetical
unrounded bands; equality is not containment. Release requires adjacent known
true-to-false states. An unknown row breaks adjacency and cannot create a release.
BBands' ratio masks are not the band masks; still check the error of the entire
BBands call. This is caller-side composition, not a Result field, proprietary
TTM reproduction, momentum oscillator or trade instruction.

<a id="q377-what-was-actually-known-before-the-bar-closed"></a>

### Q39.7. What was actually known before the bar closed?

A current-inclusive channel uses current close and H/L; it cannot supply a
pre-close threshold. A previously admitted `Upper[i-1]` may be a prior
reference; today's close and slope are post-close observations. A new crossing
requires an earlier comparable close and threshold, not simply being outside.
Use [Donchian](DONCHIAN.md) exclude-current for an observed prior-only extrema
window, a different mathematical feature. Check event-time source availability,
not only array index or Valid.

<a id="q378-can-i-append-recover-or-mutate-outputs-independently"></a>

### Q39.8. Can I append, recover or mutate outputs independently?

The API is batch-only, with no Stream/Snapshot even though EMA and ATR have
streams. Replaying a suffix reseeds both dependencies. Preserve the original
history origin and policy and replay after corrections; an earlier unchanged
successful prefix is bitwise stable, but recursive effects need not stop after P
or Q bars. Later invalid data may reject the entire longer call. Independent
calls may share immutable inputs; never mutate inputs during execution. Each
output channel is detached, but copying the Result struct shares its slices.

<a id="q379-how-do-cancellation-and-performance-affect-service-operation"></a>

### Q39.9. How do cancellation and performance affect service operation?

Use an active non-nil context. The pipeline polls during validation, public
EMA/ATR computation and assembly, between dependencies and before publication.
`errors.Is` preserves context identity even with a stage wrapper. A cancellation
after the last check cannot undo publication. Time O(n); raw owning output is
25*n bytes, with 26*n intermediate slice bytes, plus overhead. Large periods do
not allocate period-sized arrays. Admission bounds arithmetic, not physical RAM;
there is no partial result or latency guarantee.

<a id="q3710-how-should-i-verify-a-change"></a>

### Q39.10. How should I verify a change?

Run the external tests, rational oracle, public dependency parity, both fuzz
targets, race detector and all five checked examples. Use fresh overall/per-file
coverage (92% target, declaration-only files N/A) and the nine n/P benchmark
regimes. Verify real signatures rather than inferring a streaming API. The
[guide](KELTNER.md) and [tutorial](TUTORIAL.md#11ag-keltner-foundations-composed-volatility-and-joint-readiness) explain
rounding, causality and the historical/engineered scenarios. Run
`go run ./examples/keltner` for the standalone audit; no network or source
revision is fetched during examples.

---

<a id="13x-donchian-faq-windows-errors-and-range-safety"></a>

<a id="faq-donchian-faq-windows-errors-and-range-safety"></a>

<a id="38-donchian-faq-windows-errors-and-range-safety"></a>

## 40. Donchian FAQ: Windows, Errors, and Range Safety

<a id="q381-which-entry-point-should-a-caller-use"></a>

### Q40.1. Which entry point should a caller use?

Use `ComputeIncludeCurrent(ctx,h,l,p)` for a finalized-bar range overlay, and
`ComputeExcludeCurrent(ctx,h,l,p)` for a previous-bar baseline. Use canonical
`Compute(ctx,h,l,opts)` when configuration already lives in Options. The wrappers
only select ExcludeCurrent; they preserve all channels, errors, context polls,
and numerical evaluation. There is no default period: Options{} is invalid.

<a id="q382-why-can-my-close-never-break-the-inclusive-upper-boundary"></a>

### Q40.2. Why can my close never break the inclusive upper boundary?

For a consistent candle, close[t]<=high[t]<=UpperInclude[t]. The current high is
already in the maximum, so close[t]>UpperInclude[t] cannot be true. That is the
wrong information set for a prior-range test, not evidence that the data contain
no historical breakout. Exclude uses [t-P,t-1]; include uses [t-P+1,t]. Both are
causal once their required observations are available. Neither authorizes a fill
at the signal close or authenticates a historical data revision.

<a id="q383-why-do-the-first-ready-indices-differ-by-one"></a>

### Q40.3. Why do the first ready indices differ by one?

Include has its first P observations at P-1. Exclude needs P earlier observations,
so readiness starts at P. With P=1, include returns current H/L; exclude row zero
is masked and row one returns row zero's H/L. No first-row history is invented.
On an accepted history, ready exclude row t equals include row t-1 bit for bit.

<a id="q384-are-empty-short-nil-and-zero-valued-results-interchangeable"></a>

### Q40.4. Are empty, short, nil, and zero-valued results interchangeable?

No. Equal empty inputs, including nil/empty combinations, succeed with a non-nil
Result and four non-nil empty channels. A short history succeeds with +0 payloads
and false masks: n<P for include, n<=P for exclude. A complete all-zero window is
valid. IsNil checks only the pointer; it does not test readiness or field shape.
Every error returns a nil result. Check err, then Valid, before consuming values.

<a id="q385-which-error-wins-and-can-one-error-match-two-categories"></a>

### Q40.5. Which error wins, and can one error match two categories?

Entry precedence is context, options, then shape. Nil/nonempty matches both
ErrShape and ErrNilInput; a non-nil empty slice paired with a nonempty one matches
only ErrShape. Next, nonfinite input has global priority over finite geometry:
a later NaN wins over an earlier high<low candle. That differs from ATR's per-bar
finite/geometry ordering; familiar sentinel names are not shared precedence laws.

This complete example demonstrates classification without reading error strings:

<!-- donchian-example: faq-error-categories -->
```go
package main

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/indicators/donchian"
)

func main() {
	const period = 2
	ctx := context.Background()
	// A nil high column and nonempty low column form two observable categories.
	missing, err := donchian.ComputeExcludeCurrent(ctx, nil, []float64{1}, period)
	fmt.Printf("shape=%t nil-input=%t result-nil=%t\n",
		errors.Is(err, donchian.ErrShape), errors.Is(err, donchian.ErrNilInput), missing.IsNil())

	// The first finite candle is wrong; the later NaN has global precedence.
	rejected, err := donchian.ComputeIncludeCurrent(ctx,
		[]float64{0, math.NaN()}, []float64{1, 0}, period)
	fmt.Printf("nonfinite=%t bar=%t result-nil=%t\n",
		errors.Is(err, donchian.ErrNonFinite), errors.Is(err, donchian.ErrBar), rejected.IsNil())
}
```

Output:

```text
shape=true nil-input=true result-nil=true
nonfinite=true bar=false result-nil=true
```

Concurrent cancellation and an input failure after entry have no prescribed winner.
An already canceled context wins before options. Do not classify errors by text.

<a id="q386-why-does-an-invalid-last-bar-reject-exclude-current-output"></a>

### Q40.6. Why does an invalid last bar reject exclude-current output?

ExcludeCurrent selects numerical windows; it does not exempt any supplied row
from validation. The last bar and wholly masked histories are checked. A future
invalid row can reject the entire call although admissible future rows cannot
change earlier numerical results. There is no partial-prefix publication mode.
Keep a previously successful artifact in the application until its replacement succeeds.

<a id="q387-are-signed-prices-and-signed-zeros-legal"></a>

### Q40.7. Are signed prices and signed zeros legal?

All finite signs are legal when high>=low. For high=-1 and low=-5, the P1 midpoint
is -3. Equal extrema select the latest index, including ties between +0 and -0.
The selected H/L bits are preserved. An exact-zero midpoint is +0; a negative
nonzero mean can correctly underflow to -0. All masked payloads are strictly +0.
Display rounding and numeric equality do not prove bitwise equivalence.

<a id="q388-how-can-middle-be-finite-while-a-width-overflows"></a>

### Q40.8. How can Middle be finite while a width overflows?

The exact mean lies between finite bounds; the kernel avoids overflowing the sum
or difference and avoids premature subnormal loss. Conversely, MaxFloat64 minus
negative MaxFloat64 is not a finite width. Width is not a Result field. Check
caller-side subtraction, denominator positivity, and quotient finiteness before
normalizing. ErrOverflow from Compute concerns packed-output size, not a correctly
computed mean or a later arithmetic expression outside the package.

<a id="q389-will-periodmaxint-allocate-a-maxint-sized-deque"></a>

### Q40.9. Will Period=MaxInt allocate a MaxInt-sized deque?

No. If no output can become ready, no deques are allocated; input validation and
O(n) owning output allocation still occur. Otherwise each queue has exactly P
integer slots, with P<=n. No P+1 sentinel slot is used. This prevents a giant
period/small-history allocation explosion, not all runtime OOM for giant actual
inputs. Byte-size checks neither reserve memory nor recover process exhaustion.

<a id="q3810-does-on-mean-constant-worst-case-latency-per-observation"></a>

### Q40.10. Does O(n) mean constant worst-case latency per observation?

No. Each index is inserted once and removed at most once per queue, giving
amortized O(1) work per bar. A single new extreme can remove O(P) older candidates.
Long removals have additional context checks. Polling every 1024 scan indices
and every 1024 removals within a long insertion is phase-local, not one check
per 1024 aggregate operations or a wall-clock deadline. Allocation is not interruptible
through this loop polling. A cancellation after the last successful check cannot
retroactively revoke a returned artifact.

<a id="q3811-why-does-retaining-upper-keep-more-memory-than-expected"></a>

### Q40.11. Why does retaining Upper keep more memory than expected?

Upper, Middle, and Lower are disjoint regions of one packed array. Each has
cap==len, so append cannot overwrite a neighboring channel, but any remaining
view keeps the shared backing array alive. Copy a selected channel for an independent
lifetime. Copying the Result struct copies slice headers only. Inputs are never
retained; independent calls own separate results. The public slices are mutable,
so callers must synchronize writes and must not assume edited results remain valid.

<a id="q3812-how-should-i-process-chunks-or-corrected-history"></a>

### Q40.12. How should I process chunks or corrected history?

There is no Stream or Snapshot. A suffix needs up to P-1 preceding observations
in include mode, or P in exclude mode; run overlap+suffix and discard the overlap
outputs. Cold independent chunks restart warmup. For an admissible correction at k,
only ready include rows in [k,k+P-1], or exclude rows in [k+1,k+P], can change.
These mathematical intervals must be bounded before machine-integer addition.
Store source/revision, units, row mapping, period, and mode outside Result.
See [batch boundaries](DONCHIAN.md#composition-revision-and-batch-boundaries).

<a id="q3813-can-i-use-current-atr-or-subtract-the-two-legs-highs"></a>

### Q40.13. Can I use current ATR or subtract the two legs' highs?

Those are different information-set and aggregation questions. A pre-bar scale
uses a ready ATR[t-1]; ATR[t] includes the current shock. Neither is automatically
a calibrated risk measure. For paired spreads, aggregate synchronous A-B samples;
independently timed leg extrema do not define observed spread extrema. A ready zero
scale or overflowing difference needs an explicit consumer policy, not an epsilon fix.

<a id="q3814-where-are-executable-scenarios-and-independent-checks"></a>

### Q40.14. Where are executable scenarios and independent checks?

Run `go test ./donchian -run '^Example' -count=1 -v`. The five programs are in
[example_test.go](../indicators/donchian/example_test.go); shared fixtures and independent
O(nP)/rational oracles are in [test_helper_test.go](../indicators/donchian/test_helper_test.go).
The frozen vendor demo is not a live or exchange-audited feed; synthetic spreads
and deliberately corrupted data are separately labeled. Tests use donchian_test,
public calls, and bitwise comparisons rather than blanket tolerances. Report
coverage for each executable file, and distinguish local package checks from
full CI. See [DONCHIAN.md](DONCHIAN.md#testing-and-verification) for commands.

---

<a id="13k-mfi-faq-volume-weighted-transitions-compensated-windows-and-authenticated-replay"></a>

<a id="faq-mfi-faq-volume-weighted-transitions-compensated-windows-and-authenticated-replay"></a>

<a id="39-mfi-faq-volume-weighted-transitions-compensated-windows-and-authenticated-replay"></a>

## 41. MFI FAQ: Volume-weighted transitions, compensated windows and authenticated replay

<a id="q391-what-problem-does-mfi-solve-that-rsi-and-macd-do-not"></a>

### Q41.1. What problem does MFI solve that RSI and MACD do not?

`mfi` measures the proportion of recent **volume-weighted typical-price flow**
attached to rising rather than falling typical prices. RSI smooths closing-price
gains/losses without volume; MACD compares price EMAs and publishes three signed
series. These indicators answer different numerical questions and are not substitutes.
MFI neither classifies buy/sell-initiated orders nor identifies institutional actors.

| Feature | Public surface | Crucial difference |
| --- | --- | --- |
| MFI | `mfi.ComputeDefault`, `mfi.Stream.Push(Bar)` | Positive/negative current `Typical*Volume` over the most recent `P` **transitions** |
| RSI | `rsi.ComputeDefault`, `rsi.Stream.Push(close)` | Wilder smoothing of closing-price gains and losses |
| MACD | `macd.ComputeDefault`, `macd.Stream.Push(close)` | SMA-seeded fast/slow price EMAs and a separate Signal EMA |
| ACF | `acf.ComputeDefault` | Noncausal, whole-window lag correlation; not an online momentum oscillator |

<a id="q392-why-does-mfi14-need-15-bars"></a>

### Q41.2. Why does MFI(14) need **15** bars?

The first valid bar establishes a previous typical price but creates no transition.
Each subsequent bar contributes exactly one positive, negative or zero pair. The
first valid output occurs at **index `P`**, after `P+1` accepted bars, and not at
`P-1`. Before that point `Values` are exactly zero and `Valid` is false.
A batch shorter than the warmup is still successful; it is not `ErrEmptyInput`.

<a id="q393-are-unchanged-price-and-zero-volume-candles-dropped-from-the-ring"></a>

### Q41.3. Are unchanged-price and zero-volume candles dropped from the ring?

**Never.** Both create a `(0,0)` pair, consume one ring slot and expire the correct
old transition. A zero-volume candle with a changed typical price also updates
`previousTypical`, so the *next* bar is compared with the correct price.
Filtering these observations changes the clock of the rolling window.

For `P=2`, typical prices `[1,2,1]` with unit volumes yield MFI `200/3`
at index 2. Appending another price `1` with volume `100` creates an unchanged
transition, evicts the old positive flow `2` and produces MFI **0**. The reported
zero is a valid negative-only window, not a warmup placeholder.

<a id="q394-why-can-mfi-return-exactly-50-0-or-100"></a>

### Q41.4. Why can MFI return exactly 50, 0 or 100?

- **50:** both effective rolling sums are zero (flat prices, no volume or a mixture of zero contributions).
- **100:** positive flow is nonzero and negative flow is zero.
- **0:** negative flow is nonzero and positive flow is zero.

A valid 0 must not be confused with a warmup 0. Always check the `Valid` mask or
the `valid` return from `Push`. The package does not clip an invalid sum into
`[0,100]`, nor does it add an arbitrary epsilon to force a ratio.

<a id="q395-why-does-the-package-validate-open-if-it-is-not-in-typical-price"></a>

### Q41.5. Why does the package validate `Open` if it is not in Typical Price?

Because `Bar` is an OHLCV candle, not merely a HLC triple. The contract requires
finite positive `Open`, `High`, `Low` and `Close`, with
`Low <= Open,Close <= High`; `Volume` must be finite and nonnegative.
Rejecting impossible candle geometry prevents a malformed upstream record from
silently participating in a mathematically valid-looking feature.

<a id="q396-how-do-the-volume-units-affect-an-mfi-value"></a>

### Q41.6. How do the volume units affect an MFI value?

Use the same **base-asset quantity unit** for all bars of one instrument.
A positive uniform scaling of volume preserves the *real-arithmetic* ratio as
long as flows/sums remain representable; it need not preserve all float64 bits.
Do not mix base-asset quantity, quote-currency notional or contract counts in one
window without an explicit caller-side normalization. `mfi` does not perform
instrument metadata lookup, multi-exchange aggregation or currency conversion.

<a id="q397-why-avoid-highlowclose3"></a>

### Q41.7. Why avoid `(High+Low+Close)/3`?

The intermediate three-price sum can overflow even when its mean is finite.
The kernel uses the High-anchored convex expression:

![Stable MFI typical price](https://latex.codecogs.com/svg.image?TP%3DH%2B%5Cfrac%7BL-H%7D%7B3%7D%2B%5Cfrac%7BC-H%7D%7B3%7D)

Both offsets are nonpositive for a valid candle, avoiding this avoidable
positive overflow. It remains binary64 arithmetic, not an exact-rational
average. If a required output is unrepresentable, `ErrOverflow` is returned.

<a id="q398-why-not-calculate-positivesumnegativesum-first"></a>

### Q41.8. Why not calculate `positiveSum/negativeSum` first?

That money-flow ratio becomes unbounded when the negative sum approaches zero.
Even `positiveSum + negativeSum` can overflow despite each signed sum being
finite. The implementation divides the **smaller** sum by the **larger** and
uses a denominator between 1 and 2; it handles all zero cases explicitly.
This does not extend the numeric domain to arbitrary-precision money flows:
every individual flow and both rolling sums must still be representable.

<a id="q399-why-use-neumaier-compensation-and-a-full-ring-rebase"></a>

### Q41.9. Why use Neumaier compensation and a full-ring rebase?

Repeated subtraction of expired contributions can make a naïve floating sum
drift away from a sum of nonnegative ring entries. Two compensated accumulators
reduce that loss. Every `P` successful transitions a deterministic `O(P)` scan
rebuilds the candidate sums from the oldest slot to the newest.
One extra scan is permitted on negative drift between scheduled boundaries;
a second such incident returns `ErrOverflow` rather than silently clamping
or performing unlimited rescans.

A single `Push` therefore has **worst-case `O(P)` time**, although the bounded
number of rebase scans makes its amortized time `O(1)`. A zero-allocation hot
loop is not a worst-case latency guarantee.

<a id="q3910-what-is-the-maximum-period-and-memory-cost"></a>

### Q41.10. What is the maximum period and memory cost?

`Period=0` selects `DefaultPeriod=14`; explicit periods from 1 through
`MaxPeriod=1<<20` (1,048,576) are allowed. A larger or negative period
returns `ErrInvalidOption` **before** ring allocation. Two rings at the maximum
contain 2,097,152 float64 cells, or 16 MiB without structure overhead.
The limit cannot guarantee that the operating system has memory available.

<a id="q3911-in-what-order-are-invalid-inputs-rejected"></a>

### Q41.11. In what order are invalid inputs rejected?

For `Compute`: **period -> nil columns -> empty Open -> mismatched lengths**,
all before any element read. Then bars are inspected in increasing index order.
Within **one** bar, `ErrNonFinite` has precedence over `ErrDomain`.
An `ErrDomain` in an earlier bar can therefore precede an `ErrNonFinite` in a
later bar; do **not** assume the package performs a whole-batch nonfinite scan.

For `Push`, nil/uninitialized receivers take precedence; after that the current
bar is validated before count saturation or arithmetic. On failure, `Push`
returns `(0,false,error)` and leaves all state unchanged. Classify with
`errors.Is`, never by inspecting error strings.

<a id="q3912-is-restore-safe-against-corrupted-or-forged-checkpoints"></a>

### Q41.12. Is `Restore` safe against corrupted or forged checkpoints?

`Restore` checks algorithm/config ID, array shapes, Count-dependent head/used,
rebase-epoch flag, finite and nonnegative slot pairs, unused zeros and effective
sum consistency. The receiver is unchanged on rejection. The public wire fields
are `uint64`, but they must fit native `int` indexes before accessing a Go slice;
external coordinates cannot be wrapped or reduced modulo the period.

**This is a mathematical format validator, not authentication.** `Config` is
SHA-256 of the public algorithm ID concatenated with LE64(period); it does not
hash `FloatState`, `IntState` or `Count`. Authenticate the **entire** canonical
serialized checkpoint with a key or signature before `Restore`, and record the
exchange source offset independently to prevent duplicate-bar replay.

<a id="q3913-will-an-accepted-restored-stream-produce-identical-future-values"></a>

### Q41.13. Will an accepted restored stream produce identical future values?

Under the same package build, floating-point environment and future input
sequence, yes: `Snapshot` retains physical ring order, stored sums,
compensations, previous typical price, head, occupancy, epoch flag and Count.
`Restore` checks a recomputed ring sum but installs the **saved** recurrence
state rather than replacing it with a newly rounded accumulator.
Do not round the exported floating fields, reorder arrays or discard the
compensation terms in checkpoint storage.

<a id="q3914-how-does-a-real-timestamp-gap-differ-from-a-zero-volume-bar"></a>

### Q41.14. How does a real timestamp gap differ from a zero-volume bar?

A real zero-volume bar is an observed candle with a known time slot; it is a
valid transition. A missing bar is absent input, and `mfi` cannot detect it
from OHLCV alone. Validate cadence/sequence outside the package (for example
using `series.Validate` on a known time grid). On a genuine discontinuity, call
`stream.Reset()` and require a new `P+1`-bar warmup. A snapshot does not include
exchange timestamps or guarantee that the source replay position is correct.

<a id="q3915-which-api-should-a-market-data-service-use"></a>

### Q41.15. Which API should a market-data service use?

| Source/request | Prefer | Reason |
| --- | --- | --- |
| Existing five columns | `mfi.Compute` or `mfi.ComputeDefault` | No row-to-column transposition |
| Existing decoder `[]Bar` | `mfi.ComputeCandles` | Clear adapter; uses `O(n)` additional temporary columns |
| One last historical value | `mfi.Latest` | Convenience projection, but still a full `O(n+P)` batch computation |
| High-rate ongoing feed | `mfi.NewPeriod` + `Push` | Retains a bounded ring, no heap allocation per successful steady Push |
| Primary/standby replay | `Snapshot` + authenticated persistence + `Restore` | Preserves compensation and ring topology |

Run one independent stream per instrument and coherent volume unit. The mutable
`Stream` does not support unsynchronized operations from multiple goroutines;
return slices and detached snapshots are caller-owned.

<a id="q3916-what-does-isnil-mean-for-mfiresult"></a>

### Q41.16. What does `IsNil()` mean for `mfi.Result`?

`var r *mfi.Result` has `r.IsNil()==true`, including when stored as an
`interface{ IsNil() bool }`. An allocated `&mfi.Result{}` has `IsNil()==false`
even if its slices are nil. A successful short Compute returns a **non-nil**
Result whose `Valid` entries may all be false. Never infer pointer nilness
from the length or content of the output arrays.

<a id="q3917-which-tests-are-required-before-production-integration"></a>

### Q41.17. Which tests are required before production integration?

Independent analytic fixtures and exact-rational oracles must validate the
math, not just a batch/stream comparison through one kernel. Verify `P+1`
warmup, zero-volume and equal-price expiration, volume scaling within finite
range, overflow atomicity, invalid Snapshot state, every prefix split,
no allocation in steady Push and worst-case rebase cost. All package tests
are external (`package mfi_test`).

```bash
go test ./mfi -count=1 -cover
go test -race ./mfi -count=1
go test ./mfi -run '^Example' -count=1 -v
go test ./mfi -run '^$' -bench . -benchmem
go vet ./...
golangci-lint run
```

See [`MFI.md`](MFI.md), [`../mfi/doc.go`](../indicators/mfi/doc.go), and the five
execution-checked scenarios in [`../mfi/example_test.go`](../indicators/mfi/example_test.go).

---

<a id="13l-obv-faq-cumulative-signed-volume-and-replay-safety"></a>

<a id="faq-obv-faq-cumulative-signed-volume-and-replay-safety"></a>

<a id="40-obv-faq-cumulative-signed-volume-and-replay-safety"></a>

## 42. OBV FAQ: cumulative signed volume and replay safety

<a id="q401-what-does-obv-compute-that-mfi-rsi-and-macd-do-not"></a>

### Q42.1. What does `obv` compute that `mfi`, `rsi` and `macd` do not?

`obv` accumulates **signed current-candle volume** according to successive
closing-price directions. Its result is an unbounded cumulative feature in
the supplied volume units. `mfi` instead computes a **bounded rolling
[0,100] typical-price money-flow ratio**, `rsi` measures smoothed changes
in price strength, and `macd` measures differences between SMA-seeded EMAs.
These results and their warmup policies are not interchangeable.

<a id="q402-why-is-the-first-obvresultvalues0-zero-and-already-valid"></a>

### Q42.2. Why is the first `obv.Result.Values[0]` zero and already valid?

There is no earlier close against which to sign the initial candle's volume.
The first bar **only** seeds `previousClose`, and the first accepted output is
positive `0.0` with `Valid[0]=true`. For a singleton with even
`Volume=math.MaxFloat64`, `Compute` must return `[0]` without overflow.
Unlike MFI, there is no period and no unready prefix.

<a id="q403-can-i-remove-unchanged-price-or-zero-volume-candles"></a>

### Q42.3. Can I remove unchanged-price or zero-volume candles?

No. Both are accepted observations, update `previousClose`, and increment
`Count`; their contribution is zero. Dropping an unchanged-close bar can
leave the displayed balance and next comparison unchanged, but it still
corrupts the accepted Count and feed-offset correspondence. Dropping a
zero-volume bar **whose close changed** can additionally reverse the sign
of a later contribution. A **missing** candle is a different state: the
upstream feed must detect discontinuity and choose an explicit reset/replay
policy. OBV itself has no timestamps.

<a id="q404-does-obv-examine-open-high-and-low-if-only-close-signs-volume"></a>

### Q42.4. Does OBV examine Open, High and Low if only Close signs volume?

Yes. `Bar` and `Bars` must satisfy complete finite-positive OHLC geometry:
`Low<=Open,Close<=High`, `High>=Low`, `Volume>=0`. Every input field is
validated to reject malformed market records. `Open>High` returns
`ErrDomain` even if Close and Volume are plausible.

<a id="q405-which-api-should-i-use-for-batch-row-oriented-feed-and-streaming"></a>

### Q42.5. Which API should I use for batch, row-oriented feed and streaming?

| Input/use | Public call | Ownership |
| --- | --- | --- |
| Five aligned OHLCV columns | `obv.Compute(obv.Bars{...})` | Read-only input; detached Values/Valid |
| Decoded chronological candle rows | `obv.ComputeCandles([]obv.Bar{...})` | No five-column transposition or retention |
| Single live candle | `stream := obv.New(); stream.Push(bar)` | Mutable single-owner state |
| New known epoch | `stream.Reset()` | Starts from a new first-bar zero |
| Controlled handoff | `state := stream.Snapshot(); backup.Restore(state)` | Detached checkpoint; external authentication |

`Stream{}` is as usable as `New()`. There are no `Options`, `Context` or hidden
period modes in the OBV package.

<a id="q406-what-error-takes-precedence-for-malformed-columns-and-ohlcv"></a>

### Q42.6. What error takes precedence for malformed columns and OHLCV?

First: nil any-column → `ErrNilInput`; non-nil empty Open →
`ErrEmptyInput`; unequal column lengths → `ErrShape`. Only after shape
validation are individual rows inspected in increasing index order. The
first failing row wins, with nonfinite input (`ErrNonFinite`) taking priority
over domain geometry (`ErrDomain`) *within that row*. Numeric Count or
accumulation failure is `ErrOverflow`. Always use `errors.Is`.

<a id="q407-why-not-use-sum--volume-or-sum---volume-directly"></a>

### Q42.7. Why not use `sum += volume` or `sum -= volume` directly?

At `1e16` magnitude, adding an exact `1` can round away the increment.
When a later opposite-signed `1e16` arrives, ordinary accumulation reports
zero instead of `1`. OBV retains a Neumaier correction; the displayed value
is the finite `sum+compensation`. Both components are needed for correct
future cancellation. This improves accuracy, not arbitrary precision.

<a id="q408-can-a-valid-finite-pair-of-volumes-still-trigger-erroverflow"></a>

### Q42.8. Can a valid finite pair of volumes still trigger `ErrOverflow`?

Yes. The cumulative result may exceed the representable binary64 range.
The kernel attempts cancellation-first rebalance for intermediate overflow
that might otherwise conceal a finite result; it never silently clips,
ignores a bar or invents infinity as a normal OBV. If the operation fails,
`Push` returns no valid observation and leaves **all** stream fields intact.
A late batch overflow returns `(nil,error)` rather than a usable prefix.

<a id="q409-how-do-i-prove-push-rejected-a-candle-without-partial-mutation"></a>

### Q42.9. How do I prove `Push` rejected a candle without partial mutation?

Capture `before := stream.Snapshot()` and compare **all** fields with
`stream.Snapshot()` directly after the failed Push. Compare `FloatState`
using `math.Float64bits` because compensation or even a signed zero may
change while the displayed total appears identical. Then replay a corrected
valid bar and check that it compares against the last accepted close.

<a id="q4010-what-exactly-is-inside-the-v1-snapshot"></a>

### Q42.10. What exactly is inside the v1 Snapshot?

`Algorithm="obv/neumaier/v1"`, `Config=lowercase
SHA256(ASCII Algorithm)`, `Count`, `FloatState=[previousClose,sum,compensation]`
and `IntState=[]` of length zero. `Count=0` requires zero coordinates;
`Count=1` requires a positive previous close and zero contributions.
`Count=MaxUint64` can be restored, but the next Push rejects with
`ErrOverflow`. Nil `Snapshot()` returns `Snapshot{}`; nil `Restore` reports
`ErrNilInput` and nil `Reset()` is harmless.

<a id="q4011-does-config-protect-against-forged-state-or-replay"></a>

### Q42.11. Does Config protect against forged state or replay?

No. It is SHA-256 of a **fixed public algorithm string**, not a hash of
the mutable fields and not a keyed MAC. `Restore` protects against malformed
or incompatible **structure**, not an authenticated market history. Sign or
MAC the *entire serialized snapshot* together with the instrument, volume
unit, source feed identity and last committed offset, and enforce replay
protection outside `obv`.

<a id="q4012-are-returned-result-slices-and-checkpoints-safe-to-modify"></a>

### Q42.12. Are returned Result slices and checkpoints safe to modify?

They are detached and caller-owned. `Restore` copies values into scalar
stream fields and retains no input slice. Concurrent calls mutating one
Stream are **unsupported**; use one owner or external synchronization.
`Result.IsNil()` checks the result pointer, not whether slices have length
zero. An allocated empty `Result{}` is not a successful computation.

<a id="q4013-can-i-sum-obv-across-different-instruments-or-claim-smart-money"></a>

### Q42.13. Can I sum OBV across different instruments or claim “smart money”?

Not without a separately justified unit conversion and aggregation rule.
Some feeds report base assets, others contracts or quote notional. A growing
OBV records volume attached to upward close transitions; it cannot identify
buyers, institutions, executed order types, or guarantee a future breakout.
Any screening threshold or strategy belongs to the caller, not this package.

<a id="q4014-how-should-i-verify-this-package-before-production"></a>

### Q42.14. How should I verify this package before production?

Start with independent hand or rational oracles, not only batch/stream parity
through the shared kernel. Cover OBV01-OBV08: first-bar zero, cancellation
`(+1e16,+1,-1e16)`, equal close with huge volume, true overflow and state
rollback, volume scaling, malformed OHLC, and checkpoint continuation at
count zero/one and after cancellation. Test nonfinite fields, nil receivers,
source ownership and nonzero-delta allocation behavior. The tests live
strictly in `package obv_test`.

```bash
go test ./obv -count=1 -cover
go test ./obv -race -count=1
go test ./obv -run '^Example' -count=1 -v
go test ./obv -run '^$' -bench . -benchmem
go test ./...
go vet ./...
golangci-lint run
```

For complete mathematics, ABI, code examples and the trust model, see
[`OBV.md`](OBV.md), [`../obv/doc.go`](../indicators/obv/doc.go) and the five
[`../obv/example_test.go`](../indicators/obv/example_test.go) scenarios.

---

<a id="13m-ad-faq-close-location-volume-precision-and-checkpoint-safety"></a>

<a id="faq-ad-faq-close-location-volume-precision-and-checkpoint-safety"></a>

<a id="41-ad-faq-close-location-volume-precision-and-checkpoint-safety"></a>

## 43. AD FAQ: Close-Location Volume, Precision and Checkpoint Safety

<a id="q411-is-ad-advancedecline-an-obv-synonym-or-a-trading-signal"></a>

### Q43.1. Is `ad` Advance/Decline, an OBV synonym, or a trading signal?

No. `ad` is **Chaikin Accumulation/Distribution**, the cumulative sum of
current-candle *close-location multiplier* times current-candle **base
volume**. Advance/Decline is a market-breadth concept; automatic
differentiation is unrelated. `obv` signs a candle's volume by comparing its
close with the previous accepted close. `mfi` produces a bounded rolling
Money Flow Index from typical-price transitions. `ad` neither generates
thresholds nor identifies traders or future returns.

<a id="q412-why-is-the-first-ad-output-nonzero-and-already-valid"></a>

### Q43.2. Why is the first A/D output nonzero and already valid?

The accumulator starts at zero **before** index zero, but the first candle
has enough information to compute its own position in its High/Low range.
For `Open=1.5, High=2, Low=1, Close=2, Volume=3`, the multiplier is `+1`
and `Values[0]=3`, `Valid[0]=true`. `obv` deliberately seeds its first close
without adding volume; transferring that rule to `ad` would be incorrect.
There is no period and no warmup for any successful A/D batch.

<a id="q413-why-not-compute-2close-high-lowhigh-low"></a>

### Q43.3. Why not compute `(2*Close-High-Low)/(High-Low)`?

It can overflow **before** division if Close approaches
`math.MaxFloat64`, even for a perfectly valid positive candle with a
multiplier between `-1` and `1`. The implemented calculation forms
`left=Close-Low`, `right=High-Close`, `spread=High-Low`, and divides
`(left-right)/spread`. Positive finite accepted prices ensure these
distances and spread are finite. There is no automatic multiplier clamp or
price-epsilon repair; changing the formula changes numerical behavior.

<a id="q414-what-if-high--low-and-volume-is-enormous"></a>

### Q43.4. What if `High == Low` and Volume is enormous?

A valid zero-spread candle must have all four OHLC prices equal. The
multiplier is explicitly **zero**, so the contribution is **zero** even if
Volume is `math.MaxFloat64`. The bar is still accepted and increments
`Count`. No division occurs. A nonflat Open or Close outside the equal
boundaries remains `ErrDomain`; flatness is not an exemption from geometry.

<a id="q415-why-validate-open-when-the-formula-only-uses-high-low-close"></a>

### Q43.5. Why validate Open when the formula only uses High, Low, Close?

Open is part of the candle's public integrity contract. A record with
`Open<Low` or `Open>High` is malformed and returns `ErrDomain`, even if
its multiplier could be computed. The same rule applies to `obv` and
`mfi` inputs. Prices must be finite and **strictly positive**; volumes
must be finite and **nonnegative**. The package never repairs vendor data.

<a id="q416-which-shape-and-numeric-error-takes-precedence"></a>

### Q43.6. Which shape and numeric error takes precedence?

For `Compute(ad.Bars{...})`:

```text
any nil column -> ErrNilInput
then non-nil empty Open -> ErrEmptyInput
then unequal column lengths -> ErrShape
then any nonfinite field anywhere -> ErrNonFinite
then any price/volume/geometry violation anywhere -> ErrDomain
then unrepresentable output allocation or arithmetic -> ErrOverflow
```

Both numeric categories are scanned across the **entire** history. Thus a
NaN at the final index takes precedence over an invalid finite Open at
index zero. This differs from the per-row precedence documented for `obv`.
`ComputeCandles([]Bar)` has no five-column shape check but has the same
global numeric-category ordering. `Stream.Push` validates just its current
bar after checking the receiver. Classify errors using `errors.Is`.

<a id="q417-which-public-facade-fits-my-data-layout"></a>

### Q43.7. Which public facade fits my data layout?

| Workload | API | Key cost or guarantee |
| --- | --- | --- |
| Five aligned price/volume columns | `ad.Compute(ad.Bars{...})` | O(n) time/space, detached `Result` |
| Already-decoded row slice | `ad.ComputeCandles(candles)` | No five-column transposition; O(n) output |
| Last value from whole history | `ad.Latest(bars)` / `ad.LatestCandles(rows)` | Delegate to complete batch; O(n) time **and memory** |
| Each incoming completed candle | `stream := ad.New(); stream.Push(bar)` | Transactional O(1), zero steady-state heap allocs |
| New explicitly chosen accumulation origin | `stream.Reset()` | Clears count, sum, compensation |
| Controlled service handoff | `Snapshot()` / `Restore(state)` | Detached and version-checked, not authenticated |

No `Options`, `NewPeriod`, `context.Context`, epsilon, or hidden fast mode exists.
A zero-valued `ad.Stream{}` works exactly like `ad.New()`.

<a id="q418-what-does-validtrue-tell-me"></a>

### Q43.8. What does `Valid=true` tell me?

Only that the A/D observation was successfully computed. A valid A/D of
zero may be a midpoint, a flat candle, a zero-volume candle, or cancellation
of earlier contributions. All accepted bars have `Valid=true`, including
bar zero. It does **not** certify feed authenticity or a statistically
significant signal. `(*ad.Result).IsNil()` checks **pointer presence** for
`core.Nilable`; an allocated empty `Result{}` is not a valid Compute result.

<a id="q419-is-the-multiplier-always-in--11-is-ad-bounded-too"></a>

### Q43.9. Is the multiplier always in `[-1,1]`? Is A/D bounded too?

Validated candle geometry guarantees the multiplier is in `[-1,1]` without
clipping. Therefore a **single** contribution has magnitude at most the
bar's Volume. The **cumulative** balance is not limited to `[-1,1]`, to
`[0,100]`, or to any individual bar's Volume. Do not confuse the
multiplier with the A/D line or the bounded MFI oscillator.

<a id="q4110-does-a-positive-affine-change-of-prices-preserve-the-answer"></a>

### Q43.10. Does a positive affine change of prices preserve the answer?

In ideal arithmetic, any positive scale plus offset that preserves the
candle's order preserves its relative close location. With binary64 inputs,
that is only reliable when the transformed High/Low/Close differences remain
representable. If rounding collapses a nonzero range, the library sees a
flat bar instead. Do not promise exact affine invariance under arbitrary
huge offsets or tiny spreads; test representable fixtures and rational
oracles when validating numerical changes.

<a id="q4111-why-keep-both-neumaier-components"></a>

### Q43.11. Why keep both Neumaier components?

Adding `+1e16`, `+1`, `-1e16` with ordinary float64 accumulation can lose
the middle `1`. Neumaier stores a rounding correction; `sum+compensation`
returns `1` for that fixture. Checkpoints **must not** replace the pair
with the rounded displayed total, because later cancellation depends on
both coordinates. The implementation still has finite `float64` limits.

<a id="q4112-what-does-erroverflow-mean-and-is-push-atomic"></a>

### Q43.12. What does `ErrOverflow` mean, and is `Push` atomic?

`ErrOverflow` means the fixed recurrence cannot represent the next
compensated state as finite, or `Count` is exhausted; batch allocation
byte-product overflow also uses this sentinel. An intermediate direct
addition may overflow while an opposing stored correction makes a finite
rebase possible, so the kernel tries a **cancellation-first rebase** before
rejecting. On a failed `Push`, `value=0`, `valid=false`, and the stream's
sum, correction, and Count are all unchanged. On any batch error, `Result`
is nil with **no** published prefix. Runtime operating-system OOM is not a
recoverable ErrOverflow guarantee.

<a id="q4113-how-can-i-check-rollback-without-accessing-private-fields"></a>

### Q43.13. How can I check rollback without accessing private fields?

Capture `before := stream.Snapshot()`, deliberately attempt an invalid
candle or an unrepresentable contribution, and compare `before` to the
snapshot after failure. Compare `FloatState` with `math.Float64bits` and
check `Algorithm`, `Config`, `Count`, and both slice lengths. A check of
only the displayed total can miss corrupted correction state. The tests
remain in external `package ad_test`; no internal test hooks are required.

<a id="q4114-what-is-the-exact-v1-checkpoint-schema"></a>

### Q43.14. What is the exact v1 checkpoint schema?

```text
Algorithm   "ad/chaikin-neumaier/v1"
Config      lowercase SHA-256 of ASCII Algorithm
Count       number of accepted bars
FloatState  [sum, compensation] (exactly 2 finite float64 values)
IntState    [] (length zero)
```

`sum+compensation` must be finite. `Count=0` requires both coordinates
numerically zero and restores the canonical `Stream{}` state. A restored
`Count=math.MaxUint64` is valid but the next Push fails with
`ErrOverflow`. There is **no previousClose**, unlike the OBV snapshot.
Nil `Snapshot` returns `Snapshot{}`; nil `Reset` does nothing; nil `Push`
and `Restore` report `ErrNilInput`. A bad version/config/layout/numeric
state returns `ErrStateVersion` **before modifying** the receiver.

<a id="q4115-can-config-authenticate-a-checkpoint-or-prevent-replay"></a>

### Q43.15. Can Config authenticate a checkpoint or prevent replay?

No. `Config` hashes a **public fixed algorithm string**. An attacker can
compute the same hash for a forged state, so it is only a compatibility
fingerprint. Authenticate the **entire serialized snapshot** together with
feed identity, asset, base-unit convention, cumulative epoch and last
committed source offset. Enforce exactly-once replay externally and resume
from the next unprocessed candle after Restore. The package does not read
or validate that offset or use clocks or network I/O.

<a id="q4116-what-if-a-candle-is-missing-duplicated-or-zero-volume"></a>

### Q43.16. What if a candle is missing, duplicated, or zero-volume?

`ad` does not see timestamps. A present zero-volume candle is valid,
produces zero contribution, and increases Count. A **missing** candle is
not reconstructed; it can change the cumulative history and provenance.
Use `series.Validate` or another explicit upstream integrity check to
establish cadence. On a known gap, choose reject/replay or `Reset` to begin
an entirely new origin. Comparing raw A/D levels across reset epochs or
assets with incompatible base-volume units is not meaningful by itself.

<a id="q4117-are-batch-results-snapshots-and-streams-safe-across-goroutines"></a>

### Q43.17. Are batch Results, snapshots and streams safe across goroutines?

Returned `Values`, `Valid` and snapshot slices are detached, caller-owned
memory; Restore copies two scalar coordinates and retains no input arrays.
A **single mutable Stream** has no locks and must have one owner or
external synchronization for Push, Snapshot, Restore and Reset. Separate
streams can run simultaneously on stable inputs. Mutating a caller-owned
batch column or row slice during Compute is unsupported and can race.

<a id="q4118-does-pricead-divergence-prove-accumulation-or-a-breakout"></a>

### Q43.18. Does price/A/D divergence prove accumulation or a breakout?

No. A/D is a reproducible price-position-weighted **volume feature**, not a
divergence detector, order-book model, causal attribution, or significance
test. An application can compare A/D movement to price movement, but must
define comparable windows/origins, volume units, data quality, a historical
training/holdout split, and an independently validated decision rule. The
`ad` package intentionally has no threshold or signal API.

<a id="q4119-what-must-tests-and-benchmarks-verify-before-integration"></a>

### Q43.19. What must tests and benchmarks verify before integration?

Use independent high/low/midpoint/flat-candle oracles, near-MaxFloat64 and
large-offset cases, accurate cancellation and true overflow, exact global
error precedence, failed-Push rollback, snapshot corruption, detached
ownership, and checkpoint continuation at **every** prefix. Verify per-bar
bitwise parity among Compute, ComputeCandles and Stream.Push, but never use
parity as a substitute for independent mathematics. Benchmarks must drive
nonflat candles with varying signed volume and check `Push` allocs/op.

```sh
go test ./ad -count=1 -cover
go test ./ad -race -count=1
go test ./ad -run '^Example' -count=1 -v
go test ./ad -run '^$' -bench 'Benchmark(Compute|Push)' -benchmem
go test ./...
go vet ./...
golangci-lint run
```

See [`AD.md`](AD.md), [`../ad/doc.go`](../indicators/ad/doc.go) and the six
executable usage cases in [`../ad/example_test.go`](../indicators/ad/example_test.go).

---

<a id="13y-vwap-faq-anchors-exact-means-and-continuation"></a>

<a id="faq-vwap-faq-anchors-exact-means-and-continuation"></a>

<a id="42-vwap-faq-anchors-exact-means-and-continuation"></a>

## 44. VWAP FAQ: Anchors, Exact Means, and Continuation

<a id="q421-which-facade-should-i-use-and-what-do-default-options-select"></a>

### Q44.1. Which facade should I use, and what do default options select?

Use `Compute(ctx,price,volume,reset,opts)` for a complete history and `New(opts)`
for a single-owner Stream. `ComputeDefault` and `NewDefault` merely supply
`Options{}`. Options has no fields or invalid value; there is no option-error
sentinel, implicit anchor, period, calendar, price-proxy mode, or tolerance.
The default wrappers preserve all output channels, errors, context polls, and
ownership of their canonical calls.

<a id="q422-why-does-the-first-record-fail-with-erranchor"></a>

### Q44.2. Why does the first record fail with ErrAnchor?

Every nonempty batch requires reset[0]=true. After New/NewDefault or Reset, the
first successful Push also requires reset=true. The package will not infer a
session origin. A failed first call does not start the stream or consume a
pending application anchor. The shape check precedes batch reset[0] access;
anchor validation precedes first-row finite/domain checks.

<a id="q423-why-can-count-be-positive-while-valid-is-false"></a>

### Q44.3. Why can Count be positive while Valid is false?

Count includes all accepted records of the current segment, including zero
volume. Readiness needs **positive cumulative volume**. Until then payload is
+0 with Valid=false. Once ready, a non-reset zero-volume row retains the preceding
VWAP bits and Valid=true, but still increments Count. A successful zero-volume
reset starts a new masked segment, not a carried ready mean. An exact weighted
cancellation can instead yield +0/true; numerical zero alone says nothing about
readiness. `Result.IsNil()` tests only whether its pointer is nil.

<a id="q424-are-empty-input-negative-prices-and-negative-zero-permitted"></a>

### Q44.4. Are empty input, negative prices, and negative zero permitted?

Three empty channels, including nil/empty combinations, succeed after context
checks with a non-nil Result and non-nil empty Values/Valid. A nonempty channel
mixed with a nil one is a shape failure. Any finite price sign is legal, including
zero. Volume must be finite and nonnegative; both zero signs are treated as zero
weight. Exact mathematical zero is canonical +0; a negative nonzero exact mean
may correctly round to -0, and a later zero-weight row preserves those bits.

<a id="q425-which-error-wins-and-why-can-a-shape-error-have-two-identities"></a>

### Q44.5. Which error wins, and why can a shape error have two identities?

Compute checks context, shape, first anchor, then increasing-index rows; within
each row it checks finiteness before the volume domain. An earlier finite negative
weight beats a later NaN. Do not copy Donchian's whole-array nonfinite priority.
A nil channel mixed with a nonempty channel matches both ErrShape and ErrNilInput
through errors.Is. Ordinary non-nil length mismatches match ErrShape only.

```go
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package main

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/lvlath/go/market/vwap"
)

// main demonstrates overlapping error identities and per-index validation order.
// Deliberately rejected inputs never produce a partial Result.
// Implementation:
//   - Stage 1: submit a mixed nil/nonempty shape and a missing first anchor.
//   - Stage 2: submit an earlier negative weight followed by a later NaN price.
//   - Stage 3: classify failures with errors.Is and pointer-only IsNil.
//
// Behavior highlights:
//   - A later nonfinite row does not override an earlier finite negative volume.
//
// Inputs:
//   - Fixed invalid records used only to demonstrate public failure classes.
//
// Returns:
//   - Deterministic error-category booleans; no successful measurements are consumed.
//
// Errors:
//   - ErrShape/ErrNilInput, ErrAnchor, and ErrVolume are expected here.
//
// Determinism:
//   - Active context, fixed index order, and no concurrent cancellation.
//
// Complexity:
//   - O(n) validation, O(1) numerical workspace; all examples reject before output allocation.
//
// Notes:
//   - IsNil is safe for a nil *Result and says nothing about readiness on a non-nil Result.
//
// AI-Hints:
//   - Do not copy Donchian's whole-array nonfinite priority into VWAP handling.
func main() {
	ctx := context.Background() // Keep cancellation out of this precedence demonstration.
	// A nil channel in a nonempty shape has two machine-readable classifications.
	missing, err := vwap.ComputeDefault(ctx, nil, []float64{1}, []bool{true})
	fmt.Printf("shape=%t nil-input=%t result-nil=%t\n",
		errors.Is(err, vwap.ErrShape), errors.Is(err, vwap.ErrNilInput), missing.IsNil())
	// The missing first anchor wins before the deliberately nonfinite price is read.
	unanchored, err := vwap.ComputeDefault(ctx, []float64{math.NaN()}, []float64{1}, []bool{false})
	fmt.Printf("anchor=%t nonfinite=%t result-nil=%t\n",
		errors.Is(err, vwap.ErrAnchor), errors.Is(err, vwap.ErrNonFinite), unanchored.IsNil())
	// Row zero's finite negative weight is detected before row one's NaN.
	rejected, err := vwap.ComputeDefault(ctx, []float64{1, math.NaN()}, []float64{-1, 1}, []bool{true, false})
	fmt.Printf("volume=%t nonfinite=%t result-nil=%t\n",
		errors.Is(err, vwap.ErrVolume), errors.Is(err, vwap.ErrNonFinite), rejected.IsNil())
}
```

Output:

```text
shape=true nil-input=true result-nil=true
anchor=true nonfinite=false result-nil=true
volume=true nonfinite=false result-nil=true
```

Push checks context before receiver construction, then anchor, current-row
finiteness, volume, non-reset count exhaustion, and final context before commit.
Restore has no context parameter. Context cancellation observed after start can
race input failure; no deterministic ordering of two concurrent events is promised.

<a id="q426-can-i-ignore-a-nan-price-when-its-volume-is-zero"></a>

### Q44.6. Can I ignore a NaN price when its volume is zero?

No. Every supplied row must be finite, including masked, zero-weight, and later
reset rows. Invalid observations are not repaired, skipped, or replaced by zero.
All batch errors return nil; an invalid later record can reject the entire batch
even though admitted future records cannot change an earlier numerical prefix.
There is no partial-prefix result mode. Keep an existing artifact until a full
replacement has succeeded.

<a id="q427-how-can-1e308-times-1e308-remain-usable"></a>

### Q44.7. How can 1e308 times 1e308 remain usable?

The kernel never forms that product in float64. It accumulates exact represented
weights in units of 2^-1074 and products in 2^-2148 integer units, then rounds the
scaled ratio once. A mean with nonnegative weights lies between its positive-weight
finite prices. Huge exact sums do not cause ErrOverflow merely because a float
sum would fail. `[1e308,1,-1e308]` with unit weights retains the residual and returns
RN64(1/3), not zero. See [the exact proof](VWAP.md#mathematical-contract).

<a id="q428-does-exact-arithmetic-recover-trade-vwap-from-hlc3-or-bar-closes"></a>

### Q44.8. Does exact arithmetic recover trade VWAP from HLC3 or bar closes?

No. The caller chooses the supplied price; there is no OHLC adapter inside VWAP.
A close-volume or HLC3-volume benchmark is a volume-weighted **bar proxy**. Missing
within-bar trade prices cannot be reconstructed. Decimal-to-binary conversion and
any upstream HLC3/spread arithmetic have already occurred before this kernel.
Use actual admitted trade prices/quantities when that is the intended estimand,
and separately establish feed completeness, revisions, and price/volume units.

<a id="q429-why-is-reset-followed-by-push-not-an-atomic-replacement"></a>

### Q44.9. Why is Reset followed by Push not an atomic replacement?

`Reset()` immediately discards the old segment and has no subsequent rollback
relationship with another call. `Reset(); Push(badRow)` therefore leaves the stream
reset. Use `Push(ctx,price,volume,true)` for atomic reset-plus-observation: the
candidate includes the reset and current row, and only a successful final context
check allows commit. Any error returns Value{} and leaves the old state intact.
Update an application's pending-reset latch only after that success.

<a id="q4210-what-do-nil-and-zero-value-stream-methods-do"></a>

### Q44.10. What do nil and zero-value stream methods do?

Push/Restore on nil return ErrNilInput; on unconstructed Stream{} they return
ErrStateVersion. For Push, nil/canceled context wins before receiver inspection.
Reset on either receiver is a no-op and does not construct it. Snapshot returns
Snapshot{} on either. New/NewDefault instead produces a constructed unstarted
stream whose snapshot is versioned with Count=0, Started=false and "0" sum strings.
A valid Restore must target such a constructed stream, not a zero struct.

<a id="q4211-what-must-be-persisted-and-does-restore-authenticate-history"></a>

### Q44.11. What must be persisted, and does Restore authenticate history?

Snapshot v1 (`vwap/exact-weighted/v1`) stores Options, Count, Started, VolumeSum,
and WeightedSum. Both sum strings are canonical ASCII decimal, at most 1300 bytes;
volume is nonnegative. Restore validates phase, bit bounds and the inequalities
V<=Count*Umax and abs(W)<=V*Umax before one assignment. It reconstructs the cached
mean/readiness; there is no serialized Current value to trust.

These are structural continuation checks, not proof of a real sequence of trades.
Store source identity/revision, cursor, instrument/units, and anchor-policy identity
atomically with state; authenticate the envelope externally. Bound untrusted
transport size before JSON decoding. Use typed uint64 handling: a float64 JSON
intermediate can lose Count bits. See [snapshot details](VWAP.md#snapshotrestore-and-trust-boundaries).

<a id="q4212-why-is-count-not-a-source-sequence-number-or-a-restart-offset"></a>

### Q44.12. Why is Count not a source sequence number or a restart offset?

Count resets per segment, grows on zero-weight rows, and does not identify duplicate
messages. Store the next source offset or sequence separately. Resume only the unread
suffix; overlapping replay without admission control adds duplicate weights. A saved
Count at MaxUint64 is structurally permitted: a non-reset Push returns ErrOverflow,
while a valid reset starts Count=1. Invalid input still prevents that reset.

<a id="q4213-does-an-explicit-reset-flag-prevent-look-ahead-bias"></a>

### Q44.13. Does an explicit reset flag prevent look-ahead bias?

It prevents the library from inventing an origin; it cannot prove how the caller
selected that flag. There are no timestamps or AvailableAt fields in this API.
An event-time origin backfilled after late delivery is not the same live feature
as an origin chosen when the event becomes available. Pivot confirmation,
bar finality, historical revisions, ordering and calendars belong to admission.
A current-inclusive VWAP is available after its accepted record, not a pre-record
baseline or permission to execute at that already observed price.

<a id="q4214-can-i-run-independent-batch-chunks-or-subtract-corrected-trades"></a>

### Q44.14. Can I run independent batch chunks or subtract corrected trades?

Independent Compute calls start fresh and require their own first anchors; they
do not continue an old segment. Retain a Stream or Restore the matching state and
Push the unread suffix. There is no public Merge or inverse/removal operation;
negative volume is not a correction mechanism. Replay a correction from before
the affected observation. With unchanged resets, only that segment's later
prefixes may change; a later unchanged reset isolates following values. Changes
to resets, insertion/deletion, or availability require rebuilding segmentation
and source offsets as well. See [composition and corrections](VWAP.md#composition-corrections-and-application-boundaries).

<a id="q4215-can-i-divide-by-vwap-or-subtract-independent-leg-benchmarks"></a>

### Q44.15. Can I divide by VWAP or subtract independent leg benchmarks?

Those are consumer definitions, not output guarantees. A ready signed/zero mean
is not a safe positive-price bps divisor; a difference between finite means can
still overflow. Check units, masks, information sets, denominator domain, and
finite arithmetic. For a paired spread, align both legs and weight each paired
price by its matched quantity. Independent leg VWAPs generally have different
weights and do not define that paired basis. A market/fill price comparison does
not estimate fees, market impact attribution, or complete implementation shortfall.

<a id="q4216-what-are-the-actual-complexity-and-concurrency-limits"></a>

### Q44.16. What are the actual complexity and concurrency limits?

One Stream has one owner, including Snapshot reads. Error atomicity supplies no
mutex or concurrent snapshot isolation. Independent instances and stable-input
batch calls are independent. With L=67 fixed limbs, Push uses O(L) work and no
internal heap allocation, while Compute performs two linear scans with O(n*L)
time, O(n) owning output and O(L) workspace. Snapshot/Restore use bounded O(D*L)
work, D<=1300; returned strings, external decoding, logs and custom contexts have
separate costs. Byte checks do not guarantee RAM availability, and periodic context
polls are not a hard real-time deadline. Copying Result shares its slice arrays;
a value copy of the constructed Stream instead has detached fixed state.

<a id="q4217-where-are-the-real-scenarios-and-the-pure-go-coverage-check"></a>

### Q44.17. Where are the real scenarios and the pure-Go coverage check?

Run `go test ./vwap -run '^Example' -count=1 -v`. The five
[examples](../market/vwap/example_test.go) use a frozen vendor-demo IBM bar subset and
four separately labeled engineered market/fill, event-delivery, failover and paired-
spread tapes. The [shared helpers](../market/vwap/test_helper_test.go) preserve provenance
and independent rational oracles; no live requests, go:embed or data-file dependency
is needed. A frozen demo is not a current quote or independently audited tick feed.

The optional coverage gate is also in `package vwap_test`. From the repository root:

```sh
# Build fresh evidence without inheriting an old gate request.
unset LVLATH_VWAP_COVERPROFILE
go test ./market/vwap -count=1 -covermode=atomic -coverprofile=vwap.coverage.out
# Use an absolute path because the package test working directory is market/vwap/.
LVLATH_VWAP_COVERPROFILE="$PWD/vwap.coverage.out" \
  go test ./market/vwap -run '^TestVWAP_CoverageThreshold$' -count=1 -v
```

The gate skips only when that variable is unset. An explicitly missing or malformed
profile fails; per-file and overall statement coverage must each reach 92%.
Files with no instrumented statements are N/A. CI must generate the profile from
the same checkout immediately first; the parser cannot authenticate freshness.
This test infrastructure does not enter the production package or add a Python tool.
See [the complete verification commands](VWAP.md#verification-commands-and-integration).

---

<a id="13ah-cvd-faq-anchored-flow-and-provenance"></a>

<a id="faq-cvd-faq-anchored-flow-and-provenance"></a>

<a id="43-cvd-faq-anchored-flow-and-provenance"></a>

## 45. CVD FAQ: Anchored Flow and Provenance

<a id="q431-which-facade-should-i-choose"></a>

### Q45.1. Which facade should I choose?

Use `Compute(ctx, trades, reset, Options{Method: ..., UnknownPolicy: ...})`
when policy is configuration. `ComputeStrict` fixes RejectUnknown; even Unknown(0)
returns ErrSide. `ComputeTracked` fixes TrackUnknown and retains all unknown
quantity separately. Both still require Method and reset and return all five
channels; neither infers a classifier, calendar, or continuation state.

<a id="q432-why-can-valid-be-true-while-complete-is-false"></a>

### Q45.2. Why can Valid be true while Complete is false?

Valid means that the classified numerical prefix is representable. On successful
calls it is true at every index. Complete means zero accumulated unknown quantity
since the last reset. Unknown with positive volume makes it false until reset;
known trades and Unknown(0) do not restore it. Neither flag certifies sequence
coverage, classifier accuracy or market completeness. Preserve an independent
ingestion manifest and apply caller-owned release criteria.

<a id="q433-why-does-sell263-work-while-buy263-fails"></a>

### Q45.3. Why does Sell(2^63) work while Buy(2^63) fails?

The int64 domain includes -2^63 but ends at 2^63-1. Sell maps the special
negative endpoint directly; ordinary admitted magnitudes are reconstructed with
widening-only integer operations. The package checks every Delta and Cumulative,
not just the last value. It independently checks UnknownVolume in uint64.
Buy(MaxInt64), Buy(1), Sell(1) fails at index 1; a later compensation or reset
cannot repair an unrepresentable output. Use errors.Is(err, cvd.ErrOverflow);
do not truncate, wrap, or switch to float64 to conceal the failure.

<a id="q434-can-i-resume-from-the-middle-of-a-segment"></a>

### Q45.4. Can I resume from the middle of a segment?

Not through this batch API. Nonempty equal-length inputs require reset[0]=true,
and every reset applies before its record. Use a genuine segment start;
recompute from that origin after corrections. Independently replaying disjoint
actual segments reproduces their channels, but artificial chunk origins alter
the result. Empty input still requires valid options and a non-nil active context.

<a id="q435-does-a-divergent-cvd-prove-absorption-or-predict-returns"></a>

### Q45.5. Does a divergent CVD prove absorption or predict returns?

No. CVD uses already classified observations; TickRule, QuoteClassified and
IntrabarProxy must not be relabeled ExchangeAggressor. Divergence motivates
causally aligned quote/depth investigation, not a proof of passive replenishment
or future returns. Compare like units, methods, classifier versions and admitted
populations; do not treat unknown or missing observations as zero market volume.

<a id="q436-how-do-i-handle-failure-memory-and-concurrent-calls"></a>

### Q45.6. How do I handle failure, memory and concurrent calls?

Validation checks context, Method, UnknownPolicy, shape, first anchor and output
size, then records left to right. Check errors.Is for ErrNilContext,
ErrInvalidOption, ErrShape, ErrAnchor, ErrSide, ErrOverflow, or the context error.
ErrNilInput is reserved; nil slices obey length semantics. No partial result
is published. Cancellation is checked at entry, index 0/every 1024 and before
publication. Independent calls can read immutable shared inputs; outputs are
detached, IsNil is a pure nil check. Time O(n), payload 26*n bytes plus allocator
overhead; size admission does not guarantee physical RAM. See [guide](CVD.md),
[tutorial](TUTORIAL.md#11ai-cvd-foundations-classified-flow-and-completeness),
[examples](../market/cvd/example_test.go) and [standalone audit](../examples/cvd/main.go).

---

<a id="13ag-volumeprofile-faq-exact-grid-and-value-area"></a>

<a id="faq-volumeprofile-faq-exact-grid-and-value-area"></a>

<a id="44-volumeprofile-faq-exact-grid-and-value-area"></a>

## 46. VolumeProfile FAQ: Exact Grid and Value Area

<a id="q441-which-entry-point-should-i-choose"></a>

### Q46.1. Which entry point should I choose?

`Compute` accepts a complete Options value. `Compute70Percent` and `ComputeFullVolume` select 7000 and 10000 BPS respectively without changing grid validation or arithmetic. No implicit default grid exists. Retain the original options and use `opts.BinBounds(index)` for the exact half-open price interval; VAL and VAH are inclusive bin indices, not price ticks.

<a id="q442-why-can-a-wide-grid-succeed"></a>

### Q46.2. Why can a wide grid succeed?

The mathematical exclusive endpoint must fit int64; its positive span may exceed MaxInt64 when the origin is negative. Unsigned ordered coordinates preserve exact distances. A price equal to the upper endpoint is outside the grid even with zero lots. Invalid options precede endpoint overflow; all prices are admitted before checked volume accumulation, so ErrRange precedes a later arithmetic stage. All failures return nil Result.

<a id="q443-why-did-va-choose-the-empty-left-bin"></a>

### Q46.3. Why did VA choose the empty left bin?

POC chooses the lowest index among equal maxima. VA grows contiguously by one available adjacent bin, preferring left on equal lots including zero. The exact target is ceil(total*BPS/10000), calculated without multiplying the full total. At 10000 BPS the process may stop without including empty tails. This is not a quantile, minimal-width optimization or guaranteed platform parity.

<a id="q444-is-no_volume-proof-of-a-quiet-session"></a>

### Q46.4. Is no_volume proof of a quiet session?

No. A nil or empty input, or all zero lots, yields allocated zero bins, Valid=false, ReasonNoVolume and -1 indices. `IsNil` only tests the pointer. Source completeness, execution identity, time cutoff and correction handling are external. Distinguish missing input from certified quiet trading before releasing a report.

<a id="q445-can-i-merge-sessions-or-infer-support"></a>

### Q46.5. Can I merge sessions or infer support?

Pool disjoint comparable executions (or checked bin sums on exactly compatible grids and units), then recompute POC and VA. Never average indices or mix instruments, tick scales or duplicate records. A profile describes past executions; it does not prove future support, resistance or executable resting depth. Freeze the grid and the admitted data before evaluating subsequent observations.

<a id="q446-what-are-the-resource-and-cancellation-guarantees"></a>

### Q46.6. What are the resource and cancellation guarantees?

O(n+B) time, O(B) output storage with B<=65536 and no input copy. Independent calls can share immutable inputs; results are detached. Cancellation is polled every 1024 iterations and before publication. `BinBounds` is O(1) and rejects invalid options or indices. See [guide](VOLUMEPROFILE.md), [examples](../market/volumeprofile/example_test.go) and [standalone audit](../examples/volumeprofile/main.go) for reproducible synthetic scenarios and caller-supplied CSV admission.

---

<a id="13z-sessionlevels-faq-manifests-readiness-and-causality"></a>

<a id="faq-sessionlevels-faq-manifests-readiness-and-causality"></a>

<a id="45-sessionlevels-faq-manifests-readiness-and-causality"></a>

## 47. SessionLevels FAQ: Manifests, Readiness, and Causality

<a id="q451-is-computedaily-a-calendar-aware-version-of-compute"></a>

### Q47.1. Is ComputeDaily a calendar-aware version of Compute?

No. `ComputeDaily` and `ComputeWeekly` use caller-supplied day or week manifests;
`ComputeDefault` accepts any admitted session partition. All three delegate to
`Compute` with `Options{}`. Identical manifests yield identical bits and error
identity through every facade. No wrapper chooses UTC midnight, exchange-local
hours, 390 bars, five trading days, or a holiday schedule. Store the instrument,
venue, adjustment basis and session policy with the input/result.

<a id="q452-why-does-a-manifest-return-errsession-although-my-prices-are-finite"></a>

### Q47.2. Why does a manifest return ErrSession although my prices are finite?

Structure is admitted before prices. Check the partition in observed-index space:

| Symptom | Check |
| --- | --- |
| First range starts after index zero | First Start must equal zero |
| End is equal to or less than Start | Every interval must be nonempty |
| End exceeds available history | Clip the final live/replay cut and set Complete=false when truncated |
| Gap, overlap or uncovered suffix | Adjacent End and Start must match; final End must equal n |
| An earlier interval is incomplete | Only the final interval may be incomplete |
| Nonempty prices without intervals, or empty prices with intervals | Empty history and manifest must agree |

Do not sort, fill or invent candles to satisfy these constraints. Index coverage
is not proof of feed coverage; the caller must resolve missing expected bars,
calendar breaks, holidays, half-days and completion evidence. A zero-trade day
is not a fabricated zero candle or an empty descriptor.

<a id="q453-why-is-my-result-entirely-masked-even-though-the-day-is-complete"></a>

### Q47.3. Why is my result entirely masked even though the day is complete?

The first supplied interval has no preceding completed interval. Its entire
result is `Valid=false` with three positive-zero payloads, regardless of Complete.
Include the whole accepted predecessor when a new day needs ready prior levels;
rebase the manifest to the supplied slice. Do not label a truncated leading
fragment complete or use its developing extrema as the missing predecessor.
Once a complete predecessor exists, an incomplete final interval is fully ready.

<a id="q454-are-nil-empty-zero-and-isnil-interchangeable"></a>

### Q47.4. Are nil, empty, zero and IsNil interchangeable?

No. An active context and any nil H/L/C slice yield `ErrNilInput`, even all nil.
Three non-nil empty slices with no sessions return a non-nil Result with four
non-nil empty slices. A nil sessions list is allowed only for empty prices.
`IsNil()` reports the receiver pointer, not readiness or shape; a non-nil zero-
value Result is not the artifact of a successful empty call. A ready +0 or -0
is a numerical value, not warmup.

<a id="q455-which-error-wins-when-several-input-problems-exist"></a>

### Q47.5. Which error wins when several input problems exist?

With no racing cancellation, the ordering is nil context, already observed
context error, nil prices, unequal lengths, session structure, global non-finite
price, then the first finite invalid candle. `ErrNilInput` and `ErrShape` are
separate categories here. A malformed finite bar earlier in the history does
not win against a later NaN/Inf; masked and incomplete-session prices are checked.
All failures return nil. Use `errors.Is`, not message text. Cancellation racing
validation after entry has no deterministic priority; context checks occur at
entry, phase-local 1024-element checkpoints, before allocation and publication.
See [the validation table](SESSIONLEVELS.md#validation-and-error-precedence).

<a id="q456-why-do-i-get-a-negative-prior-high-or-a-signed-zero"></a>

### Q47.6. Why do I get a negative prior high or a signed zero?

Selection starts from the first observed high and low, never zero. Signed finite
prices are valid when `low <= close <= high`. Strict comparisons retain the
earliest equal extrema, even when +0 and -0 compare equal; the final close is
copied exactly. Donchian's latest-equal tie rule is different. Do not use an
absolute value, epsilon or zero normalization to repair a signed spread. Build
spread candles from synchronized spread observations, not independent leg extrema.

<a id="q457-can-i-use-the-full-current-days-high-as-an-opening-threshold"></a>

### Q47.7. Can I use the full current day's high as an opening threshold?

Not for a causal opening reference. The whole previous completed session is
selected and becomes eligible for the following session. A future price inside
session j cannot change levels published within j on an admitted history with
fixed segmentation. A schedule may be known early, but its future price totals
are not. The algorithm cannot authenticate as-of data delivery. Any malformed
future row rejects the whole batch; this is not a violation of numerical prefix
invariance on valid histories.

<a id="q458-how-should-i-replay-live-cuts-and-corrections"></a>

### Q47.8. How should I replay live cuts and corrections?

Keep stable original observation indices and source revision metadata. For a
right-truncated last interval, clip End to the available length and mark it
incomplete; retain complete earlier intervals. For a correction with unchanged
segmentation and admissible prices, at most the next session's triple changes.
Changed segmentation, completion or feed admission needs explicit recomputation.
Run a new batch with a complete preceding interval when a ready initial
reference is needed. There is no Stream, Snapshot or hidden retained state.
A failed replacement must not invalidate a previously successful artifact in
caller storage. Repeated full-prefix calls are not O(1) continuation.

<a id="q459-how-do-sessionlevels-donchian-vwap-and-atr-compose"></a>

### Q47.9. How do SessionLevels, Donchian, VWAP and ATR compose?

| Need | Correct information set |
| --- | --- |
| Fixed previous completed day/week reference | SessionLevels and that explicit partition |
| Previous P-bar breakout range | Donchian exclude-current |
| Current weighted price benchmark | VWAP explicit anchor and ready positive-weight prefix |
| Volatility scale known before bar i | Separately ready ATR[i-1] with verified availability |

Use independent calls; SessionLevels imports no other lvlath package. Require aligned row IDs, units, masks and as-of availability. A valid
level may be zero; derived differences, widths and normalized ratios can
overflow or divide by zero even though selection itself cannot. A finalized
close crossing is a feature, not a guaranteed same-close fill. See
[composition and correction replay](SESSIONLEVELS.md#composition-and-correction-replay).

<a id="q4510-what-does-the-algorithm-allocate-and-how-do-i-verify-it"></a>

### Q47.10. What does the algorithm allocate, and how do I verify it?

For n bars and s intervals, total time is O(n+s), including all admission scans
and zero initialization. It uses O(n) owning output and O(1) scalar workspace,
not a per-session summary array or rolling ring. Output channels do not alias
one another or caller inputs; copying a Result value copies slice headers only.
Independent calls may share stable inputs. Allocations are not interruptible,
and context polling is not a hard real-time bound.

Run the five [checked examples](../market/sessionlevels/example_test.go), the independent
oracle and regression suite, then the benchmark workloads (fixture generation
excluded):

```sh
go test ./sessionlevels -run '^Example' -count=1 -v
go test -count=1 -covermode=atomic -coverprofile=sessionlevels.cover ./sessionlevels
go tool cover -func=sessionlevels.cover
go test -race ./sessionlevels
go test ./sessionlevels -run '^$' -bench '^BenchmarkCompute$' -benchmem
```

The examples use engineered inputs for opening-risk monitoring, a shortened
week, future-mutation replay, negative spreads and integrity rejection. They
are offline, not audited current market data. Require 92% overall and for each
executable production file; files without instrumented statements are N/A.
No coverage percentage proves temporal provenance or execution correctness.
See [the verification commands](SESSIONLEVELS.md#verification-and-benchmarks)
and [the tutorial's complete example](TUTORIAL.md#11aa-sessionlevels-foundations-previous-completed-session-levels).

---

<a id="13ai-fvg-faq-confirmation-width-and-replay"></a>

<a id="faq-fvg-faq-confirmation-width-and-replay"></a>

<a id="46-fvg-faq-confirmation-width-and-replay"></a>

## 48. FVG FAQ: Confirmation, Width and Replay

<a id="q461-which-facade-should-i-use"></a>

### Q48.1. Which facade should I use?

`Detect(ctx, high, low, Options{MinimumWidth: w})` is canonical.
`DetectDefault` accepts every strict positive-width gap; `DetectWithMinimumWidth`
sets only an absolute price-unit cutoff. `DetectBullish` and `DetectBearish`
return stable directional subsets after complete validation and both-direction
scanning. Use one canonical scan if both subsets are needed. `DetectResult`
adds BarCount and Options without copying the event array. `IsNil` is a
reflect-free pointer check; `Clone` detaches a result for an independent consumer.
Neither a zero-value caller-built Result nor its BarCount proves source completeness.

<a id="q462-why-is-there-no-event-before-the-third-candle-closes"></a>

### Q48.2. Why is there no event before the third candle closes?

First and Middle describe the pattern, not its availability. `ConfirmedAt=i`
requires closed `high[i]` and `low[i]`; do not substitute a provisional bar.
The middle candle is validated but its body, color and volume are not filters.
Bullish uses `[high[i-2],low[i]]` only when `low[i]>high[i-2]`; bearish uses
`[high[i],low[i-2]]` only when `high[i]<low[i-2]`. There can be at most one event
per confirmation index. A touch is not a gap. Caller timestamps and actual
availability still matter; an index does not certify a live feed's finality.

<a id="q463-why-did-a-width-that-displays-as-1-fail-a-minimum-of-1"></a>

### Q48.3. Why did a width that displays as 1 fail a minimum of 1?

If Lower=2^-54 and Upper=1, the exact represented difference is less than one
although binary64 subtraction rounds to one. The implementation uses a
magnitude-ordered FastTwoSum residual on an equality tie, not an epsilon. A
positive rounded infinity is greater than any finite allowed threshold; even
`[-MaxFloat64,MaxFloat64]` is a valid zone at MinimumWidth=MaxFloat64. Original
finite boundaries are preserved; there is no published Width or width-overflow
sentinel. Do not use a rounded display value to reverse the detector decision.
Both signs of zero and finite signed prices are admitted.

<a id="q464-why-do-nil-and-empty-histories-behave-differently"></a>

### Q48.4. Why do nil and empty histories behave differently?

All calls check context/options/shape/nil/global finite/global geometry in
that order (unless a context error is observed during processing). A nil slice
with a nonempty peer returns ErrShape; equal zero lengths with any nil slice
return ErrNilInput. Equal non-nil empty slices succeed. A short history still
validates all prices and geometry. A later NaN outranks an earlier finite
reversed candle. Use errors.Is with ErrNilContext, ErrInvalidOption, ErrShape,
ErrNilInput, ErrNonFinite or ErrBar, and context cancellation/deadline errors.
All failures return nil; success without gaps returns a non-nil empty slice or
non-nil Result with non-nil Gaps. IsNil is not an event-count predicate.

<a id="q465-can-i-keep-only-currently-unfilled-zones-or-infer-trade-execution"></a>

### Q48.5. Can I keep only currently unfilled zones or infer trade execution?

Not in `Detect`: every appearance event remains under valid unchanged-prefix
replay with the same options. Maintain a separate application lifecycle and
observe only bars after ConfirmedAt. A bullish touch is low<=Upper, full
crossing low<=Lower; bearish mirrors high>=Lower and high>=Upper. These are
observed threshold crossings, not guaranteed traded prices. Choose a horizon,
expiry ordering and censoring convention in advance. The complete-window
example censors all incomplete horizons; a time-to-event study preserves an
already observed crossing and censors unresolved events. Retain source coverage
and versions and test predictive hypotheses chronologically, not by dropping
filled or noncrossing records.

<a id="q466-how-do-i-process-multiple-shards-without-false-seams"></a>

### Q48.6. How do I process multiple shards without false seams?

For core [s,e), scan [max(0,s-2),e), rebase all three indices, keep core-owned
confirmations and concatenate by core order. Workers must use the same immutable
admitted history and options. Reject the whole job on any failure; local
validation precedence need not match global precedence. Split real missing
bars rather than deleting them. There is no Stream/Snapshot or calendar inference.
A valid row correction can change its own confirmation and the one two bars
later; revalidate and version the affected history instead of claiming unchanged
prefix parity across revised inputs.

<a id="q467-how-do-i-compare-different-instruments-or-use-an-atr-cutoff"></a>

### Q48.7. How do I compare different instruments or use an ATR cutoff?

Convert ticks using the admitted tick size; convert bps using a finite positive
reference price known before the relevant scan. The exact comparator uses the
supplied binary64 threshold, not the unrounded upstream decimal. A signed spread
needs a separately justified absolute scale. Options contains a single fixed
minimum, not a varying per-bar threshold or ATR policy. Compose prior ready
reference features externally and use an exact comparison if a separately
specified event-dependent width rule is required. Do not infer units or an
impulse, trading or liquidity policy from the package name.

<a id="q468-how-much-memory-is-needed-and-can-i-cancel-or-share-results"></a>

### Q48.8. How much memory is needed, and can I cancel or share results?

Detect validates and scans in O(n) time, O(g+1) owning output and O(1) other
workspace. Directional projections take O(n+g) time and O(g+1) transient memory
for all canonical events; a proper subset is detached, including a zero-match
selection. DetectResult adds constant metadata. Clone is O(g+1) and preserves
nil versus non-nil empty Gaps, including caller-created values; it does not
validate or accept a context. Shallow result copies alias Gaps. Independent calls
can read immutable shared inputs, but concurrent input/result mutation is not
supported. Cancellation is checked at entry, each phase's first record/every
1024 thereafter and before publication; no partial result, no hard latency/OOM
guarantee. See [guide](FVG.md), [tutorial](TUTORIAL.md#11aj-fvg-foundations-causal-events-and-exact-width),
[checked examples](../market/fvg/example_test.go) and [standalone audit](../examples/execution_tape_audit.go).

---

</details>

<a id="doubleturn-faq"></a>

## 49. DoubleTurn FAQ: Confirmation, Crossing and Checkpoints

<a id="q46a1-why-is-a-visually-obvious-mw-not-in-my-result"></a>

### Q49.1. Why is a visually obvious M/W not in my result?

The detector uses completed **closes**, not candle highs/lows or a fitted
shape. Each pivot requires a complete strictly valid window and strict
inequality; equal competing extrema are suppressed. The latest three
consecutive pivot emissions must have the required kinds, separation,
endpoint symmetry and relative depth. The third pivot is available at
`C.KnownAt = C.Index + Right`, and even then only a candidate exists. A
subsequent eligible crossing creates an Event. Missing or too-short history,
failed geometry, replacement, expiry and no crossing can all produce an empty
successful ledger. Use [pivots](PIVOTS.md) for extrema alone; use
[DOUBLETURN.md](DOUBLETURN.md#3-mathematics-and-exact-comparisons) for the exact
candidate rules.

<a id="q46a2-why-is-a-touch-or-an-earlier-crossing-not-counted"></a>

### Q49.2. Why is a touch or an earlier crossing not counted?

For Top the prior close must be at or above B.Value and the current close
strictly below. Bottom reverses the inequalities. A current equality is a
touch, and a close still beyond an already-crossed neckline is not a new
crossing. The old candidate is eligible only when
`1 <= j-C.KnownAt <= MaxWait`. For `[8,10,7,9.9,8,7,6]`, shoulders 1/1,
separation 2..8, tolerance .02, depth .1 and wait 2, geometry is known at 4,
5 touches and 6 crosses at age 2. Wait 1 expires before bar 6. An earlier
crossing, including on the confirmation bar, is ignored until a new strict
post-confirmation crossing. Do not re-label a past bar based on later data.

<a id="q46a3-can-i-skip-an-inconvenient-pivot-or-choose-a-top-only-search"></a>

### Q49.3. Can I skip an inconvenient pivot or choose a Top-only search?

No. Consecutive same-kind emissions remain in the three-slot FIFO. New valid
geometry replaces the previous candidate only after the old candidate has
been checked on that bar; failed geometry leaves the previous candidate
untouched. A break of the old candidate and registration of a new one may
coincide. `DetectTops` and `DetectBottoms` filter the full canonical ledger;
turning the unwanted kind off inside the automaton would change this contract.
No exhaustive search, pending-candidate list or tie-repair mode exists.

<a id="q46a4-why-do-seemingly-equal-percentages-disagree-at-a-boundary"></a>

### Q49.4. Why do seemingly equal percentages disagree at a boundary?

Thresholds and prices are exact represented binary64 values. A decimal
percentage may not be representable exactly; rounded division, rounded
`1-MinDepth` and a universal epsilon change membership. Top depth divides
by the smaller peak; Bottom divides by the neckline. Equality at the true
represented threshold is admitted. Test exact dyadic values such as `.25`
and `.5` with their `math.Nextafter` neighbors. See the independent rational
oracle and [numeric proof](DOUBLETURN.md#33-why-the-numeric-implementation-is-exact).
Only exact positive scaling is mathematically guaranteed to preserve decisions;
lossy rescaling may create ties or move values across thresholds.

<a id="q46a5-what-happens-if-my-feed-is-missing-one-bar"></a>

### Q49.5. What happens if my feed is missing one bar?

Do not drop the bar and shift indices. Use a false mask in batch or
`Push(ignoredPayload, false)` in stream. This consumes one position and
resets both pivot and candidate continuity; even NaN under the mask is ignored.
A true flag with NaN/Inf returns ErrNonFinite; a true nonpositive finite price
returns ErrPrice. A failed Push does not consume a slot. Batch validates all
unmasked prices, including warm-up and suffix observations; global nonfinite
admission precedes a remembered nonpositive price. Empty success returns a
non-nil result/ledger; any batch error, including cancellation, returns nil.
Use `errors.Is`; ErrInput and ErrNilContext are the same sentinel.

<a id="q46a6-how-do-i-restore-without-changing-an-alert-or-emitting-it-twice"></a>

### Q49.6. How do I restore without changing an alert or emitting it twice?

Construct `New` with identical options and restore the complete version-1
State, not only `PivotState.Tail` or the recent three pivots. `PivotState.Next`
is the next observation, not the last processed one. The active age in a
snapshot is `Next-1-Active.C.KnownAt`; age exactly MaxWait is still a valid
stored candidate. The nested tail, PrevValid/PrevClose, Recent and Active must
agree wherever evidence overlaps. Active may be older than Recent; newer
qualifying geometry must have replaced it. Restore checks visible structural
and mathematical consistency but cannot authenticate omitted history or prove
that a historical crossing did not occur. Maintain an authenticated source
identity/revision, grid, options and last committed output cursor outside the
state; commit them with publication or use an idempotent event key. Rejected
Restore leaves the receiver unchanged. Do not edit a checkpoint to correct
history. Replay from a trusted earlier boundary. See [checkpoint details](DOUBLETURN.md#7-checkpoint-and-replay).

<a id="q46a7-is-a-detected-pattern-a-trading-instruction-or-execution-price"></a>

### Q49.7. Is a detected pattern a trading instruction or execution price?

No. `BreakClose` is the observed finalized close; no fill, cost, delay,
profitability or next-return probability is inferred. Join the sparse event at
BreakAt and actual source availability; other features must be admitted and
available at that same decision. A forecast-quality report compares frozen
models on matched matured targets with and without the feature, reports
eligible rows and events separately, and excludes incomplete target horizons
under an explicit policy. Realized PnL, marked equity and matched return
ratios require a separate execution/accounting ledger.

<a id="q46a8-what-are-the-performance-and-validation-limits"></a>

### Q49.8. What are the performance and validation limits?

Batch O(n+e) includes complete validation and e emitted events; workspace is
O(min(W,n)) with W=Left+Right+1. The outer machine and exact numeric predicate
use fixed scratch/state; Push is amortized O(1), worst-case O(W) in nested
queue work. Initial or later capacity growth may allocate; snapshots and
restoration copy/rebuild the tail. No buffer depends on MaxWait. A stream
has one owner and cannot be copied by value or used concurrently. Run the
external oracle, race tests, fresh statement-coverage gate and real benchmark
workloads on the selected toolchain; do not infer 100% coverage, hard latency
or zero allocation on every call. For runnable diagnostics use the
[five package examples](../market/doubleturn/example_test.go),
[standalone surveillance](../examples/market_structure_surveillance.go),
[Tutorial](TUTORIAL.md#doubleturn-foundations) and [guide](DOUBLETURN.md).

---

<a id="candleshape-faq"></a>

## 50. CandleShape FAQ: Exact Ratios, Masks and Causal Features

<a id="q46b1-when-should-i-use-candleshape-instead-of-atr-pivots-or-doubleturn"></a>

### Q50.1. When should I use CandleShape instead of ATR, Pivots or DoubleTurn?

Use [`candleshape`](CANDLESHAPE.md) for the three relative lengths and
Open/Close direction of one completed bar. ATR measures gap-aware range
using a preceding close; Pivots confirms strict extrema across a window;
DoubleTurn requires consecutive confirmed pivots and a later strict
neckline crossing. CandleShape does not need a preceding or succeeding
observation and does not confirm a reversal. OHLC cannot reconstruct
aggressor side, price-level execution volume or order-book liquidity.

<a id="q46b2-why-do-my-three-printed-proportions-not-sum-to-exactly-one"></a>

### Q50.2. Why do my three printed proportions not sum to exactly one?

The exact rational fractions sum to one; each returned field is independently
rounded to nearest binary64, ties to even. Summing them adds rounding.
Do not normalize the output or replace Lower with `1-Body-Upper`.
That can erase a small, representable shadow. The contract is correct rounding
of each ratio, not a floating-point partition constrained to exact unity.
See [the proof](CANDLESHAPE.md#31-geometry-and-independent-rounding).

<a id="q46b3-does-zero-body-imply-a-doji-what-about-a-zero-range-candle"></a>

### Q50.3. Does zero body imply a doji? What about a zero-range candle?

No. For O=0, C=SmallestNonzeroFloat64, H=MaxFloat64, L=-MaxFloat64, Body
rounds to +0 yet Direction is +1. A positive-range bar with equal Open and
Close is measurable and has DirectionUnchanged. If all four prices are equal,
Valid is true and Defined is false. A masked row has both flags false. Use
both flags when admitting a shape; use Direction when deciding exact price
equality. Never use `Body==0` as a missing-data or direction test.

<a id="q46b4-why-not-compute-high-low-directly-or-divide-prices-by-high-first"></a>

### Q50.4. Why not compute `High-Low` directly, or divide prices by High first?

The former may overflow even though every final fraction is finite; the
latter may lose a two-unit body at a price near 10^16. The fast path certifies
all four differences as exactly representable, not merely finite. Otherwise
bounded 33-word integer magnitudes represent the exact differences and round
the final ratio directly, including subnormals. No ErrOverflow for a valid
finite bar, no epsilon clamp and no rounded-normal-then-subnormal shortcut.
The guarantee concerns represented inputs: a tick already lost when decoding
or converting a price cannot be reconstructed by this package.

<a id="q46b5-why-does-a-masked-nan-not-cause-an-error-while-an-empty-mask-can"></a>

### Q50.5. Why does a masked NaN not cause an error, while an empty mask can?

A non-nil mask is a structural contract: its length must equal the original
number of slots even if all entries are false. A nil mask means all present.
Once admitted, false prevents reading the row's payload, including NaN, Inf
or inverted bounds. Batch precedence is nil context (`ErrInput`), context
error, mask shape, then column dimensions/output bound (`ErrShape`), then
ascending scan. Within each present row nonfinite (`ErrValue`) precedes
finite invalid geometry (`ErrOHLC`). A prior row's geometry error is not
replaced by a later row's nonfinite error. Poll cancellation before positive
multiples of 256 and before publication, including empty/all-masked calls.
Use `errors.Is`; a failed batch returns nil, never a partially filled result.
A correctly admitted empty batch succeeds with a non-nil empty slice.

<a id="q46b6-which-facade-and-result-helpers-should-i-use"></a>

### Q50.6. Which facade and result helpers should I use?

Use `Describe` for a `Bar`, `DescribeOHLC` for four scalar values, `Series`
for row batches, and `SeriesOHLC` for equal-length columns. `Analyze` and
`AnalyzeOHLC` wrap the same computed slice into `*Result`; no second geometry
kernel or extra row copy. `IsNil` is a pure pointer check, including typed nil
behind the structural `core.Nilable` interface. `Len` is zero on nil and
counts every slot otherwise. `At` returns `ErrNilResult` before `ErrIndex`,
and returns a value copy of a valid index even if missing or flat. `Clone`
returns nil on nil receiver, otherwise a detached copy preserving nil/empty
and current bits. Neither helper validates caller edits. A shallow Result
copy aliases Shapes; use Clone for independent mutation. Do not mutate
borrowed inputs or a result concurrently with reads/cloning.

<a id="q46b7-can-i-compare-spot-usd-m-inverse-quotes-and-negative-spreads"></a>

### Q50.7. Can I compare spot, USD-M, inverse quotes and negative spreads?

Yes, within the represented geometry: each bar must use one price unit and
finite ordered endpoints. Positive affine transformations preserve the exact
ratios and direction when the transformed endpoints are represented exactly.
A reciprocal or other nonlinear transformation generally changes them. USD-M
linear contract settlement and inverse contract payoff are separate concepts;
these ratios are not normalized monetary returns, leverage or PnL. Negative
prices are allowed here but not in every downstream package: DoubleTurn
requires positive closes. Check each consumer's admission independently.

<a id="q46b8-how-do-i-screen-hammers-or-pin-bars-without-look-ahead"></a>

### Q50.8. How do I screen hammers or pin-bars without look-ahead?

After checking the scalar/batch error, test a measured shape with a caller
policy such as `s.Valid && s.Defined && s.Lower >= .60 && s.Body <= .25`.
The comparisons are against published rounded ratios. This is a geometry
candidate, not proof of a trend, reversal, institutional activity or order.
If the rule also uses a prior trend, pivot KnownAt, doubleturn BreakAt or a
next-bar confirmation, record the latest actual availability of every input.
Do not backdate the combined decision. Register threshold bits and rule
version before evaluation; exact-rational threshold decisions are a different
contract from comparing the published fields.

<a id="q46b9-how-do-i-use-the-result-with-dtw-and-how-should-i-report-accuracy"></a>

### Q50.9. How do I use the result with DTW, and how should I report accuracy?

Select an explicit feature schema and cost. For `dtw.Align`, prepare a scalar
channel; for `dtw.AlignMatrix`, pack complete admitted rows in a matrix. The
DTW API does not accept a `[]Shape` or its validity mask. Do not concatenate
noncontiguous valid rows as if adjacent, or use zero for missing/undefined.
Freeze the reference bank, training cutoff, window, cost, scaling and label
horizon. The filter may abstain on some queries; report eligible counts,
coverage and matured labels for each arm and compare MAE on identical paired
outcome IDs. A pure gate cannot change predictions on the intersection.
A different cohort's average error is not paired improvement; no paired
cases means NA. See the [Tutorial](TUTORIAL.md#candleshape-foundations) and
[research protocol](CANDLESHAPE.md#62-preregistered-comparison-dtw-with-and-without-morphology).

<a id="q46b10-do-i-need-a-snapshot-overlap-or-previous-close-for-replay"></a>

### Q50.10. Do I need a snapshot, overlap or previous close for replay?

No. Each admitted shape depends only on its own row; concatenation of
successful chunks matches the full successful batch bit-for-bit. Preserve
mask alignment and global offsets in chunk diagnostics. Corrections require
new source/result revisions and only changed morphology rows need recalculation;
windows, pivots, breakouts and later labels may have broader replay boundaries.
Record profile/rule ID, source hash/revision, computation version, grid and
next index. A hash or numerical prefix invariant does not prove source
authenticity or historical availability. No Stream or Snapshot API exists.

<a id="q46b11-what-should-i-benchmark-and-test-before-release"></a>

### Q50.11. What should I benchmark and test before release?

Separate ordinary exact-difference prices, finite inexact differences and
opposite extrema; include masked and column batches. Successful scalar
work has no heap buffers; slice batches allocate the detached output,
Analyze adds a constant-size header, and Clone copies the current rows.
For n original slots the batch is O(n) time/output and O(1) auxiliary;
scalar work is O(1) for binary64, with a larger exact-path constant.
The conservative column bound math.MaxInt/32 is not an available-memory
budget or an OOM guarantee. Test independently against math/big.Rat, including
midpoints, signed zeros, large nearby prices, extreme ranges, cancellation,
column parity, nilability and ownership. Measure statement coverage per file
and total (>=92%; N/A for noninstrumented files), race, vet, lint and allocations
on the selected toolchain. Run the six [examples](../market/candleshape/example_test.go)
and `go run ./examples/verify.go -only structure -repeat`; see
[full verification commands](CANDLESHAPE.md#8-complexity-allocations-and-verification).

---

<a id="13aa-drawdown-faq-exact-witness-and-nav-boundaries"></a>

<a id="faq-drawdown-faq-exact-witness-and-nav-boundaries"></a>

<a id="47-drawdown-faq-exact-witness-and-nav-boundaries"></a>

## 51. Drawdown FAQ: Exact Witness and NAV Boundaries

<a id="q471-can-i-pass-account-balances-or-price-candles-directly"></a>

### Q51.1. Can I pass account balances or price candles directly?

Pass a finite nonnegative chronological equity history with a strictly positive
first mark. Raw balances describe balance drawdown, not necessarily investment
performance. If subscriptions, redemptions or transfers occur, prepare a
cashflow-adjusted NAV externally. SessionLevels, VWAP, Donchian and ATR measure
price features; they cannot replace a marked equity ledger. The package neither
uses OHLC intrabar extrema nor reconstructs returns or positions.

<a id="q472-why-does-a-displayed-tie-choose-the-later-trough"></a>

### Q51.2. Why does a displayed tie choose the later trough?

The exact ratio determines the witness. For `[1, 0x1p-55, 2, 0x1p-55, 2]`,
indices 1 and 3 both round to depth 1, but the latter has the smaller exact
residual equity ratio. The result is peak 2, trough 3, recovery 4. Only an exact
rational tie keeps the first trough. The peak is the earliest occurrence of its
running maximum, even across previously recovered losses. Use the witness
indices, not `argmax(Depth)` or a tolerance. Test true total loss using the
original admitted equity at TroughIndex, not Maximum==1.

<a id="q473-is-zero-valid-and-what-does--1-recovery-mean"></a>

### Q51.3. Is zero valid, and what does -1 recovery mean?

| Observed situation | Interpretation |
| --- | --- |
| Initial zero (either sign) or finite negative equity | `ErrEquity`; no result |
| Later zero | Valid depth 1; a recovery can still be observed later |
| Nondecreasing history | Maximum +0; witness 0/0/0 |
| Positive drawdown, recovery absent | `RecoveryIndex == -1`, successful censored episode |
| Positive drawdown, recovery observed | First subsequent index at or above the selected peak |

Subtract recovery and peak indices only after checking that a positive episode
recovered. Indices count observation intervals, not calendar time. Map them to
admitted timestamps externally.

<a id="q474-which-facade-should-a-risk-dashboard-use"></a>

### Q51.4. Which facade should a risk dashboard use?

`Compute` provides the complete profile and evidence. `ComputeMaximum` projects
historical MDD; `ComputeCurrentDepth` projects the final sampled loss. Both
wrappers delegate to the full batch and retain its O(n) transient allocation.
For both scalars in one report, run `Compute` once. On error the scalar wrappers
return +0 with the original error, not a valid zero observation. A limit applied
to a rounded depth is a rounded threshold policy, not exact-rational certification.
No risk thresholds or automatic resets exist in the package.

<a id="q475-can-i-compute-the-final-result-once-for-every-earlier-decision"></a>

### Q51.5. Can I compute the final result once for every earlier decision?

No. Earlier `Depth` cells are invariant under history extension, but a final
maximum witness or its recovery may require later observations. For an as-of
review supply only the admitted prefix. A rolling prefix origin changes the
historical peak unless the caller intentionally defines a new history. Repeated
calls over all increasing prefixes cost O(n^2) total work. No Stream/Snapshot
or calendar-based rolling mode is supplied.

<a id="q476-why-did-compute-fail-even-after-a-complete-recovery"></a>

### Q51.6. Why did Compute fail even after a complete recovery?

Every observation is validated in increasing index order. Context precedes
empty-history admission; within a row NaN/Inf precedes sign. For example,
`[1,-1,NaN]` gives `ErrEquity`, not `ErrNonFinite`. A late invalid observation
rejects the entire batch, including any earlier recovered episode. Check
`errors.Is`, never diagnostic strings. Cancellation is polled by phase and before
publication; errors return nil Result. `IsNil` is a pointer test, not evidence of
field integrity or successful source admission.

<a id="q477-how-do-i-verify-a-precision-sensitive-change"></a>

### Q51.7. How do I verify a precision-sensitive change?

Run the independent rational oracle and adversarial binary64 fixtures, all five
examples, external-package tests, race checks, coverage and benchmarks. The
[guide](DRAWDOWN.md#verification-and-benchmarks) lists the relevant commands and
workload regimes. Statement coverage is not a mathematical proof; the exact
nearest-even contract requires bit equality, not a universal epsilon. Never
change the witness law to obtain a desired coverage number.

---

<a id="13ab-sharpe-faq-undefined-scores-and-scaling"></a>

<a id="faq-sharpe-faq-undefined-scores-and-scaling"></a>

<a id="48-sharpe-faq-undefined-scores-and-scaling"></a>

## 52. Sharpe FAQ: Undefined Scores and Scaling

<a id="q481-why-is-constant-positive-excess-not-an-infinite-sharpe"></a>

### Q52.1. Why is constant positive excess not an infinite Sharpe?

Standard deviation is exactly zero, so the ratio is undefined. `Compute` returns
`Result` with `Valid=false`, `AnnualizedValid=false`, canonical +0 payloads and
`ReasonZeroVariance`; error is nil. The same holds for constant negative or zero
excess. A constant series may be a cash control or a stale valuation, but this
status alone does not establish the cause. Exclude the row from numeric ranking.

<a id="q482-why-do-fewer-than-two-observations-still-have-validation-errors"></a>

### Q52.2. Why do fewer than two observations still have validation errors?

Context, options and shape are checked first. Every pair is checked for finite
values even at n=1. Equal-length nil/empty slices are admitted; one nil slice
with a nonempty counterpart is `ErrShape`, not `ErrNilInput` or implied funding.
An admitted n<2 returns `ReasonInsufficient` without error. Use `errors.Is`.

<a id="q483-which-estimator-and-annualization-wrapper-should-i-use"></a>

### Q52.3. Which estimator and annualization wrapper should I use?

| Call | Policy |
| --- | --- |
| `ComputeDefault(ctx,r,rf)` | Population, K=0. |
| `ComputePopulation(ctx,r,rf,K)` | Population divisor n, explicit K. |
| `ComputeSample(ctx,r,rf,K)` | Sample divisor n-1, explicit K. |
| `Compute(ctx,r,rf,opts)` | Caller-provided policy. |

Every wrapper returns the complete result. K is finite and nonnegative, and
positive fractional values are legal. Zero disables scaling; no default 252,
365 or 12. Preserve `AnnualizationIIDScaling` (`iid_scaling_assumed`) in external
metadata when K>0. This is not a correction for autocorrelation or an unbiased
Sharpe estimator; inspect the observation and model assumptions separately.

<a id="q484-why-not-precompute-excess-and-call-a-generic-sd-function"></a>

### Q52.4. Why not precompute excess and call a generic SD function?

An exact excess can exceed MaxFloat64, yet the ratio is finite. A large mean
can also hide a small spread if excess or moments are rounded before division.
Sharpe preserves exact binary64 operands and centered moments in a bounded
integer scale. Only required outputs exceeding MaxFloat64 trigger ErrOverflow;
strict range is checked even if a normal float rounding would yield MaxFloat64.

<a id="q485-can-value-be-zero-while-annualization-is-nonzero"></a>

### Q52.5. Can Value be zero while annualization is nonzero?

Yes. `Valid=true` and `Value=0` may mean exact zero mean or a rounded-to-zero
nonzero ratio. The annualized magnitude is rounded from the unrounded ratio
multiplied by sqrt(K); it can remain representable. Do not recalculate it as
`Value*math.Sqrt(K)`. With K=0 its field is +0 and flag false. If requested
annualization overflows, the entire call returns nil and ErrOverflow.

<a id="q486-does-sharpe-accept-sofrfed-funds-percentage-quotes-directly"></a>

### Q52.6. Does Sharpe accept SOFR/Fed Funds percentage quotes directly?

No. Convert to matched per-period funding fractions outside the package using
the actual interval and product convention. A simple ACT/360 proxy is not a
compounded overnight index. Historical monthly averages are retrospective;
never assume they were known at the beginning of each month. Use consistent
net/gross return, fee, currency, source and sampling policy across mandates.

<a id="q487-is-sharpe-a-substitute-for-drawdown-calmar-or-dependence-tests"></a>

### Q52.7. Is Sharpe a substitute for drawdown, Calmar or dependence tests?

No. Drawdown uses admitted NAV and captures path-dependent loss. Calmar uses
annualized return, not annualized Sharpe, over maximum drawdown. ACF/PACF can
diagnose dependence but do not establish an IID result. A high Sharpe can
coexist with unacceptable drawdown, tail risk or stale prices. Keep allocation,
source provenance, thresholds and statistical uncertainty external.

<a id="q488-can-i-recover-a-calculation-from-a-stream-or-snapshot"></a>

### Q52.8. Can I recover a calculation from a stream or snapshot?

No. Sharpe is batch-only with one paired scan, bounded exact workspace and no
retained input. Independent calls may run concurrently on stable slices; caller
mutation during computation is unsupported. Cancellation polls at most 1024
observations apart and before publication. Any error returns nil; IsNil checks
pointer presence, not validity. Use explicit as-of windows and recompute revised
history. See [SHARPE.md](SHARPE.md) and [the examples](../evaluation/sharpe/example_test.go).

---

<a id="13ac-sortino-faq-full-count-downside-and-reporting"></a>

<a id="faq-sortino-faq-full-count-downside-and-reporting"></a>

<a id="49-sortino-faq-full-count-downside-and-reporting"></a>

## 53. Sortino FAQ: Full-Count Downside and Reporting

<a id="q491-why-divide-by-all-periods-not-by-the-number-of-losses"></a>

### Q53.1. Why divide by all periods, not by the number of losses?

Both the arithmetic mean and downside RMS estimate moments of the full
sample. `min(e,0)` is zero for nonnegative excess, but its observation remains
in the divisor. For `[-1,0,0,3]`, full-count downside is 0.5 and Sortino is 1;
loss-only RMS is 1 and would produce the wrong 0.5. Centering losses or using
n-1 substitutes a different estimator. A negative-only constant has valid
Sortino -1, unlike Sharpe with constant excess.

<a id="q492-why-is-an-all-profitable-window-not-ranked-at-infinity"></a>

### Q53.2. Why is an all-profitable window not ranked at infinity?

Check `err` first, then `Valid`. A nonempty sample with all exact excess >=0
returns `ReasonZeroDownside` (`zero_downside`), +0 payloads and false flags.
The observed sample contains no downside evidence; it is not proof of a
risk-free strategy. Empty history is `ReasonInsufficient` (`insufficient`).
A valid zero with positive lower moment is different from both statuses.
Exclude unavailable scores from numeric ranking and preserve the reason.

<a id="q493-why-does-a-single-negative-observation-have-validtrue"></a>

### Q53.3. Why does a single negative observation have Valid=true?

For `e=-c`, c>0, the numerator is -c and the downside is c, so S=-1.
Any repeated negative constant has the same exact score. The lower bound of
per-period S is -1 without clipping; there is no universal upper bound.
A release rule requiring twelve months or another observation count belongs
in the application. `Count` is the full number of admitted pairs.

<a id="q494-can-i-pass-a-scalar-mar-or-a-missing-target-slice"></a>

### Q53.4. Can I pass a scalar MAR or a missing target slice?

Supply an explicit matched vector even when MAR is constant or zero; the
package does not infer a target. `ComputeDefault` only sets K=0, not the MAR.
`ComputeWithAnnualization` assembles the caller's K and delegates to `Compute`.
Nil and empty slices are equivalent when both lengths are zero. A nil slice
with a nonempty counterpart matches both `ErrShape` and `ErrNilInput` through
`errors.Is`; unequal non-nil lengths match `ErrShape` only. Context and K
admission precede shape; all finite pairs are checked before analytical status.

<a id="q495-why-not-compute-excess-mean-and-downside-separately-in-float64"></a>

### Q53.5. Why not compute excess, mean and downside separately in float64?

An exact `return-target` can exceed MaxFloat64 although the final ratio is
finite. Squaring a tiny shortfall can underflow to zero; large opposing
excesses can cancel while small residuals disappear. Sortino uses exact
integer dyadic moments, one full-count rational squared ratio and exact
nearest-even rounding. Supply original operands, not a rounded excess vector.
Strict output range applies to the exact magnitude, not an intermediate or
rounded value. Both requested outputs must succeed or the result is nil.

<a id="q496-why-is-annualized-nonzero-when-value-is-zero"></a>

### Q53.6. Why is Annualized nonzero when Value is zero?

If K>0, the annualized output is rounded independently from the unrounded
ratio. A nonzero exact per-period score may round to +0 while scaling by
sqrt(K) restores a representable nonzero score. K=0 (including negative zero)
disables scaling, and positive fractional K is accepted. A valid base zero
is not `zero_downside`. Negative/nonfinite K is `ErrInvalidOption`, including
on empty data. Preserve `AnnualizationIIDScaling` with K in reports; this
convention does not estimate the downside of compounded annual returns or
correct autocorrelation. If the annualized magnitude overflows, the entire
call returns nil and `ErrOverflow`.

<a id="q497-how-do-i-use-prices-cpi-or-interest-rate-quotes"></a>

### Q53.7. How do I use prices, CPI or interest-rate quotes?

Prepare aligned simple fractions for identical completed intervals. For prices,
`series.SimpleReturns` returns length-aligned Values and Valid; exclude the
first invalid cell and keep period IDs. Do not invent returns across missing
slots. CPI levels must be converted to adjacent percentage changes as fractions;
realized CPI targets published later are retrospective, not available at period
start. Annual funding quotes require an explicit day-count or compounding rule.
Return minus inflation is arithmetic excess, not exact geometric real return.

<a id="q498-can-i-infer-a-position-limit-or-annual-tail-probability"></a>

### Q53.8. Can I infer a position limit or annual tail probability?

No. Sortino is a sample ratio, not VaR, expected shortfall, maximum drawdown,
liquidity stress, significance or a proof of profitability. Sharpe, drawdown and
dependence diagnostics answer different questions. A strategy with rare losses
may look strong before the next shock. Keep collateral, leverage, tail stress,
costs and release policy outside the kernel. Compare only matching horizons,
units and economically comparable MAR policies.

<a id="q499-can-i-resume-or-merge-a-result"></a>

### Q53.9. Can I resume or merge a Result?

No. This is a batch-only summary, not sufficient statistics for continuation.
There is no Stream, Snapshot, merge or calendar mode. Recompute after source
corrections from the admitted paired history. Independent calls are safe on
stable input; input slices are neither mutated nor retained. The detached
scalar Result is caller-owned. `IsNil` only checks pointer presence, not Valid.

See [SORTINO.md](SORTINO.md), [five checked examples](../evaluation/sortino/example_test.go)
and [the standalone report](../examples/sortino/main.go).

---

<a id="13ad-profit-factor-faq-exact-money-and-undefined-states"></a>

<a id="faq-profit-factor-faq-exact-money-and-undefined-states"></a>

<a id="50-profit-factor-faq-exact-money-and-undefined-states"></a>

## 54. Profit Factor FAQ: Exact Money and Undefined States

<a id="q501-what-does-gross-mean-when-inputs-are-net-of-fees"></a>

### Q54.1. What does gross mean when inputs are net of fees?

GrossProfitUnits sums strictly positive net closed-cycle outcomes and
GrossLossUnits sums absolute negative outcomes. They do not exclude fees.
The caller's ledger groups fills, settles fees/funding, converts to a common
currency and fixed unit, and excludes open positions before Compute.

<a id="q502-why-not-return-infinity-if-no-trade-lost-money"></a>

### Q54.2. Why not return infinity if no trade lost money?

The denominator is zero, so the ratio is undefined. Empty returns `no_trades`;
nonempty without losses (including all flat) returns `no_losses`. Both are
non-nil successful reports with Valid=false and Value=+0. A loss-only report
has Valid=true and Value=+0. Check errors, then Valid and Reason before ranking.

<a id="q503-why-use-long-integers-and-exact-rational-division"></a>

### Q54.3. Why use long integers and exact rational division?

MinInt64 cannot be negated in int64; widening before subtraction preserves its
magnitude. Totals can exceed uint64 even for short journals. Separate floating
conversion of the totals may cause double rounding. Compute uses exact integers
and one nearest-even rational conversion; decimal sums preserve the audit evidence.

<a id="q504-does-pf1-prove-a-zero-net-balance"></a>

### Q54.4. Does PF=1 prove a zero net balance?

No. Three MaxInt64 wins and three MinInt64 losses produce a ratio rounded to
1 but exact net PnL=-3. Parse the canonical strings and compare P with L, or
compare exact cross-products for rational policy thresholds. Value is not money.

<a id="q505-can-i-average-weekly-or-strategy-pfs"></a>

### Q54.5. Can I average weekly or strategy PFs?

No. Pool disjoint comparable raw closed cycles, or aggregate exact profit/loss
integers before dividing. A loss-free cohort still contributes its profit to
the pooled numerator. Same-sign subdivision preserves sums and ratio but changes
counts; mixed-sign splitting can change PF. Avoid overlapping or unlike units.

<a id="q506-is-valid-a-signal-to-approve-a-strategy"></a>

### Q54.6. Is Valid a signal to approve a strategy?

No. Valid means positive gross loss; it makes no sample-size, completeness,
uncertainty or release claim. Preserve external window/revision metadata and
minimum-count policy. Use drawdown on NAV and Sharpe/Sortino on matched returns
for separate risk questions. Profit Factor is retrospective, not a forecast.

<a id="q507-what-happens-on-cancellation-or-invalid-context"></a>

### Q54.7. What happens on cancellation or invalid context?

A nil interface returns ErrNilContext. A usable canceled context returns its
error; polls occur every 1024 observations including index zero and immediately
before publication. All failures return nil, no partial report. ErrOverflow is
a defensive exact range guard unreachable for an addressable int64 slice.
Use errors.Is. IsNil checks pointer presence only. No stream/snapshot or input
retention; independent calls on read-only slices may run concurrently.

See [PROFITFACTOR.md](PROFITFACTOR.md), [five checked examples](../evaluation/profitfactor/example_test.go)
and [standalone review](../examples/profitfactor/main.go).


---

<a id="pairedloss-faq"></a>

## 55. PairedLoss FAQ: Matched Cohorts, Exact Gain and Checkpoints

<a id="q19b1-why-do-both-maes-have-to-use-the-intersection"></a>

### Q55.1. Why do both MAEs have to use the intersection?

Separate available subsets can make a worse model appear better merely because it skipped difficult observations. Admit each available component as finite even if another component is missing. Count all scheduled slots and each flag independently, but include a loss only when all three flags are true. A nil mask means all available; a non-nil empty mask is a shape error for nonempty input.

<a id="q19b2-why-does-gain-disagree-with-basemae-minus-modelmae"></a>

### Q55.2. Why does Gain disagree with BaseMAE minus ModelMAE?

For `[0,0]`, candidate `[2^54,1]`, baseline `[2^54,2]`, both rounded MAEs equal 2^53 while Gain is +0.5. The exact sums are subtracted before division and publication. Even mean(RowDelta) may differ because every row delta is already rounded. Do not overwrite Gain with either derived float operation or retroactively change v10 publications.

<a id="q19b3-my-coverage-is-zero-is-the-evaluation-invalid"></a>

### Q55.3. My coverage is zero. Is the evaluation invalid?

If ActualCount is positive but PairedCount is zero, CoverageDefined is true, Coverage is +0, and LossDefined is false. If no actual is available, both definition flags are false. Empty success still has non-nil empty traces. Check error then flags; `Result.IsNil` is pointer presence, not eligibility or integrity. A caller's minimum coverage or sample policy is separate from the package.

<a id="q19b4-why-does-score-fail-while-summarize-succeeds"></a>

### Q55.4. Why does Score fail while Summarize succeeds?

Score publishes each paired delta before final metrics; an individual exact delta may round to infinity even if the mean is finite. Summarize never rounds RowDelta. `Add` and `AddRows` never publish losses at all. An exact 2*MaxFloat64 loss is legal in the state; Summary may fail until additional observations make its mean finite. Choose the required output boundary before scanning rather than silently dropping the trace after an error.

<a id="q19b5-which-api-should-i-use-for-zero-return-baselines-or-huge-datasets"></a>

### Q55.5. Which API should I use for zero-return baselines or huge datasets?

`ScoreZeroBaseline` explicitly supplies +0 and true for every baseline slot without allocating a baseline column. Use Score for a missing or nonzero comparator. For scalar-only reports choose Summarize or SummarizeRows, which have fixed numeric workspace. For continued ingestion use zero-ready Accumulator and `AddRows` with a bounded caller-owned chunk. All use the same exact kernel; no options change the estimator.

<a id="q19b6-can-i-average-fold-reports-or-retry-only-the-suffix-of-a-failed-chunk"></a>

### Q55.6. Can I average fold reports or retry only the suffix of a failed chunk?

No. Merge exact independent states for disjoint comparable folds; this weights losses by paired count without intermediate rounding. Avoid overlapping decision IDs or mixed target units/horizons. AddRows checks context, validates rows in order and commits only after its final poll. After rejection retry the full chunk, with the same committed external cursor. Merge and UnmarshalBinary errors also preserve state. One mutable owner per accumulator; error atomicity is not concurrency safety.

<a id="q19b7-can-a-valid-pll1-checkpoint-still-be-tampered-with"></a>

### Q55.7. Can a valid PLL1 checkpoint still be tampered with?

Yes. PLL1 checks size, magic, counts, padding and exact upper bounds, not authenticity. Store its independent 586-byte frame with authenticated source revision, fold identity, horizon, units and cursor. Never reconstruct sums from published MAE. Replaying corrected history requires the source records, not editing a checkpoint.

<a id="q19b8-how-do-i-combine-paired-losses-with-bootstrap-or-cusum"></a>

### Q55.8. How do I combine paired losses with bootstrap or CUSUM?

Preserve original RowDelta/Paired positions and fold boundaries. Admit blocks only inside contiguous eligible runs; never concatenate across a missing slot. Fix the sampling policy and block length before evaluation. Bootstrap yields indices, not an interval automatically; a mean interval is not confidence in a single prediction. CUSUM uses a separately frozen earlier calibration and a chosen loss or delta grid; an alarm does not prove causation. Forecast accuracy and execution PnL are separate artifacts.

<a id="q19b9-how-do-i-test-the-numerical-contract"></a>

### Q55.9. How do I test the numerical contract?

Classify sentinel errors via `errors.Is`. Compare exact bits and PLL1 bytes with independent rational/integer references; include extreme finite inputs, subnormal ties, all mask combinations, full counters and late rollback. Poll context deterministically, not with flaky timeouts. Verify all instrumented files and run the package examples plus [standalone forecast audit](../examples/forecast_quality_monitor.go). See [the full guide](PAIREDLOSS.md) and [tutorial](TUTORIAL.md#pairedloss-foundations).

---

<a id="walkforward-faq"></a>

## 56. WalkForward FAQ: Decision Evidence, Purge and Mature Targets

### Q56.1. Is chronological slicing enough for training and calibration?

No. For an issued row in its period, require both the predeclared exclusive
`HorizonEnd <= periodEnd` and a final ready `LabelAt <= periodEnd`, in addition
to mandatory features available by Issue. `Issue < periodEnd` alone permits
crossing risk; a label-only rule preferentially admits fast outcomes. This
also applies to calibration, not only training. Use the explicit
[WalkForward contract](WALKFORWARD.md) before fitting or scoring.

### Q56.2. Can an early stop make a boundary-crossing row eligible?

No. With Train `[0,10)`, `Issue=2`, `HorizonEnd=11`, `LabelAt=5` and timely
features, the result is `Train/Overlap`, CanIssue true and CanScore false.
Changing the risk horizon after the outcome is selection bias. At an exact
cutoff, both `HorizonEnd == 10` and `LabelAt == 10` are allowed. A subsequent
embargo never extends that cutoff. If ordering within a physical timestamp
is uncertain, assign distinct logical ticks or choose a stricter caller cutoff.

### Q56.3. Should I use CanScore when deciding whether to issue a prediction?

Never. It can expose information about label maturity or future outcomes.
Project only `Role` and `CanIssue` at issuance. Run `Split` on an issue-only
snapshot (unavailable labels false/zero); store the prediction and its model
identity; attach finalized target metadata later in a separate snapshot.
Even if `Reason=Overlap` is precomputable, keep the complete diagnostic
artifact out of the prediction interface. A separate issuance policy can
restrict decisions near cutoffs only if fixed independently of outcomes.

### Q56.4. How do I handle equal timestamps, missing samples and clock limits?

Rows must strictly increase in `(Issue, Key)`; zero keys and the largest
uint64 key are legal. All equal-Issue rows share a role, not necessarily
admission. Use one signed int64 clock, preserve missing scheduled slots and
verify availability provenance outside the kernel. A false readiness flag
requires its timestamp to be exactly zero; a true flag may have real time
zero. Do not compute a new endpoint by unchecked addition at MaxInt64.
Index shifts are equivalent to time only under the proved regular-grid
assumptions. The [regular-bar derivation](WALKFORWARD.md#7-regular-bar-bridge-and-irregular-arrival-counterexample)
shows an equal-index counterexample after missing bars.

### Q56.5. When do I use ASOF, WalkForward or PairedLoss?

[ASOF](ASOF.md) chooses the event version actually available at a decision;
[WalkForward](WALKFORWARD.md) assigns roles and independently gates maximum
risk and final target availability; [PairedLoss](PAIREDLOSS.md) compares
aligned forecasts on their common eligible targets. None establishes the
other package's provenance, missing-value policy or model identity. Keep
independent forecast validity, the original calendar, gap boundaries and
scheduled denominator. PairedLoss Coverage counts pairs divided by admitted
actuals; also report scheduled/issued/matured/paired counts. No automatic
join or hidden resampling occurs.

### Q56.6. Can I use an expanding or rolling schedule without a new API?

Yes. Register each Window with explicit period endpoints and positive MaxRows,
then call `Split` once for that window. Keep the start fixed for expanding
history or move it for rolling history. There are no option shortcuts that
weaken admission, no automatic cross-validation scheduler and no fit or
calibration method inside the package. Freeze model and calibrator identities
before Test; never choose the schedule based on those same Test outcomes.

### Q56.7. Does a nil result, a rejected row or cancellation mean the same thing?

No. A well-formed row can be rejected by its admission masks while Split
succeeds. An error always returns `Result{}`; successful empty input returns
a non-nil empty Rows slice and the supplied Window. `(*Result).IsNil()` is
pointer identity only; `&Result{}` is not nil. Use `errors.Is` for sentinels
and wrapped context errors. All rows are validated before allocation, even
outside the periods. No partial masks are published upon cancellation.

### Q56.8. What is the correct resource and verification policy?

Use MaxRows to cap the full input. The representability check `maxInt/4`
precedes row traversal and allocation; it is not an OOM promise. Split uses
one validation and one classification pass, O(n) time, O(1) auxiliary space
and O(n) detached output. At a successful empty input no rows are published.
The external tests include an enumerated tick oracle, two-phase reconciliation,
early-stop negative controls and cancellation at every logical checkpoint.
Do not forge unsafe slices or export internals to cover an unreachable guard.
Run ordinary/race tests, vet, pinned lint, per-file coverage and the
[causal split audit](../examples/causal_split_audit.go) on the selected checkout;
record actual gates rather than claiming that a synthetic example proves
production skill. See [the tutorial](TUTORIAL.md#walkforward-foundations).

---

<a id="forecastscore-faq"></a>

## 57. ForecastScore FAQ: Exact Gain, Reliability and Common Coverage

### Q57.1. Why not use PairedLoss on squared errors?

[PairedLoss](PAIREDLOSS.md) owns absolute error, not Brier. Feeding it rounded
squares loses exact residual information, and applying its absolute-loss rule
to unrelated inputs can change the objective. Use `forecastscore.ScoreBinary`
for a binary probability pair, with the same independently admitted labels.

### Q57.2. Can an equal Brier hide a nonzero Gain?

Yes. For labels `[0,0]`, candidate `[1,0]` and reference `[1,2^-30]`, both
published Brier scores round to 0.5 while Gain is exactly $2^{-61}$. Gain comes
from exact squared sums before division. An underflowed Gain is positive zero,
which does not prove equality of exact loss sums.

### Q57.3. Why does literal 0.3 appear in bin 2 of ten?

The exact binary64 value is slightly below decimal 0.3; its exact product by
10 is $3-2^{-53}$. The index is 2. `int(10*p)` can round that product to 3 first.
Do not round probabilities for presentation before assigning bins. A defined
bin with no events is not an empty bin; check Count and Defined.

### Q57.4. What if ECE is zero or identical for both models?

It is a grouped finite-sample diagnostic. Opposite errors can cancel in a bin;
a different fixed partition can reveal different gaps without changing Brier.
Do not rank models by ECE alone. Inspect counts, Brier, Gain, prevalence and
separately declared ranking metrics. Never derive ECE from rounded bin means.

### Q57.5. How should I audit missing predictions and rare events?

Every available probability must be finite and in [0,1] even if another mask
is false. Keep source indices and report `Paired/Rows` and `Paired/Targets`
when their denominators are defined. Freeze a historical rate from an earlier
period. A zero stress reference has Brier equal to paired prevalence and no
ranking ability. Compare both references on identical `Included` masks; do not
mark an absent historical reference as valid simply because zero is known.

### Q57.6. Can I merge scores across folds or resume a report?

ForecastScore is batch-only. Replay disjoint original rows with the same
identity, horizon and partition. Do not average rounded losses or ECE; even
weighted exact fold ECE can be wrong because absolute values do not distribute
across pooled signed bin residuals. Keep original fold and source metadata.
`pairedloss.Accumulator` is a separate MAE continuation contract, not a Brier
checkpoint.

### Q57.7. What does an undefined result mean, and what must tests protect?

A successful empty common cohort has `Defined=false`, +0 metrics, non-nil
Included and both full-length histograms. On error the result is strictly
`Result{}`. `(*Result).IsNil` only tests pointer identity. Use `errors.Is` for
sentinels and verify independent exact rational results to the bit, including
boundary neighbors, masked NaN/Inf, cancellation and subnormal ties. Apply
UES §28 per instrumented file, not a rounded package-only percentage. Run the
[composite audit](../examples/binary_forecast_audit.go) and read the
[guide](FORECASTSCORE.md) and [tutorial](TUTORIAL.md#forecastscore-foundations).

---

<a id="firstpassage-faq"></a>

## 58. FirstPassage FAQ: Competing Events, Missing Evidence and Label Maturity

**Why are there six outcomes instead of a boolean?** TargetFirst, StopFirst and Timeout establish a binary label. Ambiguous denotes two simultaneous sampled predicates without an observable order. Censored denotes an explicitly invalid observation; Pending denotes a missing required tick. Unknown is not false. Keep every outcome count and project a label only through `BinaryLabel` or `LabelValid`.

**Why does KnownAt differ from At?** At is the event, gap or terminal tick. KnownAt is the maximum evidence availability needed to prove the returned outcome. An earlier no-event row that arrives at 145 can delay proof of a target observed at 120. Pending's KnownAt describes the observed prefix; it is not a mature binary label.

**May I pass later rows to EvaluateAt?** No. EvaluateAt changes only AsOf. Prepare the available snapshot outside the package and keep its chronological order. A future or malformed row is an error even after an otherwise decisive prefix; no partial Result is published. Replay with a revised snapshot rather than treating the previous result as a continuation.

**Does IsNil tell me whether an event was decided?** No. It tests pointer identity only, including a typed nil in an interface. A non-nil zero Result is not a valid label. BinaryLabel safely returns false, 0, false for nil or an invalid label; a valid label with KnownAt=0 is possible and must retain its true validity flag.

**What happens at integer limits?** Origin, End and At are signed int64 coordinates; Step is positive. Exact modular subtraction after signed ordering supports the entire domain, even distances larger than MaxInt64. The scan advances only from a proven nonfinal grid tick and does not allocate a dense calendar. Never compute End+Step. To build an exclusive WalkForward horizon, reject End=MaxInt64 before End+1; never saturate or use an early event tick instead.

**Can I estimate performance by treating unresolved episodes as losses?** Not as an observed event rate. With T targets, U unresolved outcomes and N total episodes, report the identification interval [T/N, (T+U)/N] for N>0. State this is not a confidence interval. A complete-case forecast score refers only to the mature, risk-admitted common cohort and does not estimate the unresolved population.

See [FirstPassage](FIRSTPASSAGE.md), the [tutorial](TUTORIAL.md#firstpassage-foundations), the [package examples](../evaluation/firstpassage/example_test.go), and the [sampled event audit](../examples/sampled_event_audit.go).

---

<a id="15-errors-and-diagnostics"></a>

<a id="faq-errors-and-diagnostics"></a>

<a id="51-errors-and-diagnostics"></a>

<a id="56-errors-and-diagnostics"></a>

<a id="57-errors-and-diagnostics"></a>

<a id="58-errors-and-diagnostics"></a>

## 59. Errors and diagnostics

<a id="q511-why-are-error-sentinels-so-important"></a>

<a id="q561-why-are-error-sentinels-so-important"></a>

<a id="q571-why-are-error-sentinels-so-important"></a>

### Q58.1. Why are error sentinels so important?

They let callers branch safely while still preserving helpful context.

```go
if errors.Is(err, matrix.ErrDimensionMismatch) {
    // stable protocol branch
}
```

Error strings are for humans. They may change without changing the protocol.

<a id="q512-how-should-wrapped-errors-behave"></a>

<a id="q562-how-should-wrapped-errors-behave"></a>

<a id="q572-how-should-wrapped-errors-behave"></a>

### Q58.2. How should wrapped errors behave?

Wrapping should preserve sentinel identity.

Good:

```go
return fmt.Errorf("build adjacency: %w", matrix.ErrUnknownVertex)
```

If an adapter needs to expose both an algorithm-level error and an underlying root cause, it should preserve both through the package’s chosen wrapping/join strategy.

<a id="q513-how-do-i-debug-a-failing-algorithm-call"></a>

<a id="q563-how-do-i-debug-a-failing-algorithm-call"></a>

<a id="q573-how-do-i-debug-a-failing-algorithm-call"></a>

### Q58.3. How do I debug a failing algorithm call?

Ask in this order:

1. Is the graph/matrix nil or wrong shape?
2. Are options valid and finalized once?
3. Does the graph capability match the algorithm?
4. Are weights/numeric values legal?
5. Is the target known but unreachable, or unknown?
6. Is path tracking enabled when asking for a path?
7. Is the result partial by contract?
8. Are docs/examples synchronized with current API?

---

<a id="16-determinism-and-concurrency"></a>

<a id="faq-determinism-and-concurrency"></a>

<a id="52-determinism-and-concurrency"></a>

<a id="57-determinism-and-concurrency"></a>

<a id="58-determinism-and-concurrency"></a>

<a id="59-determinism-and-concurrency"></a>

## 60. Determinism and concurrency

<a id="q521-what-does-deterministic-mean-in-lvlath"></a>

<a id="q571-what-does-deterministic-mean-in-lvlath"></a>

<a id="q581-what-does-deterministic-mean-in-lvlath"></a>

### Q59.1. What does “deterministic” mean in lvlath?

It means the observable result is stable for the same input state, options, and package version.

Examples:

* BFS order follows the documented neighbor order.
* DFS result order means documented finish order.
* Dijkstra equal-cost witnesses follow documented tie/strict-improvement rules.
* Matrix adapters use stable vertex/edge order and fixed loop order.
* Components are sorted according to their contract.

<a id="q522-does-determinism-mean-every-mathematically-valid-answer-is-identical-across-packages"></a>

<a id="q572-does-determinism-mean-every-mathematically-valid-answer-is-identical-across-packages"></a>

<a id="q582-does-determinism-mean-every-mathematically-valid-answer-is-identical-across-packages"></a>

### Q59.2. Does determinism mean every mathematically valid answer is identical across packages?

No. It means each package publishes its own deterministic choice among valid answers. For example, one shortest path may be selected as a witness, not all possible shortest paths.

<a id="q523-is-coregraph-safe-for-concurrency"></a>

<a id="q573-is-coregraph-safe-for-concurrency"></a>

<a id="q583-is-coregraph-safe-for-concurrency"></a>

### Q59.3. Is `core.Graph` safe for concurrency?

`core` is designed with internal locking for graph storage and controlled mutations. Algorithm reproducibility still requires stable topology while an algorithm runs unless the package explicitly documents snapshot isolation.

<a id="q524-is-matrixdense-safe-for-concurrency"></a>

<a id="q574-is-matrixdense-safe-for-concurrency"></a>

<a id="q584-is-matrixdense-safe-for-concurrency"></a>

### Q59.4. Is `matrix.Dense` safe for concurrency?

Concurrent read-only access is safe when no goroutine mutates the matrix. Concurrent writes or read/write races require external synchronization. Views share storage with their base matrix.

<a id="q525-is-statsstandardizer-safe-for-concurrent-inference"></a>

<a id="q575-is-statsstandardizer-safe-for-concurrent-inference"></a>

<a id="q585-is-statsstandardizer-safe-for-concurrent-inference"></a>

### Q59.5. Is `stats.Standardizer` safe for concurrent inference?

Yes, once successfully fitted. Its parameter slices are private and immutable, and each `Transform` or `InverseTransform` allocates a detached output. Input matrices must remain unchanged during the entire call, including both read passes. `stats.Moments` is **not** safe for simultaneous updates/merges without external synchronization.

<a id="q526-can-multiple-goroutines-share-one-fitted-pca-model"></a>

<a id="q576-can-multiple-goroutines-share-one-fitted-pca-model"></a>

<a id="q586-can-multiple-goroutines-share-one-fitted-pca-model"></a>

### Q59.6. Can multiple goroutines share one fitted PCA Model?

Yes. `pca.Model.Transform`, `InverseTransform`, and `Reconstruct` use immutable private training parameters and per-call output/workspace. Keep every caller-owned input matrix stable for each call, and do not infer that `matrix.Dense` itself permits concurrent mutation. `Components()` returns a detached copy, not writable access to the trained basis. The underlying `matrix.EigenSym` is a fit-time operation and has no mid-rotation cancellation hook.

---

<a id="q527-is-the-montecarlo-worker-pool-deterministic-and-safe-with-a-shared-sampler"></a>

<a id="q577-is-the-montecarlo-worker-pool-deterministic-and-safe-with-a-shared-sampler"></a>

<a id="q587-is-the-montecarlo-worker-pool-deterministic-and-safe-with-a-shared-sampler"></a>

### Q59.7. Is the `montecarlo` worker pool deterministic and safe with a shared Sampler?

The *mathematical full-run result* is deterministic for a fixed platform/backend **only when the sampler is itself deterministic and concurrency-safe**. Streams are private to logical paths and the coordinator alone updates moments; neither property automatically makes an arbitrary shared model object safe. Do not mutate model parameters during a run or share one mutable RNG across paths. Partial-result length after cancellation is timing-dependent. See [Monte Carlo FAQ](#26-monte-carlo-faq-replay-scheduling-numerics-and-partial-results).

---

<a id="17-testing-tips"></a>

<a id="faq-testing-tips"></a>

<a id="53-testing-tips"></a>

<a id="58-testing-tips"></a>

<a id="59-testing-tips"></a>

<a id="60-testing-tips"></a>

## 61. Testing tips

<a id="q531-what-should-a-good-package-test-suite-contain"></a>

<a id="q581-what-should-a-good-package-test-suite-contain"></a>

<a id="q591-what-should-a-good-package-test-suite-contain"></a>

### Q60.1. What should a good package test suite contain?

At minimum:

```text
validation tests:
  nil input, bad options, invalid shape, invalid numeric values

medium tests:
  real non-trivial graph/matrix/math scenarios

special tests:
  zero-shape, loops, mixed edges, zero-weight edges, cancellation,
  equal-cost ties, partial-result behavior

determinism tests:
  stable order, stable witnesses, stable component sorting

error tests:
  errors.Is checks for every expected sentinel
```

<a id="q532-should-tests-use-testify"></a>

<a id="q582-should-tests-use-testify"></a>

<a id="q592-should-tests-use-testify"></a>

### Q60.2. Should tests use `testify`?

No. Use the standard library and package-specific helpers. This keeps failure messages precise and avoids dependency weight.

<a id="q533-should-matrix-tests-use-reflection-or-reflectdeepequal"></a>

<a id="q583-should-matrix-tests-use-reflection-or-reflectdeepequal"></a>

<a id="q593-should-matrix-tests-use-reflection-or-reflectdeepequal"></a>

### Q60.3. Should matrix tests use reflection or `reflect.DeepEqual`?

No. The `matrix` codebase follows a zero-reflection policy, including external `matrix_test` tests and fixtures. Use explicit shape comparisons, `At`-based element checks, `math.Float64bits` for required bitwise symmetry/determinism, and magnitude-aware numerical oracles. Concrete `*Dense` fast paths use type assertions, not runtime reflection.

Other packages may have their own testing policy, but reflection is never required to prove matrix contracts. Explicit failure messages are more useful than a generic structural-difference dump.

<a id="q534-how-should-numeric-tests-compare-floats"></a>

<a id="q584-how-should-numeric-tests-compare-floats"></a>

<a id="q594-how-should-numeric-tests-compare-floats"></a>

### Q60.4. How should numeric tests compare floats?

Use tolerances for computations that can accumulate floating-point error.

```go
if math.Abs(got-want) > tol {
    t.Fatalf("got %.12g, want %.12g", got, want)
}
```

For matrix-wide comparison, use the package’s tolerant comparison surface where appropriate.

For `stats`, compare the mean against an independent exact binary-input rational oracle; compare compensated `M2`/variance against a separate high-precision central-moment oracle using an explicitly justified magnitude-aware error budget. Do not use the production kernel as its own oracle.

For `pca`, verify the original covariance with a high-precision oracle on small matrices; check `C*v=lambda*v`, `VᵀV≈I`, heldout invariance under batch splitting, and `||Y-YVVᵀ||_F²≈(n-1)*sum(discarded eigenvalues)`. Compare projectors over complete repeated-eigenvalue subspaces, not individual eigenvectors. Nonconvergence and material PSD violations must remain classified errors.

For `series`, compare integer timestamps, gap counts, index ranges, and Valid masks **exactly**. For return-value or log-transformation oracles, base high-precision reference calculations on the original binary64 input values, not rounded printed decimals; use justified magnitude-aware error budgets rather than making epsilon a validity policy.

For `ema`, tolerance-based agreement is weaker than its exact-rounding contract.
Use an independent rational oracle built from the represented binary64 inputs,
round after each recurrence step, canonicalize zero, and compare bits and masks.
Do not use epsilon to conceal a different seed or arithmetic order.

<a id="q535-how-should-tests-handle-map-output"></a>

<a id="q585-how-should-tests-handle-map-output"></a>

<a id="q595-how-should-tests-handle-map-output"></a>

### Q60.5. How should tests handle map output?

Do not print or compare maps through unstable iteration. Extract keys, sort them, then compare or print stable output.

<a id="q536-how-should-cancellation-be-tested"></a>

<a id="q586-how-should-cancellation-be-tested"></a>

<a id="q596-how-should-cancellation-be-tested"></a>

### Q60.6. How should cancellation be tested?

Use deterministic hooks or contexts. Avoid timeouts as the primary mechanism in examples or unit tests.

<a id="q537-what-is-a-regression-anchor"></a>

<a id="q587-what-is-a-regression-anchor"></a>

<a id="q597-what-is-a-regression-anchor"></a>

### Q60.7. What is a regression anchor?

A regression anchor is a test named after the bug or contract it protects.

Example:

```go
func TestAdjacencyMatrix_ToGraphPreservesZeroWeightEdgeByDefaultInInfEncoding(t *testing.T) {
// ...
}
```

A bug fix without a regression test is incomplete unless there is a clear reason no test can be written.

---

<a id="18-benchmark-tips"></a>

<a id="faq-benchmark-tips"></a>

<a id="54-benchmark-tips"></a>

<a id="59-benchmark-tips"></a>

<a id="60-benchmark-tips"></a>

<a id="61-benchmark-tips"></a>

## 62. Benchmark tips

<a id="q541-what-should-be-inside-the-benchmark-loop"></a>

<a id="q591-what-should-be-inside-the-benchmark-loop"></a>

<a id="q601-what-should-be-inside-the-benchmark-loop"></a>

### Q61.1. What should be inside the benchmark loop?

Only the measured operation.

Good:

```go
g := buildGraph(b)
b.ReportAllocs()
b.ResetTimer()
for i := 0; i < b.N; i++ {
    _, err := runAlgorithm(g)
    if err != nil {
        b.Fatal(err)
    }
}
```

Bad:

```go
for i := 0; i < b.N; i++ {
    g := buildGraph(b) // measures setup, not just algorithm
    _, _ = runAlgorithm(g)
}
```

<a id="q542-what-is-a-benchmark-regime"></a>

<a id="q592-what-is-a-benchmark-regime"></a>

<a id="q602-what-is-a-benchmark-regime"></a>

### Q61.2. What is a benchmark regime?

A regime is the real shape or pressure you are measuring.

Examples:

* sparse chain;
* dense graph;
* mixed-edge endpoint resolution;
* path tracking on/off;
* cutoff policy overhead;
* flow level graph rebuild pressure;
* matrix fast path vs generic fallback;
* stats scalar Update/Merge versus fitted train/inference matrix regimes;
* DTW full matrix vs rolling memory.

A benchmark name should reveal the regime.

<a id="q543-why-must-setup-errors-be-checked-in-benchmarks"></a>

<a id="q593-why-must-setup-errors-be-checked-in-benchmarks"></a>

<a id="q603-why-must-setup-errors-be-checked-in-benchmarks"></a>

### Q61.3. Why must setup errors be checked in benchmarks?

Because graph policy can reject edges. If setup silently fails, the benchmark may measure a smaller or different graph than intended.

This is one of the easiest ways to produce meaningless performance numbers.

<a id="q544-should-benchmarks-use-random-data"></a>

<a id="q594-should-benchmarks-use-random-data"></a>

<a id="q604-should-benchmarks-use-random-data"></a>

### Q61.4. Should benchmarks use random data?

Only with fixed seed and documented shape. Randomness without reproducibility is not acceptable for regression-sensitive performance work.

---

<a id="19-documentation-tips"></a>

<a id="faq-documentation-tips"></a>

<a id="55-documentation-tips"></a>

<a id="60-documentation-tips"></a>

<a id="61-documentation-tips"></a>

<a id="62-documentation-tips"></a>

## 63. Documentation tips

<a id="q551-which-file-should-explain-what"></a>

<a id="q601-which-file-should-explain-what"></a>

<a id="q611-which-file-should-explain-what"></a>

### Q62.1. Which file should explain what?

| File | Responsibility |
| :--- | :--- |
| `README.md` | Public face, package map, strengths, key examples. |
| `docs/TUTORIAL.md` | First learning path and fundamental concepts. |
| `{package}/doc.go` | Package charter and implemented API contract. |
| Exported GoDoc | Per-symbol behavior, errors, determinism, complexity. |
| `docs/{PACKAGE}.md` | Theory, diagrams, pseudocode, pitfalls, examples. |
| `examples/*.go` | Larger scenario programs. |
| `example_test.go` | Executable package examples with deterministic output. |
| `CONTRIBUTING.md` | Contribution workflow and quality gates. |

<a id="q552-what-is-documentation-drift"></a>

<a id="q602-what-is-documentation-drift"></a>

<a id="q612-what-is-documentation-drift"></a>

### Q62.2. What is documentation drift?

Documentation drift happens when docs, examples, tests, and code describe different behavior.

Common drift patterns:

* docs mention removed APIs;
* examples use old constructors;
* README claims Go version or license incorrectly;
* package docs promise stronger guarantees than tests protect;
* tests lock behavior that contradicts mathematical correctness.

Fix drift immediately. Do not leave “almost correct” docs in place.

<a id="q553-should-docs-include-formulas"></a>

<a id="q603-should-docs-include-formulas"></a>

<a id="q613-should-docs-include-formulas"></a>

### Q62.3. Should docs include formulas?

Yes, when the formula explains real implemented semantics.

Good formulas:

* BFS hop distance;
* Dijkstra relaxation;
* Floyd-Warshall update;
* covariance/correlation;
* max-flow constraints;
* DTW recurrence;
* TSP objective.

Bad formulas are decorative and should be removed.

<a id="q554-should-docs-include-ascii-diagrams"></a>

<a id="q604-should-docs-include-ascii-diagrams"></a>

<a id="q614-should-docs-include-ascii-diagrams"></a>

### Q62.4. Should docs include ASCII diagrams?

Yes, when they clarify topology, memory layout, residual flow, traversal order, or matrix encoding.

A good ASCII diagram should make the next paragraph easier to understand.

---

<a id="20-quick-recipes"></a>

<a id="faq-quick-recipes"></a>

<a id="56-quick-recipes"></a>

<a id="61-quick-recipes"></a>

<a id="62-quick-recipes"></a>

<a id="63-quick-recipes"></a>

## 64. Quick recipes

### Recipe A. Hop blast radius

Use BFS with a depth limit. Group by `Depth`.

```text
Use when:
  incident response, service dependency waves, local exploration.
Avoid when:
  edge weights matter.
```

### Recipe B. Weighted failover route

Use Dijkstra with path tracking and, if needed, wall thresholds.

```text
Use when:
  links have latency/cost/risk.
Remember:
  known unreachable = +Inf, not missing target.
```

### Recipe C. Detect dependency cycles

Use DFS cycle detection.

```text
Use when:
  release pipeline, lock graph, task dependency validation.
Remember:
  witness cycles are not necessarily exhaustive cycle enumeration.
```

### Recipe D. Build a topology feature matrix

Use `matrix.NewAdjacencyMatrix`, `DegreeVector`, incidence, or metric closure.

```text
Use when:
  analytics, spectral methods, route matrices, graph features.
Remember:
  choose zero-weight policy deliberately.
```

### Recipe E. Model throughput

Use flow algorithms on a directed weighted capacity graph.

```text
Use when:
  capacity planning, assignment, bottleneck cuts.
Remember:
  residual graph is algorithm state, not the original graph.
```

### Recipe F. Compare time-warped signals

Use DTW with explicit memory mode and window policy.

```text
Use when:
  same pattern, different speed or local timing.
Remember:
  path recovery requires enough stored matrix state.
```

### Recipe G. Build reproducible tests

Use `builder` or manually fixed topology. Sort output before printing. Check errors with `errors.Is`. Avoid time-based cancellation.

### Recipe H. Validate a telemetry grid before causal transforms

Use `series.Validate` with an explicit positive `CadenceNS` and reject gaps unless the downstream consumer has a clear gap policy. Then use `Lag`, `Difference`, `SimpleReturns`, or `LogReturns` with their returned `Valid` masks. Use `WindowRanges` for complete index windows. Never substitute zeros for skipped timestamps or invalid warmup.

### Recipe I. Stable moments from partitioned telemetry

Stream finite observations into one `stats.Moments` per completed partition. Merge states only after workers stop, in a fixed order. Materialize the requested `ddof` through `Summary`; do not convert scaled `M2` before its denominator. If the source was `series`, retain only explicitly valid entries and apply your gap policy first.

### Recipe J. Train-only scaling before multivariate DTW

Fit `stats.FitStandardizer` on a stable training `matrix.Matrix` with explicit `ConstantPolicy`. Apply the **same immutable model** to both heldout matrices before `dtw.AlignMatrix`; never independently refit the candidate sequence. Preserve feature-column ordering and use `errors.Is` to classify failures.


### Recipe K. Calibrate a PCA residual detector without touching the final holdout

Fit `pca.FitWithComponents` on the healthy **training** matrix and retain the immutable `Model`. Reconstruct a separate healthy **calibration** matrix and derive a documented threshold from its per-row residuals in consistent units. Score untouched holdout/production rows with the same model; do not refit PCA or recompute feature means for the incoming batch. A threshold exceedance is an **investigation signal**, not a hardware shutdown or clinical decision. For mixed-unit channels, calibrate physical-channel residuals separately or define an independently fitted weighting rule; the PCA Model does not expose its internal scales.

See [`PCA.md`](PCA.md) and [`pca/example_test.go`](../ml/pca/example_test.go) for the actual public API and deterministic examples.

### Recipe L. Investigate fixed-window retry or vibration periodicity

Validate the sampling cadence and choose two **non-overlapping or otherwise
explicitly defined** analysis windows. After handling any `series` validity
masks, call `acf.ComputeDefault` for the same scientific lag horizon in each
window. Compare coefficients **and** `PairCounts`, and persist the estimator
convention and window boundaries with the incident record. A repeat peak is
an investigation lead, not a root-cause diagnosis or a p-value. For
physical-zero raw signals use `acf.ComputeUncentered` deliberately; for
lag-adjusted covariance ratios use `acf.ComputeLagAdjusted` without clipping.
Never substitute `LagAdjusted` into a Toeplitz PSD-sensitive solver.

See [`ACF.md`](ACF.md) and the reproducible `go run ./examples/acf` program.

---

### Recipe M. Replay an index-only block-bootstrap audit

```go
plan := bootstrap.Plan{
    Kind: bootstrap.StationaryBlocks,
    Length: trainingRows,
    BlockLength: 8,
    Replicates: 200,
    Seed: 0,
}
result, err := bootstrap.SampleIndices(ctx, trainingRows, plan)
if err != nil {
    // A non-nil partial Result can contain completed rows; do not silently
    // accept those rows as the requested full 200-replicate ensemble.
    return err
}
// Persist plan, trainingRows and result.RNG before gathering domain values.
_ = result
```

This snippet belongs inside a function returning `error` with `ctx` and
`trainingRows` supplied by the caller. `bootstrap` does not read observations,
select block length or estimate confidence intervals. See
[`BOOTSTRAP.md`](BOOTSTRAP.md) for exact mathematics and memory limits.

---

### Recipe N. Build a chronological supervised table from MACD without false warmup rows

Use a historical training block with known **future labels**, but construct
features only from closes available at each feature index. The last training
feature index must be earlier than the last training close because its
next-close label is unavailable otherwise. Never perform this label lookup
in a live `Push` callback.

```go
package main

import (
    "fmt"

    "github.com/lvlath/go/indicators/macd"
)

func main() {
    closes := make([]float64, 48)
    for index := range closes {
        closes[index] = 80 + 0.08*float64(index) + 0.17*float64(index%7-3)
    }
    result, err := macd.ComputeDefault(closes)
    if err != nil {
        fmt.Println("MACD:", err)
        return
    }

    // A fixed chronological training block ends before close index 40.
    const trainingEnd = 40
    type trainingRow struct {
        index int
        histogram float64
        nextCloseHigher bool
    }
    var rows []trainingRow
    for index := 0; index+1 < trainingEnd; index++ {
        if !result.Histogram.Valid[index] {
            continue
        }
        rows = append(rows, trainingRow{
            index: index,
            histogram: result.Histogram.Values[index],
            nextCloseHigher: closes[index+1] > closes[index],
        })
    }
    if len(rows) == 0 {
        fmt.Println("no ready training rows")
        return
    }
    fmt.Printf("training rows=%d first=%d last=%d\n",
        len(rows), rows[0].index, rows[len(rows)-1].index)
    // Output:
    // training rows=6 first=33 last=38
}
```

The `nextCloseHigher` label is intentionally historical and **not** a MACD
prediction. The remaining closes (indices 40-47) are outside the training
block; an application may reserve them for holdout after fixing its entire
feature and label policy. The package itself does not split datasets, fit
models, produce probabilities or promise positive trading performance.

See [`MACD.md`](MACD.md) and the streaming/failover example in the
[Tutorial](TUTORIAL.md#11k-macd-foundations-sma-seeded-ema-signed-momentum-and-checkpoint-replay).

---

### Recipe O. Replay Monte Carlo percentiles without publishing the raw paths

Use a fixed, versioned `Sampler` and a stable seed. Call `montecarlo.RunWithQuantiles(ctx, montecarlo.Plan{Paths: 100_000, Seed: seed, Workers: 4}, []float64{0.95, 0.99}, sampler)` for complete empirical quantiles with `Samples==nil`. A private `Paths*d` buffer is still budgeted and allocated; `MaxSamplesBytes=0` selects the 64 MiB optional-buffer ceiling. Inspect `err`, `Complete`, `Quantiles` and `QuantileLevels` before consuming any quantile. Persist the model revision/parameters and `Result.RNG`, not just `Seed`; never interpret the Monte Carlo SE as certainty about the stochastic model. For a two-pass VaR/Expected Shortfall pipeline, see [`../montecarlo/example_test.go`](../stochastic/montecarlo/example_test.go) and [`MONTECARLO.md`](MONTECARLO.md).

---

### Recipe P. Replay a complete GBM path without silent time conversion

Construct `gbm.Parameters` with an explicitly chosen `TimeUnit`, and `gbm.TimeGrid{Values: elapsedTimes, Unit: params.Unit}` whose first value is zero and whose entries are strictly increasing. For an independent synthetic scenario call `gbm.SimulateSeeded(ctx,params,grid,seed,pathID)`; check **both** `err==nil` and `result.Complete` before extracting the horizon price. If a `montecarlo.Sampler` needs the model, call `gbm.Simulate(ctx,params,grid,random)` with the **driver-supplied** path stream; forward errors instead of reducing an incomplete prefix. Changing from annual model coefficients to elapsed seconds requires external `mu/C` and `sigma/sqrt(C)` conversion, not matching enum labels without changing numeric values. See [`GBM.md`](GBM.md) and [`../examples/gbm/main.go`](../examples/gbm/main.go).

---

### Recipe Q. Reproduce a jump-aware collateral scenario without a truncated payoff

Construct `jumpdiffusion.Parameters{Diffusion: gbm.Parameters{...}, Intensity: lambda,
LogJumpMean: m, LogJumpStdDev: s, Convention: jumpdiffusion.Compensated}` with
explicit matched time units. Call `jumpdiffusion.SimulateSeeded(ctx,p,grid,seed,pathID)`
for a single reproducible scenario. Check **both** `err` and `Result.Complete`
before computing terminal exposure or observed-grid drawdown. In a Monte Carlo
sampler, use the supplied path-owned RNG rather than this seeded wrapper.
Use `errors.Is(err, jumpdiffusion.ErrBudget)` or another sentinel to
classify a failure; never count an incomplete prefix as an ordinary successful
scenario. See [`JUMPDIFFUSION.md`](JUMPDIFFUSION.md).

---

### Recipe R. Continue a frozen telemetry LSTM without interpreting padding as data

Import verified, trusted IFGO weights once and keep the resulting immutable
`Model`. Before the first call, validate the source timestamp grid and
normalize every feature with frozen training-time parameters. For the first
packet use `model.InferFinal(ctx, chunk, localLengths, nil)`; for each following
packet use `model.InferChunk(ctx, chunk, localLengths, previous, lstm.Options{})`
and retain its successful `Final`. Convert global valid session lengths to
**chunk-local** masks. Do not update state on padding or infer valid lengths
from numeric zeros. Check `err` before reading any result, persist an
externally authenticated source cursor and artifact, and treat `ModelID` as
parameter identity, not an authorization token. The recurrent feature is
**not** a calibrated equipment fault probability.

See [`LSTM.md`](LSTM.md#6-streaming-chunks-and-exact-replay) and the
[canonical executable telemetry example](../ml/lstm/example_test.go).

---

### Recipe S. Screen residual AR memory without mistaking PACF for a trained model

Validate sampling continuity upstream and freeze a chronologically complete
training window. Call `pacf.ComputeCentered(ctx, trainingResiduals, maxLag)`
with an explicit nonnegative `maxLag<len(trainingResiduals)`. Record the
sample-window boundaries, centering choice, and computed `Count`, `Values`
and `PredictionVariance` together. Inspect the partial-correlation pattern
and the successive variance reductions to **propose** plausible AR orders;
never treat a finite-sample cutoff or a heuristic screening threshold as an
automatic order selection or a statistically calibrated decision.

Fit candidate models separately on training observations, then inspect
out-of-sample prediction errors and residual serial dependence on a
later untouched holdout. For a zero-referenced signed sensor or event-time
imbalance, choose `ComputeUncentered` instead and document the physical
origin. Handle `ErrZeroVariance`, `ErrSingular`, `ErrOverflow` and context
cancellation without using any partial lag prefix. The kernel never
epsilon-clamps prediction variance or switches to lag-adjusted covariance.

See [`PACF.md`](PACF.md),
[`pacf/example_test.go`](../timeseries/pacf/example_test.go) and the runnable
`go run ./examples/pacf` example for a fully reproducible diagnostic.

---

### Recipe T. Resume an EMA level without counting replayed or rejected events

Choose `ema.NewSMA(period)` or `ema.NewFirst(period)` explicitly. Admit source
identity, order, cadence, and duplicate policy before Push. On success, advance
the caller cursor; on failure, retain the previous state and cursor. Persist the
complete Snapshot and cursor together under the storage owner's integrity and
atomicity policy. Restore into a stream with matching Options, then resume at
the first unprocessed source event. `Count` is not an event identifier.

The [complete replay program](EMA.md#7-complete-checkpoint-and-replay-program)
and [`ExampleStream_Restore_warmupFailover`](../indicators/ema/example_test.go) show the
numerical continuation. They do not implement a distributed storage transaction.

---

### Recipe U. Publish a prior-range feature without losing its information set

Admit ordered H/L and aligned close/source metadata in consistent units. Call
`donchian.ComputeExcludeCurrent` with an explicit period; replace a previously
successful artifact only after err==nil. Check Valid before any comparison.
For a prior volatility scale, separately require a ready finite positive ATR[t-1]
and finite derived arithmetic. Persist the mode, period, source revision, and
row mapping beside the channels: Result does not retain that metadata.
Do not infer execution, reset windows at arbitrary chunk boundaries, or silently
substitute a current-inclusive range. Run the [five scenarios](../indicators/donchian/example_test.go)
and consult [the composition guide](DONCHIAN.md#composition-revision-and-batch-boundaries).

---

### Recipe V. Publish previous completed session references on a live history cut

Admit a caller-owned calendar and coverage manifest for stable H/L/C arrays.
Keep at least one complete predecessor, clip the final live interval, and call
`sessionlevels.ComputeDaily` or `ComputeWeekly` with the corresponding explicit
partition. Check err and Valid; publish a replacement only after success. For
a multihorizon feature, use separate manifests and aligned source row mappings.
Retain policy, provenance, revision and availability metadata alongside the
output. Never use current-session totals at its opening or treat a close-based
observation as a guaranteed fill. See [the guide](SESSIONLEVELS.md) and
[the standalone scenario](../examples/sessionlevels/main.go).

---

### Recipe W. Audit sampled NAV before publishing a risk report

Admit one ordered, consistent-unit NAV history with positive origin and a known
sampling/revision policy. Call `drawdown.Compute`, check err, then consume
Maximum and the exact witness. Map indices to original mark IDs, check -1 before
reporting recovery duration, and keep the causal Depth profile for charts and
as-of analysis. Do not use raw deposit-inflated balances as a return-adjusted
NAV or equate sampled MDD with intrabar execution risk. See [DRAWDOWN.md](DRAWDOWN.md).

---

### Recipe X. Compare portfolio mandates on the same completed return horizon

Admit paired net return and funding fractions with source revision, identical
period IDs and a stated day-count rule. Call `sharpe.ComputeSample` with explicit
K (or zero for a per-period report). Check error and then both flags. Preserve
Count, machine reason and `AnnualizationIIDScaling`; rank only defined scores
with comparable horizons. Keep drawdown, dependence, fees and release policy
separate. See [SHARPE.md](SHARPE.md) and [the standalone ledger report](../examples/sharpe/main.go).

---

### Recipe Y. Screen a downside-focused mandate without rewarding missing risk evidence

Admit net simple returns and a matched MAR vector with period IDs and source
availability; do not remove equal-target observations or only keep losses.
Call `sortino.ComputeDefault` for a per-period score, or
`ComputeWithAnnualization` with an explicit K when the reporting convention is
appropriate. Check error, both flags, Count and Reason; exclude undefined or
insufficient-policy candidates. Keep target construction, release policy and
stress evidence outside Sortino. See [SORTINO.md](SORTINO.md).

For completed-cycle monetary audits, admit comparable settled net PnL, then call
`profitfactor.Compute`. Preserve exact strings, counts, Valid and Reason; pool
raw disjoint cycles and compare exact totals for break-even. Keep open marks,
release eligibility, currency and accounting provenance outside the metric.
See [PROFITFACTOR.md](PROFITFACTOR.md).

---
### Recipe Z. Build an aligned volatility-feature report

Admit finite ordered levels, completed observations and revision metadata.
Call `bbands.Compute` with explicit P/DDOF/k or choose `ComputeClassic` knowingly.
Check errors, then gate absolute bands, relative position and relative width
independently. Compare width only with prior ready values for a squeeze;
retain original indices and do not impute missing ratios as zero. Read
[BBANDS.md](BBANDS.md) for signed-spread and high-offset examples.

---
### Recipe AA. Audit composed volatility and prior thresholds

Admit aligned closed H/L/C with source revision and explicit P/Q/k/seed.
Call `keltner.Compute` or a named facade. Check error and joint mask before
reading bands. For a prior threshold use an earlier available ready row; for
BBands containment check both band masks, strict inequalities and adjacency.
Do not derive exact range from displayed band subtraction. Replay recursive
features from the same origin after correction. See [KELTNER.md](KELTNER.md).

---
<a id="lbfgs-faq"></a>

## 65. LBFGS FAQ: Gradient, Search, Budgets and Ownership

### Q65.1. When should I choose `lbfgs` instead of OLS or Ridge?

Use the specialized QR-based regression if the mathematical objective matches it. LBFGS accepts a caller-defined fixed differentiable scalar objective with a complete gradient. It is useful for nonlinear calibration and smooth regularized losses, not a substitute for matrix rank checks, bound-constrained optimization or L1. See [LBFGS.md](LBFGS.md#lbfgs-purpose).

### Q65.2. Is a non-nil result a proof of a minimum?

No. The computed maximum absolute derivative is within `GradInfTol` in the supplied coordinates. A saddle or maximum may be stationary. A tiny step, low objective change, or exhausted budget is not successful termination. Validate the model and physical units separately.

### Q65.3. Why does a finite callback value still return `ErrObjective` and `ErrNaNInf`?

The entire gradient buffer is prefilled with NaN before each actual invocation. A forgotten coordinate, NaN or infinity remains observable. Write each mathematical derivative, including zero; a finite but incorrect gradient is not automatically detectable. Do not hold callback slices or mutate the borrowed point. Do not change the training set between evaluations.

### Q65.4. How should I choose `Plan`?

All eight fields are mandatory. There is no `DefaultPlan`. History controls retained correction count and memory, `MaxIterations` counts commits, `MaxEvaluations` counts actual calls including the start, and `MaxTrials` counts admitted candidates in one search including cached endpoints. GradInfTol is coordinate-specific; C1/C2 are Wolfe coefficients and MaxStep caps expansion from one. Record the actual values and objective basis. See [domains](LBFGS.md#lbfgs-api).

### Q65.5. What happens if both evaluation and trial budgets are exhausted?

The global gate precedes the local gate, even before checking a candidate for cache reuse. An initially stationary point with MaxEvaluations=1 succeeds with Iterations=0, Evaluations=1, LastStep=0. At a committed stationary point the gradient test precedes another iteration gate. A nonstationary exhausted run returns nil and the relevant error.

### Q65.6. Why can `lo` be greater than `hi` in Zoom?

The endpoints represent roles, not numerical order. The role of `lo` owns its value, gradient and derivative comparison; sorting changes acceptance. In the reversed case retain the correct old `lo` as `hi` before changing `lo`. Never use a derivative/span product for the sign test. [Transition table and manual trace](LBFGS.md#lbfgs-search).

### Q65.7. Why not always accept Armijo decrease or restart with steepest descent?

The contract requires both inclusive strong Wolfe inequalities. Armijo alone does not establish the curvature rule used by BFGS. A computed nonnegative directional derivative yields `ErrDescent`; there is no unrequested restart. Check the analytic gradient and conditioning before changing an explicit plan.

### Q65.8. What is the difference between `ErrNumeric` and `ErrLineSearch`?

`ErrNumeric` means required arithmetic or scale cannot be represented, including positive rho/gamma rounding to zero. `ErrLineSearch` means no admissible representable step was found under the line-search rules, for example a coincident midpoint/origin or exhausted cap/trials. Neither permits use of the last attempted point. A Wolfe-accepted trial may still fail numeric correction admission.

### Q65.9. Does `big.Rat` make the whole optimizer exact?

No. Ordinary dot products use rounded products and Neumaier compensated addition. On range hazards, the complete expression is recomputed from original binary64 inputs and rounded once RN-even; strict zero from nonzero products is also checked. This recovers the dot of `[1e308,1e308,1]` and `[2,-2,1]` as 1. The stored states and usual operations are still binary64. Do not replace affine operation boundaries with always-FMA or silently floor positive scales.

### Q65.10. Can I use log coordinates for positive physical parameters?

Yes, when the model is legitimately reparameterized as an unconstrained smooth problem. Apply the gradient chain rule in the supplied coordinates and validate finite physical transforms. The [thermal example](TUTORIAL.md#lbfgs-foundations) fits positive amplitude/time constant and reports heldout error in physical units. This is not a general constrained solver; do not clip callback points or silently discard invalid trials.

### Q65.11. How do nilability, cancellation and result copies work?

`(*Result)(nil).IsNil()` is true; `(&Result{}).IsNil()` is false, but both uninitialized receivers reject vector access with `ErrNilResult`. Successful vectors are detached, and Point/Gradient return fresh copies. All failures return nil. If the callback returns an error during cancellation, preserve ErrObjective, original cause and observed context error through `errors.Is`; otherwise cancellation precedes finite-output checks. No callback panic recovery or wall-clock latency guarantee.

### Q65.12. How do I budget memory and prove correctness across runs?

The vector payload is bounded by `8*((2*m+8)*d+2*m)` bytes; caller data, exact scratch, runtime overhead and accessor copies are separate. No dense inverse matrix is allocated. Use the same fixed objective and plan for deterministic replay in the same environment. Validate directions with a dense inverse-BFGS oracle after ring wrap, accepted Wolfe inequalities from callback logs, extreme numeric and cancellation cases, and weighted statement coverage of each file. The [regression scenario](../examples/optimizer_regression.go) independently compares same-objective LBFGS/Ridge solutions; a lower training loss or fewer iterations alone is insufficient evidence for model deployment.

<a id="logistic-faq"></a>

## 66. Logistic FAQ: Prior, Stable Gradients and Frozen Probabilities

### Q66.1. When should I use Logistic rather than OLS, Ridge or LBFGS directly?

Use logistic for a single binary event and its Bernoulli probability. OLS and Ridge fit continuous responses with different objectives; they do not turn a fitted value into a calibrated probability. LBFGS is the numerical optimizer, not the statistical model. `logistic.Fit` owns the binary objective, initialization, fixed solver policy and verification. There is no implicit feature preprocessing or model selection.

### Q66.2. Why does a week with no positive events fail without a prior?

An unpenalized intercept can approach infinite magnitude to improve the likelihood with only one observed class. Slope L2 cannot anchor it. `FitL2` returns `ErrSingleClass`; with explicit positive `BalancedPriorMass`, the balanced zero-feature prior anchors a finite intercept and the result records `SingleClass=true`. For four all-zero rows with zero slopes and `a=1`, probability is 0.1, not 0.5. Do not treat this prior as evidence of an observed success or silently select it after a failed fit.

### Q66.3. Why is the denominator n rather than n+a?

Lambda is defined relative to the mean over real observations. Dividing the real and prior loss by `n+a` instead changes the effective slope penalty to `lambda*(1+a/n)` in the intended mean-loss units. The denominator `n+a` is correct in the initial intercept probability only. The intercept is never L2-penalized. See the [objective](LOGISTIC.md#2-statistical-contract).

### Q66.4. My probability is exactly zero or one. Is the model broken?

Not necessarily. A finite large logit may produce a rounded endpoint. Retain `PredictionResult.Logit`; do not recover it from `log(p/(1-p))`, clip the logit, or subtract one from a rounded sigmoid when forming a positive-label derivative. The loss of an incorrect prediction at `abs(z)=1000` is 1000 nats. `ErrNumeric` is reserved for unrepresentable required arithmetic or a failed numerical verification; an endpoint alone is valid.

### Q66.5. Why can Fit return ErrSolver for valid finite input?

Strict convexity in real arithmetic does not guarantee that a finite-step binary64 search meets an absolute `1e-8` coordinate-gradient tolerance. Check `errors.Is(err, logistic.ErrSolver)` and the joined LBFGS/context/callback cause. Large feature scales may produce poorly conditioned directions, range failures or search-budget exhaustion. Use a separately justified fit-only feature transform and keep the same transformed inference coordinates. No partial model or fallback probability is published.

### Q66.6. Can I add a constant column, use a zero Plan, or set my own solver?

Do not add the intercept column: it is implicit and unpenalized, whereas supplied feature columns are slopes. The zero Plan is invalid because positive L2 is mandatory. Use `FitL2` only for an explicit no-prior fit or `Fit` for complete policy. The solver profile is fixed; no custom solver, hidden defaults, or arbitrary-coefficient constructor is exposed. Resource admission precedes slice length access; malformed labels and features precede the single-class check.

### Q66.7. How do I share the model safely, and is IsNil a readiness check?

`(*Model)(nil).IsNil()` is true; `(&Model{}).IsNil()` is false, but both reject coefficient access and inference with `ErrNilModel` (after context admission for inference). A fitted model retains neither X nor Y, and `Coefficients()` returns a fresh copy. Read-only inference is safe across goroutines, with caller-owned rows not mutated during calls. Public result fields are snapshots; concurrent writes require synchronization. `PredictProbability` returns zero with the original error on failure, so check the error before consuming it.

### Q66.8. Does StrictlySeparatedAtFit mean the model is a good classifier?

No. It means both classes are present and every signed training margin is strictly positive at the returned point. It is false for any zero margin or single-class sample. It does not prove held-out accuracy or calibration, and false does not rule out a different separating hyperplane. `GradientInf`, `Objective`, `Iterations` and `Evaluations` describe the verified numerical fit, not future performance.

### Q66.9. Can I replace my legacy scaling or V23 Newton implementation immediately?

Not without a controlled comparison. A legacy zero-column policy at population scale `<=1e-12` differs from `stats.UnitScaleConstant`, which maps a novel value to `x-trainingMean`. Keep the prior and external post-fit mixture separate. When the old objective equals `n*J`, compare gradient norms in matched units, identical admitted rows, frozen transforms, probability deltas and threshold crossings at 0.5 and 0.6. Do not overwrite historical pins or substitute synthetic Newton evidence for application reproduction. Preserve the existing small-matrix Newton if migration offers no verified benefit.

### Q66.10. How do I assess probability quality without leakage?

Admit only matured training labels. Save frozen probabilities before later labels become known, and use a baseline derived from training. Compare paired Brier/reliability on the same later score cohort with `forecastscore.ScoreBinary`; inspect `Defined`, `Paired` and `Included`. The separate [isotonic map](ISOTONIC.md) needs its own later disjoint window before final evaluation. The [matured execution example](TUTORIAL.md#logistic-foundations) demonstrates a raw-probability audit before optional post-fit calibration. A financial or execution decision requires separate evidence.

### Q66.11. What should I measure for a change to this package?

Run the six [package examples](../ml/logistic/example_test.go), independent Newton and bisection tests, extreme-logit regressions, ordered validation, cancellation, and race checks. The fixed-profile ordinary fit uses linear-in-feature workspace, not a dense Hessian. Measure `evaluations/op`, gradient ranges, B/op and allocs/op on the same design. Rare rational replay costs extra variable-precision work. See [verification commands](LOGISTIC.md#10-verification-and-performance-workflow) and enforce weighted statement coverage per executable file.

<a id="gbdt-faq"></a>

## 67. GBDT FAQ: Leakage, Numerical Tails and Exact Split Ordering

### Q67.1. When should GBDT compete with logistic?

Both predict one binary event. GBDT admits nonlinear conditional splits; logistic has an affine logit and a distinct mean-loss penalty. Compare them with a frozen training-frequency baseline and the existing decision rule on a common matured cohort. Tune plans inside earlier windows, never by final Brier or realized return. A pure symmetric XOR may have zero first gain, so the specified greedy GBDT cannot promise to recover every interaction.

### Q67.2. May I build quantiles before splitting the data?

No. Candidate cuts are observed training order statistics, not interpolated percentiles from the entire dataset. Fit each chronological window independently; inference follows the frozen raw thresholds, equality left. Missing features and immature targets need caller-owned readiness/availability evidence. An unknown outcome must not be encoded as zero.

### Q67.3. Why does a probability of exactly one still have a nonzero derivative?

At z=40 the large sigmoid tail rounds to one. Compute g=-sigmoid(-z) for y=1 and h=sigmoid(z)*sigmoid(-z); both retain the small tail (about 4.248e-18). Softplus of the label-oriented margin gives stable loss without log(0). Extreme underflow beyond representability is not an epsilon clip. `Loss` includes every round without Lambda and may increase.

### Q67.4. How do I budget, cancel and inspect a model?

`Plan` has no defaults. Depth is 1..4, Bins 2..256, Lambda>0, 0<LearnRate<=1; all numeric settings must be finite. Reserve Rounds*(2^(Depth+1)-1) nodes even for a constant column. A failed call returns nil, preserving its sentinel or context error. Model metadata and Node snapshots do not allocate or expose mutable storage. Zero Model rejects prediction, but a valid model accepts a zero-row empty batch. Result IsNil checks pointer presence only. A single column sort is noninterruptible; no hard cancellation deadline is promised.

### Q67.5. Why use two oracle tiers?

The old default ordered oracle executes 17,590,392 fits. It now requires the package-specific `-args -gbdt.exhaustive` flag; normal CI runs small ordered, multiset and multi-round independent oracles, including race tests. Do not remove the extended domain or use it to measure training throughput. See [GBDT verification](GBDT.md#verification). Use weighted operator counts per file and package, never a rounded coverage percentage.

### Q67.6. Does a high probability imply a fill or an admissible new regime?

No. Report observed quantity, failed and missed admissions, unknown outcomes and coverage separately. Test-only extremes must not change fitted state, but calibration can still fail under drift or sensor disagreement. A previously constant feature changing can be an operational rejection even if the tree ignores it. A displayed-depth simulation is not an exchange-confirmed fill.

---

<a id="isotonic-faq"></a>

## 68. Isotonic FAQ: Exact Plateaus, Range Policies and Held-Out Evidence

### Q68.1. Is isotonic another classifier?

No. It fits a nondecreasing map of a frozen scalar score; it neither learns features nor infers score orientation. Use logistic or GBDT for classification. Isotonic needs its own disjoint cohort with mature binary outcomes. A one-block fit is valid; it may signal reversed orientation, weak ranking or insufficient data. Check independent evidence before reversing a score or choosing a new model.

### Q68.2. Why are there two blocks with equal displayed probabilities?

The internal order is rational P/T, not float64. At k=2^40, k/(2k+1) and (k+1)/(2k+3) differ exactly although their rounded values coincide. PAVA uses `bits.Mul64` cross-products; equal exact fractions merge, but equal rounded frequencies do not. Group repeated Score values before any comparison. Both zero signs are one score; subnormals remain distinct.

### Q68.3. What do the two indices and Outside mean?

Inside an inclusive plateau the indices agree. In a strict gap they refer to its left and right supporting plateaus even for StepLeft. `Linear` uses exact rational endpoint arithmetic; `PredictLinear` and `PredictStepLeft` fix only the interpolation. With `Reject`, outside-domain scores return `ErrOutOfRange`; with `Clamp`, they return the nearest frequency and `Outside=true`. Track the number of outside requests over all issued queries. Do not treat a clamped probability as evidence of calibrated behavior in an unseen region.

### Q68.4. How do I deal with count limits and nil results?

Counts are positive integer multiplicities bounded by 2^53, including their sum. An invalid individual count is `ErrWeight`; exhausted aggregate, row or byte budget is `ErrResource`. Classify through `errors.Is`. `IsNil()` is pointer presence only: a non-nil zero `FitResult` still rejects data access. `Blocks()` returns a detached slice; do not fetch it on every prediction. All concurrent read queries are safe on a successfully fitted model.

### Q68.5. Why can log loss be infinite when Brier looks good?

A valid fitted plateau can have probability zero or one. A contrary outcome yields +Inf in strict log loss, not a finite epsilon-clipped surrogate. Report this explicitly. `forecastscore` owns paired Brier/Gain/ECE and common-cohort coverage, not strict log loss. The caller evaluates log loss on that same `Included` mask with `-log(p)` or `-log1p(-p)` by label.

### Q68.6. How do I verify a change without weakening the contract?

Run all external tests, including the grouped partition oracle through ten knots, near-equal exact fractions, extreme rational interpolation, cancellation and detached capacity checks. Use statement-weighted coverage per file and package, and `go test -race ./ml/isotonic`. See [the guide](ISOTONIC.md) and [tutorial](TUTORIAL.md#isotonic-foundations). No test-only production method, float frequency comparison, hidden clipping or signed narrowing of counts belongs in this kernel.

---

<a id="competingrisk-faq"></a>

## 69. CompetingRisk FAQ: Cohort Support and Right Censoring

### Q69.1. Why not one minus Kaplan–Meier?

Treating the competing event as censoring estimates a different quantity. Aalen–Johansen removes both causes from the common survival transition. Both event increments use the same pre-event survival; same-time censors remain in the denominator until events have been processed.

### Q69.2. Does loss of observation establish that no event occurred by H?

No. A censor proves follow-up only through its last confirmed tick. Administrative timeout proves neither event through the fixed horizon and is a valid negative binary target. Loss is not a negative binary label; Pending and Ambiguous need separate accounting. Never use a later recovered observation to extend the confirmed prefix.

### Q69.3. Can I query beyond the last observed time, or compare final points?

`At` and `EstimateAt` report unavailable support even after complete absorption; `EstimateFinal` returns the last observed point, not a common horizon. Before the first point, a nonnegative supported query returns the initial event-free state. Group counts belong to their stored witness time. Compare cohorts at a shared supported horizon.

### Q69.4. Is a small residual or an ambiguity scenario a confidence interval?

Neither. The residual tolerance only detects numerical failure. The two ambiguity scenarios investigate alternate outcome classification. Fixed-denominator possible-event bounds describe unresolved observed frequencies, not statistical confidence intervals. Conditional independent censoring is an interpretation assumption; losses associated with turbulence can invalidate it.

### Q69.5. How do I combine FirstPassage, WalkForward and CompetingRisk?

Retain one planned episode per ID, apply common calendar maturity before inspecting winners and preserve uncertainty. Normalize the last confirmed prefix to the common duration grid. Binary score admission and CIF admission are different: do not remove known censor histories merely because BinaryLabel is invalid. The [event cohort audit](../examples/event_cohort.go) reports gaps and risk support by source and regime, and demonstrates a ranking reversal that blocks automatic deployment. See [guide](COMPETINGRISK.md) and [tutorial](TUTORIAL.md#competingrisk-foundations).

---

<a id="tailrisk-faq"></a>

## 70. TailRisk FAQ: Exact Boundary Mass and Safe Reporting

### Q70.1. Why can VaR be zero while ES is positive?

VaR is the exact ascending rank, not a tail average. The prescribed worst mass can include both positive losses and some of the zero atom. Keep genuine observed zeros in the denominator; a no-claim exposure is not missing data. The 32-policy example gives VaR 0 and ES 300000 cents at 95%.

### Q70.2. Why not average losses strictly above VaR?

That averages a different mass. At `[0,0,10,10]` and 3/4, there are no strict exceedances, but ES is 10. At `[1,2,3,10]` and 5/8, exact ES is 23/3 rather than 10. The full report supplies both T and B in subunits of size 1/b.

### Q70.3. Which facade should I call?

Use `Compute` for explicit rational confidence, `Compute95` or `Compute99` for complete preset reports. `ComputeVaR` and `ComputeRoundedES` return a scalar, definition flag and error; both execute the full canonical operation. Use a full report for exact comparisons, serialization or both risk measures. Check error before Defined. IsNil checks only pointer presence.

### Q70.4. Can I use rounded ES to check an exact monetary limit?

No. Decode ESNumerator/ESDenominator as a rational and compare to the limit in the original unit. Above 2^53, adjacent int64 losses may round alike, and exact MaxInt64 can round to 2^63. VaR remains exact int64; do not clamp either value or sort float64 losses. Reject MinInt64 before negating net PnL in the caller.

### Q70.5. Does a defined report authorize a larger risk budget?

No. Mathematical definition requires only a nonempty valid cohort. Report the effective tail mass, source cutoff, unit, unresolved outcomes, horizon and externally chosen admission criteria. At N=71 and 95%, 3.55 observations are in the tail; at N=2, only 0.10. Retain chronological marks for drawdown and never average weekly VaR/ES. See [guide](TAILRISK.md), [tutorial](TUTORIAL.md#tailrisk-foundations) and [checked scenario](../examples/closed_cycle_risk.go).

---

<a id="rv-faq"></a>

## 71. RV FAQ: Exact Rounding, Gaps and Observed Risk

### Q71.1. Why can Variance be zero and Volatility positive?

They round independently from exact A. For [SmallestNonzeroFloat64,0], A rounds to +0 but its root equals the minimum positive subnormal. Replacing the root with math.Sqrt(Variance) changes the contract. Likewise, equal rounded A and B do not imply an exactly zero PositiveExcess.

### Q71.2. Should bipower be capped by realized variance?

No. The fixed c is exactly 0x1.921fb54442d18p+0 and multiplies the internal adjacent-product sum once. For [1,1,1], A=3 and B=2c>3; J=+0. Do not add a W/(W-1) correction or annualization silently. PositiveExcess is not a statistical jump detector.

### Q71.3. Can I drop missing rows or recover from the previous close?

No. Keep the full grid even on gaps and resets. A missing price invalidates the two adjacent return intervals. Reset clears history before its valid row, which starts at Count=1. Consult Status, not numeric zeros. EndNS is scheduled time, not release or arrival time.

### Q71.4. Why does ComputeAt fail because of a later row?

It is a full Compute projection. The complete input scan precedes arithmetic; a late ErrGrid can beat an early ErrOverflow. At and Last on an already computed result are O(1); ComputeAt and ComputeLast are O(n) with full temporary output. Last returns the final scheduled point, including Gap or Warmup. Nil receivers return ErrNilResult, empty results ErrIndex.

### Q71.5. What happens with Window=MaxInt?

It is legal. If W exceeds n, the full pre-scan still runs, but only status and coordinate calculation is needed. No W-sized buffer or W*CadenceNS multiplication exists. The scheduled row limit is MaxRows; at that limit 56 MiB is the amd64 Point payload, not a total allocation or latency guarantee.

### Q71.6. Is realized variation a forecast or additional conditional risk?

No. GJR-GARCH models conditional return variance; RV measures observed returns. Use separate, time-aligned features, not an additive double count. Evaluate frozen forecasts against the next disjoint mature window on a common cohort. Report coverage and use predeclared independent calendar blocks. Insufficient data means insufficient evidence, not a positive or negative economic conclusion. See [RV.md](RV.md), [tutorial](TUTORIAL.md#rv-foundations) and [realized_regime](../examples/realized_regime.go).

---

<a id="kalman-faq"></a>

## 72. Kalman FAQ: Masks, Conditioning, Joseph Form and Replay

### Q72.1. Can I omit H, R or Z if all channels are missing?

No. Every Frame field is required; p is the scheduled channel count, not the observed count. Full R must be finite, symmetric and SPD, and hidden Z must be finite. Valid=false omits correction, not the transition. Valid=true with Z=0 is a real measurement. The prediction-only result has Updated=false, four nil diagnostic slices and Condition1=0.

### Q72.2. Is NoiseFactor Q or a standard deviation? Why is R different?

NoiseFactor is G, with Q=GG^T; G may be rank deficient. R is the actual full measurement covariance, not its factor. With one channel, supply R as variance and G as the process factor. StartScalar and StepScalar adapt explicit scalar values to the canonical Start/Step calls; they add no defaults or solver.

### Q72.3. Why does an SPD covariance sometimes still fail?

MATRIX uses finite binary64 factorization and a condition diagnostic, so extreme scales can fail its representability contract. Preserve ErrCovariance or ErrInnovation and the matrix cause using errors.Is; ErrNumeric also marks range failure. A successful innovation solve with Condition1 strictly above MaxCondition1 fails with ErrCondition. Equality of the returned estimate to the threshold is permitted. Never silently add jitter, drop channels or change Q/R.

### Q72.4. Why not use the shorter subtractive covariance update?

The Joseph form is (AP)A^T+(KR)K^T with A=I-KH. In binary64 the alternative subtraction can destroy symmetry or positive definiteness. Kalman evaluates one triangle and mirrors it, then checks SPD. Range hazards trigger rational replay of the affected expression; the ordinary path is compensated, not exact.

### Q72.5. Can I skip a failed frame, or mutate a snapshot to fix the state?

No implicit skip/reset exists. A failed Step returns nil and leaves the previous state unchanged. Repair the external cause and retry the same next index; use Start only for a separately admitted initialization. Snapshot arrays are detached. Validate external model, clock, parameter and source identity before restoration. IsNil checks pointer nilness, not readiness; Result is canonical.

### Q72.6. Does lower dynamic-beta RMS prove a tradable hedge?

No. Fit the baseline on eligible past rows and freeze the regime/noise policy before testing. Compare issued beta(t) on common matured next-interval residuals, never using future BTC for the update. Report missing decisions, regime errors, turnover and costs. See [guide](KALMAN.md), [tutorial](TUTORIAL.md#kalman-foundations) and [checked scenario](../examples/causal_beta.go).

---

<a id="conformal-faq"></a>

## 73. Conformal FAQ: Exact Ranks, Bounds and Abstention

### Q73.1. Is a conformal interval a confidence interval for the regression mean?

No. It expands frozen predictions for a future outcome, under a marginal coverage theorem when the scores are exchangeable. It does not quantify uncertainty of fitted coefficients or guarantee conditional coverage for a particular x, selected trade or calendar week. It is not isotonic binary probability calibration.

### Q73.2. Why is Finite=false successful, and why is Radius zero?

At k=n+1, the requested finite order statistic does not exist. Fit still validates all rows and arithmetic and returns a valid Calibration, inactive +0 radius, Below=n and Equal=0. Apply validates every prediction but returns nil Intervals with Count preserved. A finite zero radius is a different state. Plan.Rank previews feasibility; for alpha=1/100, at least 99 admitted observations are necessary, not sufficient for statistical adequacy. Never use the maximum residual as a fallback.

### Q73.3. Why not use float64 alpha, signed CQR or always call Nextafter?

The exact uint64 quotient/remainder rank handles unreduced fractions and avoids a one-rank error near MaxRowsLimit. Nonnegative scores forbid narrowing; calculate only the violated difference. TwoSum detects which rounded sum was inward, and Nextafter is used only in that direction. Exact sums need no correction; any nonfinite intermediate or corrected endpoint is ErrNumeric, not Finite=false. The signed count and destination checks belong at the conversion boundary, not in linter suppressions.

### Q73.4. Why does a later invalid target beat an earlier overflow?

Fit completely validates every row (Base then Target) before scoring; Apply checks every bound before arithmetic. Row limits and byte representability precede input scans. Use errors.Is; row diagnostics retain only index and error identity. Context checks occur at phase boundaries and every 256 rows, with the standard sort bracketed. No partial artifact survives failure.

### Q73.5. Which fields can I mutate, and what does IsNil mean?

The fitted Calibration is a private value snapshot. Changing public FitResult diagnostics or input slices after return does not change its state; replacing Model itself replaces that value. Apply owns detached intervals; At returns values and safely checks nil, availability and bounds. IsNil tests pointer presence, not readiness. Concurrent immutable model reads are safe; concurrent mutation of borrowed slices is not.

### Q73.6. Can I learn alpha on the final test or infer profit from coverage?

No. Freeze training and tuning before the separate mature calibration period, then issue test intervals without future outcomes. Preserve missingness, count coverage on common mature labels before and after selection, report mean/p90 width and refusals; zero entries or broad intervals do not establish a useful policy. Nominal 100 USDT outcomes differ from executed-volume net results. Reconcile costs, fills and open obligations separately. A missing exit is not zero. See [guide](CONFORMAL.md), [tutorial](TUTORIAL.md#conformal-foundations) and [executable examples](../ml/conformal/example_test.go).

<a id="divergence-faq"></a>

## 74. Divergence FAQ: Causal Correspondence and Complete Delivery Groups

### Q74.1. Why did a historical extremum not produce a pair?

Check kind, original leftward index distance, actual availability at the price's delivery and permanent retirement. A feature confirmed mathematically but delivered later is not eligible. A right-hand feature is not eligible even if received early. A later price may consume a newly available feature but cannot revise the past. Read [DIVERGENCE.md](DIVERGENCE.md#3-directional-matching-retirement-and-two-independent-chains).

### Q74.2. Can I join two sessions with a very large MaxSpan?

No. The matcher cannot infer source continuity from sparse extremum indices. Split real gaps, warmup discontinuities and version changes into separate calls without renumbering rows. An unmatched price breaks only its own kind's chain; MaxSpan bounds a comparison, not source continuity. Even a non-signaling or too-distant successful pair becomes the next anchor.

### Q74.3. Why did equality to my threshold produce no event? Why ErrRange instead of no event?

Both amplitude inequalities are strict, including zero thresholds. The comparison uses binary64 differences in each series' own units. Both differences are checked for finiteness before any threshold predicate; subtraction of individually finite extremes can overflow. ErrRange is a failed call with no partial result. Excessive span is a normal anchor reset and does not evaluate differences.

### Q74.4. Is LatestEvent a fresh signal or the whole delivery group?

Neither. MatchResult.LatestEvent is a constant-time projection of the last existing event, or zero,false on nil/empty. MatchLatestEvent runs full Match first. A later miss or ordinary pair can leave the historical witness unchanged. Use all Events in a complete group, preserve price order and deduplicate by stable source/session/revision and second price identity, not KnownAt alone. Check the actual cutoff and caller-owned freshness rule.

### Q74.5. How should I use RSI or ASOF with this package?

RSI provides aligned Values and Valid, not extrema. Detect price and feature extrema independently with complete valid windows via pivots. ASOF uses nanosecond evidence; map actual delivery explicitly to the original closed row grid in the caller. Do not cast timestamps, fill gaps or set AvailableAt=KnownAt without proving receipt. See [confirmed extrema](../examples/confirmed_extrema.go).

### Q74.6. How do I distinguish no matches, no divergence and an error?

Match succeeds with non-nil Pairs and Events; len(Pairs)+Unmatched equals the price count. No events can coexist with full pairing or zero pairing. Every error returns nil; classify with errors.Is. IsNil checks presence only. MatchEvents omits coverage diagnostics. MaxPoints is a combined count limit, not a physical RAM guarantee; output capacity is O(min(p,f)), even without matches.

### Q74.7. How do I evaluate whether the feature is useful?

Keep a separate history/publication adapter, original schedule, actual availability, versions, masks and immutable decisions. Compare the baseline, available feature sampled at price extrema and confirmed pairs on predeclared common episodes; account for delay, missingness, coverage, independent matured targets and net execution costs. Adjacent witnesses may share an anchor. A higher event count or Bullish/Bearish label is not a probability or an execution recommendation. Disable the feature in the application if the registered lag/coverage limits fail or the independent after-cost comparison deteriorates. See the [adapter protocol](DIVERGENCE.md#9-application-adapter-history-publication-and-independent-evaluation) and [tutorial](TUTORIAL.md#divergence-foundations).

---

## Final rule

When in doubt, ask:

```text
What is the mathematical object?
What is the package contract?
What is the deterministic order source?
What sentinel class should failure expose?
Who owns the result?
What does this value mean under this policy?
```

If you cannot answer those questions, the code, test, example, or documentation is not ready.

