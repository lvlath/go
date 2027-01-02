# lvlath - composite scenarios

Each scenario is one self-verifying Go program. Only the two large catalogues have a companion file. The island fixture is self-contained and explicitly engineered. All runnable examples remain flat; package-local `example_test.go`, contract tests and benchmarks remain mandatory.

Use an IDE's Go file run configuration (for a companion, include both files), or run the explicit file list from the module root. The `//go:build ignore` directive avoids multiple `main` declarations in recursive package builds; do not use `-tags ignore` or `go run ./examples`. The default execution prints numerical results, not a success-only summary. `// Output:` denotes an independently calculated complete expected transcript; `// Expected output lines:` denotes exact ordered lines within a longer report. Both are checked by the verifier, and each scenario has internal mathematical invariants. Use `-repeat` to compare the entire stdout of two identical runs.

### Graph and routing

| Scenario | Run from module root | Packages | Operational objective / evidence |
| --- | --- | --- | --- |
| routing | `go run ./examples/dijkstra_network_operations.go ./examples/ukrainian_map_data.go` | bfs, core, dijkstra, matrix | Multimodal route audit; dense cost oracle, parallel/directed witnesses, failover and cutoff |
| grid | `go run ./examples/dijkstra_grid_navigation.go` | bfs, core, dijkstra, gridgraph | Warehouse replanning and island bridge; cost/hops/conversions |
| university | `go run ./examples/core_university_network.go ./examples/university_data.go` | bfs, core, dfs, dijkstra, matrix, stats | Directed authored campus and full knowledge network; exact identities, edge provenance, degree/covariance |
| steiner | `go run ./examples/mst_steiner_networks.go` | core, dijkstra, mst | Chiplet, fiber and emergency mesh; installed cost vs inspection distance |
| infrastructure | `go run ./examples/infrastructure_resilience.go` | bfs, core, dijkstra, flow, matrix | Service graph, incidence/adjacency, spectral residuals and max-flow/min-cut |
| dispatch | `go run ./examples/tsp_medical_dispatch.go` | match, matrix, tsp | Medical drone tour and six-site perfect matching; exact comparison |
| fixtures | `go run ./examples/generated_topology_audit.go` | bfs, builder, core, matrix | Deterministic generated topology; weak component coverage and binary adjacency |
| island_task | `go run ./examples/island_task.go` | bfs, core, dfs | REVIEW - Exact bounded multi-island area under a conversion budget; BFS/DFS component witness |

### Temporal representations and features

| Scenario | Run from module root | Packages | Operational objective / evidence |
| --- | --- | --- | --- |
| alignment | `go run ./examples/dtw_alignment_workflows.go` | dtw, matrix, series | Voice, candle pattern, overflow and exact top-K alignment |
| patterns | `go run ./examples/telemetry_pattern_retrieval.go` | dtw, paa, sax, series, stats, tfsax | Independent telemetry queries; fractional PAA, Euclidean SAX bound, exact versus shortlist research |
| channels | `go run ./examples/causal_channel_monitor.go` | atr, bbands, donchian, ema, keltner, macd, rsi | Causal volatility/momentum features; joint masks, prior range and EMA/ATR parity |
| volume | `go run ./examples/volume_feature_replay.go` | ad, mfi, obv, series, stats | Zero-volume-safe OHLCV features; batch/stream replay |
| structure | `go run ./examples/market_structure_surveillance.go` | atr, candleshape, donchian, doubleturn, fvg, pivots, series | Availability-aligned structure ledger; six-to-two consolidation preserves three independent fixtures, plus integrated OHLC, gap-safe runs and restart checks |
| confirmed_extrema | `go run ./examples/confirmed_extrema.go` | rsi, pivots, divergence | Finalized original rows, RSI readiness, independent strict-window and exact-index checks, first-ready boundary and delayed confirmation replay |
| decision_clock | `go run ./examples/decision_clock.go` | acf, asof, series | Three asynchronous feeds, original readiness slots, contiguous returns, prefix replay and caller-side label maturity |
| clock_evidence | `go run ./examples/clock_evidence.go` | clockbounds, asof, orderbook, forecastscore | Focused W01: two clock epochs, causal offset bounds, two displayed books, future-suffix replay and common matured scores. |

### Models and forecasts

| Scenario | Run from module root | Packages | Operational objective / evidence |
| --- | --- | --- | --- |
| calibration | `go run ./examples/calibration_and_regimes.go` | hmm, matrix, ols, pca, ridge, stats | Sensor calibration, regularization, frozen PCA reconstruction and causal hidden-state inference |
| recurrent | `go run ./examples/masked_recurrent_monitor.go` | lstm, matrix, series, stats | Independent masked sensor sessions; train-only scaler and full/chunk state parity |
| forecast | `go run ./examples/forecast_diagnostics.go` | acf, arima, gjrgarch, pacf, pairedloss, series, stats | Frozen training/holdout demand levels; ACF/PACF, ARIMA forecasts, paired holdout errors and GJR leverage |
| optimizer_regression | `go run ./examples/optimizer_regression.go` | matrix, ridge, lbfgs | Shared origin-constrained ridge objective; independent normal-equation and gradient residual checks |
| optimizer_model_comparison | `go run ./examples/optimizer_model_comparison.go` | forecastscore, walkforward, logistic, ridge, matrix, stats, lbfgs | REVIEW - Same objective, coefficients and stationarity, classified budget failure, held-out probability |
| causal_beta | `go run ./examples/causal_beta.go` | matrix, ols, kalman, pairedloss | Engineered synchronized returns, fixed training-only beta, missing decisions, common matured residuals and turnover |
| realized_regime | `go run ./examples/realized_regime.go` | series, rv, pairedloss | 145 synthetic closes, missing-price adjacency, exact past variation and frozen forecasts on common matured targets |
| adaptive_state_forecasting | `go run ./examples/adaptive_state_forecasting.go` | gjrgarch, kalman, rv, pairedloss, walkforward, ols, matrix, stats, asof, series | REVIEW - Train-boundary frozen beta, prior/posterior, same-interval variance, RV/BPV |
| stress | `go run ./examples/stochastic_stress_ensemble.go` | bootstrap, gbm, jumpdiffusion, montecarlo, rng, stats | Independent path-indexed GBM/Merton scenarios, worker-count parity, historical block resampling |

### Evaluation and reliability

| Scenario | Run from module root | Packages | Operational objective / evidence |
| --- | --- | --- | --- |
| quality | `go run ./examples/forecast_quality_monitor.go` | arima, bootstrap, cusum, pairedloss, series, stats | Frozen candidate, persistence, matured targets, exact fold replay, gap-safe block draws and sequential quality alarms |
| causal_split | `go run ./examples/causal_split_audit.go` | series, walkforward, pairedloss | Original pressure grid, two-phase causal admission, frozen predictions, matched mature loss, manual final pair and gap-safe block eligibility |
| binary_forecast | `go run ./examples/binary_forecast_audit.go` | walkforward, forecastscore, pairedloss | Frozen prior and zero stress on the same 11 pairs, future-label isolation, exact squared/absolute loss and reliability checks |
| calibrated_event_forecast | `go run ./examples/calibrated_event_forecast.go` | firstpassage, forecastscore, pairedloss, walkforward, gbdt, isotonic, logistic, acf, asof, series | REVIEW - Frozen binary forecasts, held-out calibration, exact common scores and future-suffix isolation |
| sampled_event | `go run ./examples/sampled_event_audit.go` | firstpassage, walkforward, forecastscore | Six-outcome reconciliation, causal label maturity, fixed-risk overlap and independently checked common Brier cohort |
| event_cohort | `go run ./examples/event_cohort.go` | firstpassage, walkforward, competingrisk | Fixed maturity, gap diagnostics, unknown bounds and sensitivity across independent source versions |
| competing_event_survival | `go run ./examples/competing_event_survival.go` | competingrisk, firstpassage, forecastscore, walkforward, asof, series | REVIEW - Six outcomes, delayed proof, fixed risk, tied CIF/censor oracle |
| shift_monitor | `go run ./examples/shift_monitor.go` | asof, information, forecastscore, cusum | All scheduled status counts, common-ready feature counts, matured Brier cohort, original-index loss mask and three frozen diagnostic policies |
| uncertainty_monitor | `go run ./examples/uncertainty_monitor.go` | walkforward, ridge, matrix, conformal | Synthetic chronological regression audit; frozen forecasts, mature calibration, exact ranks, coverage, width, refusals and missing outcomes |
| forecast_reliability_monitor | `go run ./examples/forecast_reliability_monitor.go` | forecastscore, pairedloss, walkforward, conformal, ridge, information, matrix, asof, cusum, series | REVIEW - Issue-only predictions, exact radius, abstention, coverage, frozen drift policies |

### Liquidity and accounting

| Scenario | Run from module root | Packages | Operational objective / evidence |
| --- | --- | --- | --- |
| execution | `go run ./examples/execution_tape_audit.go` | cvd, fvg, series, sessionlevels, volumeprofile, vwap | Trade tape coverage, exact volume profile/CVD/VWAP, previous-session and confirmed gaps |
| book_execution | `go run ./examples/book_execution.go` | orderbook, sweep, asof, impact | Separate modeled and confirmed evidence, 1/15/60-second horizon attribution, independent exact witnesses and future-suffix isolation |
| intent_cost | `go run ./examples/intent_cost.go` | Focused: orderbook, sweep, impact, shortfall | Synthetic fixed-quantity cost, late confirmation and fee masks |
| liquidity_execution_audit | `go run ./examples/liquidity_execution_audit.go` | tailrisk, sweep, cvd, impact, orderbook, volumeprofile, vwap, asof | REVIEW - Independent depth, tape and confirmed fills; exact risk and cut partitions |
| portfolio | `go run ./examples/portfolio_risk_audit.go` | drawdown, profitfactor, series, sharpe, sortino, stats, tailrisk | Cashflow-free NAV and closed-cycle reconciliation; independent Sharpe/Sortino moments and exact empirical tail loss |
| closed_cycle_risk | `go run ./examples/closed_cycle_risk.go` | drawdown, profitfactor, tailrisk | Separate closed-cycle and full-capital-period losses, fractional boundary ES, unrecovered drawdown |

## Review and retirement policy

The manifest owns registered scenarios, companion files and explicit review candidates. A missing registered file or orphan is an admission failure. `-list` checks structure and prints statuses. A strict run that includes a pending candidate fails before execution. `-review -only NAME` executes a pending candidate twice, checks its internal assertions and byte-identical nontrivial stdout, but does not create a golden or certify release readiness. After source review, record the independently checked full output and remove the explicit review marker. A selected canonical scenario may still run independently after inventory admission.

## Consolidated structural and forecast evidence

The two new programs retain the original six fixture/check sequences as independent sub-audits. Structure keeps the 24-price pivot ledger, 55-close DoubleTurn replay and 12-bar morphology; a separately described engineered OHLC stream joins their availability rules with FVG, ATR and previous Donchian. Quality keeps the 15-slot CUSUM, 12-row return and 22-row basis-point loss fixtures; its independent demand-level workflow freezes ARIMA parameters, calibrates only on prior matured losses, scores common targets, merges disjoint folds and samples contiguous valid runs without crossing gaps. Coverage gates and alarms are evidence, not orders or claims of predictive significance.

## Verification and Playground

```sh
go run ./examples/verify.go -list
go run ./examples/verify.go -only university
go run ./examples/verify.go -review -only calibrated_event_forecast
go run ./examples/verify.go
go run ./examples/verify.go -race
go run ./examples/verify.go -repeat
```

`-timeout` is an operational watchdog, not an algorithm cancellation test. Full reports are the default; the historical `-v` remains compatible. `-repeat` compares full stdout byte-for-byte; `-race` runs race-instrumented scenarios. A failed invariant, compilation failure, timeout or output mismatch exits nonzero. New scenarios require a complete deterministic `// Output:`. Profiles are Focused (3-5 direct algorithm imports), Integrated (6-10) and Research (3-10 with a stated research objective). Existing 3-7 programs and selected-line exceptions are migration debt, not templates. The verifier discovers every main via Go AST, rejects orphan files and requires all algorithm packages across the suite. `-list` checks inventory without executing algorithms. `-review` is not a release gate; pending candidates never silently pass strict verification. No live API, secrets or external CSV are required. Engineered data are not live exchange evidence. Preserve old fixtures and checks until a replacement has passed its integration gates.

For the Playground, paste a single standalone source file. The separate portable-source archive combines the two companion datasets with their programs without changing the repository layout. Go's public module proxy must expose a revision containing the APIs; the Playground toolchain, source size and execution limits may prevent some runs, particularly the large university fixture. Do not publish a Playground share link until the actual run succeeds. This bundle does not claim live Playground verification.

## Interactive university explorer

```sh
# Default report for Satoru Gojo, both graph scopes.
go run ./examples/core_university_network.go ./examples/university_data.go
# Select a different person and target. Names may contain spaces.
go run ./examples/core_university_network.go ./examples/university_data.go -person "Nikola Tesla" -target "Albert Einstein" -scope full
# Search names and aliases.
go run ./examples/core_university_network.go ./examples/university_data.go -find Tesla
# Repeated reports, search with ? fragment, exit with quit or an empty line.
go run ./examples/core_university_network.go ./examples/university_data.go -scope campus -interactive
# Optional all-source BFS; maximum finite shortest-path distance across components.
go run ./examples/core_university_network.go ./examples/university_data.go -scope campus -diameter
```

The data are an authored crossover fixture, not a historical social network.
Each individual directed observation is shown with original ID, context,
reason, peer group and academic role. Ratings 1-3 are scenario rivalry/enemy,
4-6 mixed/critical respect, 7-10 alliance/friend. Extrema retain all tied
identities; no positive/negative category is inferred when no admitted score
exists. Incoming and outgoing reports are distinct. Reciprocal reports use
observed ranges; conflicting parallel contexts are not averaged away. Mutual
strong alliance requires **every** observation in both directions to be >=7;
mutual rivalry requires every observation to be <=3. The conservative scores
are respectively min of the two minima and max of the two maxima.

The weighted affinity graph (1-10), directed zero-weight hop view, separate
positive-cost graph (`11-strength`) and undirected handshake projection answer
different questions. The latter deduplicates unordered neighbor pairs without
inferring friendship. The longest reported chain is the **farthest shortest
path**, not a longest simple path. `-diameter` explicitly computes the global
maximum finite undirected shortest distance over all sources (O(V(V+E)) BFS
work before deterministic ordering overhead). The default per-person report
uses only single-source traversals. Isolated and outside-scope identities are
reported without invented links. An explicit target may be unreachable.

## Data policies

The original 557 transport records (334 road, 200 rail, 23 air) are historical fixtures, not current travel information. Route costs use exact integer tenths of a kilometre. The supplied university catalogue contains 724 active cards, 86 reference-only nodes and 1350 ordered relation rows, including 411 campus relations on 87 vertices. Each row preserves original context and strength; reverse affinities are not duplicates. `11-strength` is a separate positive routing cost. A hop projection uses `core.UnweightedView` and preserves original IDs. Descriptions and faculty roles are authored; `Time` is an era tag, not a uniformly comparable life date. See the dataset audit for remaining provenance limits.

## Release gate

Use the selected source revision and its declared Go toolchain. Run the full verifier and repository gates before release; a passed selected scenario does not establish that the full library passes. Historical verification reports for earlier revisions are not current CI evidence.
