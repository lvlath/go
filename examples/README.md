# lvlath - composite scenarios

Each scenario is one self-verifying Go program. Only the two large catalogues have a companion file. All runnable examples remain flat; package-local `example_test.go`, contract tests and benchmarks remain mandatory.

Use an IDE's Go file run configuration (for a companion, include both files), or run the explicit file list from the module root. The `//go:build ignore` directive avoids multiple `main` declarations in recursive package builds; do not use `-tags ignore` or `go run ./examples`. The default execution prints numerical results, not a success-only summary. `// Output:` denotes an independently calculated complete expected transcript; `// Expected output lines:` denotes exact ordered lines within a longer report. Both are checked by the verifier, and each scenario has internal mathematical invariants. Use `-repeat` to compare the entire stdout of two identical runs.

| Scenario | Run from module root | Packages | Operational objective / evidence |
| --- | --- | --- | --- |
| routing | `go run ./examples/dijkstra_network_operations.go ./examples/ukrainian_map_data.go` | bfs, core, dijkstra, matrix | Multimodal route audit; dense cost oracle, parallel/directed witnesses, failover and cutoff |
| grid | `go run ./examples/dijkstra_grid_navigation.go` | bfs, core, dijkstra, gridgraph | Warehouse replanning and island bridge; cost/hops/conversions |
| university | `go run ./examples/core_university_network.go ./examples/university_data.go` | bfs, core, dfs, dijkstra, matrix, stats | Directed authored campus and full knowledge network; exact identities, edge provenance, degree/covariance |
| steiner | `go run ./examples/mst_steiner_networks.go` | core, dijkstra, mst | Chiplet, fiber and emergency mesh; installed cost vs inspection distance |
| alignment | `go run ./examples/dtw_alignment_workflows.go` | dtw, matrix, series | Voice, candle pattern, overflow and exact top-K alignment |
| infrastructure | `go run ./examples/infrastructure_resilience.go` | bfs, core, dijkstra, flow, matrix | Service graph, incidence/adjacency, spectral residuals and max-flow/min-cut |
| dispatch | `go run ./examples/tsp_medical_dispatch.go` | match, matrix, tsp | Medical drone tour and six-site perfect matching; exact comparison |
| portfolio | `go run ./examples/portfolio_risk_audit.go` | drawdown, profitfactor, series, sharpe, sortino, stats | Cashflow-free NAV and closed-cycle reconciliation; independent Sharpe/Sortino moments |
| execution | `go run ./examples/execution_tape_audit.go` | cvd, fvg, series, sessionlevels, volumeprofile, vwap | Trade tape coverage, exact volume profile/CVD/VWAP, previous-session and confirmed gaps |
| pivots | `go run ./examples/pivots_causal_replay.go` | pivots | Confirmed swing ledger, independent window checks, masked gaps and JSON restart |
| doubleturn | `go run ./examples/doubleturn_scenario_surveillance.go` | doubleturn, pivots | Confirmed neckline crossings, inclusive wait, masked reset, exact event checks and JSON replay; [guide](../docs/DOUBLETURN.md) |
| candleshape | `go run ./examples/candleshape_morphology_audit.go` | candleshape | Closed-bar morphology, missing/flat accounting, independent candidate indices, scalar/series and every split boundary; [guide](../docs/CANDLESHAPE.md) |
| cusum | `go run ./examples/cusum_scenario.go` | cusum | Frozen return baseline, masked gap and checkpoint, independently calculated event scores, scalar/batch/chunk parity; [guide](../docs/CUSUM.md) |
| channels | `go run ./examples/causal_channel_monitor.go` | atr, bbands, donchian, ema, keltner, macd, rsi | Causal volatility/momentum features; joint masks, prior range and EMA/ATR parity |
| volume | `go run ./examples/volume_feature_replay.go` | ad, mfi, obv, series, stats | Zero-volume-safe OHLCV features; batch/stream replay |
| patterns | `go run ./examples/telemetry_pattern_retrieval.go` | dtw, paa, sax, series, stats, tfsax | Independent telemetry queries; fractional PAA, Euclidean SAX bound, exact versus shortlist research |
| forecast | `go run ./examples/forecast_diagnostics.go` | acf, arima, gjrgarch, pacf, series, stats | Frozen training/holdout demand levels; ACF/PACF, ARIMA forecasts and GJR leverage |
| calibration | `go run ./examples/calibration_and_regimes.go` | hmm, matrix, ols, pca, ridge, stats | Sensor calibration, regularization, frozen PCA reconstruction and causal hidden-state inference |
| recurrent | `go run ./examples/masked_recurrent_monitor.go` | lstm, matrix, series, stats | Independent masked sensor sessions; train-only scaler and full/chunk state parity |
| stress | `go run ./examples/stochastic_stress_ensemble.go` | bootstrap, gbm, jumpdiffusion, montecarlo, rng, stats | Independent path-indexed GBM/Merton scenarios, worker-count parity, historical block resampling |
| fixtures | `go run ./examples/generated_topology_audit.go` | bfs, builder, core, matrix | Deterministic generated topology; weak component coverage and binary adjacency |

## Verification and Playground

```sh
go run ./examples/verify.go -list
go run ./examples/verify.go -only university
go run ./examples/verify.go
go run ./examples/verify.go -race
go run ./examples/verify.go -repeat
```

`-timeout` is an operational watchdog, not an algorithm cancellation test. The complete report is now the default; the historical `-v` flag is accepted for compatibility and does not suppress it. `-repeat` compares full stdout byte-for-byte across identical runs on the same environment. A failed invariant, compilation failure, timeout or output mismatch exits nonzero. Exact golden output is supplied for portfolio and execution reports, calculated independently; other programs contain exact selected lines, not invented full transcripts. No real-time API, secrets or external CSV are required. Large input data and engineered models are not live exchange evidence or fitted strategies.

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
reason, peer group and academic role. Ratings 1–3 are scenario rivalry/enemy,
4–6 mixed/critical respect, 7–10 alliance/friend. Extrema retain all tied
identities; no positive/negative category is inferred when no admitted score
exists. Incoming and outgoing reports are distinct. Reciprocal reports use
observed ranges; conflicting parallel contexts are not averaged away. Mutual
strong alliance requires **every** observation in both directions to be >=7;
mutual rivalry requires every observation to be <=3. The conservative scores
are respectively min of the two minima and max of the two maxima.

The weighted affinity graph (1–10), directed zero-weight hop view, separate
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
