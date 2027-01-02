<!-- SPDX-License-Identifier: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran -->
<a id="package-layout---ten-domain-families"></a>

# Package layout - eleven domain families

**Status:** grouped layout implemented on `main` by [the architecture merge](https://github.com/lvlath/go/commit/01a72abbc76614f854b81efc60823d4540d507bf) and extended with `optim/lbfgs`, `ml/logistic`, `ml/gbdt`, `ml/isotonic`, `evaluation/competingrisk`, `evaluation/tailrisk`, `econometrics/rv`, `econometrics/kalman`, `numeric/information`, `ml/conformal`, `indicators/divergence` and `timeseries/clockbounds`. Current inventory: 74 algorithm packages, one module and eleven objective-based domain directories. The root package documentation is not counted as an algorithm package. This establishes source layout, not certification of every migration test or of downstream release compatibility.

The classification is about discoverability and mathematical responsibility, not dependency layering. Import the algorithm itself; a family directory contains a navigation README, not an aggregate Go API. See [composition maps](PACKAGE_COMPOSITION.md) for actual and caller-side use.

## Family map

| Domain directory | Packages | Mathematical responsibility |
| --- | --- | --- |
| `graph/` (10) | `core`, `builder`, `gridgraph`, `bfs`, `dfs`, `dijkstra`, `mst`, `flow`, `match`, `tsp` | Topology, traversal, path costs, spanning structures, flows, matching, tours. |
| `numeric/` (3) | `matrix`, `stats`, `information` | Dense representations, factorization, solves, SVD, stable moments, fitted scaling and discrete distribution comparison. |
| `timeseries/` (11) | `series`, `asof`, `clockbounds`, `acf`, `pacf`, `paa`, `sax`, `dtw`, `tfsax`, `pivots`, `cusum` | Clock-offset evidence, grid validation, causal transforms, dependence, representation, alignment, confirmed extrema and mean-shift alarms. |
| `ml/` (8) | `ols`, `ridge`, `logistic`, `gbdt`, `isotonic`, `conformal`, `pca`, `lstm` | Fitted linear regression and binary models, monotone binary calibration, conformal regression intervals, PCA and frozen recurrent inference. |
| `stochastic/` (5) | `rng`, `bootstrap`, `montecarlo`, `gbm`, `jumpdiffusion` | Reproducible random streams, index resampling, simulation drivers and process paths. |
| `econometrics/` (5) | `hmm`, `arima`, `gjrgarch`, `rv`, `kalman` | Hidden state, conditional forecasts, asymmetric conditional variance, observed variation and linear state estimation. |
| `indicators/` (11) | `ema`, `rsi`, `macd`, `atr`, `bbands`, `keltner`, `donchian`, `mfi`, `obv`, `ad`, `divergence` | Causal price, range, momentum and candle-volume transforms and causal confirmed-extrema matching. |
| `market/` (9) | `vwap`, `cvd`, `volumeprofile`, `orderbook`, `impact`, `sessionlevels`, `candleshape`, `fvg`, `doubleturn` | Bar geometry, session levels, executed volume, displayed order books, confirmed execution attribution and confirmed market-structure events. |
| `evaluation/` (10) | `drawdown`, `sharpe`, `sortino`, `profitfactor`, `pairedloss`, `walkforward`, `forecastscore`, `firstpassage`, `competingrisk`, `tailrisk` | Sampled equity risk, risk-adjusted returns, realized trade-cycle performance, chronological admission, paired absolute loss, binary probability scoring, sampled competing-event labeling, competing-risk cohort incidence and exact empirical tail risk. |
| `optim/` (1) | `lbfgs` | General smooth unconstrained minimization; caller-owned objective and analytic gradient. |
| `execution/` (2) | `sweep`, `shortfall` | Static visible-depth feasibility and exact fixed-quantity comparative execution cost. |

## Current physical tree

```text
lvlath/go/
│
├── graph/          (10)           # Topology, routing, capacity and discrete optimization
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── core/                      # Deterministic graph substrate, capabilities and stable edge IDs
│   │   └── doc.go                 # Representative package-level API contract
│   ├── builder/                   # Deterministic graph and numerical fixtures
│   ├── gridgraph/                 # 2D lattice connectivity, island analysis and graph conversion
│   ├── bfs/                       # Unweighted hop paths and weak components
│   ├── dfs/                       # Depth-first forests, finish order, cycle witnesses and topological sort
│   ├── dijkstra/                  # Full SSSP and target Dijkstra / bidirectional / consistent A* search
│   ├── mst/                       # Prim/Kruskal MST/MSF, KMB Steiner approximation and covering walks
│   ├── flow/                      # Ford-Fulkerson, Edmonds-Karp, Dinic; residual networks and cuts
│   ├── match/                     # Minimum-weight perfect matching: Blossom and explicit Greedy
│   └── tsp/                       # TSP/ATSP, Christofides, exact solvers and local improvement
│
├── numeric/        (3)            # Dense linear algebra and reusable numerical statistics
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── matrix/                    # Dense algebra, graph adapters, pivoted solves and economy SVD
│   ├── stats/                     # Stable Welford/Chan moments and immutable fitted scaling
│   └── information/               # Exact-count discrete Jensen-Shannon divergence and per-bin evidence
│
├── timeseries/     (11)            # Ordered data, dependence, representation and causal events
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── series/                    # Exact timestamp grids, causal transforms and complete index windows
│   ├── asof/                      # Causal event/availability alignment and revision precedence
│   ├── clockbounds/               # Causal clock-offset envelopes from two-way probes
│   ├── acf/                       # Fixed-window sample autocorrelation with denominator and pair counts
│   ├── pacf/                      # Durbin-Levinson partial autocorrelation and prediction variance
│   ├── paa/                       # Fractional equal-duration aggregation with exact segment geometry
│   ├── sax/                       # Symbolic PAA words, encoding identity and Euclidean MINDIST
│   ├── dtw/                       # Temporal alignment, bounded outcomes and exact fixed-length search
│   ├── tfsax/                     # Research-only SAX/DTW retrieval audit; no admitted TFSAX encoder
│   ├── pivots/                    # Strict confirmed extrema, Index/KnownAt and stream replay
│   └── cusum/                     # Frozen-baseline mean-shift alarms, gap handling and atomic replay
│
├── ml/             (8)            # Regression, dimensionality reduction and recurrent inference
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── ols/                       # Full-rank pivoted-QR regression and frozen physical coefficients
│   ├── ridge/                     # Positive-Lambda L2 regression via protected augmented QR
│   ├── logistic/                  # Regularized binary probabilities with explicit balanced prior
│   ├── gbdt/                      # Deterministic histogram-based binary logistic boosting
│   ├── isotonic/                  # Exact weighted monotone binary calibration
│   ├── conformal/                 # Exact-rank split-conformal regression intervals
│   ├── pca/                       # Certified covariance eigenbasis, frozen projection and reconstruction
│   └── lstm/                      # Frozen IFGO recurrent inference, masked batches and chunk state
│
├── stochastic/     (5)            # Reproducible randomness, simulation and resampling
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── rng/                       # Version-pinned SHA-256/PCG-DXSM streams and cached normals
│   ├── bootstrap/                 # Moving/Circular/Stationary dependent-data block-index replicates
│   ├── montecarlo/                # Bounded parallel sampling, ordered moments and empirical quantiles
│   ├── gbm/                       # Exact-in-distribution lognormal endpoints on elapsed-time grids
│   └── jumpdiffusion/             # Experimental Merton paths, compensated drift and Poisson jumps
│
├── econometrics/   (5)            # Hidden regimes, conditional forecasts and volatility evidence
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── hmm/                       # Categorical/Gaussian regimes, filter, smoother, Viterbi and MAP-EM
│   ├── arima/                     # Fixed-order conditional Gaussian ARIMA and anchored forecasts
│   ├── gjrgarch/                  # Asymmetric conditional return variance, forecasts and Gaussian QMLE
│   ├── rv/                        # Exact rolling realized and bipower variation
│   └── kalman/                    # Causal linear state-space filter with Joseph covariance
│
├── indicators/     (11)           # Causal smoothing, momentum, range and candle-volume features
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── ema/                       # Correctly rounded affine smoothing, two seeds and bounded replay
│   ├── rsi/                       # Wilder gain/loss oscillator and checkpointable streams
│   ├── macd/                      # SMA-seeded Appel EMAs, line/signal/histogram and aligned masks
│   ├── atr/                       # True Range and Wilder ATR, signed candles and replay
│   ├── bbands/                    # SMA/dispersion bands and independent ratios; batch-only
│   ├── keltner/                   # EMA/ATR composition, joint readiness and fused bands; batch-only
│   ├── donchian/                  # Rolling high/low range, current-bar policy and bounded deques
│   ├── mfi/                       # Compensated rolling typical-price money flow and stream state
│   ├── obv/                       # Compensated cumulative signed candle volume and checkpoints
│   ├── divergence/                # Causal confirmed price/feature extrema matching
│   └── ad/                        # Chaikin close-location-weighted candle volume and replay
│
├── market/         (9)            # Execution measurements, session references and structural events
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── vwap/                      # Exact anchored price-volume means, readiness and bounded replay
│   ├── cvd/                       # Exact classified-flow prefixes, unknown volume and provenance
│   ├── volumeprofile/             # Fixed tick/lot histogram, POC and contiguous value area
│   ├── orderbook/                 # Complete admitted snapshots, exact features and rank reads
│   ├── impact/                    # Filled price cost, horizon move and markout
│   ├── sessionlevels/             # Previous completed session high, low and final close
│   ├── candleshape/               # Closed OHLC morphology, independent ratios and validity flags
│   ├── fvg/                       # Confirmed three-bar gap events and exact represented-width threshold
│   └── doubleturn/                # Confirmed close-pivot geometry, strict later crossing and replay
│
├── evaluation/     (10)           # Risk, chronological admission and matched forecast quality
│   ├── README.md                  # Scope, package selection, composition and workflows
│   ├── drawdown/                  # Sampled equity depth, exact maximum witness and first recovery
│   ├── sharpe/                    # Excess-return risk ratio, denominator and conditional annualization
│   ├── sortino/                   # Target-relative full-count downside RMS and conditional scaling
│   ├── profitfactor/              # Exact net closed-cycle PnL sums and defined ratio policy
│   ├── tailrisk/                  # Exact signed-loss VaR, ES and boundary witnesses
│   ├── pairedloss/                # Matched matured losses, coverage, exact Gain, folds and PLL1
│   ├── walkforward/               # Causal three-way splits, fixed-risk purge and label maturity
│   ├── forecastscore/             # Paired binary Brier, exact Gain and reliability bins
│   ├── firstpassage/              # First confirmed competing event and proof availability
│   └── competingrisk/             # Two-cause cohort incidence and right censoring
│
├── optim/          (1)            # Continuous numerical optimization
│   ├── README.md                  # Objective, plan and solver selection
│   └── lbfgs/                     # Limited-memory BFGS, strong Wolfe and checked arithmetic
│
├── execution/      (2)            # Deterministic execution feasibility and witnesses
│   ├── README.md                  # Scope and application boundaries
│   ├── sweep/                     # Full-side sweep, exact nominal and rational prices
│   └── shortfall/                 # Exact fixed-quantity intent cost
│
├── examples/                      # flat programs; optional companion dataset
├── docs/                          # existing guides, index, UES and maps
├── .github/                       # workflows and repository metadata
├── .gitignore
├── .golangci.yml
├── AGENTS.md
├── CONTRIBUTING.md
├── README.md
├── llms.txt
├── doc.go
├── codecov.yml
├── go.mod                        # one module; current path github.com/lvlath/go
├── go.sum                        # module checksum manifest
├── img.png
└── LICENSE
```

Retain every package directory as a unit: implementation, exported names, error identities within the same build, package tests, benchmarks, package-local documentation, test fixtures and notices. Existing root support files remain at root. The grouped directories and their README files are present on `main`. For a fully annotated tree, see [Repository structure](../README.md#repository-structure).

## Why these boundaries

- `optim` owns numerical search, not statistical modeling, feature preparation or graph topology. Its L-BFGS kernel uses only the standard library; the regression comparison is caller-side composition.
- `graph` owns topology and discrete objectives. `core` stays the graph substrate even though general numeric packages can use its small public contracts (e.g. `Nilable`); this is not an instruction to invert or remove imports. `match` belongs with combinatorial optimization despite consuming costs from `matrix`.
- `numeric` owns domain-independent numerical representations and reusable statistics, rather than time or market-specific estimators. `stats` does not require every scalar operation to be a matrix operation.
- `information` has no algorithm imports. It consumes caller-aligned count vectors, not graph or matrix objects; causal admission, scoring and sequential alarms compose at the caller.
- `timeseries` holds general ordered-data kernels. `pivots` accepts scalar observations and is useful outside finance; `cusum` is a general sequential mean-shift monitor, not a market pattern or a risk measure. `tfsax` remains a research gate, not a released trend encoder. `dtw` also serves nonfinancial alignment and matrix inputs.
- `clockbounds` owns scalar two-way offset envelopes in one identified epoch. It uses only the standard library. ASOF, OrderBook and ForecastScore composition is caller-side, not an import dependency.
- `ml` separates fitted or externally parameterized models from descriptive statistics. `pca` is an unsupervised model/projection, not a replacement for matrix SVD; `lstm` provides inference, not a full training framework.
- `logistic` owns binary mean-loss statistics, an immutable model and independent post-solve verification. It imports `optim/lbfgs` for numerical search; scaling, temporal admission and scoring remain caller responsibilities.
- `gbdt` owns observed train-only quantiles, ordered histogram reductions and immutable binary logistic trees. It uses only standard-library imports; scoring and chronological admission are caller-side artifact routes.
- `isotonic` owns exact binary weighted plateaus and explicit continuation. It uses only the standard library; classifier outputs, temporal admission and scoring are caller-side artifacts.
- `conformal` owns nonnegative regression scores, exact ranks and outward closed bounds. It uses only the standard library; frozen regression, chronological admission and evaluation are caller-side artifact flow.
- `stochastic` owns path sampling, model dynamics and RNG/reduction. `econometrics` owns fitted sequence/regime/conditional-distribution models and exact realized-variation measurement. HMM has applications outside economics; it sits here with temporal probabilistic models, not because its domain is restricted to prices. Do not force a stochastic dependency on ARIMA or HMM; rv imports only the standard library.
- `indicators` contains streaming or batch numerical transforms of admitted market observations. `market` contains richer price geometry, session/anchor policies and executed-volume evidence. The line is semantic: `mfi`, `obv`, `ad` use candle-level volumes; `cvd`, `volumeprofile` require explicit execution data. VWAP belongs with anchor/quantity policy. CandleShape stays in market rather than inventing a morphology family. `doubleturn` uses general `pivots` internally but adds market-close geometry and confirmation. Cross-family reuse is expected.
- `divergence` belongs to indicators because its mathematical object is correspondence between confirmed price and feature extrema. Its only direct algorithm import is `timeseries/pivots`; neither RSI, ASOF nor the distribution measure `numeric/information` is a kernel dependency.
- `orderbook` owns aggregated displayed levels and a detached snapshot, not executed trades or bar proxies; venue sequence and grid admission are caller responsibilities. It imports neither `core` nor `matrix`.
- `impact` owns exact attribution on confirmed fills and explicitly paired horizon quotes. It imports only the standard library; caller-side orderbook/asof/sweep composition does not create package dependencies.
- `evaluation` supersedes `risk`: drawdown, Sharpe, Sortino and ProfitFactor assess realized outcomes under explicit accounting assumptions, while WalkForward admits chronological issue/score cohorts and PairedLoss assesses matched absolute forecast errors; ForecastScore evaluates paired binary probability Brier and reliability. FirstPassage labels sampled competing events and their maturity without inventing missing evidence or execution. A forecast score is not realized performance. Keep this family independent of forecasting and trading decisions.
- `execution` owns mathematical feasibility on explicit execution inputs, not brokerage, order lifetime or risk policy. `sweep` imports `market/orderbook` (actual dependency), reads full matching ranks, and returns modeled parts, exact nominal and rational price diagnostics. No root facade, nested module, `core` or `matrix` dependency.

## Why the flat layout was replaced

| Concern | Former flat layout | Current family layout |
| --- | --- | --- |
| Import spelling | Shorter paths | One semantic segment longer |
| Discoverability | 55 peers in root; index essential | 11 entry points, each with 1-10 algorithm packages |
| Mathematical kernel or memory cost | Unchanged | Unchanged if relocation is mechanical |
| Source compatibility | Existing clients continue | Import paths and named type identities change |
| Dependency design | Cross-package imports | Same graph, with renamed paths; no layer rule |
| Maintenance | One root listing | Family READMEs + single central catalog need synchronization |
| Release risk | Low for navigation-only changes | Requires version decision, complete mechanical migration and verification |

The grouped layout is now the source layout on `main`. It improves discoverability without implying a new algorithm dependency hierarchy or runtime optimization. The module path remains `github.com/lvlath/go`; the new paths have one additional domain segment. Consumers pinned to older releases must consult that release's own API paths. Moving a package changes its Go import identity even if its source and exported names are unchanged. The published v0.1.0 contains eleven flat packages; v1.0.0 establishes the grouped import surface. See [the v1 migration guide](MIGRATION_V1.md) and [compatibility policy](RELEASE.md). A stable v1 package cannot be removed in a compatible minor release. A future major version v2 would use the `/v2` module suffix.

## Mechanical migration contract and verification checklist

The relocation has already been merged on `main`. Retain this checklist as the historical migration contract and the procedure for checking the move or making a later incompatible layout change; it is not a claim that every item has passed.

1. Record the exact baseline commit, current release tags, complete package list and the current `go list -json ./...` / `go list -deps -json ./...` output. Inventory Go imports in production/tests/examples, build tags, documentation links, examples in Markdown, `pkg.go.dev` links, package-specific commands, CI/Codecov paths, coverage tools and any consumers. Fix existing baseline failures separately.
2. Choose the version and module path first. For a pre-v1 move with unchanged module path, `github.com/lvlath/go/dtw` becomes `github.com/lvlath/go/timeseries/dtw`; for a v2 release it becomes `github.com/lvlath/go/v2/timeseries/dtw`. `package dtw` and `dtw.Align` stay unchanged. The old/new named types are distinct identities if both package paths are loaded. No alias bridge or forwarding package without a separate approved compatibility contract.
3. Move complete algorithm directories using `git mv`. Rewrite only import paths and necessary path references (including external test imports, example file lists, coverage filters and docs). Do not change algorithms, public symbol names, constants, error contracts, snapshot versions or fixtures merely because paths changed. Do not add nested modules, family `doc.go` packages, duplicated implementations or `internal` around public APIs.
4. Keep `docs/` and `examples/` flat. Family README files are navigation entries that link to owning package charters, the existing guides and selected composite scenarios; they do not repeat the math. Update old path references and stable anchors as a distinct mechanical commit. Update the organization and personal profiles only after the relocated paths exist on the published branch.
5. Compare the pre/post package sets under a one-to-one path mapping. Compare the actual import edges after normalization (not the composition drawings); reject cycles, stale imports, missing files, changed algorithm sources beyond path edits and missing tests or examples. Check every fixture checksum. Inspect `go.sum`/module graph; no accidental external dependencies.
6. On the declared Go toolchain, run `go list ./...`, `go mod verify`, `go test -count=1 ./...`, `go test -race ./...`, `go vet ./...`, the configured linter, fresh coverage, and `go run ./examples/verify.go -repeat` (the standalone ignored files are not covered by `go test ./...`). Compare coverage by normalized paths, numeric results, deterministic witnesses, ownership and replay artifacts. Benchmark only representative unchanged kernels before/after; directory depth is not a performance optimization. Verify case-sensitive Markdown links and public import examples; test a separate downstream module against the release candidate.
7. Merge only after the path migration and consumer verification are complete; tag the chosen release, retain prior tags and publish a migration mapping. Keep the current documentation honest until then. Roll back the entire mechanical commit on failure rather than mixing old and new imports.

References: [Go module layout](https://go.dev/doc/modules/layout), [module version numbering](https://go.dev/doc/modules/version-numbers), [major version migration](https://go.dev/doc/modules/major-version), [package naming](https://go.dev/blog/package-names).
