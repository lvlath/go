<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran

  lvlath - Repository README

  Purpose:
    This README is the public face of lvlath. It presents the library as a
    deterministic, contract-driven Go toolkit for graph algorithms, flow networks,
    dense graph algebra, routing, exact timestamp grids, causal bitemporal alignment, causal time-series primitives, correctly rounded CUSUM mean-shift monitoring, exact affine EMA, exact True Range and Wilder ATR, causal Donchian ranges, exact Bollinger Bands, composed Keltner channels, exact anchored VWAP, previous completed session levels, sampled equity drawdown, exact excess-return Sharpe and target-relative Sortino with conditional annualization, causal three-bar FVG events, confirmed pivots and double-turn crossings, correctly rounded closed-bar morphology, Wilder RSI batch/stream filtering, SMA-seeded MACD, compensated MFI, compensated cumulative OBV, Chaikin A/D, fixed-window ACF and Durbin-Levinson PACF, fractional PAA,
    symbolic SAX encoding, research-only TFSAX exact-DTW/SAX retrieval audits, dependent-data block-index resampling, path-indexed parallel Monte Carlo simulation, exact-in-distribution GBM and Merton jump-diffusion paths, causal GJR-GARCH volatility, fixed-order conditional Gaussian ARIMA with anchored forecasts, frozen IFGO LSTM recurrent inference, alignment, and reproducible algorithm engineering. It should give a new reader immediate confidence in
    what lvlath can solve, how packages compose, where the formal contracts live,
    and why this repository is engineered beyond ad-hoc algorithm snippets.

  License:
    lvlath is licensed under AGPL-3.0-only. See LICENSE.

  Navigation and maintenance:
    The current source inventory is organized into eleven domain families:
    graph, numeric, timeseries, ml, stochastic, econometrics, indicators,
    market, evaluation, optim, and execution. Family paths and public
    contracts take precedence over historical flat imports. Preserve
    executable-example markers and referenced anchors during editing.
-->

![img.png](img.png)

---

```text
┌─────────────────────────────────┐
│  o       o            o    o    │
│  ║ o   o ║   o───╖  o─╫─o  ║    │
│  ║  \ /  ║   o───╢    ║    ╟──╖ │
│  ╙o  o   ╙o  ╙───o    ╙o   o  o │
└─────────────────────────────────┘
```

---

[![Go Reference](https://pkg.go.dev/badge/github.com/lvlath/go.svg)](https://pkg.go.dev/github.com/lvlath/go)
[![CI](https://github.com/lvlath/go/actions/workflows/go.yml/badge.svg?branch=main)](https://github.com/lvlath/go/actions/workflows/go.yml)
[![Codecov](https://codecov.io/github/lvlath/go/graph/badge.svg?token=QMUZPAO34Y)](https://codecov.io/github/lvlath/go)
[![Go version](https://img.shields.io/badge/Go-%3E%3D1.23.4-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](LICENSE)

[![GitHub contributors](https://img.shields.io/github/contributors/lvlath/go.svg)](https://github.com/lvlath/go/graphs/contributors)
[![GitHub issues](https://img.shields.io/github/issues/lvlath/go.svg)](https://github.com/lvlath/go/issues)
[![GitHub last commit](https://img.shields.io/github/last-commit/lvlath/go.svg)](https://github.com/lvlath/go/commits/main)
[![GitHub release](https://img.shields.io/github/release/lvlath/go.svg)](https://github.com/lvlath/go/releases)



---

# lvlath - hard math on an easy level

**Deterministic, contract-driven algorithm engineering in pure Go.**

One module, 74 composable packages for graph topology, routing, combinatorial
and continuous optimization, dense numerical algebra, time-series analysis, statistical learning,
sequential change detection, stochastic simulation, econometrics, market
microstructure, forecast evaluation and risk measurement.
Import the package that owns the mathematical objective, not a global facade.

| What you are building | Start with | Inspect the result |
| --- | --- | --- |
| Resilient routing, service networks, infrastructure | [Graph + Numeric](#graph--numeric-topology-and-optimization) | Original paths, cuts, trees, costs and proof status. |
| Sensor signatures, confirmed patterns and shift diagnostics | [Time series](#time-series-observations-to-representation-and-retrieval) · [Structural evidence](#structural-events--sequential-change-monitoring) | Grid/masks, alignment, confirmed availability and alarms. |
| Unsynchronized remote timestamps | [ClockBounds](docs/CLOCKBOUNDS.md) before causal alignment | Conditional offset envelope, original witnesses, actual availability and epoch identity. |
| Regression, probability, calibration and inference | [Numeric + ML](#numeric--machine-learning) | Frozen coordinates, probabilities, bounds and state. |
| State models, conditional variability and model scenarios | [Stochastic + Econometrics](#stochastic--econometrics) | Prior/posterior, forecasts, complete paths and sampling evidence. |
| Completed-bar features, tape, depth and execution review | [Indicators + Market](#indicators--market-measured-levels-and-execution-evidence) | Ready features, classified volume, modeled vs confirmed quantities. |
| Mature forecast evaluation and reconciled portfolio risk | [Evaluation](#evaluation-realized-outcomes-and-forecast-quality) | Common scores, incidence, exact loss tails and accounting provenance. |

**Start here:** [Install](#installation) · [Package catalog](#package-roles-and-strengths) ·
[Runnable scenarios](#runnable-composite-scenarios) · [Tutorial](docs/TUTORIAL.md) ·
[FAQ](docs/FAQ_%26_TIPS.md) · [Go Reference](https://pkg.go.dev/github.com/lvlath/go) ·
[Engineering standard](docs/lvlath_UES.md) · [License and commercial use](#license).

## Table of Contents

- [Why lvlath exists](#why-lvlath-exists)
- [Installation](#installation)
- [Repository structure](#repository-structure)
- [Package map: how the system composes](#package-map-how-the-system-composes)
- [Package roles and strengths](#package-roles-and-strengths)
- [Runnable composite scenarios](#runnable-composite-scenarios)
- [Detailed package reference](#detailed-package-reference)
- [Current contract documentation](#current-contract-documentation)
- [Quick start A: graph "lvlath" - shapes, components, cycles, matrix view](#quick-start-a-graph-lvlath---shapes-components-cycles-matrix-view)
- [Quick start B: Hexagram - one weighted graph, many algorithmic views](#quick-start-b-hexagram---one-weighted-graph-many-algorithmic-views)
- [Quick start C: weighted service network - routing + flow + matrix policy](#quick-start-c-weighted-service-network---routing--flow--matrix-policy)
- [Design notes](#design-notes)
- [Choosing the right package](#choosing-the-right-package)
- [Documentation and contribution workflow](#documentation-and-contribution-workflow)
- [License](#license)
- [Support](#support)

---

## Why lvlath exists

A correct formula is not enough when the software loses the meaning of its
inputs or results. A weighted path is not a hop count; absence is not a real
zero-cost edge; a ready zero is not a warmup placeholder; an incomplete
simulation is not a terminal payoff. A fitted model must not relearn its
coordinates on heldout data. These distinctions belong in the API.

> Same admitted inputs, explicit policy and numerical environment: reproducible
> result semantics, observable witnesses and failure classification.

### The repository-level laws

1. **Mathematical domain first.** Validate capabilities, shape, finite values,
   objective and assumptions. Never silently replace one algorithm with another.
2. **Determinism is observable.** Stable graph order, explicit tie-breaking,
   logical-path RNG streams and ordered reduction rather than scheduling order.
3. **Results carry evidence.** Paths with original EdgeIDs, cut/residual graphs,
   factors, diagnostics, masks, exact witnesses and explicit partial status.
4. **Errors are a protocol.** Classify through `errors.Is`; read success artifacts
   only after checking errors and applicable completion/readiness flags.
5. **Numerical semantics are explicit.** Zero, absence, +Inf, NaN, overflow,
   exact comparison, numerical tolerances and undefined results are different
   states. Do not repair an inadmissible result by clipping it.
6. **Ownership and concurrency are explicit.** Distinguish immutable model,
   detached result, aliasing view and mutable single-owner accumulator. Graph
   storage locks do not guarantee snapshot isolation of arbitrary algorithms.
7. **Causality and provenance remain visible.** Preserve source indices,
   timestamp gaps, availability, finalized bars, training boundaries and
   checkpoint cursor. A fingerprint is compatibility, not authentication.
8. **Complexity and reproducibility are measured.** Admit dimensions and budgets,
   state time and memory costs, pin randomness and use independent witnesses,
   differential oracles, edge cases and reproducible benchmarks.
9. **Composable, not coupled.** Each package owns its narrow objective; compose
   through public contracts only when the data semantics agree.
10. **Documentation is executable truth.** Keep package GoDoc, guides, tests,
    examples and CI synchronized with the selected source revision. Do not call a
    checked fixture a production model or a research result a certified solver.

For the complete engineering requirements, use [UES](docs/lvlath_UES.md) and
[AGENTS.md](AGENTS.md); the detailed package sections below retain the public
contracts, numerical caveats, formulas and teaching programs.

---

## Installation

```bash
go get github.com/lvlath/go@v1.0.0
```

Requires Go 1.23.4 or newer. Pure Go. No cgo. No external runtime dependencies.

Use the explicit `v1.0.0` version after publication; when reviewing the release candidate before the tag exists, use the exact candidate commit instead. Migrating from the flat v0 layout? Read the [migration guide](docs/MIGRATION_V1.md), [changelog](CHANGELOG.md), and [release compatibility policy](docs/RELEASE.md).

The `v1.0.0` tag predates WalkForward, ForecastScore, FirstPassage, Impact, LBFGS, Logistic, GBDT, Isotonic, CompetingRisk, TailRisk, RV, Kalman, Information, Conformal and ClockBounds. To use these packages, pin a reviewed revision or release that contains them; the source inventory below describes `main`, not the contents of the historical tag.

---

## Repository structure

The current repository contains **74 algorithm packages in eleven domain directories**, within one Go module (`github.com/lvlath/go`). Family directories are navigation namespaces, not aggregate Go packages or compulsory import layers. Choose the owning package, for example `github.com/lvlath/go/graph/dijkstra` or `github.com/lvlath/go/timeseries/dtw`.

The tree below lists every algorithm package and the main documentation entry points. Package internals (implementation, tests, benchmarks and local notices) are intentionally collapsed; `core/doc.go` illustrates the package-level charter shared by the algorithm directories. Each family's README explains its responsibilities, selection criteria, composition boundaries and applied workflows. See [Package layout](docs/PACKAGE_LAYOUT.md) for the layout rationale and import migration history.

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
│   └── information/               # Equal-weight discrete Jensen-Shannon divergence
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
│   ├── orderbook/                 # Complete L1/L2 snapshots, exact quote metrics and rank access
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
│   ├── tailrisk/                  # Exact empirical VaR, ES and atomic boundary mass
│   ├── pairedloss/                # Matched matured losses, coverage, exact Gain, folds and PLL1
│   ├── walkforward/               # Causal three-way splits, fixed-risk purge and label maturity
│   ├── forecastscore/             # Paired binary Brier, exact Gain and reliability bins
│   ├── firstpassage/              # First confirmed competing event and proof availability
│   └── competingrisk/             # Two-cause cohort incidence and right censoring
│
├── optim/          (1)            # Continuous numerical optimization
│   ├── README.md                  # Scope, objective and solver selection
│   └── lbfgs/                     # Limited-memory BFGS with strong Wolfe search
│
├── execution/      (1)            # Deterministic execution feasibility and witnesses
│   ├── README.md                  # Scope and application boundaries
│   └── sweep/                     # Full-side sweep, exact nominal, rational price diagnostics
│
├── docs/                         # Mathematical guides and engineering reference
│   ├── README.md                 # Complete package/guide index
│   ├── PACKAGE_LAYOUT.md         # Physical placement and import migration
│   ├── PACKAGE_COMPOSITION.md    # Cross-package artifact flow
│   ├── TUTORIAL.md               # Progressive workflows
│   ├── FAQ_&_TIPS.md              # Diagnosis, counterexamples and recipes
│   ├── lvlath_UES.md              # Universal Engineering Standard
│   ├── MIGRATION_V1.md / RELEASE.md
│   ├── ascii_draw_helper.md
│   └── {PACKAGE}.md              # Algorithm guides; DTW_SEARCH.md supplements DTW
│
├── examples/                      # Standalone composite scenarios, companion data and verifier
├── .github/                       # GitHub Actions workflows and repository automation
│
├── AGENTS.md                      # Operational engineering rules for contributors and coding agents
├── CHANGELOG.md                   # release history and user-visible changes
├── CONTRIBUTING.md                # Contribution workflow, review and quality expectations
├── README.md                      # Public entry point, package map, examples and project overview
├── llms.txt                       # Machine-oriented source and documentation discovery index
├── doc.go                         # Module-level GoDoc: scope, contracts and package overview
├── go.mod                         # Canonical module path, required Go version and dependency declarations
├── go.sum                         # Module checksum manifest (currently empty)
├── codecov.yml                    # Coverage reporting and review policy
├── .golangci.yml                  # Static-analysis and lint configuration
├── .gitignore                     # Untracked local and generated file exclusions
├── img.png                        # Repository banner asset
└── LICENSE                        # AGPL-3.0-only license text
```

### Two documentation layers

```text
lvlath/go/{family}/{package}/doc.go
  ↓
  The implemented API contract:
  exported types, options, errors, complexity, ownership, and package guarantees.

lvlath/go/docs/{PACKAGE}.md
  ↓
  The learning and specification layer:
  mathematics, proofs, pseudocode, diagrams, pitfalls, scenarios, and package selection guidance.
```

Use the family README to select an algorithm, then the owning package charter and guide for its precise contract. The [documentation index](docs/README.md) maps all current package paths, including Builder's source charter and the separate DTW search guide.

---

## Package map: how the system composes

**How to read the maps.** `──►` and vertical arrows show caller-owned evidence flow; `══►` marks selected implementation reuse (provider to consumer). A branch is optional unless its contract requires it. Family directories are discovery namespaces, not dependency layers. Each adapter must preserve identity, units, masks, revision, ownership and actual availability. The owning `doc.go` defines admissibility and errors. See [canonical composition](docs/PACKAGE_COMPOSITION.md) for the extended reference.

### Evidence lifecycle

```text
                       ╔════════════════════════════════════╗
                       ║ Objective · identity · units · cut ║
                       ╚═════════════════╤══════════════════╝
                                         │
             ┌───────────────────────────┼───────────────────────────┐
             ▼                           ▼                           ▼
     Graph / cost data          Available observations        Model law + stream
             │                           │                           │
             ▼                           ▼                           ▼
     Original witnesses            Issue admission               Simulated paths
     (path / cut / tree)          (asof / walkforward)               │
                                         │                           ▼
                                    Frozen inference           Declared payoff/loss
                                         │                           │
                           ┌─────────────┴─────────────┐             │
                           ▼                           ▼             │
                   External application          Issued forecast     │
                   decision / execution          + mature target     │
                           │                           │             │
                           ▼                           ▼             ▼
                   Confirmed accounting         Matched evaluation   Sample risk

  Scheduled episode + later evidence ──► firstpassage
                                  ├──► admitted binary label
                                  └──► cohort adapter ──► competingrisk
```

The three branches are alternatives, not an import hierarchy. A later outcome may evaluate an earlier forecast but never authorize it. A cohort CIF, empirical scenario loss, confirmed fill and settled ledger answer different questions.

### Graph + Numeric: topology and optimization

```text
          ┌──────────────────┐           ┌──────────────────┐
          │ builder fixtures │           │ gridgraph lattice│
          └─────────┬────────┘           └────────┬─────────┘
                    └──────────────┬──────────────┘
                                   ▼
                     ╔═══════════════════════════╗
                     ║ core.Graph: IDs + policy  ║
                     ╚═════════════╤═════════════╝
                                   │
     ┌──────────────┬──────────────┼──────────────┬──────────────┐
     ▼              ▼              ▼              ▼              ▼
┌─────────┐    ┌─────────┐    ┌──────────┐    ┌─────────┐    ┌─────────┐
│   bfs   │    │   dfs   │    │ dijkstra │    │  flow   │    │   mst   │
│ hop view│    │structure│    │   cost   │    │capacity │    │  span   │
└────┬────┘    └────┬────┘    └────┬─────┘    └────┬────┘    └────┬────┘
     ▼              ▼              ▼              ▼              ▼
 layers/parent   cycle/DAG    path EdgeIDs    flow / cut      MST / MSF

 core.Graph + required terminals ──► mst.SteinerTree ──► SteinerWalk
                           dijkstra ══► mst (KMB internal shortest paths)

 core.Graph ──► matrix ◄── independent dense observations
                   │
                   ├──► adjacency / incidence / closure (distinct artifacts)
                   ├──► numerical factors / SVD ──► fitted models (map 3)
                   └──► admitted complete costs ─┬──► match ──► pairs
                                                  └──► tsp ────► closed tour
                                       match ══► tsp (Christofides only)
```

BFS requires an explicit unweighted view for hop semantics; DFS finish order is not hop distance. Edge costs and capacities are separate inputs. MST spans all vertices, KMB selects a terminal network and SteinerWalk covers that tree. Closure is a distance model, not original topology; preserve source IDs and zero/absence policy. `stats` can consume independent dense observations without a graph.

<a id="time-series-from-observations-to-patterns"></a>

### Time series: observations to representation and retrieval

```text
          Revisioned deliveries              Already aligned observations
                   │                                      │
                   ▼                                      │
          ┌─────────────────┐                             │
          │ asof: winner    │                             │
          │ index/status/age│                             │
          └────────┬────────┘                             │
                   └──────────────────┬───────────────────┘
                                      ▼
                       ╔═════════════════════════════╗
                       ║ series: grid · slots · mask ║
                       ╚══════════════╤══════════════╝
                                      │
       ┌──────────────────────────────┼────────────────────────────┐
       ▼                              ▼                            ▼
 fixed complete window          complete windows            masked observations
       │                              │                            │
       ├──► acf / pacf                ├──► paa ──► segment means   ├──► pivots
       │    lag diagnostics           ├──► sax ──► symbols         └──► cusum
       ▼                              └──► dtw ──► alignment          │
 caller order review                        │                         ▼
       │                             exact search                event ledger
       ▼
 arima (map 4)               paa ══► sax
                             sax ══╗
                                   ╠══► tfsax: empirical retrieval audit
                             dtw ══╝

 Fixed dictionary + occupancy counts ──► information (map 6)
```

For uncertain remote clocks, caller-certified probe prefixes first produce a [ClockBounds](docs/CLOCKBOUNDS.md) offset envelope. The caller checks the whole translated event interval and actual availability before selecting any payload; ASOF does not infer clock identity or exact remote event time.

ASOF is optional when data are already aligned; it chooses among available deliveries by event/revision, with invalid winners and age retained. Series preserves supplied slots and does not fill gaps. ACF/PACF use fixed windows; SAX MINDIST is a Euclidean bound, not a general DTW pruning certificate. TFSAX compares research ranking with exact truth; it is not a production encoder.

### Numeric + Machine Learning

```text
            asof / series + target identity + fixed split (walkforward)
                                        │
                                        ▼
                         Admitted training observations
                                        │
                      ┌─────────────────┴─────────────────┐
                      ▼                                   ▼
                 matrix / stats                     row-major inputs
                 train-only fit                     declared coordinates
                      │                                   │
              ┌───────┴────────┐                  ┌───────┴────────┐
              ▼                ▼                  ▼                ▼
         ols / ridge          pca              logistic           gbdt
          regression       latent basis        binary fit      binary trees
              │                │                  │                │
              │                │                  └───────┬────────┘
              ▼                ▼                          ▼
       Frozen predictors   Latent factors          Frozen binary scores
              │                                           │
       separate mature calibration              separate mature calibration
              │                                           │
              ▼                                           ▼
          conformal                                    isotonic
    closed regression bounds                   calibrated probability

   Frozen external IFGO weights + masked sequence ──► lstm ──► state/features
   Fixed objective + analytic gradient ──► lbfgs ──► stationary parameters
   matrix ══► ols / ridge / pca       lbfgs ══► logistic

   Frozen outputs + independent mature targets ──► evaluation (map 7)
```

PCA fits a basis, not a supervised forecast; conformal consumes a declared regression predictor or interval, not arbitrary PCA factors. LSTM imports frozen weights. Train-only preprocessing and cuts stay frozen at inference; calibration uses its own mature cohort. Compare optimizers on the same objective. Conformal may have no finite rank; chronology alone does not establish exchangeability.

### Stochastic + Econometrics

```text
        Historical observations                    Declared parameters / units
                   │                                            │
                   ▼                                            ▼
             series / stats                               rng: logical streams
                   │                                            │
    ┌─────────┬────┼────────┬─────────┐               ┌─────────┴───────────┐
    ▼         ▼    ▼        ▼         ▼               ▼                     ▼
   hmm      arima gjrgarch  rv      kalman           gbm              jumpdiffusion
    │         │    │        │         │               │                     │
    ▼         ▼    ▼        ▼         ▼               └──────────┬──────────┘
 filter     mean  forecast observed prior/post                   ▼
 /smooth    levels variance RV/BPV   state               montecarlo driver
                                                                 │
                                                                 ▼
                                                      ordered samples / quantiles

   Admitted contiguous blocks ──► bootstrap ──► index replicates
   rng ══► bootstrap / montecarlo / gbm / jumpdiffusion
   gbm ══► jumpdiffusion (zero-intensity path)
   Mature target + matching forecast horizon ──► evaluation (map 7)
```

Filter and smoother have different information sets; Kalman prior forecasts precede measurement updates. GJR-GARCH conditional variance and observed RV/BPV must share a horizon before comparison. Model paths are conditional on explicit parameters and units; workers receive path-owned streams. Bootstrap returns index rows, not a confidence interval.

<a id="indicators--market"></a>

### Indicators + Market: measured levels and execution evidence

```text
                ╔══════════════════════════════════════════╗
                ║ Finalized source evidence + release time ║
                ╚════════════════════╤═════════════════════╝
                                     │
      ┌──────────────┬───────────────┼───────────────┬──────────────┐
      ▼              ▼               ▼               ▼              ▼
  Close levels      OHLC            OHLCV         Trade tape       Sessions
  ema / rsi         atr             mfi           cvd              sessionlevels
  macd / bbands     donchian        obv / ad      vwap             prior H/L/C
                                                  volumeprofile
      │              │               │               │              │
      └──────────────┴───────────────┴───────────────┴──────────────┘
                                     ▼
                    Caller-aligned feature / reference ledger
     ema ══╗
           ╠══► keltner (joint readiness)
     atr ══╝

   Displayed L1/L2 ──► orderbook ──► exact quote/depth metrics
                           ╚══════► sweep + explicit request
                                      │
                                      ▼
                                  Modeled feasibility
                                       ╳  NOT a confirmation
   Confirmed fills + decision quote ───────────┐
   Due-time quote history ──► asof ────────────┴──► impact
                                                     │
                                                     ▼
                                           cost / move / markout
                                           matched/missing/pending lots
```

Donchian prior ranges and current-inclusive bands differ in availability; MACD owns its own recurrence. `volumeprofile` uses recorded trade ticks/lots, not bar volume. `orderbook` retains full admitted depth; K is a feature prefix. Sweep does not place orders or reserve liquidity. Impact requires independent confirmations and due-time quote admission, not modeled parts; fees and settlement remain external.

### Structural events + sequential change monitoring

```text
          ╔═══════════════════════════════════════════════╗
          ║ Original observation slots + actual delivery  ║
          ╚═════════════════════╤═════════════════════════╝
                                │
     ┌───────────────────┬──────┴────────┬───────────────────┐
     ▼                   ▼               ▼                   ▼
  Closed OHLC       Price & feature   Scalar residual       Frozen bins
     │              pivot ledgers     / matured loss        + counts
     ├──► candleshape    │               │                   │
     └──► fvg            ▼               ▼                   ▼
          │           divergence        cusum              information
          │           pairs/misses     alarm              JS evidence
          │                │             │                   │
          └────────────────┴─────────────┴───────────────────┘
                                ▼
                          Review evidence

   Close stream ──► doubleturn ──► confirmed later BreakAt
   pivots ══► doubleturn (nested stream); pivots ══► divergence (types)
   Confirmed geometry + complete release group ──► eligible feature ledger
                                                └──► matched evaluation
```

Pivot Index locates an extremum; KnownAt and actual delivery govern use. Divergence pairs separate ledgers without feature reuse. DoubleTurn waits for a later strict crossing, FVG for its third closed bar; CandleShape is morphology, not an event detector. CUSUM alarms and fixed-dictionary JS identify different changes and prove neither causation nor forecast failure.

<a id="risk-evaluation-of-outcomes"></a>

### Evaluation: realized outcomes and forecast quality

```text
     Scheduled episode + later evidence         Fixed decision schedule
                     │                                    │
                     ▼                                    ▼
                 firstpassage                       walkforward: CanIssue
                     │                                    │
             ┌───────┴────────┐                           ▼
             ▼                ▼                    Frozen forecasts
   Mature binary label    Cohort adapter                  │
    + KnownAt             + inclusive censor              │
             │                │                           │
             │                ▼                           │
             │          competingrisk                     │
             │          survival + CIFs                   │
             └───────────────────┬────────────────────────┘
                                 ▼
                    walkforward: CanScore + common targets
                                 │
                     ┌───────────┴───────────┐
                     ▼                       ▼
                 pairedloss             forecastscore
                 MAE / Gain             Brier / ECE
                     │                       │
                     └───────────┬───────────┘
                                 ▼
                        original loss/mask grid
                      ┌──────────┴───────────┐
                      ▼                      ▼
                    cusum               bootstrap indices

   Separate reconciled ledger              Declared signed-loss sample
       ├── equity ──► drawdown                         │
       ├── returns ──► sharpe / sortino                 ▼
       └── cycles ──► profitfactor                   tailrisk (VaR/ES)
```

Fixed risk endpoints and label availability both meet the original scoring cutoff. Pending, Ambiguous and Censored are not false labels. Aalen–Johansen uses common pre-event survival; subject forecasts and cohort incidence differ. PairedLoss supports disjoint merge and PLL1 continuation; ForecastScore has no PLL1. Preserve common denominators and gaps. ES includes boundary mass; no risk metric infers fees, annualization or authorization.

### Actual implementation versus application composition

| Consumer | Provider | Scope |
| --- | --- | --- |
| `mst` | `dijkstra` | KMB terminal paths. |
| `tsp` | `match` | Christofides matching only. |
| `sax` | `paa` | Fractional aggregation. |
| `tfsax` | `sax`, `dtw` | Research ranking and truth. |
| `ols`, `ridge`, `pca` | `matrix` | Solves or covariance eigenbasis. |
| `logistic` | `lbfgs` | Fixed binary objective. |
| `keltner` | `ema`, `atr` | Joint readiness. |
| `doubleturn`, `divergence` | `pivots` | Nested stream / extrema types. |
| `montecarlo`, `bootstrap`, `gbm`, `jumpdiffusion` | `rng` | Logical streams. |
| `jumpdiffusion` | `gbm` | Shared path law; zero intensity. |
| `sweep` | `orderbook` | Immutable full-depth snapshot. |

These are selected source relationships, not the full import DAG. In particular, the forecast/event, conformal and execution joins are caller adapters.

## Package roles and strengths

The eleven namespaces are organized by mathematical responsibility. Each family describes an end-to-end route and a boundary; its table helps select the owning package. The [guide index](docs/README.md) holds detailed contracts.

<a id="1-graph-topology-paths-capacity-and-discrete-optimization-10"></a>

### 1. Graph (10)

**Workflow.**From a physical/dependency topology to a checked path, cut, backbone or tour. Build one stable graph, project hops only deliberately, derive a separate capacity graph and use matrix closure only for a complete routing cost surface.

**Boundary.**Do not treat path cost, capacity, installation cost and passage cost as one edge meaning.

[Family README](graph/README.md) · [Infrastructure resilience](examples/infrastructure_resilience.go) · [Network operations](examples/dijkstra_network_operations.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`core`](graph/core/doc.go) | Deterministic capability-driven graph topology, stable IDs and traversal surfaces. | Service maps, routing graphs, dependency graphs, test fixtures. |
| [`builder`](graph/builder/doc.go) | Deterministic graph constructors and numeric datasets for experiments. | Golden tests, performance fixtures, tutorials. |
| [`gridgraph`](graph/gridgraph/doc.go) | Rectangular lattice connectivity, island analysis, 0-1 expansion and conversion to core.Graph. | Warehouse navigation, island linking and discretized site planning. |
| [`bfs`](graph/bfs/doc.go) | Unweighted shortest-hop traversal, deterministic paths and weak components. | Blast radius, dependency waves, crawler frontiers, weak island discovery. |
| [`dfs`](graph/dfs/doc.go) | Depth-first forest, finish order, cycle witnesses and topological sort. | Release plans, DAG validation, lock/resource cycle auditing. |
| [`dijkstra`](graph/dijkstra/doc.go) | Full SSSP and four target methods: Dijkstra, bidirectional, consistent A*, balanced bidirectional A*. | Weighted routing, mixed multigraph logistics, grids, network failover. |
| [`mst`](graph/mst/doc.go) | Prim/Kruskal MST/MSF, KMB graph Steiner approximation, closed or fixed-end tree-covering walks. | Fiber/chiplet routing backbones, terminal-only connections, inspection walks. |
| [`flow`](graph/flow/doc.go) | Canonical MaxFlow (Dinic, Edmonds-Karp, Ford-Fulkerson) with MaxFlowResult residual, cut and interruption evidence. | Capacity planning, traffic engineering and bottleneck evidence. |
| [`match`](graph/match/doc.go) | Minimum-weight perfect matching on an ordered even matrix subset; exact-or-error Blossom and explicit Greedy. | Compatible endpoint pairing, metric tour construction. |
| [`tsp`](graph/tsp/doc.go) | Matrix-backed TSP/ATSP, exact Held-Karp and completed Branch-and-Bound, Christofides and local search. | Delivery tours, inspection routes, metric routing experiments. |

<a id="2-dense-algebra-and-numerical-statistics-3"></a>

### 2. Numeric (3)

**Workflow.**Dense rows and columns give numerical coordinates for graph adapters, solves, fitted transforms and independent distribution counts. Factor once for repeated stable RHS; train scaling once and apply it at inference.

**Boundary.**Exact binary-input sums, approximate centered moments and solver diagnostics are different numerical contracts. A low residual is not a condition certificate.

[Family README](numeric/README.md) · [Matrices](docs/MATRICES.md) · [Optimizer comparison](examples/optimizer_model_comparison.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`matrix`](numeric/matrix/doc.go) | Row-major dense algebra, graph adapters, APSP, stable statistics, pivoted solves and direct economy SVD. | Graph features, calibration, RF measurements, sensor and return-matrix compression. |
| [`stats`](numeric/stats/doc.go) | Stable scalar moments, Chan merges, immutable fitted column standardization. | Telemetry aggregation, distributed metrics, ML feature preparation, anomaly-score calibration. |
| [`information`](numeric/information/doc.go) | Equal-weight discrete Jensen-Shannon divergence with exact count admission and per-bin evidence. | Feed availability, symbolic pattern occupancy, categorical drift and calibration diagnostics. |

<a id="3-time-features-and-alignment-10"></a>

<a id="3-time-series-10"></a>

### 3. Time series (11)

**Workflow.**Establish clock evidence when needed, admit an available source revision, preserve grid/masks, then choose fixed-window lag diagnostics, fractional representation, exact alignment or confirmed event evidence.

**Boundary.**Neither ASOF nor series invent missing observations. SAX MINDIST is not a DTW certificate; TFSAX remains research-only.

[Family README](timeseries/README.md) · [Alignment workflows](examples/dtw_alignment_workflows.go) · [Pattern retrieval](examples/telemetry_pattern_retrieval.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`series`](timeseries/series/doc.go) | Exact integer-nanosecond grids, causal lag/difference/returns, complete index windows. | Telemetry preparation, causal features, window scheduling, signal-quality gates. |
| [`asof`](timeseries/asof/doc.go) | Deterministic decision-time evidence, revision precedence, exact age, detached results and explicit readiness. | Delayed market frames and corrected telemetry; [guide](docs/ASOF.md). |
| [`clockbounds`](timeseries/clockbounds/doc.go) | Exact conservative remote-minus-local envelope, causal admission and original witnesses. | Sensor freshness, asymmetric routes, epoch resets; [guide](docs/CLOCKBOUNDS.md). |
| [`acf`](timeseries/acf/doc.go) | Direct fixed-window sample autocorrelation with common or lag-adjusted denominator and pair counts. | Residual audits, compressor cycles, vibration periodicity, signal pitch. |
| [`pacf`](timeseries/pacf/doc.go) | Common-n Durbin-Levinson partial autocorrelation and order-wise prediction-error variance. | Candidate AR-order screening, compressor residuals, sensor memory, order-flow diagnostics. |
| [`paa`](timeseries/paa/doc.go) | Fractional equal-duration compression with exact rational segment geometry and correctly rounded means. | SAX preparation, telemetry compression, fixed-dimensional sequence features. |
| [`sax`](timeseries/sax/doc.go) | Immutable symbolic encoders over fractional PAA, explicit normalization and compatible Euclidean MINDIST. | Telemetry signatures, approximate candidate ranking, shape-change screening. |
| [`dtw`](timeseries/dtw/doc.go) | Scalar, cost-matrix and multivariate alignment; bounded classifications and exact fixed-length squared-scalar top-K search. | Sensors, gestures, audio contours, time-series similarity. |
| [`tfsax`](timeseries/tfsax/doc.go) | Research-only exact absolute-cost DTW oracle versus classical SAX TopM retrieval. | Scientific retrieval audits, independently seeded synthetic comparison, missed-best detection. |
| [`pivots`](timeseries/pivots/doc.go) | Confirmed strict local extrema; distinct Index/KnownAt, mask, batch and replayable stream. | Confirmed swings and causal pattern features; [guide](docs/PIVOTS.md). |
| [`cusum`](timeseries/cusum/doc.go) | Correctly rounded two-sided mean-shift detection with frozen baseline, dual reset, gap isolation, sparse Events and v1 Final; transactional scalar/chunk continuation. | Matured forecast-loss monitoring, return-regime diagnostics, sensor and service shifts. |

<a id="4-fitted-models-and-recurrent-inference-8"></a>

### 4. Machine learning (8)

**Workflow.**Choose the target and chronological cohort, freeze scaling and model, then use a separate calibration cohort for isotonic probabilities or conformal intervals. PCA factors and LSTM hidden state are features, not automatically calibrated predictions.

**Boundary.**Keep test labels and test-derived cuts outside fitting. Conformal rank availability is not a guarantee of conditional coverage.

[Family README](ml/README.md) · [Calibrated events](examples/calibrated_event_forecast.go) · [Reliability monitor](examples/forecast_reliability_monitor.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`ols`](ml/ols/doc.go) | Full-rank least squares by column-pivoted QR, physical-unit coefficients and frozen prediction. | CAPM factors, sensor calibration, energy-load forecasting. |
| [`ridge`](ml/ridge/doc.go) | Positive-Lambda L2 regression via protected augmented pivoted QR, including wide/collinear designs. | Correlated multi-factor hedges, wide optical sensors, seasonal AR(12). |
| [`logistic`](ml/logistic/doc.go) | Slope-only L2, explicit balanced intercept anchoring, verified stationarity and immutable binary probability inference. | Rare payment disputes, observed execution feasibility, overload monitoring. |
| [`gbdt`](ml/gbdt/doc.go) | Train-only observed quantiles, ordered second-order binary trees, explicit budgets and immutable predictions. | Execution availability, telemetry quality and nonlinear overload risk. |
| [`isotonic`](ml/isotonic/doc.go) | Exact weighted PAVA, immutable maximal plateaus, rational interpolation and explicit boundary treatment. | Maintenance alarms, dispute risk, SLO misses and rare-event audits. |
| [`conformal`](ml/conformal/doc.go) | Nonnegative split-conformal distance, exact uint64 rank, outward interval expansion and explicit unavailable calibration. | Forecast uncertainty, refrigerated logistics, inventory, delivery and matured risk audits. |
| [`pca`](ml/pca/doc.go) | Immutable training covariance eigenbasis, projection and reconstruction in original units. | Yield-curve factors, turbine residual screening, multichannel telemetry compression. |
| [`lstm`](ml/lstm/doc.go) | Frozen single-layer unidirectional PyTorch IFGO recurrent inference over masked batch-first tensors. | Fleet telemetry embeddings, order-book features and replayable sensor packets (externally validated model). |

<a id="5-stochastic-computation-and-resampling-5"></a>

### 5. Stochastic (5)

**Workflow.**Use a version-pinned logical stream per path; combine a declared process or sampler with ordered reduction, or resample contiguous observed blocks.

**Boundary.**Simulation output is conditional on the model. Complete prefixes, sample SE and empirical quantiles have distinct meanings.

[Family README](stochastic/README.md) · [Stress ensemble](examples/stochastic_stress_ensemble.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`rng`](stochastic/rng/doc.go) | Version-pinned SHA-256/PCG-DXSM logical-path streams, open uniforms and cached normals. | Monte Carlo paths, risk simulation, sensor fault injection, repeatable stress experiments. |
| [`bootstrap`](stochastic/bootstrap/doc.go) | Moving, Circular and Stationary dependent-data block-index ensembles. | Portfolio risk sensitivity, paired serial regression, telemetry alarm calibration. |
| [`montecarlo`](stochastic/montecarlo/doc.go) | Bounded-parallel independent vector sampling with ordered moments and optional exact empirical quantiles. | Option/risk valuation, structural fatigue screening, microgrid resilience, repeatable fault experiments. |
| [`gbm`](stochastic/gbm/doc.go) | Exact-in-distribution lognormal endpoint paths on explicit elapsed-time grids. | European-option paths, synthetic tick stress, FX-liability scenarios and deterministic escalation. |
| [`jumpdiffusion`](stochastic/jumpdiffusion/doc.go) | Experimental Merton compound-Poisson lognormal jumps on GBM grids. | Scenario-driven collateral gap stress, jump-sensitive European options, credit event sensitivity. |

<a id="6-hidden-regimes-and-econometrics-5"></a>

### 6. Econometrics (5)

**Workflow.**Model hidden regimes, conditional mean/variance or continuous state and separately measure observed realized variation. Compare only causal priors against aligned later targets.

**Boundary.**A smoothed or posterior state has seen data unavailable to an earlier forecast; RV and GJR-GARCH must use the same horizon and units.

[Family README](econometrics/README.md) · [Adaptive state candidate](examples/adaptive_state_forecasting.go) · [Forecast diagnostics](examples/forecast_diagnostics.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`hmm`](econometrics/hmm/doc.go) | Categorical and diagonal-Gaussian hidden Markov models, filtering, smoothing, Viterbi and multi-sequence MAP-EM. | Live stress monitoring, machine regimes, independent clickstream sessions. |
| [`arima`](econometrics/arima/doc.go) | Fixed nonseasonal conditional Gaussian ARIMA with anchored level forecasts and marginal innovation variance. | GDP index planning, backlog staffing, liquidity spreads and industrial energy scheduling. |
| [`gjrgarch`](econometrics/gjrgarch/doc.go) | Stationary asymmetric GJR-GARCH(1,1), causal variance, expected-variance forecasts and Gaussian QMLE. | Next-day equity risk, collateral monitoring, model-risk audit and volatility term structure. |
| [`rv`](econometrics/rv/doc.go) | Exact rolling realized and bipower variation; independent root and positive excess, explicit readiness. | Intraday regime research and matured variance targets. |
| [`kalman`](econometrics/kalman/doc.go) | Causal linear state estimation with correlated masks, Joseph covariance and immutable continuation. | Dynamic exposure, GNSS outages and sensor fusion. |

<a id="7-trend-momentum-range-and-candle-volume-11"></a>

### 7. Indicators (11)

**Workflow.**Compute levels, momentum, dispersion and volume features from completed observations, then align masks before comparing channels or matching confirmed extrema.

**Boundary.**Warmup is not zero; prior ranges and current-inclusive bands use different information. Snapshot compatibility is not authentication.

[Family README](indicators/README.md) · [Market structure](examples/market_structure_surveillance.go) · [Volume replay](examples/volume_feature_replay.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`ema`](indicators/ema/doc.go) | Exact affine exponential levels with explicit SMA or First seed and recoverable streams. | Quote-noise smoothing, telemetry baselines, centerlines and checkpointed analytics. |
| [`rsi`](indicators/rsi/doc.go) | Wilder gain/loss oscillator over ordered finite positive prices, batch and checkpointable stream. | Portfolio momentum-factor extraction, feed monitoring, authenticated hot-failover analytics. |
| [`macd`](indicators/macd/doc.go) | SMA-seeded fast/slow Appel EMAs, signed Line/Signal/Histogram and separate masks. | Trend-feature pipelines, bar-feed monitoring, replayable analytics failover. |
| [`atr`](indicators/atr/doc.go) | Exact signed-candle True Range and Wilder ATR with independent readiness and replay. | Gap-aware range audit, prior-baseline monitoring and recoverable volatility features. |
| [`bbands`](indicators/bbands/doc.go) | Current-inclusive arithmetic-mean bands, independently rounded PercentB/Bandwidth and three readiness masks; batch-only. | Rolling dispersion, relative-position and containment studies. |
| [`keltner`](indicators/keltner/doc.go) | Public EMA(close)/Wilder ATR composition, jointly ready fused bands and detached batch output. | Energy procurement review, collateral width tracking, caller-side containment and correction replay. |
| [`donchian`](indicators/donchian/doc.go) | Observed rolling high/low channels with explicit current-bar policy and exact midpoint. | Finalized-bar overlays, prior-range event audits, signed spreads and range-compression features. |
| [`mfi`](indicators/mfi/doc.go) | Rolling volume-weighted typical-price flow over P transitions, compensated sums. | OHLCV research features, market-feed reconciliation and checkpointed streaming analytics. |
| [`obv`](indicators/obv/doc.go) | Cumulative signed current-candle base volume with compensated accumulation. | Feed-health audits, volume divergence monitoring and replayable multi-instrument screening. |
| [`ad`](indicators/ad/doc.go) | Chaikin close-location-weighted current-candle base volume with compensated accumulation. | Intraday volume-pressure review, vendor OHLC quality gates, multi-asset research features and failover replay. |
| [`divergence`](indicators/divergence/doc.go) | Causal confirmed-extrema matching, permanent feature retirement and strict geometric evidence at actual delivery. | Delayed momentum/flow audit, coverage, immutable research evidence. |

<a id="8-market-structure-and-execution-evidence-9"></a>

### 8. Market (9)

**Workflow.**Keep measured trade tape, completed-session references, displayed book, confirmed geometry and fill attribution distinct. Join on actual availability and explicit tick/lot grids.

**Boundary.**No book or OHLCV reconstruction guarantees classified trades or fills; a structural gap is not a prediction that price will return.

[Family README](market/README.md) · [Execution tape](examples/execution_tape_audit.go) · [Liquidity audit candidate](examples/liquidity_execution_audit.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`vwap`](market/vwap/doc.go) | Exact anchored price-volume means with positive-weight readiness and transactional reset. | Session benchmarks, fill-price comparisons, available-at AVWAP and replayable signed bases. |
| [`cvd`](market/cvd/doc.go) | Exact preclassified signed deltas and reset prefixes, independent unknown volume and completeness, four explicit method labels; batch-only. | Order-flow research, session reconciliation and independent feed-quality gates. |
| [`volumeprofile`](market/volumeprofile/doc.go) | Exact fixed-grid executed-volume histogram, lowest-index POC and contiguous left-tie value area; batch-only. | Session distribution, auction review, source reconciliation and compatible composite profiles. |
| [`orderbook`](market/orderbook/doc.go) | Full validated immutable L1/L2 sides, exact best-price metrics and prefix imbalance; allocation-free rank access. | Quote-quality gates, depth-feature comparison and displayed-liquidity research. |
| [`impact`](market/impact/doc.go) | Exact filled price cost and jointly observed horizon move/markout, explicit maturity and independently owned rows. | Confirmed execution review, delayed confirmations, feed coverage and fixed-cut replay; [guide](docs/IMPACT.md). |
| [`sessionlevels`](market/sessionlevels/doc.go) | Exact previous completed session high, low and final close over explicit partitions, with shared readiness. | Opening-risk references, holiday-week levels, causal replay and signed spreads. |
| [`candleshape`](market/candleshape/doc.go) | Independently rounded closed OHLC body/shadow proportions, exact direction, separate presence and defined flags, row/column batches and detached results. | Candle morphology, complete feature windows and event context. |
| [`fvg`](market/fvg/doc.go) | Causal three-bar gap events, exact represented-width thresholds, original boundaries and confirmation indices; batch-only. | Versioned event archives, partitioned replay and separate crossing studies. |
| [`doubleturn`](market/doubleturn/doc.go) | Exact consecutive-pivot geometry, strict later neckline crossing and replayable masked close stream. | Causal structural event surveillance. |

<a id="9-evaluation-risk-realized-performance-and-forecast-quality-10"></a>

### 9. Evaluation (10)

**Workflow.**Separate opportunity admission, matured target scoring, cohort survival, sampled equity, net returns, settled cycles and signed losses.

**Boundary.**A good score or low risk does not prove an application decision is admissible; retain masks and exact boundary mass.

[Family README](evaluation/README.md) · [Competing events](examples/competing_event_survival.go) · [Portfolio audit](examples/portfolio_risk_audit.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`drawdown`](evaluation/drawdown/doc.go) | Correctly rounded sampled equity depth, exact maximum witness and first recovery; batch-only. | NAV risk audits, stress-path comparisons and sampled trailing reviews. |
| [`sharpe`](evaluation/sharpe/doc.go) | Exact-input excess-return ratio, explicit population/sample denominator and conditional independently rounded annualization; batch-only. | Manager screening, net-cost strategy review, treasury risk reports. |
| [`sortino`](evaluation/sortino/doc.go) | Exact target-relative full-count downside RMS ratio, independently rounded conditional annualization; batch-only. | Downside-focused mandate comparison, inflation audits and options risk review. |
| [`profitfactor`](evaluation/profitfactor/doc.go) | Exact closed-cycle net PnL aggregation, correctly rounded ratio and explicit undefined reasons; batch-only. | Realized ledger reconciliation, net-cost audits and comparable cohort reviews. |
| [`pairedloss`](evaluation/pairedloss/doc.go) | Exact matched forecast losses and independent coverage; trace or bounded summary, disjoint fold Merge and PLL1. | Matched candidate/baseline quality monitoring. |
| [`walkforward`](evaluation/walkforward/doc.go) | Causal train/calibration/test admission, predetermined risk purge, embargo, independent masks and label maturity. | Delayed telemetry, expanding/rolling model releases and early-stop-safe research; [guide](docs/WALKFORWARD.md). |
| [`forecastscore`](evaluation/forecastscore/doc.go) | Exact paired binary Brier and Gain, original-index coverage, represented-value reliability bins and ECE. | Defect, incident and failure-risk audits; [guide](docs/FORECASTSCORE.md). |
| [`firstpassage`](evaluation/firstpassage/doc.go) | First confirmed competing event, exact signed lattice, explicit uncertainty and proof availability. | Maintenance, deployment and barrier-label audits; [guide](docs/FIRSTPASSAGE.md). |
| [`competingrisk`](evaluation/competingrisk/doc.go) | Grouped Aalen–Johansen, compensated CIFs, explicit observed support and uncertainty boundaries. | Reliability and cohort audits; [guide](docs/COMPETINGRISK.md). |
| [`tailrisk`](evaluation/tailrisk/doc.go) | Exact empirical VaR and rational ES with atomic boundary mass; rational confidence, full-report presets and definition-preserving projections. | Comparable cohorts, exact integer-limit checks and offline risk reports. |

<a id="10-continuous-numerical-optimization-1"></a>

### 10. Numerical optimization (1)

**Workflow.**Supply the exact smooth objective and analytic gradient, then compare the computed stationarity and value against a specialized solver on the same function.

**Boundary.**Strong Wolfe and stationarity do not prove global optimality; error/budget failure has no published incumbent.

[Family README](optim/README.md) · [L-BFGS](docs/LBFGS.md) · [Optimizer comparison](examples/optimizer_model_comparison.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`lbfgs`](optim/lbfgs/doc.go) | Smooth unconstrained minimization with bounded curvature history, strong Wolfe search and explicit stationarity/budget laws. | Nonlinear physical calibration and regularized differentiable losses |

<a id="10-execution-deterministic-feasibility-and-witnesses-1"></a>
<a id="11-execution-deterministic-feasibility-and-witnesses-1"></a>

### 11. Execution (1)

**Workflow.**Model a fixed request against immutable displayed depth with independent per-rank participation, price bounds and optional Buy cash budget.

**Boundary.**A part is only modeled consumption; it cannot become a confirmation or reserve capacity.

[Family README](execution/README.md) · [Sweep](docs/SWEEP.md) · [Liquidity audit candidate](examples/liquidity_execution_audit.go)

| Package | Objective | Typical scenario |
| --- | --- | --- |
| [`sweep`](execution/sweep/doc.go) | Exact full-side modeled consumption with independent participation, inclusive price and buy budget; original-rank witness, rational prices and explicit remaining quantity. | Cash envelope, inventory-exit floor, visible-depth stress and independent policy replay; [guide](docs/SWEEP.md). |

## Runnable composite scenarios

[Scenario index and exact commands](examples/README.md) distinguishes canonical programs, integrated candidates and retained regression witnesses. Programs use explicit file lists and only the standard library plus lvlath. Synthetic/engineered observations are labeled as such; no exchange, device or historical-source validation follows from a fixture.

| Workflow | Representative source | Evidence |
| --- | --- | --- |
| Graph routing, structure, capacity | [Transport](examples/dijkstra_network_operations.go), [university](examples/core_university_network.go), [infrastructure](examples/infrastructure_resilience.go) | Original IDs, matrix and flow witnesses. |
| Lattice and terminal networks | [Grid](examples/dijkstra_grid_navigation.go), [Steiner](examples/mst_steiner_networks.go), [island budget](examples/island_task.go) | Different cost, connectivity and covering objectives. |
| Alignment and retrieval | [DTW](examples/dtw_alignment_workflows.go), [patterns](examples/telemetry_pattern_retrieval.go) | Exact paths/search and empirical SAX shortlist evidence. |
| Causal calibrated forecasting | [Calibrated event candidate](examples/calibrated_event_forecast.go), [competing events](examples/competing_event_survival.go) | Fixed issue/score gates, model/calibration isolation, event/censor witnesses. |
| State, shift and uncertainty | [Adaptive state candidate](examples/adaptive_state_forecasting.go), [reliability candidate](examples/forecast_reliability_monitor.go), [quality](examples/forecast_quality_monitor.go) | Causal priors, mature common targets, distinct alarms and intervals. |
| Models and optimization | [Optimizer candidate](examples/optimizer_model_comparison.go), [calibration and regimes](examples/calibration_and_regimes.go), [recurrent](examples/masked_recurrent_monitor.go) | Same-objective comparisons, frozen factors, masked replay. |
| Execution and structural evidence | [Tape](examples/execution_tape_audit.go), [liquidity candidate](examples/liquidity_execution_audit.go), [structure](examples/market_structure_surveillance.go) | Modeled depth vs confirmed fills, exact volume, event release. |
| Outcome and scenario risk | [Portfolio](examples/portfolio_risk_audit.go), [closed cycles](examples/closed_cycle_risk.go), [stress](examples/stochastic_stress_ensemble.go) | Reconciled capital, empirical tails, deterministic path ensembles. |

```sh
go run ./examples/verify.go -list
go run ./examples/verify.go -only portfolio
go run ./examples/verify.go -repeat
go run ./examples/verify.go -race
```

The verifier checks the complete inventory and output policy. Use `-review` only for explicitly unbaselined programs; repeated execution is not golden-output acceptance. See [the release gate](examples/README.md#release-gate). The ordinary package test command does not execute ignored standalone mains.


## Detailed package reference

The family catalog above owns package selection. The worked examples below are kept intact, grouped by domain, and accompanied by the critical contract needed to interpret their results. Detailed option/error inventories, derivations and package-level examples belong to the linked guides. This is not another API catalog.

### Graph - worked examples and boundaries

#### Weighted shortest paths: choose the result domain

Full Dijkstra gives SSSP and optional predecessor map; target Search, Bidirectional, AStar and BidirectionalAStar publish original EdgeIDs and one route witness, not all distances. Consistent directional estimates and stricter exact-binary64 keys govern target methods. Distinguish unknown, known unreachable, local wall and global cost cutoff; no negative or infinite graph edge weights.

| Need | Public API | Result |
| --- | --- | --- |
| All distances from one source | `dijkstra.Dijkstra(g, sourceID, opts...)` | `*dijkstra.Result` with distance map and optional predecessor map |
| One target, no heuristic | `dijkstra.Search(g, sourceID, targetID, opts...)` | `*dijkstra.PathResult` with original `EdgeIDs` |
| One target, two search directions | `dijkstra.Bidirectional(g, sourceID, targetID, opts...)` | `*dijkstra.PathResult` with certified stopping |
| One target with a **consistent** target estimate | `dijkstra.AStar(g, sourceID, targetID, hT, opts...)` | `*dijkstra.PathResult` |
| Two **consistent** directional estimates | `dijkstra.BidirectionalAStar(g, sourceID, targetID, hT, hS, opts...)` | `*dijkstra.PathResult` |

Read the [owning guide](docs/DIJKSTRA.md) and [`graph/dijkstra/doc.go`](graph/dijkstra/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### MST, graph Steiner, and covering walks: three distinct results

Prim/Kruskal solve exact full-vertex spanning tree or explicit forest with finite weights, including negatives. KMB Steiner instead connects requested terminals on finite nonnegative original edges and returns an approximate installed network. SteinerWalk minimizes covering distance on that validated tree with fixed endpoints; repeated passages and installed weight are different.

| Objective | Public call | Result / guarantee |
| --- | --- | --- |
| Cheapest full-vertex spanning structure | `mst.Kruskal(g)` / `mst.Prim(g, root)` | `*mst.Result`, exact MST; explicit `mst.WithForest()` for MSF |
| Cheap network connecting only named terminals | `mst.SteinerTree(g, terminals, opts...)` | `*mst.SteinerResult`, KMB **approximation** of graph Steiner using original `core.Edge.ID` values |
| Cheapest route covering every edge of one supplied tree | `mst.SteinerWalk(network, startID, endID)` | `*mst.WalkResult`, closed when endpoints agree, fixed-end otherwise; ordered repeated original IDs |

Read the [owning guide](docs/MST.md) and [`graph/mst/doc.go`](graph/mst/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Numerical methods - worked examples and boundaries

#### Matrix: stable cross-feature statistics and reusable linear solvers

Preserve zero/absence and topology provenance in graph adapters. Reusable pivoted LU, Householder QR and SPD Cholesky have distinct domains; no implicit inverse/normal-equation fallback. `SVD` gives economy factors for tall/wide matrices and retains all modes independently of numerical Rank. Covariance uses centered sample moments; direct correlation can remain representable when covariance does not. Factors are immutable; RHS and input views must remain stable. Rank/condition diagnostics and residuals are separate evidence.

| Need | Public API | Essential contract |
| --- | --- | --- |
| Demean many feature columns | `matrix.CenterColumns` | Scale-aware mean; detached nonempty result; zero-element no-op aliases input |
| Compute sample cross-feature variability | `matrix.Covariance` | Divides by `n-1` before restoring large scales; bit-identical symmetric cells |
| Compare correlated features across extreme scales | `matrix.Correlation` | Direct Pearson; constant columns have zero row and diagonal |
| Unit-length finite feature rows | `matrix.NormalizeRowsL2` | Scaled sum of squares; reports original row norms; true overflow returns error |
| Solve a square full-rank system | `matrix.FactorLU` | Deterministic row-pivoted `PA=LU`; reusable and detached |
| Fit a tall full-column-rank model | `matrix.FactorQR` / `SolveLeastSquares` | Column-pivoted Householder; no normal-equation or minimum-norm fallback |
| Solve a symmetric SPD system | `matrix.FactorCholesky` | Explicit symmetry tolerance; positive definiteness checked during factorization |
| Decompose a rectangular measurement matrix | `matrix.SVDDefault` / `SVD` | One-sided Jacobi economy modes; no Gram normal equations; diagnostic nonconvergence |

| Need | API | Interpretation |
| --- | --- | --- |
| First direct economy decomposition | `matrix.SVDDefault(ctx, A)` | Canonical default; all k modes are returned |
| Tune normalized correlation | `matrix.SVDWithTolerance(ctx, A, t)` | `t` is convergence, not rank truncation |
| Bound full Jacobi sweeps | `matrix.SVDWithMaxIterations(ctx, A, sweeps)` | Budget, not rotation count |
| Set both policies | `matrix.SVD(ctx, A, matrix.SVDOptions{...})` | Exact canonical result/error contract |

The three current **solve** domains are intentionally strict. QR rejects wide and rank-deficient inputs; Cholesky rejects matrices outside the accepted symmetry/SPD domain; LU reports numerical rank loss. None silently switches to SVD, ridge, diagonal jitter or another objective. Separately, `matrix.SVD` is implemented for rectangular decomposition; it does not return a least-squares solution or activate `pca.ThinSVD`. Existing `LUDecompose`/`QRDecompose` are **legacy unpivoted and square-only** interfaces with distinct output conventions.

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/numeric/matrix"
)

func main() {
	design, err := matrix.NewDense(3, 2)
	if err != nil {
		fmt.Println("design:", err)
		return
	}
	if err = design.Fill([]float64{1, 0, 1, 1, 1, 2}); err != nil {
		fmt.Println("design data:", err)
		return
	}
	rhs, err := matrix.NewDense(3, 1)
	if err != nil {
		fmt.Println("rhs:", err)
		return
	}
	if err = rhs.Fill([]float64{8, 11, 14}); err != nil {
		fmt.Println("rhs data:", err)
		return
	}
	fit, err := matrix.SolveLeastSquares(context.Background(), design, rhs, matrix.FactorOptions{})
	if err != nil {
		fmt.Println("least squares:", err)
		return
	}
	fmt.Printf("unknowns=%d, rank=%d, rhs=%d\n", fit.Solution.Rows(), fit.Rank, len(fit.ResidualNorms))

	// Output: unknowns=2, rank=2, rhs=1
}
```

Read the [owning guide](docs/MATRICES.md) and [`numeric/matrix/doc.go`](numeric/matrix/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Stats: stable reductions and train-only feature calibration

Stable scalar moments combine an exact binary-input mean sum with compensated scaled approximate Welford/Chan second moments. A wide intermediate M2 need not imply final variance overflow. Merge completed partitions in a fixed order. FitStandardizer freezes training column coordinates with explicit DDOF/constant policy; reuse them for holdout even when a formerly constant channel changes.

| Need | API | Contract highlight |
| --- | --- | --- |
| Stable population/sample statistics | `stats.SummarizePopulation` / `stats.SummarizeSample` | Compensated Welford `M2` and exact binary mean sum |
| Streaming and partitioned statistics | `stats.Moments.Update` / `Merge` / `Summary` | Error-atomic mutation; scaled Chan merge; checked `uint64` count |
| Train-only feature normalization | `stats.FitStandardizer` | One fitted mean/scale per matrix column, immutable model |
| Explicit population/sample fitting | `stats.FitPopulationStandardizer` / `FitSampleStandardizer` | Fixed DDOF, caller-selected constant policy |
| Heldout inference and reconstruction | `Model.Transform` / `InverseTransform` | No refit, detached dense outputs, stable affine arithmetic |

This short example demonstrates two independent contracts: sample variance on a large offset and the difference between a constant training feature and a novel heldout value.

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
)

func main() {
	batch := []float64{1e12 + 1, 1e12 + 2, 1e12 + 3}
	result, err := stats.SummarizeSample(batch)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("sample variance: %.0f\n", result.Variance)

	training, err := matrix.NewDense(3, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	for row := 0; row < 3; row++ {
		if err = training.Set(row, 0, 5); err != nil {
			fmt.Println(err)
			return
		}
	}
	fit, err := stats.FitPopulationStandardizer(training, stats.UnitScaleConstant)
	if err != nil {
		fmt.Println(err)
		return
	}
	heldout, err := matrix.NewDense(1, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	if err = heldout.Set(0, 0, 7); err != nil {
		fmt.Println(err)
		return
	}
	standardized, err := fit.Model.Transform(heldout)
	if err != nil {
		fmt.Println(err)
		return
	}
	novel, err := standardized.At(0, 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("heldout constant-feature deviation: %.0f\n", novel)

	// Output:
	// sample variance: 1
	// heldout constant-feature deviation: 2
}
```

Read the [owning guide](docs/STATS.md) and [`numeric/stats/doc.go`](numeric/stats/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Information: discrete distribution shift

Equal-weight discrete Jensen–Shannon divergence uses exact count admission on one frozen ordered dictionary and stable per-bin contributions in nats. Proportional counts give exactly zero; rare differences need not round away. Compare availability and feature distributions separately; JS neither proves concept drift nor selects a retraining policy.

Read the [owning guide](docs/INFORMATION.md) and [`numeric/information/doc.go`](numeric/information/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Time series - worked examples and boundaries

#### Series: grid validation before causal features

Grid admission and causal transforms are separate from alignment. `Validate` reports exact integer-nanosecond gaps; `Difference`, `Lag`, and returns preserve supplied indices with an explicit Valid mask. A difference may cross a missing timestamp; require complete runs for downstream windows instead of filling absent grid cells.

```go
package main

import (
	"errors"
	"fmt"

	"github.com/lvlath/go/timeseries/series"
)

func main() {
	timesNS := []int64{0, 10, 30}
	observations := []float64{2, 4, 8}

	grid, err := series.Validate(timesNS, observations, series.GridOptions{
		CadenceNS: 10,
		AllowGaps: true,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	changes, err := series.Difference(observations, 1)
	if err != nil {
		fmt.Println(err)
		return
	}

	fmt.Println("gaps:", grid.Gaps)
	fmt.Println("differences:", changes.Values, changes.Valid)

	_, err = series.Validate(timesNS, observations, series.GridOptions{CadenceNS: 10})
	fmt.Println("strict grid rejected:", errors.Is(err, series.ErrGap))
}
```

Output:

```text
gaps: [{1 1}]
differences: [0 2 4] [false true true]
strict grid rejected: true
```

Read the [owning guide](docs/SERIES.md) and [`timeseries/series/doc.go`](timeseries/series/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="asof-causal-evidence"></a>

#### ASOF: what was known at a decision?

Among deliveries available by DecisionNS, select the maximum (EventNS, Revision, AvailableNS); input must be ordered by (AvailableNS, EventNS, Revision). Invalid winner blocks earlier valid data, and age is measured from the event. `Join` validates even future rows; only Ready admits payload. Use JoinAt for an isolated query, JoinExact for zero age.

Read the [owning guide](docs/ASOF.md) and [`timeseries/asof/doc.go`](timeseries/asof/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="clockbounds-causal-offset"></a>

#### ClockBounds: uncertainty before temporal alignment

Use `Estimate(ctx, probes, opts)` or `EstimateAt(ctx, probes, opts, atNS)` with one identified clock pair, one epoch and only the available prefix. The latter replaces only the cutoff. The exact inclusive envelope retains both original witnesses when Used is positive; Conflict outranks Insufficient. Bounded is not proof of trajectory feasibility, source identity or event freshness. Reject later deliveries instead of silently filtering them, and widen signed endpoints before computing their difference.

[Owning guide](docs/CLOCKBOUNDS.md) · [Five executable workflows](timeseries/clockbounds/example_test.go) · [Clock evidence replay](examples/clock_evidence.go).

#### ACF: explicit sample autocorrelation over a fixed observation window

One complete fixed window, one mean (or explicit zero origin), and a stated common or lag-adjusted denominator produce ACF and PairCounts. Lag-adjusted is not generally PSD-compatible; use common denominator for downstream covariance assumptions. A repeat peak is diagnostic, not a causal predictor or automatic order selection.

| Need | Public call | Critical interpretation |
| --- | --- | --- |
| Default centered sample ACF | `acf.ComputeDefault(values,maxLag)` | Shared `S0` denominator; exact-arithmetic Toeplitz PSD-compatible |
| Adjust for actual pair count | `acf.ComputeLagAdjusted(values,maxLag)` | Multiplies by `n/(n-k)`; may exceed `[-1,1]`, not generally PSD |
| Preserve a physical zero origin | `acf.ComputeUncentered(values,maxLag)` | Raw second moment; `Result.Mean=0` is a mode marker |
| Raw moment and pair correction | `acf.ComputeUncenteredLagAdjusted(values,maxLag)` | Both policies explicit; no hidden centering |
| Full explicit control | `acf.Compute(values,maxLag,acf.Options{...})` | The sole canonical kernel; no FFT fallback |

```go
package main

import (
    "fmt"

    "github.com/lvlath/go/timeseries/acf"
)

func main() {
    readings := []float64{1, 2, 3}
    common, err := acf.ComputeDefault(readings, 2)
    if err != nil {
        fmt.Println("common:", err)
        return
    }
    adjusted, err := acf.ComputeLagAdjusted(readings, 2)
    if err != nil {
        fmt.Println("adjusted:", err)
        return
    }
    fmt.Printf("lag-2 common=%+.1f adjusted=%+.1f pairs=%d\n",
        common.Values[2], adjusted.Values[2], adjusted.PairCounts[2])
    // Output: lag-2 common=-0.5 adjusted=-1.5 pairs=1
}
```

Read the [owning guide](docs/ACF.md) and [`timeseries/acf/doc.go`](timeseries/acf/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### PACF: partial lag dependence and Durbin-Levinson prediction variance

Common-n covariance and Durbin–Levinson yield partial correlations and order-wise prediction variance. Preserve Count, lag horizon and centering choice; do not clip negative/failed recursion into a fitted model. Use PACF to propose AR orders, then fit and validate separately.

| Need | Public API | Meaning |
| --- | --- | --- |
| Explicit lag and origin | `pacf.Compute(ctx,x,pacf.Options{MaxLag:L,Center:true})` | Canonical calculation, inclusive `L<n` |
| Mean-adjusted PACF | `pacf.ComputeCentered(ctx,x,L)` | Fits one full-window mean |
| Physical-zero PACF | `pacf.ComputeUncentered(ctx,x,L)` | Raw second moments, **no centering** |
| One coefficient | `pacf.ComputeAtLag(ctx,x,m,true)` | Projects full recursion through order `m` |
| Independent result | `result.Clone()` / `result.IsNil()` | Detached curves, nil-safe `core.Nilable` behavior |

The exact small fixture below exposes the difference between ordinary and
partial autocorrelation at lag two. A practical AR-order investigation
should instead use a sufficiently long, complete training window and
independent chronological holdout evaluation.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/timeseries/pacf"
)

func main() {
    // Three centered readings give gamma=[2/3,0,-1/3].
    profile, err := pacf.ComputeCentered(context.Background(), []float64{1, 2, 3}, 2)
    if err != nil {
        fmt.Println("PACF:", err)
        return
    }
    fmt.Printf("samples=%d PACF(1)=%.1f PACF(2)=%.1f V(2)=%.1f\n",
        profile.Count, profile.Values[1], profile.Values[2],
        profile.PredictionVariance[2])
    // Output: samples=3 PACF(1)=0.0 PACF(2)=-0.5 V(2)=0.5
}
```

Read the [owning guide](docs/PACF.md) and [`timeseries/pacf/doc.go`](timeseries/pacf/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### PAA: fractional compression without losing observations

Use equal-duration fractional segments, not floor blocks. Each rational boundary preserves partial sample overlap; means are rounded from exact weighted binary-input sums. `segments==n` is a detached bitwise identity. TransformRange uses local coordinates, Means discards geometry. No timestamp resampling.

| Need | API | Why |
| --- | --- | --- |
| Retain means, exact segment geometry and length | `paa.Transform(values, segments)` | Canonical `*paa.Result` for safe composition with SAX and lower-bound proofs. |
| Reduce one half-open interval without unchecked slicing | `paa.TransformRange(values, start, end, segments)` | The returned boundaries are **local to the selected interval**. |
| Produce a value-only feature vector | `paa.Means(values, segments)` | Projects only means; uses the same canonical kernel, but discards geometry. |

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/timeseries/paa"
)

func main() {
	result, err := paa.Transform([]float64{0, 2, 4, 6, 8}, 2)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("PAA: %.1f, %.1f; boundary: %d/%d\n", result.Values[0], result.Values[1], result.Segments[0].RightNumerator, result.Segments[0].Denominator)
	// Output: PAA: 1.6, 6.4; boundary: 5/2
}
```

Read the [owning guide](docs/PAA.md) and [`timeseries/paa/doc.go`](timeseries/paa/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### SAX: compact symbolic signatures with an explicit Euclidean bound

PAA means become symbol indices using explicit Gaussian or custom breakpoints and a frozen EncodingID. Raw preserves original units; ZPopulation normalizes each window and requires an explicit constant policy. The following lower bound is in the selected transformed Euclidean space, not arbitrary DTW. Q=[0,0,1], C=[0,1,1] with .25/.75 cuts give positive MINDIST yet DTW zero. Adjacent bins can have zero gap; identity is compatibility, not authentication.

| Need | Public surface | Why it matters |
| --- | --- | --- |
| One normalized window | `sax.EncodeGaussian(values, segments, alphabet)` | Window-local population Z-score, pinned Gaussian quantiles; constant input is rejected by default. |
| Preserve absolute units | `sax.EncodeRaw(values, segments, alphabet)` | Identity transform; Gaussian bins are used unchanged, without any claim that the input is Gaussian. |
| Calibrate physical thresholds | `sax.EncodeRawWithBreakpoints(values, segments, breakpoints, label)` | Explicit custom bins with right-boundary equality; label is audit-only. |
| Reuse a fixed policy | `sax.NewEncoder(opts)` → `encoder.Encode(values)` | Immutable copied thresholds and SHA-256 policy identity; detached words per call. |
| Compare compatible symbolic words | `encoder.Mindist(left, right)` | Euclidean lower-bound dissimilarity with fractional factor `sqrt(n/w)`, after independent shape and identity checks. |
| Occasional pairwise bound | `sax.MindistValues(left, right, opts)` | Canonical encode-encode-compare wrapper; no index or recall guarantee. |

$$
\mathrm{MINDIST}(\hat Q,\hat C)\le D_{\mathrm{PAA}}(\bar Q,\bar C)\le D_{\mathrm{Euclidean}}(Q^*,C^*).
$$

![SAX Euclidean lower-bound inequality](https://latex.codecogs.com/svg.image?%5Cmathrm%7BMINDIST%7D%5Cle%20D_%7B%5Cmathrm%7BPAA%7D%7D%5Cle%20D_%7B%5Cmathrm%7BEuclidean%7D%7D%28Q%5E%2A%2CC%5E%2A%29)

A runnable, auditable CPU saturation example uses custom percentage boundaries rather than pretending raw percentages follow a Gaussian distribution:

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/timeseries/sax"
)

func main() {
	baseline := []float64{35, 35, 35, 35, 35, 35, 35, 35}
	saturated := []float64{35, 35, 35, 35, 90, 90, 90, 90}
	opts := sax.Options{
		Segments:      4,
		Alphabet:      5,
		Normalization: sax.Raw,
		Breakpoints:   []float64{20, 40, 60, 80},
		BreakpointID:  "cpu-percent-v1",
	}
	encoder, err := sax.NewEncoder(opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	normal, err := encoder.Encode(baseline)
	if err != nil {
		fmt.Println(err)
		return
	}
	abnormal, err := encoder.Encode(saturated)
	if err != nil {
		fmt.Println(err)
		return
	}
	bound, err := encoder.Mindist(normal, abnormal)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("words: %v vs %v\n", normal.Symbols, abnormal.Symbols)
	fmt.Printf("Euclidean lower bound: %.0f\n", bound)
	// Output:
	// words: [1 1 1 1] vs [1 1 4 4]
	// Euclidean lower bound: 80
}
```

Read the [owning guide](docs/SAX.md) and [`timeseries/sax/doc.go`](timeseries/sax/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### TFSAX: exact-DTW/SAX retrieval research without inventing an encoder

No admitted TFSAX encoder or certified symbolic DTW pruning. Exact reference uses full absolute-cost DTW; SAX TopM is an approximate shortlist with strict-ID Recall@K. Freeze raw temporal supports before overlapping windows; use independent queries, corpus digests and per-family evidence. Admission thresholds (zero false exclusions, recall ≥ .99, missed-best ≤ .01, ≥2× median speedup at ≤2× measured memory) are research requirements, not achievements. All experiment policies are typed Go values.

| Research question | Current Go surface | Guarantee |
| --- | --- | --- |
| What are the full-universe nearest neighbors under the accepted scalar DTW? | `ScanExact`, `RunExactReference` | Exact full scan, fixed endpoints, absolute-cost `dtw.Align`, sorted `(DTW, CandidateID)` |
| Can classical SAX rank a smaller set of candidates for exact DTW refinement? | `PrepareSAXIndex` + `SAXIndex.Search`, `RunAvailableComparison` | Heuristic TopM, with `Diagnostics.Exact=false`; empirical Recall@K only |
| Can an unproven lower bound certify DTW exclusions? | `ScanLBConservative`, `LBKeoghAbsolute` | Diagnostic only; exact pruning refuses with `ErrUncertifiedBound` |
| Is the proposed TFSAX algorithm defined well enough to deploy? | `Definition`, `ValidateDefinition`, `Run` | **NOT ADMITTED** without formal mathematics, independent reference and full four-arm evidence |

```go
// Run inside a function with ctx context.Context and ordinary Go imports.
corpus, err := tfsax.GenerateFamily(tfsax.FamilyMotif, 701, 24, 24)
if err != nil { return err }
independent, err := tfsax.GenerateFamily(tfsax.FamilyMotif, 1701, 1, 24)
if err != nil { return err }
query := tfsax.Query{Values: independent[0].Values, TopK: 3}
exact, err := tfsax.ScanExact(ctx, corpus, query, 4)
if err != nil { return err }
approx, err := tfsax.ScanSAXWithOptions(ctx, corpus, query,
    tfsax.SAXSearchOptions{Window: 4, Shortlist: 10, Segments: 6, Alphabet: 8})
if err != nil { return err }
recall := tfsax.RecallAtK(approx.Candidates, exact.Candidates)
// recall is an empirical observation; approx.Diagnostics.Exact remains false.
_ = recall
```

Read the [owning guide](docs/TFSAX.md) and [`timeseries/tfsax/doc.go`](timeseries/tfsax/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Pivots: strict local extrema and their confirmation time

Strict left/right extrema on complete masked windows; ties reject, Index locates the center and KnownAt=i+R is the mathematical confirmation. Actual delivery may be later. The strict maximum condition below has its symmetric minimum counterpart. Gap handling and stream replay preserve original indices.

For left/right shoulders $L,R$ and candidate index $i$, the earliest confirmation index is $j$.

$$
W=L+R+1,\quad j=i+R,\quad x_i> x_k\quad\forall k\in[i-L,i+R],\ k\ne i.
$$

Reverse the inequality for a trough. Equal competitors suppress an extremum. A gap resets the valid suffix; actual release may follow `KnownAt`.

Read the [owning guide](docs/PIVOTS.md) and [`timeseries/pivots/doc.go`](timeseries/pivots/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="cusum-mean-shift"></a>

#### CUSUM: causal mean-shift evidence with exact rounding and atomic continuation

Two-sided frozen-baseline alarms use exact represented-value normalization and independently rounded candidate updates. Up wins simultaneous crossings, both sums reset on either alarm or gap, original indices survive. Analyze publishes Events and complete Final; PushBatch is atomic. No automatic retraining or backdating. For [1,2,2,-2,-2] with center 0, scale 1, k=.5, h=3, expect Up at 2 with 3.5 and Down at 4 with 3; masking index 3 removes Down.

| Surface | Use |
| --- | --- |
| `Detect` | Sparse events only, non-nil empty slice on silence. |
| `Analyze` / `AnalyzeStandardized` | Detached nilable Result with Events and Final; the latter selects identity normalization. |
| `New` / `Stream.Push` | Single-owner scalar ingestion, no heap allocations on successful Push. |
| `Stream.PushBatch` | All-or-nothing chunk, no partial events or state on error. |
| `Snapshot` / `Restore` / `NewFromState` | Complete v1 continuation; check expected configuration and source identity separately. |

Here $P,N$ are previous sums, $\mu_0,\sigma_0$ the frozen center and positive scale, $k$ the allowance and $h$ the threshold.

$$
z_i=\mathrm{RN}_{64}((x_i-\mu_0)/\sigma_0),\qquad
p_i=\max(0,\mathrm{RN}_{64}(P+z_i-k)),\qquad
n_i=\max(0,\mathrm{RN}_{64}(N-z_i-k)).
$$

Check both finite candidates before the crossing test; a crossing is inclusive at $h$. `Final` is the complete post-scan state.

![CUSUM normalization](https://latex.codecogs.com/svg.image?z_i=%5Coperatorname%7BRN%7D_%7B64%7D%5Cleft%28%5Cfrac%7Bx_i-%5Cmu_0%7D%7B%5Csigma_0%7D%5Cright%29)

Read the [owning guide](docs/CUSUM.md) and [`timeseries/cusum/doc.go`](timeseries/cusum/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Machine learning - worked examples and boundaries

#### OLS: stable factor regression with an immutable prediction model

Column-pivoted QR fits full-rank affine or explicitly no-intercept regression; coefficients are returned in original feature units. Fit on training only; Predict never refits. Rank failure does not silently discard columns or switch to ridge; retain residual and condition diagnostics.

| Need | Public API | Model and failure law |
| --- | --- | --- |
| Affine baseline with intercept | `ols.FitDefault(ctx,x,y)` | Explicit ones column, centered predictors, returned physical coefficients |
| Affine model with uneven predictor scales | `ols.FitStandardized(ctx,x,y)` | Train DDOF=0 scaling; heldout never refits |
| Physically mandatory zero origin | `ols.FitThroughOrigin(ctx,x,y)` | Exactly positive-zero intercept, no centering |
| Origin-constrained and uneven scales | `ols.FitThroughOriginStandardized(ctx,x,y)` | Scale-only transform, never hidden affine correction |
| Custom relative QR rank policy | `ols.Fit(ctx,x,y,ols.Options{...})` | Full-rank gate; invalid option/rank/overflow have distinct sentinels |

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/numeric/matrix"
    "github.com/lvlath/go/ml/ols"
)

func main() {
    // Each training row is temperature (C) and production-shift count.
    training, err := matrix.NewDense(6, 2)
    if err != nil {
        fmt.Println("training:", err)
        return
    }
    if err = training.Fill([]float64{
        15, 2,
        22, 4,
        20, 3,
        28, 5,
        17, 6,
        30, 1,
    }); err != nil {
        fmt.Println("training data:", err)
        return
    }
    energyKWh := []float64{148, 175, 164, 192, 183, 163}

    fit, err := ols.FitStandardized(context.Background(), training, energyKWh)
    if err != nil {
        fmt.Println("regression:", err)
        return
    }

    future, err := matrix.NewDense(1, 2)
    if err != nil {
        fmt.Println("holdout:", err)
        return
    }
    if err = future.Fill([]float64{26, 3}); err != nil {
        fmt.Println("holdout data:", err)
        return
    }
    prediction, err := fit.Model.Predict(context.Background(), future)
    if err != nil {
        fmt.Println("prediction:", err)
        return
    }
    fmt.Printf("rank=%d, forecast=%.2f kWh\n", fit.Rank, prediction[0])
}
```

Read the [owning guide](docs/OLS.md) and [`ml/ols/doc.go`](ml/ols/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Ridge: positive-Lambda regularization of correlated and wide factors

Positive Lambda changes the objective, with no intercept penalty. Protected augmented QR admits collinear/wide designs and avoids normal equations; scaling must preserve the physical loss. Use frozen original-unit predictions. Compare with another optimizer only under identical normalization and penalty.

| Need | Public API | Mathematical policy |
| --- | --- | --- |
| Standard affine shrinkage | `ridge.FitWithLambda(ctx,x,y,lambda)` | Physical slopes penalized; free intercept |
| Scaled correlated factors | `ridge.FitStandardized(ctx,x,y,lambda)` | Penalize optimization-coordinate slopes |
| Physical zero-origin law | `ridge.FitThroughOrigin(ctx,x,y,lambda)` | No intercept or centering |
| Zero origin with population scaling | `ridge.FitThroughOriginStandardized(ctx,x,y,lambda)` | Scale-only, no implicit affine offset |
| Custom rank policy | `ridge.Fit(ctx,x,y,ridge.Options{...})` | Mandatory Lambda; `RankTolerance` controls QR cutoff |

![Ridge loss with unpenalized intercept](https://latex.codecogs.com/svg.image?J%28b%2C%5Ctheta%29%3D%5Cfrac%7B1%7D%7B2n%7D%5Csum_%7Bi%3D1%7D%5En%28y_i-b-z_i%5E%5Ctop%5Ctheta%29%5E2%2B%5Cfrac%7B%5Clambda%7D%7B2%7D%5C%7C%5Ctheta%5C%7C_2%5E2%2C%5Cqquad%5Clambda%3E0.)

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/numeric/matrix"
    "github.com/lvlath/go/ml/ridge"
)

func main() {
    // Two perfectly correlated synthetic signals plus an independent one.
    train, err := matrix.NewDense(5, 3)
    if err != nil { fmt.Println("matrix:", err); return }
    if err = train.Fill([]float64{
        1, 1, 10,
        2, 2, 12,
        3, 3, 11,
        4, 4, 16,
        5, 5, 14,
    }); err != nil { fmt.Println("training:", err); return }

    fit, err := ridge.FitStandardized(
        context.Background(), train, []float64{3.1, 4.9, 6.8, 9.4, 11.2}, 0.2,
    )
    if err != nil { fmt.Println("fit:", err); return }

    future, err := matrix.NewDense(2, 3)
    if err != nil { fmt.Println("future:", err); return }
    if err = future.Fill([]float64{6, 6, 17, 2, 2, 9}); err != nil {
        fmt.Println("future data:", err)
        return
    }
    forecast, err := fit.Model.Predict(context.Background(), future)
    if err != nil { fmt.Println("forecast:", err); return }
    fmt.Printf("forecasted points=%d objective=%.4f\n", len(forecast), fit.Objective)
}
```

Read the [owning guide](docs/RIDGE.md) and [`ml/ridge/doc.go`](ml/ridge/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="logistic-binary-event-probabilities"></a>

#### Logistic: binary event probabilities with explicit prior anchoring

Binary logistic fitting uses stable log-loss, slope-only L2 and explicit balanced intercept prior mass a; divide the data-plus-prior loss by n, not n+a. Verified stationarity is not test quality. Freeze coefficients and score a common mature holdout. The loss below uses the binary softplus law; see the guide for the prior and exact options.

Here `b` is the intercept, `w` the slopes, `a` the balanced prior mass, `n` the number of real rows, and `ell` the binary log loss.

$$
J=\frac{\sum_i\ell(b+x_i^Tw,y_i)+a\ell(b,1/2)}{n}+\frac{\lambda}{2}\|w\|_2^2.
$$

Normalize by real rows `n`, not `n+a`; never penalize the intercept. A single observed class with zero prior gives `ErrSingleClass`; positive prior retains `SingleClass=true`. `FitL2` disables the prior explicitly.

Read the [owning guide](docs/LOGISTIC.md) and [`ml/logistic/doc.go`](ml/logistic/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="gbdt-histogram-binary-boosting"></a>

#### GBDT: deterministic nonlinear binary probabilities

Histogram binary logistic boosting fits observed training-only quantile cuts with deterministic split ordering, positive class support for both classes, explicit tree/leaf and resource bounds. Frozen trees predict margins/probabilities; no hidden early stop or tuning on test. Compare common matured Brier and reliability.

Read the [owning guide](docs/GBDT.md) and [`ml/gbdt/doc.go`](ml/gbdt/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="isotonic-binary-calibration"></a>

#### Isotonic: exact monotone binary calibration

Exact weighted PAVA compares count products before division and merges into maximal monotone plateaus. Frozen interpolation (StepLeft or Linear) and out-of-range Reject/Clamp are explicit; no refit on heldout labels. Calibrate independently of the base scorer and assess on later common rows.

Read the [owning guide](docs/ISOTONIC.md) and [`ml/isotonic/doc.go`](ml/isotonic/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="conformal-regression-intervals"></a>

#### Conformal: exact-rank regression interval calibration

Split-conformal regression expands frozen point/interval bounds by a nonnegative score. The exact one-based rank is ceil((n+1)(1−alpha)); rank n+1 means unavailable, not zero or maximum finite radius. Outward-rounded closed bounds never narrow. Coverage depends on exchangeability, not just chronology.

Read the [owning guide](docs/CONFORMAL.md) and [`ml/conformal/doc.go`](ml/conformal/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### PCA: frozen orthogonal factors and auditable reconstruction

Fit a covariance eigenbasis on training observations with rank/eigenpair diagnostics; frozen projection/reconstruction preserves original coordinate policy. Covariance rank is not direct SVD rank. Use a separate calibration residual cohort for any anomaly threshold; do not use test data to choose basis or scale.

Read the [owning guide](docs/PCA.md) and [`ml/pca/doc.go`](ml/pca/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### LSTM: immutable IFGO inference with masked batches and stateful continuation

Frozen one-layer unidirectional IFGO inference with explicit feature order and `[B,T,D]` length masks; no training. Chunk-local valid prefixes preserve Final hidden/cell state, padding remains zero. ModelID checks parameter identity, not authentication; keep trusted weights and external cursor.

| Need | Public API | Important behavior |
| --- | --- | --- |
| Import trusted numerical weights | `lstm.Import(lstm.Weights{...})` | Owns copies of Input `[4H,D]`, Recurrent `[4H,H]`, combined Bias `[4H]`; freezes `Model.ID()` |
| Run all steps with zero initial state | `model.InferDefault(ctx, input)` | Full batch, final-only result; no Sequence buffer |
| Extract final state from a masked batch | `model.InferFinal(ctx, input, lengths, initial)` | Masked steps never update either Hidden or Cell |
| Extract every valid recurrent feature | `model.InferSequence(ctx, input, lengths, initial)` | `[B,T,H]` Sequence; padded positions are exactly zero |
| Continue an ordered session | `model.InferChunk(ctx, chunk, localLengths, previous, opts)` | Uses both `previous.Final` matrices and verifies `ModelID` |
| Select the full behavior explicitly | `model.Infer(ctx, input, lengths, initial, lstm.Options{...})` | Canonical facade; all wrappers delegate to it |

A compact first-use example (illustrative, **synthetic** weights):

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/ml/lstm"
	"github.com/lvlath/go/numeric/matrix"
)

func main() {
	// H=1, D=1; IFGO gates have four input and four recurrent rows.
	wi, err := matrix.NewDense(4, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	wr, err := matrix.NewDense(4, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	if err = wi.Fill([]float64{0.2, 0.1, 0.3, -0.1}); err != nil {
		fmt.Println(err)
		return
	}
	model, err := lstm.Import(lstm.Weights{
		Input: wi, Recurrent: wr, Bias: []float64{0, 0, 0.05, 0}, Hidden: 1,
	})
	if err != nil {
		fmt.Println(err)
		return
	}

	// Second row is masked after its first observation; all padding remains finite.
	input := lstm.Tensor3{Batch: 2, Time: 3, Features: 1,
		Data: []float64{0.2, 0.3, 0.4, 0.5, 0, 0}}
	result, err := model.InferSequence(context.Background(), input, []int{3, 1}, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("sequence shape: %dx%dx%d\n", result.Sequence.Batch, result.Sequence.Time, result.Sequence.Features)
	fmt.Println("second-row padding zero:", result.Sequence.Data[4] == 0 && result.Sequence.Data[5] == 0)
	fmt.Println("final state shape:", result.Final.Hidden.Rows(), result.Final.Hidden.Cols())
	// Output:
	// sequence shape: 2x3x1
	// second-row padding zero: true
	// final state shape: 2 1
}
```

Read the [owning guide](docs/LSTM.md) and [`ml/lstm/doc.go`](ml/lstm/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Stochastic computation - worked examples and boundaries

#### RNG: pinned stochastic streams, not process-global randomness

Version-pinned SHA-256/PCG-DXSM logical-path streams, open uniform and cached normal draws. One owner per stream; pin seed/path identity and revision, not scheduling. Not a cryptographic PRNG or proof of statistical independence.

| Need | Public API | Contract |
| --- | --- | --- |
| Persistent stream for one path | `rng.NewFactory().Stream(seed,pathID)` or `rng.NewStream(seed,pathID)` | One fresh mutable object, one goroutine owner |
| Strict open uniform | `stream.UniformOpen()` | One raw word, `2^-53 ≤ U ≤ 1−2^-53` |
| Standard-normal shock | `stream.Normal()` | Box-Muller cosine first; sine spare cached |
| Caller-owned random vectors | `factory.FillUint64`, `FillUniformOpen`, `FillNormal` | New stream per batch call; writes ascending indices |
| Exact conversion test | `rng.UniformOpenFromUint64(raw)` | Pure raw-word mapping, including forced endpoints |
| Replay identity | `factory.Version()` | Pin with seed, logical pathID, input revision and math model |

```go
package main

import (
    "fmt"
    "math"

    "github.com/lvlath/go/stochastic/rng"
)

func main() {
    factory := rng.NewFactory()
    path := factory.Stream(0, 42) // Seed zero and logical path 42 are valid.
    shock := path.Normal()
    eventCode := path.Uint64()     // Raw draw preserves a pending Gaussian spare.
    secondShock := path.Normal()   // Returns cached sine with no additional raw draw.

    fmt.Println("finite shocks:", !math.IsNaN(shock) && !math.IsNaN(secondShock))
    fmt.Printf("maintenance-event-code: %02x\n", byte(eventCode))
    fmt.Println("version:", factory.Version())
    // Output:
    // finite shocks: true
    // maintenance-event-code: ea
    // version: pcg-dxsm128-sha256le-u52-boxmuller-v1
}
```

Read the [owning guide](docs/RNG.md) and [`stochastic/rng/doc.go`](stochastic/rng/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Bootstrap: reproducible dependent-data resampling without hiding statistics

Moving/Circular/Stationary block index replicates preserve declared dependence geometry. Pin plan and RNG identity; consume only complete rows, map indices to the same aligned source and forbid blocks crossing unsupported gaps. The kernel produces indices, not a confidence interval or a chosen statistic.

| Objective | API / `Plan.Kind` | Source behavior |
| --- | --- | --- |
| Respect the observed source boundary | `SampleMovingIndices` / `MovingBlocks` | Draw fixed contiguous, nonwrapping blocks |
| Treat the source as cyclic | `SampleCircularIndices` / `CircularBlocks` | Draw fixed blocks with cyclic continuation |
| Generate geometric runs of expected length B | `SampleStationaryIndices` / `StationaryBlocks` | Restart with exact probability `1/B` |
| Persist one fully specified reproducible experiment | `SampleIndices(ctx,rows,Plan)` | Every replicate uses a separate Seed + logical row stream |

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/stochastic/bootstrap"
)

func main() {
    // Training-only daily percentage returns from a synthetic volatility burst.
    returns := []float64{
        0.3, -0.2, 0.5, -0.6, -1.8, -1.4,
        -1.1, 0.2, 0.4, -0.3, 0.1, -0.2,
    }
    plan := bootstrap.Plan{
        Kind: bootstrap.StationaryBlocks,
        Length: len(returns), BlockLength: 4,
        Replicates: 80, Seed: 0,
    }
    result, err := bootstrap.SampleIndices(context.Background(), len(returns), plan)
    if err != nil {
        fmt.Println("resampling:", err)
        return
    }

    // Every statistic is computed *outside* the sampler. The same source
    // index could also select an aligned predictor row or a second asset.
    worstLosses := make([]float64, result.Completed)
    for r, row := range result.Indices {
        worst := -returns[row[0]]
        for _, index := range row[1:] {
            loss := -returns[index]
            if loss > worst {
                worst = loss
            }
        }
        worstLosses[r] = worst
    }
    fmt.Printf("scenario paths=%d, loss estimates=%d, replay ID set=%t\n",
        result.Completed, len(worstLosses), result.RNG != "")
    // Output: scenario paths=80, loss estimates=80, replay ID set=true
}
```

Read the [owning guide](docs/BOOTSTRAP.md) and [`stochastic/bootstrap/doc.go`](stochastic/bootstrap/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Monte Carlo: independent paths, deterministic parallel reduction and exact quantiles

Bounded parallel independent vector sampling uses per-path streams and ordered moment reduction; optional exact empirical quantiles still materialize sample data internally. Check Count, Complete and resource budgets; never reduce an incomplete model prefix as terminal payoff. Sampling SE is conditional on supplied model.

| Need | Public facade | Contract |
| --- | --- | --- |
| Complete configuration and reproducible experiment | `montecarlo.Run(ctx,plan,sampler)` | Canonical `*Result`; validates options, dimension and memory before `Sample` |
| Mean/sample variance/SE without raw paths | `montecarlo.Estimate(ctx,paths,seed,sampler)` | Serial default, no `Paths × d` matrix |
| Parallel mean-only estimation | `montecarlo.EstimateParallel(ctx,paths,seed,workers,sampler)` | Fixed per-path streams, single ordered reducer |
| Empirical percentiles of every simulated path | `montecarlo.RunWithQuantiles(ctx,plan,levels,sampler)` | Continuous type-7 quantiles; raw values stored privately even if `Samples=nil` |
| Explicit path-by-feature audit table | `montecarlo.RunWithSamples(ctx,plan,sampler)` | Detached matrix, path-ID row order and strict partial prefix |

The following complete example models an illustrative **one-hour microgrid capacity shortfall**, returning `[unservedMW,shortfallIndicator]`. It estimates average unmet load, the probability of any unmet load, and the empirical 95th-percentile unmet load. The demand and supply distributions are explicit model assumptions, not observations from a real utility or a validated dispatch optimizer.

```go
package main

import (
    "context"
    "fmt"
    "math"

    "github.com/lvlath/go/stochastic/montecarlo"
    "github.com/lvlath/go/stochastic/rng"
)

type gridHour struct{}

func (gridHour) Dimension() int { return 2 }

func (gridHour) Sample(ctx context.Context, _ uint64, random rng.RNG) ([]float64, error) {
    if err := ctx.Err(); err != nil {
        return nil, err
    }
    demandMW := math.Max(0, 240+18*random.Normal())
    availableMW := math.Max(0, 245+12*random.Normal())
    unservedMW := math.Max(0, demandMW-availableMW)
    shortfall := 0.0
    if unservedMW > 0 {
        shortfall = 1
    }
    return []float64{unservedMW, shortfall}, nil
}

func main() {
    result, err := montecarlo.RunWithQuantiles(
        context.Background(),
        montecarlo.Plan{Paths: 20_000, Seed: 20261118, Workers: 4},
        []float64{0.95}, gridHour{},
    )
    if err != nil {
        fmt.Println("simulation:", err)
        return
    }
    if !result.Complete {
        fmt.Println("incomplete simulation")
        return
    }
    p95, err := result.Quantiles.At(0, 0)
    if err != nil {
        fmt.Println("quantile:", err)
        return
    }
    fmt.Printf("mean shortfall=%.2f MW; p95=%.2f MW; outage fraction=%.1f%%\n",
        result.Mean[0], p95, 100*result.Mean[1])
}
```

Read the [owning guide](docs/MONTECARLO.md) and [`stochastic/montecarlo/doc.go`](stochastic/montecarlo/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### GBM: exact-in-distribution lognormal paths with explicit physical units

Exact-in-distribution lognormal endpoint steps on strictly increasing elapsed-time grid and matching parameter units. Time conversion changes drift and volatility numerically. Use driver-owned RNG in Monte Carlo and seeded wrapper only for one path; require Complete for terminal payoff. Endpoint paths do not certify continuous barriers.

| Need | Public API | What the result means |
| --- | --- | --- |
| Full explicit-grid GBM path | `gbm.Simulate(ctx,p,grid,random)` | `*Result{Times,Values,Complete}`; complete or valid prefix with error |
| Scalar construction with explicit units | `gbm.SimulatePath(ctx,s0,mu,sigma,unit,times,random)` | Same canonical kernel and error law |
| One-horizon European terminal model | `gbm.SimulateTerminal(ctx,p,horizon,random)` | `[0,horizon]` or initial-only `[0]` at zero horizon |
| Reproducible standalone scenario | `gbm.SimulateSeeded(ctx,p,grid,seed,pathID)` | A fresh `rng.NewStream` addressed by logical path ID |

The following example produces a replayable, synthetic one-year path with event-specific checkpoints; the printed metadata is deterministic without implying that the sampled endpoint is a verified market forecast:

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/stochastic/gbm"
)

func main() {
    params := gbm.Parameters{
        Initial: 100, Drift: 0.03, Volatility: 0.22, Unit: gbm.TimeYears,
    }
    grid := gbm.TimeGrid{
        Values: []float64{0, 0.05, 0.25, 0.75, 1}, Unit: gbm.TimeYears,
    }
    path, err := gbm.SimulateSeeded(context.Background(), params, grid, 20261118, 17)
    if err != nil {
        fmt.Println("simulation:", err)
        return
    }
    if path == nil || !path.Complete {
        fmt.Println("incomplete path")
        return
    }
    fmt.Printf("checkpoints=%d first=%.0f horizon=%.0f year\n",
        len(path.Values), path.Values[0], path.Times[len(path.Times)-1])
    // Output:
    // checkpoints=5 first=100 horizon=1 year
}
```

Read the [owning guide](docs/GBM.md) and [`stochastic/gbm/doc.go`](stochastic/gbm/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Jump Diffusion: compensated Merton shocks over explicit GBM time grids

Experimental Merton compound-Poisson lognormal paths with explicit compensated drift; k is mean relative jump in the formula below. Preserve diffusion–Poisson–mark draw order and zero-intensity GBM parity. Bound Poisson intensity/counts and require complete path before payoff. Parameters are conditional assumptions, not calibration evidence.

| Need | Actual public facade | Important law |
| --- | --- | --- |
| One full irregular jump-aware trajectory | `jumpdiffusion.Simulate(ctx,p,grid,random)` | Canonical kernel; valid completed prefix on runtime failure |
| Model plus existing time slice | `jumpdiffusion.SimulatePath(ctx,p,times,random)` | Times are in `p.Diffusion.Unit` |
| Only the expiry (European payoff) | `jumpdiffusion.SimulateTerminal(ctx,p,T,random)` | `[0,T]` or `[0]`, no intrastep monitoring |
| Replay one logical scenario | `jumpdiffusion.SimulateSeeded(ctx,p,grid,seed,pathID)` | New path-owned RNG |
| Replay one logical expiry | `jumpdiffusion.SimulateTerminalSeeded(ctx,p,T,seed,pathID)` | No global RNG or implicit calendar |

With `N~Poisson(lambda*dt)`, log-jump mean `m` and deviation `s`, the aggregate log jump is `N*m+sqrt(N)*s*Z`. The default `Compensated` mode subtracts the following from proportional drift:

$$
\lambda k,\qquad k=\mathrm{expm1}(m+s^2/2),
$$

The compensation is not applied twice; the caller supplies drift under the selected convention.

![Merton compensator](https://latex.codecogs.com/svg.image?%5Cdisplaystyle%20%5Clambda%5Coperatorname%7Bexpm1%7D%28m%2Bs%5E2%2F2%29)

A small reproducible collateral-risk fixture demonstrates how to use the
canonical seeded facade without relying on any wall clock:

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/stochastic/gbm"
    "github.com/lvlath/go/stochastic/jumpdiffusion"
)

func main() {
    params := jumpdiffusion.Parameters{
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
        context.Background(), params, grid, 2026, 17,
    )
    if err != nil {
        fmt.Println("simulation:", err)
        return
    }
    if path == nil || !path.Complete {
        fmt.Println("incomplete scenario")
        return
    }
    fmt.Printf("points=%d initial=%.0f days=%.0f\n",
        len(path.Values), path.Values[0], 365*path.Times[len(path.Times)-1],
    )
    // Output:
    // points=5 initial=60000 days=90
}
```

Read the [owning guide](docs/JUMPDIFFUSION.md) and [`stochastic/jumpdiffusion/doc.go`](stochastic/jumpdiffusion/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Econometrics - worked examples and boundaries

#### HMM: causal regime filtering, retrospective smoothing and reproducible EM

Categorical/diagonal-Gaussian HMM distinguishes causal filtering, future-conditioned smoothing, Viterbi path and MAP-EM learning. Train independent sequences with true session boundaries, preserve parameter identity and compare later evidence. Hidden-state posterior is not a causal decision made earlier.

| Need | API | Contract / safe interpretation |
| --- | --- | --- |
| Categorical hidden regimes | `hmm.NewCategorical(CategoricalSpec)` | `K×A` emission probabilities, `uint32` symbols in `[0,A)` |
| Independent Gaussian feature coordinates | `hmm.NewGaussian(GaussianSpec)` | `K×D` means and **positive** variances in feature² |
| Single live observation | `Model.FilterStep(ctx, prev, symbolOrVector)` | New detached causal checkpoint; `prev` is never modified |
| Batch last state only | `Model.FilterDefault(ctx, observations)` | `FilterResult.Last` plus cumulative log evidence; **no** historical matrix |
| Causal trajectory | `Model.FilterWithHistory(ctx, observations)` | T×K `P(z_t \ | x_0:t)`, invariant under future append |
| Retrospective regime attribution | `Model.Smooth(ctx, observations)` | T×K `P(z_t \ | x_0:T-1)`, **uses future evidence** |
| One globally consistent path | `Model.Decode(ctx, observations)` | Maximum-joint path, not per-row posterior maxima |
| Learn from independent sessions/cycles | `hmm.FitCategorical` / `hmm.FitGaussian` | Explicit initial parameters, no hidden RNG, no cross-session transitions |

Read the [owning guide](docs/HMM.md) and [`econometrics/hmm/doc.go`](econometrics/hmm/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### ARIMA: fixed-order conditional Gaussian forecasting with anchored levels

Fixed-order nonseasonal conditional Gaussian ARIMA with explicit p,d,q, Schur constraints, burn-in and anchored level reconstruction. Marginal innovation variance is not calibrated forecast error. Preserve historical level/slope anchors and compare a frozen holdout; ErrNotConverged is not a release-ready fit.

| Requirement | Public API | Key contract |
| --- | --- | --- |
| Fixed-order calibration | `arima.Fit(ctx,values,Options{...})` | `p,q=0..8`, `d=0..2`; `Options{}` means white noise without drift |
| Differenced intercept | `arima.FitWithDrift(ctx,values,order)` | Fit `c`, whose long-run differenced mean is `c/(1-sum(phi))` |
| Exactly zero intercept | `arima.FitWithoutDrift(ctx,values,order)` | Fix `c=0`; no hidden recentering |
| Stationary ARMA | `arima.FitARMA(ctx,values,p,q,drift)` | `d=0` convenience facade |
| Integrated white noise | `arima.FitIntegrated(ctx,values,d,drift)` | ARIMA(0,d,0), analytical estimation |
| Validated model | `arima.New(arima.Parameters{...})` | Immutable coefficients, strict AR/MA Schur checks |
| Horizon forecast | `model.Forecast(ctx,history,H)` | Anchored `Mean`, marginal `Variance` and `Horizon` |
| Next observation | `model.ForecastNext(ctx,history)` | Same canonical forecast with H=1 |

![ARIMA differenced-space equation](https://latex.codecogs.com/svg.image?y_t%3D%5CDelta%5Ed%20x_t%3Dc%2B%5Csum_%7Bi%3D1%7D%5Ep%5Cphi_i%20y_%7Bt-i%7D%2B%5Cvarepsilon_t%2B%5Csum_%7Bj%3D1%7D%5Eq%5Ctheta_j%5Cvarepsilon_%7Bt-j%7D)

A minimal operating example projects three days of a reviewed incident
backlog. It deliberately chooses an analytical integrated model to avoid
requiring a nonlinear optimizer for this introduction:

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/econometrics/arima"
)

func main() {
    dailyBacklog := []float64{
        200, 204, 207, 211, 215, 218, 222,
        225, 229, 233, 236, 240, 244,
    }
    fit, err := arima.FitIntegrated(context.Background(), dailyBacklog, 1, true)
    if err != nil {
        fmt.Println("fit:", err)
        return
    }
    forecast, err := fit.Model.Forecast(context.Background(), dailyBacklog, 3)
    if err != nil {
        fmt.Println("forecast:", err)
        return
    }
    fmt.Printf("day+3=%.1f tickets; innovation variance=%.2f tickets^2\n",
        forecast.Mean[2], forecast.Variance[2])
    // Output: day+3=255.0 tickets; innovation variance=0.67 tickets^2
}
```

Read the [owning guide](docs/ARIMA.md) and [`econometrics/arima/doc.go`](econometrics/arima/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### GJR-GARCH: stationary causal volatility and asymmetric downside response

Stationary GJR-GARCH(1,1) conditional variance with leverage, causal state and constrained Gaussian QMLE. Forecast prior to current shock, carry last training state, require convergence plus independent validation. Conditional variance is not realized variation, a tail quantile or margin policy.

| Need | Public API | Honest interpretation |
| --- | --- | --- |
| Validate and freeze parameters | `gjrgarch.New(parameters)` | Immutable, model-identified stationary law |
| Start from the first observation | `model.InitialState(firstReturn,h0)` | Posterior `(epsilon[0],h[0],Steps=1)`; zero State is invalid |
| Update one observation | `model.Step(state,newReturn)` | Uses the **old** residual for new variance; successful hot path allocates no slice |
| Filter a fixed sample | `model.Filter(ctx,returns,h0)` | Detached `[h0,...,h[T-1]]`; no future leakage or partial output |
| Use long-run initialization | `model.FilterStationary(ctx,returns)` | Explicit `Omega/(1-rho)` starting variance |
| Predict next-period variance | `model.ForecastNextVariance(state)` | Exact known-shock first horizon |
| Predict an H-period variance curve | `model.ForecastVariance(state,H)` | One known shock, then `Omega+rho*h` conditional expectations |
| Fit with explicit initial model | `gjrgarch.Fit(ctx,returns,Options{Initial:...})` | Deterministic projected BFGS; error and convergence must both be checked |
| Audit a fixed Gaussian candidate | `gjrgarch.EvaluateGaussianQMLE(ctx,returns,p,floor)` | Negative average loss and five-coordinate **analytic gradient**, not a holdout-continuation score |

![Causal GJR-GARCH variance recurrence](https://latex.codecogs.com/svg.image?h_%7Bt%2B1%7D%3D%5Comega%2B%28%5Calpha%2B%5Cgamma%5Cmathbf%7B1%7D_%7B%5C%7B%5Cepsilon_t%3C0%5C%7D%7D%29%5Cepsilon_t%5E2%2B%5Cbeta%20h_t)

```go
package main

import (
	"fmt"
	"math"

	"github.com/lvlath/go/econometrics/gjrgarch"
)

func main() {
	model, err := gjrgarch.New(gjrgarch.Parameters{
		Omega: 0.00002, Alpha: 0.08, Gamma: 0.14, Beta: 0.72,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	down, err := model.InitialState(-0.03, 0.00030)
	if err != nil {
		fmt.Println(err)
		return
	}
	up, err := model.InitialState(0.03, 0.00030)
	if err != nil {
		fmt.Println(err)
		return
	}
	downVariance, err := model.ForecastNextVariance(down)
	if err != nil {
		fmt.Println(err)
		return
	}
	upVariance, err := model.ForecastNextVariance(up)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("downside_greater=%t down_sigma=%.2f%% up_sigma=%.2f%%\n",
		downVariance > upVariance,
		100*math.Sqrt(downVariance), 100*math.Sqrt(upVariance))
	// Output:
	// downside_greater=true down_sigma=2.08% up_sigma=1.75%
}
```

Read the [owning guide](docs/GJRGARCH.md) and [`econometrics/gjrgarch/doc.go`](econometrics/gjrgarch/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="rv-realized-variation"></a>

#### RV: exact observed realized and bipower variation

Observed rolling RV=sum squared returns and BPV from adjacent absolute products with represented pi/2; exact accumulation and independently rounded root/positive excess. Require complete contiguous window and matched units/horizon. Not conditional variance or annualized volatility.

Read the [owning guide](docs/RV.md) and [`econometrics/rv/doc.go`](econometrics/rv/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="kalman-state-estimation"></a>

#### Kalman: causal discrete state-space estimation

Linear state-space filter with explicit transition, process-noise factor, observed-channel mask and full covariance admission. Solve innovation system without inverse, Joseph covariance update, immutable prior/posterior diagnostics. Missing measurement is not zero; compare prior predictions, not posterior with the same target.

Read the [owning guide](docs/KALMAN.md) and [`econometrics/kalman/doc.go`](econometrics/kalman/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Indicators - worked examples and boundaries

#### EMA: exact affine levels with explicit seed and replay

SMA seed first becomes ready at P−1; First is immediate. Mature output is one nearest-even rounding of ((P−1)previous+2x)/(P+1), with rounded previous and exact seed sum; finite signed levels admitted, canonical +0. Snapshot holds complete v1 continuation, not source identity. Rejected input/cancellation must not advance cursor.

The following complete program extracts ready power baselines from synthetic,
already ordered interval readings. It is a feature calculation, not a plant
safety rule or a statistically calibrated alert.

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/indicators/ema"
)

// main extracts ready power baselines without losing source indexes.
// The fixture represents completed one-second intervals, not live plant records.
// Implementation:
//   - Stage 1: select an explicit sample-count period and finite input units.
//   - Stage 2: compute SMA-seeded values through the public facade.
//   - Stage 3: consume readiness before reporting the final level.
//
// Behavior highlights:
//   - Warmup placeholders remain aligned with their original observations.
//
// Inputs:
//   - Twenty synthetic power readings in kilowatts.
//
// Returns:
//   - Deterministic ready-row count and final baseline.
//
// Errors:
//   - A failed batch is reported without consuming any result.
//
// Determinism:
//   - Fixed input order, explicit options, and fixed decimal formatting.
//
// Complexity:
//   - Time O(n*W), space O(n+W), W=34.
//
// Notes:
//   - Timestamp validation and alarm policy are outside EMA.
//
// AI-Hints:
//   - A valid zero is a measured level; use Valid, not a numeric threshold.
func main() {
	const period = 14     // Count observations, not wall-clock seconds.
	powerKW := []float64{ // Synthetic, already validated one-second readings.
		200, 201, 199, 202, 201, 203, 202, 204, 203, 205,
		204, 206, 205, 207, 206, 208, 207, 209, 208, 210,
	}
	result, err := ema.ComputeSMA(context.Background(), powerKW, period)
	if err != nil { // Failed calls never supply a usable partial prefix.
		fmt.Println("error:", err)
		return
	}
	readyRows := 0 // Count usable features without deleting aligned warmup cells.
	for _, ready := range result.Valid {
		if ready { // Read the mask even when the numeric baseline could be zero.
			readyRows++
		}
	}
	last := len(powerKW) - 1 // This fixture is nonempty and has completed warmup.
	if result.Valid[last] {  // Preserve the same readiness check at the consumer boundary.
		fmt.Printf("ready=%d/%d first-ready=%d baseline-kW=%.6f\n",
			readyRows, len(powerKW), period-1, result.Values[last])
	}
	// Output:
	// ready=7/20 first-ready=13 baseline-kW=206.030870
}
```

Read the [owning guide](docs/EMA.md) and [`indicators/ema/doc.go`](indicators/ema/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### RSI: one Wilder recurrence for batch factors and online price streams

Wilder average gains/losses over P transitions of finite positive closes; readiness starts after the initial transition seed. Flat and one-sided histories have explicit policies. Batch and single-owner stream replay the same law; preserve count and source identity, not just oscillator value.

| Need | API | Contract to preserve |
| --- | --- | --- |
| Indexed factor values with warmup mask | `rsi.Compute(closes, rsi.Options{Period:p})` | `*rsi.Result{Values,Valid}`; first valid at index `P` |
| Standard 14-change factor | `rsi.ComputeDefault(closes)` | Wrapper; needs 15 closes before valid output |
| Explicit-period factor | `rsi.ComputePeriod(closes, p)` | Wrapper; no duplicated formula |
| Final point of a full history | `rsi.Latest(closes, opts)` | `(value,valid,error)`; O(n) time **and temporary memory** |
| Online zero-allocation recurrence | `rsi.NewPeriod(p)` / `rsi.NewDefault()` -> `Stream.Push(close)` | O(1) time/state, 0 allocs per Push after New |
| Ordered-feed failover | `Stream.Snapshot()` / `Restore(state)` | Versioned, detached scalar state; externally authenticate transport |

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/indicators/rsi"
)

func main() {
	closes := []float64{100, 102, 104, 103, 101, 100, 102, 106}
	const period = 2
	history, err := rsi.ComputePeriod(closes, period)
	if err != nil {
		fmt.Println("RSI:", err)
		return
	}
	firstValid := -1
	for i, valid := range history.Valid {
		if valid {
			firstValid = i
			break
		}
	}
	latest := len(history.Values) - 1
	fmt.Printf("first-valid=%d latest-valid=%t latest-rsi=%.2f\n",
		firstValid, history.Valid[latest], history.Values[latest])
}
```

Read the [owning guide](docs/RSI.md) and [`indicators/rsi/doc.go`](indicators/rsi/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### MACD: SMA-seeded EMA trend separation with deterministic batch/stream replay

SMA-seeded fast/slow Appel EMA states and a signal EMA produce signed Line/Signal/Histogram with independent readiness masks. The private recurrence is not interchangeable with exact EMA. Preserve accepted observation count, all state and external cursor through replay.

| Requirement | Public API | Contract boundary |
| --- | --- | --- |
| Complete batch with explicit periods | `macd.Compute(closes, macd.Options{Fast:5, Slow:35, Signal:5})` | Canonical `*macd.Result`, three detached `Values`/`Valid` pairs |
| Conventional 12/26/9 | `macd.ComputeDefault(closes)` | Same recurrence; first Line index 25, first Signal/Histogram index 33 |
| Three standalone period integers | `macd.ComputeWithPeriods(closes, 5, 35, 5)` | Option assembly only; no second EMA kernel |
| Continuous stream | `macd.NewDefault()` / `macd.NewWithPeriods(5,35,5)` then `Push` | O(1) mutable state, 0 heap allocations in Push after initialization |
| Controlled transfer between workers | `Stream.Snapshot()` / `Stream.Restore(state)` | Detached state, version and period identity, transactional validation |

This runnable example checks index alignment without interpreting histogram
values as orders. Its prices are synthetic and deterministic:

```go
package main

import (
    "fmt"

    "github.com/lvlath/go/indicators/macd"
)

func main() {
    closes := make([]float64, 40)
    for index := range closes {
        closes[index] = 100 + float64(index)
    }
    result, err := macd.ComputeDefault(closes)
    if err != nil {
        fmt.Println("macd:", err)
        return
    }
    firstLine, firstSignal, ready := -1, -1, 0
    for index := range closes {
        if result.Line.Valid[index] && firstLine < 0 {
            firstLine = index
        }
        if result.Signal.Valid[index] {
            ready++
            if firstSignal < 0 {
                firstSignal = index
            }
        }
    }
    fmt.Printf("line=%d signal=%d usable=%d\n", firstLine, firstSignal, ready)
    // Output:
    // line=25 signal=33 usable=7
}
```

Read the [owning guide](docs/MACD.md) and [`indicators/macd/doc.go`](indicators/macd/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### ATR: exact candle ranges, Wilder smoothing, and source-bound replay

True Range uses closed signed OHLC and the previous close; the first bar uses H−L. Wilder ATR seeds from P TR values and has its own readiness mask. Exact range arithmetic and replay preserve accepted input order; correction requires replay from the correct origin, not arbitrary chunk restart.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/indicators/atr"
)

func main() {
    result, err := atr.ComputePeriod(context.Background(),
        []float64{10, 13, 12}, []float64{8, 11, 10}, []float64{9, 12, 11}, 2)
    if err != nil {
        fmt.Println("range computation:", err)
        return
    }
    fmt.Println(result.TR, result.ATR, result.Valid)
    // [2 4 2] [0 3 2.5] [false true true]
}
```

Read the [owning guide](docs/ATR.md) and [`indicators/atr/doc.go`](indicators/atr/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### BBands: exact rolling dispersion and independent relative features

Current-inclusive finite level window, explicit P/DDOF/k, exact centered dispersion and independent PercentB/Bandwidth rounding. Valid, PercentBValid and BandwidthValid are separate; constant windows or nonpositive mean can invalidate ratios without invalidating bands. Batch-only; no clamp or streaming claim.

```go
r, err := bbands.ComputePopulation(ctx, closes, 20, 2)
if err != nil {
    return err
}
for i := range closes {
    if r.PercentBValid[i] && r.PercentB[i] > 1 {
        fmt.Printf("review observation %d: position %.3f\n", i, r.PercentB[i])
    }
}
```

Read the [owning guide](docs/BBANDS.md) and [`indicators/bbands/doc.go`](indicators/bbands/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Keltner: composed volatility channels with joint readiness

Compose public EMA(close) and Wilder ATR with explicit seed and periods; bands require joint readiness and fused rounding. Current-inclusive bands are not prior thresholds, and subtraction of rounded bands need not recover exact ATR. Batch-only; replay recursive origin after correction.

```go
// In an error-returning function with admitted, aligned H/L/C and ctx:
r, err := keltner.ComputeSMA(ctx, high, low, closes, 10, 7, 2)
if err != nil {
    return err
}
for i := 1; i < len(closes); i++ {
    if r.Valid[i-1] && r.Valid[i] && closes[i] > r.Upper[i-1] {
        fmt.Printf("index=%d above prior upper; rising center=%t\n", i, r.Middle[i] > r.Middle[i-1])
    }
}
```

Read the [owning guide](docs/KELTNER.md) and [`indicators/keltner/doc.go`](indicators/keltner/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Donchian: observed rolling ranges with an explicit current-bar policy

Observed rolling extremes with explicit inclusive or prior-window mode; Upper/Middle/Lower share readiness, midpoint is independently rounded. A close compared to preceding highs uses ExcludeCurrent; a current-inclusive overlay answers another question. Do not infer an exact range from rounded endpoints or execution from a breakout.

| Policy | Window at t | First ready | Entirely masked |
| --- | --- | --- | --- |
| Include-current | `[t-P+1,t]` | `P-1` | `n<P` |
| Exclude-current | `[t-P,t-1]` | `P` | `n<=P` |

<!-- donchian-example: readme-prior-channel -->

```go
package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/indicators/donchian"
)

func main() {
	const period = 2 // Chosen by the caller, not a package default.
	high, low := []float64{2, 4, 3}, []float64{1, 2, 0}
	channel, err := donchian.ComputeExcludeCurrent(context.Background(), high, low, period)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Keep the mask aligned with all three owning boundary channels.
	fmt.Println(channel.Valid)
	for i, ready := range channel.Valid {
		if ready {
			fmt.Printf("bar=%d upper=%.1f middle=%.1f lower=%.1f\n",
				i, channel.Upper[i], channel.Middle[i], channel.Lower[i])
		}
	}
}
```

Output:

```text
[false false true]
bar=2 upper=4.0 middle=2.5 lower=1.0
```

Read the [owning guide](docs/DONCHIAN.md) and [`indicators/donchian/doc.go`](indicators/donchian/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### MFI: compensated money flow across exactly the last P OHLCV transitions

Use volume-weighted typical-price direction over exactly P transitions, not P bars. Keep equal/zero-volume candles in the time window; compensated positive/negative sums and bounded ring support replay. Not classified trade aggression; authenticate checkpoint/source independently.

| Need | Public call | Engineering contract |
| --- | --- | --- |
| Five-column historical OHLCV | `mfi.Compute(bars, mfi.Options{Period:14})` | Canonical `*mfi.Result{Values,Valid}`, no input alias |
| Standard 14-transition window | `mfi.ComputeDefault(bars)` | First valid index **14** (15 candles), no short-history error |
| Explicit period | `mfi.ComputePeriod(bars,p)` | Same kernel; `p=0` selects 14, maximum `1<<20` |
| Row-oriented market candles | `mfi.ComputeCandles(candles,opts)` | `[]mfi.Bar` adapter with `O(n)` temporary transposition |
| Final historical value | `mfi.Latest(bars,opts)` | `(value,valid,error)` from full batch; **not** an incremental shortcut |
| Continuous feed | `mfi.NewDefault()` / `mfi.NewPeriod(p)` then `Push(bar)` | Compensated rolling ring, single owner, atomic failures |
| Hot failover | `Snapshot()` / `Restore(state)` | Detached ring/corrections, versioned ABI; authenticate data externally |

A short, complete example uses a deterministic synthetic OHLCV record stream:

```go
package main

import (
    "fmt"

    "github.com/lvlath/go/indicators/mfi"
)

func main() {
    candles := []mfi.Bar{
        {Open: 100, High: 101, Low: 99, Close: 100, Volume: 100},
        {Open: 100, High: 103, Low: 99, Close: 102, Volume: 150},
        {Open: 102, High: 103, Low: 100, Close: 101, Volume: 0},
        {Open: 101, High: 101.5, Low: 98, Close: 99, Volume: 170},
        {Open: 99, High: 102, Low: 98, Close: 101, Volume: 180},
        {Open: 101, High: 103, Low: 100, Close: 102, Volume: 130},
    }
    history, err := mfi.ComputeCandles(candles, mfi.Options{Period: 3})
    if err != nil {
        fmt.Println("MFI:", err)
        return
    }
    firstValid := 3
    last := len(history.Values) - 1
    fmt.Printf("first-valid=%t latest-valid=%t latest=%.2f\n",
        history.Valid[firstValid], history.Valid[last], history.Values[last])
    // Output: first-valid=true latest-valid=true latest=64.90
}
```

Read the [owning guide](docs/MFI.md) and [`indicators/mfi/doc.go`](indicators/mfi/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### OBV: compensated cumulative signed volume with deterministic streaming

Cumulative signed current-candle base volume by close change; first bar seeds zero, equal close adds zero, zero-volume bars still advance chronology. Compensated sum/correction and prior close are continuation state. Candle volume is not observed aggressor flow.

| Need | Public call | Contract |
| --- | --- | --- |
| Columnar history | `obv.Compute(obv.Bars{...})` | Strict five-column OHLCV, detached complete Values and Valid |
| Decoded candle rows | `obv.ComputeCandles([]obv.Bar{...})` | Same kernel without five temporary transposition arrays |
| Continuous feed | `obv.New()` or `var stream obv.Stream`, then `Push(bar)` | O(1) transactional step, zero heap allocations |
| New epoch | `stream.Reset()` | The next accepted candle seeds a new baseline at zero |
| Failover | `Snapshot()` / `Restore(state)` | Preserves sum **and** compensation; authenticate externally |
| Nil-state convention | `result.IsNil()` | Checks pointer presence, not `Valid[0]` or slice lengths |

A minimal batch example is independently checkable by hand:

```go
package main

import (
    "fmt"

    "github.com/lvlath/go/indicators/obv"
)

func main() {
    candles := []obv.Bar{
        {Open: 10, High: 10, Low: 10, Close: 10, Volume: 5},
        {Open: 11, High: 11, Low: 11, Close: 11, Volume: 3},
        {Open: 11, High: 11, Low: 11, Close: 11, Volume: 8},
        {Open: 9, High: 9, Low: 9, Close: 9, Volume: 2},
    }
    result, err := obv.ComputeCandles(candles)
    if err != nil {
        fmt.Println("OBV:", err)
        return
    }
    fmt.Printf("values=%v valid=%v\n", result.Values, result.Valid)
    // Output: values=[0 3 3 1] valid=[true true true true]
}
```

Read the [owning guide](docs/OBV.md) and [`indicators/obv/doc.go`](indicators/obv/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### AD: Chaikin close-location-weighted volume with compensated replay

Chaikin close-location multiplier times current base volume; first bar contributes, flat range has explicit zero policy. Compensated cumulative state and strict batch validation preserve replay. Do not confuse close location with trade classification.

| Need | Public API | Contract |
| --- | --- | --- |
| Five OHLCV columns | `ad.Compute(ad.Bars{...})` | Strict non-nil equal lengths, detached Values/Valid, O(n) |
| Already-decoded candles | `ad.ComputeCandles([]ad.Bar{...})` | Same numeric kernel; no five-column transposition |
| Final batch A/D | `ad.Latest(bars)` / `ad.LatestCandles(rows)` | Delegates to full batch; **O(n) time and memory** |
| Continuous feed | `ad.New()` / `ad.Stream{}`, then `Push(bar)` | O(1) transactional step, 0 steady-state heap allocs |
| Explicit new epoch | `stream.Reset()` | Zero origin before the next contributing first bar |
| Standby continuation | `Snapshot()` / `Restore(state)` | `[sum,compensation]`, Count, fixed v1 identity, detached state |
| Nilable result | `result.IsNil()` | True only for nil `*Result`, not for valid numeric zero |

```go
package main

import (
    "fmt"

    "github.com/lvlath/go/indicators/ad"
)

func main() {
    candles := []ad.Bar{
        {Open: 1.5, High: 2, Low: 1, Close: 2, Volume: 3},
        {Open: 1.5, High: 2, Low: 1, Close: 1, Volume: 2},
        {Open: 1, High: 1, Low: 1, Close: 1, Volume: 100},
        {Open: 1.5, High: 2, Low: 1, Close: 1.5, Volume: 100},
        {Open: 3, High: 4, Low: 2, Close: 3.5, Volume: 8},
    }
    result, err := ad.ComputeCandles(candles)
    if err != nil {
        fmt.Println("invalid candles:", err)
        return
    }
    fmt.Println(result.Values)
    fmt.Println(result.Valid)
    // Output:
    // [3 1 1 1 5]
    // [true true true true true]
}
```

Read the [owning guide](docs/AD.md) and [`indicators/ad/doc.go`](indicators/ad/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="confirmed-extrema-divergence"></a>

#### Divergence: confirmed price/feature geometry at actual delivery

Match confirmed price and feature extrema by actual availability, same kind and leftward rule. A feature is retired permanently, including when later candidates are missing; strict geometry and misses are evidence, not entry signals. Consume complete delivery groups and preserve Index/KnownAt provenance.

Read the [owning guide](docs/DIVERGENCE.md) and [`indicators/divergence/doc.go`](indicators/divergence/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Market evidence - worked examples and boundaries

#### VWAP: exact weighted prices with explicit segment origins

Exact binary-input weighted sums with explicit reset origins; ready iff cumulative positive weight. Signed prices and zero weights are meaningful. Stream reset/Push is transactional; preserve complete bounded state plus authenticated source cursor. It is not a moving average, bar-derived tape or automatic session calendar.

This complete example distinguishes undefined prefixes, a ready weighted mean,
and a new signed-price segment. The small engineered tape demonstrates the phase
law; the linked five-scenario suite covers the operational workflows.

```go
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

package main

import (
	"context"
	"fmt"

	"github.com/lvlath/go/market/vwap"
)

// main reports two explicit, independently anchored price-volume segments.
// The engineered records distinguish undefined zeros from valid signed prices.
// Implementation:
//   - Stage 1: define aligned price, volume, and reset channels.
//   - Stage 2: call the default facade without inferring any anchor.
//   - Stage 3: consume only values whose readiness mask is true.
//
// Behavior highlights:
//   - The second segment starts with zero volume and becomes ready later.
//
// Inputs:
//   - Fixed in-memory records with compatible price and volume units.
//
// Returns:
//   - Deterministic stdout; no caller or package state is retained.
//
// Errors:
//   - A failed computation is reported before reading result fields.
//
// Determinism:
//   - Original row order and six-decimal presentation are fixed.
//
// Complexity:
//   - O(n*L) time and O(n+L) space, with fixed L=67.
//
// Notes:
//   - These records illustrate behavior; they are not historical market quotes.
//
// AI-Hints:
//   - Never infer readiness from Value==0 or fabricate reset[0] inside a wrapper.
func main() {
	// The application chooses both origins; negative finite prices remain legal.
	price := []float64{10, 20, 30, -5, -7, -9}
	volume := []float64{0, 2, 1, 0, 3, 0}
	reset := []bool{true, false, false, true, false, false}
	// The wrapper only supplies Options{} to the canonical Compute call.
	result, err := vwap.ComputeDefault(context.Background(), price, volume, reset)
	if err != nil {
		fmt.Println("VWAP:", err) // A failure publishes no usable result.
		return
	}
	// Preserve the original row mapping even for undefined prefixes.
	for i, ready := range result.Valid {
		if !ready {
			fmt.Printf("row=%d undefined\n", i) // A mask is not a numerical zero measurement.
			continue
		}
		fmt.Printf("row=%d VWAP=%.6f\n", i, result.Values[i])
	}
}
```

Output:

```text
row=0 undefined
row=1 VWAP=20.000000
row=2 VWAP=23.333333
row=3 undefined
row=4 VWAP=-7.000000
row=5 VWAP=-7.000000
```

Read the [owning guide](docs/VWAP.md) and [`market/vwap/doc.go`](market/vwap/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### CVD: exact cumulative classified volume and source integrity

Exact preclassified signed deltas and reset prefixes, independent unknown volume and completeness. Explicit Method identifies classification provenance, not a classifier. Valid and Complete are separate; retain ordered source and reset identity rather than inventing sides from bars.

| Facade | Policy |
| --- | --- |
| `Compute(ctx, trades, reset, opts)` | Explicit Method and UnknownPolicy |
| `ComputeStrict(ctx, trades, reset, method)` | Reject every Unknown, even zero volume |
| `ComputeTracked(ctx, trades, reset, method)` | Retain independent UnknownVolume |

Read the [owning guide](docs/CVD.md) and [`market/cvd/doc.go`](market/cvd/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### VolumeProfile: exact fixed-grid executed volume and value area

Aggregate actual executed integer ticks/lots on a fixed price grid, choose lowest-index tied POC and contiguous left-tie value area. Empty/undefined and finite zero are distinct; compatible disjoint profiles may merge only under the same options and provenance. No OHLCV or displayed-depth reconstruction.

| Facade | Policy |
| --- | --- |
| `Compute(ctx, trades, opts)` | Explicit grid and coverage BPS in [1,10000]. |
| `Compute70Percent(ctx, trades, minTick, ticksPerBin, bins)` | Explicit 7000 BPS preset. |
| `ComputeFullVolume(ctx, trades, minTick, ticksPerBin, bins)` | Explicit 10000 BPS preset; empty tails need not enter VA. |
| `opts.BinBounds(index)` | Exact half-open signed tick endpoints; check the returned error. |

Read the [owning guide](docs/VOLUMEPROFILE.md) and [`market/volumeprofile/doc.go`](market/volumeprofile/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### SessionLevels: fixed references from the previous completed session

Caller supplies non-overlapping session manifests and aligned H/L/C. Prior completed high/low/final close are jointly ready only with a valid predecessor. Day/week partitions are separate; earliest tied extrema and final-close bits survive. Keep finality, availability, corrections and execution policy outside the kernel.

| Need | Public API |
| --- | --- |
| Explicit partition | `sessionlevels.Compute(ctx,h,l,c,sessions,sessionlevels.Options{})` |
| Same canonical batch | `sessionlevels.ComputeDefault(ctx,h,l,c,sessions)` |
| Previous trading-day levels | `sessionlevels.ComputeDaily(ctx,h,l,c,daySessions)` |
| Previous trading-week levels | `sessionlevels.ComputeWeekly(ctx,h,l,c,weekSessions)` |

Read the [owning guide](docs/SESSIONLEVELS.md) and [`market/sessionlevels/doc.go`](market/sessionlevels/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### CandleShape: correctly rounded geometry of one closed OHLC bar

One closed OHLC bar yields exact direction and independently rounded body/shadow ratios. Let A=min(O,C), B=max(O,C), R=H−L; a flat present candle differs from missing. Preserve Valid and Defined independently and never infer historical events or trade decisions from morphology.

| State | Valid | Defined | Consumer meaning |
| --- | --- | --- | --- |
| Missing | false | false | No admitted bar; no price payload read |
| Flat | true | false | Present, but no measurable range |
| Positive range | true | true | Three dimensionless features and original direction |

For $A=\min(O,C)$, $B=\max(O,C)$, $R=H-L>0$, and open/high/low/close $O,H,L,C$:

$$
(\mathrm{Body},\mathrm{Upper},\mathrm{Lower})=
\left(\mathrm{RN}_{64}((B-A)/R),\mathrm{RN}_{64}((H-B)/R),\mathrm{RN}_{64}((A-L)/R)\right).
$$

A flat measured candle has undefined proportions, distinct from an absent bar. Use the reported direction rather than deriving it from a rounded body ratio.

![Body ratio](https://latex.codecogs.com/svg.image?%5Cmathrm%7BBody%7D%3D%5Cfrac%7B%7CC-O%7C%7D%7BH-L%7D)

Read the [owning guide](docs/CANDLESHAPE.md) and [`market/candleshape/doc.go`](market/candleshape/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### FVG: causal three-bar Fair Value Gap events

Detect strict three-bar closed H/L gap geometry with exact represented threshold and original endpoints. Confirm at third bar, preserve continuous input and source release; no future fill filter or predicted rebalancing probability. Independent chunk overlap and dedup must preserve original indices.

<!-- executable: readme-fvg -->

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/market/fvg"
)

func main() {
    result, err := fvg.DetectResult(context.Background(),
        []float64{10, 13, 14}, []float64{8, 9, 12},
        fvg.Options{MinimumWidth: 2})
    if err != nil {
        fmt.Println("error:", err)
        return
    }
    for _, gap := range result.Gaps {
        fmt.Printf("confirmed=%d zone=[%.0f,%.0f] direction=%d\n",
            gap.ConfirmedAt, gap.Lower, gap.Upper, gap.Direction)
    }
}
```

Read the [owning guide](docs/FVG.md) and [`market/fvg/doc.go`](market/fvg/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### DoubleTurn: strict later crossings, not retrospective pivot labels

Consecutive strict pivots define a candidate; exact geometry threshold and a later strict neckline crossing determine emission. For a top, H/L below denote the two extrema and B the neckline; wait is measured from C confirmation. Bottom reverses crossing. Touches do not count, gaps invalidate candidates; use BreakAt and actual release, not retrospective extrema.

For consecutive confirmed extrema A,B,C, let $H=\max(A,C)$ and $L=\min(A,C)$ denote the shoulder prices; $\tau$ is the symmetry tolerance.

$$
H-L\leq\tau H.
$$

$$
1\leq j-C_{\mathrm{KnownAt}}\leq W_{\mathrm{wait}},\qquad x_{j-1}\geq B,\quad x_j<B
$$

Top: $B<L$ and $L-B\geq\delta L$; bottom: $H<B$ and $B-H\geq\delta B$. Separation bounds use original indices. The second inequality above is the strict top crossing within the wait window; reverse crossing inequalities for bottoms. Check the existing candidate before registering the new one.

Read the [owning guide](docs/DOUBLETURN.md) and [`market/doubleturn/doc.go`](market/doubleturn/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Evaluation - worked examples and boundaries

#### Drawdown: sampled equity depth and exact recovery evidence

Sampled positive-origin equity/NAV produces causal Depth, exact maximum witness and first recovery; unrecovered is explicit. Cashflows, intrabar risk and return-adjusted NAV are caller decisions. Equal rounded depths need not have equal exact witness values.

| Need | Public API |
| --- | --- |
| Complete audit/profile and witness | `drawdown.Compute(ctx, equity)` |
| Historical MDD only | `drawdown.ComputeMaximum(ctx, equity)` |
| Current loss at the final admitted mark | `drawdown.ComputeCurrentDepth(ctx, equity)` |

Read the [owning guide](docs/DRAWDOWN.md) and [`evaluation/drawdown/doc.go`](evaluation/drawdown/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Sharpe: excess-return performance and conditional annualization

Aligned finite net per-period returns and funding fractions define excess-return mean and population/sample dispersion. Undefined status is distinct from zero score. Annualization with explicit K is an IID convention, independently rounded; not a calendar inference.

| Need | Public API |
| --- | --- |
| Explicit report policy | `sharpe.Compute(ctx, returns, funding, opts)` |
| Population, per-period | `sharpe.ComputeDefault(ctx, returns, funding)` |
| Population, optional scaling | `sharpe.ComputePopulation(ctx, returns, funding, K)` |
| Sample, optional scaling | `sharpe.ComputeSample(ctx, returns, funding, K)` |

```go
result, err := sharpe.ComputeSample(ctx, returns, funding, 12)
```

Read the [owning guide](docs/SHARPE.md) and [`evaluation/sharpe/doc.go`](evaluation/sharpe/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Sortino: minimum-return mandates and asymmetric downside risk

Aligned returns and MAR define mean excess divided by full-count downside RMS, not loss-only deviation. Preserve zero/equal-target observations and undefined flags; independently rounded annualization requires an explicit convention.

| Need | Public API |
| --- | --- |
| Explicit report policy | `sortino.Compute(ctx, returns, target, opts)` |
| Per-period score | `sortino.ComputeDefault(ctx, returns, target)` |
| Optional annualization | `sortino.ComputeWithAnnualization(ctx, returns, target, K)` |

```go
result, err := sortino.ComputeWithAnnualization(ctx, returns, target, 12)
```

Read the [owning guide](docs/SORTINO.md) and [`evaluation/sortino/doc.go`](evaluation/sortino/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### Profit Factor: exact realized trade performance

Exact closed-cycle net PnL totals in one fixed unit define profit factor; preserve counts, exact decimal totals and Valid/Reason. Pool disjoint raw cycles, not averages of ratios. Open marks and fees/accounting policy are outside the metric.

```go
result, err := profitfactor.Compute(ctx, closedNetPnLUnits)
```

Read the [owning guide](docs/PROFITFACTOR.md) and [`evaluation/profitfactor/doc.go`](evaluation/profitfactor/doc.go) for complete APIs, numerical range, errors and executable package examples.

#### PairedLoss: matched forecast evaluation and exact aggregation

Compare model and baseline against identical matured targets on the common eligible cohort P; retain independent availability counts. Gain is rounded separately from the means, as below. Trace and summary have different range obligations; merge disjoint folds and restore PLL1 only for continuation.

Let $P$ be the original-index cohort with all three availability flags true; $n=|P|$, $a_i$ the actual, $m_i$ the candidate and $b_i$ the baseline.

$$
E_m=\sum_{i\in P}|a_i-m_i|,\quad E_b=\sum_{i\in P}|a_i-b_i|,
\qquad \mathrm{Gain}=\mathrm{RN}_{64}((E_b-E_m)/n).
$$

Coverage uses ActualCount; losses require a nonempty common cohort. Round each MAE and Gain independently from exact sums. `Score` requests a trace; `Summarize` permits finite summary even if a row delta is unrepresentable. Never silently fall back.

Read the [owning guide](docs/PAIREDLOSS.md) and [`evaluation/pairedloss/doc.go`](evaluation/pairedloss/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="walkforward-causal-admission"></a>

#### WalkForward: issue eligibility and mature-target admission

Issue eligibility and retrospective scoring are separate. The fixed exclusive risk endpoint H and final label availability A must meet the assigned period end E; early outcomes cannot shorten H. With I=CanIssue and L=label present, the scoring mask is the expression below. Never expose mature outcomes to issue-time inference.

For an assigned period ending at $E$, let $I$ be issue eligibility, $H$ predetermined exclusive risk end, $L$ final label readiness and $A$ label availability.

$$
S=I\,\mathbf{1}_{\{H\le E\}}\,L\,\mathbf{1}_{\{A\le E\}}.
$$

Train `[0,10)`, issue 2, risk end 11, label 5: issuable but `Overlap`, never scorable. Equality of risk/label end at 10 is legal. The embargo cannot extend a previous cutoff.

Read the [owning guide](docs/WALKFORWARD.md) and [`evaluation/walkforward/doc.go`](evaluation/walkforward/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="forecastscore-binary-probability-audit"></a>

#### ForecastScore: exact paired binary probability and calibration evidence

Exact paired binary Brier and independent Gain on common cohort I, with independent reliability means and ECE. Equal rounded means need not imply zero Gain. For baseline q, model p, label y and bin probability sum S_j/event count H_j, use the formulas below. ECE is not ranking or profitability.

On the common available target cohort $I$, $p_i$ is the candidate, $q_i$ the baseline and $y_i$ the binary label; $S_j,H_j$ are the score and observed-positive sums in reliability bin $j$ for the evaluated model.

$$
G=\frac{\sum_{i\in I}(q_i-y_i)^2-\sum_{i\in I}(p_i-y_i)^2}{|I|},\qquad \mathrm{ECE}=\frac{\sum_j|S_j-H_j|}{|I|}.
$$

Gain is positive for lower candidate Brier. Bin assignment uses represented binary64 (literal 0.3 is bin 2 of ten). Empty common cohorts are successful but undefined; errors publish `Result{}`. Report both coverage denominators and never infer ECE from rounded bin means.

Read the [owning guide](docs/FORECASTSCORE.md) and [`evaluation/forecastscore/doc.go`](evaluation/forecastscore/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="firstpassage-sampled-event-audit"></a>

#### FirstPassage: competing events and causal proof availability

Sampled target/stop predicates over a fixed horizon yield TargetFirst, StopFirst, Timeout, Ambiguous, Censored or Pending with proof availability. No intratick ordering inference; only admitted labels enter scoring. Last confirmed event-free time and actual availability are distinct.

Read the [owning guide](docs/FIRSTPASSAGE.md) and [`evaluation/firstpassage/doc.go`](evaluation/firstpassage/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="competingrisk-cohort-incidence"></a>

#### CompetingRisk: cohort incidence under competing events

Grouped two-cause Aalen–Johansen on one normalized cohort: same pre-event survival for both increments, censor after same-time events, report observed support and both CIFs. Ambiguity sensitivity is not a confidence interval; a cohort CIF is not an individual forecast.

Read the [owning guide](docs/COMPETINGRISK.md) and [`evaluation/competingrisk/doc.go`](evaluation/competingrisk/doc.go) for complete APIs, numerical range, errors and executable package examples.

<a id="tailrisk-empirical-var-es"></a>

#### Tail risk: exact empirical VaR and Expected Shortfall

Exact empirical signed integer losses use rational confidence a/b and nearest-rank VaR. ES integrates the tail with a fractional boundary atom: let r=ceil(na/b), v=L_(r), m count losses strictly above v, S their sum, T=n(b−a), B=T−bm. Use the exact ratio below; never average only strict exceedances or mix units.

| API | Report policy |
| --- | --- |
| `Compute(ctx, losses, level)` | Arbitrary valid rational level; complete exact witnesses. |
| `Compute95(ctx, losses)` / `Compute99(ctx, losses)` | Explicit 19/20 or 99/100 confidence; complete report. |
| `ComputeVaR(ctx, losses, level)` | Exact integer VaR, definition flag and error. |
| `ComputeRoundedES(ctx, losses, level)` | Rounded ES, definition flag and error; no exact fraction. |

For confidence $a/b$, let $v$ be the empirical VaR, $n$ the sample count, $m$ the number of losses strictly above $v$, and $S$ their exact sum.

$$
ES_{a/b}=\frac{bS+Bv}{T},\qquad T=n(b-a),\quad B=T-bm.
$$

The integer $B$ is the boundary mass in units of $1/b$; include it at the VaR value. Do not average just the strict exceedances.

Read the [owning guide](docs/TAILRISK.md) and [`evaluation/tailrisk/doc.go`](evaluation/tailrisk/doc.go) for complete APIs, numerical range, errors and executable package examples.

### Numerical optimization - worked examples and boundaries

<a id="smooth-optimization-with-caller-owned-objective"></a>

#### LBFGS: smooth objectives with explicit budgets

Smooth unconstrained minimization with caller-owned objective and complete analytic gradient; bounded curvature history and strong Wolfe search use an explicit plan. Compare the same point/objective and read accepted-step/evaluation diagnostics. Budget or failed search publishes no incumbent. Stationarity is measured by the following criterion; it is not global optimality.

The success condition uses the computed gradient at the committed point:

$$
\|\nabla f(x)\|_\infty \le \mathrm{GradInfTol}.
$$

The solver poisons each gradient entry before callbacks, preserves joined error causes, and copies `Point()` and `Gradient()` independently. No partial result on failure.

Read the [owning guide](docs/LBFGS.md) and [`optim/lbfgs/doc.go`](optim/lbfgs/doc.go) for complete APIs, numerical range, errors and executable package examples.

## Current contract documentation

- [Package catalog](docs/README.md): all 74 packages, exact import paths, guides and source charters.
- [Physical layout](docs/PACKAGE_LAYOUT.md) and [composition](docs/PACKAGE_COMPOSITION.md): family map and artifact boundaries.
- [Tutorial](docs/TUTORIAL.md) and [FAQ](docs/FAQ_%26_TIPS.md): learning and diagnosis, not redundant API reference.
- [DTW exact search](docs/DTW_SEARCH.md), [migration](docs/MIGRATION_V1.md), [release policy](docs/RELEASE.md): specialised cross-cutting contracts.
- [UES](docs/lvlath_UES.md), [AGENTS](AGENTS.md), [contributing](CONTRIBUTING.md): acceptance and maintenance.


## Quick start A: graph "lvlath" - shapes, components, cycles, matrix view

This is the first visual example: a graph is not only "nodes and edges"; it is a controllable topology that can be inspected, transformed, and projected into matrix form.

The old `lvlath` letter sketch is preserved, but the implementation style is updated to current error-returning constructors and deterministic package contracts.

```text
Six disconnected glyph components:

   l₁            v           l₂            a               t             h
  top                       top         tail──top         top           top
   │                         │                 │           |             │
 middle      left right   middle    middleL──circle  left-cross-right  middle──right
   │            \ /          │          │      │           │             │      │
 base──tail    center      base──tail  baseL──base       base──tail    base  baseR

Expected component count: 6
Expected cycle count:     1   // the internal cycle in the letter "a"
```

```go
package main

import (
	"context"
	"fmt"
	"sort"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/numeric/matrix"
)

func main() {
	g, err := core.NewGraph()
	if err != nil {
		fmt.Println(err)
		return
	}

	// Static example data. Ignoring AddEdge errors is acceptable here only because
	// all vertices, weights, and capabilities are predetermined. In production,
	// check every returned error.

	// l₁
	_, _ = g.AddEdge("l1_top", "l1_middle", 0)
	_, _ = g.AddEdge("l1_middle", "l1_base", 0)
	_, _ = g.AddEdge("l1_base", "l1_tail_base_right", 0)

	// v
	_, _ = g.AddEdge("v_left", "v_center", 0)
	_, _ = g.AddEdge("v_center", "v_right", 0)

	// l₂
	_, _ = g.AddEdge("l2_top", "l2_middle", 0)
	_, _ = g.AddEdge("l2_middle", "l2_base", 0)
	_, _ = g.AddEdge("l2_base", "l2_tail_base_right", 0)

	// a: the only cyclic glyph.
	_, _ = g.AddEdge("a_tail_top_left", "a_top", 0)
	_, _ = g.AddEdge("a_top", "a_circle_middle", 0)
	_, _ = g.AddEdge("a_circle_middle", "a_circle_base", 0)
	_, _ = g.AddEdge("a_circle_base", "a_circle_base_left", 0)
	_, _ = g.AddEdge("a_circle_base_left", "a_circle_middle_left", 0)
	_, _ = g.AddEdge("a_circle_middle_left", "a_circle_middle", 0)

	// t
	_, _ = g.AddEdge("t_top", "t_cross", 0)
	_, _ = g.AddEdge("t_left", "t_cross", 0)
	_, _ = g.AddEdge("t_right", "t_cross", 0)
	_, _ = g.AddEdge("t_base", "t_cross", 0)
	_, _ = g.AddEdge("t_base", "t_tail_base_right", 0)

	// h
	_, _ = g.AddEdge("h_top", "h_middle", 0)
	_, _ = g.AddEdge("h_middle", "h_base", 0)
	_, _ = g.AddEdge("h_middle", "h_right", 0)
	_, _ = g.AddEdge("h_right", "h_base_right", 0)

	components, err := bfs.Components(context.Background(), g)
	if err != nil {
		fmt.Println(err)
		return
	}

	cycles := g.EdgeCount() - g.VertexCount() + components.Count
	fmt.Println("components:", components.Count)
	fmt.Println("cyclomatic:", cycles)

	// Deterministic induced view of the letter "a".
	aVertices := map[string]bool{
		"a_tail_top_left":     true,
		"a_top":               true,
		"a_circle_middle":     true,
		"a_circle_base":       true,
		"a_circle_base_left":  true,
		"a_circle_middle_left": true,
	}

	sub, err := core.NewGraph()
	if err != nil {
		fmt.Println(err)
		return
	}
	for id := range aVertices {
		_ = sub.AddVertex(id)
	}
	for _, e := range g.Edges() {
		if aVertices[e.From] && aVertices[e.To] {
			_, _ = sub.AddEdge(e.From, e.To, 0)
		}
	}

	mOpts, _ := matrix.NewMatrixOptions(
		matrix.WithUnweighted(),
		matrix.WithAllowLoops(),
	)

	am, err := matrix.NewAdjacencyMatrix(sub, mOpts)
	if err != nil {
		fmt.Println(err)
		return
	}
	degree, err := am.DegreeVector()
	if err != nil {
		fmt.Println(err)
		return
	}

	ids := make([]string, 0, len(am.VertexIndex))
	for id := range am.VertexIndex {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		fmt.Printf("degree[%s]=%.0f\n", id, degree[am.VertexIndex[id]])
	}
}
```
[![Go Playground](https://img.shields.io/badge/Go_Playground-Examplу_№1-blue?logo=go)](https://go.dev/play/p/K1gwwipdNhD)

What this demonstrates:

* `core` gives safe, deterministic topology construction and inspection.
* `bfs.Components` gives weak component discovery without hand-written map iteration.
* The cyclomatic number `|E| - |V| + components` exposes the single cycle in `a`.
* `matrix.NewAdjacencyMatrix` turns a selected subgraph into dense graph algebra.

---

## Quick start B: Hexagram - one weighted graph, many algorithmic views

The classic weighted Hexagram example is the compact demonstration of `lvlath` as a multi-package toolkit: BFS-style shells on an unweighted view, Dijkstra weighted routing, MST backbone extraction, and TSP preparation through a metric matrix.

```text
                               [A]
                              / | \
                  (C-H:9)   3/  |7 \4   (D-F:7)
        (B-G:7)         \   /   |   \   /         (E-G:9)
             [B]────3────[C]──5─┼────[D]────3────[E]
                \       / | \   |  /  | \       /
                6\    7/  | 5\  | /4  |  \6    /7
                  \   /   |   \ |/    |   \   /
                   [F]──3─┼────[G]──5─┼────[H]
                  /   \   |9  / | \   |8  /   \
                2/    6\  |  /4 |  \6 |  /5    \6
                /       \ | /   |   \ | /       \
             [I]────5────[J]──8─┼────[K]────1────[L]
        (I-G:8)         /   \   |8  /   \          (L-G:7)
                  (J-H:7)   2\  |  /3   (K-F:8)
                              \ | /
                               [M]
```

Use this kind of graph when you want one fixture that is complex enough for real algorithms but still small enough to reason about visually.

```go
package main

import (
	"context"
	"fmt"
	"sort"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/graph/mst"
)

func main() {
	g, err := core.NewGraph(core.WithWeighted())
	if err != nil {
		fmt.Println(err)
		return
	}

	edges := []struct {
		u, v string
		w    float64
	}{
		{"A", "C", 3}, {"A", "G", 7}, {"A", "D", 4},
		{"B", "C", 3}, {"B", "G", 7}, {"B", "F", 6},
		{"C", "F", 7}, {"C", "J", 9}, {"C", "G", 5}, {"C", "H", 9}, {"C", "D", 5},
		{"D", "F", 7}, {"D", "G", 4}, {"D", "K", 8}, {"D", "H", 6}, {"D", "E", 3},
		{"E", "G", 9}, {"E", "H", 7},
		{"F", "G", 3}, {"F", "K", 8}, {"F", "J", 6}, {"F", "I", 2},
		{"H", "G", 5}, {"H", "L", 6}, {"H", "K", 4}, {"H", "J", 7},
		{"I", "G", 8}, {"I", "J", 5},
		{"J", "G", 4}, {"J", "K", 8}, {"J", "M", 2},
		{"K", "G", 6}, {"K", "L", 1}, {"K", "M", 3},
		{"L", "G", 7},
		{"M", "G", 8},
	}
	for _, e := range edges {
		_, _ = g.AddEdge(e.u, e.v, e.w)
	}

	// BFS is unweighted by contract, so create an unweighted topology view.
	unweighted := core.UnweightedView(g)
	bfsResult, err := bfs.BFS(unweighted, "A")
	if err != nil {
		fmt.Println(err)
		return
	}

	oneHop := make([]string, 0)
	for id, depth := range bfsResult.Depth {
		if depth == 1 {
			oneHop = append(oneHop, id)
		}
	}
	sort.Strings(oneHop)
	fmt.Println("one-hop-from-A:", oneHop)

	// Dijkstra answers cost-sensitive routing.
	d, err := dijkstra.Dijkstra(g, "I", dijkstra.WithPathTracking())
	if err != nil {
		fmt.Println(err)
		return
	}
	distL, _ := d.DistanceTo("L")
	pathL, _ := d.PathTo("L")
	fmt.Println("I-to-L-cost:", distL)
	fmt.Println("I-to-L-path:", pathL)

	// MST gives the cheapest connected backbone.
	mstResult, err := mst.Kruskal(g)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("mst-weight:", mstResult.TotalWeight)

	// Matrix metric closure prepares an all-pairs distance surface for routing or TSP.
	opts, err := matrix.NewMatrixOptions(matrix.WithUndirected(), matrix.WithWeighted())
	if err != nil {
		fmt.Println(err)
		return
	}
	closure, err := matrix.BuildMetricClosure(g, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	_ = closure
	_ = context.Background()
}
```
[![Go Playground](https://img.shields.io/badge/Go_Playground-Examplу_№1-blue?logo=go)](https://go.dev/play/p/brRONKLM5-9)

---

## Quick start C: weighted service network - routing + flow + matrix policy

This is the practical infrastructure example: a directed weighted network where edge weights can represent latency/cost for routing, and another capacity graph can represent throughput for flow analysis.

```text
Weighted service graph for routing and matrix analysis:

 [edge] ────2────▶ [auth] ──1──▶ [profile] ──2──▶ [db]
    │                │             ▲              │
    │3               │4            │              │0  real zero-weight replication
    ▼                ▼             │              ▼
  [api] ───4────▶ [search] ───2────┘           [backup]
    │                │                            ▲
    │2               │3                           │1
    ▼                ▼                            │
 [cache] ◀──1──── [index] ────────5───────▶ [archive]

Key checks:
  - Dijkstra: cheapest route from edge to db.
  - Matrix: preserve zero-weight db ─► backup.
  - Metric closure: publish all-pairs shortest distances.
  - Flow: compute capacity from ingress to storage tier on a related network.
```

```go
package main

import (
	"fmt"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
	"github.com/lvlath/go/graph/flow"
	"github.com/lvlath/go/numeric/matrix"
)

func main() {
	routes, err := core.NewGraph(core.WithDirected(true), core.WithWeighted())
	if err != nil {
		fmt.Println(err)
		return
	}

	// Static example data only; check errors in production.
	_, _ = routes.AddEdge("edge", "auth", 2)
	_, _ = routes.AddEdge("edge", "api", 3)
	_, _ = routes.AddEdge("auth", "profile", 1)
	_, _ = routes.AddEdge("auth", "search", 4)
	_, _ = routes.AddEdge("api", "search", 4)
	_, _ = routes.AddEdge("api", "cache", 2)
	_, _ = routes.AddEdge("search", "profile", 2)
	_, _ = routes.AddEdge("search", "index", 3)
	_, _ = routes.AddEdge("index", "cache", 1)
	_, _ = routes.AddEdge("index", "archive", 5)
	_, _ = routes.AddEdge("profile", "db", 2)
	_, _ = routes.AddEdge("db", "backup", 0)
	_, _ = routes.AddEdge("archive", "backup", 1)

	dr, err := dijkstra.Dijkstra(routes, "edge", dijkstra.WithPathTracking())
	if err != nil {
		fmt.Println(err)
		return
	}
	cost, _ := dr.DistanceTo("db")
	path, _ := dr.PathTo("db")
	fmt.Println("route-edge-db-cost:", cost)
	fmt.Println("route-edge-db-path:", path)

	matrixOpts, err := matrix.NewMatrixOptions(
		matrix.WithDirected(),
		matrix.WithWeighted(),
		matrix.WithPreserveZeroWeights(),
	)
	if err != nil {
		fmt.Println(err)
		return
	}

	adj, err := matrix.NewAdjacencyMatrix(routes, matrixOpts)
	if err != nil {
		fmt.Println(err)
		return
	}
	db := adj.VertexIndex["db"]
	backup := adj.VertexIndex["backup"]
	zeroReplication, err := adj.Mat.At(db, backup)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("zero-replication-weight:", zeroReplication)

	closure, err := matrix.BuildMetricClosure(routes, matrixOpts)
	if err != nil {
		fmt.Println(err)
		return
	}
	_ = closure

	capacity, err := core.NewGraph(core.WithDirected(true), core.WithWeighted())
	if err != nil {
		fmt.Println(err)
		return
	}
	_, _ = capacity.AddEdge("ingress", "auth", 8)
	_, _ = capacity.AddEdge("ingress", "api", 10)
	_, _ = capacity.AddEdge("auth", "profile", 5)
	_, _ = capacity.AddEdge("api", "search", 7)
	_, _ = capacity.AddEdge("profile", "storage", 6)
	_, _ = capacity.AddEdge("search", "storage", 8)
	_, _ = capacity.AddEdge("api", "cache", 4)
	_, _ = capacity.AddEdge("cache", "storage", 3)

	flowOpts := flow.DefaultOptions()
	maxFlow, residual, err := flow.Dinic(capacity, "ingress", "storage", flowOpts)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("max-flow-ingress-storage:", maxFlow)
	fmt.Println("residual-vertices:", residual.VertexCount())
}
```
[![Go Playground](https://img.shields.io/badge/Go_Playground-Examplу_№1-blue?logo=go)](https://go.dev/play/p/9uHM7u2HD88)

---

## Design notes

### Determinism

Determinism belongs to the objective and the published artifact, not an after-the-fact sort. Graph algorithms use stable original IDs and documented tie rules; matrix factors use stable pivot ties; temporal transforms preserve original slots and accepted order. A caller fixes the merge tree for approximate moments and the logical stream/path IDs for stochastic workers. Exact aggregate permutation invariance does not imply prefix invariance or identical error order. Follow each owning contract for exceptions and replay state.

### Error handling

Prefer:

```go
if errors.Is(err, dijkstra.ErrTargetNotFound) {
    // unknown target: not the same as known but unreachable
}
```

Avoid:

```go
if strings.Contains(err.Error(), "target") {
    // brittle and not part of the public contract
}
```

### Numeric representations and ownership

| Representation | Preserve | Avoid |
| --- | --- | --- |
| Graph topology | Finite original edge weights and stable IDs; explicit hop projection. | Infinite stored edges, capacity/cost substitution. |
| Dense matrix | Shape, zero/absence mode, coordinates, rank/condition and factor ownership. | Closure export as topology, implicit inverse or solver fallback. |
| Temporal grid | Actual source slot, validity and timestamp gap; training-only fit and release clock. | Warmup-as-zero, future revisions, silent resampling. |
| Stochastic path | Declared model law, time units, path identity and complete horizon. | Worker-seeded entropy or incomplete terminal payoff. |
| Feature / execution | Source identity, readiness, exact grid, modeled vs confirmed quantity. | Treating compatible checkpoint as authenticated, modeled parts as fills. |
| Evaluation | Common cohort and fixed horizon; explicit defined flags, exact units and loss boundary. | Mixed denominators or automatic annualization. |

### Concurrency

`core` protects storage, not a whole algorithm transaction. Freeze topology during reads unless the owning API explicitly defines a snapshot. `matrix.Dense`/views require external synchronization for shared writes; immutable LU/QR/Cholesky factors support independent solves with stable RHS. Models and admitted snapshots document their own ownership. Streams, accumulators and RNG instances are single-owner; error atomicity is not locking. Monte Carlo workers need a concurrency-safe sampler and independent logical streams.

See [UES](docs/lvlath_UES.md) for complete numerical, cancellation, testing and ownership requirements.

---

## Choosing the right package

Start from the representation and objective; then inspect the owning result's error, readiness, witness and guarantee. [FAQ Q1.2](docs/FAQ_%26_TIPS.md#q12-how-do-i-avoid-using-the-wrong-algorithm) is the complete decision matrix. [Tutorial selection](docs/TUTORIAL.md#tutorial-algorithm-selection-guide) adds practical routes. The following high-risk distinctions apply across the catalog.

| If the input looks like... | Choose by the actual objective |
| --- | --- |
| A weighted graph | BFS only for a deliberate hop view; Dijkstra for nonnegative cost; Flow for capacity; MST/Steiner for connectivity; Match/TSP for pairing/tours. |
| A feature table | Matrix for representation/factorization; Stats for fitted moments; OLS/Ridge or Logistic/GBDT for fitted objectives; PCA/LSTM for different feature representations. |
| Timestamped observations | ClockBounds for uncertain remote offsets; ASOF for availability, Series for exact grid; ACF/PACF for fixed windows; PAA/SAX/DTW for representation/alignment; TFSAX for research only. |
| A forecasting experiment | WalkForward for eligibility, separate Isotonic or Conformal calibration, paired losses and Brier on common mature targets. |
| Realized or conditional variability | RV is observed, GJR-GARCH conditional; HMM filters discrete regimes, Kalman continuous state; Monte Carlo conditional model paths. |
| Market evidence | Distinguish finalized bars, classified tape, displayed depth, modeled parts, confirmed fills and accounting. |
| Unknown target or censored episode | FirstPassage has six states, CompetingRisk uses censor evidence, not individual probabilities. |
| Risk numbers | Drawdown on marks; Sharpe/Sortino on matched returns; ProfitFactor on closed cycles; TailRisk on comparable signed integer losses. |

### By failure mode you need to avoid

Preserve finite zero versus absence, exact/approximate status, original indices, actual publication times and independent masks. Never turn a failed fit, unrepresentable output, partial path, unavailable conformal rank or missing mark into zero. Do not refit on heldout data, infer timestamps from array position or assume locks/checkpoint hashes authenticate source history. Use the package-specific diagnostic chapters in [FAQ](docs/FAQ_%26_TIPS.md), including numeric range, solver conditioning, cancellation and replay cases.

### Minimum-weight perfect matching: `match` is not `tsp`

`match.Perfect` solves complete undirected minimum-weight pairing on an **even
ordered subset** of original `matrix.Matrix` indices. The result contains
canonical original-index `Pairs`, raw checked `Cost`, algorithm identity and
`Optimal` metadata. It does **not** plan a route or change graph topology.
The independent Blossom numerical engine is exact-or-error; there is no
fallback to Greedy. `match.GreedyPerfect` uses the existing deterministic
last-pivot/swap-delete heuristic and cannot claim global optimality.

```go
// Complete symmetric cost model with three possible matching costs: 5, 4, 101.
dist, err := matrix.NewDense(4, 4)
if err != nil {
    return err
}
if err := dist.Fill([]float64{
    0, 2, 2, 1,
    2, 0, 100, 2,
    2, 100, 0, 3,
    1, 2, 3, 0,
}); err != nil {
    return err
}
exact, err := match.Perfect(dist, []int{0, 1, 2, 3})
if err != nil {
    return err
}
fmt.Println(exact.Pairs, exact.Cost) // [{0 2} {1 3}] 4
```

This fragment belongs inside a function returning `error`; add the imports
`fmt`, `github.com/lvlath/go/numeric/matrix` and `github.com/lvlath/go/graph/match`.
For a complete executable 20-task transport handoff, 12-node radio pairing
and MST/odd-degree/Eulerian integration, run
`go test ./graph/match -run '^ExamplePerfect_' -count=1` and see
[`docs/MATCH.md`](docs/MATCH.md) and [`graph/match/example_test.go`](graph/match/example_test.go).
The suite explicitly demonstrates Greedy cost **101** on the four-node trap
versus exact cost **4**. The TSP Christofides adapter validates the detached
match and owns all multigraph mutation: `tsp -> match -> matrix`, never
`match -> tsp`. The 1.5 Christofides theorem additionally requires a
symmetric **metric**TSP matrix; matching alone does not establish metricity.

<a id="by-question-type"></a>

## Documentation and contribution workflow

Documentation quality is part of the project standard. A package is considered mature when it has:

1. `{family}/{package}/doc.go` with implemented API, options, errors, and complexity.
2. `docs/{PACKAGE}.md` with math, proofs/invariants, pseudocode, diagrams, examples, and pitfalls.
3. Scenario-driven examples in `examples/` or `example_test.go`.
4. Validation, medium, and special tests.
5. Benchmarks where performance matters.
6. CI passing: `go test`, `go vet`, and `golangci-lint`.

For any owning package, run its actual examples with `go test ./FAMILY/PACKAGE -run '^Example' -count=1` (replace FAMILY/PACKAGE with the actual owning directory). For cross-package programs use the [scenario index](examples/README.md) and `go run ./examples/verify.go`. The [documentation index](docs/README.md) links each guide and charter. The release gate includes the full package test suite, `go vet`, race tests where applicable, repository lint configuration and the composite verifier. A successful format or syntax check is not a CI pass.

For contribution rules, branch flow, tests, linting, and coverage expectations, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## License

This project is licensed under **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`).

AGPL-3.0-only has obligations for conveyance and, under section 13, remote network interaction with a modified covered program. Read the actual [license](LICENSE) and assess your integration with qualified counsel; this summary is not a legal opinion.

If you want to use `lvlath` in a proprietary environment without AGPL source-disclosure obligations, contact the maintainer for commercial licensing terms:

**katalvlaran@gmail.com**

---

## Support

* GitHub Issues: `github.com/lvlath/go/issues`
* API reference: `pkg.go.dev/github.com/lvlath/go`
* Maintainer contact: `katalvlaran@gmail.com`

---

**lvlath** - mathematical computation with explicit contracts, inspectable evidence and reproducible workflows.
