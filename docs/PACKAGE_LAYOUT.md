<!-- SPDX-License-Identifier: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran -->
# Package layout - nine domain families

**Status:** proposed physical layout; current `main` still uses flat package directories. Reviewed source: [`d1eff6f5e731`](https://github.com/lvlath/go/commit/d1eff6f5e73168c4c7d0e78811f6a7196977a906). There are 55 algorithm packages, one module and nine objective-based families. The root package documentation is not counted as an algorithm package.

The classification is about discoverability and mathematical responsibility, not dependency layering. Import the algorithm itself; a family directory contains a navigation README, not an aggregate Go API. See [composition maps](PACKAGE_COMPOSITION.md) for actual and caller-side use.

## Family map

| Target directory | Packages | Mathematical responsibility |
| --- | --- | --- |
| `graph/` (10) | `core`, `builder`, `gridgraph`, `bfs`, `dfs`, `dijkstra`, `mst`, `flow`, `match`, `tsp` | Topology, traversal, path costs, spanning structures, flows, matching, tours. |
| `numeric/` (2) | `matrix`, `stats` | Dense representations, factorization, solves, SVD, stable moments and fitted scaling. |
| `timeseries/` (9) | `series`, `acf`, `pacf`, `paa`, `sax`, `dtw`, `tfsax`, `pivots`, `cusum` | Grid validation, causal transforms, dependence, representation, alignment, confirmed extrema and mean-shift alarms. |
| `ml/` (4) | `ols`, `ridge`, `pca`, `lstm` | Fitted regression, PCA and frozen recurrent inference. |
| `stochastic/` (5) | `rng`, `bootstrap`, `montecarlo`, `gbm`, `jumpdiffusion` | Reproducible random streams, index resampling, simulation drivers and process paths. |
| `econometrics/` (3) | `hmm`, `arima`, `gjrgarch` | Hidden state, conditional mean/level forecasting and asymmetric conditional variance. |
| `indicators/` (10) | `ema`, `rsi`, `macd`, `atr`, `bbands`, `keltner`, `donchian`, `mfi`, `obv`, `ad` | Causal price, range, momentum and candle-volume transforms. |
| `market/` (7) | `vwap`, `cvd`, `volumeprofile`, `sessionlevels`, `candleshape`, `fvg`, `doubleturn` | Bar geometry, session levels, executed volume and confirmed market-structure events. |
| `evaluation/` (5) | `drawdown`, `sharpe`, `sortino`, `profitfactor`, `pairedloss` | Sampled equity risk, risk-adjusted returns, realized trade-cycle performance and paired forecast quality. |

## Target physical tree

```text
lvlath/go/
├── graph/ (10)
│   ├── README.md
│   ├── core/
│   ├── builder/
│   ├── gridgraph/
│   ├── bfs/
│   ├── dfs/
│   ├── dijkstra/
│   ├── mst/
│   ├── flow/
│   ├── match/
│   └── tsp/
│
├── numeric/ (2)
│   ├── README.md
│   ├── matrix/
│   └── stats/
│
├── timeseries/ (9)
│   ├── README.md
│   ├── series/
│   ├── acf/
│   ├── pacf/
│   ├── paa/
│   ├── sax/
│   ├── dtw/
│   ├── tfsax/
│   ├── pivots/
│   └── cusum/
│
├── ml/ (4)
│   ├── README.md
│   ├── ols/
│   ├── ridge/
│   ├── pca/
│   └── lstm/
│
├── stochastic/ (5)
│   ├── README.md
│   ├── rng/
│   ├── bootstrap/
│   ├── montecarlo/
│   ├── gbm/
│   └── jumpdiffusion/
│
├── econometrics/ (3)
│   ├── README.md
│   ├── hmm/
│   ├── arima/
│   └── gjrgarch/
│
├── indicators/ (10)
│   ├── README.md
│   ├── ema/
│   ├── rsi/
│   ├── macd/
│   ├── atr/
│   ├── bbands/
│   ├── keltner/
│   ├── donchian/
│   ├── mfi/
│   ├── obv/
│   └── ad/
│
├── market/ (7)
│   ├── README.md
│   ├── vwap/
│   ├── cvd/
│   ├── volumeprofile/
│   ├── sessionlevels/
│   ├── candleshape/
│   ├── fvg/
│   └── doubleturn/
│
├── evaluation/ (5)
│   ├── README.md
│   ├── drawdown/
│   ├── sharpe/
│   ├── sortino/
│   ├── profitfactor/
│   └── pairedloss/
│
├── examples/                 # flat programs; optional companion dataset
├── docs/                     # existing guides, index, UES and maps
├── .github/                  # workflows and repository metadata
├── .gitignore
├── .golangci.yml
├── AGENTS.md
├── CONTRIBUTING.md
├── README.md
├── llms.txt
├── doc.go
├── codecov.yml
├── go.mod                    # one module, unchanged except major release path if needed
├── go.sum                    # retain if required by the selected module
├── img.png
└── LICENSE
```

Retain every package directory as a unit: implementation, exported names, error identities within the same build, package tests, benchmarks, package-local documentation, test fixtures and notices. Existing root support files remain at root. This is a structural proposal, not a claim that the target directories exist today.

## Why these boundaries

- `graph` owns topology and discrete objectives. `core` stays the graph substrate even though general numeric packages can use its small public contracts (e.g. `Nilable`); this is not an instruction to invert or remove imports. `match` belongs with combinatorial optimization despite consuming costs from `matrix`.
- `numeric` owns domain-independent numerical representations and reusable statistics, rather than time or market-specific estimators. `stats` does not require every scalar operation to be a matrix operation.
- `timeseries` holds general ordered-data kernels. `pivots` accepts scalar observations and is useful outside finance; `cusum` is a general sequential mean-shift monitor, not a market pattern or a risk measure. `tfsax` remains a research gate, not a released trend encoder. `dtw` also serves nonfinancial alignment and matrix inputs.
- `ml` separates fitted or externally parameterized models from descriptive statistics. `pca` is an unsupervised model/projection, not a replacement for matrix SVD; `lstm` provides inference, not a full training framework.
- `stochastic` owns path sampling, model dynamics and RNG/reduction. `econometrics` owns fitted sequence/regime/conditional-distribution models. HMM has applications outside economics; it sits here with temporal probabilistic models, not because its domain is restricted to prices. Do not force a stochastic dependency on ARIMA or HMM.
- `indicators` contains streaming or batch numerical transforms of admitted market observations. `market` contains richer price geometry, session/anchor policies and executed-volume evidence. The line is semantic: `mfi`, `obv`, `ad` use candle-level volumes; `cvd`, `volumeprofile` require explicit execution data. VWAP belongs with anchor/quantity policy. CandleShape stays in market rather than inventing a morphology family. `doubleturn` uses general `pivots` internally but adds market-close geometry and confirmation. Cross-family reuse is expected.
- `evaluation` supersedes `risk`: drawdown, Sharpe, Sortino and ProfitFactor assess realized outcomes under explicit accounting assumptions, while PairedLoss assesses matched matured forecasts. A forecast score is not realized performance. Keep this family independent of forecasting and trading decisions.

## Flat versus grouped

| Concern | Existing flat layout | Proposed family layout |
| --- | --- | --- |
| Import spelling | Short, stable | One semantic segment longer |
| Discoverability | 55 peers in root; index essential | 9 entry points, each with 2–10 algorithm packages |
| Mathematical kernel or memory cost | Unchanged | Unchanged if relocation is mechanical |
| Source compatibility | Existing clients continue | Import paths and named type identities change |
| Dependency design | Cross-package imports | Same graph, with renamed paths; no layer rule |
| Maintenance | One root listing | Family READMEs + single central catalog need synchronization |
| Release risk | Low for navigation-only changes | Requires version decision, complete mechanical migration and verification |

Recommendation: use the nine-family layout as the long-term physical target; until a planned breaking release, improve navigation in the current layout. If the project is still at v0 with controlled clients, relocate before freezing v1; if a stable v1 API is already published, use a new major version (e.g. `github.com/lvlath/go/v2`) or keep the flat imports. Do not remove a published v1 package in a minor release. The directory move itself does not improve algorithm speed, allocations or runtime concurrency.

## Mechanical migration contract

1. Record the exact baseline commit, current release tags, complete package list and the current `go list -json ./...` / `go list -deps -json ./...` output. Inventory Go imports in production/tests/examples, build tags, documentation links, examples in Markdown, `pkg.go.dev` links, package-specific commands, CI/Codecov paths, coverage tools and any consumers. Fix existing baseline failures separately.
2. Choose the version and module path first. For a pre-v1 move with unchanged module path, `github.com/lvlath/go/timeseries/dtw` becomes `github.com/lvlath/go/timeseries/dtw`; for a v2 release it becomes `github.com/lvlath/go/v2/timeseries/dtw`. `package dtw` and `dtw.Align` stay unchanged. The old/new named types are distinct identities if both package paths are loaded. No alias bridge or forwarding package without a separate approved compatibility contract.
3. Move complete algorithm directories using `git mv`. Rewrite only import paths and necessary path references (including external test imports, example file lists, coverage filters and docs). Do not change algorithms, public symbol names, constants, error contracts, snapshot versions or fixtures merely because paths changed. Do not add nested modules, family `doc.go` packages, duplicated implementations or `internal` around public APIs.
4. Keep `docs/` and `examples/` flat. Family README files are navigation entries that link to owning package charters, the existing guides and selected composite scenarios; they do not repeat the math. Update old path references and stable anchors as a distinct mechanical commit. Update the organization and personal profiles only after the relocated paths exist on the published branch.
5. Compare the pre/post package sets under a one-to-one path mapping. Compare the actual import edges after normalization (not the composition drawings); reject cycles, stale imports, missing files, changed algorithm sources beyond path edits and missing tests or examples. Check every fixture checksum. Inspect `go.sum`/module graph; no accidental external dependencies.
6. On the declared Go toolchain, run `go list ./...`, `go mod verify`, `go test -count=1 ./...`, `go test -race ./...`, `go vet ./...`, the configured linter, fresh coverage, and `go run ./examples/verify.go -repeat` (the standalone ignored files are not covered by `go test ./...`). Compare coverage by normalized paths, numeric results, deterministic witnesses, ownership and replay artifacts. Benchmark only representative unchanged kernels before/after; directory depth is not a performance optimization. Verify case-sensitive Markdown links and public import examples; test a separate downstream module against the release candidate.
7. Merge only after the path migration and consumer verification are complete; tag the chosen release, retain prior tags and publish a migration mapping. Keep the current documentation honest until then. Roll back the entire mechanical commit on failure rather than mixing old and new imports.

References: [Go module layout](https://go.dev/doc/modules/layout), [module version numbering](https://go.dev/doc/modules/version-numbers), [major version migration](https://go.dev/doc/modules/major-version), [package naming](https://go.dev/blog/package-names).
