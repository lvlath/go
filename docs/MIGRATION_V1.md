# Migrating to lvlath v1.0.0

The initial public tag `v0.1.0` used eleven flat package paths. The [grouped layout](PACKAGE_LAYOUT.md) is already implemented on `main`. The first stable release establishes that layout as the v1 public import surface. There is still one module, `github.com/lvlath/go`, and no `/v1` suffix. The minimum Go version remains 1.23.4.

## 1. Update the dependency and imports together

In an existing consumer, create a focused migration branch. After the tag is published, request the version and the **new** import paths together. For example, for graph and time-series consumers:

```sh
go get github.com/lvlath/go/graph/core@v1.0.0 github.com/lvlath/go/timeseries/dtw@v1.0.0
```

Replace the corresponding old imports in source, tests, benchmarks, generated files and tooling. Run `go mod tidy` only after every stale import is removed. Before the tag exists, test the candidate with an exact commit or an isolated local `replace` in a separate consumer module; do not add `replace` to lvlath itself.

```go
// Old v0 paths (historical; do not use in v1):
// import "github.com/lvlath/go/core"
// import "github.com/lvlath/go/dtw"

// v1 paths:
import (
    "github.com/lvlath/go/graph/core"
    "github.com/lvlath/go/timeseries/dtw"
)
```

The local package identifiers remain `core` and `dtw`. The import path participates in Go type identity: do not combine graphs, errors, types or other package values from old and new implementations in the same boundary. Since v0 and v1 share the module path, Go's version selection chooses one module version, not two separately installable versions. Update direct and transitive consumers that still require the flat packages. No compatibility aliases or forwarding packages are shipped.

## 2. Complete import mapping

Prefix both columns with `github.com/lvlath/go/`. The left column is the old flat name; the last column distinguishes actual v0.1.0 packages from packages introduced during subsequent development. It is not a claim that all 55 existed in the old tag.

| Former flat path | v1 path | First availability |
| --- | --- | --- |
| `core` | `graph/core` | v0.1.0 |
| `builder` | `graph/builder` | v0.1.0 |
| `gridgraph` | `graph/gridgraph` | v0.1.0 |
| `bfs` | `graph/bfs` | v0.1.0 |
| `dfs` | `graph/dfs` | v0.1.0 |
| `dijkstra` | `graph/dijkstra` | v0.1.0 |
| `mst` | `graph/mst` | v0.1.0 |
| `flow` | `graph/flow` | v0.1.0 |
| `match` | `graph/match` | post-v0.1.0 development |
| `tsp` | `graph/tsp` | v0.1.0 |
| `matrix` | `numeric/matrix` | v0.1.0 |
| `stats` | `numeric/stats` | post-v0.1.0 development |
| `series` | `timeseries/series` | post-v0.1.0 development |
| `acf` | `timeseries/acf` | post-v0.1.0 development |
| `pacf` | `timeseries/pacf` | post-v0.1.0 development |
| `paa` | `timeseries/paa` | post-v0.1.0 development |
| `sax` | `timeseries/sax` | post-v0.1.0 development |
| `dtw` | `timeseries/dtw` | v0.1.0 |
| `tfsax` | `timeseries/tfsax` | post-v0.1.0 development |
| `pivots` | `timeseries/pivots` | post-v0.1.0 development |
| `cusum` | `timeseries/cusum` | post-v0.1.0 development |
| `ols` | `ml/ols` | post-v0.1.0 development |
| `ridge` | `ml/ridge` | post-v0.1.0 development |
| `pca` | `ml/pca` | post-v0.1.0 development |
| `lstm` | `ml/lstm` | post-v0.1.0 development |
| `rng` | `stochastic/rng` | post-v0.1.0 development |
| `bootstrap` | `stochastic/bootstrap` | post-v0.1.0 development |
| `montecarlo` | `stochastic/montecarlo` | post-v0.1.0 development |
| `gbm` | `stochastic/gbm` | post-v0.1.0 development |
| `jumpdiffusion` | `stochastic/jumpdiffusion` | post-v0.1.0 development |
| `hmm` | `econometrics/hmm` | post-v0.1.0 development |
| `arima` | `econometrics/arima` | post-v0.1.0 development |
| `gjrgarch` | `econometrics/gjrgarch` | post-v0.1.0 development |
| `ema` | `indicators/ema` | post-v0.1.0 development |
| `rsi` | `indicators/rsi` | post-v0.1.0 development |
| `macd` | `indicators/macd` | post-v0.1.0 development |
| `atr` | `indicators/atr` | post-v0.1.0 development |
| `bbands` | `indicators/bbands` | post-v0.1.0 development |
| `keltner` | `indicators/keltner` | post-v0.1.0 development |
| `donchian` | `indicators/donchian` | post-v0.1.0 development |
| `mfi` | `indicators/mfi` | post-v0.1.0 development |
| `obv` | `indicators/obv` | post-v0.1.0 development |
| `ad` | `indicators/ad` | post-v0.1.0 development |
| `vwap` | `market/vwap` | post-v0.1.0 development |
| `cvd` | `market/cvd` | post-v0.1.0 development |
| `volumeprofile` | `market/volumeprofile` | post-v0.1.0 development |
| `sessionlevels` | `market/sessionlevels` | post-v0.1.0 development |
| `candleshape` | `market/candleshape` | post-v0.1.0 development |
| `fvg` | `market/fvg` | post-v0.1.0 development |
| `doubleturn` | `market/doubleturn` | post-v0.1.0 development |
| `drawdown` | `evaluation/drawdown` | post-v0.1.0 development |
| `sharpe` | `evaluation/sharpe` | post-v0.1.0 development |
| `sortino` | `evaluation/sortino` | post-v0.1.0 development |
| `profitfactor` | `evaluation/profitfactor` | post-v0.1.0 development |
| `pairedloss` | `evaluation/pairedloss` | post-v0.1.0 development |

## 3. Review semantic changes, not just paths

The v0 line had no stable API guarantee. The table maps package identity, not every exported symbol or previous behavioral contract. Use the [package index](README.md), each owning `doc.go` and API GoDoc at the selected revision. In particular:

- Graph: check topology capabilities, edge identity, orientation, exact vs heuristic objectives, interruption and unreachable semantics. Use the canonical MaxFlow and target-search contracts rather than assuming older result layouts.
- Numeric and time series: distinguish finite-only kernels from absence markers, preserve original coordinates and explicit readiness/validity, and select the documented metric or factorization mode.
- Fitted models and stochastic work: preserve training/holdout boundaries, time units, RNG identity, model IDs and state format versions. Restore only through the documented version checks; do not bypass them.
- Market and evaluation: maintain actual data availability, target maturity, volume provenance, units and cohort membership. Do not equate a favorable forecast score with realized profitability.

## 4. Verify the consumer

```sh
go mod tidy
go mod verify
go list -deps ./...
go test -count=1 ./...
go vet ./...
go test -race ./...
```

Check the selected module version with `go list -m github.com/lvlath/go`. Confirm that every lvlath import has its family segment, error checks still use `errors.Is`, and application witnesses, numeric outputs and serialized-state transitions match the expected v1 contracts. Rerun the application's own integration and performance tests. A green library test suite is not a consumer compatibility test.

## 5. Rollback and version discipline

The original `v0.1.0` tag is not rewritten. If migration must be rolled back, revert the consumer's import/API edits and module version together. A new v1 consumer cannot be rolled back just by changing the version while retaining the grouped imports. Future incompatible v1 API changes require a major-release decision and `/v2` module path, not a hidden path change in a patch release. See [Go module version numbering](https://go.dev/doc/modules/version-numbers) and [the release policy](RELEASE.md).
