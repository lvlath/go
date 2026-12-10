# Changelog

User-visible changes to `github.com/lvlath/go`. See the [release and compatibility policy](docs/RELEASE.md) for versioning rules and acceptance checks.

## v1.0.0

First stable API baseline. The `v1.0.0` tag identifies the released revision; this entry is prepared on the release candidate before the tag is published.

### Breaking changes from v0.1.0

- All eleven packages in the initial public release move from the flat module root to their owning domain directory. The module remains `github.com/lvlath/go`; it does not acquire a `/v1` suffix. Update imports and recompile dependants together. See the complete [migration mapping](docs/MIGRATION_V1.md).
- The current grouped source contains 55 algorithm packages across nine domains. The other 44 packages were introduced after the initial public release. Intermediate development revisions may also have used their old flat paths.
- v0 APIs were not a stable compatibility baseline. Beyond import spelling, verify current signatures, result types, options, sentinel errors, ownership, cancellation and numerical contracts against the actual v1 package GoDoc. Do not assume a source-only rename is sufficient.

### Capabilities in the v1 baseline

| Domain | Packages | Scope |
| --- | ---: | --- |
| [Graph](graph/README.md) | 10 | Deterministic topology, traversals, weighted target search, spanning structures, Steiner approximation, max flow, matching and tours. |
| [Numeric](numeric/README.md) | 2 | Dense graph adapters, factorization, solves, economy SVD, moments and fitted scaling. |
| [Time series](timeseries/README.md) | 9 | Exact grids, causal transforms, ACF/PACF, PAA/SAX, DTW alignment/search, confirmed pivots and CUSUM; research retrieval gate. |
| [ML](ml/README.md) | 4 | OLS, ridge, covariance PCA and frozen IFGO recurrent inference. |
| [Stochastic](stochastic/README.md) | 5 | Versioned random streams, dependent-data resampling, ordered parallel simulation, GBM and experimental Merton jumps. |
| [Econometrics](econometrics/README.md) | 3 | Hidden-state inference, conditional ARIMA forecasting and asymmetric GJR-GARCH variance. |
| [Indicators](indicators/README.md) | 10 | Price, momentum, range and candle-volume features with explicit readiness and continuation where implemented. |
| [Market](market/README.md) | 7 | Anchored means, classified execution volume, session levels, closed-bar geometry and confirmed structure. |
| [Evaluation](evaluation/README.md) | 5 | Sampled equity drawdown, risk-adjusted returns, closed-cycle PnL and matched forecast losses. |

### Engineering and documentation

- One Go module, Go 1.23.4 minimum as declared by `go.mod`, no third-party library requirements. The upstream RNG notice is retained.
- Grouped package navigation, canonical composition maps and 19 standalone composite scenarios (see the [scenario registry](examples/README.md)).
- Explicit release verification, migration guidance and versioned public contracts. Pin the v1 linter to the matching configuration schema; run ignored standalone examples explicitly.

### Limits retained in this release

- TFSAX is a research gate, not a production trend-feature encoder or certified symbolic DTW pruning implementation. Jump diffusion is an experimental model surface with documented assumptions; LSTM is frozen inference, not a training framework.
- Exact, approximate, bounded, partial and undefined outcomes remain different contracts. Mathematical accuracy does not certify a domain model, trading signal, forecast quality or operational decision.
- Snapshot, model identity and binary state formats follow their own documented schemas. Validate cross-version restoration rather than assuming interchangeable serialized states.

## v0.1.0 (2026-07-21)

Initial public release. See the [original release record](https://github.com/lvlath/go/releases/tag/v0.1.0). It contains the eleven flat packages listed in the migration guide. The original tag remains immutable and available to existing consumers.
