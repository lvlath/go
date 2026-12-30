# Numerical foundations & statistics

**Dense representations, linear algebra and reusable statistical primitives.**

This family owns the domain-independent numerical objects used by graph adapters, fitted models and analytical pipelines. `matrix` provides dense representations and linear-algebra kernels; `stats` provides stable scalar moments and reusable fitted column scaling. `information` compares aligned discrete count distributions with equal weights and detached contributions. None requires a market or temporal interpretation.

Use these packages when the problem is a numerical representation, a factorization, a solve or a statistical transformation. Fitted regression and PCA belong to [`ml`](../ml/README.md), while lag-specific estimators belong to [`timeseries`](../timeseries/README.md).

This directory groups 3 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/numeric/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`matrix`](matrix/doc.go) | Row-major dense algebra, graph adjacency/incidence and metric closure, statistics, pivoted factorizations, solves and direct economy SVD. | Choose matrix structure, solver, finite-value policy and rank/conditioning requirements explicitly. | [Guide](../docs/MATRICES.md) |
| [`stats`](stats/doc.go) | Scaled Welford/Chan moments, deterministic partition merges and immutable fitted column standardization. | Use scalar moments without a matrix; use fitted scaling when training and evaluation must share coordinates. | [Guide](../docs/STATS.md) |
| [`information`](information/doc.go) | Equal-weight discrete Jensen-Shannon divergence in nats; exact totals and per-bin contributions. | Compare independently normalized counts under one frozen dictionary, not scalar sample moments. | [Guide](../docs/INFORMATION.md) |

## How these packages compose

```text
 core.Graph ──► matrix graph adapters ──► costs / incidence
 Numeric rows ──► matrix ──► factor / solve / SVD
       │             │
       └──► stats ◄──┘  (optional fitted column scaling)
                │
                ▼
     frozen coordinates ──► ml / caller analysis
 Fixed aligned count histograms ──► information ──► caller shift diagnostics
```
These are alternative input routes, not a mandatory preprocessing chain. Scalar moments and dense factorizations can also be used independently.

## Contract boundaries

- Graph distance matrices may represent missing arcs with `+Inf`; finite-only numerical kernels do not accept that marker as an ordinary number. Preserve real zero-weight edges and closure provenance.
- Select an admitted decomposition or solve; rank deficiency, ill-conditioning and convergence failure must not be silently replaced with another algorithm. A QR solve is not an implicit SVD solve.
- Freeze scaling from eligible training rows, retain feature order and physical units, and do not refit on holdout data. A deterministic merge policy is not a general promise of identical rounding under arbitrary regrouping.
- Keep discrete dictionaries, exact counts and readiness denominators aligned. A valid zero contribution is not an absent bin; JS is not a test statistic or automatic retraining threshold.

## Applied workflows

- [Calibration and regimes](../examples/calibration_and_regimes.go) — Fit scaling, OLS/Ridge and PCA in a sensor calibration workflow.
- [Infrastructure resilience](../examples/infrastructure_resilience.go) — Inspect graph-to-matrix conversion and numerical evidence.
- [Shift monitor](../examples/shift_monitor.go) — Preserve all scheduled availability slots and compare common-ready features and matured errors.

From the repository root, `go test ./numeric/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
