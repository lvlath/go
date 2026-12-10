# Stochastic computation & resampling

**Reproducible random streams, model paths and uncertainty experiments.**

This family supplies the mechanisms for reproducible stochastic experiments: versioned random streams, dependent-data index resampling, process simulation and bounded parallel vector sampling. It separates the sampling law from the driver that schedules and aggregates independent logical paths.

Use it for scenario generation, sensitivity and stress experiments, simulated path outcomes or sampling uncertainty. The caller must supply the model, units, sampling design, initial conditions and requested statistic; the driver does not calibrate the model or validate a financial or physical hypothesis.

This directory groups 5 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/stochastic/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`rng`](rng/doc.go) | Version-pinned SHA-256/PCG-DXSM logical streams, open uniforms and cached normal draws. | Derive replayable independent logical stream identities; not a cryptographic RNG. | [Guide](../docs/RNG.md) |
| [`bootstrap`](bootstrap/doc.go) | Moving, Circular and Stationary block-index replicates for dependent data. | Resample eligible index blocks; the caller computes the statistic and interval policy. | [Guide](../docs/BOOTSTRAP.md) |
| [`montecarlo`](montecarlo/doc.go) | Bounded-parallel vector Sampler, path-indexed RNG, ordered moments and optional exact empirical quantiles. | Schedule and reduce complete samples independently of worker order. | [Guide](../docs/MONTECARLO.md) |
| [`gbm`](gbm/doc.go) | Exact-in-distribution lognormal endpoint simulation on explicit elapsed-time grids. | Use geometric Brownian motion under supplied parameters; not a fitted forecasting model. | [Guide](../docs/GBM.md) |
| [`jumpdiffusion`](jumpdiffusion/doc.go) | Experimental Merton compound-Poisson lognormal jumps with compensated drift and explicit Poisson sampling. | Add jump risk under supplied assumptions; intensity zero delegates to GBM. | [Guide](../docs/JUMPDIFFUSION.md) |

## How these packages compose

```text
 montecarlo driver ──► rng factory (seed + logical pathID)
         │                          │
         │ invokes                  ▼
         └──────────────────► caller Sampler
                                │         │
                                ▼         ▼
                               gbm   jumpdiffusion
                                │         │
                                └────┬────┘
                                     ▼
                           Complete sample vector
                                     │
                                     ▼
                           Monte Carlo reduction

 Historical indices + rng ──► bootstrap ──► replicate indices
```
The first arrow is a driver-to-factory call; the factory supplies the logical-path RNG. The sampler uses that RNG. Model calls and the conversion of a full path into a vector are caller-defined; Bootstrap is an independent resampling route.

## Contract boundaries

- Pin seed, stream scheme, path IDs, model parameters, units and time grid. Do not use worker number or global random state as the path identity.
- Check complete-path status and sample dimension before reduction. Ordered reproducibility does not establish that the process or correlation model is correct.
- Bootstrap blocks must respect independent sessions, gaps and the selected resampling law. An empirical quantile is not a guaranteed tail bound; uncertainty in fitted parameters is a separate question.

## Applied workflows

- [Stochastic stress ensemble](../examples/stochastic_stress_ensemble.go) — Combine path-indexed GBM/Merton simulations, ordered Monte Carlo results and dependent-data resampling.
- [Forecast quality monitor](../examples/forecast_quality_monitor.go) — Use block-index replicates for matched forecast evidence without bridging missing slots.

From the repository root, `go test ./stochastic/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
