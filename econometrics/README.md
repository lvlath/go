# Econometrics & latent-state models

**Conditional forecasts, hidden regimes and asymmetric volatility.**

This family models the temporal dynamics behind observations. It owns three complementary model classes: hidden-state inference, conditional linear time-series forecasting and asymmetric conditional return variance. Although grouped here by use, hidden Markov models are also useful outside economics, for example in telemetry and state inference.

Use the model that matches the question and its observation law. A regime posterior, a conditional forecast and a variance estimate describe different properties. Fit on eligible history, freeze the selected model, preserve its state and evaluate the outcome separately.

This directory groups 3 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/econometrics/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`hmm`](hmm/doc.go) | Categorical and diagonal-Gaussian HMM; causal filtering, smoothing, Viterbi and multi-sequence MAP-EM. | Infer hidden states under an emission/transition model; use filtering online and retrospective methods only offline. | [Guide](../docs/HMM.md) |
| [`arima`](arima/doc.go) | Fixed nonseasonal conditional Gaussian ARIMA, anchored level forecasts and marginal innovation variance. | Forecast a declared `(p,d,q)` model; order and integration policy remain explicit. | [Guide](../docs/ARIMA.md) |
| [`gjrgarch`](gjrgarch/doc.go) | Stationary asymmetric GJR-GARCH(1,1), causal return variance, expected-variance forecast and Gaussian QMLE. | Model volatility clustering and asymmetric shocks; conditional variance is not a tail quantile. | [Guide](../docs/GJRGARCH.md) |

## How these packages compose

```text
 Historical observations ──► series / stats / caller admission
                                       │
                 ┌─────────────────────┼────────────────────┐
                 ▼                     ▼                    ▼
                hmm                  arima               gjrgarch
            regime state         conditional level      conditional variance
                 │                     │                    │
                 ▼                     ▼                    ▼
         filter / offline       issued predictions      variance evidence
         decode and smooth              │
                                        ▼
                              join matured actuals
                               + baseline predictions
                                        │
                                        ▼
                               evaluation/pairedloss
```
`acf` and `pacf` in [`timeseries`](../timeseries/README.md) may inform caller-selected ARIMA orders. The branches are independent models, not required stages of a combined forecast.

## Contract boundaries

- Keep HMM online filtering separate from smoothing and Viterbi, which can depend on future observations. Independent sequences must not create fictitious transitions.
- For ARIMA, preserve order, differencing/level anchors and stability checks. Conditional likelihood and a marginal innovation-variance forecast are not automatic order selection or calibrated coverage.
- For GJR-GARCH, align return units, variance timing and initialization; respect stationarity and fit status. Validate forecast skill and calibration on held-out targets before using it in policy.

## Applied workflows

- [Forecast diagnostics](../examples/forecast_diagnostics.go) — Connect dependence diagnostics, conditional forecasts, held-out errors and variance estimates.
- [Calibration and regimes](../examples/calibration_and_regimes.go) — Apply hidden-state inference to independently calibrated sensor observations.

From the repository root, `go test ./econometrics/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
