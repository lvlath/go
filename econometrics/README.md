# Econometrics & latent-state models

**Conditional forecasts, hidden regimes, asymmetric volatility, observed variation and causal state estimation.**

This family owns fitted temporal models, explicit linear state filters and exact observed variation. Its complementary tasks are hidden-state inference, conditional linear time-series forecasting, asymmetric conditional return variance, realized/bipower measurement and linear state estimation. Hidden Markov and Kalman models are also useful outside economics, for example in telemetry and state inference.

Choose the operation that matches the question and its observation law. A regime posterior, a conditional forecast, a conditional variance and observed variation describe different properties. Fit models on eligible history, freeze the selected model, preserve its state and evaluate the outcome separately.

This directory groups 5 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/econometrics/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`hmm`](hmm/doc.go) | Categorical and diagonal-Gaussian HMM; causal filtering, smoothing, Viterbi and multi-sequence MAP-EM. | Infer hidden states under an emission/transition model; use filtering online and retrospective methods only offline. | [Guide](../docs/HMM.md) |
| [`arima`](arima/doc.go) | Fixed nonseasonal conditional Gaussian ARIMA, anchored level forecasts and marginal innovation variance. | Forecast a declared `(p,d,q)` model; order and integration policy remain explicit. | [Guide](../docs/ARIMA.md) |
| [`gjrgarch`](gjrgarch/doc.go) | Stationary asymmetric GJR-GARCH(1,1), causal return variance, expected-variance forecast and Gaussian QMLE. | Model volatility clustering and asymmetric shocks; conditional variance is not a tail quantile. | [Guide](../docs/GJRGARCH.md) |
| [`rv`](rv/doc.go) | Exact trailing realized variation, volatility, bipower and positive excess. | Measure completed return windows; retain explicit gaps and resets. | [Guide](../docs/RV.md) |
| [`kalman`](kalman/doc.go) | Causal linear state-space transition and correction with Joseph covariance. | Estimate a dynamic coefficient, position or physical state with explicit missing channels. | [Guide](../docs/KALMAN.md) |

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

 Closed returns + explicit masks ──► rv ──► observed RV / BPV / excess
                          (independent observed measurement)
 Previous posterior + explicit Frame ──► kalman ──► prior / posterior / diagnostics
```
`acf` and `pacf` in [`timeseries`](../timeseries/README.md) may inform caller-selected ARIMA orders. The branches are independent measurements or models, not required stages of a combined forecast.

## Contract boundaries

- Keep HMM online filtering separate from smoothing and Viterbi, which can depend on future observations. Independent sequences must not create fictitious transitions.
- For ARIMA, preserve order, differencing/level anchors and stability checks. Conditional likelihood and a marginal innovation-variance forecast are not automatic order selection or calibrated coverage.
- For GJR-GARCH, align return units, variance timing and initialization; respect stationarity and fit status. Validate forecast skill and calibration on held-out targets before using it in policy.
- For RV, preserve each scheduled interval, use decimal log returns, check Ready and keep observed variation separate from conditional forecasts. A missing price removes both adjacent returns; PositiveExcess is not a jump test.
- For Kalman, keep full R and all numeric fields valid even during outages. G is a factor; never add jitter. Caller owns elapsed time, source readiness and external checkpoint identity.

## Applied workflows

- [Forecast diagnostics](../examples/forecast_diagnostics.go) - Connect dependence diagnostics, conditional forecasts, held-out errors and variance estimates.
- [Calibration and regimes](../examples/calibration_and_regimes.go) - Apply hidden-state inference to independently calibrated sensor observations.
- [Realized regime](../examples/realized_regime.go) - Prepare contiguous returns, measure exact past windows and compare frozen forecasts on matured common targets.
- [Causal beta audit](../examples/causal_beta.go) - Compare a frozen zero-intercept OLS baseline with an issued dynamic coefficient on matured common residuals.

From the repository root, `go test ./econometrics/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
