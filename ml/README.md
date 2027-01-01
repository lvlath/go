# Machine learning & fitted inference

**Regression, dimensionality reduction and recurrent inference.**

This family provides narrowly defined fitted models and inference kernels for finite numerical features. It owns unweighted linear regression, L2-regularized linear regression, regularized binary logistic regression, deterministic histogram-based binary boosting, exact weighted binary isotonic calibration, conservative split-conformal regression intervals, covariance PCA and deterministic forward inference for externally supplied LSTM weights. It is not a general-purpose training, tensor or deep-learning framework.

The common workflow is to establish an eligible training cohort, fit or supply the model, freeze its coordinates and parameters, then publish predictions, projections or recurrent outputs on compatible observations. The task-specific target, feature packing and downstream decision remain caller-owned.

This directory groups 8 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/ml/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`ols`](ols/doc.go) | Full-column-rank ordinary least squares via column-pivoted QR, physical-unit coefficients and immutable fit. | Use an identifiable linear model when the admitted design has full rank. | [Guide](../docs/OLS.md) |
| [`ridge`](ridge/doc.go) | Positive-Lambda Tikhonov regression via protected augmented pivoted QR. | Use a declared L2 objective for wide or correlated designs; not a hidden OLS fallback. | [Guide](../docs/RIDGE.md) |
| [`logistic`](logistic/doc.go) | L2-regularized Bernoulli loss with balanced intercept prior and verified stationarity. | Estimate one binary event on admitted prepared features, including explicitly anchored single-class samples. | [Guide](../docs/LOGISTIC.md) |
| [`gbdt`](gbdt/doc.go) | Shallow second-order binary trees, observed train-only cuts and immutable inference. | Test nonlinear conditional interactions on the same mature cohort as logistic. | [Guide](../docs/GBDT.md) |
| [`isotonic`](isotonic/doc.go) | Exact weighted monotone calibration of frozen scalar scores, immutable maximal plateaus. | Use separate known outcomes to calibrate a ranking without retraining it. | [Guide](../docs/ISOTONIC.md) |
| [`conformal`](conformal/doc.go) | Nonnegative regression score, exact rank and outward immutable-radius expansion. | Calibrate frozen regression bounds on separate mature targets; keep unavailable ranks explicit. | [Guide](../docs/CONFORMAL.md) |
| [`pca`](pca/doc.go) | Certified covariance eigenbasis, frozen projection and reconstruction in original units. | Reduce dimensions or inspect reconstruction with a training-only basis. | [Guide](../docs/PCA.md) |
| [`lstm`](lstm/doc.go) | Single-layer unidirectional IFGO recurrent forward inference, masks and chunk-state continuation. | Supply compatible external weights and task-specific input/output adapters; no training. | [Guide](../docs/LSTM.md) |

## How these packages compose

```text
 Training rows ──► numeric/matrix + optional stats scaler
                              │
                              ▼
                     declared coordinates
               ┌──────────────┼──────────────┐
               ▼              ▼              ▼
             ols            ridge           pca
               │              │              │
               └──────────────┼──────────────┘
                              ▼
                        frozen models
                              │
 Holdout rows ───────────────►┴──► prediction / projection
  (same fitted coordinates)

 External weights + tensor packing ──► lstm ──► recurrent outputs
 Prepared row-major features + matured binary labels ──► logistic ──► frozen probabilities
 Prepared row-major features + matured binary labels ──► gbdt ──► frozen probabilities
 Frozen scores + separate mature outcomes ──► isotonic ──► calibrated probabilities
 Frozen regression bounds + mature targets ──► conformal ──► expanded regression intervals
```
The caller may use PCA as preprocessing, but it is not mandatory. Use an explicit prediction head/target adapter before scoring with [`evaluation/pairedloss`](../evaluation/pairedloss/doc.go).

The only direct algorithm dependency of `logistic` is `optim/lbfgs`. Pass frozen probabilities to [`evaluation/forecastscore`](../evaluation/forecastscore/doc.go) on a separate common matured cohort through a caller adapter; neither scoring nor post-fit calibration is part of logistic training. `gbdt` uses only the Go standard library and trains independent tree state; its quantile preparation is not shared with holdout or logistic.

`isotonic` is independent of both classifiers and the evaluator. The caller freezes the score producer, fits the map on a later calibration cohort, then queries it under explicit policies on an untouched test.

`conformal` also has no direct algorithm imports. Fit its radius after the regression and transforms are frozen, then apply before test targets mature. `walkforward` provides temporal admission through a caller adapter, not an exchangeability proof.

## Contract boundaries

- Freeze preprocessing, feature ordering, intercept/scaling choices and model identity before evaluation. Fit and transform are different operations.
- Ridge solves a different objective from OLS; PCA is a covariance model, not a replacement for numerical SVD. Honor rank, convergence and numerical failures.
- Logistic normalizes data and prior loss by the real row count; the intercept is never L2-penalized. Choose prior mass explicitly; no hidden fallback for single-class samples.
- GBDT uses summed leaf derivatives and an explicit Plan, requires both classes, and retains every unpenalized training loss. A zero-gain first split is not admitted.
- Isotonic groups exact equal scores, compares exact integer fractions, and merges equal fractions. Never treat rounded probabilities as block identities. `Clamp` preserves `Outside`; no hidden clipping or fitting on test labels.
- Conformal uses an exact fractional alpha, nonnegative scores and outward TwoSum rounding. Preserve unavailable ranks, never mask ErrNumeric, and report empirical coverage and width independently of risk decisions.
- LSTM accepts the documented IFGO parameter layout and state/mask contract. Do not infer a trained forecasting head or promise bitwise equality to another framework.

## Applied workflows

- [Calibration and regimes](../examples/calibration_and_regimes.go) - Fit linear and regularized sensor models with PCA and independent regime evidence.
- [Masked recurrent monitor](../examples/masked_recurrent_monitor.go) - Apply frozen scaling and supplied recurrent weights; compare full and chunked inference.
- [Binary probability examples](logistic/example_test.go) - Rare disputes, zero-fill windows, finite separated cooling models, frozen dispatch scale, parallel predictions and a matured execution holdout.
- [Histogram boosting examples](gbdt/example_test.go) - Quote quality, execution availability, redundant sensors, load drift and unseen operating modes.
- [Isotonic calibration examples](isotonic/example_test.go) - Fleet maintenance, reversed health-score orientation, payment-review continuation, SLO range shift and independent rare-event scoring.
- [Conformal calibration examples](conformal/example_test.go) - Refrigerated logistics, delivery windows, rare-level abstention, delayed metering and inventory ties.

From the repository root, `go test ./ml/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
