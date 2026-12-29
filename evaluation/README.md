# Risk, realized performance & forecast evaluation

**Sampled event evidence, causal admission, comparable outcomes, risk-adjusted measures and matched model evidence.**

This family labels sampled competing events, admits chronological forecast cohorts and evaluates defined outcomes. It separates the observed path of equity, return-relative ratios, settled trade-cycle performance and matched forecast quality. The packages compute evidence under explicit accounting and comparison policies; they do not simulate executions, train predictors or choose an investment strategy.

Start with the input object: sampled equity, compatible return/target rows, completed net PnL cycles, explicit issue/risk/availability metadata, or matured actual/model/baseline predictions. A favorable forecast score and realized profitability answer distinct questions and must be reported independently.

This directory groups 9 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/evaluation/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`drawdown`](drawdown/doc.go) | Sampled equity depth, exact maximum witness and first recovery; batch-only. | Inspect loss from an observed peak; keep cashflow policy and sampled observation grid explicit. | [Guide](../docs/DRAWDOWN.md) |
| [`sharpe`](sharpe/doc.go) | Excess-return mean relative to dispersion, explicit denominator and conditional annualization; batch-only. | Compare risk-adjusted excess returns with compatible rates and periods. | [Guide](../docs/SHARPE.md) |
| [`sortino`](sortino/doc.go) | Target-relative mean excess over full-count downside RMS, explicit MAR and scaling; batch-only. | Evaluate downside relative to a declared target, not the standard deviation of losing rows only. | [Guide](../docs/SORTINO.md) |
| [`profitfactor`](profitfactor/doc.go) | Exact net closed-cycle PnL aggregation, correctly rounded ratio and explicit undefined reasons; batch-only. | Evaluate gross positive versus gross negative net realized cycles in a common monetary unit. | [Guide](../docs/PROFITFACTOR.md) |
| [`tailrisk`](tailrisk/doc.go) | Exact integer VaR and rational ES, including atomic boundary mass; batch-only. | Use `Compute` for arbitrary confidence, `Compute95` or `Compute99` for full reports at fixed levels; scalar projections retain definition and error. | [Guide](../docs/TAILRISK.md) |
| [`pairedloss`](pairedloss/doc.go) | Matched model/baseline absolute losses, independent coverage, exact Gain, disjoint accumulator merges and PLL1. | Compare the same matured target cohort and keep missing predictions visible. | [Guide](../docs/PAIREDLOSS.md) |
| [`walkforward`](walkforward/doc.go) | Causal three-way chronological roles, separate issue/score masks, predetermined risk purge and label maturity. | Establish train/calibration/test admission before fitting, calibrating or scoring a forecast. | [Guide](../docs/WALKFORWARD.md) |
| [`forecastscore`](forecastscore/doc.go) | Exact paired Brier, signed Gain, independent reliability bins and ECE. | Audit frozen binary probabilities on an identical matured cohort; report coverage and calibration separately. | [Guide](../docs/FORECASTSCORE.md) |
| [`firstpassage`](firstpassage/doc.go) | First confirmed competing event, proof availability and explicit uncertainty; batch-only. | Label one episode on a fixed sampled grid without filling gaps or guessing order. | [Guide](../docs/FIRSTPASSAGE.md) |
| [`competingrisk`](competingrisk/doc.go) | Aalen–Johansen cumulative incidence for two exclusive causes and right censoring. | Estimate a mature cohort, inspect supported horizons and preserve missing-outcome sensitivity. | [Guide](../docs/COMPETINGRISK.md) |

## How these packages compose

```text
 Strategy / portfolio ledger            Frozen forecasts + reconciled actuals
              │                                       │
      ┌───────┼────────┐                  walkforward + target join
      ▼       ▼        ▼                              │
    equity  returns  closed cycles                    ▼
      │       │        │                          pairedloss
      ▼       ▼        ▼                         ┌────┴────┐
  drawdown sharpe/   profitfactor                ▼         ▼
           sortino                            summary   trace / folds
      └───────┴────────┘                         │         │
              ▼                                  ▼         ▼
      realized risk report                 coverage    cusum / bootstrap
                                                        (caller policy)

    Binary probabilities + reconciled events → forecastscore → Brier/Gain/ECE
```

Before the forecast branch, `walkforward.Split` on issue-time evidence assigns Role/CanIssue. Fit on admitted Train labels, calibrate frozen predictions on admitted Calibration labels and freeze the Test forecasts. At reconciliation, a second Split supplies Test/CanScore; pair only the matching target/horizon/version with independent forecasts. Preserve all original scheduled Test slots. This is caller data flow, not a package import chain.

For two frozen probabilities of the same binary event, `forecastscore.ScoreBinary` is an independent caller-selected branch from the same aligned records. It reports the original-index common cohort, exact paired Brier Gain, two independent reliability histograms and ECE. Its output is not a PairedLoss trace or checkpoint. Keep the historical and zero stress comparators on the same mask, and replay disjoint original rows for pooled Brier/ECE.

`firstpassage.Evaluate` supplies a caller-owned binary target and prefix maturity; preserve all six outcome counts. Adapt the fixed inclusive risk End with checked End+1 before WalkForward; never substitute the early event time.

For cohort incidence, adapt proven events to normalized durations and final observation loss to its last confirmed tick. Keep pending and ambiguous outcomes visible; do not require a valid binary label for right-censored histories. `competingrisk.Estimate` is a separate cohort estimator, not a FirstPassage classifier or forecast score.

`cusum` and `bootstrap` live in [`timeseries`](../timeseries/README.md) and [`stochastic`](../stochastic/README.md). They can consume appropriately aligned evaluation evidence; the two reports remain independent.

## Contract boundaries

- Choose cashflow/NAV policy, return units and periodicity before computing ratios; undefined denominators are not valid zero scores. Keep annualization assumptions explicit.
- Precommit explicit period boundaries and maximum risk. Never use an early label or embargo as a purge exemption; never expose CanScore or outcome-dependent reasons at issuance.
- Compare model and baseline on the same admitted target/horizon/unit cohort, including independent masks. Exact Gain is rounded independently of both MAEs and the trace.
- For binary probabilities, independently round Brier, Gain and ECE; never infer ranking skill from grouped ECE or fit a comparator on test prevalence. ForecastScore is batch-only: pool original rows, not reports.
- Only merge caller-proven disjoint cohorts. Bind checkpoint and source identity externally. Preserve missing slots for downstream block resampling and frozen sequential calibration.

## Applied workflows

- [Portfolio risk audit](../examples/portfolio_risk_audit.go) — Reconcile sampled equity, matched returns and closed-cycle results under one accounting policy.
- [Forecast quality monitor](../examples/forecast_quality_monitor.go) — Score common matured targets, verify exact folds and monitor sustained loss changes.
- [Causal split audit](../examples/causal_split_audit.go) — Validate an industrial pressure grid, freeze issue-only forecasts, admit final targets and independently verify the last pair and eligible contiguous blocks.
- [Binary forecast audit](../examples/binary_forecast_audit.go) — Freeze a prior before test, audit separate Brier/MAE evidence, preserve independent masks and compare zero stress on the same cohort.
- [Sampled event audit](../examples/sampled_event_audit.go) — Reconcile six outcomes, unknown bounds, delayed proof, fixed-risk overlap and common Brier cohort.
- [Event cohort audit](../examples/event_cohort.go) — Fixed maturity, normalized censor times, ambiguity sensitivity and separate source-version cohorts.

From the repository root, `go test ./evaluation/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
