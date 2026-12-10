# Risk, realized performance & forecast evaluation

**Comparable outcomes, risk-adjusted measures and matched model evidence.**

This family evaluates already defined outcomes. It separates the observed path of equity, return-relative ratios, settled trade-cycle performance and matched forecast quality. The packages compute evidence under explicit accounting and comparison policies; they do not simulate executions, train predictors or choose an investment strategy.

Start with the input object: sampled equity, compatible return/target rows, completed net PnL cycles or matured actual/model/baseline predictions. A favorable forecast score and realized profitability answer distinct questions and must be reported independently.

This directory groups 5 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/evaluation/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`drawdown`](drawdown/doc.go) | Sampled equity depth, exact maximum witness and first recovery; batch-only. | Inspect loss from an observed peak; keep cashflow policy and sampled observation grid explicit. | [Guide](../docs/DRAWDOWN.md) |
| [`sharpe`](sharpe/doc.go) | Excess-return mean relative to dispersion, explicit denominator and conditional annualization; batch-only. | Compare risk-adjusted excess returns with compatible rates and periods. | [Guide](../docs/SHARPE.md) |
| [`sortino`](sortino/doc.go) | Target-relative mean excess over full-count downside RMS, explicit MAR and scaling; batch-only. | Evaluate downside relative to a declared target, not the standard deviation of losing rows only. | [Guide](../docs/SORTINO.md) |
| [`profitfactor`](profitfactor/doc.go) | Exact net closed-cycle PnL aggregation, correctly rounded ratio and explicit undefined reasons; batch-only. | Evaluate gross positive versus gross negative net realized cycles in a common monetary unit. | [Guide](../docs/PROFITFACTOR.md) |
| [`pairedloss`](pairedloss/doc.go) | Matched model/baseline absolute losses, independent coverage, exact Gain, disjoint accumulator merges and PLL1. | Compare the same matured target cohort and keep missing predictions visible. | [Guide](../docs/PAIREDLOSS.md) |

## How these packages compose

```text
 Strategy / portfolio ledger            Issued forecasts + matured actuals
              │                                       │
      ┌───────┼────────┐                         matched target join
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
```
`cusum` and `bootstrap` live in [`timeseries`](../timeseries/README.md) and [`stochastic`](../stochastic/README.md). They can consume appropriately aligned evaluation evidence; the two reports remain independent.

## Contract boundaries

- Choose cashflow/NAV policy, return units and periodicity before computing ratios; undefined denominators are not valid zero scores. Keep annualization assumptions explicit.
- Compare model and baseline on the same admitted target/horizon/unit cohort, including independent masks. Exact Gain is rounded independently of both MAEs and the trace.
- Only merge caller-proven disjoint cohorts. Bind checkpoint and source identity externally. Preserve missing slots for downstream block resampling and frozen sequential calibration.

## Applied workflows

- [Portfolio risk audit](../examples/portfolio_risk_audit.go) — Reconcile sampled equity, matched returns and closed-cycle results under one accounting policy.
- [Forecast quality monitor](../examples/forecast_quality_monitor.go) — Score common matured targets, verify exact folds and monitor sustained loss changes.

From the repository root, `go test ./evaluation/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
