# Time-series analysis & temporal representations

**Ordered data, dependence, compression, alignment and causal events.**

This family turns ordered observations into usable time-series evidence. It separates clock and index admission, causal transforms, fixed-window dependence estimates, compact representations, alignment and confirmation of events. It is applicable to telemetry, physical measurements, demand, prices and other ordered signals.

A timestamp grid, a representation and a distance are different contracts. Choose whether the task is to preserve a causal observation, estimate serial dependence, retrieve a similar window or detect a confirmed change. The caller owns sampling units, gap policy, alignment of features and actual availability.

This directory groups 11 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/timeseries/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`series`](series/doc.go) | Integer-nanosecond grid checks, length-preserving lag/difference/return transforms and complete index windows. | Validate time and retain masks before consuming ordered observations. | [Guide](../docs/SERIES.md) |
| [`asof`](asof/doc.go) | Causal bitemporal alignment, revision precedence and exact event age. | Determine which original evidence was known; keep Missing, Invalid and Stale separate. | [Guide](../docs/ASOF.md) |
| [`clockbounds`](clockbounds/doc.go) | Exact conservative clock-offset envelopes from two-way probes, with causal cutoff and original witnesses. | Diagnose uncertain remote timestamps, reject late evidence, and separate epoch changes. | [Guide](../docs/CLOCKBOUNDS.md) |
| [`acf`](acf/doc.go) | Direct fixed-window sample autocorrelation with explicit denominator and pair counts. | Measure serial dependence at selected lags. | [Guide](../docs/ACF.md) |
| [`pacf`](pacf/doc.go) | Common-n Durbin-Levinson partial autocorrelation and prediction-error variance. | Inspect conditional lag contributions; not an automatic ARIMA order selector. | [Guide](../docs/PACF.md) |
| [`paa`](paa/doc.go) | Fractional equal-duration aggregation with exact segment geometry. | Compress a uniformly sampled window without dropping remainder contributions. | [Guide](../docs/PAA.md) |
| [`sax`](sax/doc.go) | Immutable symbolic encoding over PAA; encoding identity and compatible Euclidean MINDIST. | Use compact representations or candidate ranking under a matching policy. | [Guide](../docs/SAX.md) |
| [`dtw`](dtw/doc.go) | Scalar, multivariate and cost-matrix alignment; bounded outcomes and exact fixed-length squared-scalar top-K search. | Compare time-warped patterns under the declared cost and memory/window policy. | [Guide](../docs/DTW.md) |
| [`tfsax`](tfsax/doc.go) | Research audit of classical SAX retrieval against exact DTW truth. | Evaluate retrieval hypotheses; no production TFSAX encoder or certified symbolic pruning. | [Guide](../docs/TFSAX.md) |
| [`pivots`](pivots/doc.go) | Strict local extrema with original Index, confirmation KnownAt and replayable streams. | Publish confirmed extrema without backdating them. | [Guide](../docs/PIVOTS.md) |
| [`cusum`](cusum/doc.go) | Two-sided sequential mean-shift monitoring with frozen baseline, threshold resets, gaps and atomic continuation. | Detect threshold events in a scalar observation or matured-loss series. | [Guide](../docs/CUSUM.md) |

## How these packages compose

```text
        Two-way probes ──► clockbounds ──► caller interval/provenance gate
        Agreed local event coordinates and actual availability
        Revisioned deliveries ──► asof ──► caller readiness mask

                  Ordered observations
                           │
                     series / validity
                           │
     ┌─────────────────────┼─────────────────────┐
     ▼                     ▼                     ▼
  acf / pacf          complete windows      pivots / cusum
     │                  │          │             │
     ▼                  ▼          ▼             ▼
 caller order         paa ══► sax  dtw      confirmed events
   review                     │     │
     │                        ▼     ▼
     ▼                  SAX ranking  exact truth
   arima*                     │     │
                              └──┬──┘
                                 ▼
                             tfsax audit
```
`arima*` is in [`econometrics`](../econometrics/README.md). DTW also works without SAX; PAA is reused inside SAX. The research branch compares retrieval evidence rather than promising a new encoder.

## Contract boundaries

- Preserve original slots and validity; do not collapse gaps or silently interpolate. Complete-window methods need their documented input policy.
- Keep event time distinct from availability. An invalid winning revision must block prior versions. Use Join for batches, JoinAt for one cutoff, JoinExact for zero age; explicit resource caps apply to all.
- Do not substitute a Euclidean SAX MINDIST for a certified DTW lower bound. A heuristic shortlist is not exact global top-K; see [DTW search](../docs/DTW_SEARCH.md).
- An extremum's Index precedes its KnownAt; a CUSUM crossing is not the historical onset of a shift. Preserve actual availability and use an earlier frozen calibration.

## Applied workflows

- [Telemetry pattern retrieval](../examples/telemetry_pattern_retrieval.go) - Compare representations, exact alignment and research shortlist evidence.
- [Alignment workflows](../examples/dtw_alignment_workflows.go) - Inspect cost and paths on multiple time-warped signals.
- [Forecast quality monitor](../examples/forecast_quality_monitor.go) - Monitor matured loss with frozen calibration and original gaps.
- [Decision-clock audit](../examples/decision_clock.go) - Align delayed feeds, retain gaps and inspect maturity.
- [Clock evidence replay](../examples/clock_evidence.go) - Conservative clock bounds, two displayed books, causal feature masks and common matured Brier scores.

From the repository root, `go test ./timeseries/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
