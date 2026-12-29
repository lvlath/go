<!-- docs/COMPETINGRISK.md | github.com/lvlath/go/evaluation/competingrisk | Aalen-Johansen estimation | proposed implementation | two absorbing causes | SPDX-License-Identifier: AGPL-3.0-only | Copyright (C) 2025-2026 katalvlaran -->
# Competing risks

`Estimate(ctx, rows, maxRows)` accepts one subject per episode, starting at zero on a common discrete grid. `CurveResult.At(t)` returns a right-continuous point only within observed support. Counts describe the returned point's time. Before the first point, the initial state is returned. Negative times, nil or empty curves, and times after the last point are unavailable.

## Mathematics

$$
F_j(t)=F_j(t^-)+S(t^-)d_j/Y,\qquad S(t)=S(t^-)(Y-d_1-d_2)/Y.
$$

![CIF increment](https://latex.codecogs.com/svg.image?%5CDelta%20F_j%3DS%28t%5E-%29d_j%2FY)

Both causes use the same pre-event survival. Censors at the same tick remain in Y until after the transition. The sum of the three state probabilities is one, not including censoring as a state. Neumaier compensation is independent for each CIF; the residual tolerance is 32(m+1) times 2^-52 for m processed groups. No renormalization occurs.

For (1,First),(1,Censor),(2,Second),(3,First),(4,Censor), final S=4/15, F1=7/15, F2=4/15. Raw observed frequency is 2/5; treating Second as censoring gives 1-KM=3/5. Y becomes zero while S remains positive because the last subject is censored, not absorbed.

## Pipeline

```text
validate -> copy -> sort -> count unique times -> group -> update -> publish
```

Time O(n log n); space O(n+m); At O(log m). The conservative combined payload bound is 80 bytes per row, excluding allocator overhead. The row ceiling is 10 million; physical allocation success is not guaranteed. Context polling is bounded by 256 rows except during standard sorting. Every error returns nil; use errors.Is. Input must remain unchanged during calls; output is detached and must remain ordered for queries.

## Application boundaries

Keep the full preregistered cohort, one episode per entry, not one per partial exit. Separate position-origin and decision-origin clocks. Candle labels from train.go:label and quote cycles from book_v23.py:cycle are distinct source versions; candle touches cannot establish within-second quote order. Apply the common calendar maturity deadline before selecting events. TargetFirst and StopFirst map to First and Second; Timeout maps to Censor at H but is a known negative binary target label. Explicit observation loss maps to the last confirmed prefix, never the next recovered quote. Pending is reported separately. Ambiguous needs two sensitivity scenarios assigning all ambiguous events to opposite causes. Fixed-cohort raw bounds divide confirmed wins and all possible wins (including missing outcomes) by the same original denominator; these are not confidence intervals.

Conditional independent censoring within comparison groups is necessary for population interpretation. Report regime, observation coverage, gap length, risk set and censor proportion. Turbulence may cause both outages and stops. Hold deployment if sensitivity scenarios change ranking; do not alter capital or close financial positions because an observation is censored. No individual forecast, confidence interval, weighting, delayed entry or interval censoring is supplied.

See the five executable examples in `example_test.go` and the independent rational matrix oracle in `test_helpers_test.go`.
