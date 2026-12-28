<!--
File: FIRSTPASSAGE.md
Package: github.com/lvlath/go/evaluation/firstpassage
Purpose: causal competing-event episode labeling
Contract status: implemented candidate; integration verification pending
Scope: sampled grids, evidence availability, uncertainty
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->
# First passage on a sampled grid

`Evaluate(ctx, observations, window)` returns one detached `Result`. The caller
establishes both event predicates and their joint validity; the library does not
infer intrabar ordering, executions, money, or missing quotes.

## Time and availability

```
Origin  100    110    120    130 End      145    150 AsOf
               quiet  target stop         |
               +--------------------------+ late availability
```

![First event](https://latex.codecogs.com/svg.image?j%5E%2A%3D%5Cmin%5C%7Bj%3AT_j%5Clor%20S_j%5C%7D)

$$
j^*=\min\{j:T_j\lor S_j\},\qquad K^*=\max(Origin,K_1,\ldots,K_{j^*}).
$$

The minimum is restricted to the contiguous valid prefix. The target at 120
cannot be established as first until 145 if the quiet tick at 110 arrives then.
A future supplied row is a structural error, not a gap.

| Outcome | LabelValid | TargetWon | Confirmed includes witness? |
|---|---|---|---|
| TargetFirst | true | true | yes |
| StopFirst | true | false | yes |
| Timeout | true | false | yes |
| Ambiguous | false | false | yes |
| Censored | false | false | no |
| Pending | false | false | no row |

Pending uses index -1 and the first absent tick; KnownAt describes only the
confirmed prefix (Origin if empty). Censored includes availability of the
explicit final loss in KnownAt, but not in Confirmed. Timeout requires complete
observation through inclusive End. Never read TargetWon without LabelValid.

## Algorithm and limits

Validate context, window, and every row in source order. Row errors are Grid,
Order, Time, Mask in that precedence and wrap the index. Scan the admitted
prefix, checking gap, loss, both events, exclusive events, then End. Poll context
at entry to each pass, every 256 rows and immediately before publication. Any
error returns Result{}. No sorting or input mutation. Typed nil contexts with
unusable methods are outside the contract.

Unsigned subtraction after signed ordering represents the full distance up to
2^64-1. From a nonfinal aligned coordinate the remaining distance is a positive
multiple of Step, hence the next addition cannot exceed End. Never compute
End+Step. Time O(n+1), additional space O(1); no calendar allocation. Independent
calls on stable inputs are safe. No result references input memory.

## Cohort and temporal composition

For k wins, n known binary outcomes and u unknowns, n+u>0, report the bounds

$$
\frac{k}{n+u}\le p\le\frac{k+u}{n+u}.
$$

These are identification bounds, not confidence intervals. Report all six counts.
The historical stop-priority rule described in the application specification is
not used here; keep its archived labels separately. Timeout is not a money loss.

Use End+1 as the exclusive walkforward endpoint on the same integer scale,
rejecting MaxInt64. Do not shorten the risk interval to an early event. LabelAt
is KnownAt only for ready labels, otherwise zero. Score frozen forecasts using
both LabelValid and held-out CanScore, preserving original indices.

See `evaluation/firstpassage/example_test.go` for five executable examples.
`examples/sampled_event_audit.go` is the candidate three-package composition.

## Verification

Run gofmt, go vet, go test, go test -race, the repository-pinned linter,
coverage profile and the explicit scenario runner. UES requires at least 92%
statement coverage per package and every instrumented production file. A file
without executable statements is N/A. The candidate was tested in an isolated
Go 1.23.2 module; full repository and Go 1.23.4 checks remain pending.
