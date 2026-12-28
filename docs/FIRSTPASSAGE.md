<!--
  SPDX-License-Identifier: AGPL-3.0-only
  Copyright (C) 2025-2026 katalvlaran
  File: docs/FIRSTPASSAGE.md
  Package reference: github.com/lvlath/go/evaluation/firstpassage
  Purpose: causal sampled competing-event episode labeling.
  Contract status: implemented API; the selected source revision defines behavior.
  Scope: fixed integer grid, joint predicate validity, uncertainty and proof availability.
  License: lvlath is licensed under AGPL-3.0-only. See ../LICENSE.
-->
# FirstPassage — first confirmed competing event on a sampled grid

[Package charter](../evaluation/firstpassage/doc.go) · [API](../evaluation/firstpassage/api.go) · [Types](../evaluation/firstpassage/types.go) · [Examples](../evaluation/firstpassage/example_test.go) · [Evaluation family](../evaluation/README.md)

## 1. What and when to use it

Use FirstPassage to label **one episode** from a known, unresolved origin to a predetermined inclusive deadline. Examples include recovery versus an alarm in industrial telemetry, deployment recovery versus rollback evidence, or a pair of price barriers in a sampled market replay. The output is a witness and a proof availability coordinate, not an execution, a probability estimate, a trading policy or a safety controller.

The caller defines both predicates, a common time unit, joint completeness, source revision and final-loss policy. A valid observation means **both** predicates can be evaluated from compatible evidence. A bar high and low can establish two hits but cannot establish their intrabar order. A missing quote cannot establish a false event. No interpolation or forward filling occurs in this package.

## 2. Public API and ownership

| Symbol | Contract |
| --- | --- |
| `Evaluate(ctx, observations, window) (Result, error)` | Canonical two-pass episode evaluation. |
| `EvaluateAt(ctx, observations, window, asOf) (Result, error)` | Replace only AsOf in the value-copy window, then call Evaluate; no filtering, sorting or altered precedence. |
| `(*Result).IsNil() bool` | Pointer identity, including a typed-nil receiver; not an outcome/label test. |
| `(*Result).BinaryLabel() (targetWon bool, knownAt int64, valid bool)` | Project the binary event and proof availability under LabelValid; nil or masked results return `(false, 0, false)`. Retain Outcome separately for audit. |

`Window`, `Observation`, `Outcome` and `Result` contain only scalar values. `Result` is returned by value; a non-nil pointer to `Result{}` is not a successful classification. The zero Outcome is reserved. Always check the Evaluate error first. `BinaryLabel` does not validate a fabricated or mutated Result.

No options change the mathematical law. A caller who needs another cutoff supplies another snapshot and calls EvaluateAt. A different risk grid is a different episode configuration, not a hidden mode.

## 3. Mathematical model and availability

All coordinates are signed `int64` values on one declared integer time scale. Let $O$ be Origin, $E$ End, $h$ Step and $A$ AsOf. Require $O<E$, $h>0$, $A\ge O$ and exact divisibility of the mathematical distance $D=E-O$ by $h$.

$$
N=D/h,\qquad t_j=O+jh,\qquad j=1,\ldots,N.
$$

This is mathematical notation, not a recipe for signed multiplication or subtraction in Go. Each supplied row has $O<t_j\le E$, strictly increasing At, and $t_j\le K_j\le A$ where $K_j$ denotes KnownAt. Delivery order can differ from event order. The minimum below is restricted to the uninterrupted jointly valid prefix before any observation obstacle:

![First event](https://latex.codecogs.com/svg.image?j%5E%2A%3D%5Cmin%5C%7Bj%3AT_j%5Clor%20S_j%5C%7D)

$$
j^*=\min\{j:T_j\lor S_j\},\qquad K^*=\max(O,K_1,\ldots,K_{j^*}).
$$

The prefix maximum includes a decisive **present** row, including an explicit loss. Pending contains only the confirmed prefix maximum, or Origin for an empty prefix. AsOf, rather than Pending.KnownAt, identifies the diagnosis snapshot. A valid suffix after a witness does not change it; a malformed suffix still rejects the call.

```text
Event time       100      110      120      130
                 Origin   quiet    Target   Stop / End
                            │        │        │
Delivery time               │        120      130          145      150
                            └───────────────────────────────▲       AsOf
                                               delayed quiet evidence
Outcome: TargetFirst, At=120, KnownAt=145, Confirmed=2
```

The target is visible at 120, but only at 145 can the earlier quiet observation establish that it was first. No training or scoring gate may substitute At for KnownAt. A cutoff of 144 excludes the delayed row in the caller's snapshot; passing it anyway is ErrTime.

## 4. Outcome and witness semantics

| Outcome | LabelValid | TargetWon | Index | At | Confirmed includes witness? |
| --- | --- | --- | --- | --- | --- | --- |
| TargetFirst | true | true | source index | target tick | yes |
| StopFirst | true | false | source index | stop tick | yes |
| Timeout | true | false | last index | End | yes |
| Ambiguous | false | false | source index | both-event tick | yes |
| Censored | false | false | source index | explicit-loss tick | no |
| Pending | false | false | -1 | first absent tick | no row |

The binary target means **target first by the inclusive deadline**. Timeout is a valid negative answer to that question, not a financial loss or a statement about an unobserved event. The question conditioned on at least one event has a different denominator. No priority is assigned when both predicates are true. A sparse or empty input remains Pending even when AsOf is far after End. An explicit final loss is Censored only if it is encountered before a decisive witness and with no prior absent tick.

## 5. Algorithm, admission and arithmetic

```text
Evaluate
  ├─ context interface / current cancellation
  ├─ window and exact grid admission
  ├─ pass 1: ALL supplied rows, ascending original index
  │     ErrGrid → ErrOrder → ErrTime → ErrMask
  ├─ pass 2: expected tick / explicit loss / both / one / inclusive End
  │     update KnownAt before loss; Confirmed only for valid rows
  └─ final context poll → publish one detached Result
```

Every error returns exactly `Result{}`. Row failures wrap the first applicable sentinel with the original row index; use `errors.Is`. Nil interface contexts are rejected before calling their methods; typed-nil implementations with unusable methods are outside the contract. Poll entry, each pass entry, indices 0, 256, … and immediately before publication. Cancellation after the final poll does not revoke the result.

### Full signed integer domain

For signed coordinates, let $U(x)$ be the exact residue modulo $2^{64}$. For negative x, its signed bitwise complement is $-x-1$, a nonnegative representable int64; complement its safely converted unsigned bits to recover $U(x)$. Nonnegative x is converted directly after an explicit sign guard. The negative mapping needs at most one extra normalization iteration; the helper can be inlined. This avoids converting a negative signed operand directly while preserving all its bits.

$$
D=(U(E)-U(O))\bmod 2^{64}.
$$

Signed order establishes that the mathematical difference is in `[1, MaxUint64]`; the unsigned subtraction is exact. The admitted grid caches the origin residue and positive step. Each row first checks the signed range, then exact remainder. From a nonfinal aligned coordinate the remaining distance is a positive multiple of Step, so `at+Step <= End`. End is never advanced, even at MaxInt64.

Time is O(n+1) for n supplied rows, including complete validation. Workspace and output are O(1) regardless of calendar size; the successful path has no calendar or input-sized allocation. Early witnesses shorten only the second pass. The caller owns source preparation and snapshots. Independent calls on stable input are safe; concurrent input mutation is unsupported.

## 6. Runnable usage: delayed maintenance evidence

The following compact program admits one snapshot, preserves a delayed prefix witness and checks the binary mask before use. For full twelve-tick domain scenarios use the package examples below.

```go
package main

import (
    "context"
    "fmt"

    "github.com/lvlath/go/evaluation/firstpassage"
)

func main() {
    w := firstpassage.Window{Origin: 100, End: 130, Step: 10, AsOf: 150}
    rows := []firstpassage.Observation{
        {At: 110, KnownAt: 145, Valid: true},
        {At: 120, KnownAt: 120, Valid: true, Target: true},
        {At: 130, KnownAt: 130, Valid: true, Stop: true},
    }
    r, err := firstpassage.Evaluate(context.Background(), rows, w)
    if err != nil {
        fmt.Println("error:", err)
        return
    }
    won, knownAt, valid := r.BinaryLabel()
    if !valid {
        fmt.Printf("unresolved outcome=%d at=%d\n", r.Outcome, r.At)
        return
    }
    fmt.Printf("target=%t at=%d label-ready=%d confirmed=%d\n", won, r.At, knownAt, r.Confirmed)
}
```

Expected: `target=true at=120 label-ready=145 confirmed=2`.

| Executable example | Dataset and use |
| --- | --- |
| `ExampleEvaluate_equipment` | Twelve spindle cooling readings, temperature and vibration, delayed aggregate, offline maintenance label. |
| `ExampleEvaluate_ambiguity` | Twelve one-minute high/low envelopes, simultaneous hit, separate legacy-priority diagnostic. |
| `ExampleEvaluate_loss` | Twelve planned cold-chain readings, absent packet versus explicit final loss and separate revisions. |
| `ExampleEvaluate_revision` | Twelve deployment aggregates, snapshots at 144/145/220, future-row rejection and unchanged risk grid. |
| `ExampleEvaluate_timeout` | Twelve pressure aggregates, complete timeout, missing tail and target exactly at End. |

The examples use engineered reproducible data, not historical production observations. Their full deterministic `// Output:` blocks are checked by Go. They are standalone example functions with no dependence on the test oracle or shared fixture builder; for Playground, use `package main`, the shown imports and rename the chosen example to `main`.

```sh
go test ./evaluation/firstpassage -run '^ExampleEvaluate_' -v -count=1
```

## 7. Cohort discipline and caller-side composition

For k confirmed positive labels, n known binary labels and u unresolved episodes, with n+u>0, the outer bounds over the scheduled population are

$$
\frac{k}{n+u}\le p\le\frac{k+u}{n+u}.
$$

They are identification bounds, not a statistical confidence interval. Report all six counts, the coverage n/(n+u), and k/n only when n>0. Losses concentrated around high-volatility or overloaded intervals can bias the observed-only rate. Preserve the prior source/label revision and separately count disagreements with a historical stop-priority rule; never rewrite the archived outcomes or infer PnL.

```text
Caller predicates and revision ─► firstpassage.Evaluate
                                      │
                              Result + Outcome audit
                                      │
                        BinaryLabel + checked End+1 (caller)
                                      ▼
                   walkforward.Split ─► Test AND CanScore
                                      │
                  frozen probabilities + original-index mask
                                      ▼
                           forecastscore.ScoreBinary
```

The diagram shows data flow, not imports inside the kernel. On one integer time scale, inclusive End becomes exclusive `HorizonEnd=End+1`; reject End=MaxInt64 at this adapter boundary only. Never substitute Result.At for the predetermined horizon. Map a valid binary projection to LabelReady=true and LabelAt=KnownAt; otherwise use LabelReady=false and LabelAt=0. Preserve original IDs and all masks. During issuance expose only Role and CanIssue; at reconciliation use Test/CanScore and independently frozen model/baseline probabilities. An early hit does not remove purge overlap, and a late label cannot be admitted before its prefix proof matured.

[Sampled event audit](../examples/sampled_event_audit.go) exercises the real three-package APIs. It keeps nine engineered episodes (four positive, two known negative and three unresolved), checks late-label and risk-overlap rejection independently, and expects four paired forecasts with Brier 0.0625 versus 0.25. This is a regression witness, not an empirical performance claim.

## 8. Verification and common pitfalls

- Keep the signed full-range test, nonmonotone availability, all six statuses, per-row priority, bad suffix, cancellation, nil receiver and original-index evidence under regression tests.
- The external dense oracle enumerates all 9,330 words through five ticks in two availability modes and swaps event roles. The independent big.Int oracle covers arbitrary full-range grid admission, including fuzz seeds. No internal-package tests or fixture embedding are needed.
- Test a complete period, an event exactly at End, and a missing final tick separately. Check errors before using fields. Never reinterpret a failed zero Result as Pending or a false TargetWon as a valid negative without its mask.

```sh
gofmt -l evaluation/firstpassage examples/sampled_event_audit.go examples/verify.go
go vet ./evaluation/firstpassage
go test ./evaluation/firstpassage -count=1 -coverprofile=firstpassage.cover
go tool cover -func=firstpassage.cover
go test -race ./evaluation/firstpassage
go test ./evaluation/firstpassage -run '^$' -fuzz '^FuzzEvaluateGrid$' -fuzztime=15s
go test ./evaluation/firstpassage -run '^$' -bench . -benchmem
golangci-lint run ./evaluation/firstpassage
go run ./examples/sampled_event_audit.go
go run ./examples/verify.go -only sampled_event -repeat -race
```

The repository pins Go via go.mod and the linter via CI. UES section 28 requires at least 92% weighted statements for the package and each instrumented production file; a file without statements is N/A. Full repository verification is separate from successful package testing; do not infer a green CI or scenario manifest from a package-only result.
