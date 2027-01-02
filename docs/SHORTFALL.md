<!--
File: docs/SHORTFALL.md
Package: github.com/lvlath/go/execution/shortfall
Purpose: exact fixed-quantity implementation shortfall attribution
Contract status: implementation candidate, fixed-quantity-shortfall-v1
Scope: one intention, exact settlement atoms and independent evidence masks
License: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran
-->

# Fixed-quantity implementation shortfall

[Package charter](../execution/shortfall/doc.go) · [API](../execution/shortfall/api.go) · [Executable examples](../execution/shortfall/example_test.go) · [Intent audit](../examples/intent_cost.go)

## Objective and limits

`shortfall.Measure` compares a fixed positive quantity against immediate execution at a certified decision midpoint. It separates adverse execution price, signed fees and terminal opportunity cost of the independently confirmed unfilled quantity. It is not a broker, position ledger, cash reconciliation, causal impact estimate or profitability statistic.

`market/impact` owns filled-only tick differences and per-fill horizon marks; `execution/sweep` models consumption of displayed levels. A modeled Part is not a confirmed Fill. Only `market/impact` is a direct algorithm dependency of shortfall, for its value types and row limit.

## Inputs and units

| Input | Domain |
|---|---|
| `impact.Order` | One instrument and side, positive fixed lots Q, certified decision reference |
| `Fill` | Positive sequence, event and availability clocks, integer tick and positive lots; signed total row fee in atoms |
| `EndNS` | Exclusive execution boundary; inclusive terminal quote availability boundary |
| `CutNS` | Inclusive evidence boundary; may follow EndNS |
| `MaxAgeNS` | Nonnegative event age, strictly below EndNS minus DecisionNS |
| `AtomsPerTickLot` | Positive integer settlement atoms per tick times one lot |
| `Complete` | Independent proof of complete execution enumeration, not of fee knowledge |
| `HasEndQuote` | Presence of a certified terminal quote, independent of residual and fees |

All clocks use one certified nanosecond grid. Quotes must satisfy nonnegative event <= availability <= their own benchmark boundary, event age <= MaxAgeNS, and positive strictly ordered bid/ask. A missing terminal quote has zero payload. Execution events must satisfy DecisionNS <= EventNS < EndNS, EventNS <= AvailableNS <= CutNS. Sequence strictly increases and availability is nondecreasing; events need not be chronological. An execution confirmation after EndNS is legal, but a terminal quote first available after EndNS is not. Equal-time source ordering is the caller's responsibility.

Nil and empty fill slices both describe an empty known cohort, not automatic completeness. FeeKnown=false requires FeeAtoms=0; this is unused payload, not an observed free execution. Rebates are negative. The caller certifies currency conversion, exact scale, fee release time, source identity and deduplication. No float conversion or rounding is performed.

## Mathematics and numeric width

Let s=+1 for Buy and s=-1 for Sell, Q fixed lots, K known lots, A atoms per tick-lot, D decision midpoint, H terminal midpoint. Let R=Q-K only when Complete is true.

$$
D=(B_D+A_D)/2,\qquad H=(B_H+A_H)/2
$$

$$
P=sA\sum_i q_i(p_i-D),\qquad F=\sum_i f_i
$$

$$
O=sAR(H-D),\qquad T=P+F+O
$$

All monetary outputs use exact `*big.Rat` atoms; nil means undefined. Positive is adverse. Compute doubled integers first: `s*A*sum(q*(2*p-D2))`, `2*sum(fee)`, and `s*A*R*(H2-D2)`. Widen before every price sum and multiplication. The absolute tick difference is less than 2^64 in doubled units, admitted total lot weight less than 2^64, and scale less than 2^64, so each signed price or opportunity numerator has magnitude less than 2^192. At most 65,536 int64 fees give a doubled fee magnitude at most 2^80. A conservative total bound is less than 2^194. Exact half atoms are representable without overflow or floating-point drift.

A separate portfolio identity is the ideal marked portfolio less the actual marked portfolio:

$$
T=sAQ(H-D)-\left[sA\sum_i q_i(H-p_i)-\sum_i f_i\right]
$$

This equality applies to complete evidence. It does not identify a missing mark or fee from the other components.

## Readiness and ownership

| Result | Defined when |
|---|---|
| PriceAtoms | Always on success; empty known cohort is exact zero |
| FeeAtoms | MissingFeeLots is zero, including an empty cohort |
| ResidualKnown | Complete is true |
| ResidualLots | ResidualKnown; otherwise zero is unused |
| OpportunityAtoms | ResidualKnown and either residual is zero or HasEndQuote is true |
| TotalAtoms | ResidualKnown and all three costs are nonnil |
| Pending | CutNS < EndNS |
| Incomplete | Not Complete |
| MissingMark | ResidualKnown and positive residual and no end quote |

A complete ledger before EndNS is invalid even if all Q lots have been observed. A full known quantity with Complete=false never publishes residual or total costs. A confirmed zero residual needs no end quote, but a supplied malformed quote is still rejected. An empty complete ledger with an end quote measures the entire missed intention. An empty incomplete ledger does not prove a refusal.

Each published rational is independently owned; mutation of one field cannot change another field or a separate call. A shallow Result copy shares its rational pointers. Inputs are borrowed read-only until return. Concurrent independent calls and read-only result access are safe; concurrent mutation is unsupported. `IsNil` checks pointer identity only.

## Admission and kernel

```text
context -> horizon/grid -> extent -> order -> decision/end quotes
  -> validate each row in delivery order, poll every 128 rows
  -> fold exact doubled integers, poll every 128 rows
  -> publish independently allocated fractions according to masks
  -> final cancellation check -> Result
```

| Error | Condition, in precedence order |
|---|---|
| ErrNilContext / ctx.Err() | Missing context / observed cancellation |
| ErrOptions | Invalid temporal policy or scale, premature completeness |
| ErrResource | More than impact.MaxFills |
| ErrOrder | Invalid side or zero intended lots |
| ErrQuote | Invalid benchmark geometry, clocks, age or presence |
| ErrSequence | Nonpositive/nonincreasing sequence or regressing delivery |
| ErrFill | Out-of-horizon execution, inconsistent clocks, nonpositive price/quantity |
| ErrOverfill | Next lots exceed Q minus admitted lots |
| ErrFee | Nonzero payload for an unknown fee |

The row error wraps its original zero-based index and sentinel. Cancellation preserves the actual context cause. Context is polled at phase boundaries, before each 128-row block in both passes and before publication. Errors return nil; a successful masked result is not an error. Typed-nil context implementations are unsupported. No caller buffer is retained, no sorting or hidden quote search occurs. Time O(n), extra and retained space O(1) relative to ledger length with bounded integer widths. The caller's conversion adapter may require O(n) additional records and its own source joins.

## Executable control cases

For Buy Q=10, D=100, H=104, A=2, fills 4 at 101 and 2 at 103, fees 3 and -1, the costs are 20, 2, 32 and 54 atoms. Sell changes price and opportunity signs, giving -50 total. A complete empty ledger yields 80, not a zero total. D=100.5, Q=1, P=101, A=1 and zero fee give exactly 1/2 even without the terminal quote. Missing the second fee leaves price and opportunity available but FeeAtoms and TotalAtoms nil.

Run the package examples and synthetic scenario:

```sh
go test ./execution/shortfall -run '^Example' -count=1 -v
go run ./examples/intent_cost.go
go run -race ./examples/intent_cost.go
```

The scenario uses a five-level book and a fixed 20-lot buy. It consumes 12 displayed lots in a synthetic alternative, converts the parts to a local experimental ledger, checks filled price against `impact.CostAll` and a hand-valued portfolio, and replays pending and missing-fee cuts. The conversion is not suitable for a production execution journal.

## Integration with fixed-notional applications

For a fixed-quantity exit, Q must be derived from reconciled pre-execution inventory. For a cash-limited entry, the v25 nominal-cost policy is a different objective. Apply this metric only if the adapter fixes Q from an earlier reference and independently enforces that cap. Never reconstruct Q from realized VWAP. Preserve event and delivery clocks, original fee knowledge, the horizon, grid and completeness evidence. Do not post nil as numeric zero or subtract comparative shortfall again from realized P&L. Statement reconciliation, balances, financing and settlement rounding remain external.

On a common positive filled cohort, `PriceAtoms/(A*KnownLots)` equals `impact.Result.CostAll`, in ticks per lot. It is not `CostMatched`, a markout, or an average over intended Q. A synthetic match demonstrates numerical compatibility, not real venue coverage or a statistical estimate of strategy quality.
