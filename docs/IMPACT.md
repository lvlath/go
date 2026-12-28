<!--
File: docs/IMPACT.md
Package: github.com/lvlath/go/market/impact
Purpose: exact filled execution attribution
Contract status: implementation candidate
Scope: filled-markout-asof-v1
SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->
# Impact: filled execution attribution

Import `github.com/lvlath/go/market/impact`. The package measures one order, one explicit horizon and one closed knowledge cut, on a common tick and lot grid. It neither selects quotes from a feed nor establishes causal market impact.

## Mathematics

With decision midpoint M0, execution price P, horizon midpoint M, side sign s (+1 buy, -1 sell), Cost = s(P-M0), Move = s(M-M0), Markout = s(M-P). Positive Cost is adverse; positive Markout favors the executing side.

![Attribution identity](https://latex.codecogs.com/svg.image?s%28M_i-M_0%29%3Ds%28P_i-M_0%29%2Bs%28M_i-P_i%29)

$$
\overline C_F=\frac{\sum_{i\in F}q_i c_i}{2\sum_{i\in F}q_i},\qquad
\overline M_J=\overline C_J+\overline K_J.
$$

Here c is the signed double-tick cost, F is the filled population, J the matched population, and q is lots. The three matched averages share the same denominator. Widen before doubling or adding prices. The weighted numerator magnitude is below 2^128 and the denominator can require 65 bits. No rounding is used. Nil means undefined; a defined zero is 0/1.

## Clocks and observation state

```text
reference available <= Decision <= fill event <= confirmation <= Cut
                                  | + H
                                  v
                     quote available <= Due
```

Both reference and horizon quotes require nonnegative EventNS <= AvailableNS <= boundary, event age <= MaxAgeNS and positive strictly uncrossed prices. The reference boundary is DecisionNS; the mark boundary is DueNS, never confirmation or Cut. Horizon > 0, 0 <= MaxAge < Horizon. The adapter proves ordering at equal timestamps and selects the latest eligible witness. Late confirmation is legal; maturity is max(Due, confirmation). Sequence strictly increases and confirmation does not decrease; execution events can arrive out of order.

Pending means Due > Cut, Missing means elapsed without a mark, Matched means elapsed with a valid mark. Pending cannot carry HasMark; any absent mark must be zero. Malformed supplied marks fail, rather than becoming Missing. The caller keeps missing reasons and revision IDs. At fixed cut and revision, modify only the excluded future suffix to check replay invariance.

## Usage

See the five executable stories in `market/impact/example_test.go`. Call `Measure(ctx, order, fills, opts)` with an explicit nonnil ledger. `At(i)` returns independent rationals. The caller owns the returned rows and numbers; concurrent mutation is unsupported. An empty nonnil ledger succeeds with full remaining lots and nil means. Errors return nil results. The zero-value result has no valid row.

## Admission and computation

1. Check context, options, order, decision and reference, then ledger presence and extent.
2. Validate all rows in original index order: sequence, clocks, fill, remaining quantity, due overflow, mark presence, mark clocks and prices. Wrap row failures with index and `%w`.
3. Allocate only after complete validation. Accumulate exact signed weighted integers separately for filled and matched populations; publish reduced rational values. Poll context at phase boundaries and every 128 rows. No partial result escapes.

Time O(n), retained space O(n), bounded scratch O(1). At most 64 bytes per row of structural payload on amd64, plus rational objects, integer words and allocator overhead. This is not an RSS guarantee. MaxFills is 65,536. At copies bounded published values in O(1), or proportional to size if the caller enlarged them.

## Composition and economic limits

Orderbook describes displayed depth; sweep models consumption; neither certifies actual fills. An application may compose asof with impact by sorting separate due queries and restoring original sequence order. Keep source, instrument, grid, revision, unique execution IDs and fees externally. Cumulative order updates cannot reconstruct execution prices and timestamps. Report modeled and confirmed populations separately, keep no-fill attempts and pending lots, and stratify coverage by source, side and spread. Run distinct 1s, 15s and 60s horizons with separately specified ages and independently selected marks. Never reuse a mark from another horizon. Disable reporting on reconciliation failures or insufficient coverage; do not alter orders or balances.

No fees, funding, unfilled opportunity cost, position P&L, causal effects, Kyle lambda, Amihud or Roll. Do not subtract midpoint cost again from P&L based on actual prices.
