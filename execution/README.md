<!-- SPDX-License-Identifier: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran -->
# Execution: deterministic feasibility and execution witnesses

This family owns mathematical operations on explicit execution inputs, not an
aggregate API, broker, order router, trading policy or currency configuration.
Import the owning package within the root `github.com/lvlath/go` module.

| Package | Input | Result and use |
|---|---|---|
| [`sweep`](sweep/doc.go) · [Guide](../docs/SWEEP.md) | Immutable admitted `market/orderbook.SnapshotResult` plus explicit side, lots, participation and optional limits | Static visible-depth witness; exact integer nominal, rational VWAP and adverse cost, original-rank parts, remaining quantity and stop. |
| [`shortfall`](shortfall/doc.go) · [Guide](../docs/SHORTFALL.md) | Fixed `impact.Order`, confirmed fills, explicit cut, horizon, grid and evidence | Exact comparative cost with independently owned rational components and explicit completeness. |

`sweep` imports `market/orderbook`; no graph or dense-matrix dependency is
required. Feature depth does not bound execution ranks. Source synchronization,
lot/tick conversion, used-capacity accounting, fees, order lifetime and exchange
confirmation stay with the caller. Alternative evaluations of the same snapshot
are not cumulative fills.

See the [package index](../docs/README.md), [composition maps](../docs/PACKAGE_COMPOSITION.md)
and [executable examples](sweep/example_test.go). The multi-package
[book_execution.go](../examples/book_execution.go) scenario keeps modeled parts separate from engineered confirmations and checks exact impact attribution across three horizons.
