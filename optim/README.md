<!--
File: optim/README.md
Package: github.com/lvlath/go/optim/lbfgs
Purpose: navigation, solver selection and composition boundaries for continuous numerical optimization.
Contract status: navigation for implemented source; not an aggregate Go API.
Scope: smooth unconstrained numerical minimization.
License: SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2025-2026 katalvlaran
-->

# Continuous numerical optimization

This family owns numerical search over continuous parameters. Import the owning algorithm, not `optim` as a Go package. The caller supplies fixed data, value, analytic gradient, physical units, preprocessing and validation policy.

| Package | Public entry point | Result / contract |
| --- | --- | --- |
| [`lbfgs`](lbfgs/doc.go) | `lbfgs.Minimize(ctx, start, fn, plan)` | Detached point and gradient on computed stationarity; limited-memory history, oriented strong Wolfe, explicit budgets and nil result on failure |

Choose [OLS](../docs/OLS.md) or [Ridge](../docs/RIDGE.md) for matching specialized linear-regression objectives, and [matrix](../docs/MATRICES.md) for structured linear algebra. No automatic solver replacement or hidden default Plan. Box constraints, nonsmooth objectives, numerical gradients and stochastic batches are not supported by LBFGS.

- [Mathematical guide](../docs/LBFGS.md), [tutorial](../docs/TUTORIAL.md#lbfgs-foundations), [FAQ](../docs/FAQ_%26_TIPS.md#lbfgs-faq).
- [Executable examples](lbfgs/example_test.go): sensor calibration, regularization, parameter scaling, stationary admission, incomplete gradient, maintenance triage and nonlinear thermal relaxation.
- [Origin-constrained regression comparison](../examples/optimizer_regression.go): real matrix and ridge APIs, independent normal-equation witness. This is caller-side composition, not an import relation inside the optimizer.

```sh
go test ./optim/lbfgs -run '^Example' -count=1
go test -race ./optim/lbfgs
go run ./examples/verify.go -only optimizer_regression -repeat -race
```

Use the [package charter](lbfgs/doc.go) and [UES](../docs/lvlath_UES.md) for the exact numeric, resource, cancellation and ownership contracts. Successful stationarity is not model validation or proof of global optimality.
