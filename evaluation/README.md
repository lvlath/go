# evaluation - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 5 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `drawdown` | [doc.go](drawdown/doc.go) | [Guide](../docs/DRAWDOWN.md) |
| `sharpe` | [doc.go](sharpe/doc.go) | [Guide](../docs/SHARPE.md) |
| `sortino` | [doc.go](sortino/doc.go) | [Guide](../docs/SORTINO.md) |
| `profitfactor` | [doc.go](profitfactor/doc.go) | [Guide](../docs/PROFITFACTOR.md) |
| `pairedloss` | [doc.go](pairedloss/doc.go) | [Guide](../docs/PAIREDLOSS.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
