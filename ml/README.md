# ml - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 4 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `ols` | [doc.go](ols/doc.go) | [Guide](../docs/OLS.md) |
| `ridge` | [doc.go](ridge/doc.go) | [Guide](../docs/RIDGE.md) |
| `pca` | [doc.go](pca/doc.go) | [Guide](../docs/PCA.md) |
| `lstm` | [doc.go](lstm/doc.go) | [Guide](../docs/LSTM.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
