# econometrics - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 3 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `hmm` | [doc.go](hmm/doc.go) | [Guide](../docs/HMM.md) |
| `arima` | [doc.go](arima/doc.go) | [Guide](../docs/ARIMA.md) |
| `gjrgarch` | [doc.go](gjrgarch/doc.go) | [Guide](../docs/GJRGARCH.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
