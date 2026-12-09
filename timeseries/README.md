# timeseries - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 9 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `series` | [doc.go](series/doc.go) | [Guide](../docs/SERIES.md) |
| `acf` | [doc.go](acf/doc.go) | [Guide](../docs/ACF.md) |
| `pacf` | [doc.go](pacf/doc.go) | [Guide](../docs/PACF.md) |
| `paa` | [doc.go](paa/doc.go) | [Guide](../docs/PAA.md) |
| `sax` | [doc.go](sax/doc.go) | [Guide](../docs/SAX.md) |
| `dtw` | [doc.go](dtw/doc.go) | [Guide](../docs/DTW.md) |
| `tfsax` | [doc.go](tfsax/doc.go) | [Guide](../docs/TFSAX.md) |
| `pivots` | [doc.go](pivots/doc.go) | [Guide](../docs/PIVOTS.md) |
| `cusum` | [doc.go](cusum/doc.go) | [Guide](../docs/CUSUM.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
