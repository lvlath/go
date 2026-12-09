# market - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 7 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `vwap` | [doc.go](vwap/doc.go) | [Guide](../docs/VWAP.md) |
| `cvd` | [doc.go](cvd/doc.go) | [Guide](../docs/CVD.md) |
| `volumeprofile` | [doc.go](volumeprofile/doc.go) | [Guide](../docs/VOLUMEPROFILE.md) |
| `sessionlevels` | [doc.go](sessionlevels/doc.go) | [Guide](../docs/SESSIONLEVELS.md) |
| `candleshape` | [doc.go](candleshape/doc.go) | [Guide](../docs/CANDLESHAPE.md) |
| `fvg` | [doc.go](fvg/doc.go) | [Guide](../docs/FVG.md) |
| `doubleturn` | [doc.go](doubleturn/doc.go) | [Guide](../docs/DOUBLETURN.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
