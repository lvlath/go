# numeric - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 2 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `matrix` | [doc.go](matrix/doc.go) | [Guide](../docs/MATRICES.md) |
| `stats` | [doc.go](stats/doc.go) | [Guide](../docs/STATS.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
