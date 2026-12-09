# stochastic - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 5 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `rng` | [doc.go](rng/doc.go) | [Guide](../docs/RNG.md) |
| `bootstrap` | [doc.go](bootstrap/doc.go) | [Guide](../docs/BOOTSTRAP.md) |
| `montecarlo` | [doc.go](montecarlo/doc.go) | [Guide](../docs/MONTECARLO.md) |
| `gbm` | [doc.go](gbm/doc.go) | [Guide](../docs/GBM.md) |
| `jumpdiffusion` | [doc.go](jumpdiffusion/doc.go) | [Guide](../docs/JUMPDIFFUSION.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
