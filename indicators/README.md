# indicators - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 10 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `ema` | [doc.go](ema/doc.go) | [Guide](../docs/EMA.md) |
| `rsi` | [doc.go](rsi/doc.go) | [Guide](../docs/RSI.md) |
| `macd` | [doc.go](macd/doc.go) | [Guide](../docs/MACD.md) |
| `atr` | [doc.go](atr/doc.go) | [Guide](../docs/ATR.md) |
| `bbands` | [doc.go](bbands/doc.go) | [Guide](../docs/BBANDS.md) |
| `keltner` | [doc.go](keltner/doc.go) | [Guide](../docs/KELTNER.md) |
| `donchian` | [doc.go](donchian/doc.go) | [Guide](../docs/DONCHIAN.md) |
| `mfi` | [doc.go](mfi/doc.go) | [Guide](../docs/MFI.md) |
| `obv` | [doc.go](obv/doc.go) | [Guide](../docs/OBV.md) |
| `ad` | [doc.go](ad/doc.go) | [Guide](../docs/AD.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
