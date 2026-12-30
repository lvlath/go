# Causal indicators & observation features

**Smoothing, momentum, volatility, range and candle-volume features.**

This family transforms admitted ordered prices or candles into explicitly defined numerical features: smoothed levels, momentum, range/dispersion channels and volume-weighted or cumulative candle measures. The outputs are useful for monitoring, feature construction and descriptive analysis, not implicit trading decisions.

Readiness and timing are part of the computation. Each algorithm has its own price domain, seed, window and missing-input policy; an observed zero, an unready value and an unavailable candle are not interchangeable.

This directory groups 10 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/indicators/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`ema`](ema/doc.go) | Exact affine exponential levels with SMA or First seed and recoverable stream. | Smooth a level using the selected seed convention. | [Guide](../docs/EMA.md) |
| [`rsi`](rsi/doc.go) | Wilder gain/loss oscillator with ordered positive-price input, batch and replay. | Measure relative momentum; period counts changes. | [Guide](../docs/RSI.md) |
| [`divergence`](divergence/doc.go) | Causal unique leftward matching of already confirmed price and feature extrema. | Audit actual delivery, missed confirmations and strict geometric evidence; not an oscillator or forecast. | [Guide](../docs/DIVERGENCE.md) |
| [`macd`](macd/doc.go) | SMA-seeded Appel fast/slow EMAs, line, signal and histogram with separate readiness. | Compare smoothing timescales and their divergence. | [Guide](../docs/MACD.md) |
| [`atr`](atr/doc.go) | True Range and Wilder ATR over admitted signed H/L/C, independent readiness and replay. | Measure range including preceding-close gaps. | [Guide](../docs/ATR.md) |
| [`bbands`](bbands/doc.go) | Current-inclusive SMA/dispersion bands, independently rounded PercentB and Bandwidth; batch-only. | Describe price location and dispersion, with separate ratio readiness. | [Guide](../docs/BBANDS.md) |
| [`keltner`](keltner/doc.go) | Public EMA(close) and Wilder ATR composition, jointly ready fused bands; batch-only. | Use a smoothed center with gap-aware range envelope. | [Guide](../docs/KELTNER.md) |
| [`donchian`](donchian/doc.go) | Observed rolling high/low channels with explicit current-bar inclusion and midpoint. | Compare a current observation against a declared prior or inclusive range. | [Guide](../docs/DONCHIAN.md) |
| [`mfi`](mfi/doc.go) | Rolling typical-price money flow over volume-weighted transitions and compensated sums. | Use candle-level volume and price transitions; not aggressor-side trades. | [Guide](../docs/MFI.md) |
| [`obv`](obv/doc.go) | Compensated cumulative signed volume from successive closes. | Track direction-weighted candle volume. | [Guide](../docs/OBV.md) |
| [`ad`](ad/doc.go) | Compensated Chaikin close-location-weighted current-candle base volume. | Track within-bar close location weighted by volume, not actual classified executions. | [Guide](../docs/AD.md) |

## How these packages compose

```text
                Finalized, admitted observations
                              │
         ┌────────────────────┼─────────────────────┐
         ▼                    ▼                     ▼
       Close                H/L/C                 OHLCV
         │                    │                     │
         ▼                    ▼                     ▼
  ema / rsi / macd      atr / donchian        mfi / obv / ad

  Complete close windows ──► bbands

  ema(close) ═════════╗
                      ╠══► keltner (joint readiness)
  atr(H/L/C) ═════════╝
```
Keltner composes only EMA and ATR here; the other packages are independent routes. Use [`market`](../market/README.md) when anchors, session membership, classified executions or discrete structural events are the primary question.

## Contract boundaries

`divergence` consumes `pivots.Event` with actual availability on the original grid. The caller supplies independently confirmed extrema, seals equal-delivery groups and splits real gaps. It does not compute RSI or MACD, infer missing rows or authorize decisions.

- Preserve chronology and finalized-bar availability, seed convention, original index and valid/ready masks. For a missing observation, use the documented admission/restart policy rather than silently joining separated runs.
- A previous-only Donchian range and current-inclusive range answer different questions. Intersect readiness for composite features and keep undefined ratios distinct from valid zero.
- Where continuation exists, persist the owning snapshot and source cursor; batch-only kernels do not acquire a streaming API by composition. Candle-volume proxies are not order flow.

## Applied workflows

- [Causal channel monitor](../examples/causal_channel_monitor.go) — Join smoothing, volatility and prior-range features with compatible readiness.
- [Volume feature replay](../examples/volume_feature_replay.go) — Compare independent MFI/OBV/A-D candle features and continuation behavior.
- [Confirmed extrema](../examples/confirmed_extrema.go) — Wilder RSI, two masked pivot ledgers, independent complete-window checks, first-ready boundary and delayed-feature replay.

From the repository root, `go test ./indicators/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
