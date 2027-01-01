<!-- SPDX-License-Identifier: AGPL-3.0-only; Copyright (C) 2025-2026 katalvlaran -->
# Package composition

73 algorithm packages, eleven physical families, one module. This is the canonical composition reference; README and Tutorial reproduce its compact maps. It describes public contracts from the supplied documentation and the reviewed `f2cbe78` source baseline, not a newly verified whole-repository import graph. The box-drawing palette follows [ascii_draw_helper.md](ascii_draw_helper.md).

**How to read the maps.** `──►` denotes caller-owned artifact flow or an optional input; `══►` denotes selected implementation reuse (provider to consumer), not an assertion that the caller passes an intermediate result. A box containing alternatives does not require every algorithm. Family directories are discovery namespaces, not dependency layers. Preserve units, identity, masks, revision, ownership and actual availability at each adapter. The owning charter controls errors and guarantees.

## Evidence lifecycle

```text
                    ╔═══════════════════════════════╗
                    ║  Objective, source cut, units ║
                    ╚═══════════════╤═══════════════╝
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
┌────────────────────┐   ┌──────────────────────┐   ┌────────────────────┐
│   core / matrix    │   │    asof / series     │   │        rng         │
│  topology / cost   │   │    original slots    │   │ explicit model law │
└─────────┬──────────┘   └──────────┬───────────┘   └─────────┬──────────┘
          ▼                         ▼                         ▼
   graph witnesses           issued evidence          scenario samples

   issued evidence ──► walkforward ──► frozen forecasts
           │                                  │
           │                        ┌─────────┴──────────┐
           │                        ▼                    ▼
           │                later mature target    external policy
           │                paired score (7)      execution (5)
           ▼
   scheduled episode + later evidence
           │
           ▼
   firstpassage ──► label / censor adapter ──► competingrisk

   Scenario samples ──► declared loss adapter ──► sample risk (7)
   Confirmed accounting ─────────────────────────► ledger risk (7)
```

Forecast evaluation and external decisions are parallel consumers of issued evidence. An outcome score arrives later; it cannot authorize its own historical forecast. Population incidence, simulated losses, measured cost and settled capital are different targets. See maps 2–7 for the adapters.

## 1. Graph + Numeric: topology and optimization

```text
                   builder fixtures / gridgraph lattice
                                     │
                                     ▼
                   ╔═══════════════════════════════════╗
                   ║             core.Graph            ║
                   ║  capabilities + original edge IDs ║
                   ╚═════════════════╤═════════════════╝
                                     │
     ┌───────────────┬───────────────┼────────────────┬───────────────┐
     ▼               ▼               ▼                ▼               ▼
┌──────────┐   ┌───────────┐   ┌────────────┐   ┌───────────┐   ┌───────────┐
│   bfs    │   │    dfs    │   │  dijkstra  │   │    flow   │   │    mst    │
│   hops   │   │ structure │   │    cost    │   │  capacity │   │  spanning │
└────┬─────┘   └─────┬─────┘   └─────┬──────┘   └─────┬─────┘   └─────┬─────┘
     ▼               ▼               ▼                ▼               ▼
  layers         cycle/DAG       cost path           cut           MST/MSF

   dijkstra ══► mst: KMB shortest paths (internal)
   core.Graph + terminal IDs ──► mst.SteinerTree ──► SteinerWalk

   core.Graph ──► matrix ◄── independent dense data
                    ├──► algebra / factors
                    ├──► feature matrix ──► stats (optional fit)
                    └──► admitted cost matrix
                                 ├──► match (original pair IDs)
                                 └──► tsp (tour / cost)
   match ══► tsp: Christofides matching stage
```

BFS uses `core.UnweightedView` for an explicit hop projection; DFS does not consume BFS output. Flow capacities are not Dijkstra costs. KMB calls Dijkstra internally; a SteinerWalk covers an installed tree, not every vertex exactly once. TSP uses a compatible cost matrix; only the Christofides branch needs matching. Keep zero/absence, parallel-edge policy, orientation, directed-loop incidence and closure provenance explicit. Independent scalar `stats` needs no graph.

## 2. Time series: observations to representation and retrieval

```text
   revisioned observations + decision clock
                       │
                       ▼
             asof: index / status / age
                       │
                       ▼
                   ╔═══════════════════════════════╗
                   ║ series: grid + original masks ║
                   ╚═══════════════╤═══════════════╝
                                   │
          ┌────────────────────────┼─────────────────────────┐
          ▼                        ▼                         ▼
┌───────────────────┐   ┌──────────────────────┐   ┌────────────────────┐
│    fixed window   │   │   complete windows   │   │   masked scalar    │
│     acf / pacf    │   │   paa / sax / dtw    │   │   pivots / cusum   │
└─────────┬─────────┘   └──────────┬───────────┘   └─────────┬──────────┘
          ▼                        ▼                         ▼
   lag diagnostics          representation             event ledger

   Two-way probes ──► clockbounds ──► caller interval/provenance gate
   Agreed local coordinates + actual availability ──► asof
   Already aligned samples ──► series (ASOF is optional)
   acf / pacf ──► caller order review ──► arima
   paa ══► sax (internal fractional aggregation)
   sax ══╗
         ╠══► tfsax: research ranking versus exact alignment
   dtw ══╝
   matrix features / local costs ──► dtw
   fixed dictionary + occupancy counts ──► information (6)
```

ClockBounds accepts only the available prefix of one clock pair/epoch. A conditional envelope is not an exact converted event timestamp; the caller must bound additional drift and check full freshness/receipt containment and actual availability. ASOF and ClockBounds do not import each other. [Clock evidence replay](../examples/clock_evidence.go) composes receipt witnesses, displayed-book features and common forecast scores without changing execution admission.

ASOF chooses original indices by event/revision among available deliveries, not by nearest future timestamp. Invalid winners remain invalid; age and absence are explicit. Series preserves slots; adapt complete contiguous runs instead of compressing gaps. ACF/PACF describe fixed windows, not live causal filters. SAX internally aggregates with PAA; Euclidean MINDIST is not a general DTW bound. TFSAX is a retrieval research gate, not a production encoder or exact shortlist guarantee.

## 3. Numeric + Machine Learning

```text
   asof / series + target identity ──► walkforward: mature train
                    │
                    ▼
   matrix / row-major inputs + optional stats fitted on train
                    │
                    ▼
                    ╔═════════════════════════════════╗
                    ║  Frozen or declared coordinates ║
                    ╚════════════════╤════════════════╝
                                     │
       ┌────────────────────┬────────┴───────────┬──────────────────┐
       ▼                    ▼                    ▼                  ▼
┌──────────────┐   ┌─────────────────┐   ┌───────────────┐   ┌──────────────┐
│ ols / ridge  │   │ logistic / gbdt │   │      pca      │   │     lstm     │
│  regression  │   │    binary fit   │   │  unsupervised │   │ frozen IFGO  │
└──────┬───────┘   └────────┬────────┘   └───────┬───────┘   └──────┬───────┘
       ▼                    ▼                    ▼                  ▼
  base bounds         probabilities           factors             state

   Frozen predictions + separate mature calibration
             ├──► conformal ──► closed regression intervals
             └──► isotonic  ──► calibrated binary probabilities
   New eligible decisions ──► frozen inference ──► later scoring (7)

   fixed loss + analytic gradient ──► lbfgs
   lbfgs ══► logistic optimizer stage
   matrix ══► ols / ridge solve stages
```

Fit transformations, coefficients, trees and any tuning on eligible training data; a PCA basis is fitted without a supervised target, and LSTM imports a frozen IFGO model rather than training it. Matrix-backed regression, row-major binary fits and model-specific recurrent tensors have different admission. Logistic uses L-BFGS; GBDT is not its wrapper. Compare optimizers only on one objective. Isotonic calibrates binary scores on separate mature labels; Conformal expands frozen regression bounds using an exact rank (possibly unavailable). Exchangeability is an assumption, not a consequence of chronology. No test-label refit.

## 4. Stochastic + Econometrics

```text
                    ╔═════════════════════════════════════╗
                    ║  Finalized history + declared model ║
                    ╚══════════════════╤══════════════════╝
                                       │
       ┌────────────────┬──────────────┴┬───────────────┬───────────────┐
       ▼                ▼               ▼               ▼               ▼
┌──────────────┐   ┌──────────┐   ┌────────────┐   ┌──────────┐   ┌────────────┐
│     hmm      │   │  arima   │   │  gjrgarch  │   │    rv    │   │   kalman   │
│ hidden state │   │   mean   │   │  variance  │   │ RV / BPV │   │   state    │
└──────┬───────┘   └────┬─────┘   └─────┬──────┘   └────┬─────┘   └─────┬──────┘
       ▼                ▼               ▼               ▼               ▼
    filter           levels         next step       observed       prior/post

   Forecasts ──► same-horizon mature targets (no RV/forecast confusion)
   Explicit parameters + rng logical streams
                         ├──► gbm ────────────┐
                         └──► jumpdiffusion ──┤
                                             ▼
                                        montecarlo
                                        ordered samples
   contiguous admitted blocks ──► bootstrap ──► index rows
   rng ══► bootstrap / montecarlo / gbm / jumpdiffusion
   gbm ══► jumpdiffusion: zero-intensity path
```

HMM filtering, ARIMA conditional mean, GJR-GARCH conditional variance, observed RV/BPV and Kalman linear state are different mathematical objects. Do not compare an eight-slot realized sum to one-slot forecast variance. Kalman uses the prior for a current measurement forecast; posterior is available after update. Missing observations preserve scheduled indices and require explicit reset/mask policy. GBM/Merton paths are conditional on parameters, not calibrated forecasts; path IDs and ordered reduction preserve replay. Bootstrap returns index rows, not a statistic or confidence interval.

## 5. Indicators + Market: measured levels and execution evidence

```text
                           ╔═════════════════════════════════╗
                           ║  Finalized market observations  ║
                           ║  asof / series, units and masks ║
                           ╚════════════════╤════════════════╝
                                            │
        ┌─────────────────┬───────────────┬─┴───────────────┬───────────────────┐
        ▼                 ▼               ▼                 ▼                   ▼
┌───────────────┐   ┌───────────┐   ┌───────────┐   ┌───────────────┐   ┌───────────────┐
│     close     │   │    OHLC   │   │   OHLCV   │   │     trades    │   │    sessions   │
│   ema / rsi   │   │    atr    │   │ mfi / obv │   │   cvd / vwap  │   │ sessionlevels │
│ macd / bbands │   │  donchian │   │     ad    │   │ volumeprofile │   │  prior H/L/C  │
└───────────────┘   └───────────┘   └───────────┘   └───────────────┘   └───────────────┘

   ema ══╗
         ╠══► keltner (joint readiness)
   atr ══╝
   Per-feature masks ──► feature / reference ledger ──► map 6

   displayed L1/L2 ──► orderbook ──► exact depth metrics
                           ╚══════► sweep + explicit Request
                                      └──► modeled parts / stop

   confirmed fills + decision quote ──┐
   horizon quote history ──► asof ────┴──► impact
                                            └──► cost / move / markout
                                                 status lots
   settled external accounting ───────────► ledger risk (7)
```

EMA/ATR compose inside Keltner; MACD has its own seed/recurrence. Donchian prior ranges, current bands and previous completed-session levels have different readiness. OHLCV does not reconstruct classified trades or a displayed book. OrderBook stores admitted full depth; feature depth does not cap Sweep. Sweep is a static feasibility calculation, not a fill. Match Impact marks at each due time with a fixed source cut; retain pending/missing/matched lots separately. Executed quantity, markout, fees and settled cash remain distinct.

## 6. Structural events + sequential change monitoring

```text
                         ╔═════════════════════════════════╗
                         ║ Original slots + actual release ║
                         ╚════════════════╤════════════════╝
                                          │
          ┌──────────────────────┬────────┴────────────┬───────────────────┐
          ▼                      ▼                     ▼                   ▼
┌───────────────────┐   ┌─────────────────┐   ┌─────────────────┐   ┌──────────────┐
│    closed OHLC    │   │ price & feature │   │ scalar evidence │   │  fixed bins  │
│ candleshape / fvg │   │      pivots     │   │      cusum      │   │ information  │
└─────────┬─────────┘   └────────┬────────┘   └────────┬────────┘   └──────┬───────┘
          ▼                      ▼                     ▼                   ▼
     shape / gap           Index/KnownAt             alarm              JS bins

   price pivots + feature pivots + delivery ──► divergence
                                                pairs / misses
   pivots ══► divergence (public extrema types)
   pivots ══► doubleturn (own close stream, later BreakAt)
   Complete event groups ──► actual availability ledger
                           ├──► eligible features / forecasts
                           └──► complete DTW windows (2)
   Matured errors ──► CUSUM; common counts ──► Information
```

Pivots uses Index and mathematical KnownAt; actual availability is caller-owned. Divergence consumes price/feature pivot ledgers through an explicit adapter and never reuses a feature. Its direct algorithm import is Pivots. DoubleTurn independently uses its nested pivot stream and emits at a later strict BreakAt. FVG is confirmed by the third bar. CandleShape is present/defined morphology, not a detector. CUSUM alarms refer to a frozen scalar baseline and reset at gaps; Information compares counts in a fixed dictionary. Geometry, alarm, distribution shift and predictive evidence are not interchangeable.

## 7. Evaluation: realized outcomes and forecast quality

```text
   firstpassage: sampled episodes          walkforward: Issue
                 │                                   │
          ┌──────┴───────┐                           ▼
          ▼              ▼                     frozen forecasts
   label + KnownAt   normalized subjects             │
          │          + inclusive censor              │
          │              └──► competingrisk          │
          │                   survival / two CIFs    │
          └────────► target reconciliation ◄─────────┘
                             │
                             ▼
                    walkforward: CanScore
                             │
                ┌────────────┴────────────┐
                ▼                         ▼
            pairedloss              forecastscore
            MAE / Gain              Brier / ECE
                │                         │
                ├──► PLL1 / disjoint merge│
                └──────┬──────────────────┘
                       ▼
        original masks / loss diagnostics ──► cusum / bootstrap

                     ╔═════════════════════════════════╗
                     ║  Separate reconciled accounting ║
                     ╚════════════════╤════════════════╝
                                      │
       ┌────────────────────┬─────────┴───────────┬───────────────────┐
       ▼                    ▼                     ▼                   ▼
┌─────────────┐   ┌───────────────────┐   ┌────────────────┐   ┌──────────────┐
│    equity   │   │  matched returns  │   │ closed cycles  │   │ signed losses │
│   drawdown  │   │  sharpe / sortino │   │  profitfactor  │   │   tailrisk   │
└──────┬──────┘   └─────────┬─────────┘   └───────┬────────┘   └──────┬───────┘
       ▼                    ▼                     ▼                   ▼
     depth             risk ratios            net ratio           VaR / ES
```

Keep the predetermined risk endpoint and label maturity within the original period cutoff; an early event cannot shorten risk. Only valid FirstPassage labels enter binary scoring; Pending, Ambiguous and Censored remain distinct. CompetingRisk uses inclusive last-confirmed censor time and common pre-event survival; a CIF is not a subject forecast. Candidate and baseline losses share exactly the same admitted target cohort. PairedLoss summary/trace have different range obligations; merge only disjoint identities, restore PLL1 only for continuation. ForecastScore has no PLL1 or RowDelta; its Brier/ECE are independent. Preserve gaps and folds when resampling. Marked equity, return ratios, net cycles and signed integer loss tails use distinct units/denominators. ES includes fractional boundary mass, not just strict exceedances.

<a id="caller-owned-smooth-objective-and-numerical-search"></a>

**Smooth optimization:** choose a fixed differentiable objective, complete analytic gradient, explicit budgets and original parameter units. Check stationarity independently; it is not a global optimum certificate. See [LBFGS](LBFGS.md), [optimizer comparison](../examples/optimizer_model_comparison.go) and [original 12×3 oracle](../examples/optimizer_regression.go).

**Execution composition:** [OrderBook](ORDERBOOK.md) owns snapshot/depth evidence; [Sweep](SWEEP.md) owns feasibility and exact parts; [Impact](IMPACT.md) owns confirmed attribution. Read [book audit](../examples/book_execution.go) and the [integrated candidate](../examples/liquidity_execution_audit.go). Use Due rather than Cut for each mark query; keep full depth independently of K. No simulated part becomes a fill.

## Actual implementation versus application composition

Selected implementation reuse (consumer → provider); this is not the complete import DAG.

| Consumer | Provider | Scope |
| --- | --- | --- |
| `mst` | `dijkstra` | KMB terminal shortest paths. |
| `tsp` | `match` | Christofides, not every tour solver. |
| `sax` | `paa` | Internal fractional aggregation. |
| `tfsax` | `sax`, `dtw` | Research ranking and truth. |
| `ols`, `ridge` | `matrix` | Pivoted QR / augmented solve. |
| `logistic` | `lbfgs` | Fixed analytic binary objective. |
| `keltner` | `ema`, `atr` | Jointly ready bands. |
| `doubleturn`, `divergence` | `pivots` | Own stream / public extrema types respectively. |
| `montecarlo`, `bootstrap` | `rng` | Logical random streams. |
| `jumpdiffusion` | `gbm`, `rng` | Shared path law; zero intensity delegates to GBM. |
| `sweep` | `orderbook` | Full admitted immutable snapshot. |

Inspect source imports on the selected checkout for the full DAG. ASOF, WalkForward, FirstPassage, ForecastScore, CompetingRisk, Information and Conformal routes above are explicit caller adapters; sharing a family or a result shape does not create an import. See [layout](PACKAGE_LAYOUT.md), [catalog](README.md) and [runnable scenarios](../examples/README.md).
