# AGENTS.md

## Project identity and authority

- Repository and Go module: `github.com/lvlath/go`.
- Minimum declared Go version: 1.23.4; verify the selected `go.mod`.
- License: AGPL-3.0-only. One module; algorithm packages own their APIs.
- Purpose: deterministic, contract-driven algorithm engineering.

This file is operational guidance, not a replacement for the
[Universal Engineering Standard](docs/lvlath_UES.md), package GoDoc, source,
tests or executable examples. Read the current exported API, implementation,
package charter, tests and guide together. Existing behavior is evidence, not
permission to preserve a mathematical bug; disagreements require an explicit
contract decision and regression proof. Never infer an API from a roadmap or
an older release. Do not silently prefer one conflicting source.

## Package map

See [the physical layout](docs/PACKAGE_LAYOUT.md) and [composition maps](docs/PACKAGE_COMPOSITION.md). Use the current family import paths; a relocation changes type identity.

Use [the component catalog](docs/README.md) as the inventory. When an API or input contract changes, update the owning package guide and the routes that consume it. For a new component, count top-level importable algorithm packages, list its directory exactly once in its catalog family, and update any stated totals. Exclude the repository overview and example programs.

For cross-package examples, identify the producer, concrete data shape, transformation and consumer. Label conceptual arrows as caller data flow. If asserting a Go dependency, verify it in the selected revision's imports. For causal market examples, retain timestamps, windows and masks in the caller and compile the documented example against the same revision. See the [composition acceptance cases](docs/lvlath_UES.md#evidence-for-composing-packages).

The catalog contains 74 packages. The eleven families are the approved navigation convention, not import layering. Import the owning package from its current family directory.
`core` and `matrix` own foundational graph and dense representations;
independent scalar kernels should not import either for cosmetic reuse.

### Graph: topology, paths, capacity and discrete optimization (10)

- [`core`](graph/core/doc.go): Graph topology, stable IDs, explicit orientation and weight policy.
- [`builder`](graph/builder/doc.go): Deterministic graph and numeric fixtures.
- [`gridgraph`](graph/gridgraph/doc.go): Lattice components, bridge conversions and graph adaptation.
- [`bfs`](graph/bfs/doc.go): Minimum hop traversal and weak components.
- [`dfs`](graph/dfs/doc.go): Finish-order forests, cycle witnesses and topological order.
- [`dijkstra`](graph/dijkstra/doc.go): SSSP and target Dijkstra, bidirectional, consistent A* and balanced bidirectional A*.
- [`mst`](graph/mst/doc.go): Prim/Kruskal MST or MSF; terminal Steiner approximation and tree-covering walk.
- [`flow`](graph/flow/doc.go): Maximum flow with residual and min-cut artifacts.
- [`match`](graph/match/doc.go): Minimum-weight perfect matching on selected even matrix subset.
- [`tsp`](graph/tsp/doc.go): Exact/approximate Hamiltonian tours and local improvement.

### Dense algebra and numerical statistics (3)

- [`matrix`](numeric/matrix/doc.go): Dense algebra, graph adapters, APSP, reusable factors and economy SVD.
- [`stats`](numeric/stats/doc.go): Scalar moments and immutable fitted scaling.
- [`information`](numeric/information/doc.go): Equal-weight discrete Jensen-Shannon divergence with exact counts, stable per-bin contributions and first maximum.

### Time, features and alignment (11)

- [`series`](timeseries/series/doc.go): Exact timestamp grids, causal returns/lags and window ranges.
- [`asof`](timeseries/asof/doc.go): Causal bitemporal evidence, strict delivery order, revision precedence and event age.
- [`clockbounds`](timeseries/clockbounds/doc.go): Exact causal clock-offset envelopes, original witnesses and atomic failures.
- [`acf`](timeseries/acf/doc.go): Fixed-window sample autocorrelation.
- [`pacf`](timeseries/pacf/doc.go): Common-n Durbin-Levinson partial correlations.
- [`paa`](timeseries/paa/doc.go): Fractional PAA using overlap-weighted segment means.
- [`sax`](timeseries/sax/doc.go): Immutable symbolic representation and compatible Euclidean MINDIST.
- [`dtw`](timeseries/dtw/doc.go): Scalar, cost-matrix and multivariate alignment; bounded alignment and exact fixed-length squared top-K.
- [`tfsax`](timeseries/tfsax/doc.go): Research audit of exact absolute-cost DTW versus classical SAX shortlist.
- [`pivots`](timeseries/pivots/doc.go): Strict confirmed local extrema; two-index causality and masked continuation.
- [`cusum`](timeseries/cusum/doc.go): Correctly rounded two-sided mean-shift detector; absolute sparse events, frozen baseline and transactional scalar/batch/chunk continuation.

### Fitted models and recurrent inference (8)

- [`ols`](ml/ols/doc.go): Full-rank linear least squares through pivoted QR.
- [`ridge`](ml/ridge/doc.go): Positive-lambda regression via augmented QR.
- [`logistic`](ml/logistic/doc.go): Regularized binary event probabilities, explicit balanced intercept prior and immutable fitted inference.
- [`gbdt`](ml/gbdt/doc.go): Train-only observed quantiles, deterministic second-order binary boosting and immutable model.
- [`isotonic`](ml/isotonic/doc.go): Exact weighted nondecreasing binary score calibration, compact immutable plateaus and explicit continuation.
- [`conformal`](ml/conformal/doc.go): Conservative split-conformal regression intervals, exact ranks, outward bounds and explicit unavailable calibration.
- [`pca`](ml/pca/doc.go): Fitted covariance-eigen projection and reconstruction.
- [`lstm`](ml/lstm/doc.go): Frozen single-layer IFGO recurrent inference.

### Stochastic computation and resampling (5)

- [`rng`](stochastic/rng/doc.go): Versioned logical-path deterministic streams.
- [`bootstrap`](stochastic/bootstrap/doc.go): Dependent-data block-index replicates.
- [`montecarlo`](stochastic/montecarlo/doc.go): Bounded parallel vector sampling with ordered reduction and optional quantiles.
- [`gbm`](stochastic/gbm/doc.go): Exact-in-distribution lognormal path endpoints.
- [`jumpdiffusion`](stochastic/jumpdiffusion/doc.go): Merton compound-Poisson jump diffusion.

### Hidden regimes and econometrics (5)

- [`hmm`](econometrics/hmm/doc.go): Categorical/diagonal-Gaussian hidden states, filtering, smoothing, decoding and learning.
- [`arima`](econometrics/arima/doc.go): Fixed-order conditional nonseasonal Gaussian model and anchored forecasts.
- [`gjrgarch`](econometrics/gjrgarch/doc.go): Asymmetric causal conditional variance and QMLE.
- [`rv`](econometrics/rv/doc.go): Exact rolling realized and bipower variation with independent rounding and explicit readiness.
- [`kalman`](econometrics/kalman/doc.go): Causal linear state-space filtering, explicit masks, immutable state and Joseph covariance.

### Trend, momentum, range and candle volume (11)

- [`ema`](indicators/ema/doc.go): Exact affine exponential average with explicit seed and continuation.
- [`rsi`](indicators/rsi/doc.go): Wilder momentum with causal readiness and recoverable streaming.
- [`divergence`](indicators/divergence/doc.go): Causal unique confirmed-extrema matching and geometric evidence.
- [`macd`](indicators/macd/doc.go): SMA-seeded fast/slow momentum and signal/histogram.
- [`atr`](indicators/atr/doc.go): True Range and Wilder smoothing.
- [`bbands`](indicators/bbands/doc.go): Current-inclusive exact centered Bollinger bands and derived ratios.
- [`keltner`](indicators/keltner/doc.go): EMA(close) plus Wilder ATR channels.
- [`donchian`](indicators/donchian/doc.go): Observed rolling extrema with include/exclude-current policy.
- [`mfi`](indicators/mfi/doc.go): Rolling compensated typical-price volume flow.
- [`obv`](indicators/obv/doc.go): Cumulative signed current-bar base volume.
- [`ad`](indicators/ad/doc.go): Chaikin close-location weighted volume.

### Market structure and execution evidence (9)

- [`vwap`](market/vwap/doc.go): Exact anchored price-volume mean.
- [`cvd`](market/cvd/doc.go): Exact signed/unknown volume prefixes of preclassified trades.
- [`volumeprofile`](market/volumeprofile/doc.go): Exact execution histogram on signed price ticks and unsigned lots.
- [`orderbook`](market/orderbook/doc.go): Complete immutable L1/L2 snapshots, exact spread and rational features, and allocation-free full-rank access.
- [`impact`](market/impact/doc.go): Exact filled execution price cost and jointly observed horizon attribution on a confirmed ledger.
- [`sessionlevels`](market/sessionlevels/doc.go): Previous completed session High/Low/final Close.
- [`candleshape`](market/candleshape/doc.go): Exact-input closed OHLC morphology, separate presence and defined flags, original direction and detached row/column results.
- [`fvg`](market/fvg/doc.go): Causal three-bar geometric price gaps.
- [`doubleturn`](market/doubleturn/doc.go): Exact consecutive-pivot geometry, strict post-confirmation neckline events and replayable masked state.

### Evaluation: risk, realized performance and forecast quality (10)

- [`drawdown`](evaluation/drawdown/doc.go): Sampled equity depth and one exact maximum episode.
- [`sharpe`](evaluation/sharpe/doc.go): Matched-period excess-return mean divided by standard deviation.
- [`sortino`](evaluation/sortino/doc.go): Target-relative mean divided by downside deviation.
- [`profitfactor`](evaluation/profitfactor/doc.go): Exact gross positive/net-negative trade totals and ratio.
- [`tailrisk`](evaluation/tailrisk/doc.go): Exact empirical VaR, rational ES and atomic boundary mass.
- [`pairedloss`](evaluation/pairedloss/doc.go): Exact paired absolute forecast errors; independent coverage, detached trace, fixed-state summary/chunk, exact Merge and PLL1.
- [`walkforward`](evaluation/walkforward/doc.go): Causal three-way admission, fixed-risk purge, embargo and independent issue/score masks.
- [`forecastscore`](evaluation/forecastscore/doc.go): Exact paired binary probability scoring, independent masks, Brier Gain and reliability diagnostics.
- [`firstpassage`](evaluation/firstpassage/doc.go): Sampled competing-event labeling with distinct uncertainty outcomes and causal proof availability.
- [`competingrisk`](evaluation/competingrisk/doc.go): Aalen–Johansen two-cause cohort incidence and event-free survival.

### Continuous numerical optimization (1)

- [`lbfgs`](optim/lbfgs/doc.go): Fixed smooth unconstrained objective, analytic gradient, bounded curvature ring, oriented strong Wolfe search, explicit budgets and atomic result.

### Execution: deterministic feasibility and witnesses (2)

- [`sweep`](execution/sweep/doc.go): Static full-side visible-depth witness, exact nominal, rational VWAP/adverse price and remaining lots with explicit stop.
- [`shortfall`](execution/shortfall/doc.go): Fixed pre-trade Q, exclusive EndNS, independent completeness and fee masks, widened exact atoms, detached rationals. Never infer a confirmed fill from a modeled part or debit comparative cost again from P&L. [Guide](docs/SHORTFALL.md).

## Repository-wide laws

1. **Mathematical contracts first.** Define domain, objective, result, errors, and guarantees before implementation; do not substitute weaker mathematics or change a valid algorithm to satisfy a wrong test.
2. **Explicit policy.** Graph capabilities, weights, windows, seeds, estimator conventions, memory, matching and solver choices are declared; no hidden fallback.
3. **Deterministic evidence.** Preserve observable order and tie rules. A witness, mask, residual, bound or convergence diagnostic is meaningful only under its documented contract.
4. **Numeric domains.** Finite graph weights, real zero, absence, unreachable `+Inf`, invalid input, overflow and warmup are distinct. Use the owning package's numerical policy, not a universal epsilon.
5. **Errors are protocol.** Use `errors.Is`; check errors before consuming a result, including any explicitly supported partial or diagnostic artifact.
6. **Ownership and concurrency.** Respect aliasing, detached outputs, immutable models and single-owner streams. Thread-safe storage is not snapshot isolation.
7. **Temporal causality.** Preserve time grids, original indices and validity; no inferred observations, future data or holdout refit. Fixed-window estimators are not automatically causal.
8. **Reproducible stochastic and stateful work.** Keep versioned logical RNG identities, deterministic reductions and exact continuation where promised; structural fingerprints are not authentication.
9. **Bounded work.** Account for preparation, validation, allocation bytes, requested artifacts, interruption, and actual kernel complexity. Do not advertise universal speed, OOM recovery or real-time guarantees.
10. **Documentation parity.** Source, public GoDoc, UES, examples, tests, benchmarks and guides must agree. Verify the actual selected version; distinguish a proposal from an implemented feature.

## Change workflow

1. Identify the exact revision, package and observable contract. Read `go.mod`, the UES, package `doc.go`, relevant guide, public API, validators, results and tests. Inspect actual dependencies before modifying them.
2. Reproduce a defect with an independent mathematical or behavioral oracle. Establish the correct domain, error precedence, ownership, determinism, cancellation and result law before proposing code. Separate a contract change from an internal refactor.
3. Prefer the smallest coherent change. Reuse existing `core`/`matrix` operations when their contracts match; do not force graph or dense storage into independent scalar algorithms. Keep canonical facades and thin wrappers; no duplicated kernels or invented options/sentinels.
4. Validate dimensions, bytes, finite-domain input and arithmetic before publication where practical. Preserve error atomicity, exact/approximate distinction, explicit interruption status, and documented output identity. Never silently clamp, regularize, resample or fall back.
5. Preserve compatible behavior, exported names and stable error identity. Document intentional breaking changes before implementation. Do not rewrite correct mathematics to satisfy an erroneous expected value.
6. Add independent validation, normal, degenerate, adversarial, regression and metamorphic tests. Exercise deterministic cancellation and actual allocation/ownership laws. Update examples and all affected documentation; do not delete useful unrelated material.
7. Benchmark the relevant workload, including preparation where applicable. Report actual results and limitations; no unsupported speed, coverage or CI claims.

## Go style and verification discipline

- English GoDoc for every exported symbol; meaningful private-kernel comments for non-obvious arithmetic, state transitions and bounds. Use `gofmt`, idiomatic names and checked errors.
- Use pure Go and the standard library only in owned production and test code. No `panic`, `recover`, `reflect`, `unsafe`, cgo, `go:embed`, third-party assertion frameworks, required external fixture files or nested modules. Do not add mutable global policy/RNG or test-only production exports. External tools used by CI are not runtime dependencies. Existing exceptions are migration defects, not permission to add new ones.
- Use external `package <name>_test` and the owning public API for package contract tests. Reusable fixtures/oracles belong in `test_helper_test.go` where that is the package convention; follow existing UES-compatible filenames rather than inventing duplicates. Check fixture setup. Compare errors with `errors.Is`, exact bits only where promised, and tolerance only with justified scale/conditioning.
- Keep independent oracles, deterministic ties, insertion-order permutations, witnesses, cancellation, input/result ownership, resource admission and race tests appropriate to the package. Never weaken a valid assertion merely to pass CI. Require at least 92% weighted statement coverage per algorithm package and instrumented production file; noninstrumented files are N/A. Missing profile entries or rounded-up percentages are not passes. A coverage number is not a correctness proof.
- Keep benchmarks' setup outside the measured loop, use fixed workloads/seeds and `-benchmem`; record toolchain, OS/architecture, CPU, shape, options and command. Include adapter costs in end-to-end regimes, not in mislabeled kernel comparisons.

### Cross-package verification gates

- **Topology and numeric projections:** a weighted graph is not a BFS input. Take `core.UnweightedView` for hop count; preserve all IDs and the original cost graph. For matrix comparisons, specify the effective edge set, orientation, zero/absence policy, and vertex index map. Directed incidence omits loop columns; adjacency may retain them. Never validate a mixed graph's projection by raw edge count alone. Compare witnesses by original IDs, not just endpoints or a rounded cost.
- **Time and model admission:** source order and timestamps stay separate from sample positions. Validate all observations under the owning package's mask policy; keep structural/grid checks for masked rows and inspect their payload only when that contract requires it. Do not compact gaps into false adjacency. Fit `stats`, `ols`, `ridge` and `pca` only on admitted training rows; holdout transformations use the frozen model. Compare HMM filtering and smoothing as different information sets; never concatenate independent sequences across an invented transition. LSTM uses independent lengths and exact-zero padded outputs; checkpoint continuation belongs to the model ID and source revision.
- **Smooth objective admission:** freeze data, parameter basis and loss normalization before `lbfgs.Minimize`. Check complete analytic gradients with independent model-specific oracles; compare accepted steps against Wolfe and dense inverse-BFGS directions after ring wrap. Verify native-int workspace admission, strict range fallback, nilability, cached trial accounting, cancellation in bracket/zoom and per-file statement coverage. Independent model validation and the same-objective ridge comparison are separate from numerical stationarity.
- **Exact numeric state:** EMA's seed is a signed exact sum; ATR's seed is unsigned, over rounded TR values with a preceding close. Their affine recurrence is not MACD's private recurrence. VWAP's exact weighted sums retain zero-volume records but positive-weight readiness. Persist canonical decimal sums with count/magnitude bounds, not a rounded mean. Stream Push/Restore error atomicity is separate from source authentication. Keep the kernel's stated signed-zero rule, output range policy, and phase-local cancellation precedence; do not replace them with a universal clamp or epsilon.
- **Market feature admission:** Donchian prior windows are valid at P, current-inclusive at P-1. BBands has three masks (band, PercentB and Bandwidth); their predicates depend on exact dispersion and center, not subtraction of rounded bands. Keltner uses the intersection of published EMA and ATR masks and one fused rounding per band; required TR failure is not masked. SessionLevels admits explicit intervals with only a final incomplete session and copies earliest equal extrema. FVG validates all bars and uses the exact first/third width comparison at confirmation, without a future crossing policy. Keep original time indices through all caller joins.
- **Confirmed structural events:** pivots emits at KnownAt, not Index. Doubleturn directly uses that public stream; an event additionally requires a later strict crossing within MaxWait. Test confirmation-bar rejection, touch and expiry, candidate competition, exact binary64 thresholds with a rational oracle, future-prefix invariance, gaps and every restart boundary. Preserve the whole state and output cursor, not just nested Tail. Distinguish geometry/decision timing and actual source availability; no historical authenticity or execution is inferred.
- **Closed-bar morphology:** CandleShape has no history, no threshold options and no dependency on pivots/doubleturn/DTW. Preserve the exact represented-input ratio (independent nearest-even rounding), including finite inexact differences and subnormal ties; do not certify a difference by finiteness or normalize by High. Keep strict Open/Close direction even when Body=+0. Admit context, mask and column dimensions before payload; poll every 256 slots and before publication, including all-masked and empty batches. Use both flags for eligibility; preserve original indices, actual final OHLC availability and matched matured labels. All facades share the scalar kernel; test column/row parity, detached result/Clone and allocation laws against the public API.
- **Sequential mean-shift evidence:** CUSUM first rounds the exact quotient, then each entire three-term accumulator expression using rounded z; a finite intermediate is not a proof of exactness. Reject rounded infinite z or either nonnegative candidate before threshold testing; clipped negative overflow is not an error. Compare >=h, Up first, and reset both sums on event or masked slot. Preserve absolute index, skip masked payload, and maintain a non-nil empty successful event ledger. Test rational-oracle parity and every split; reject a late invalid chunk with no partial events or mutation, and poll context at admission, every 256 slots and before publication. Freeze baseline and join at actual availability; structural snapshots do not authenticate source or external delivery.
- **Chronological admission:** Precommit nonempty Train/Calibration/Test periods and maximum exclusive risk before outcomes. Role is shared by equal Issue; only Role and CanIssue reach forecasts. Require both HorizonEnd and ready LabelAt at or before the original period end for scoring; no early-stop or embargo exemption. Verify the independent calendar oracle, regular-grid bridge, future reconciliation, strict keys, false-mask timestamps, int64 extrema and cancellation on both passes. Preserve all scheduled slots and independently frozen forecasts; report coverage denominators separately.
- **Regression uncertainty:** Fit/tune the predictor before the separate mature calibration period. Preserve frozen model/target identity and issue-time masks, verify future-label mutation leaves prior predictions and radius unchanged, and report closed coverage before/after selection, finite widths and refusals. Marginal coverage requires exchangeability; absence or nominal net forecasts never imply realized execution.
- **Paired forecast evidence:** Align matured targets and both forecasts before scoring; validate every available component, retain independent counts and the common mask. Exact sums use 2163 bits per side; no rounded MAE or rounded RowDelta subtraction for Gain. Score checks row publication, Summarize checks summary only; AddRows does not publish and rolls back the entire chunk. Verify PLL1 canonical bytes, overflow-safe marginals and count bounds, exact merges of disjoint folds, cancellation and authenticated external cursor. Preserve v10 publications; keep gaps/folds for bootstrap.
- **Executed data and ledger admission:** fixed-grid `volumeprofile` has checked integer ticks/lots and a deterministic contiguous value area. `cvd` never infers classification; unknown volume remains separate and signed prefix overflow is not repaired by reset. The exact Sell(2^63) endpoint is valid; Buy(2^63) is not. VWAP is based on admitted price/weight records, not implicit OHLCV typical price. Drawdown measures sampled equity and selects its exact witness before rounding. Sharpe uses matched excess returns, Sortino uses the full-count target downside moment, and Profit Factor uses closed-cycle fixed monetary units. Defined zero, undefined and error are separate outcomes. Annualized ratios are independently rounded under an explicit scaling convention; compare only aligned admitted inputs.
- **Evidence and release:** use exact independent fixtures for edge/identity/count and exact-integer results; use a justified numerical tolerance for approximate oracles. Keep source-dependent input metadata, algorithm options, seed/worker IDs, result masks and diagnostic status in a report. A successful synthetic example is not a production model release or proof of performance. Record actual commands, toolchain, result and unavailable gates. Do not claim a Playground share link without a successful public module-resolution and execution check.

## Required verification

Run the relevant package while iterating, then the repository gates on the
required toolchain. If a tool or environment is unavailable, report it.

```bash
gofmt -w <changed-go-files>
go test ./... -count=1 -covermode=set -coverprofile=coverage.out
go run ./tools/checkcoverage.go -profile coverage.out
go test -race ./...
go vet ./...
go run ./examples/verify.go -list
go run ./examples/verify.go -repeat
go run ./examples/verify.go -race
golangci-lint run
govulncheck ./...
```

For benchmark-sensitive changes use `go test -run '^$' -bench . -benchmem ./path/to/package`.
For coverage use a fresh instrumented profile and the package's documented gate
(e.g. VWAP's `LVLATH_VWAP_COVERPROFILE` is an absolute path; do not reuse a stale
profile). Compile complete documentation examples and compare checked outputs. Standalone scenarios are flat and use explicit file lists. Register Focused (3-5), Integrated (6-10), or justified Research (3-10) profiles; the existing 3-7 migration profile and selected-line exceptions are not available to new programs. Every new program requires a complete verified `// Output:`. Preserve all previous fixtures and independent witnesses until the replacement passes. Report scheduled, issued, matured and paired counts; separate mathematical, numerical, statistical and operational evidence. Never turn modeled sweep quantities into fills or missing marks into zero cost. The runner checks AST inventory, package coverage, exit status and stdout. `go test ./...` excludes ignored mains; run the verifier explicitly. Package-local tests remain mandatory.
Do not silently refresh frozen source fixtures or label engineered data as
exchange-audited. Keep live-network, authentication and execution outside kernels.

**Scenario review gate:** `go run ./examples/verify.go -review -only NAME` is an explicitly non-release check for unbaselined registered candidates. It runs twice and compares complete stdout; it never fabricates a golden. Strict runs reject pending candidates. Before promotion verify exact expected results, retain full `// Output:`, remove the pending marker and rerun the strict suite. Do not delete a predecessor until its original data and independent witnesses survive.

## Package-specific cautions

Read each owning package for full validation order, numeric bounds, status and
snapshot grammar. The list below states the highest-risk contract distinctions,
not every private field or branch. Apply the shared laws to all packages.

### Graph: topology, paths, capacity and discrete optimization (10)

- **`core`:** Finite stored weights; directed/undirected/mixed/multi/loops are separate capabilities. Live structural aliases and locks are not whole-run snapshot isolation. Read [core charter](graph/core/doc.go).
- **`builder`:** Check each constructor and preserve seed/shape; generators are not evidence of algorithm correctness. Read [builder charter](graph/builder/doc.go).
- **`gridgraph`:** Components are keyed by land value; ExpandIsland minimizes converted cells. ToCoreGraph is a weighted full lattice, not a wall graph; use an unweighted view for hops. Read [gridgraph charter](graph/gridgraph/doc.go).
- **`bfs`:** BFS rejects weighted graphs; use core.UnweightedView for hop queries without altering costs. Visited is discovery; Order is processing; weak components are not SCCs. Read [bfs charter](graph/bfs/doc.go).
- **`dfs`:** Cycle witness is not enumeration of all cycles; mixed-edge and DAG contracts differ. Read [dfs charter](graph/dfs/doc.go).
- **`dijkstra`:** Separate unknown, unreachable, cutoff and overflow. Preserve original edge IDs and effective orientation; no first-contact stop or universal epsilon tie law. Read [dijkstra charter](graph/dijkstra/doc.go).
- **`mst`:** Finite negative weights can be valid for MST but not KMB; unique installed edge cost and repeated passage cost differ. No global walk-optimum claim. Read [mst charter](graph/mst/doc.go).
- **`flow`:** Capacity is not route cost. Epsilon defines effective capacity; parallel arcs aggregate and undirected links are independent directed arcs. Partial results are not final certificates. Read [flow charter](graph/flow/doc.go).
- **`match`:** Exact-or-error Blossom; Greedy is explicit, not fallback. Pairs use original indices; do not confuse matching with temporal motif search. Read [match charter](graph/match/doc.go).
- **`tsp`:** Christofides 1.5 requires symmetric complete metric costs and exact matching. Incumbent, exact solver, completion and proven optimum are different. Read [tsp charter](graph/tsp/doc.go).

### Dense algebra and numerical statistics (3)

- **`matrix`:** Preserve finite zero edges versus +Inf absence; metric closure is not topology. Directed incidence omits self-loops. Legacy QR reconstructs QᵀR; pivoted QR has its own contract. Check rank, residual, condition and convergence. Read [matrix charter](numeric/matrix/doc.go).
- **`stats`:** DDOF and constant-feature policy explicit; train-only fit. Exact mean and scaled moments have separate numeric rules; no refit on holdout. Read [stats charter](numeric/stats/doc.go).
- **`information`:** Preserve ordered admission, exact sums <= 2^53 and exact two-word cross-product difference/sum before binary64 conversion. Taylor-10 at computed d <= 1/8; direct positive-share logs otherwise, larger exact share first. Full Neumaier, first maximum, atomic nil result on failure; no smoothing, rounded-share subtraction or clipping. `MaxContribution` bounds-checks the recorded coordinate. See [charter](numeric/information/doc.go), [guide](docs/INFORMATION.md) and [shift monitor](examples/shift_monitor.go). Own dictionary/version, scheduled and common-ready masks, matured scoring and independent diagnostic threshold validation at the caller.

### Time, features and alignment (11)

- **`series`:** No implicit interpolation or gap compression. Keep sample indices, masks, event availability and source revisions separate. Read [series charter](timeseries/series/doc.go).
- **`asof`:** Validate every row before allocation. Use delivery order (AvailableNS, EventNS, Revision), but maximize (EventNS, Revision, AvailableNS) among eligible rows. Invalid winners mask earlier versions. Use Join for batches, JoinAt for one audit, JoinExact for zero age; all require explicit caps. Preserve source/session identity and original indices. IsNil is pointer presence; At is cell existence; Ready is payload admission. Read [asof charter](timeseries/asof/doc.go).
- **`clockbounds`:** `Estimate` is canonical; `EstimateAt` replaces only AtNS in copied Options. Context/options/budget, then each original row's shape/future/order before any wide interval arithmetic. Age precedes RTT; ties retain first indices; final-only int64 range; Conflict before Insufficient. No future trimming, midpoint correction, float drift, sorting, dedup, clock identity inference or retrospective recalibration. Bound event-to-estimate drift separately, translate the entire bucket and preserve actual readiness. One clock pair/epoch; IsNil is pointer presence, not readiness. Read [charter](timeseries/clockbounds/doc.go), [guide](docs/CLOCKBOUNDS.md) and [scenario](examples/clock_evidence.go).
- **`acf`:** Common-n versus lag-adjusted conventions differ; no automatic stationarity test, clipping or causal-prefix claim. Read [acf charter](timeseries/acf/doc.go).
- **`pacf`:** Nonpositive prediction variance is not silently repaired. Does not fit or select an ARIMA model. Read [pacf charter](timeseries/pacf/doc.go).
- **`paa`:** Every observation contributes; no integer-bin tail loss, arbitrary padding or caller-hidden normalization. Read [paa charter](timeseries/paa/doc.go).
- **`sax`:** Use matching encoder configuration and breakpoint policy; no certified generic DTW lower bound. Read [sax charter](timeseries/sax/doc.go).
- **`dtw`:** Cost, penalty, window and storage are explicit; certified exact search is a distinct domain from general DTW. No automatic metric or SAX pruning guarantee. Read [dtw charter](timeseries/dtw/doc.go).
- **`tfsax`:** Not a production trend-symbolic encoder; Complete and Exact differ. Retain research provenance and measure recall against full truth. Read [tfsax charter](timeseries/tfsax/doc.go).
- **`pivots`:** Gate decisions by KnownAt=Index+Right; strict ties are excluded, gaps retain indices, no Flush. Read [pivots charter](timeseries/pivots/doc.go).
- **`cusum`:** Finite fixed Options with Scale/Threshold>0 and Allowance>=0. Analyze/AnalyzeStandardized/PushBatch return Events and Final; Detect projects events. Restore enforces v1, matching canonical options, Next>=0 and both sums in [0,h), zero at Next=0; both positive is legal. NewFromState validates saved options, not independent identity. No implicit baseline updates, early rounding, saturation, one-sided reset, gap compression or event backdating. Next=MaxInt64 rejects any slot; empty chunk can succeed. One Stream owner; Result.IsNil and Clone preserve pointer/ownership semantics. Read [charter](timeseries/cusum/doc.go) and [guide](docs/CUSUM.md).

### Fitted models and recurrent inference (8)

- **`ols`:** Explicit intercept/origin, no normal-equation inverse or hidden pseudoinverse. Prediction uses frozen parameters. Read [ols charter](ml/ols/doc.go).
- **`ridge`:** Penalty acts in declared optimization coordinates, not intercept. No silent lambda-zero fallback. Read [ridge charter](ml/ridge/doc.go).
- **`logistic`:** `Fit` is canonical; `FitL2` selects zero prior, `PredictProbability` projects `Predict`. Divide data and pseudo-row loss by real n, never n+a; do not penalize b or compute the positive-label residual as sigmoid(z)-1. Preserve per-row label/feature precedence and ErrSingleClass; use the actual fixed `optim/lbfgs` profile and independently verify J and every gradient coordinate before publication. Keep preprocessing and mature-label admission caller-owned; `IsNil` tests pointer presence, not readiness. Read [logistic charter](ml/logistic/doc.go) and [guide](docs/LOGISTIC.md).
- **`gbdt`:** `Fit` and `Predict` are canonical; keep wrappers as exact delegations. Check context, plan/model, shape, budgets, all X, then labels/classes. Admit full requested node capacity and aggregate bytes before allocation. Preserve value/row sort, ceiling ranks without b*n, signed-zero normalization, uint8 code bound, exact <= left, independent Neumaier parent/bin/prefix/suffix order and gain > MinGain with exact ties. Never compute y=1 derivative as p-1 or h as p*(1-p). Freeze trees; diagnostics and predictions are caller-owned. Keep both result pointers nilable, external tests and per-file 92% gate. Run the opt-in ordered 6x3 oracle explicitly before numerical changes; normal CI still runs independent smaller ordered, multiset and multi-round oracles. Read [charter](ml/gbdt/doc.go) and [guide](docs/GBDT.md).
- **`isotonic`:** Fit is canonical; PredictStepLeft/PredictLinear delegate to Predict and keep boundary explicit. Check context, row/byte limits and per-row Score/Label/Count/remaining weight in order. Stable index merge sort, group both zero signs and identical scores before pooling; compare exact high/low Mul64 words, merge equality and check conserved counters. Publish a compact B-element copy. Both result pointers implement structural IsNil; nil/zero model access rejects. Linear uses exact SetFloat64 coordinates and unsigned SetUint64 fractions, no signed narrowing, float gap width or clipping. Preserve Outside, mature disjoint cohorts, external tests and per-file coverage. Strict log loss is not a forecastscore output. Read [charter](ml/isotonic/doc.go) and [guide](docs/ISOTONIC.md).
- **`conformal`:** Fit/Apply are canonical; ApplyOne/ApplyPoint only project results. Plan.Rank uses the same checked integer boundary as Fit, no float rank or unsafe casts. Validate context, plan/count/budget, then every Base/Target before scoring; apply validates every bound even when unavailable. Compute only the violated distance; TwoSum plus conditional Nextafter must not round inward. Preserve k=n+1 as Finite=false, inactive +0 and nil intervals; never mask ErrNumeric. Both result pointers are nilable, model is private value-only, tests external; require package and per-file 92% gate. Read [charter](ml/conformal/doc.go) and [guide](docs/CONFORMAL.md).
- **`pca`:** Freeze basis/center/scale; compare repeated-eigenvalue subspaces. Do not advertise ThinSVD without an implemented contract. Read [pca charter](ml/pca/doc.go).
- **`lstm`:** No training or prediction head; preserve gate order, mask behavior and compatible Hidden/Cell state. Read [lstm charter](ml/lstm/doc.go).

### Stochastic computation and resampling (5)

- **`rng`:** One owner per mutable stream; preserve draw order and spare state. Not cryptographic randomness. Read [rng charter](stochastic/rng/doc.go).
- **`bootstrap`:** Indices are not confidence intervals; keep paired data and complete rows. Budget and path identity explicit. Read [bootstrap charter](stochastic/bootstrap/doc.go).
- **`montecarlo`:** Sampler owns the model and payoff. Logical index, not worker, selects RNG. Partial prefix is not complete quantile evidence. Read [montecarlo charter](stochastic/montecarlo/doc.go).
- **`gbm`:** Explicit elapsed time, finite positive initial state, no implicit calibration or annualization. Sigma zero consumes no entropy. Read [gbm charter](stochastic/gbm/doc.go).
- **`jumpdiffusion`:** Arithmetic jump compensator, exact bounded Poisson count policy, no Gaussian fallback; zero intensity follows GBM. Read [jumpdiffusion charter](stochastic/jumpdiffusion/doc.go).

### Hidden regimes and econometrics (5)

- **`hmm`:** Filter is causal; smoothing and full Viterbi are retrospective. Keep independent training sequences and support constraints. Read [hmm charter](econometrics/hmm/doc.go).
- **`arima`:** Explicit differencing, burn-in and Schur policy; no automatic order selection or parameter-uncertainty guarantee. Read [arima charter](econometrics/arima/doc.go).
- **`gjrgarch`:** Variance for return t is set before observing it; stationarity and convergence matter. Variance is not VaR. Read [gjrgarch charter](econometrics/gjrgarch/doc.go).
- **`rv`:** Keep Compute canonical; ComputeAt/ComputeLast must not hide later validation or overflow. At/Last are nil-safe O(1) projections, never stale-ready lookups. Admit the whole grid before allocation, preserve every Gap/Reset, remove the departing square and left pair, and never allocate by W. Exact A/C use 2^-2148 units, c is fixed once per publication, root/excess round independently. Preserve 128-row/16-comparison context polls. Use [charter](econometrics/rv/doc.go), [guide](docs/RV.md) and [scenario](examples/realized_regime.go).
- **`kalman`:** Keep Start/Step canonical; scalar facades adapt only shape and Advance projects Posterior. Result is canonical; Validate full R and finite hidden Z before prediction, preserve contiguous indices, use only matrix Cholesky/Solve for SPD and gain, reject Condition1 > MaxCondition1, preserve exact replay and mirrored Joseph covariance. Never add jitter or use future observations for earlier beta. See [charter](econometrics/kalman/doc.go), [guide](docs/KALMAN.md) and [scenario](examples/causal_beta.go).

### Trend, momentum, range and candle volume (11)

- **`ema`:** SMA versus First readiness differs. Do not substitute rounded-alpha or MACD recurrence. Read [ema charter](indicators/ema/doc.go).
- **`rsi`:** Period counts changes, not bars. Preserve flat-price convention and failed-update state. Read [rsi charter](indicators/rsi/doc.go).
- **`divergence`:** Match is canonical; MatchEvents/MatchLatestEvent are full projections. LatestEvent and At are nil-safe value queries. Validate context/options/budget, price then feature, each point before order. Preserve original rows, complete equal-delivery groups, latest eligible leftward candidate, permanent retirement, independent peak/trough chains and strict thresholds after both finite-difference checks. A same-kind miss resets the chain; excessive span or no witness still installs a successful pair. Never backdate KnownAt, compress gaps, reuse a feature or add RSI/ASOF/core/matrix imports. External tests only; context is the first argument, no lint suppression or test-only export. Require per-file 92% coverage. Read [charter](indicators/divergence/doc.go), [guide](docs/DIVERGENCE.md) and [scenario](examples/confirmed_extrema.go).
- **`macd`:** Signal consumes ready Line values, not warmup zero; signed results and separate masks. Not EMA's exact affine ABI. Read [macd charter](indicators/macd/doc.go).
- **`atr`:** Prior close and independent TR readiness; exact seed continuation. Finite signed OHLC geometry is required. Read [atr charter](indicators/atr/doc.go).
- **`bbands`:** DDOF 0/1, P>DDOF and positive multiplier. PercentB uses exact positive variance; Bandwidth uses exact positive mean. Independent masks, batch-only; no rounded-band ratio substitution. Read [bbands charter](indicators/bbands/doc.go).
- **`keltner`:** Actual public EMA and ATR composition. Valid is conjunction; FMA rounds bands once from published dependency values. Batch-only; do not replace with typical-price EMA. Read [keltner charter](indicators/keltner/doc.go).
- **`donchian`:** Exclude-current is prior range. Latest equal extrema bits, exact midpoint, bounded ring storage. Batch-only. Read [donchian charter](indicators/donchian/doc.go).
- **`mfi`:** Period counts transitions; zero volume keeps a slot. Canonical typical-price rounding and complete ring/compensation replay. Read [mfi charter](indicators/mfi/doc.go).
- **`obv`:** First bar zero, prior-close direction; compensated state. No implicit reset by calendar. Read [obv charter](indicators/obv/doc.go).
- **`ad`:** First bar contributes, flat bar zero. Avoid overflowing naive intermediate expressions; not OBV's seed law. Read [ad charter](indicators/ad/doc.go).

### Market structure and execution evidence (9)

- **`vwap`:** Explicit resets, positive-weight readiness; retain exact weighted sums. No implicit session calendar or standard-deviation bands. Read [vwap charter](market/vwap/doc.go).
- **`cvd`:** Integer quantity units, explicit Method/reset/UnknownPolicy; Complete concerns unknown volume, not feed completeness. No classifier, absorption proof, stream or snapshot. Read [cvd charter](market/cvd/doc.go).
- **`volumeprofile`:** Half-open grid; lowest-index POC tie; contiguous VA grows adjacent left on ties until ceil(total*BPS/10000). No-volume status, no OHLCV-inferred fills. Read [volumeprofile charter](market/volumeprofile/doc.go).
- **`orderbook`:** All ranks before crossing and prefix carries; exact K, separate checked uint64 side sums, fresh rational metrics. `AnalyzeL1` never fabricates L2; `Counts` is independent of K; `IsNil` checks pointer nilability only. WeightedMid is not a learned micro-price. Preserve source sequence, grid, availability and readiness externally. Read [charter](market/orderbook/doc.go) and [guide](docs/ORDERBOOK.md).
- **`impact`:** `Measure` is canonical; `MeasureAt` replaces only the cut, `MeasureExact` fixes zero age. Validate the full ledger before allocating rows; keep Sequence/delivery order, not event order. Both quote clocks and event age must fit Decision or Due, never the confirmation cut. Widen prices before doubling or adding; use separate FilledLots and MatchedLots denominators, preserve nil versus 0/1, and detach all Rat words in At. IsNil is pointer identity, not readiness. No simulated sweep Part is a confirmed fill, no causal/P&L claim, no direct dependency on asof/orderbook/sweep/core. Read [charter](market/impact/doc.go), [guide](docs/IMPACT.md) and [book execution audit](examples/book_execution.go).
- **`sessionlevels`:** Caller-supplied adjacent half-open intervals and completion. No calendar or current-session overlay. Earliest equal extrema retain bits; first session unready. Read [sessionlevels charter](market/sessionlevels/doc.go).
- **`candleshape`:** Finite signed OHLC; nonfinite before geometry per admitted row, false mask skips all payload, flat is Valid=true/Defined=false. Exact independent ratios with canonical +0 and original direction. Non-nil empty successful batch, atomic errors, nilable Result and no stream. Column admission includes math.MaxInt/32 bound; retain masks and source revisions, not fabricated continuity. Read [charter](market/candleshape/doc.go) and [guide](docs/CANDLESHAPE.md).
- **`fvg`:** Confirm at third bar, exact width threshold, finite endpoints. No lifecycle, future fill probability or trade action; touching is not gap. Read [fvg charter](market/fvg/doc.go).
- **`doubleturn`:** Positive finite finalized closes; nil mask or exact shape, false resets both layers without shifting indices. Strict consecutive FIFO (including repeated kinds), exact represented-value geometry, inclusive wait from C.KnownAt and strict current-close crossing. Check the old candidate before registering a new one; directional wrappers project the full ledger. Join at BreakAt, restore full v1 state with matching options, authenticate the source/cursor externally. Read [doubleturn charter](market/doubleturn/doc.go) and [guide](docs/DOUBLETURN.md).

### Evaluation: risk, realized performance and forecast quality (10)

- **`drawdown`:** Positive initial equity, nonnegative later; exact ties, first peak/earliest trough, recovery or -1. Rounded depth=1 need not mean zero equity. Batch only. Read [drawdown charter](evaluation/drawdown/doc.go).
- **`sharpe`:** DDOF explicit; fewer than two pairs or zero variance undefined (status, no error). Conditional sqrt(K) annualization assumes IID scaling, no implicit funding or calendars. Read [sharpe charter](evaluation/sharpe/doc.go).
- **`sortino`:** Use actual target-relative denominator convention; no-loss/insufficient statuses are not profitable infinite scores. Explicit annualization assumptions. Read [sortino charter](evaluation/sortino/doc.go).
- **`profitfactor`:** Integer net P/L units, preserve MinInt64 magnitude. No trades/no losses yield undefined status, not infinity; no hidden fee calculation. Read [profitfactor charter](evaluation/profitfactor/doc.go).
- **`tailrisk`:** Keep Compute as the sole canonical estimator. Compute95 and Compute99 retain all witnesses at 19/20 and 99/100; ComputeVaR and ComputeRoundedES are definition-preserving scalar projections, not fast paths. Use signed int64 losses, validate MinInt64 before caller-side PnL negation, preserve atomic mass and verify exact bounds before rounding. Empty success is undefined; errors clear Result{}. Preserve context/level/size precedence, 256-element checkpoints and private stable ordering. Do not turn a defined empirical estimate into risk-budget approval or average weekly VaR/ES. See [charter](evaluation/tailrisk/doc.go), [guide](docs/TAILRISK.md) and [scenario](examples/closed_cycle_risk.go).
- **`pairedloss`:** Score/ScoreRows/ScoreZeroBaseline publish trace and summary; Summarize/SummarizeRows omit trace. AddRows is atomic, Add and Merge retain exact state even if a row or summary cannot be published. Validate actual/model/baseline in order and count capacity before commit. PLL1 is 586 bytes, big-endian, structurally checked but not authenticated. Use errors.Is, independent rational/integer oracles, original-index masks and disjoint folds. Read [charter](evaluation/pairedloss/doc.go) and [guide](docs/PAIREDLOSS.md).
- **`walkforward`:** Split is the single canonical computation, with explicit Window and positive MaxRows. Validate all input before allocation in context/window/limit/size and per-row order/mask/time precedence. Comparisons only on signed ticks; fixed reason priority; non-nil empty success, Result{} on error, pointer-only IsNil. Two linear passes, O(1) auxiliary and 4n-byte payload on supported gc targets. No options that weaken purge, no test-only exports or implicit schedule. Read [charter](evaluation/walkforward/doc.go), [guide](docs/WALKFORWARD.md) and run [causal_split](examples/causal_split_audit.go).
- **`forecastscore`:** ScoreBinary is canonical; explicit reference and bins [1, MaxBins]. Check context, size and every available Model then Baseline field before accumulation, including unpaired rows. Masked values are not read. Exact grid 2^-1074, squared scale 2^-2148; never copy populated big.Int values, round bin products, subtract rounded Brier or rebuild ECE from rounded means. Independent nearest-even ratios, positive zero, original-index Included and separate Bins. No partial result, auto baseline, ranking, calibration fit or continuation. Preserve cohort identity under stress replay and pool original rows; external big.Rat oracle, exact bits, UES §28 per-file gates. Read [charter](evaluation/forecastscore/doc.go), [guide](docs/FORECASTSCORE.md) and run [binary_forecast](examples/binary_forecast_audit.go).
- **`firstpassage`:** Evaluate is canonical; EvaluateAt only replaces AsOf, never filters future rows. Validate all supplied rows in order before scanning; do not skip a malformed suffix after a decision. Exact signed grid without overflowing subtraction, End+Step or calendar allocation. Stop and target on the same tick are Ambiguous; missing tick is Pending, explicit loss is Censored. KnownAt is the maximum necessary prefix availability. BinaryLabel carries a valid label with its proof time, not an inferred loss. IsNil checks pointer identity. Preserve the six counts and fixed inclusive End; checked End+1 belongs to the caller for WalkForward. Read [charter](evaluation/firstpassage/doc.go), [guide](docs/FIRSTPASSAGE.md) and [sampled audit](examples/sampled_event_audit.go).
- **`competingrisk`:** Estimate is canonical; EstimateAt and EstimateFinal delegate to it. Validate context, budget and rows before allocation; sort a private copy and group ties. Both events use shared pre-event survival and risk; censors leave after events. Independently compensate both CIFs, reject invalid arithmetic without renormalization, and do not extrapolate. Preserve fixed maturity, normalized inclusive censor times and cohort denominators; binary label eligibility is not CIF eligibility. Read [charter](evaluation/competingrisk/doc.go), [guide](docs/COMPETINGRISK.md) and [event cohort audit](examples/event_cohort.go).

### Continuous numerical optimization (1)

- **`lbfgs`:** `Minimize` is canonical; all eight Plan fields are explicit. Copy start, poison every gradient coordinate before each actual callback and preserve callback/cancellation causes via `errors.Is`. Do not sort zoom endpoints or re-evaluate a rounded cached endpoint; each admitted candidate spends a trial, global evaluation gate first. Traverse curvature pairs newest-to-oldest then oldest-to-newest, keep the ring unchanged on nonpositive rounded curvature, validate positive finite rho/gamma before commit. Ordinary dots use Neumaier; restart whole original expression on range hazards via big.Rat with one final RN-even rounding. No implicit FMA, scale floor, default Plan or restart. Convergence is the computed infinity norm, not model validity; all failures return nil. `IsNil` tests pointer presence; accessors copy. Read [charter](optim/lbfgs/doc.go), [guide](docs/LBFGS.md) and [regression comparison](examples/optimizer_regression.go).

### Execution: deterministic feasibility and witnesses (1)

- **`sweep`:** Canonical Compute and explicit side/limit/budget facades; no default participation. Use full side counts from Metrics, never K; guard positive signed tick before unsigned conversion. Independently floor q*B/10000 via quotient/remainder, no carry across ranks; wide product and sum below 2^127. Check price before budget even for zero capacity, Filled immediately, EndOfBook on exact final-rank exhaustion with remainder. Original best anchors CostFromBest, no extra spread; zero-taken has nil prices/Parts and non-nil zero nominal. Result is detached; IsNil is pointer-only, shallow copies alias. Preserve both error classes, bounded cancellation and two-pass consistency. Do not add test-only exports or treat Part as confirmed Fill. Read [charter](execution/sweep/doc.go) and [guide](docs/SWEEP.md).

## Documentation parity and AI-generated changes

Keep the package `doc.go`, adjacent per-symbol GoDoc, uppercase guide, examples,
tests and benchmark claims synchronized. Cross-package changes also update
README, Tutorial, FAQ, root `doc.go`, `llms.txt` and this file as appropriate.
README explains purpose/composition; Tutorial teaches; FAQ diagnoses; root
GoDoc summarizes; llms.txt indexes; AGENTS protects implementation contracts.
Preserve unrelated examples and existing anchors. Diagrams distinguish actual
imports from caller-side data composition.

Before accepting AI-generated code, check every symbol and import against the
selected revision, math and edge cases against independent evidence, error
identity and state/ownership laws against the owning contract, and test/lint
claims against actual output. Do not publish a proposed API or partial model as
implemented/approved. Keep private credentials and application-specific source
records out of public fixtures and documentation.
