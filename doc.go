// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package main documents lvlath, a deterministic pure-Go algorithm library for
// graph and continuous optimization, dense numerical algebra, time series, fitted models,
// stochastic computation, econometrics, indicators, sequential change detection, market structure, static execution feasibility, paired forecast evaluation and risk.
// This is a repository overview, not a re-exporting facade. Import the owning
// subpackage under github.com/lvlath/go. The selected go.mod defines the minimum
// toolchain (Go 1.23.4 at the reviewed revision). Core and matrix own independent
// foundational representations. The catalog contains 74 packages; eleven navigation
// families are actual domain directories, not dependency layers or facade
// packages. From v1, import github.com/lvlath/go/<family>/<package>.
// The module path is unchanged; see docs/MIGRATION_V1.md for the old paths.
//
// # Error model and invariants
//
// Use errors.Is for package-level sentinel classes. Numeric domains differ: graph
// weights are finite; a real zero, absent edge, known unreachable +Inf, arithmetic
// overflow and invalid data are distinct. A false readiness mask is not a zero
// measurement. IsNil reports pointer presence where documented, not correctness.
// Check error before consuming result data; use partial/diagnostic/incumbent
// artifacts only under their explicit package contracts. Preserve validation order,
// stable tie rules, caller ownership and cancellation behavior.
//
// # Determinism and numerics
//
// Fixed iteration and reduction order, explicit policy and versioned random
// streams support reproducibility within the documented numeric environment.
// Exact represented-input arithmetic and approximate numerics are different laws;
// use independent oracles, not a global epsilon. Graph locks do not establish
// whole-run snapshot isolation. Immutable models can be shared under stable-input
// contracts; mutable streams, accumulators and RNG instances have one owner.
// Training parameters remain frozen during inference. Timestamps, source revisions,
// durable cursors, authentication and policy remain with callers; structural state
// validation and a public fingerprint do not authenticate history.
//
// # Package overview (balanced highlights)
//
// Topology, paths, capacity and discrete optimization (10 packages)
//
//   - core: Graph topology, stable IDs, explicit orientation and weight policy.
//   - builder: Deterministic graph and numeric fixtures.
//   - gridgraph: Lattice components, bridge conversions and graph adaptation.
//   - bfs: Minimum hop traversal and weak components.
//   - dfs: Finish-order forests, cycle witnesses and topological order.
//   - dijkstra: SSSP and target Dijkstra, bidirectional, consistent A* and balanced bidirectional
//     A*.
//   - mst: Prim/Kruskal MST or MSF; terminal Steiner approximation and tree-covering walk.
//   - flow: Maximum flow with residual and min-cut artifacts.
//   - match: Minimum-weight perfect matching on selected even matrix subset.
//   - tsp: Exact/approximate Hamiltonian tours and local improvement.
//
// Dense algebra and numerical statistics (3 packages)
//
//   - matrix: Dense algebra, graph adapters, APSP, reusable factors and economy SVD.
//   - stats: Scalar moments and immutable fitted scaling.
//   - information: Equal-weight discrete Jensen-Shannon divergence, exact masses and per-bin evidence.
//
// Time, features and alignment (11 packages)
//
//   - series: Exact timestamp grids, causal returns/lags and window ranges.
//   - asof: Causal event/availability alignment, revision precedence and exact evidence age.
//   - clockbounds: Conservative remote-minus-local clock-offset envelopes with explicit cutoff,
//     exact drift, original witnesses and detached scalar evidence.
//   - acf: Fixed-window sample autocorrelation.
//   - pacf: Common-n Durbin-Levinson partial correlations.
//   - paa: Fractional PAA using overlap-weighted segment means.
//   - sax: Immutable symbolic representation and compatible Euclidean MINDIST.
//   - dtw: Scalar, cost-matrix and multivariate alignment; bounded alignment and exact fixed-
//     length squared top-K.
//   - tfsax: Research audit of exact absolute-cost DTW versus classical SAX shortlist.
//   - pivots: Strict local extrema, two-index causality and masked stream replay.
//   - cusum: Correctly rounded two-sided mean-shift alarms, fixed baseline and
//     transactional scalar, batch and chunk continuation.
//
// Fitted models and recurrent inference (8 packages)
//
//   - ols: Full-rank linear least squares through pivoted QR.
//   - ridge: Positive-lambda regression via augmented QR.
//   - logistic: L2-regularized binary probabilities with explicit balanced intercept prior.
//   - gbdt: Deterministic shallow histogram-based binary logistic trees.
//   - isotonic: Exact weighted nondecreasing binary calibration of frozen scores.
//   - conformal: Conservative split-conformal regression intervals with exact rank and outward bounds.
//   - pca: Fitted covariance-eigen projection and reconstruction.
//   - lstm: Frozen single-layer IFGO recurrent inference.
//
// Stochastic computation and resampling (5 packages)
//
//   - rng: Versioned logical-path deterministic streams.
//   - bootstrap: Dependent-data block-index replicates.
//   - montecarlo: Bounded parallel vector sampling with ordered reduction and optional quantiles.
//   - gbm: Exact-in-distribution lognormal path endpoints.
//   - jumpdiffusion: Merton compound-Poisson jump diffusion.
//
// Hidden regimes and econometrics (5 packages)
//
//   - hmm: Categorical/diagonal-Gaussian hidden states, filtering, smoothing, decoding and
//     learning.
//   - arima: Fixed-order conditional nonseasonal Gaussian model and anchored forecasts.
//   - gjrgarch: Asymmetric causal conditional variance and QMLE.
//   - rv: Exact rolling realized and bipower variation on scheduled return grids.
//   - kalman: Causal linear state transition, masked innovations and Joseph covariance.
//
// Trend, momentum, range and candle volume (11 packages)
//
//   - ema: Exact affine exponential average with explicit seed and continuation.
//   - rsi: Wilder momentum with causal readiness and recoverable streaming.
//   - divergence: Causal confirmed price/feature extrema matching and geometric evidence.
//   - macd: SMA-seeded fast/slow momentum and signal/histogram.
//   - atr: True Range and Wilder smoothing.
//   - bbands: Current-inclusive exact centered Bollinger bands and derived ratios.
//   - keltner: EMA(close) plus Wilder ATR channels.
//   - donchian: Observed rolling extrema with include/exclude-current policy.
//   - mfi: Rolling compensated typical-price volume flow.
//   - obv: Cumulative signed current-bar base volume.
//   - ad: Chaikin close-location weighted volume.
//
// Market structure and execution evidence (9 packages)
//
//   - vwap: Exact anchored price-volume mean.
//   - cvd: Exact signed/unknown volume prefixes of preclassified trades.
//   - volumeprofile: Exact execution histogram on signed price ticks and unsigned lots.
//   - orderbook: Complete admitted L1/L2 snapshots, exact quote/depth metrics and immutable rank reads.
//   - impact: Exact filled price cost, horizon midpoint move and markout on confirmed ledgers.
//   - sessionlevels: Previous completed session High/Low/final Close.
//   - fvg: Causal three-bar geometric price gaps.
//   - doubleturn: Exact consecutive-pivot geometry, strictly later neckline crossings and recoverable masked close streams.
//   - candleshape: Correctly rounded closed OHLC body/shadow proportions, exact direction,
//     distinct presence/defined flags and row/column batch results.
//
// Evaluation: risk, realized performance and forecast quality (10 packages)
//
//   - drawdown: Sampled equity depth and one exact maximum episode.
//   - sharpe: Matched-period excess-return mean divided by standard deviation.
//   - sortino: Target-relative mean divided by downside deviation.
//   - profitfactor: Exact gross positive/net-negative trade totals and ratio.
//   - tailrisk: Exact empirical integer VaR, rational ES and atomic boundary mass;
//     Compute is canonical, Compute95 and Compute99 retain the full report.
//   - pairedloss: Exact paired forecast losses and coverage, detached trace or bounded summary,
//     transactional AddRows, exact Merge and PLL1 continuation.
//   - walkforward: Chronological three-way admission, predetermined risk purge,
//     embargo, independent issue and mature-target masks.
//   - forecastscore: Exact paired binary Brier and signed Gain, independent
//     reliability histograms and ECE on the original-index common cohort.
//   - firstpassage: First proven competing predicate on a sampled grid, six distinct
//     outcomes, original witness index and maximum prefix availability.
//   - competingrisk: Aalen-Johansen two-cause cohort incidence with right censoring.
//
// Continuous numerical optimization (1 package)
//
//   - lbfgs: Limited-memory BFGS for a fixed smooth unconstrained objective and
//     complete analytic gradient, with explicit Plan and strong Wolfe search.
//
// Execution: deterministic feasibility and witnesses (1 package)
//
//   - sweep: Full-side static order book evaluation, exact integer nominal,
//     rational VWAP and adverse cost, original-rank parts and explicit stop.
//
// # Performance and trade-offs (concise, per area)
//
// Complexity includes the selected representation, preparation, requested artifacts
// and numeric policy; these summaries are not universal timing guarantees.
//
// Topology, paths, capacity and discrete optimization
//
//   - core: Sorted publication and cloning have costs; keep topology stable throughout algorithms.
//   - builder: Separate fixture creation from measured kernels; generated graph size determines
//     setup and storage.
//   - gridgraph: For W by H cells and d neighbors, component/expansion work is O(W H d), with O(W H)
//     workspace; graph conversion also stores edges.
//   - bfs: Linear traversal O(V+E) before ordering, filters, hooks and publication costs.
//   - dfs: Linear traversal O(V+E), excluding graph-ordering and hook overhead; account for
//     traversal state.
//   - dijkstra: Priority-queue work plus validation, sorted graph reads, snapshot and exact-key
//     arithmetic; target methods do not promise a universal speedup.
//   - mst: Kruskal O(E log E+E alpha(V)); edge-frontier Prim O(E log E). Steiner includes terminal
//     routing/closure and expansion; walking depends on tree size.
//   - flow: Algorithm-dependent augmentation and residual construction; Edmonds-Karp O(V E^2), Dinic
//     O(V^2 E) general textbook bounds for effective networks, excluding adapters.
//   - match: Account for input/subset validation and copies plus the selected engine; exact and
//     greedy workloads differ.
//   - tsp: Held-Karp O(n^2 2^n) time, exponential memory; branch-and-bound remains exponential in
//     worst case; local search is bounded by its policy.
//
// Dense algebra and numerical statistics
//
//   - matrix: Dense O(R C) storage; Floyd-Warshall O(V^3); factor construction, basis-solve
//     conditioning and residuals cost more than repeated triangular solves. Economy SVD depends on
//     sweeps and min/max dimensions.
//   - stats: Linear observations; merge cost depends on fixed state; feature fit/transform scans
//     rows by columns.
//   - information: O(k) time, O(1) scratch beyond one O(k) contribution slice; explicit bin budget.
//
// Time, features and alignment
//
//   - series: Linear validation/transforms and owning aligned outputs; number of explicit windows
//     depends on stride/length.
//   - asof: O(n+q) complete validation and prefix maximum; O(1) working space beyond
//     detached O(q) matches. JoinAt is for one cutoff, not a repeated batch scan.
//   - clockbounds: O(n) time in two original-order scans and O(1) fixed-width scratch;
//     independent EstimateAt calls repeat the complete canonical calculation.
//   - acf: O(n(m+1)) time and O(n+m) additional storage for maximum lag m.
//   - pacf: Direct lag products O(n(m+1)) plus O(m^2) recursion; no FFT assumption.
//   - paa: Overlap traversal rather than an all-pairs matrix; output size w, arithmetic cost
//     includes exact accumulation.
//   - sax: Compression plus threshold lookup and O(w) word comparison; indexing/refinement are
//     separate application costs.
//   - dtw: General O(n m) DP work (window may reduce visited cells), multivariate local cost adds
//     feature work; rolling rows vs full path/matrix storage; top-K cost depends on candidates and
//     certified pruning.
//   - tfsax: Full exact scan is the reference; shortlist adds encoding/ranking plus DTW refinement.
//     Compare on frozen plans and workloads.
//   - cusum: O(1) Push time/workspace for binary64; bounded 35-word fallback, no heap
//     allocation on success. O(n) batch time and O(e+1) event/output space; Clone O(e+1).
//   - pivots: O(n+e) batch, O(min(W,n)) auxiliary and O(e) owning output; amortized
//     O(1) Push, O(W) worst-case; snapshot and restore O(len(Tail)).
//
// Fitted models and recurrent inference
//
//   - ols: Tall QR factor work plus diagnostics; prediction uses frozen coefficients, not another
//     fit.
//   - ridge: Augmented system increases rows by predictor count; measure construction, conditioning
//     and solves separately.
//   - logistic: O(E*n*d+I*m*d+n*d) ordinary training time and O((m+1)*d) scratch,
//     m=8; exceptional rational replay adds wide arithmetic. Predict uses O(d) ordinary time.
//   - gbdt: O(d*(n*log(n)+B)+T*(n*d*D+2^D*d*B)) fit, O(nd+n+dB+T*2^D) space;
//     prediction O(1+rows*(d+T*D)) includes full finite-feature admission.
//   - isotonic: O(n log n) fit, O(n) working space, O(B) retained; O(log B)
//     query plus bounded rational work only for strict linear gaps.
//   - conformal: O(n log n) fit, O(n) scratch, O(1) retained model; O(m) application,
//     O(m) finite output or O(1) unavailable output after complete validation.
//   - pca: Covariance formation and checked eigenspectrum dominate fit; inference scales with
//     retained components.
//   - lstm: Each active step evaluates four input/recurrent affine gates; optional sequence
//     retention costs B T H, with per-batch state B H.
//
// Stochastic computation and resampling
//
//   - rng: Constant-size stream state; fill work linear in draws, not a shared global RNG.
//   - bootstrap: Work/storage scale with requested index count; publish complete rows only.
//   - montecarlo: Per-path model work plus ordered vector reduction; retained samples/quantiles
//     require budgeted raw storage and sorting.
//   - gbm: Linear interval work/output; terminal facade need not retain every endpoint; model/RNG
//     costs explicit.
//   - jumpdiffusion: Linear grid traversal plus bounded Poisson work and normal draws; preserve RNG
//     consumption order.
//
// Hidden regimes and econometrics
//
//   - hmm: Dense transitions give O(T K^2) filtering/decoding work plus emissions; smoothing/EM
//     require history and iterations.
//   - arima: Fit depends on order, observations and optimizer; forecast horizon memory is linear,
//     not a dense covariance guarantee.
//   - gjrgarch: Linear filtering/horizon work; fit multiplies evaluation cost by optimizer work and
//     active-set checks.
//   - rv: O(n) time and detached output; up to 52 exact root bisections per ready row,
//     bounded wide scratch, no Window-sized history.
//   - kalman: Ordinary O(d^3+p^3+d^2*k+d*k^2+k^3) time, O(d^2+p^2+d*k) own float64
//     storage; matrix work and exceptional rational replay are separate.
//
// Trend, momentum, range and candle volume
//
//   - ema: Two linear batch passes, O(n) output, fixed 34-limb Push with no internal heap
//     allocation; snapshot serialization separate.
//   - rsi: Linear batch and fixed-state Push; no internal heap allocation in documented hot path.
//   - divergence: O(p+f) admission and matching, O(1) auxiliary space, O(min(p,f)) ledger capacity.
//   - macd: Linear batch, fixed-state streaming; no hidden history retention.
//   - atr: Linear batch, O(n) output; fixed 34-limb Push with no internal heap allocation; exact
//     unsigned seed continuation.
//   - bbands: O(n+max(0,n-P+1)*P) bounded-width operations, O(n) detached output,
//     O(1) bounded numeric scratch; exact interval/rational rounding allocates temporaries.
//   - keltner: O(n) time including fixed-width dependencies and validation, O(n) owning
//     output plus O(n) intermediate histories (25*n + 26*n raw slice bytes). No period-sized buffers.
//   - donchian: O(n) total, O(n) outputs and O(min(P,n)) rings; masked-only history allocates no
//     rings, single insert may pop O(P).
//   - mfi: Linear total window updates with periodic rebasing and O(P) rolling state where
//     allocated; owning O(n) batch output.
//   - obv: Linear batch, fixed-state Push with no internal heap allocation.
//   - ad: Linear batch and fixed-state streaming; no previous-close history needed.
//
// Market structure and execution evidence
//
//   - vwap: Two linear batch scans, O(n) output, fixed 67-limb Push with no internal heap
//     allocation; bounded decimal continuation.
//   - cvd: O(n) time and output (26*n bytes of channel payload), O(1) auxiliary state;
//     checked signed and unsigned accumulators, no per-record heap allocation on success.
//   - volumeprofile: O(n+B) time and O(B) output, B<=65536; two linear trade passes,
//     bounded histogram scans and O(1) auxiliary state. BinBounds is O(1).
//   - orderbook: O(nb+na+K) time, 16*(nb+na) owned level bytes (<=2 MiB);
//     Counts/Bid/Ask O(1) without allocation; fresh bounded-width rational Metrics O(1).
//   - impact: O(n) time and O(n) owning output, bounded wide-integer scratch O(1).
//   - sessionlevels: O(n+s) batch including validation, O(n) owning output, O(1) scalar
//     workspace; four independent output buffers, no per-session allocation.
//   - fvg: O(n) time, O(g+1) owning event storage and O(1) other workspace; directional
//     projections retain O(g+1) transient storage, g counts all canonical events. Clone O(g+1).
//   - doubleturn: O(n+e) batch, O(min(W,n)) auxiliary plus O(e+1) output; fixed outer
//     state, amortized O(1) Push over pivots; Snapshot/Restore O(1+len(Tail)).
//   - candleshape: O(1) scalar work on binary64 (bounded 33-limb fallback), O(n) batch
//     including admission and detached output, O(1) auxiliary; no column transposition.
//     Analyze adds a constant-size header; Clone is O(n).
//
// Evaluation: risk, realized performance and forecast quality
//
//   - drawdown: At most two linear scans, O(n) owning Depth and O(1) auxiliary space;
//     scalar projections delegate to the full batch and retain its transient output cost.
//   - sharpe: One O(n) paired scan, O(1) bounded-width workspace and output; exact integer moments,
//     rational normalization and root rounding have bit-dependent costs.
//   - sortino: One O(n) paired scan, O(1) bounded-width workspace and scalar result; exact lower
//     moments, shifts and rational-root rounding have bit-dependent costs.
//   - profitfactor: One O(n) scan and O(1) bounded workspace on fixed Go architectures;
//     exact integer accumulation, rational rounding and decimal formatting.
//   - tailrisk: O(n log n) integer ordering, 16n-byte work payload and bounded wide arithmetic;
//     scalar projections execute the full kernel and do not reduce workspace.
//   - pairedloss: O(n*W) batch time, W=34 fixed limbs; O(n+W) trace space or O(W)
//     summary/chunk space, fixed exact state and no retained rows.
//   - walkforward: One O(n) validation pass and one O(n) classification pass;
//     O(1) auxiliary space, 4n-byte detached Admission payload on supported gc targets.
//   - forecastscore: O(n+b) fixed-width work, O(b*W) private exact bits and
//     O(n+b) detached output; rational publication costs grow with occupied bins.
//   - firstpassage: O(n+1) time and O(1) auxiliary/output space; no dense calendar.
//   - competingrisk: O(n log n) time, O(n+m) space for n subjects and m times; At O(log m).
//
// Continuous numerical optimization
//
//   - lbfgs: Ordinary O((h+trials+1)*d) work per step plus objective work, with
//     h retained pairs bounded by History=m. Vector payload is bounded by
//     8*((2*m+8)*d+2*m) bytes; exact rational fallback and caller allocations
//     are separate. Initially stationary admission does not allocate history.
//
// Execution: deterministic feasibility and witnesses
//
//   - sweep: O(d) time for d checked ranks, O(k) owning positive parts;
//     two passes use one walk, O(1) bounded arithmetic state, at most 2 MiB
//     part payload on amd64, no slice allocation for zero parts.
//
// # Scope boundaries and known limitations
//
// Topology, paths, capacity and discrete optimization (10 packages)
//
//   - core: Finite stored weights; directed/undirected/mixed/multi/loops are separate
//     capabilities. Live structural aliases and locks are not whole-run snapshot isolation.
//   - builder: Check each constructor and preserve seed/shape; generators are not evidence of
//     algorithm correctness.
//   - gridgraph: Components are keyed by land value; ExpandIsland minimizes converted cells.
//     ToCoreGraph is a weighted full lattice, not a wall graph; use an unweighted view for hops.
//   - bfs: BFS rejects weighted graphs; use core.UnweightedView for hop queries without altering
//     costs. Visited is discovery; Order is processing; weak components are not SCCs.
//   - dfs: Cycle witness is not enumeration of all cycles; mixed-edge and DAG contracts differ.
//   - dijkstra: Separate unknown, unreachable, cutoff and overflow. Preserve original edge IDs and
//     effective orientation; no first-contact stop or universal epsilon tie law.
//   - mst: Finite negative weights can be valid for MST but not KMB; unique installed edge cost
//     and repeated passage cost differ. No global walk-optimum claim.
//   - flow: Capacity is not route cost. Epsilon defines effective capacity; parallel arcs
//     aggregate and undirected links are independent directed arcs. Partial results are not final
//     certificates.
//   - match: Exact-or-error Blossom; Greedy is explicit, not fallback. Pairs use original indices;
//     do not confuse matching with temporal motif search.
//   - tsp: Christofides 1.5 requires symmetric complete metric costs and exact matching.
//     Incumbent, exact solver, completion and proven optimum are different.
//
// Dense algebra and numerical statistics (3 packages)
//
//   - matrix: Preserve finite zero edges versus +Inf absence; metric closure is not topology.
//     Directed incidence omits self-loops. Legacy QR reconstructs QᵀR; pivoted QR has its own
//     contract. Check rank, residual, condition and convergence.
//   - stats: DDOF and constant-feature policy explicit; train-only fit. Exact mean and scaled
//     moments have separate numeric rules; no refit on holdout.
//   - information: Fixed aligned count dictionary, independent positive totals <= 2^53, exact wide
//     share comparison and compensated nats. Preserve zero versus absent, original scheduled
//     and common-ready counts; use matured scoring and frozen CUSUM at the caller, not JS alone
//     as an alarm or retraining instruction.
//
// Time, features and alignment (11 packages)
//
//   - series: No implicit interpolation or gap compression. Keep sample indices, masks, event
//     availability and source revisions separate.
//   - asof: Strict delivery keys differ from winner keys; invalid winners block earlier
//     versions. Preserve session and payload coordinates. IsNil tests pointer presence,
//     At tests cell existence, and Ready controls payload admission.
//   - clockbounds: One identified clock pair/epoch; reject every future delivery before
//     filtering. Exact wide endpoints, earliest ties, conflict before count. EstimateAt
//     replaces only the cutoff; no midpoint, implicit drift or historical recalibration.
//   - acf: Common-n versus lag-adjusted conventions differ; no automatic stationarity test,
//     clipping or causal-prefix claim.
//   - pacf: Nonpositive prediction variance is not silently repaired. Does not fit or select an
//     ARIMA model.
//   - paa: Every observation contributes; no integer-bin tail loss, arbitrary padding or caller-
//     hidden normalization.
//   - sax: Use matching encoder configuration and breakpoint policy; no certified generic DTW
//     lower bound.
//   - dtw: Cost, penalty, window and storage are explicit; certified exact search is a distinct
//     domain from general DTW. No automatic metric or SAX pruning guarantee.
//   - tfsax: Not a production trend-symbolic encoder; Complete and Exact differ. Retain research
//     provenance and measure recall against full truth.
//   - pivots: Full valid window; equal competing extrema suppress events. Decisions
//     must use KnownAt, not Index; gaps preserve indices, v1 snapshots preserve the suffix.
//   - cusum: Round the exact normalized quotient, then each complete ternary expression.
//     Freeze finite Options; reset both sums on event or gap. No onset estimate, posterior,
//     adaptive baseline or partial batch output; NewFromState validates structure, not history.
//
// Fitted models and recurrent inference (8 packages)
//
//   - ols: Explicit intercept/origin, no normal-equation inverse or hidden pseudoinverse.
//     Prediction uses frozen parameters.
//   - ridge: Penalty acts in declared optimization coordinates, not intercept. No silent lambda-
//     zero fallback.
//   - logistic: Normalize by real rows only, never penalize the intercept, preserve
//     the positive-label derivative -sigmoid(-z), and reject an unanchored single class.
//     Fit preprocessing on matured training rows; probabilities may round to endpoints.
//   - gbdt: Train-only observed cuts, exact threshold equality left, separate parent,
//     prefix and suffix compensation, strict gain and exact ties. No partial fit,
//     test stopping, missing-value fill, or interpretation of unknown outcomes as zero.
//   - isotonic: Group equal scores before exact PAVA; merge equal fractions, not
//     rounded probabilities. Preserve explicit gap/boundary policies, Outside,
//     detached support, and a calibration cohort distinct from final evaluation.
//   - conformal: Freeze the predictor, use a separate mature calibration cohort, and
//     select the exact uint64 rank. Never narrow base bounds or round endpoints inward.
//     Rank=n+1 is unavailable, not the largest residual; ErrNumeric returns nil.
//     Marginal coverage under exchangeability is not conditional or selected coverage.
//   - pca: Freeze basis/center/scale; compare repeated-eigenvalue subspaces. Do not advertise
//     ThinSVD without an implemented contract.
//   - lstm: No training or prediction head; preserve gate order, mask behavior and compatible
//     Hidden/Cell state.
//
// Stochastic computation and resampling (5 packages)
//
//   - rng: One owner per mutable stream; preserve draw order and spare state. Not cryptographic
//     randomness.
//   - bootstrap: Indices are not confidence intervals; keep paired data and complete rows. Budget
//     and path identity explicit.
//   - montecarlo: Sampler owns the model and payoff. Logical index, not worker, selects RNG.
//     Partial prefix is not complete quantile evidence.
//   - gbm: Explicit elapsed time, finite positive initial state, no implicit calibration or
//     annualization. Sigma zero consumes no entropy.
//   - jumpdiffusion: Arithmetic jump compensator, exact bounded Poisson count policy, no Gaussian
//     fallback; zero intensity follows GBM.
//
// Hidden regimes and econometrics (5 packages)
//
//   - hmm: Filter is causal; smoothing and full Viterbi are retrospective. Keep independent
//     training sequences and support constraints.
//   - arima: Explicit differencing, burn-in and Schur policy; no automatic order selection or
//     parameter-uncertainty guarantee.
//   - gjrgarch: Variance for return t is set before observing it; stationarity and convergence
//     matter. Variance is not VaR.
//   - rv: Keep Gap/Warmup distinct from measured zeros. Round the exact root and excess
//     independently; never add observed variation to the same conditional variance estimate.
//   - kalman: Full R must pass SPD even when no channels are available; never replace Joseph
//     with a subtractive update or add jitter. Snapshot requires external model identity.
//
// Trend, momentum, range and candle volume (11 packages)
//
//   - ema: SMA versus First readiness differs. Do not substitute rounded-alpha or MACD recurrence.
//   - rsi: Period counts changes, not bars. Preserve flat-price convention and failed-update
//     state.
//   - divergence: Use actual AvailableAt, not Index or mathematical confirmation. Match only
//     within one continuous original-row session, retire features and reset missed same-kind
//     chains. Strict thresholds and both finite differences precede publication.
//     MatchEvents/MatchLatestEvent project full Match; LatestEvent is a nil-safe history query.
//   - macd: Signal consumes ready Line values, not warmup zero; signed results and separate masks.
//     Not EMA's exact affine ABI.
//   - atr: Prior close and independent TR readiness; exact seed continuation. Finite signed OHLC
//     geometry is required.
//   - bbands: DDOF 0/1, P>DDOF and positive multiplier. PercentB uses exact positive variance;
//     Bandwidth uses exact positive mean. Independent masks, batch-only; no rounded-band ratio
//     substitution.
//   - keltner: Actual public EMA and ATR composition. Valid is conjunction; FMA rounds bands once
//     from published dependency values. Batch-only; do not replace with typical-price EMA.
//   - donchian: Exclude-current is prior range. Latest equal extrema bits, exact midpoint, bounded
//     ring storage. Batch-only.
//   - mfi: Period counts transitions; zero volume keeps a slot. Canonical typical-price rounding
//     and complete ring/compensation replay.
//   - obv: First bar zero, prior-close direction; compensated state. No implicit reset by
//     calendar.
//   - ad: First bar contributes, flat bar zero. Avoid overflowing naive intermediate expressions;
//     not OBV's seed law.
//
// Market structure and execution evidence (9 packages)
//
//   - vwap: Explicit resets, positive-weight readiness; retain exact weighted sums. No implicit
//     session calendar or standard-deviation bands.
//   - cvd: Integer quantity units, explicit Method/reset/UnknownPolicy; Complete concerns unknown
//     volume, not feed completeness. No classifier, absorption proof, stream or snapshot.
//   - volumeprofile: Half-open grid; lowest-index POC tie; contiguous VA grows adjacent left on
//     ties until ceil(total*BPS/10000). No-volume status, no OHLCV-inferred fills.
//   - orderbook: Positive ticks/lots, full sides checked before prefix carries, explicit K;
//     AnalyzeL1 never reconstructs L2. WeightedMid uses only best lots, not learned micro-price.
//     Source sequence and availability are external; IsNil is not initialization.
//   - impact: Explicit horizon/age/cut; complete admission before exact double-tick arithmetic.
//     CostAll weights all filled lots; matched means use one common MatchedLots denominator.
//     Pending/Missing retain Cost; no malformed quote is masked. At deep-copies numbers.
//   - sessionlevels: Caller-supplied adjacent half-open intervals and completion. No calendar or
//     current-session overlay. Earliest equal extrema retain bits; first session unready.
//   - fvg: Confirm at third bar, exact width threshold, finite endpoints. No lifecycle, future
//     fill probability or trade action; touching is not gap.
//   - doubleturn: Uses consecutive pivot emissions and exact geometry. Only a strict later close
//     crossing within MaxWait emits; a touch, early crossing or provisional pivot does not.
//     Older candidate first, new qualifying candidate second; masks clear both layers.
//   - candleshape: Finite signed closed OHLC; independent nearest-even ratios, exact
//     direction even when Body rounds to zero. Masked payload unread, flat valid but
//     undefined; no warm-up, partial batch, threshold policy or trend inference.
//
// Evaluation: risk, realized performance and forecast quality (10 packages)
//
//   - drawdown: Positive initial equity, nonnegative later; exact ties, first peak/earliest
//     trough, recovery or -1. Rounded depth=1 need not mean zero equity. Batch only.
//   - sharpe: DDOF explicit; fewer than two pairs or zero variance undefined (status, no error).
//     Conditional sqrt(K) annualization assumes IID scaling, no implicit funding or calendars.
//   - sortino: Use actual target-relative denominator convention; no-loss/insufficient statuses
//     are not profitable infinite scores. Explicit annualization assumptions.
//   - profitfactor: Integer net P/L units, preserve MinInt64 magnitude. No trades/no losses yield
//     undefined status, not infinity; no hidden fee calculation.
//   - tailrisk: Positive losses, rational confidence, preserved boundary ties and exact ES evidence.
//     Empty success is undefined; errors return Result{}. Check definition even for projections.
//     Compare exact rational ES to integer limits; never infer sample adequacy from Defined.
//   - pairedloss: Both losses use the same three-way mask; Gain is not rounded MAE
//     subtraction. Row range and summary range differ. One owner, disjoint folds,
//     no automatic join, model training, inference or source authentication.
//   - walkforward: Explicit nonempty signed-time periods, optional gaps and strict (Issue, Key)
//     order; an early outcome or later embargo cannot extend the risk/maturity cutoff.
//     No scheduling, feature/model fitting or source authentication; no partial output.
//   - forecastscore: All available probabilities validated independently; exact
//     represented-value bin assignment, Gain and ECE before rounding, positive
//     zero publication. No fitting, ranking, implicit reference or merge state.
//   - firstpassage: Full validation before prefix scanning; gaps, final loss and
//     simultaneous events are distinct; no stop priority, signed overflow or filling.
//   - competingrisk: shared pre-event survival/risk; censors leave after events; no extrapolation.
//
// Continuous numerical optimization (1 package)
//
//   - lbfgs: Success is computed gradient infinity-norm stationarity, not
//     proof of minimum or model quality. Fixed objective and complete gradient,
//     explicit Plan, oriented zoom, checked range fallback and no partial result.
//     Point and Gradient copy; IsNil tests pointer presence only.
//
// Execution: deterministic feasibility and witnesses (1 package)
//
//   - sweep: Buy asks ascending, Sell bids descending, full ranks beyond K.
//     Explicit BPS floor independently per rank, price before affordability;
//     Filled before partial-level budget stop, exact final-level exhaustion is
//     EndOfBook with a remainder. Exact 127-bit nominal; nil prices for zero taken.
//     IsNil tests identity only; modeled parts are not confirmed fills.
//
// # Choosing inputs for composition
//
// A topology, dense cost matrix, time series, feature matrix, executed-volume
// tape and accounting ledger answer different mathematical questions. Compose
// them only through explicit domain adapters. BFS requires an unweighted graph;
// core.UnweightedView preserves topology while discarding weights in its copy.
// Matrix incidence and adjacency have different loop and parallel-edge policies.
// Time-series outputs keep the input indices and masks; consume only rows whose
// required inputs are ready and actually available. Fit transformations on
// training data and reuse them unchanged. Compare forecasts with matched matured
// outcomes, not with PnL, drawdown or other unrelated accounting measures.
//
// # Decision-time and outcome artifacts
//
// ClockBounds bounds uncertain remote offsets before caller-side full-interval freshness
// admission. The caller owns source identity, epoch, actual availability and extra drift.
// No exact local event time or trading permission follows from Bounded.
//
// ASOF selects a source index/status before Series validates a grid or transforms
// contiguous ready runs. WalkForward admits issue-time inputs independently from
// mature targets; fixed exclusive risk is not shortened by early events. Logistic
// and GBDT freeze predictions before Isotonic fits a separate mature calibration
// cohort. Conformal expands regression bounds, not binary probabilities.
// FirstPassage label validity is distinct from CompetingRisk inclusive censor
// admission. ForecastScore and PairedLoss require common target cohorts; neither
// measures realized profitability. OrderBook and Sweep provide displayed/modelled
// liquidity, whereas Impact consumes confirmed fills and eligible due-time marks.
// TailRisk uses comparable integer losses with exact boundary mass. RV is observed
// variability; Kalman prior and GJR-GARCH variance refer to pre-observation
// forecasts. Information and CUSUM diagnose distinct evidence, not causes.
// See docs/PACKAGE_COMPOSITION.md for the complete set of caller adapters.
// Keep event, availability, issue, fixed risk endpoint and label clocks distinct.
// Binary probability fitting, Isotonic calibration, Conformal regression
// intervals and cohort competing-risk incidence are different objectives.
// An early event cannot shorten a predeclared evaluation risk endpoint.
// Displayed depth, modeled sweep, confirmed execution, matched markout and
// realized accounting are distinct artifacts. Undefined values are not zeros.
// Mathematical and numerical correctness do not establish statistical adequacy
// or authorize deployment. See docs/PACKAGE_COMPOSITION.md for caller-side
// adapters and docs/README.md for version-specific owning charters.
// Keep event, availability, issue, fixed risk endpoint and label clocks distinct.
// Binary probability fitting, Isotonic calibration, Conformal regression
// intervals and cohort competing-risk incidence are different objectives.
// An early event cannot shorten a predeclared evaluation risk endpoint.
// Displayed depth, modeled sweep, confirmed execution, matched markout and
// realized accounting are distinct artifacts. Undefined values are not zeros.
// Mathematical and numerical correctness do not establish statistical adequacy
// or authorize deployment. See docs/PACKAGE_COMPOSITION.md for caller-side
// adapters and docs/README.md for version-specific owning charters.
//
// # Streaming continuation and causal composition
//
// EMA, ATR and VWAP retain exact bounded arithmetic state; RSI, MACD, MFI, OBV
// and A/D have their own batch/stream parity and checkpoint formats. Never share
// a checkpoint parser across numerical ABIs. Keep the authenticated source cursor,
// configuration and revision with numeric continuation. A rejected update must
// not commit state where the package promises atomicity. RNG and Monte Carlo
// preserve logical path identity and canonical reduction, not worker identity.
// Pivots retains a valid suffix; doubleturn also retains the previous close,
// consecutive FIFO and optional active candidate. Restore under identical options
// and authenticated source/cursor; do not reconstruct from a truncated tail.
// CUSUM retains v1 Options, absolute Next and both rounded nonnegative sums.
// Analyze returns Events and Final; PushBatch commits a complete chunk or nothing.
// Restore checks the existing configuration; NewFromState uses the saved options.
// Neither verifies source or commits external delivery; preserve the output cursor.
// PairedLoss retains exact model/base sums and independent counts. AddRows
// commits a complete chunk or nothing; Merge requires disjoint target identities.
// PLL1 is a structural 586-byte checkpoint, not an authenticated source cursor.
// HMM filtering and LSTM chunks retain model-identified state; retrospective
// smoothing and training are not live features.
//
// Batch-only windows and event detectors (Donchian, BBands, Keltner, prior-session
// levels, FVG, CVD, VolumeProfile) need explicit recomputation or admitted overlap
// as their contract requires. Keltner has no stream even though its dependencies
// do. Drawdown depth is prefix invariant on admitted history; its final episode
// is retrospective. Sharpe, Sortino and Profit Factor describe a complete cohort,
// not a stateful signal. CandleShape has no carry or snapshot: independent admitted
// chunks concatenate to the full morphology result. Keep source revision and index
// externally. Never equate readiness, classifier completeness, a
// snapshot or model fingerprint with source availability or authenticity.
//
// # Composition acceptance and evidence
//
// A composed pipeline must preserve the source domain, original identity, and
// alignment. A weighted graph may be projected to an unweighted hop view without
// changing its edge IDs; an incidence column is an effective algebraic edge,
// not necessarily one original graph edge (directed loops cancel). Validate the
// effective matrix domain before comparing a cost closure to a shortest path.
// Independent optimizers may share inputs without sharing a numeric kernel.
// lbfgs, ridge and matrix can compare one origin-constrained quadratic objective;
// the caller owns the common design, regularization, residual and model identity.
// logistic imports lbfgs for its fixed binary mean-loss objective; its frozen
// probabilities reach forecastscore only through a caller-owned matured-cohort adapter.
// gbdt has no direct algorithm imports; fit it independently and compare its frozen
// probabilities with logistic on the same mature indices.
// isotonic also has no direct algorithm imports; fit its map on a later disjoint
// calibration cohort and freeze it before forecastscore evaluation. Forecastscore
// reports Brier/Gain/ECE, not strict log loss, which remains caller-side.
// conformal has no direct algorithm imports; a caller joins frozen regression forecasts
// and mature calibration targets, then applies the immutable radius to future forecasts.
// Keep interval coverage, width, missingness, policy selection and execution separate.
// divergence directly imports timeseries/pivots for confirmed extrema. Independent price/feature
// detection, availability alignment, session segmentation and policy decisions are caller-side;
// RSI/ASOF are not dependencies of the matching kernel.
//
// Temporal features are not interchangeable. Exact seeds and stateful recurrence
// belong to their owning package; a rounded seed average cannot reconstruct an
// unfinished exact EMA or ATR state. VWAP retains independent weight/product
// sums. Current-inclusive range and dispersion channels become available only
// after their observations finalize; a prior range or previous completed-session
// reference has a different information set. Intersect masks only after joining
// compatible indices, provenance and units. Use an earlier ready threshold for
// pre-observation rules. Doubleturn's actual dependency is pivots; join its sparse
// events at BreakAt, not at C.Index or GeometryKnownAt, and retain actual availability.
// CandleShape is independent of these detectors; gate on Valid and Defined at
// final OHLC availability, then join original indices and actual release times.
// Prepare complete feature windows for DTW; do not compact missing rows or treat
// a morphology candidate as a prediction. Compare losses on matched matured labels.
// For CUSUM feed aligned closed-bar returns or matched matured losses with a
// frozen earlier baseline; a return across a missing price is unavailable.
// Join Event.Index at actual availability, not an inferred onset. Both sums
// reset on false masks, so do not compact gaps. Independent alarms are not
// proof of a reversal or forecast degradation cause.
// WalkForward assigns chronological roles and admits issue independently of score.
// Keep only Role/CanIssue on the issue path; fit and calibrate on their own matured
// periods, then freeze Test forecasts. Attach final labels in a separate audit;
// use Test/CanScore and independent forecast masks without compacting original slots.
// PairedLoss compares both forecasts on identical matured targets with exact Gain.
// Its RowDelta/Paired may feed caller-side block resampling or frozen CUSUM;
// preserve original fold boundaries and gaps. A mean interval is not confidence
// in an individual forecast; forecast accuracy is not execution evidence.
// ForecastScore evaluates two frozen binary probabilities on the same mature
// cohort. Keep an earlier-period reference and a zero stress comparator on
// identical Included masks. ECE is partition-dependent; replay original rows
// for pooled evidence rather than averaging rounded reports.
// FirstPassage supplies a binary label and its proof availability only when valid.
// Adapt inclusive End to checked End+1 for WalkForward; retain the fixed risk
// horizon and all six outcome counts. Never train on the earlier event time.
// CompetingRisk consumes a normalized mature cohort with inclusive censor durations;
// do not use binary score admission to discard right-censored subjects.
// A completed close is not an execution price. A snapshot does not authenticate
// the caller's feed.
//
// Keep supervised and unsupervised training artifacts frozen for holdout rows;
// HMM smoothing is retrospective, while filtering is causal. LSTM has no fitted
// prediction head and must preserve independent sequence lengths. ACF and PACF
// are fixed-window diagnostics, not automatic ARIMA estimators. Bootstrap is an
// index generator, and Monte Carlo reduces admitted completed model samples, not
// a hidden calibration or price-path engine. Model release belongs to callers.
//
// Descriptive executed-volume channels cannot reconstruct missing aggressor
// labels. Risk metrics consume different ledger artifacts: sampled equity,
// matched return/funding or target pairs, and settled monetary outcomes. Keep
// exact witnesses, undefined statuses and conditional scaling intact. A metric
// does not prove that data were available or a strategy was executable.
//
// Standalone scenarios under examples use explicit Go file lists, compare
// mathematical witnesses and output contracts, and are verified independently
// of package-local Go examples. A runnable example is evidence about its admitted
// fixture, not a universal speed or production correctness guarantee.
//
// # Where to go next
//
//   - README.md: public entry point, composition maps and quick starts.
//   - docs/README.md: owning package and guide index.
//   - docs/TUTORIAL.md: learning path and complete demonstrations.
//   - docs/FAQ_&_TIPS.md: failure diagnosis and practical recipes.
//   - examples/README.md: runnable self-verifying composite scenarios.
//   - docs/lvlath_UES.md: engineering and verification standard.
//   - AGENTS.md and llms.txt: implementation discipline and machine-oriented discovery.
package main
