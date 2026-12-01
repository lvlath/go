// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs implements deterministic depth-first traversal, deterministic cycle
// witness detection, and deterministic directed topological ordering over core.Graph.
//
// -----------------------------------------------------------------------------
// -- WHAT ---------------------------------------------------------------------
//
// dfs provides three algorithmic families with explicit convenience facades:
//
//   - DFS(g, startID, opts...)
//     Deterministic single-source depth-first traversal.
//
//   - Forest(g, opts...)
//     Deterministic full-graph DFS forest traversal across disconnected topology.
//
//   - DetectCycles(g)
//     Exact cyclicity detection and canonical vertex witnesses for directed,
//     undirected, and mixed graphs.
//
//   - DetectCyclesContext(ctx, g)
//     The same complete witness artifact with cooperative cancellation.
//
//   - HasCycle(g)
//     Boolean projection of the canonical detector; no boolean-only fast path.
//
//   - HasCycleContext(ctx, g)
//     The same summary under an explicit context.
//
//   - TopologicalSort(g, options...)
//     Deterministic DFS-based topological ordering for directed graphs.
//
//   - TopologicalSortContext(ctx, g)
//     Convenience wrapper for TopologicalSort with explicit cancellation context.
//
// Result is the public traversal artifact. It exposes:
//
//   - Order            - DFS finish order (post-order), not discovery order.
//   - Depth            - DFS-tree depth.
//   - Parent           - DFS-tree predecessor relation.
//   - Visited          - set of vertices actually entered by traversal.
//   - SkippedNeighbors - count of candidate neighbors rejected by FilterNeighbor.
//
// CycleDetectionResult is the public cycle-detection artifact. It exposes:
//
//   - HasCycle - exact cyclicity of a valid stable input graph on success.
//   - Cycles   - deterministic canonical witness-cycle set.
//
// The package is designed as a reusable algorithmic kernel for downstream graph
// analytics that require strict determinism, errors.Is-compatible failure handling,
// explicit witness contracts, and disciplined traversal semantics.
//
// -----------------------------------------------------------------------------
// -- WHY ----------------------------------------------------------------------
//
//   - Determinism First:
//     dfs preserves the graph's deterministic root and neighbor order instead of
//     inventing hidden sorting rules or accidental traversal tie-breaks.
//
//   - Post-Order Is a Public Contract:
//     Result.Order is authoritative finish order, which makes downstream uses
//     such as dependency unwinding, stack-safe teardown planning, and topo-style
//     reasoning reproducible and auditable.
//
//   - Witness Cycles Instead of Exhaustive Enumeration:
//     DetectCycles proves cyclicity and returns deterministic canonical witnesses
//     without exhaustive listing, whose output can grow exponentially.
//
//   - Strict Failure Governance:
//     Invalid options fail before traversal allocation, runtime failures preserve
//     sentinel-based classification, and DFS partial results remain usable where
//     mathematically safe.
//
//   - Practical Algorithm Surface:
//     Hooks, depth limits, filtering, forest traversal, cycle discovery, and topo
//     ordering are exposed as composable, deterministic package primitives rather
//     than ad-hoc snippets duplicated across downstream code.
//
// -----------------------------------------------------------------------------
// -- DOMAIN SCOPE -------------------------------------------------------------
//
// dfs is intentionally scoped to:
//
//   - deterministic single-source DFS,
//   - deterministic full-graph DFS forest traversal,
//   - exact cyclicity and deterministic vertex witnesses for directed, undirected,
//     and mixed multigraphs, including admitted loops and parallel edges,
//   - deterministic DFS-based topological ordering of directed dependency graphs.
//
// The package answers questions such as:
//
//   - “What is the deterministic DFS finish order from this start vertex?”
//   - “What DFS-tree parent and depth structure was constructed?”
//   - “Does this graph contain at least one cycle witness?”
//   - “Which canonical witness loops were discovered by the DFS-based method?”
//   - “What deterministic topological execution order satisfies this DAG?”
//
// -----------------------------------------------------------------------------
// -- NON-GOALS ----------------------------------------------------------------
//
// dfs is intentionally NOT:
//
//   - a graph storage or builder package,
//   - a shortest-path package,
//   - an exhaustive all-simple-cycles enumerator,
//   - a snapshot-isolated concurrent traversal engine.
//
// Consequences:
//
//   - DFS depth is DFS-tree depth, not shortest-hop or weighted distance.
//   - DetectCycles does not guarantee exhaustive enumeration of all mathematically
//     possible simple cycles.
//   - The package does not own graph topology and does not grow builder-style APIs.
//   - If the graph is mutated concurrently during traversal, correctness and
//     reproducibility are not guaranteed.
//
// -----------------------------------------------------------------------------
// -- DETERMINISM LAW ----------------------------------------------------------
//
// Determinism is a package-level contract.
//
//  1. Root ordering
//     DFS forest root selection follows:
//
//     g.Vertices()
//
//     as surfaced by core.Graph.
//
//  2. Neighbor ordering
//     DFS, DetectCycles, and TopologicalSort process candidate relations in the
//     exact order returned by:
//
//     g.Neighbors(id)
//
//     dfs itself does not inject hidden fallback sorting during neighbor traversal.
//     In mixed cycle detection, the first pass follows only undirected relations
//     and collects directed arcs in encounter order for the component quotient.
//
//  3. Finish-order semantics
//     Result.Order records finish order only.
//     It is appended when a vertex exits, not when it is discovered.
//
//  4. Cycle witness ordering
//     Witness cycles are canonicalized and deduplicated by exact token identity.
//     The final list is sorted by element-wise lexicographic vertex-sequence order.
//     The private collision-free encoding is never used as the output sort key.
//
//  5. Topological order
//     TopologicalSort is deterministic under deterministic graph root order,
//     neighbor order, and stable option policy.
//
// -----------------------------------------------------------------------------
// -- DFS SEMANTICS ------------------------------------------------------------
//
// DFS is a depth-first traversal that builds a DFS tree, or a DFS forest when
// full traversal is enabled.
//
// Public Result semantics:
//
//   - Order
//     Finish order (post-order).
//
//   - Depth
//     DFS-tree depth measured from the root of the current DFS tree.
//
//   - Parent
//     DFS-tree predecessor of each actually entered non-root vertex.
//
//   - Visited
//     Set of vertices actually entered by traversal.
//
//   - SkippedNeighbors
//     Count of candidate neighbor relations rejected by FilterNeighbor.
//
// Structural laws:
//
//   - DFS-tree roots have depth 0.
//   - DFS-tree roots never appear in Parent.
//   - Parent[v] is assigned only when v is actually entered as a child.
//   - Filtered or rejected neighbors do not acquire Parent entries.
//   - Order is authoritative only on successful completion.
//
// FullTraversal law:
//
//   - WithFullTraversal() converts single-tree DFS into a deterministic DFS forest.
//   - Each newly selected forest root starts with Depth[root] == 0.
//   - Parent remains absent for every forest root.
//
// -----------------------------------------------------------------------------
// -- PARTIAL RESULT CONTRACT --------------------------------------------------
//
// Once DFS execution begins, aborting runtime failures may return:
//
//   - partial *Result
//   - plus a non-nil error
//
// This applies to:
//
//   - context cancellation or deadline,
//   - neighbor enumeration failure,
//   - OnVisit failure,
//   - OnExit failure.
//
// Result interpretation under early stop:
//
//   - Visited, Depth, and Parent may contain partial but meaningful structural state.
//   - Order is not exposed as authoritative partial finish order.
//   - On aborting failures, Order may therefore be cleared to prevent downstream
//     consumers from treating incomplete finish order as mathematically valid output.
//
// -----------------------------------------------------------------------------
// -- CYCLE DETECTION CONTRACT -------------------------------------------------
//
// DetectCycles and DetectCyclesContext report exact cyclicity on a valid stable
// graph and return a deterministic set of canonical simple-cycle witnesses.
// The detector accepts weighted or unweighted topology; edge weights do not
// participate in cyclicity. Loops and parallel edges follow the admission policy
// of core.Graph. It is not an exhaustive simple-cycle or edge-ID enumerator.
//
// Witness validity law:
//
//   - A witness is a closed vertex sequence [v0, v1, ..., vk, v0].
//   - Interior vertices are distinct, and successive steps admit a realization
//     using distinct actual edges of the original graph.
//   - A directed edge may only be traversed From -> To; an undirected edge may
//     be traversed in either direction, but cannot be reused to close a cycle.
//   - A permitted self-loop yields [v,v]. Two distinct parallel undirected edges
//     yield [u,v,u]; one undirected edge alone is acyclic.
//   - HasCycle is true iff Cycles is non-empty on success. Acyclic success returns
//     a non-nil result with false and nil Cycles. Errors return nil results.
//
// Homogeneous and mixed topology law:
//
//   - For non-mixed graphs, one ordinary DFS visits the graph directly, using
//     Edge.ID to suppress only the actual undirected arrival edge.
//   - For mixed-enabled graphs, the first DFS uses undirected relations only.
//     It records undirected back-edge witnesses, builds a spanning forest of
//     undirected components, and collects all directed arcs at their sources.
//   - The second DFS inspects the directed component quotient. An arc inside a
//     component closes a cycle through that component's undirected tree path.
//     A quotient back-edge closes a directed cycle between distinct components.
//   - Every quotient witness is expanded using actual directed endpoints and
//     unique undirected tree paths before publication. The graph is cyclic iff
//     the undirected projection or directed component quotient is cyclic.
//   - The graph default directedness does not change the cycle relation in mixed
//     mode. Two graphs with identical explicit edges, stable IDs, and different
//     mixed defaults have the same witness output.
//
// Canonicalization and identity law:
//
//   - The open sequence is normalized by Booth minimal rotation.
//   - Reversal equivalence is allowed only when the recorded realization uses
//     exclusively undirected edges. Directed-containing paths retain orientation.
//   - Vertex identity is byte-exact, including embedded separators and arbitrary
//     non-empty strings supported by core. Length framing prevents key collisions.
//   - Equal canonical vertex sequences collapse, even when different parallel
//     edge occurrences realize them. The result does not expose edge IDs.
//   - Each retained witness is closed once and published in element-wise lexical
//     order. No canonicalization helper mutates borrowed backing storage.
//
// Cancellation and boolean projection:
//
//   - DetectCyclesContext validates g before ctx, rejects a nil context with
//     ErrOptionViolation, and observes cancellation at traversal and publication
//     checkpoints. Core calls and normalization/sorting are not preemptible.
//   - Failed or canceled audits publish no partial witnesses. HasCycleContext
//     returns false plus the original error; false is meaningful only on success.
//   - HasCycle and HasCycleContext reuse the complete witness kernel, including
//     its cost and failure protocol. Neither is an early-exit implementation.
//
// -----------------------------------------------------------------------------
// -- TOPOLOGICAL ORDERING CONTRACT --------------------------------------------
//
// TopologicalSort is defined for graph instances that satisfy the package's
// directed-graph policy check.
//
// Validation law:
//
//   - graph-policy rejection returns ErrGraphNotDirected.
//
// Ordering law:
//
//   - only directed outgoing relations contribute dependency constraints,
//
//   - the returned order must satisfy:
//
//     for every directed dependency u -> v,
//     index(u) < index(v)
//
// Cycle law:
//
//   - if a directed cycle is discovered during topological traversal,
//     TopologicalSort returns ErrCycleDetected.
//
// Mixed-edge law:
//
//   - after graph-policy acceptance, undirected relations do not contribute
//     dependency edges to the topological order.
//
// -----------------------------------------------------------------------------
// -- OPTIONS GOVERNANCE -------------------------------------------------------
//
// Options are explicit traversal policy inputs, not hidden mutable state.
//
// DFS option law:
//
//   - options are applied sequentially,
//   - last-writer-wins per field,
//   - invalid explicit option input fails before traversal working state is allocated.
//
// Public DFS option surface includes policy controls for:
//
//   - context cancellation,
//   - pre-order observation,
//   - post-order observation,
//   - inclusive depth limiting,
//   - neighbor filtering,
//   - full-graph forest traversal.
//
// Cycle detection accepts an explicit context through DetectCyclesContext or
// HasCycleContext. DFS traversal hooks, depth limits, and filters do not apply
// to whole-graph cyclicity detection.
//
// Topological sort uses a narrower option surface specialized for its needs.
// TopologicalSortContext exists as a convenience wrapper for explicit cancellation.
//
// -----------------------------------------------------------------------------
// -- ERROR GOVERNANCE ---------------------------------------------------------
//
// Exported package-level sentinels are the single source of truth for protocol
// matching. Callers must compare via errors.Is, never by string.
//
// Primary sentinels:
//
//   - ErrGraphNil
//   - ErrStartVertexNotFound
//   - ErrNeighborFetch
//   - ErrCycleDetected
//   - ErrGraphNotDirected
//   - ErrOptionViolation
//
// Runtime policy:
//
//   - invalid built-in options and nil explicit cycle contexts use ErrOptionViolation;
//     custom option errors retain their original identity,
//   - neighbor enumeration failures must preserve ErrNeighborFetch classification
//     while retaining the underlying cause through wrapping,
//   - context cancellation and deadline failures are propagated through the
//     standard context sentinels,
//   - hook failures are returned with wrapping so callers can preserve both
//     category and origin.
//
// -----------------------------------------------------------------------------
// -- CONCURRENCY & SNAPSHOT POLICY --------------------------------------------
//
// dfs reads the graph progressively during execution.
//
// Concurrency policy:
//
//   - concurrent reads through core are expected usage,
//   - concurrent topology mutation or modification of published edge records
//     during any traversal or cycle audit is unsupported,
//   - the package does not materialize a global immutable traversal snapshot
//     before execution.
//
// In other words:
//
//   - if callers need reproducible traversal, the graph must be treated as
//     read-only for the duration of the call. No package-level lock creates a
//     global snapshot: DFS-based operations perform progressive core reads,
//     and require external topology stability for correctness.
//   - Per-invocation working maps, slices, and quotient structures are isolated;
//     concurrent independent reads are supported on a stable graph.
//
// -----------------------------------------------------------------------------
// -- RESULT OWNERSHIP ---------------------------------------------------------
//
// Returned result slices and maps belong to the caller after the function returns.
//
// Ownership law:
//
//   - dfs does not retain caller-visible result containers for background mutation,
//   - callers may read, copy, or transform returned results after the call,
//   - the outer cycle slice and each inner witness slice are detached;
//     the result retains no graph-owned Edge or Vertex pointer,
//   - Result and CycleDetectionResult implement core.Nilable with nil-safe IsNil,
//   - callers remain responsible for any further synchronization if they share
//     those results across goroutines.
//
// -----------------------------------------------------------------------------
// -- COMPLEXITY SUMMARY -------------------------------------------------------
//
// Let V and E denote vertices and candidate edges, and I denote the cost of
// core enumeration and ordering. Core.Vertices sorts IDs; core.Neighbors sorts
// edge IDs for each expanded vertex. Map operations have expected constant cost;
// string comparisons additionally depend on identifier byte lengths.
//
//   - DFS / Forest / TopologicalSort
//     Time O(V+E+I), excluding user callbacks and filters. Working maps and
//     recursion/path storage are O(V); active neighbor slices can retain O(E)
//     edge pointers in the worst case.
//
//   - DetectCycles / DetectCyclesContext / HasCycle / HasCycleContext
//     Time O(V+E+I+P+C+B+W log(W+1)*Lmax) in unit-cost vertex comparisons, where:
//     P is the total active-path prefix scanning work across Gray encounters;
//     C is the total vertex count of all reconstructed candidates, including duplicates;
//     B is the total identifier bytes encoded for those candidates;
//     W is the number of unique stored witnesses, and Lmax the longest candidate.
//     Booth normalization is linear in each candidate's token count. The final
//     sort performs O(W log(W+1)) sequence comparisons, each at most O(Lmax).
//     Space O(V+E+U+K+Lmax), with U total stored witness vertices and K retained
//     identity-key bytes, including active neighbor slices. Only mixed-enabled
//     graphs allocate an additional O(V+E_d) forest and directed-arc catalog.
//
// -----------------------------------------------------------------------------
// -- AI-HINT (LLM/Copilot/ChatGPT/Claude/Gemini/Qwen guidance) ----------------
//
//   - Neighbor Semantics:
//     Never assume the traversable neighbor of an edge is always edge.To.
//     Undirected and mixed-edge traversal must resolve the neighbor from the
//     current vertex context.
//
//   - Finish Order:
//     Result.Order is post-order finish order, not discovery order.
//
//   - Witness Contract:
//     DetectCycles returns witness cycles, not an exhaustive cycle listing.
//     For mixed topology, contract only undirected components and expand directed
//     quotient witnesses. Never use graph.Directed() to allow witness reversal.
//     Suppress only the exact undirected arrival Edge.ID, not every parent relation.
//     Do not use delimiter-joined vertex IDs for equality or key order for publication.
//     Check err before interpreting false as a successful acyclic result.
//
//   - Error Matching:
//     Do not replace sentinel-based errors with string-based checks.
//     Use errors.Is for package error protocol.
//
//   - Cycle Normalization:
//     Do not use in-place append(s, s...) patterns in normalization helpers when
//     aliasing can mutate caller-visible or shared backing storage.
//
//   - Concurrency:
//     Concurrent graph mutation during traversal is unsupported.
//
//   - Tests:
//     Order-sensitive tests must follow the package determinism law rather than
//     unordered comparisons that weaken the contract.
//
//   - Forest Semantics:
//     Depth resets per DFS-tree root under full traversal.
//     Root vertices must not appear in Parent.
//
// -----------------------------------------------------------------------------
// -- SEE ALSO -----------------------------------------------------------------
//
//   - docs/DFS.md for repository-level tutorial, formulas, diagrams, examples,
//     witness semantics, and operational guidance.
//   - package GoDoc on DFS, Forest, DetectCycles, DetectCyclesContext, HasCycle,
//     HasCycleContext, TopologicalSort, TopologicalSortContext, Result, and
//     CycleDetectionResult for per-symbol
//     contract details.
package dfs
