<!--
  lvlath - Repository Documentation

  Purpose:
    This document is the repository-level specification, tutorial, and contract map
    for lvlath/dfs. It explains what the package guarantees, how the mathematics maps
    to the implementation, where determinism comes from, what partial results mean,
    and how to use DFS, Cycle Detection, and Topological Sorting correctly in
    production pipelines.

  Contract status:
    - Behaviors described here are part of the public contract.
    - Determinism rules described here are part of the public contract.
    - Error-classification rules described here are part of the public contract.
    - Result semantics for Result and CycleDetectionResult are part of the public contract.
    - Any incompatible change must be explicit, documented, and versioned.

  Scope:
    - Deterministic Depth-First Search traversal and DFS forests.
    - Cycle witness detection and minimal-rotation canonicalization.
    - Directed acyclic graph (DAG) topological sorting.
    - Partial-result semantics and context cancellation.

  License:
    The lvlath repository is licensed under AGPL-3.0-only. See LICENSE.
-->

# 4. DFS (Depth-First Search)

> **Package:** `lvlath/dfs` | **Focus:** Determinism, Post-Order Semantics, Witness Cycles, Directed Topological Ordering

The `lvlath/dfs` package provides a deterministic, contract-driven implementation of Depth-First Search over `core.Graph`. It acts as the algorithmic backbone for workflows requiring deep path exploration, cycle detection, and dependency ordering.

Unlike casual textbook recursion that silently breaks under edge cases or relies on unstable map iteration, `lvlath/dfs` is engineered for high-load, mathematically exact, and debuggable graph analytics.

---

## 4.1. What & Why

Why use `lvlath/dfs` instead of a handwritten recursive loop?

### The Four Laws of DFS

1. **Deterministic Traversal and Publication**
    *   Candidate relations follow `core.Graph.Neighbors(u)`; full-graph roots follow `Vertices()`. Mixed cycle detection first traverses undirected components and collects directed arcs in encounter order. Final witnesses are ordered by their actual vertex sequences, not their encoded identities.
2. **Post-Order Semantics by Contract**
    *   DFS `Result.Order` is the *finish order* (post-order). Pre-order visibility belongs to explicit `OnVisit` hooks.
3. **Exact Cyclicity, Bounded Witness Discovery**
    *   `DetectCycles` answers the existence question exactly on valid stable graphs, including mixed multigraphs. The deterministic witness set is not exhaustive enumeration: the number of all simple cycles can grow exponentially. Every published witness admits a realization by distinct actual traversable edges.
4. **Strict Safety & Fail-Fast Policies**
    *   DFS runtime aborts retain diagnostic `Depth`, `Visited`, and `Parent` while clearing `Order`. Cycle detection and topological ordering publish no partial artifact on error. Context-aware cycle facades support request cancellation without returning false acyclic successes.

---

## 4.2. Mathematical Formulation

The `lvlath/dfs` package models strict graph-theoretic properties. Distances are hop-counts within the constructed DFS tree, and directed paths enforce strict edge orientation.

### 4.2.1. DFS-Tree Depth
For every visited vertex $v$ that is not a root of a DFS tree, its depth is exactly one greater than the vertex from which it was first entered:

$$
\forall v \in V \setminus \{Roots\}, \quad Depth[v] = Depth[Parent[v]] + 1
$$

### 4.2.2. Finish-Order Semantics
Let $entry(v)$ and $finish(v)$ be the timestamps of entering and leaving $v$. A vertex $v$ is appended to `Order` exactly at $finish(v)$. Thus, if $u$ is an ancestor of $v$ in the DFS tree, the invariant holds:

$$
finish(v) < finish(u)
$$

This means descendants always appear *before* their ancestors in the `Order` slice.

### 4.2.3. Forest Semantics under FullTraversal
With `WithFullTraversal()`, the graph is partitioned into a DFS forest. For each new tree root $r$ selected by the deterministic graph iteration:
$$
\forall r \in Roots, \quad Depth[r] = 0 \quad \text{and} \quad r \notin keys(Parent)
$$

### 4.2.4. Cycle Witness Formulation
Let the graph contain directed edges $E_d$ and undirected edges $E_u$. A valid cycle is a closed vertex sequence
$$
W=(v_0,v_1,\ldots,v_{k-1},v_0),\qquad k\geq 1
$$
whose first $k$ vertices are distinct and whose steps admit distinct original edge IDs. Each directed step must follow `From -> To`; an undirected step may use either endpoint order.

- A permitted self-loop has $k=1$.
- Two distinct undirected parallel edges can yield `[u,v,u]`; reversing one physical edge does not produce a second edge.
- The returned `[][]string` identifies vertex sequences, not all possible edge-ID realizations.

**Mixed-graph cyclicity.** Let $U=(V,E_u)$ be the undirected projection, and let $Q$ be the directed multigraph obtained by contracting each connected component of $U$ into one vertex while preserving every directed arc (including internal arcs as quotient self-loops).

$$
\mathrm{cyclic}(G)\iff \mathrm{cyclic}(U)\lor\mathrm{cyclic}(Q).
$$

The forward implication follows because an all-undirected cycle lies in $U$, while a cycle containing directed edges projects to a non-empty directed closed walk in $Q$. Every such closed walk contains a directed cycle. For the reverse implication, an undirected witness already belongs to $G$; a simple quotient cycle can be expanded using unique paths in each component's undirected spanning tree. These components are disjoint, so the expansion is vertex-simple and uses distinct actual edges. An internal directed arc is closed by the tree path from its target back to its source.

### 4.2.5. Canonicalization, Orientation & Collision-Free Identity
Apply Booth's minimal rotation to the **open** base sequence $C$; close the chosen representative only after normalization. Let $R(C)$ denote its lexicographically minimal rotation.

$$
C_{\mathrm{canon}}=\begin{cases}
R(C) & \text{if the realization contains a directed edge} \\
\min_{\mathrm{lex}}(R(C),R(\mathrm{Reverse}(C))) & \text{if every realizing edge is undirected}.
\end{cases}
$$

The condition applies to the actual recorded path, not to `g.Directed()`. Mixed-enabled graphs with identical explicit edges therefore produce the same witnesses under either default orientation.

**Identity is not display or ordering.** Internally the canonical open sequence is encoded with the byte length of each ID, a colon, and its unchanged bytes. For example, `["A","B,C"]` encodes as `1:A3:B,C`, while `["A","B","C"]` encodes as `1:A1:B1:C`. Each length determines exactly where the next token begins, so arbitrary separator-bearing IDs cannot collide. The encoding is private; publication instead compares the vertex tokens element by element. Parallel realizations of the same canonical vertex sequence are deduplicated. This does not enumerate every realization or merge two orientations merely because a different all-undirected realization might exist.

### 4.2.6. Topological Order Invariant
For a directed acyclic graph (DAG), the final topological order guarantees that every directed edge points forward:

$$
\forall (u \to v) \in E_{directed}, \quad \text{Index}(u) < \text{Index}(v) \text{ in Output}
$$

In a mixed-enabled graph accepted by the directed-default gate, topological sort orders only the directed projection. A successful topological order does not certify that the full mixed graph is acyclic.

### 4.2.7. Complexity Summary
Let $I$ account for core enumeration/ordering (`Vertices()` and the sum of `Neighbors()` sorts), and let $E$ count candidate edge occurrences up to constant factors.

* **DFS / Forest / Topological Sort:** $T=O(V+E+I)$ excluding user callbacks and filters. Result/state/stack storage is $O(V)$; retained active neighbor slices can add $O(E)$ edge pointers.
* **Cycle Detection:** $T=O(V+E+I+P+C+B+W\log(W+1)L_{max})$ in unit-cost vertex-token comparisons. Here $P$ is total active-path prefix scanning, $C$ counts vertices in all candidates (including duplicates), $B$ counts their encoded identifier bytes, $W$ is the number of unique published witnesses, and $L_{max}$ is the longest candidate. Booth normalization is linear per candidate; sorting costs $O(W\log(W+1))$ sequence comparisons. String comparisons depend on ID byte lengths.
* **Cycle memory:** $O(V+E+U+K+L_{max})$, including active neighbor slices, $U$ stored witness vertices, and $K$ retained identity-key bytes. Only mixed-enabled graphs allocate an additional $O(V+E_d)$ undirected forest and directed arc catalog. No dense adjacency matrix is required.
* `HasCycle` and `HasCycleContext` currently reuse full witness construction; their cost is not an early-exit boolean bound.

---

## 4.3. Public API & Result Contract

### 4.3.1. Public Entry Points

```go
func DFS(g *core.Graph, startID string, opts ...Option) (*Result, error)
func Forest(g *core.Graph, opts ...Option) (*Result, error)

func DetectCycles(g *core.Graph) (*CycleDetectionResult, error)
func DetectCyclesContext(ctx context.Context, g *core.Graph) (*CycleDetectionResult, error)
func HasCycle(g *core.Graph) (bool, error)
func HasCycleContext(ctx context.Context, g *core.Graph) (bool, error)

func TopologicalSort(g *core.Graph, options ...TopoOption) ([]string, error)
func TopologicalSortContext(ctx context.Context, g *core.Graph) ([]string, error)
```

Cycle facades without a context use `context.Background()`. Pass the caller's context to the context-aware variants in services, audit jobs, and request pipelines.

### 4.3.2. Result Semantics

```go
type Result struct {
	Order            []string
	Depth            map[string]int
	Parent           map[string]string
	Visited          map[string]bool
	SkippedNeighbors int
}
```

| Field              | Meaning                                     | Safe on Partial Result? | Key Invariant                                  |
|:-------------------|:--------------------------------------------|:-----------------------:|:-----------------------------------------------|
| `Order`            | Finish order (post-order).                  |   **NO (Set to nil)**   | A partial post-order is mathematically unsafe. |
| `Depth`            | DFS-tree depth from the root.               |           YES           | Records depth upon entry.                      |
| `Parent`           | The predecessor that discovered the vertex. |           YES           | DFS-tree roots do not appear in this map.      |
| `Visited`          | Vertices actually entered.                  |           YES           | Used to track coverage.                        |
| `SkippedNeighbors` | Count of explicitly filtered neighbors.     |           YES           | Diagnostic for policy boundaries.              |

> [!IMPORTANT]
> **Partial-Result Contract:** If traversal aborts due to `context.Canceled` or a hook error, DFS `Result` is returned alongside the error. The `Order` field is cleared (`nil`), but `Visited`, `Depth`, and `Parent` retain the structural progress up to the exact point of failure.

### 4.3.3. CycleDetectionResult

```go
type CycleDetectionResult struct {
	HasCycle bool
	Cycles   [][]string
}
```
* `HasCycle`: exact cyclicity of the valid stable graph on successful return; equivalent to `len(Cycles) != 0`.
* `HasCycle(g)` / `HasCycleContext(ctx, g)`: boolean projections of the complete detector, not separate cycle algorithms.
* `Cycles`: unique canonical closed vertex sequences in element-wise lexical order. Acyclic success returns a non-nil result with `Cycles == nil`.
* A cycle-detection error (including cancellation) returns a nil result; boolean wrappers return `false, err`. **Never interpret false without checking the error.**

### 4.3.4. Error Protocol and Validation Priority
The `DFS` facade evaluates preconditions in a strict, predictable order:
1. `g == nil` $\to$ `ErrGraphNil`
2. Explicit invalid options $\to$ `ErrOptionViolation`
3. Single-source start vertex absent $\to$ `ErrStartVertexNotFound`
4. Runtime failures (Context, Hooks, Neighbor fetch).

Cycle detection validates the graph first, then the explicit context (`ErrOptionViolation` for nil), then checks cancellation before topology access. Runtime neighbor failures preserve both `dfs.ErrNeighborFetch` and the underlying core cause through `errors.Is`. `context.Canceled` and `context.DeadlineExceeded` invalidate the whole witness artifact. A successful cyclic result is data, not `ErrCycleDetected`; the latter belongs to topological ordering.

### 4.3.5. Result Ownership

Returned result slices and maps belong to the caller after the function returns.

* The package does not retain them for later mutation; both the outer cycle slice and every inner witness slice are detached.
* No cycle result retains a graph-owned `*core.Edge` or `*core.Vertex`. Vertex strings are immutable values.
* `*Result` and `*CycleDetectionResult` implement `core.Nilable`; `IsNil()` safely distinguishes a typed nil from a successful empty artifact.
* Callers remain responsible for synchronization when sharing results. The graph must remain topology-stable during each audit; edits are made between completed calls.
* The package remains an algorithm layer rather than a topology-storage or builder layer.
---

## 4.4. Options & Policy Surface

Options implement a last-writer-wins functional assembly. Invalid explicit options (e.g., `WithContext(nil)`) fail-fast before allocating graph traversal state.

### 4.4.1. DFS Options
*   `WithContext(ctx)`: Ties the DFS recursion to standard cancellation rules.
*   `WithOnVisit(fn)`: Executes *immediately* when a vertex is entered (pre-order). Returning an error halts traversal.
*   `WithOnExit(fn)`: Executes right before a vertex is marked Black and pushed to `Order`.
*   `WithMaxDepth(limit)`: The horizon cut. Enforced *before* entering deeper vertices. Use `NoDepthLimit (-1)` for unrestricted.
*   `WithFilterNeighbor(fn)`: A policy firewall. Returning `false` blocks traversal into the candidate, treating the edge as non-existent for the current traversal.
*   `WithFullTraversal()`: Transforms single-source search into a graph-wide DFS forest. Used implicitly by `Forest()`.

### 4.4.2. Topological-Sort Options
*   `WithCancelContext(ctx)`: Topo-sort is specialized and uses a narrower option surface `TopoOption`.

### 4.4.3. Cycle-Detection Cancellation
`DetectCyclesContext` and `HasCycleContext` accept an explicit non-nil context. The kernel checks it at entry, vertex/component transitions, edge scans, and before/after publication sorting. Core calls and witness normalization are not preempted. DFS-specific depth bounds, hooks, and filters do not apply to whole-graph cyclicity: silently filtering edges would change the mathematical question.

---

## 4.5. Algorithmic Architecture

### 4.5.1. DFS Runtime Model (`dfsWalker`)
The `dfsWalker` maintains the traversal state strictly isolated from the option structs. It parses per-edge semantics using `neighborFromEdge`-this means in mixed-edge graphs, directed edges flow one way, while undirected edges behave bidirectionally, interpreted locally per-edge.

### 4.5.2. Cycle Detector Runtime Model (`cycleDetector`, `mixedCycleState`)
The three-color state is local to each traversal phase: White means unentered, Gray means active on the current DFS path, and Black means finished in that phase. Homogeneous graphs use a single DFS. Mixed-enabled graphs require two coordinated passes because a raw mixed traversal can finish one endpoint too early to observe a valid cycle as a Gray back-edge.

1. **Undirected projection:** traverse undirected edges, suppressing only the exact arrival `Edge.ID`. Record all-undirected back-edge witnesses. Save component roots and immutable spanning-tree coordinates; collect directed arcs at their actual sources.
2. **Directed quotient:** reset the color state and process the component-root catalog in encounter order. A directed arc within a component closes through its undirected tree. A directed Gray back-edge between components closes a quotient path.
3. **Expansion:** reconstruct each component's path from the incoming arc target to the outgoing arc source, meeting at the common tree ancestor. Component paths are disjoint and actual directed arcs connect them. Homogeneous inputs do not allocate this mixed-only index.
4. **Publication:** normalize each open candidate, encode collision-free identity, skip duplicates, close the sequence, and sort by actual vertex tokens. Errors or cancellation discard the entire local detector state.

### 4.5.3. Topological Sorter Runtime Model (`topoSorter`)
Valid only for directed graphs (`g.Directed() == true`). It leverages the 3-color model to simultaneously detect directed cycles (`ErrCycleDetected`) and record post-order. Once all vertices are `Black`, it performs an $O(V)$ in-place array reversal to yield the exact topological execution pipeline. Mixed-edge environments are handled strictly: undirected edges are bypassed entirely.

---

## 4.6. Pseudocode

### 4.6.1. DFS Traversal Kernel
```text
FUNCTION Traverse(u, depth):
  if ctx.Done():
    clear authoritative finish order
    return ctx.Err()

  if MaxDepth is bounded and depth > MaxDepth:
    return OK

  Visited[u] = true
  Depth[u] = depth

  if OnVisit is defined:
    OnVisit(u)

  neighbors = g.Neighbors(u)

  for each edge in neighbors:
    v, ok = ResolveNeighbor(edge, u)
    if not ok:
      continue

    if v == u and loops are disallowed by graph policy:
      continue

    if FilterNeighbor is defined and FilterNeighbor(v) == false:
      SkippedNeighbors++
      continue

    if Visited[v]:
      continue

    Parent[v] = u
    Traverse(v, depth + 1)

  if OnExit is defined:
    OnExit(u)

  append u to Order
```

### 4.6.2. DetectCycles Witness Extraction
```text
FUNCTION Detect(g, ctx):
  validate graph, then context; check cancellation
  for u in Vertices(g), when White:
    Visit(u, no-arrival-edge)
  if mixed mode:
    reset colors; for root in undirected component-root order:
      if White: VisitQuotient(root)
  check cancellation; sort witnesses by vertex sequence; check cancellation
  return non-nil result, HasCycle = (witness count != 0)

FUNCTION Visit(u, arrivalEdgeID):
  check cancellation; mark Gray; push u
  if mixed mode: register component root, parent and tree depth
  read Neighbors(u), propagating any wrapped error
  for each edge in neighbor order:
    check cancellation; resolve per-edge endpoint v
    skip invalid relations and forbidden self-loops
    if mixed mode AND edge is directed:
      collect arc(u,v) under current component; continue
    if edge is undirected AND edge.ID == arrivalEdgeID: continue
    if White(v): Visit(v, edge.ID), propagating errors
    else if Gray(v): Record(ActivePath suffix from v, reverse = !edge.Directed)
  pop u; mark Black

FUNCTION VisitQuotient(root):
  check cancellation; mark Gray; push root
  for each collected directed arc (u,v):
    check cancellation; resolve destination component target
    if target == root:
      Record(TreePath(v,u), reverse = false)
    else if White(target):
      push arc; VisitQuotient(target); pop arc
    else if Gray(target):
      expand active arc suffix plus closing arc through component tree paths
      Record(expanded original-vertex sequence, reverse = false)
  pop root; mark Black

FUNCTION Record(openBase, reverse):
  representative = MinimalRotation(openBase)
  if reverse: also compare minimal rotation of reversed openBase
  key = LengthFramedIdentity(representative)
  if key is new: store key; append closed representative to witnesses
```

All errors abort publication. A repeated undirected endpoint is not a reason to skip a distinct parallel edge.

---

## 4.7. ASCII Diagrams

### 4.7.1. Recursion and Finish Order (Post-Order)
The most common mistake is expecting `Order` to track discovery. It strictly tracks *completion*.
```text
       [A]
      /   \
    [B]   [C]
   /   \
 [D]   [E]

Discovery (Pre-Order via OnVisit): A -> B -> D -> E -> C
Finish Order (Returned DFS Order): D -> E -> B -> C -> A
```

### 4.7.2. Forest Traversal (WithFullTraversal)
A full traversal iterates through the graph's deterministic vertex catalog, spinning up new trees for unvisited disconnected components.
```text
Component 1:   [A] -> [B]       Depth: A=0, B=1
Component 2:   [X]              Depth: X=0
Component 3:   [M] -> [N]       Depth: M=0, N=1

Roots: A, X, M (Absent from Parent map)
```

### 4.7.3. MaxDepth Horizon Limit
A hard firewall enforcing bounding radius without mutating the graph.
```text
MaxDepth = 1

    [S] (depth 0)
   /   \
 [A]   [B] (depth 1 - Visited, appended to Order)
  |     |
 [X]   [Y] (depth 2 - Ignored completely, White)
```

### 4.7.4. Cycle Extraction & Mixed-Graph Expansion
A homogeneous DFS reconstructs a witness from the active stack:
```text
Active Stack: [ S -> A -> B -> C ]
Current Node: C; directed edge C -> A reaches Gray A.
Open suffix: [A, B, C]
Closed witness: [A, B, C, A]
```

For the mixed case below, a raw DFS may finish B through A--B before visiting C. The later C->B relation would see Black and incorrectly miss the cycle.
```text
Original graph:                  Undirected component quotient:
 A ----- B                        [ A, B ] -----> [ C ]
  \     ^                             ^              |
   v   /                              +--------------+
     C

Actual directed arcs: A -> C, C -> B
Expand: A -> C -> B -- A
Closed witness: [A, C, B, A]
```
The quotient expansion preserves the actual directed arcs even if the graph's default is undirected.

### 4.7.5. Topological Reversal
Topological sorting reverses the finish order exactly once at the very end.
```text
DAG:  [Build] -> [Test] -> [Deploy]

Finish Order (Black): [Deploy] -> [Test] -> [Build]
Reversal (O(V)):      [Build]  -> [Test] -> [Deploy]
```

---

## 4.8. Go Example Scenarios

The examples below demonstrate production-grade usage of `lvlath/dfs`.
They are intentionally scenario-driven: each one models a realistic graph, uses the package as an actual pipeline, and explains how to consume the returned result safely and meaningfully.

> [!NOTE]
> The snippets below are repository-level teaching bridges: they stay faithful to the real public API, avoid flaky output, and show how a caller should actually consume DFS results in operational code.

### 4.8.1. Infrastructure Inspection

```go
package main

import (
	"fmt"
	"strings"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// Scenario:
//   A platform team is auditing a service dependency tree rooted at the ingress gateway.
//   One branch leads into a quarantine zone that must remain present in topology,
//   but must not be traversed during this inspection run.
//
// What this example demonstrates:
//   - deterministic single-source DFS,
//   - policy filtering via WithFilterNeighbor,
//   - entry tracing via WithOnVisit,
//   - finish tracing via WithOnExit,
//   - stable consumption of Result.Order as post-order,
//   - reproducible skipped-neighbor diagnostics.
func main() {

	// Stage 1: Build a directed infrastructure dependency graph.
	// The graph intentionally includes a quarantine branch that stays visible in topology.
	graph, _ := core.NewGraph(core.WithDirected(true))

	_, _ = graph.AddEdge("gateway", "auth", 0)
	_, _ = graph.AddEdge("gateway", "billing", 0)
	_, _ = graph.AddEdge("gateway", "cache", 0)
	_, _ = graph.AddEdge("gateway", "edge", 0)

	_, _ = graph.AddEdge("auth", "profile", 0)
	_, _ = graph.AddEdge("auth", "secrets", 0)
	_, _ = graph.AddEdge("profile", "db", 0)

	_, _ = graph.AddEdge("billing", "ledger", 0)
	_, _ = graph.AddEdge("billing", "reports", 0)
	_, _ = graph.AddEdge("ledger", "db", 0)
	_, _ = graph.AddEdge("reports", "archive", 0)

	_, _ = graph.AddEdge("cache", "replicas", 0)
	_, _ = graph.AddEdge("cache", "warmer", 0)
	_, _ = graph.AddEdge("warmer", "metrics", 0)

	_, _ = graph.AddEdge("edge", "quarantine-lab", 0)
	_, _ = graph.AddEdge("edge", "traffic", 0)
	_, _ = graph.AddEdge("traffic", "metrics", 0)

	// Stage 2: Prepare deterministic audit collectors.
	// entered records pre-order entry events; finished records post-order exit events.
	entered := make([]string, 0, graph.VertexCount())
	finished := make([]string, 0, graph.VertexCount())

	// Stage 3: Define traversal policy.
	// The quarantine node remains in the graph, but the traversal policy blocks entry into it.
	filter := func(vertexID string) bool {
		return !strings.HasPrefix(vertexID, "quarantine-")
	}

	// Record deterministic entry order.
	onVisit := func(vertexID string) error {
		entered = append(entered, vertexID)
		return nil
	}

	// Record deterministic finish order.
	onExit := func(vertexID string) error {
		finished = append(finished, vertexID)
		return nil
	}

	// Stage 4: Run DFS from the infrastructure ingress.
	result, err := dfs.DFS(
		graph,
		"gateway",
		dfs.WithFilterNeighbor(filter),
		dfs.WithOnVisit(onVisit),
		dfs.WithOnExit(onExit),
	)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// Stage 5: Consume the result as an operational audit report.
	// entered shows pre-order discovery, finished shows completion order,
	// and result.Order is the authoritative DFS post-order returned by the package.
	fmt.Println("entered:", strings.Join(entered, " -> "))
	fmt.Println("finished:", strings.Join(finished, " -> "))
	fmt.Println("skipped:", result.SkippedNeighbors)
	fmt.Println("postorder:", strings.Join(result.Order, " -> "))

	// Output:
	// entered: gateway -> auth -> profile -> db -> secrets -> billing -> ledger -> reports -> archive -> cache -> replicas -> warmer -> metrics -> edge -> traffic
	// finished: db -> profile -> secrets -> auth -> ledger -> archive -> reports -> billing -> replicas -> metrics -> warmer -> cache -> traffic -> edge -> gateway
	// skipped: 1
	// postorder: db -> profile -> secrets -> auth -> ledger -> archive -> reports -> billing -> replicas -> metrics -> warmer -> cache -> traffic -> edge -> gateway
}
```

[![Go Playground](https://img.shields.io/badge/Go_Playground-DFS_Infrastructure_Inspection-blue?logo=go)](https://go.dev/play/p/svbZa_HnnRK)

**Why the result looks like this:**
- `entered` is a deterministic pre-order trace produced by `WithOnVisit`.
- `finished` is a deterministic completion trace produced by `WithOnExit`.
- `postorder` matches `finished` exactly because `Result.Order` is a finish-order artifact, not a discovery-order artifact.
- `quarantine-lab` remains part of the topology, but the filter blocks traversal into it; that rejected relation is reported through `SkippedNeighbors`.
- This pattern is useful when policy must affect traversal behavior without mutating the underlying graph.

---

### 4.8.2. Full Traversal Inventory Sweep

```go
package main

import (
	"fmt"
	"sort"
	"strings"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// Scenario:
//   An inventory job must sweep all disconnected service islands in one run.
//   The platform team wants deterministic DFS-forest coverage, explicit roots,
//   and proof that depth resets independently for each disconnected region.
//
// What this example demonstrates:
//   - Forest for disconnected topology,
//   - deterministic forest traversal,
//   - root detection via absence from Parent,
//   - depth reset per forest root,
//   - caller-side stabilization of map-derived reporting.
func main() {

	// Stage 1: Build three disconnected operational islands.
	graph, _ := core.NewGraph(core.WithDirected(true))

	_, _ = graph.AddEdge("zone-a:0-gw", "zone-a:1-api", 0)
	_, _ = graph.AddEdge("zone-a:0-gw", "zone-a:1-auth", 0)
	_, _ = graph.AddEdge("zone-a:1-api", "zone-a:2-db", 0)
	_, _ = graph.AddEdge("zone-a:1-auth", "zone-a:2-cache", 0)
	_, _ = graph.AddEdge("zone-a:1-auth", "zone-a:2-queue", 0)

	_, _ = graph.AddEdge("zone-m:0-gw", "zone-m:1-batch", 0)
	_, _ = graph.AddEdge("zone-m:0-gw", "zone-m:1-etl", 0)
	_, _ = graph.AddEdge("zone-m:1-batch", "zone-m:2-warehouse", 0)
	_, _ = graph.AddEdge("zone-m:1-etl", "zone-m:2-lake", 0)
	_, _ = graph.AddEdge("zone-m:1-etl", "zone-m:2-report", 0)

	_, _ = graph.AddEdge("zone-z:0-gw", "zone-z:1-web", 0)
	_, _ = graph.AddEdge("zone-z:0-gw", "zone-z:1-worker", 0)
	_, _ = graph.AddEdge("zone-z:1-web", "zone-z:2-cdn", 0)
	_, _ = graph.AddEdge("zone-z:1-worker", "zone-z:2-jobs", 0)

	// Stage 2: Run full-coverage DFS across all disconnected components.
	result, err := dfs.Forest(graph)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// Stage 3: Derive forest roots from the public contract:
	// visited vertices without parent entries are forest roots.
	roots := make([]string, 0, 3)
	for vertexID := range result.Visited {
		if _, hasParent := result.Parent[vertexID]; !hasParent {
			roots = append(roots, vertexID)
		}
	}

	// Stage 4: Stabilize caller-owned reporting.
	// The traversal itself is deterministic, but Go map iteration is not a printable contract.
	sort.Strings(roots)

	// Stage 5: Print a compact inventory summary.
	fmt.Println("roots:", strings.Join(roots, ", "))
	fmt.Printf(
		"root-depths: %s=%d, %s=%d, %s=%d\n",
		roots[0], result.Depth[roots[0]],
		roots[1], result.Depth[roots[1]],
		roots[2], result.Depth[roots[2]],
	)
	fmt.Println(
		"parent-samples:",
		"zone-a:2-db<-"+result.Parent["zone-a:2-db"]+",",
		"zone-m:2-lake<-"+result.Parent["zone-m:2-lake"]+",",
		"zone-z:2-jobs<-"+result.Parent["zone-z:2-jobs"],
	)
	fmt.Println("visited:", len(result.Visited))

	// Output:
	// roots: zone-a:0-gw, zone-m:0-gw, zone-z:0-gw
	// root-depths: zone-a:0-gw=0, zone-m:0-gw=0, zone-z:0-gw=0
	// parent-samples: zone-a:2-db<-zone-a:1-api, zone-m:2-lake<-zone-m:1-etl, zone-z:2-jobs<-zone-z:1-worker
	// visited: 17
}
```

[![Go Playground](https://img.shields.io/badge/Go_Playground-DFS_Full_Traversal_Inventory_Sweep-blue?logo=go)](https://go.dev/play/p/eXn8Nbnn8av)

**Why the result looks like this:**
- `Forest` covers every disconnected island, not just one component.
- Each new forest root starts with depth `0`.
- Root vertices do not appear in `Parent`; that is the correct public way to identify forest roots from the result.
- Sorting the derived `roots` slice is the caller’s responsibility because the roots are extracted from a map, while the package itself remains deterministic at traversal level.
- This pattern is useful for indexers, inventory crawlers, and full-environment audits.

---

### 4.8.3. Depth-Limited Blast Radius

```go
package main

import (
	"fmt"
	"strings"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// Scenario:
//   An incident commander wants a bounded blast-radius analysis around a compromised edge.
//   The objective is to inspect the near field of the dependency tree while proving that
//   deeper systems remain untouched by this particular run.
//
// What this example demonstrates:
//   - DFS with WithMaxDepth,
//   - inclusive depth-limit semantics,
//   - deterministic bounded post-order,
//   - operational use of Visited and Depth to audit the traversal frontier.
func main() {

	// Stage 1: Build a directed dependency graph around the incident entry point.
	graph, _ := core.NewGraph(core.WithDirected(true))

	_, _ = graph.AddEdge("incident-gateway", "auth", 0)
	_, _ = graph.AddEdge("incident-gateway", "billing", 0)
	_, _ = graph.AddEdge("incident-gateway", "edge", 0)

	_, _ = graph.AddEdge("auth", "profile", 0)
	_, _ = graph.AddEdge("auth", "secrets", 0)
	_, _ = graph.AddEdge("profile", "db", 0)

	_, _ = graph.AddEdge("billing", "ledger", 0)
	_, _ = graph.AddEdge("billing", "reports", 0)
	_, _ = graph.AddEdge("ledger", "archive", 0)

	_, _ = graph.AddEdge("edge", "queue", 0)
	_, _ = graph.AddEdge("edge", "traffic", 0)
	_, _ = graph.AddEdge("queue", "workers", 0)
	_, _ = graph.AddEdge("traffic", "metrics", 0)

	// Stage 2: Run a bounded DFS.
	// MaxDepth(2) means depth-2 vertices are still entered and finished,
	// but traversal does not expand beyond them.
	result, err := dfs.DFS(graph, "incident-gateway", dfs.WithMaxDepth(2))
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// Stage 3: Consume the result as a blast-radius report.
	fmt.Println("visited:", len(result.Visited))
	fmt.Println("postorder:", strings.Join(result.Order, " -> "))
	fmt.Printf(
		"depths: auth=%d, ledger=%d, traffic=%d\n",
		result.Depth["auth"],
		result.Depth["ledger"],
		result.Depth["traffic"],
	)
	fmt.Printf(
		"outer-ring-entered: archive=%t, db=%t, metrics=%t, workers=%t\n",
		result.Visited["archive"],
		result.Visited["db"],
		result.Visited["metrics"],
		result.Visited["workers"],
	)

	// Output:
	// visited: 10
	// postorder: profile -> secrets -> auth -> ledger -> reports -> billing -> queue -> traffic -> edge -> incident-gateway
	// depths: auth=1, ledger=2, traffic=2
	// outer-ring-entered: archive=false, db=false, metrics=false, workers=false
}
```

[![Go Playground](https://img.shields.io/badge/Go_Playground-DFS_DepthLimited_Blast_Radius-blue?logo=go)](https://go.dev/play/p/vBQ2NvCWjOr)

**Why the result looks like this:**
- Depth limit `2` is inclusive: depth-2 vertices such as `ledger`, `reports`, `queue`, and `traffic` are still entered and appear in finish order.
- Their children are not entered, which is why `archive`, `db`, `workers`, and `metrics` remain outside the visited set.
- This gives a clean operational radius without mutating the graph or manually pruning topology.
- The example also reinforces that DFS depth is a DFS-tree depth, not a shortest-path distance claim.

---

### 4.8.4. Release Pipeline

```go
package main

import (
	"fmt"
	"strings"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// Scenario:
//   A release orchestration system models specification, policy, code generation,
//   testing, packaging, and promotion stages as a DAG.
//   The engineering team needs one deterministic execution plan that is stable enough
//   for CI logs, reviews, reproducible dry-runs, and deployment audits.
//
// What this example demonstrates:
//   - TopologicalSort on a realistic DAG,
//   - deterministic ordering under the package traversal law,
//   - dependency convergence across multiple prerequisite branches,
//   - direct consumption of the resulting release plan.
func main() {

	// Stage 1: Build a directed acyclic release graph.
	graph, _ := core.NewGraph(core.WithDirected(true))

	_, _ = graph.AddEdge("01-spec-freeze", "03-schema-lock", 0)
	_, _ = graph.AddEdge("01-spec-freeze", "02-threat-model", 0)

	_, _ = graph.AddEdge("02-threat-model", "04-auth-rules", 0)

	_, _ = graph.AddEdge("03-schema-lock", "05-api-compat", 0)
	_, _ = graph.AddEdge("03-schema-lock", "06-codegen", 0)

	_, _ = graph.AddEdge("04-auth-rules", "07-config-render", 0)
	_, _ = graph.AddEdge("05-api-compat", "06-codegen", 0)

	_, _ = graph.AddEdge("06-codegen", "08-unit-tests", 0)
	_, _ = graph.AddEdge("07-config-render", "08-unit-tests", 0)

	_, _ = graph.AddEdge("08-unit-tests", "09-image-build", 0)
	_, _ = graph.AddEdge("09-image-build", "10-smoke-tests", 0)
	_, _ = graph.AddEdge("10-smoke-tests", "11-deploy-staging", 0)
	_, _ = graph.AddEdge("11-deploy-staging", "12-promote-prod", 0)

	// Stage 2: Compute the release order.
	order, err := dfs.TopologicalSort(graph)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// Stage 3: Print the execution plan as a deterministic deployment pipeline.
	fmt.Println("release-plan:", strings.Join(order, " -> "))

	// Output:
	// release-plan: 01-spec-freeze -> 02-threat-model -> 04-auth-rules -> 07-config-render -> 03-schema-lock -> 05-api-compat -> 06-codegen -> 08-unit-tests -> 09-image-build -> 10-smoke-tests -> 11-deploy-staging -> 12-promote-prod
}
```

[![Go Playground](https://img.shields.io/badge/Go_Playground-DFS_Release_Pipeline-blue?logo=go)](https://go.dev/play/p/NUx4m50lmp4)

**Why the result looks like this:**
- The graph is a DAG, so a topological plan exists.
- The output is suitable for operational replay because every edge points forward in the final sequence.
- The order is not presented as “some arbitrary valid order” here; it is consumed as the deterministic result produced by the current package contract.
- This makes the snippet relevant for real release systems, migration planners, and staged deployment frameworks.

---

### 4.8.5. Escalation Loop Witness

```go
package main

import (
	"fmt"
	"strings"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// Scenario:
//   A governance workflow routes cases through triage, security, approvals,
//   finance, legal, and procurement lanes.
//   The organization needs to know whether escalation logic contains loops,
//   and if so, it needs deterministic witness cycles that operators can inspect immediately.
//
// What this example demonstrates:
//   - DetectCycles on a realistic workflow graph,
//   - deterministic witness-set reporting,
//   - canonical closed-cycle output,
//   - honest consumption of CycleDetectionResult without implying exhaustive enumeration.
func main() {

	// Stage 1: Build a directed workflow graph with two independent loop zones.
	graph, _ := core.NewGraph(core.WithDirected(true))

	_, _ = graph.AddEdge("intake", "triage", 0)
	_, _ = graph.AddEdge("triage", "security", 0)
	_, _ = graph.AddEdge("security", "approvals", 0)
	_, _ = graph.AddEdge("approvals", "triage", 0)

	_, _ = graph.AddEdge("approvals", "audit", 0)
	_, _ = graph.AddEdge("audit", "archive", 0)
	_, _ = graph.AddEdge("audit", "billing", 0)

	_, _ = graph.AddEdge("billing", "finance", 0)
	_, _ = graph.AddEdge("finance", "legal", 0)
	_, _ = graph.AddEdge("legal", "procurement", 0)
	_, _ = graph.AddEdge("procurement", "finance", 0)

	_, _ = graph.AddEdge("legal", "notary", 0)
	_, _ = graph.AddEdge("notary", "vault", 0)

	// Stage 2: Detect cyclicity and retrieve canonical witness cycles.
	result, err := dfs.DetectCycles(graph)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	// Stage 3: Consume the complete witness list without assuming a fixed cardinality.
	fmt.Println("hasCycle:", result.HasCycle)
	fmt.Println("witness-count:", len(result.Cycles))
	for index, witness := range result.Cycles {
		fmt.Printf("witness-%d: %s\n", index+1, strings.Join(witness, " -> "))
	}

	// Output:
	// hasCycle: true
	// witness-count: 2
	// witness-1: approvals -> triage -> security -> approvals
	// witness-2: finance -> legal -> procurement -> finance
}
```

[![Go Playground](https://img.shields.io/badge/Go_Playground-DFS_Escalation_Loop_Witness-blue?logo=go)](https://go.dev/play/p/Y016CxIXaz_o)

**Why the result looks like this:**
- `DetectCycles` returns a deterministic witness set, not an exhaustive listing of all simple cycles.
- Each witness is a closed sequence of actual vertex IDs with an edge-distinct realization.
- Canonicalization rotates each directed cycle without reversing it. The list is ordered by vertex tokens.
- A workflow cycle certifies a structural loop in the modeled relation; its runtime consequences depend on application policy.

### 4.8.6. Hybrid Network Policy Audit

**Scenario:** A control plane connects access, core, and recovery zones using bidirectional links and one-way forwarding rules. A stale recovery rule closes a potential loop. The audit expands its component witness into original endpoints, removes the known policy edge between completed calls, and repeats the gate.

**Canonical executable source:** [`ExampleDetectCyclesContext_hybridRouteAudit`](../graph/dfs/example_cycles_test.go). The fixed fixture has 13 vertices and 14 relations, including independent observability sinks.

```bash
go test ./dfs -run '^ExampleDetectCyclesContext_hybridRouteAudit$' -v
```

```text
policy topology: 13 vertices, 14 relations
potential loop: true
witness (6 edges): access-gw -> access-peer -> core-in -> core-out -> failover-in -> failover-out -> access-gw
potential loop after stale rule removal: false
```

> [!NOTE]
> **Why the result looks like this:** Undirected tree paths join the actual incoming and outgoing arc endpoints. The directed recovery rule is never reversed, despite the undirected graph default. A topology-level potential loop is not evidence of a live packet loop. The edit uses the known rule ID rather than assuming the vertex witness uniquely identifies a physical edge.

### 4.8.7. Composite Workflow Identifier Audit

**Scenario:** A registry merges a legacy combined `finance,legal` queue and a newer `finance -> legal` workflow. Both return to `approvals`; the release gate must report both independent loops and remain blocked until both return rules are removed.

**Canonical executable source:** [`ExampleDetectCycles_compositeWorkflowIdentifiers`](../graph/dfs/example_cycles_test.go). Fourteen directed relations include review, notification, risk, and archival paths.

```bash
go test ./dfs -run '^ExampleDetectCycles_compositeWorkflowIdentifiers$' -v
```

```text
review gate blocked: true
distinct witnesses: 2
["approvals" "finance" "legal" "approvals"]
["approvals" "finance,legal" "approvals"]
blocked after legacy repair: true
blocked after both repairs: false
```

> [!NOTE]
> **Why the result looks like this:** Length framing preserves the boundary between `finance` and `legal` versus the single token `finance,legal`. Token-wise ordering publishes the split path first. Use structured or quoted sequences in diagnostics, not an ambiguous delimiter string as an identity.

### 4.8.8. Parallel Fiber Maintenance Audit

**Scenario:** A physical data-center inventory includes 13 links, two of which are distinct fibers between the same racks. A maintenance ticket removes one named fiber after the first audit, then checks the revised inventory.

**Canonical executable source:** [`ExampleHasCycle_parallelFiberAudit`](../graph/dfs/example_cycles_test.go).

```bash
go test ./dfs -run '^ExampleHasCycle_parallelFiberAudit$' -v
```

```text
physical topology: 13 vertices, 13 links
redundant physical cycle: true
witness (2 links): rack-a -> rack-b -> rack-a
cycle after planned fiber removal: false
```

> [!NOTE]
> **Why the result looks like this:** Two distinct fibers close an edge-distinct cycle; traversing one fiber in both directions would not. A physical redundancy cycle may be desirable and is not itself a forwarding failure. The vertex witness does not choose the fiber to disconnect.

---

These scenarios illustrate the intended professional use of `lvlath/dfs`:
- use `DFS` for deterministic depth-first structural exploration,
- use `Forest` for graph-wide coverage,
- use `WithMaxDepth` to bound DFS-tree depth, not shortest-hop blast radius,
- use `TopologicalSort` for directed dependency execution plans,
- use `DetectCyclesContext` for cancellable whole-graph audits, and `HasCycleContext` for summary-only consumption of the same detector.

---

## 4.9. Pitfalls & Best Practices (Architectural Mastery)

To use `lvlath/dfs` correctly in production pipelines, treat its traversal artifacts and witness contracts as first-class mathematical outputs rather than incidental implementation leftovers.

> [!CAUTION]
> **1. Discovery vs. Finish Order**
> `Result.Order` strictly records the **Post-Order** (when vertices *finish* traversal).
> *   **The Pitfall:** Do not confuse this with entry/discovery order.
> *   **The Solution:** If you need to track the discovery sequence, use the `WithOnVisit` hook to append vertices to your own slice.

> [!CAUTION]
> **2. Results on Aborting Failure**
> When a traversal is aborted (e.g., via `context.Cancellation`), the `Result.Order` is set to `nil`.
> *   **Why:** A partial post-order is mathematically meaningless for most algorithms.
> *   **The Practice:** Read `Visited`, `Depth`, or `Parent` instead to analyze the state of the graph reached before the crash.

> [!IMPORTANT]
> **3. Traversal Policy vs. Topology Mutation**
> Never mutate the underlying graph structure just to simulate a runtime boundary or "quarantine" a node.
> *   **The Way:** Use the `FilterNeighbor` option to enforce traversal policies. This keeps your core topology stable and thread-safe while allowing dynamic branch pruning.

> [!IMPORTANT]
> **4. Error Handling: Sentinels over Strings**
> Never parse error strings. `lvlath/dfs` wraps user hooks and timeouts using `%w`, keeping the chain intact.
> *   **The Rule:** Always use `errors.Is(err, dfs.ErrCycleDetected)` or `errors.Is(err, dfs.ErrOptionViolation)` for logic branching.

> [!WARNING]
> **5. Witness Discovery vs. Exhaustive Sets**
> `DetectCycles` determines cyclicity exactly on valid stable graphs. It publishes a deterministic **witness set**, not every possible simple cycle or edge-ID realization. Exhaustive output can grow exponentially. `HasCycle` still constructs witnesses, so use it for intent clarity rather than an assumed early-exit cost.

> [!CAUTION]
> **6. The Directed-Graph Gate in Topological Sorting**
> Topological sorting is defined only for directed graphs.
> *   **The Gate:** If the graph fails the package’s directed-policy check, `TopologicalSort` returns `ErrGraphNotDirected`.
> *   **The Constraint:** Only directed outgoing relations contribute to the ordering. Undirected relations are ignored in the final topological plan.

> [!IMPORTANT]
> **7. Stability & Concurrency**
> The package reads the graph progressively and does not take a global immutable snapshot.
> *   **The Requirement:** Do not mutate graph topology concurrently during traversal. For reproducible results, the graph must remain topology-stable during execution.

> [!NOTE]
> **8. Ownership & Determinism**
> *   **Ownership:** Once returned, maps and slices inside `Result` and both levels of `CycleDetectionResult.Cycles` belong to the caller. No graph-owned edge pointers are retained in cycle results.
> *   **Determinism:** Compare complete ordered sequences, not presentation strings. Explicit edge IDs and graph iteration determine discovery; token ordering determines witness publication.

> [!IMPORTANT]
> **9. Mixed Topology and Physical Edge Identity**
> A successful `TopologicalSort` does not exclude mixed or undirected cycles. Use `DetectCycles` for the full relation. A single undirected edge cannot close a cycle by reversing itself; a distinct parallel edge can. Use known `Edge.ID` values when repairing topology, not a vertex-only witness as an edge identifier.

> [!IMPORTANT]
> **10. Cancellation and Identity-Safe Consumption**
> For request-scoped auditing, pass the request context to `DetectCyclesContext` or `HasCycleContext`. Never turn an error into a successful false summary. Keep witness tokens separate when serializing, caching, or deduplicating results; arbitrary IDs may contain delimiters or binary bytes.

---

## 4.10. Practical Recipes

*   **Bounded Dependency Inspection:** Run `DFS(g, start, WithMaxDepth(k))` for a DFS-tree depth bound. Use BFS for shortest-hop blast radius instead.
*   **Deterministic Crawler:** Use `WithContext(ctx)` and trigger `cancel()` from within an `OnVisit` hook once a domain condition is met. Process the partial `Visited` map.
*   **Release Planning:** Model CI/CD steps as directed precedence edges. Execute `TopologicalSort`; `ErrCycleDetected` rejects a circular dependency plan.
*   **Cycle Auditing:** Use `DetectCyclesContext(ctx, g)` to obtain structural witnesses. In a resource-allocation model, further domain conditions may be necessary to establish an actual deadlock.
*   **Repair and Recheck:** Remove a specific known invalid edge only after the audit returns; invoke `HasCycleContext` on the revised stable topology and check its error before interpreting the flag.
*   **Performance Hooks:** Keep `OnVisit` and `OnExit` hooks lightweight and side-effect aware, as they execute directly in the hot traversal paths.

---
**lvlath/dfs**: deterministic by contract, strict in witness semantics, and safe to compose.

> Next: [5. Shortest Paths: Dijkstra ->](DIJKSTRA.md)
