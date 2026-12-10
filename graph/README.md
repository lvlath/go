# Graph algorithms & discrete optimization

**Topology, routing, connectivity, capacity and combinatorial optimization.**

This family models systems as vertices, edges and admissible costs or capacities. It owns the graph substrate, deterministic construction, traversal and discrete optimization kernels for questions such as reachability, shortest routes, connecting required sites, bottleneck analysis and tours.

The important distinction is the objective: the fewest hops, least path cost, minimum installed network, maximum transferable flow, optimal pairing and minimum tour are different mathematical problems. Select the solver only after defining the topology, edge meaning and required witness.

This directory groups 10 public algorithm packages within one Go module. Import the selected package as `github.com/lvlath/go/graph/<package>`; the family itself is a navigation directory, not an aggregate API.

## Choose a package

| Package / contract | Responsibility | When to choose it | Guide |
| --- | --- | --- | --- |
| [`core`](core/doc.go) | Capability-driven graph topology; stable edge IDs, orientation, adjacency and deterministic traversal surfaces. | Construct or inspect the graph; not a solver. | [Guide](../docs/CORE.md) |
| [`builder`](builder/doc.go) | Deterministic graph and numerical fixtures for reproducible workloads. | Generate controlled inputs for examples, tests and benchmarks. | [GoDoc](builder/doc.go) |
| [`gridgraph`](gridgraph/doc.go) | Rectangular lattices, island analysis, 0-1 expansion and graph conversion. | Work with cell connectivity or adapt a grid to `core.Graph`. | [Guide](../docs/GRID_GRAPH.md) |
| [`bfs`](bfs/doc.go) | Minimum-hop paths, weak components and traversal records. | Unweighted topology or an explicit unweighted projection. | [Guide](../docs/BFS.md) |
| [`dfs`](dfs/doc.go) | Depth-first forests, finish order, cycle witnesses and topological sort. | Inspect structure and dependencies rather than minimize path cost. | [Guide](../docs/DFS.md) |
| [`dijkstra`](dijkstra/doc.go) | Full single-source shortest paths and target Dijkstra, bidirectional and consistent A* variants. | Admitted nonnegative path costs; original-edge path witnesses. | [Guide](../docs/DIJKSTRA.md) |
| [`mst`](mst/doc.go) | Prim/Kruskal MST or MSF, KMB graph Steiner approximation, tree-covering walks. | Connect all vertices or selected terminals; keep installed cost distinct from travel distance. | [Guide](../docs/MST.md) |
| [`flow`](flow/doc.go) | Ford-Fulkerson, Edmonds-Karp and Dinic max flow; residual and cut evidence. | Capacity constraints and bottlenecks, not shortest routes. | [Guide](../docs/FLOW.md) |
| [`match`](match/doc.go) | Minimum-weight perfect matching; exact-or-error Blossom and explicit Greedy. | Pair an admitted even subset; Greedy is not an exact substitute. | [Guide](../docs/MATCH.md) |
| [`tsp`](tsp/doc.go) | TSP/ATSP, exact small-instance search, Christofides and local tour improvement. | Visit a complete required set under the selected tour and metricity contract. | [Guide](../docs/TSP.md) |

## How these packages compose

```text
                 builder / gridgraph
                          │
                          ▼
                      core.Graph
                          │
     ┌──────────┬─────────┼──────────┬───────────┐
     ▼          ▼         ▼          ▼           ▼
    bfs        dfs     dijkstra    flow      matrix*
    hops     structure   costs    capacity       │
                          ║                      ├──► match
                          ▼                      │       ║
                    mst (Steiner)                ▼       ▼
                      tree/walk                 tsp (Christofides)

     core.Graph ──► mst (Prim/Kruskal) independently
```
`matrix*` lives in [`numeric`](../numeric/README.md). The caller chooses its graph projection or supplies a separate cost matrix. Double-line arrows mark selected internal reuse: Steiner uses Dijkstra; Christofides uses Match. The latter is not required by every TSP solver.

## Contract boundaries

- Keep edge IDs, orientation, weights and graph stability explicit. For hop-only analysis of a weighted graph, construct `core.UnweightedView` deliberately.
- Dijkstra requires admitted nonnegative costs; flow requires capacities; MST/MSF has its own undirected weight contract. A closure is an artifact of indirect travel, not original topology.
- Check the witness and status promised by the selected solver. Unreachable vertices, disconnected forests, resource interruption and approximate results are distinct outcomes. Christofides' ratio requires its metric and matching assumptions.

## Applied workflows

- [Infrastructure resilience](../examples/infrastructure_resilience.go) — Audit routing, dense graph representation and capacity cuts on a service graph.
- [Steiner networks](../examples/mst_steiner_networks.go) — Compare installed network cost with covering-walk distance.
- [Medical dispatch](../examples/tsp_medical_dispatch.go) — Compare pairing and tour optimization under explicit costs.

From the repository root, `go test ./graph/...` runs this family's package tests. See [runnable scenarios](../examples/README.md) for standalone commands and expected outputs.

[Repository](../README.md) · [Package index](../docs/README.md) · [Composition maps](../docs/PACKAGE_COMPOSITION.md) · [Package layout](../docs/PACKAGE_LAYOUT.md) · [Engineering standard](../docs/lvlath_UES.md)
