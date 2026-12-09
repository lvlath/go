# graph - domain navigation

This README is for the proposed relocated directory, **not current `main`**. The family owns 10 algorithm packages; it is not a Go package or an import layer. See [package layout](../docs/PACKAGE_LAYOUT.md), [composition maps](../docs/PACKAGE_COMPOSITION.md) and [examples](../examples/README.md).

| Package | Owning contract | Detailed guide |
| --- | --- | --- |
| `core` | [doc.go](core/doc.go) | [Guide](../docs/CORE.md) |
| `builder` | [doc.go](builder/doc.go) | [GoDoc](builder/doc.go) |
| `gridgraph` | [doc.go](gridgraph/doc.go) | [Guide](../docs/GRID_GRAPH.md) |
| `bfs` | [doc.go](bfs/doc.go) | [Guide](../docs/BFS.md) |
| `dfs` | [doc.go](dfs/doc.go) | [Guide](../docs/DFS.md) |
| `dijkstra` | [doc.go](dijkstra/doc.go) | [Guide](../docs/DIJKSTRA.md) |
| `mst` | [doc.go](mst/doc.go) | [Guide](../docs/MST.md) |
| `flow` | [doc.go](flow/doc.go) | [Guide](../docs/FLOW.md) |
| `match` | [doc.go](match/doc.go) | [Guide](../docs/MATCH.md) |
| `tsp` | [doc.go](tsp/doc.go) | [Guide](../docs/TSP.md) |

Import the selected package using the module path declared by the relocated `go.mod`; do not import the family directory itself. Preserve all existing package names, APIs and numerical contracts.
