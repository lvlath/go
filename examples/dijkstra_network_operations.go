//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/dijkstra_network_operations.go ./examples/ukrainian_map_data.go. Historical map, multigraph and balanced-potential verification.
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
	"github.com/lvlath/go/numeric/matrix"
)

// buildTransport admits every historical fixture row. All costs are integer tenths
// of a kilometer, exactly represented in binary64. No current road access is inferred.
func buildTransport(roadsOnly bool) (*core.Graph, error) {
	g, err := core.NewGraph(core.WithWeighted(), core.WithDirected(false), core.WithMixedEdges(), core.WithMultiEdges())
	if err != nil {
		return nil, err
	}
	modes := []struct {
		name     string
		segments []WaySegment
		directed bool
	}{
		{"road", RoadNetwork, false}, {"rail", RailwayNetwork, false}, {"air", AirNetwork, true},
	}
	want := 0
	for i, mode := range modes {
		if roadsOnly && i != 0 {
			break
		}
		for j, edge := range mode.segments {
			units := math.Round(edge.KM * 10)
			if edge.From == "" || edge.To == "" || edge.From == edge.To || edge.KM <= 0 || math.IsNaN(edge.KM) || math.IsInf(edge.KM, 0) || units/10 != edge.KM || units > 1e9 {
				return nil, fmt.Errorf("invalid %s row %d", mode.name, j)
			}
			id := fmt.Sprintf("%s:%04d", mode.name, j)
			if _, err = g.AddEdge(edge.From, edge.To, units, core.WithID(id), core.WithEdgeDirected(mode.directed)); err != nil {
				return nil, fmt.Errorf("%s: %w", id, err)
			}
			want++
		}
	}
	if g.EdgeCount() != want {
		return nil, fmt.Errorf("transport lost records: %d/%d", g.EdgeCount(), want)
	}
	return g, nil
}

// transportOracle forms a directed cost projection by taking the minimum parallel
// arc, not summed capacity or first edge. This is intentionally a dense small-map
// audit; the production route engine still consumes the sparse original graph.
// The matrix is never exported back as original topology.
func transportOracle(g *core.Graph, wall float64) (matrix.Matrix, map[string]int, error) {
	ids := g.Vertices()
	n := len(ids)
	index := make(map[string]int, n)
	if n == 0 || n > 512 {
		return nil, nil, fmt.Errorf("transport oracle bound: %d", n)
	}
	for i, id := range ids {
		index[id] = i
	}
	d := make([]float64, n*n)
	for i := range d {
		d[i] = math.Inf(1)
	}
	for i := 0; i < n; i++ {
		d[i*n+i] = 0
	}
	for _, edge := range g.Edges() {
		if edge.Weight >= wall {
			continue
		}
		i, okI := index[edge.From]
		j, okJ := index[edge.To]
		if !okI || !okJ {
			return nil, nil, fmt.Errorf("missing endpoint %s", edge.ID)
		}
		d[i*n+j] = math.Min(d[i*n+j], edge.Weight)
		if !edge.Directed {
			d[j*n+i] = math.Min(d[j*n+i], edge.Weight)
		}
	}
	dense, err := matrix.NewPreparedDense(n, n, matrix.WithAllowInfDistances())
	if err != nil {
		return nil, nil, err
	}
	if err = dense.Fill(d); err != nil {
		return nil, nil, err
	}
	if err = matrix.APSPInPlace(dense); err != nil {
		return nil, nil, err
	}
	return dense, index, nil
}

// checkTransportPath verifies original IDs, direction, wall and integer cost.
// No assumption that a vertex pair uniquely identifies an edge in a multigraph.
func checkTransportPath(g *core.Graph, r *dijkstra.PathResult, source, target string, want, wall float64) error {
	if r == nil || r.Reachable != (!math.IsInf(want, 1)) || r.Distance != want {
		return fmt.Errorf("route %s -> %s disagrees with oracle %g", source, target, want)
	}
	if !r.Reachable {
		return nil
	}
	v, e, err := r.Path()
	if err != nil {
		return err
	}
	if len(v) == 0 || len(v) != len(e)+1 || v[0] != source || v[len(v)-1] != target {
		return fmt.Errorf("malformed path witness")
	}
	total := 0.0
	for i, id := range e {
		edge, err := g.GetEdge(id)
		if err != nil {
			return err
		}
		if edge.Weight >= wall || !((edge.From == v[i] && edge.To == v[i+1]) || (!edge.Directed && edge.From == v[i+1] && edge.To == v[i])) {
			return fmt.Errorf("invalid witness edge %s", id)
		}
		total += edge.Weight
	}
	if total != want {
		return fmt.Errorf("witness sum %g != %g", total, want)
	}
	return nil
}

// compareTransportRoutes uses a conservative consistent potential. For each
// admitted arc, distance-to-target (from-source) comes from an independent
// Floyd closure. Half those exact integer distances are consistent. Unreachable
// vertices use a finite cap chosen from the largest finite potential, so an arc
// into an unreachable-to-target region cannot break consistency. The reverse
// inequality is checked by the actual balanced-search facade. This validates
// the algorithm; it is NOT a claim of acceleration over a precomputed oracle.
func compareTransportRoutes(g *core.Graph, source, target string, wall float64) error {
	m, index, err := transportOracle(g, wall)
	if err != nil {
		return err
	}
	si, okS := index[source]
	ti, okT := index[target]
	if !okS || !okT {
		return fmt.Errorf("unknown terminal")
	}
	want, err := m.At(si, ti)
	if err != nil {
		return err
	}
	f, b := make(map[string]float64, len(index)), make(map[string]float64, len(index))
	maxF, maxB := 0.0, 0.0
	for _, id := range g.Vertices() {
		i := index[id]
		x, err := m.At(i, ti)
		if err != nil {
			return err
		}
		y, err := m.At(si, i)
		if err != nil {
			return err
		}
		f[id] = x
		b[id] = y
		if !math.IsInf(x, 1) {
			maxF = math.Max(maxF, x)
		}
		if !math.IsInf(y, 1) {
			maxB = math.Max(maxB, y)
		}
	}
	for _, id := range g.Vertices() {
		if math.IsInf(f[id], 1) {
			f[id] = maxF
		}
		if math.IsInf(b[id], 1) {
			b[id] = maxB
		}
		f[id] *= 0.5
		b[id] *= 0.5
	}
	forward := func(id string) (float64, error) {
		v, ok := f[id]
		if !ok {
			return 0, fmt.Errorf("unknown heuristic ID %q", id)
		}
		return v, nil
	}
	backward := func(id string) (float64, error) {
		v, ok := b[id]
		if !ok {
			return 0, fmt.Errorf("unknown heuristic ID %q", id)
		}
		return v, nil
	}
	opts := []dijkstra.SearchOption{dijkstra.WithSearchInfEdgeThreshold(wall)}
	one, err := dijkstra.Search(g, source, target, opts...)
	if err != nil {
		return err
	}
	two, err := dijkstra.Bidirectional(g, source, target, opts...)
	if err != nil {
		return err
	}
	astar, err := dijkstra.AStar(g, source, target, forward, opts...)
	if err != nil {
		return err
	}
	balanced, err := dijkstra.BidirectionalAStar(g, source, target, forward, backward, opts...)
	if err != nil {
		return err
	}
	for _, r := range []*dijkstra.PathResult{one, two, astar, balanced} {
		if err = checkTransportPath(g, r, source, target, want, wall); err != nil {
			return err
		}
	}
	all, err := dijkstra.Dijkstra(g, source, dijkstra.WithInfEdgeThreshold(wall))
	if err != nil {
		return err
	}
	dist, err := all.DistanceTo(target)
	if err != nil {
		return err
	}
	if dist != want {
		return fmt.Errorf("SSSP disagrees with Floyd")
	}
	detailf("%s -> %s, wall=%g km: reachable=%t distance=%.1f km\n", source, target, wall/10, one.Reachable, one.Distance/10)
	if one.Reachable {
		detailf("  route=%v original_edges=%v\n", one.Vertices, one.EdgeIDs)
	}
	return nil
}

func runTransportMap() error {
	detailln("Historical multimodal fixture; not a live navigation service")
	for _, onlyRoads := range []bool{true, false} {
		g, err := buildTransport(onlyRoads)
		if err != nil {
			return err
		}
		before := g.EdgeCount()
		components, err := bfs.Components(context.Background(), core.UnweightedView(g))
		if err != nil {
			return err
		}
		count := 0
		for _, component := range components.Components {
			count += len(component)
		}
		if count != g.VertexCount() {
			return fmt.Errorf("weak component coverage %d/%d", count, g.VertexCount())
		}
		empty := g.CloneEmpty()
		if empty.VertexCount() != g.VertexCount() || empty.EdgeCount() != 0 {
			return fmt.Errorf("CloneEmpty lost domain")
		}
		short, err := g.FilterEdges(func(edge core.Edge) bool { return edge.Weight <= 3000 })
		if err != nil {
			return err
		}
		for _, edge := range short {
			if edge.Weight > 3000 {
				return fmt.Errorf("edge filter admitted %s", edge.ID)
			}
		}
		if g.EdgeCount() != before {
			return fmt.Errorf("FilterEdges mutated source")
		}
		neighbors, err := g.Neighbors(Kyiv)
		if err != nil {
			return err
		}
		detailf("road_only=%t vertices=%d edges=%d components=%d short_links=%d Kyiv_neighbors=%d\n", onlyRoads, g.VertexCount(), before, components.Count, len(short), len(neighbors))
		// Preserve all original hubs and both radius/wall regimes from the map demo.
		baseline, err := dijkstra.Dijkstra(g, Kyiv)
		if err != nil {
			return err
		}
		radius, err := dijkstra.Dijkstra(g, Kyiv, dijkstra.WithMaxDistance(5500))
		if err != nil {
			return err
		}
		for _, city := range []string{Boryspil, Zhytomyr, Poltava, Lviv, Odesa, Kharkiv, Dnipro, Simferopol, Sevastopol} {
			if !g.HasVertex(city) {
				return fmt.Errorf("missing hub %s", city)
			}
			x, err := baseline.DistanceTo(city)
			if err != nil {
				return err
			}
			y, err := radius.DistanceTo(city)
			if err != nil {
				return err
			}
			want := x
			if x > 5500 {
				want = math.Inf(1)
			}
			if y != want {
				return fmt.Errorf("radius policy changed %s", city)
			}
			detailf("  hub=%s base=%.1f radius=%.1f km\n", city, x/10, y/10)
		}
		if err = compareTransportRoutes(g, Kyiv, Lviv, math.Inf(1)); err != nil {
			return err
		}
		if err = compareTransportRoutes(g, Kyiv, Sevastopol, 4500); err != nil {
			return err
		}
		if g.EdgeCount() != before {
			return fmt.Errorf("search mutated source topology")
		}
	}
	return nil
}

// logisticsEdge records one real distribution link with its stable edge identity.
// Undirected last-mile delivery is explicitly distinguished from one-way trunk routes.
// Implementation:
//   - Stage 1: Store original endpoint IDs, a finite cost, and a unique edge ID.
//   - Stage 2: Mark the single shared segment without fabricating a reverse edge.
//   - Stage 3: Pass this value to the graph's normal AddEdge API.
//
// Behavior highlights:
//   - Parallel links remain distinct even when their endpoints are identical.
//
// Inputs:
//   - from, to, id: original vertex/edge IDs; weight: non-negative route cost.
//   - shared: whether the segment supports travel in both directions.
//
// Returns:
//   - logisticsEdge: an immutable scenario fixture value.
//
// Errors:
//   - None directly; AddEdge checks topology and weight policy.
//
// Determinism:
//   - A fixed literal slice determines insertion order and edge identity.
//
// Complexity:
//   - Time O(1), Space O(1) per fixture entry.
//
// Notes:
//   - The Graph, not this value, owns permitted traversal directions.
//
// AI-Hints:
//   - Do not infer an original EdgeID from a vertex pair in a multigraph.
type logisticsEdge struct {
	from, to, id string
	weight       float64
	shared       bool
}

// runLogisticsScenario compares full SSSP and two target-search entry points.
// It demonstrates equal optimal costs, original multigraph edge IDs and policy isolation.
// Implementation:
//   - Stage 1: Build a directed/mixed distribution graph and block degraded links by policy.
//   - Stage 2: Run full SSSP, target Dijkstra and bidirectional Dijkstra on the same graph.
//   - Stage 3: Verify witness agreement and report an unreachable, but known, destination.
//
// Behavior highlights:
//   - A cheaper three-edge delivery wins over parallel express and delayed direct links.
//   - The shared last-mile edge permits a valid reverse query without reversing trunk links.
//
// Inputs:
//   - None; all edge IDs, route costs and policy thresholds are fixed constants.
//
// Returns:
//   - error: nil only after checking all graph operations, searches and witnesses.
//
// Errors:
//   - Preserves construction, Search, Dijkstra and result-surface errors.
//   - Returns a descriptive validation error if public results disagree.
//
// Determinism:
//   - Stable IDs and strictly cheaper optimal route; no map output or random seeds.
//
// Complexity:
//   - Time includes three shortest-path runs and preparation; Space O(V+E) plus outputs.
//
// Notes:
//   - Runtime wall policy does not remove or rewrite any original graph edge.
//
// AI-Hints:
//   - Use Dijkstra only when all-source distances are required; use Search for one target.
//   - Compare original EdgeIDs as well as cost to retain multigraph provenance.
func runLogisticsScenario() error {
	const (
		source  = "warehouse"
		target  = "clinic"
		blocked = "isolated"
		wall    = 8.0
	)

	graph, err := core.NewMixedGraph(core.WithWeighted(), core.WithDirected(true), core.WithMultiEdges())
	if err != nil {
		return fmt.Errorf("new logistics graph: %w", err)
	}

	links := []logisticsEdge{
		{source, "hub:north", "north", 2, false},
		{source, "hub:south", "south", 4, false},
		{"hub:north", "transfer", "north_to_transfer", 2, false},
		{"hub:south", "transfer", "south_to_transfer", 1, false},
		{"transfer", target, "last_mile", 1, true},
		{source, target, "express", 7, false},
		{source, target, "slow_direct", 9, false},
		{"hub:north", target, "congested", 10, false},
		{source, blocked, "isolated_link", 12, false},
	}
	for _, link := range links {
		options := []core.EdgeOption{core.WithID(link.id)}
		if link.shared {
			options = append(options, core.WithEdgeDirected(false))
		}
		if _, err = graph.AddEdge(link.from, link.to, link.weight, options...); err != nil {
			return fmt.Errorf("add edge %q: %w", link.id, err)
		}
	}

	// SSSP publishes the entire distance domain; target Search avoids claiming
	// that all tentative labels are finalized and retains every selected EdgeID.
	all, err := dijkstra.Dijkstra(graph, source,
		dijkstra.WithPathTracking(), dijkstra.WithInfEdgeThreshold(wall))
	if err != nil {
		return fmt.Errorf("full SSSP: %w", err)
	}
	legacyPath, err := all.PathTo(target)
	if err != nil {
		return fmt.Errorf("full SSSP witness: %w", err)
	}
	legacyCost, err := all.DistanceTo(target)
	if err != nil {
		return fmt.Errorf("full SSSP cost: %w", err)
	}

	targetPath, err := dijkstra.Search(graph, source, target,
		dijkstra.WithSearchInfEdgeThreshold(wall))
	if err != nil {
		return fmt.Errorf("target Dijkstra: %w", err)
	}
	bidirectional, err := dijkstra.Bidirectional(graph, source, target,
		dijkstra.WithSearchInfEdgeThreshold(wall))
	if err != nil {
		return fmt.Errorf("bidirectional Dijkstra: %w", err)
	}

	// Verify cross-method agreement without conflating the two result types.
	if !targetPath.Reachable || !bidirectional.Reachable ||
		targetPath.Distance != legacyCost || bidirectional.Distance != legacyCost ||
		!slices.Equal(targetPath.Vertices, legacyPath) ||
		!slices.Equal(targetPath.EdgeIDs, bidirectional.EdgeIDs) {
		return fmt.Errorf("routing methods disagree on the original optimal route")
	}

	unreachable, err := all.DistanceTo(blocked)
	if err != nil {
		return fmt.Errorf("known isolated destination: %w", err)
	}
	if !math.IsInf(unreachable, 1) {
		return fmt.Errorf("blocked destination must have +Inf, got %g", unreachable)
	}

	// The last-mile shared edge remains traversable backward, but its original
	// ID is preserved; no synthetic reverse identifier is manufactured.
	reverse, err := dijkstra.Search(graph, target, "transfer",
		dijkstra.WithSearchInfEdgeThreshold(wall))
	if err != nil {
		return fmt.Errorf("reverse last-mile route: %w", err)
	}
	if !reverse.Reachable || reverse.Distance != 1 ||
		!slices.Equal(reverse.EdgeIDs, []string{"last_mile"}) {
		return fmt.Errorf("shared edge lost reverse orientation or identity")
	}

	detailf("sssp: %.0f %v\n", legacyCost, legacyPath)
	detailf("target: %.0f %v\n", targetPath.Distance, targetPath.EdgeIDs)
	detailf("bidirectional: %.0f %v\n", bidirectional.Distance, bidirectional.EdgeIDs)
	detailf("isolated: %g\n", unreachable)
	detailf("reverse: %.0f %v\n", reverse.Distance, reverse.EdgeIDs)
	return nil
}

// runBalancedFailoverScenario compares a heuristic-guided route with original D-2.
// It uses exact directional potentials, verifies a cheaper late witness and enforces cutoff.
// Implementation:
//   - Stage 1: Build the directed six-node failover graph and finite integer weight model.
//   - Stage 2: Supply consistent distance-to-target and distance-from-source estimates.
//   - Stage 3: Run both bidirectional kernels, check provenance and reject a too-small cutoff.
//
// Behavior highlights:
//   - A first complete route costs 101, but the optimal route through B costs 52.
//   - Balanced heap priorities never replace original-cost EdgeIDs or cutoff units.
//
// Inputs:
//   - None; all graph weights and heuristic tables are immutable literal fixture data.
//
// Returns:
//   - error: nil only after the balanced result matches unshifted D-2.
//
// Errors:
//   - Preserves all graph, callback and search failures with their originating causes.
//
// Determinism:
//   - One callback per vertex per direction in lexical order; stable unique optimum.
//
// Complexity:
//   - Time includes O(V+E) construction and two O((V+A)log(A+1)) search kernels.
//   - Space O(V+E+A) for one search at a time and detached witness values.
//
// Notes:
//   - The asymmetric graph deliberately omits reverse links; backward search uses in-arcs.
//
// AI-Hints:
//   - Do not use the sum of reduced priorities as an original-cost cutoff.
//   - A complete but inferior first connection is not a stopping certificate.
func runBalancedFailoverScenario() error {
	const (
		source       = "S"
		target       = "T"
		maximumCost  = 52.0
		excludedCost = 51.0
	)
	graph, err := core.NewGraph(core.WithDirected(true), core.WithWeighted())
	if err != nil {
		return fmt.Errorf("new service graph: %w", err)
	}
	links := []struct {
		from, to, id string
		cost         float64
	}{
		{source, "A", "startA", 1},
		{"A", target, "finishA", 100},
		{source, "B", "startB", 50},
		{"B", target, "finishB", 2},
		{source, "C", "startC", 4},
		{"C", "D", "middleCD", 4},
		{"D", target, "finishD", 60},
		{"A", "D", "middleAD", 9},
		{"C", "B", "middleCB", 100},
	}
	for _, link := range links {
		if _, err = graph.AddEdge(link.from, link.to, link.cost, core.WithID(link.id)); err != nil {
			return fmt.Errorf("add %q: %w", link.id, err)
		}
	}

	// Both tables are exact shortest distances on the original directed graph.
	// Consequently each directional consistency inequality is independently true.
	toTarget := map[string]float64{"S": 52, "A": 69, "B": 2, "C": 64, "D": 60, "T": 0}
	fromSource := map[string]float64{"S": 0, "A": 1, "B": 50, "C": 4, "D": 8, "T": 52}
	toCalls, fromCalls := 0, 0
	forwardEstimate := func(id string) (float64, error) {
		toCalls++
		value, ok := toTarget[id]
		if !ok {
			return 0, fmt.Errorf("unknown target-potential vertex %q", id)
		}
		return value, nil
	}
	backwardEstimate := func(id string) (float64, error) {
		fromCalls++
		value, ok := fromSource[id]
		if !ok {
			return 0, fmt.Errorf("unknown source-potential vertex %q", id)
		}
		return value, nil
	}

	balanced, err := dijkstra.BidirectionalAStar(
		graph, source, target, forwardEstimate, backwardEstimate,
		dijkstra.WithSearchMaxDistance(maximumCost),
	)
	if err != nil {
		return fmt.Errorf("balanced bidirectional A*: %w", err)
	}
	ordinary, err := dijkstra.Bidirectional(graph, source, target,
		dijkstra.WithSearchMaxDistance(maximumCost))
	if err != nil {
		return fmt.Errorf("unshifted bidirectional Dijkstra: %w", err)
	}
	path, edgeIDs, err := balanced.Path()
	if err != nil {
		return fmt.Errorf("balanced witness: %w", err)
	}
	if balanced.Distance != maximumCost || ordinary.Distance != maximumCost ||
		!slices.Equal(path, []string{source, "B", target}) ||
		!slices.Equal(edgeIDs, []string{"startB", "finishB"}) ||
		!slices.Equal(edgeIDs, ordinary.EdgeIDs) ||
		toCalls != len(toTarget) || fromCalls != len(fromSource) {
		return fmt.Errorf("balanced result, original edge IDs or callback counts disagree")
	}

	// The same graph remains reachable, but the stricter original-cost budget
	// rules out every complete path. Shifted queue keys are never cutoff values.
	blocked, err := dijkstra.BidirectionalAStar(
		graph, source, target,
		func(id string) (float64, error) { return toTarget[id], nil },
		func(id string) (float64, error) { return fromSource[id], nil },
		dijkstra.WithSearchMaxDistance(excludedCost),
	)
	if err != nil {
		return fmt.Errorf("bounded balanced bidirectional A*: %w", err)
	}
	if blocked.Reachable || !math.IsInf(blocked.Distance, 1) {
		return fmt.Errorf("cutoff %g admitted route %g", excludedCost, blocked.Distance)
	}

	detailf("balanced: %.0f %v %v\n", balanced.Distance, path, edgeIDs)
	detailf("bidirectional: %.0f %v\n", ordinary.Distance, ordinary.EdgeIDs)
	detailf("cutoff-%.0f: %g\n", excludedCost, blocked.Distance)
	detailf("heuristic-calls: %d %d\n", toCalls, fromCalls)
	return nil
}

func runSignedPotentialRegression() error {
	graph, err := core.NewGraph(core.WithWeighted(), core.WithDirected(true))
	if err != nil {
		return err
	}

	// The first meeting at 101 must not hide the optimal route at 52.
	for _, edge := range []struct {
		from, to, id string
		cost         float64
	}{
		{"S", "A", "startA", 1},
		{"A", "T", "finishA", 100},
		{"S", "B", "startB", 50},
		{"B", "T", "finishB", 2},
	} {
		if _, err = graph.AddEdge(edge.from, edge.to, edge.cost, core.WithID(edge.id)); err != nil {
			return err
		}
	}

	// Both callbacks are consistent on every original directed arc.
	toward := map[string]float64{"S": -100, "A": -100, "B": -100, "T": 0}
	from := map[string]float64{"S": 0, "A": -100, "B": -100, "T": -100}
	toTarget := func(id string) (float64, error) { return toward[id], nil }
	fromSource := func(id string) (float64, error) { return from[id], nil }

	result, err := dijkstra.BidirectionalAStar(
		graph, "S", "T", toTarget, fromSource,
		dijkstra.WithSearchMaxDistance(52),
	)
	if err != nil {
		return err
	}
	vertices, edges, err := result.Path()
	if err != nil {
		return err
	}
	if !result.Reachable || result.Distance != 52 || !slices.Equal(vertices, []string{"S", "B", "T"}) || !slices.Equal(edges, []string{"startB", "finishB"}) {
		return fmt.Errorf("signed balanced potential lost the original optimum")
	}
	detailln("signed-potential:", result.Distance, vertices, edges)
	return nil
}

// Diagnostic helpers always publish computed evidence.
func detailf(format string, args ...any) {
	fmt.Printf(format, args...)
}
func detailln(args ...any) {
	fmt.Println(args...)
}

func main() {
	flag.Bool("v", true, "deprecated: full report is always printed")
	flag.Parse()
	if err := runTransportMap(); err != nil {
		fmt.Fprintln(os.Stderr, "runTransportMap:", err)
		os.Exit(1)
	}
	if err := runLogisticsScenario(); err != nil {
		fmt.Fprintln(os.Stderr, "runLogisticsScenario:", err)
		os.Exit(1)
	}
	if err := runBalancedFailoverScenario(); err != nil {
		fmt.Fprintln(os.Stderr, "runBalancedFailoverScenario:", err)
		os.Exit(1)
	}
	if err := runSignedPotentialRegression(); err != nil {
		fmt.Fprintln(os.Stderr, "runSignedPotentialRegression:", err)
		os.Exit(1)
	}
	// Expected output lines:
	// reverse: 1 [last_mile]
	// balanced: 52 [S B T] [startB finishB]
}
