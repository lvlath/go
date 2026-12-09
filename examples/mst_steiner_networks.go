//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/mst_steiner_networks.go. Three full installation and inspection fixtures.
package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"slices"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
	"github.com/lvlath/go/graph/mst"
)

// main builds a finite undirected chiplet candidate graph and demonstrates terminal-only design.
// It prints independently meaningful unique-edge costs and actual repeated traversal costs.
// Implementation:
//   - Stage 1: Construct an auditable original-ID channel catalog.
//   - Stage 2: Compare a full-graph MST with KMB for critical compute blocks.
//   - Stage 3: Build closed and fixed-end inspection routes on the selected KMB tree.
//
// Behavior highlights:
//   - The full MST must also connect the unused relay; KMB is allowed to exclude it.
//
// Inputs:
//   - Fixed weighted channel records, with no configuration or external files.
//
// Returns:
//   - Deterministic output showing original selected IDs and two route lengths.
//
// Errors:
//   - Every setup and algorithm failure is returned to the command boundary.
//
// Determinism:
//   - Candidate IDs, terminal ordering, and tree-walk neighbor sorting are fixed.
//
// Complexity:
//   - KMB uses (k-1+g) public SSSP runs and O(k^2) terminal closure data.
//
// Notes:
//   - Costs are schematic reservation units, not timing-accurate chip routing sign-off.
//
// AI-Hints:
//   - Do not count the cost of repeated walk steps as the cost of the installed network.
//   - The walk covers the selected tree, not any shorter external-graph shortcut.
func runChiplet() error {
	graph, err := core.NewGraph(core.WithWeighted())
	if err != nil {
		return err
	}

	// A shared fabric hub is cheaper than any direct CPU/GPU/DSP/NPU connection.
	for _, channel := range []struct {
		id, from, to string
		cost         float64
	}{
		{"CPU-NOC", "CPU", "NoC", 2},
		{"DSP-NOC", "DSP", "NoC", 2},
		{"GPU-NOC", "GPU", "NoC", 2},
		{"NPU-NOC", "NPU", "NoC", 2},
		{"CPU-DSP", "CPU", "DSP", 5},
		{"CPU-GPU", "CPU", "GPU", 5},
		{"CPU-NPU", "CPU", "NPU", 5},
		{"DSP-GPU", "DSP", "GPU", 5},
		{"DSP-NPU", "DSP", "NPU", 5},
		{"GPU-NPU", "GPU", "NPU", 5},
		{"NOC-RELAY", "NoC", "Relay", 7},
		{"RELAY-GPU", "Relay", "GPU", 8},
		{"RELAY-DSP", "Relay", "DSP", 9},
	} {
		if _, err = graph.AddEdge(channel.from, channel.to, channel.cost, core.WithID(channel.id)); err != nil {
			return err
		}
	}

	// A full MST must connect Relay even though it is not an installation target.
	full, err := mst.Kruskal(graph)
	if err != nil {
		return err
	}
	network, err := mst.SteinerTree(graph, []string{"GPU", "CPU", "NPU", "DSP"})
	if err != nil {
		return err
	}
	closed, err := mst.SteinerWalk(network, "CPU", "CPU")
	if err != nil {
		return err
	}
	fixed, err := mst.SteinerWalk(network, "CPU", "GPU")
	if err != nil {
		return err
	}

	if full.TotalWeight != 15 || network.TotalWeight != 8 || closed.Distance != 16 || fixed.Distance != 12 || len(network.Edges) != 4 {
		return fmt.Errorf("chiplet installation/inspection costs disagree with independent fixture values")
	}
	// The invariant output is stable even if an equal-weight graph admits multiple MSTs.
	detailf("full_mst=%.0f steiner=%.0f terminals=%d selected_edges=%d\n",
		full.TotalWeight, network.TotalWeight, len(network.Terminals), len(network.Edges))
	detailf("closed=%.0f fixed=%.0f closed_passages=%d fixed_passages=%d\n",
		closed.Distance, fixed.Distance, len(closed.EdgeIDs), len(fixed.EdgeIDs))
	for _, edge := range network.Edges {
		detailf("selected=%s %s--%s weight=%.0f\n", edge.ID, edge.From, edge.To, edge.Weight)
	}
	return nil
}

// main constructs parallel fiber routes and certifies route passages against installed original edges.
// It demonstrates why vertex pairs cannot replace original Edge.ID as the identity of a physical link.
// Implementation:
//   - Stage 1: Create a weighted multigraph with parallel zero-cost and expensive links.
//   - Stage 2: Compare both Steiner memory modes over the same terminal requirement.
//   - Stage 3: Traverse the installed network and print each recorded original-ID passage.
//
// Behavior highlights:
//   - The cheaper lexical parallel ID is selected while nonterminal detours are excluded.
//
// Inputs:
//   - A fixed twelve-edge multigraph and three required exchange endpoints.
//
// Returns:
//   - Identical network witnesses for both modes and a fully ordered covering walk.
//
// Errors:
//   - Construction, shortest-path, walk validation, and cost failures abort explicitly.
//
// Determinism:
//   - Edge selection uses original (Weight, Edge.ID); walk uses canonical neighbors.
//
// Complexity:
//   - KMB uses k-1 source searches plus selected recomputations; walk traverses O(E) steps.
//
// Notes:
//   - SSSP may reconstruct a vertex path; the selected minimal parallel Edge.ID is validated.
//
// AI-Hints:
//   - Do not conflate a repeated walk EdgeID with a duplicate installed network edge.
//   - The number of actual passages can exceed the number of unique installed edges.
func runFiber() error {
	graph, err := core.NewGraph(core.WithWeighted(), core.WithMultiEdges())
	if err != nil {
		return err
	}
	for _, link := range []struct {
		id, from, to string
		cost         float64
	}{
		{"z-supply", "HQ", "SW", 0},
		{"a-supply", "SW", "HQ", 0},
		{"lab", "LAB", "SW", 2},
		{"backup", "SW", "DR", 3},
		{"HQ-LAB", "HQ", "LAB", 7},
		{"HQ-DR", "HQ", "DR", 9},
		{"LAB-DR", "LAB", "DR", 8},
		{"HQ-POP", "HQ", "POP", 9},
		{"LAB-POP", "LAB", "POP", 9},
		{"DR-POP", "DR", "POP", 9},
		{"POP-PEER", "POP", "PEER", 2},
		{"PEER-SW", "PEER", "SW", 9},
	} {
		if _, err = graph.AddEdge(link.from, link.to, link.cost, core.WithID(link.id)); err != nil {
			return err
		}
	}

	terminals := []string{"LAB", "HQ", "DR"}
	recomputed, err := mst.SteinerTree(graph, terminals,
		mst.WithSteinerPathStorage(mst.SteinerRecomputePaths))
	if err != nil {
		return err
	}
	retained, err := mst.SteinerTree(graph, terminals,
		mst.WithSteinerPathStorage(mst.SteinerRetainPaths))
	if err != nil {
		return err
	}
	if !slices.Equal(recomputed.Edges, retained.Edges) {
		return fmt.Errorf("witness-storage mode changed the original-edge network")
	}
	walk, err := mst.SteinerWalk(retained, "HQ", "DR")
	if err != nil {
		return err
	}

	if retained.TotalWeight != 5 || walk.Distance != 7 || len(walk.EdgeIDs) != len(walk.Vertices)-1 {
		return fmt.Errorf("fiber network or walk cost mismatch")
	}
	short, err := dijkstra.Search(graph, walk.StartID, walk.EndID)
	if err != nil {
		return err
	}
	if !short.Reachable || short.Distance > walk.Distance {
		return fmt.Errorf("tree-covering walk is cheaper than unrestricted shortest path")
	}
	detailf("same_network=%t installed_cost=%.0f walk_distance=%.0f\n",
		slices.Equal(recomputed.Edges, retained.Edges), retained.TotalWeight, walk.Distance)
	for index, edgeID := range walk.EdgeIDs {
		detailf("step=%d %s -> %s via=%s\n", index+1,
			walk.Vertices[index], walk.Vertices[index+1], edgeID)
	}
	return nil
}

// main contrasts strict full-vertex connectivity with terminal-only network design.
// Nonterminal island links remain valid inputs but do not have to belong to the selected network.
// Implementation:
//   - Stage 1: Build an emergency network with three required facilities and a separate island.
//   - Stage 2: Classify the strict MST error and compute a KMB terminal-covering backbone.
//   - Stage 3: Price a fixed-end service run that covers every installed tree edge.
//
// Behavior highlights:
//   - ErrDisconnected is not interchangeable with ErrDisconnectedTerminals.
//
// Inputs:
//   - A disconnected source graph with finite nonnegative candidate links.
//
// Returns:
//   - Distinct graph-connectivity states, original KMB network edges, and passage cost.
//
// Errors:
//   - Only the expected strict MST disconnection is handled as a domain result.
//
// Determinism:
//   - Terminals and original edges are canonicalized in the returned Steiner network.
//
// Complexity:
//   - A full MST sorts E candidates; KMB executes source-grouped SSSP and two MST selections.
//
// Notes:
//   - An unrelated island may be omitted from a valid terminal network.
//
// AI-Hints:
//   - Do not silently switch to forest mode to conceal disconnected required terminals.
//   - A covering walk is optimal on the selected tree, not necessarily in the full graph.
func runEmergency() error {
	graph, err := core.NewGraph(core.WithWeighted())
	if err != nil {
		return err
	}
	for _, link := range []struct {
		id, from, to string
		cost         float64
	}{
		{"depot-hub", "Depot", "Hub", 2},
		{"hospital-hub", "Hospital", "Hub", 1},
		{"shelter-hub", "Shelter", "Hub", 3},
		{"depot-hospital", "Depot", "Hospital", 7},
		{"depot-shelter", "Depot", "Shelter", 9},
		{"hospital-shelter", "Hospital", "Shelter", 9},
		{"depot-east", "Depot", "East", 7},
		{"hospital-east", "Hospital", "East", 8},
		{"shelter-east", "Shelter", "East", 7},
		{"hub-east", "Hub", "East", 7},
		{"east-west", "East", "West", 9},
		{"hub-west", "Hub", "West", 8},
		{"island-a", "IslandA", "IslandB", 4},
		{"island-b", "IslandB", "IslandC", 3},
		{"island-c", "IslandA", "IslandC", 6},
	} {
		if _, err = graph.AddEdge(link.from, link.to, link.cost, core.WithID(link.id)); err != nil {
			return err
		}
	}

	_, strictErr := mst.Kruskal(graph)
	if strictErr == nil || !errors.Is(strictErr, mst.ErrDisconnected) {
		return fmt.Errorf("the disconnected source graph must reject strict full-vertex MST")
	}

	network, err := mst.SteinerTree(graph, []string{"Hospital", "Depot", "Shelter"})
	if err != nil {
		return err
	}
	walk, err := mst.SteinerWalk(network, "Depot", "Shelter")
	if err != nil {
		return err
	}
	if network.TotalWeight != 6 || walk.Distance != 7 || len(walk.EdgeIDs) != len(walk.Vertices)-1 {
		return fmt.Errorf("emergency backbone or fixed-end walk mismatch")
	}
	short, err := dijkstra.Search(graph, walk.StartID, walk.EndID)
	if err != nil {
		return err
	}
	if !short.Reachable || short.Distance > walk.Distance {
		return fmt.Errorf("tree-covering walk is cheaper than unrestricted shortest path")
	}
	detailf("strict_disconnected=%t terminal_network=%.0f visited_vertices=%d\n",
		errors.Is(strictErr, mst.ErrDisconnected), network.TotalWeight, len(network.Vertices))
	detailf("service_start=%s service_end=%s passages=%d distance=%.0f\n",
		walk.StartID, walk.EndID, len(walk.EdgeIDs), walk.Distance)
	for _, edge := range network.Edges {
		detailf("installed=%s weight=%.0f\n", edge.ID, edge.Weight)
	}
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
	if err := runChiplet(); err != nil {
		fmt.Fprintln(os.Stderr, "runChiplet:", err)
		os.Exit(1)
	}
	if err := runFiber(); err != nil {
		fmt.Fprintln(os.Stderr, "runFiber:", err)
		os.Exit(1)
	}
	if err := runEmergency(); err != nil {
		fmt.Fprintln(os.Stderr, "runEmergency:", err)
		os.Exit(1)
	}
	// Expected output lines:
	// full_mst=15 steiner=8 terminals=4 selected_edges=4
}
