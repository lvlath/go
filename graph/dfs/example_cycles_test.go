// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package dfs_test demonstrates cycle audits over realistic policy and topology graphs.
// These scenarios complement the existing traversal and release-planning examples.
package dfs_test

import (
	"context"
	"fmt"
	"strings"

	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
)

// ExampleDetectCyclesContext_hybridRouteAudit audits a proposed hybrid network policy.
// It expands a component-level routing cycle into real endpoint IDs before rejecting the change.
//
// Scenario:
//
//	A network control plane combines bidirectional failover links and one-way forwarding
//	dependencies across access, core, and recovery zones. A stale recovery-to-access
//	rule closes a potential loop. The operator needs an auditable witness, removes the
//	stale rule only after the first audit completes, and validates the revised topology.
//
// What this example demonstrates:
//   - Mixed-edge semantics independent of the graph's default orientation.
//   - Context-aware cycle detection and original-vertex witness expansion.
//   - A repair-and-recheck pipeline using HasCycleContext.
//
// Implementation:
//   - Stage 1: Construct three undirected zones and their directed forwarding relations.
//   - Stage 2: Retrieve the complete deterministic witness artifact.
//   - Stage 3: Remove the known invalid policy relation between calls and rerun the gate.
//
// Behavior highlights:
//   - Directed rules are never reversed; observational sink links remain acyclic.
//
// Inputs:
//   - Fixed proposed network topology; no live network mutation is performed.
//
// Returns:
//   - Stable audit output showing a cycle and the acyclic revised policy.
//
// Errors:
//   - Abort consumption if the audit or explicit topology edit fails.
//
// Determinism:
//   - Fixed topology and canonical witness order; no time-based cancellation.
//
// Complexity:
//   - Two cycle audits and one explicit edge removal; see DetectCyclesContext and core.RemoveEdge.
//
// Notes:
//   - A graph cycle is a potential policy loop, not evidence of a live packet loop.
//
// AI-Hints:
//   - Keep physical connectivity and forwarding policy distinct when constructing the model.
//   - Do not use TopologicalSort as a substitute for auditing mixed connectivity.
func ExampleDetectCyclesContext_hybridRouteAudit() {
	const staleRuleID = "recovery-to-access-stale"
	// Stage 1: Enable mixed edges; default undirected edges describe bidirectional links.
	graph, _ := core.NewGraph(core.WithDirected(false), core.WithMixedEdges())
	_, _ = graph.AddEdge("access-gw", "access-peer", 0)
	_, _ = graph.AddEdge("access-peer", "access-audit", 0)
	_, _ = graph.AddEdge("core-in", "core-out", 0)
	_, _ = graph.AddEdge("core-out", "core-telemetry", 0)
	_, _ = graph.AddEdge("failover-in", "failover-out", 0)
	_, _ = graph.AddEdge("failover-out", "failover-observer", 0)

	// Explicitly directed rules connect the zones and downstream observability services.
	_, _ = graph.AddEdge("access-peer", "core-in", 0, core.WithEdgeDirected(true))
	_, _ = graph.AddEdge("core-out", "failover-in", 0, core.WithEdgeDirected(true))
	_, _ = graph.AddEdge("failover-out", "access-gw", 0, core.WithEdgeDirected(true), core.WithID(staleRuleID))
	_, _ = graph.AddEdge("access-gw", "log-sink", 0, core.WithEdgeDirected(true))
	_, _ = graph.AddEdge("core-in", "log-sink", 0, core.WithEdgeDirected(true))
	_, _ = graph.AddEdge("failover-observer", "ticket-sink", 0, core.WithEdgeDirected(true))
	_, _ = graph.AddEdge("ticket-sink", "notify", 0, core.WithEdgeDirected(true))
	_, _ = graph.AddEdge("log-sink", "archive", 0, core.WithEdgeDirected(true))

	// Stage 2: In a server, inherit the request context instead of creating a detached context.
	ctx := context.Background()
	result, err := dfs.DetectCyclesContext(ctx, graph)
	if err != nil {
		fmt.Println("audit failed:", err)
		return
	}
	fmt.Printf("policy topology: %d vertices, %d relations\n", graph.VertexCount(), graph.EdgeCount())
	fmt.Println("potential loop:", result.HasCycle)
	for _, witness := range result.Cycles {
		fmt.Printf("witness (%d edges): %s\n", len(witness)-1, strings.Join(witness, " -> "))
	}

	// Stage 3: Edit only after the audit returns; then validate the revised candidate.
	if err := graph.RemoveEdge(staleRuleID); err != nil {
		fmt.Println("repair failed:", err)
		return
	}
	cyclic, err := dfs.HasCycleContext(ctx, graph)
	if err != nil {
		fmt.Println("recheck failed:", err)
		return
	}
	fmt.Println("potential loop after stale rule removal:", cyclic)
	// Output:
	// policy topology: 13 vertices, 14 relations
	// potential loop: true
	// witness (6 edges): access-gw -> access-peer -> core-in -> core-out -> failover-in -> failover-out -> access-gw
	// potential loop after stale rule removal: false
}

// ExampleDetectCycles_compositeWorkflowIdentifiers audits imported workflow identifiers.
// Distinct approval loops must remain distinct even when one system uses composite IDs with commas.
//
// Scenario:
//
//	A workflow registry consolidates a legacy combined finance/legal review queue and
//	a newer split finance-to-legal pipeline. Both can incorrectly return to approvals.
//	A release gate reports both loops and checks each independent remediation step.
//
// What this example demonstrates:
//   - Arbitrary non-empty vertex IDs, including delimiter-bearing composite keys.
//   - Collision-free witness deduplication and token-wise deterministic ordering.
//   - Exact output boundaries and independent post-repair cyclicity checks.
//
// Implementation:
//   - Stage 1: Build the two approval loops and the surrounding audit/notification workflow.
//   - Stage 2: Audit the registry and print each witness as quoted vertex tokens.
//   - Stage 3: Remove the two identified return rules separately and recheck the gate.
//
// Behavior highlights:
//   - A comma inside an ID is not an additional vertex.
//
// Inputs:
//   - Fixed directed registry topology.
//
// Returns:
//   - Stable witnesses and the gate status after each edit.
//
// Errors:
//   - Audit or edit failures abort the scenario; a failed summary is not an acyclic result.
//
// Determinism:
//   - Exact canonical sequence ordering and explicit rule identities.
//
// Complexity:
//   - Three cycle audits plus two edge removals.
//
// Notes:
//   - Witnesses establish existence, not every possible business escalation path.
//
// AI-Hints:
//   - Serialize vertex sequences structurally; do not use a delimiter join as an identity key.
func ExampleDetectCycles_compositeWorkflowIdentifiers() {
	const legacyReviewID = "finance,legal"
	const legacyReturnID = "legacy-return"
	const splitReturnID = "split-return"
	// Stage 1: Import both review models as distinct graph vertices and relations.
	graph, _ := core.NewGraph(core.WithDirected(true))
	_, _ = graph.AddEdge("approvals", legacyReviewID, 0)
	_, _ = graph.AddEdge(legacyReviewID, "approvals", 0, core.WithID(legacyReturnID))
	_, _ = graph.AddEdge("approvals", "finance", 0)
	_, _ = graph.AddEdge("finance", "legal", 0)
	_, _ = graph.AddEdge("legal", "approvals", 0, core.WithID(splitReturnID))
	_, _ = graph.AddEdge("intake", "triage", 0)
	_, _ = graph.AddEdge("triage", "approvals", 0)
	_, _ = graph.AddEdge("approvals", "policy-check", 0)
	_, _ = graph.AddEdge("policy-check", "risk-review", 0)
	_, _ = graph.AddEdge("risk-review", "archive", 0)
	_, _ = graph.AddEdge("legal", "notification", 0)
	_, _ = graph.AddEdge("notification", "ticket-close", 0)
	_, _ = graph.AddEdge(legacyReviewID, "audit-log", 0)
	_, _ = graph.AddEdge("audit-log", "metrics", 0)

	// Stage 2: Preserve each token boundary in diagnostic output.
	result, err := dfs.DetectCycles(graph)
	if err != nil {
		fmt.Println("audit failed:", err)
		return
	}
	fmt.Println("review gate blocked:", result.HasCycle)
	fmt.Println("distinct witnesses:", len(result.Cycles))
	for _, witness := range result.Cycles {
		fmt.Printf("%q\n", witness)
	}

	// Stage 3: The first repair is insufficient; the independent split-review loop remains.
	if err := graph.RemoveEdge(legacyReturnID); err != nil {
		fmt.Println("legacy repair failed:", err)
		return
	}
	cyclic, err := dfs.HasCycle(graph)
	if err != nil {
		fmt.Println("recheck failed:", err)
		return
	}
	fmt.Println("blocked after legacy repair:", cyclic)
	if err := graph.RemoveEdge(splitReturnID); err != nil {
		fmt.Println("split repair failed:", err)
		return
	}
	cyclic, err = dfs.HasCycle(graph)
	if err != nil {
		fmt.Println("recheck failed:", err)
		return
	}
	fmt.Println("blocked after both repairs:", cyclic)
	// Output:
	// review gate blocked: true
	// distinct witnesses: 2
	// ["approvals" "finance" "legal" "approvals"]
	// ["approvals" "finance,legal" "approvals"]
	// blocked after legacy repair: true
	// blocked after both repairs: false
}

// ExampleHasCycle_parallelFiberAudit distinguishes redundant physical links from a tree.
// Two physical fibers between the same endpoints form a valid two-edge topology cycle.
//
// Scenario:
//
//	A data-center inventory combines access racks, aggregation, monitoring, a metro
//	connection, and disaster-recovery storage. A maintenance ticket asks whether the
//	physical topology will still contain redundant paths after a specific fiber is removed.
//
// What this example demonstrates:
//   - Undirected multigraph semantics and exact parent-edge identity.
//   - HasCycle for summary checks and DetectCycles for a diagnostic vertex witness.
//   - Safe topology edits between completed audits.
//
// Implementation:
//   - Stage 1: Construct a connected physical tree plus one distinct parallel fiber.
//   - Stage 2: Audit cyclicity and retrieve the two-edge vertex witness.
//   - Stage 3: Remove the planned fiber and confirm that the remaining topology is acyclic.
//
// Behavior highlights:
//   - One fiber alone cannot create a false A-B-A witness; two distinct fibers can.
//
// Inputs:
//   - Fixed undirected inventory with named maintenance link.
//
// Returns:
//   - Stable before/after topology audit.
//
// Errors:
//   - Abort on a failed audit or edit.
//
// Determinism:
//   - Unique physical edge identity and canonical vertex ordering.
//
// Complexity:
//   - Three audits of a bounded inventory and one core edge removal.
//
// Notes:
//   - A physical cycle is not inherently a forwarding fault; protocol policy is separate.
//
// AI-Hints:
//   - Use WithMultiEdges when distinct physical links share endpoints.
//   - Do not infer a specific fiber ID from a vertex-only witness.
func ExampleHasCycle_parallelFiberAudit() {
	const maintenanceFiberID = "fiber-rack-a-b-secondary"
	// Stage 1: Keep every physical link distinct, including the redundant cable.
	graph, _ := core.NewGraph(core.WithMultiEdges())
	_, _ = graph.AddEdge("rack-a", "rack-b", 0, core.WithID("fiber-rack-a-b-primary"))
	_, _ = graph.AddEdge("rack-a", "uplink-a", 0)
	_, _ = graph.AddEdge("uplink-a", "aggregation-a", 0)
	_, _ = graph.AddEdge("aggregation-a", "border", 0)
	_, _ = graph.AddEdge("border", "metro", 0)
	_, _ = graph.AddEdge("metro", "dr-site", 0)
	_, _ = graph.AddEdge("dr-site", "archive", 0)
	_, _ = graph.AddEdge("aggregation-a", "monitoring", 0)
	_, _ = graph.AddEdge("monitoring", "collector", 0)
	_, _ = graph.AddEdge("rack-b", "compute", 0)
	_, _ = graph.AddEdge("compute", "service", 0)
	_, _ = graph.AddEdge("service", "storage", 0)
	_, _ = graph.AddEdge("rack-a", "rack-b", 0, core.WithID(maintenanceFiberID))

	// Stage 2: Diagnose the redundant physical path without claiming a protocol-level fault.
	cyclic, err := dfs.HasCycle(graph)
	if err != nil {
		fmt.Println("inventory audit failed:", err)
		return
	}
	result, err := dfs.DetectCycles(graph)
	if err != nil {
		fmt.Println("witness audit failed:", err)
		return
	}
	fmt.Printf("physical topology: %d vertices, %d links\n", graph.VertexCount(), graph.EdgeCount())
	fmt.Println("redundant physical cycle:", cyclic)
	for _, witness := range result.Cycles {
		fmt.Printf("witness (%d links): %s\n", len(witness)-1, strings.Join(witness, " -> "))
	}

	// Stage 3: The maintenance ticket identifies the exact cable; the witness does not.
	if err := graph.RemoveEdge(maintenanceFiberID); err != nil {
		fmt.Println("maintenance edit failed:", err)
		return
	}
	cyclic, err = dfs.HasCycle(graph)
	if err != nil {
		fmt.Println("recheck failed:", err)
		return
	}
	fmt.Println("cycle after planned fiber removal:", cyclic)
	// Output:
	// physical topology: 13 vertices, 13 links
	// redundant physical cycle: true
	// witness (2 links): rack-a -> rack-b -> rack-a
	// cycle after planned fiber removal: false
}
