//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/infrastructure_resilience.go. Separate latency, spectral and capacity fixtures with explicit certificates.
package main

import (
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dijkstra"
	"github.com/lvlath/go/graph/flow"
	"github.com/lvlath/go/numeric/matrix"
)

const (
	// ---- Generic tolerances: examples should be stable, not fragile. ----
	constRTol = 1e-10
	constATol = 1e-12

	// ---- Jacobi eigen controls: deterministic spectral decomposition cap. ----
	constEigenTol     = 1e-10
	constEigenMaxIter = 200
)

// ExampleMatrix_networkRiskPipeline demonstrates an end-to-end matrix workflow
// for service-network risk analytics.
//
// Scenario:
//
//	A platform team operates a payment/search backend with a small but realistic
//	service graph:
//
//	  edge   -> auth/profile/search/db/backup flow through directed calls;
//	  api    -> search and a self-loop representing internal retry pressure;
//	  db     -> backup contains a real zero-weight replication link;
//	  backup -> edge models emergency traffic re-entry during failover.
//
//	The incident-response problem is not just "find a path". The team needs one
//	reproducible pipeline that combines:
//
//	  - graph topology;
//	  - zero-weight edge semantics;
//	  - shortest failover distances;
//	  - edge-column structure;
//	  - dirty telemetry ingestion;
//	  - statistical normalization;
//	  - correlation/spectral analysis;
//	  - small dense risk system solving.
//
//	This is the kind of workflow an infrastructure architect or reliability team
//	can face when building deterministic post-incident analysis, capacity planning,
//	or failover simulation tooling.
//
// Playground: use the revised source; old share links may refer to a different version.
//
// What this example proves:
//
//  1. Graph semantics survive matrix conversion.
//     A finite zero in adjacency can mean "real free replication edge", not absence.
//
//  2. Distance semantics are explicit.
//     Metric closure is not exported back as topology. It is a distance artifact.
//
//  3. Dirty telemetry must be sanitized before statistics.
//     NaN and +Inf are ingested only through an explicit raw-policy matrix and then
//     converted into finite values before covariance/correlation.
//
//  4. Linear algebra is used as a verification layer.
//     Inverse, LU, QR, MatVec, Product, and AllClose are not decorative calls:
//     they form consistency checks around the risk system.
//
// Complexity:
//
//	Let V be service count, E edge count, S telemetry samples, and F telemetry features.
//
//	  - Adjacency / incidence build: O(V + E) plus dense matrix storage.
//	  - Metric closure: O(V^3).
//	  - Centering / normalization: O(S·F).
//	  - Covariance / correlation: O(S·F + S·F^2).
//	  - Dense inverse / LU / QR / eigen: O(F^3) for this risk feature system.
func runNetworkRisk() error {
	// NewGraph creates the source service topology. It is directed because service
	// calls have direction, weighted because communication costs matter, and loop
	// capable because "api -> api" models internal retry/self-pressure.
	g, err := core.NewGraph(core.WithDirected(true), core.WithWeighted(), core.WithLoops())
	if err != nil {
		return err
	}

	// Check every graph mutation, including in a frozen fixture.
	if _, err = g.AddEdge("edge", "auth", 2); err != nil {
		return err
	}
	if _, err = g.AddEdge("edge", "api", 3); err != nil {
		return err
	}
	if _, err = g.AddEdge("auth", "profile", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("api", "search", 4); err != nil {
		return err
	}
	if _, err = g.AddEdge("profile", "db", 2); err != nil {
		return err
	}
	if _, err = g.AddEdge("search", "db", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("db", "backup", 0); err != nil {
		return err
	} // real zero-weight replication link
	if _, err = g.AddEdge("backup", "edge", 5); err != nil {
		return err
	}
	if _, err = g.AddEdge("api", "api", 0); err != nil {
		return err
	} // loop; allowed by graph and matrix policy

	// NewMatrixOptions freezes how graph semantics are projected into matrices:
	// directed cells, preserved weights, and retained loops.
	graphOpts, err := matrix.NewMatrixOptions(
		matrix.WithDirected(),
		matrix.WithWeighted(),
		matrix.WithAllowLoops(),
		matrix.WithPreserveZeroWeights(),
		matrix.WithAllowInfDistances(),
	)
	if err != nil {
		return err
	}

	// NewAdjacencyMatrix creates the dense service-call operator and deterministic
	// VertexIndex mapping from service IDs to matrix coordinates.
	am, err := matrix.NewAdjacencyMatrix(g, graphOpts)
	if err != nil {
		return err
	}

	// DegreeVector gives a compact local topology signal. For directed adjacency
	// this is the outgoing row mass under the selected matrix policy.
	degree, err := am.DegreeVector()
	if err != nil {
		return err
	}

	// BuildMetricClosure computes all-pairs shortest service-call distances. This
	// is the failover/routing view: +Inf for unreachable pairs, zero diagonal, and
	// Floyd-Warshall closure under the hood.
	closure, err := matrix.BuildMetricClosure(g, graphOpts)
	if err != nil {
		return err
	}

	// Directed self-loops cancel (-1 + 1) in one row and are omitted by
	// NewIncidenceMatrix even when adjacency retains them. Verify all remaining IDs.
	inc, err := matrix.NewIncidenceMatrix(g, graphOpts)
	if err != nil {
		return err
	}

	edgeIdx := am.VertexIndex["edge"]
	dbIdx := am.VertexIndex["db"]
	backupIdx := am.VertexIndex["backup"]

	// At reads the shortest closed distance edge -> db from the metric closure.
	// This answers: "How far is the database from the ingress edge under service calls?"
	distEdgeDB, err := closure.Mat.At(closure.VertexIndex["edge"], closure.VertexIndex["db"])
	if err != nil {
		return err
	}

	// At reads the raw adjacency cell db -> backup. A finite zero here is not
	// absence; it is the real zero-weight replication link.
	zeroReplication, err := am.Mat.At(dbIdx, backupIdx)
	if err != nil {
		return err
	}

	route, err := dijkstra.Search(g, "edge", "db")
	if err != nil {
		return err
	}
	loop, err := am.Mat.At(am.VertexIndex["api"], am.VertexIndex["api"])
	if err != nil {
		return err
	}
	absent, err := am.Mat.At(am.VertexIndex["db"], am.VertexIndex["edge"])
	if err != nil {
		return err
	}
	if g.EdgeCount() != 9 || inc.Mat.Cols() != 8 || inc.Mat.Rows() != g.VertexCount() || loop != 0 || !math.IsInf(absent, 1) || !route.Reachable || route.Distance != distEdgeDB || distEdgeDB != 5 || zeroReplication != 0 || len(inc.Edges) != g.EdgeCount()-1 {
		return fmt.Errorf("graph-to-matrix: reachable=%t route=%g closure=%g zero-link=%g incidence=%d want=%d", route.Reachable, route.Distance, distEdgeDB, zeroReplication, len(inc.Edges), g.EdgeCount()-1)
	}
	// Check each effective column against its original edge and the incidence row map.
	seenColumns := make(map[string]bool, len(inc.Edges))
	for column, columnEdge := range inc.Edges {
		if columnEdge == nil {
			return fmt.Errorf("nil incidence edge at %d", column)
		}
		edgeID := columnEdge.ID
		if seenColumns[edgeID] {
			return fmt.Errorf("repeated incidence column %s", edgeID)
		}
		seenColumns[edgeID] = true
		edge, readErr := g.GetEdge(edgeID)
		if readErr != nil {
			return readErr
		}
		if edge.From == edge.To {
			return fmt.Errorf("directed loop column %s", edgeID)
		}
		for _, vertex := range g.Vertices() {
			want := 0.0
			if vertex == edge.From {
				want = -1
			}
			if vertex == edge.To {
				want = 1
			}
			got, readErr := inc.Mat.At(inc.VertexIndex[vertex], column)
			if readErr != nil {
				return readErr
			}
			if got != want {
				return fmt.Errorf("incidence %s/%s: %g != %g", vertex, edgeID, got, want)
			}
		}
	}
	for _, e := range g.Edges() {
		if e.From != e.To && !seenColumns[e.ID] {
			return fmt.Errorf("missing incidence column %s", e.ID)
		}
	}
	detailf("vertices=%d\n", len(am.VertexIndex))
	detailf("incidenceEdges=%d\n", len(inc.Edges))
	detailf("degree(edge)=%.0f\n", degree[edgeIdx])
	detailf("distance(edge,db)=%.0f\n", distEdgeDB)
	detailf("zeroReplicationWeight=%.0f\n", zeroReplication)

	// NewPreparedDense allocates a raw-ingestion matrix with NaN/Inf validation
	// disabled. This is intentional: external telemetry can be dirty, but that
	// dirt must be contained and sanitized before statistics.
	raw, err := matrix.NewPreparedDense(6, 4, matrix.WithNoValidateNaNInf())
	if err != nil {
		return err
	}

	// Fill loads deterministic row-major service telemetry:
	// latency, saturation, errors, retry pressure.
	if err = raw.Fill([]float64{
		12, 0.20, 1, 3,
		14, 0.25, 1, 4,
		18, 0.40, 2, 5,
		21, 0.55, 3, 8,
		math.NaN(), 0.65, 4, 13,
		30, math.Inf(1), 5, 21,
	}); err != nil {
		return err
	}

	// ReplaceInfNaN converts dirty telemetry into finite values. This prevents
	// undefined numeric propagation in covariance, correlation, inverse, LU, and QR.
	clean, err := matrix.ReplaceInfNaN(raw, 0)
	if err != nil {
		return err
	}

	// Clip enforces a bounded feature domain. Here it is a simple risk-engineering
	// guardrail: after sanitation, values must stay inside [0,100].
	clipped, err := matrix.Clip(clean, 0, 100)
	if err != nil {
		return err
	}

	// CenterColumns removes per-feature baselines. This separates service-behavior
	// movement from absolute feature scale.
	centered, means, err := matrix.CenterColumns(clipped)
	if err != nil {
		return err
	}

	// NormalizeRowsL2 converts each observation into a comparable direction vector.
	// Degenerate rows remain stable by package policy.
	unitRows, norms, err := matrix.NormalizeRowsL2(centered)
	if err != nil {
		return err
	}

	// Correlation builds the Pearson feature-correlation matrix. Degenerate columns
	// are handled explicitly by the matrix package instead of silently producing NaN.
	corr, _, _, err := matrix.Correlation(clipped)
	if err != nil {
		return err
	}

	// Symmetrize repairs tiny asymmetry drift and makes the matrix suitable for
	// symmetric spectral analysis.
	corrSym, err := matrix.Symmetrize(corr)
	if err != nil {
		return err
	}

	// T computes the transpose used to verify the symmetry contract.
	corrT, err := matrix.T(corrSym)
	if err != nil {
		return err
	}

	// AllClose checks Corr ≈ Corrᵀ using explicit tolerance instead of brittle
	// direct equality.
	okCorrSym, err := matrix.AllClose(corrSym, corrT, constRTol, constATol)
	if err != nil {
		return err
	}

	// EigenSym extracts deterministic spectral information from the correlation
	// operator. In a production pipeline, this can drive clustering, anomaly
	// detection, or factor compression.
	spectrum, _, err := matrix.EigenSym(corrSym, constEigenTol, constEigenMaxIter)
	if err != nil {
		return err
	}

	// Covariance over normalized rows produces a compact feature-risk system.
	cov, _, err := matrix.Covariance(unitRows)
	if err != nil {
		return err
	}

	// IdentityLike creates I with the same square dimension as covariance. This is
	// used for ridge stabilization.
	I, err := matrix.IdentityLike(cov)
	if err != nil {
		return err
	}

	// ScaleBy computes λI. The small ridge term protects the dense inverse/solve
	// workflow from near-singular covariance.
	ridgeI, err := matrix.ScaleBy(I, 1e-3)
	if err != nil {
		return err
	}

	// Sum forms the regularized system A = Cov + λI.
	system, err := matrix.Sum(cov, ridgeI)
	if err != nil {
		return err
	}

	// InverseOf computes A⁻¹. The example does not trust it blindly: the result is
	// immediately checked by multiplying back against A.
	inv, err := matrix.InverseOf(system)
	if err != nil {
		return err
	}

	// Product computes A*A⁻¹.
	prod, err := matrix.Product(system, inv)
	if err != nil {
		return err
	}

	// AllClose verifies A*A⁻¹ ≈ I and publishes a compact sanity signal.
	okInverse, err := matrix.AllClose(prod, I, constRTol, 1e-8)
	if err != nil {
		return err
	}

	// LUDecompose gives a deterministic no-pivot factorization. It is useful when
	// reproducibility and auditability matter more than adaptive pivot behavior.
	L, U, err := matrix.LUDecompose(system)
	if err != nil {
		return err
	}

	// Product reconstructs L*U so the LU contract is verified explicitly.
	LU, err := matrix.Product(L, U)
	if err != nil {
		return err
	}

	// AllClose verifies the LU reconstruction against the original system.
	okLU, err := matrix.AllClose(LU, system, constRTol, 1e-8)
	if err != nil {
		return err
	}

	// QRDecompose gives the Householder QR factorization under the package contract
	// A ≈ Qᵀ*R.
	Q, R, err := matrix.QRDecompose(system)
	if err != nil {
		return err
	}

	// T computes Qᵀ for the documented reconstruction shape.
	QT, err := matrix.T(Q)
	if err != nil {
		return err
	}

	// Product reconstructs Qᵀ*R.
	QTR, err := matrix.Product(QT, R)
	if err != nil {
		return err
	}

	// AllClose verifies the QR reconstruction. This protects the example from
	// demonstrating a factorization without checking its mathematical contract.
	okQR, err := matrix.AllClose(QTR, system, constRTol, 1e-8)
	if err != nil {
		return err
	}

	// MatVecMul applies the final risk system to a deterministic service-risk
	// weighting vector. The output is not interpreted here; its length proves the
	// system is shaped and consumable.
	score, err := matrix.MatVecMul(system, []float64{1, 0.5, 0.25, 0.125})
	if err != nil {
		return err
	}

	detailf("telemetry feature means=%v\n", means)
	detailf("correlation spectrum=%v\n", spectrum)
	detailf("centered row norms=%v\n", norms)
	detailf("okCorrelationSymmetric=%v\n", okCorrSym)
	detailf("okInverse=%v\n", okInverse)
	detailf("okLU=%v\n", okLU)
	detailf("okQR=%v\n", okQR)
	detailf("regularized risk operator applied to [1,.5,.25,.125]=%v\n", score)
	if !okCorrSym || !okInverse || !okLU || !okQR || len(score) != 4 || len(means) != 4 || len(norms) != 6 {
		return fmt.Errorf("matrix evidence failed")
	}

	return nil
}

const (
	spectralTol     = 1e-10
	spectralMaxIter = 200
	powerSteps      = 24
)

func runSpectral() error {
	// NewGraph creates the source topology. This graph is undirected because
	// infrastructure links are treated as bidirectional reachability channels,
	// and weighted because the matrix layer should preserve numeric edge costs.
	g, err := core.NewGraph(core.WithDirected(false), core.WithWeighted())
	if err != nil {
		return fmt.Errorf("new graph: %w", err)
	}

	// This is a deterministic example with static data and compatible graph
	// capabilities. Ignoring AddEdge errors here keeps the scenario readable.
	// Do not repeat this in production code: real systems must check every
	// returned error from graph mutation.
	if _, err = g.AddEdge("edge", "auth", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("edge", "api", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("edge", "web", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("auth", "api", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("auth", "web", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("api", "web", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("api", "cache", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("web", "cache", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("web", "bridge", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("cache", "bridge", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("bridge", "db", 1); err != nil {
		return err
	}
	if _, err = g.AddEdge("db", "backup", 1); err != nil {
		return err
	}

	// NewMatrixOptions freezes the matrix interpretation of the graph:
	// undirected cells are mirrored, and weights are copied into adjacency.
	opts, err := matrix.NewMatrixOptions(
		matrix.WithUndirected(),
		matrix.WithWeighted(),
	)
	if err != nil {
		return fmt.Errorf("matrix options: %w", err)
	}

	// NewAdjacencyMatrix maps service IDs to deterministic matrix coordinates
	// and materializes the graph as a dense adjacency operator.
	am, err := matrix.NewAdjacencyMatrix(g, opts)
	if err != nil {
		return fmt.Errorf("adjacency: %w", err)
	}

	// DegreeVector summarizes local adjacency mass. In this unweighted graph it
	// behaves as ordinary service degree; with weights it becomes weighted row mass.
	degrees, err := am.DegreeVector()
	if err != nil {
		return fmt.Errorf("degree vector: %w", err)
	}

	// Symmetrize enforces the operator required by EigenSym. The graph is already
	// undirected, but this explicit repair step documents the spectral precondition:
	// symmetric input for Jacobi eigen-decomposition.
	symA, err := matrix.Symmetrize(am.Mat)
	if err != nil {
		return fmt.Errorf("symmetrize: %w", err)
	}

	// EigenSym returns corresponding eigenpairs, not a guaranteed descending order.
	// Select the algebraically largest eigenvalue explicitly.
	eigenvalues, eigenvectors, err := matrix.EigenSym(symA, spectralTol, spectralMaxIter)
	if err != nil {
		return fmt.Errorf("eigen: %w", err)
	}

	principal := 0
	for i, value := range eigenvalues {
		if value > eigenvalues[principal] {
			principal = i
		}
	}
	// Power iteration is intentionally implemented inline to show how the public
	// MatVecMul facade can be used to build higher-level iterative methods without
	// reaching into Dense internals.
	n := symA.Rows()
	vPower := make([]float64, n)
	for i := range vPower {
		vPower[i] = 1 / math.Sqrt(float64(n))
	}

	lambdaPower := 0.0
	for iter := 0; iter < powerSteps; iter++ {
		// MatVecMul computes w = A*v using the package kernel rather than manual
		// indexing. This keeps shape validation and dense fast-path behavior inside
		// the matrix package.
		w, err := matrix.MatVecMul(symA, vPower)
		if err != nil {
			return fmt.Errorf("power iteration MatVecMul: %w", err)
		}

		normSquared := 0.0
		for i := range w {
			normSquared += w[i] * w[i]
		}
		norm := math.Sqrt(normSquared)
		if norm == 0 {
			return fmt.Errorf("power iteration: zero vector")
		}

		for i := range vPower {
			vPower[i] = w[i] / norm
		}

		// A second MatVecMul evaluates the Rayleigh quotient λ ≈ vᵀAv after
		// normalization. This gives a stable scalar estimate of the dominant mode.
		AvPower, err := matrix.MatVecMul(symA, vPower)
		if err != nil {
			return fmt.Errorf("power iteration Rayleigh MatVecMul: %w", err)
		}

		lambdaPower = 0
		for i := range vPower {
			lambdaPower += vPower[i] * AvPower[i]
		}
	}

	// BuildMetricClosure turns graph adjacency into all-pairs shortest distances.
	// The function forces distance semantics internally: +Inf for unreachable pairs,
	// zero diagonal, and Floyd-Warshall closure.
	closure, err := matrix.BuildMetricClosure(g, opts)
	if err != nil {
		return fmt.Errorf("metric closure: %w", err)
	}

	detailf("vertices=%d\n", len(am.VertexIndex))
	detailf("principalEigenvalue=%.4f\n", eigenvalues[principal])
	detailf("powerEigenvalue=%.4f\n", lambdaPower)

	nodeOrder := []string{"edge", "auth", "api", "web", "cache", "bridge", "db", "backup"}

	detailln("degree:")
	for _, id := range nodeOrder {
		idx := am.VertexIndex[id]
		detailf("  %-7s %.4f\n", id, degrees[idx])
	}

	detailln("powerCentrality:")
	for _, id := range nodeOrder {
		idx := am.VertexIndex[id]
		detailf("  %-7s %.4f\n", id, vPower[idx])
	}

	web := am.VertexIndex["web"]
	backup := am.VertexIndex["backup"]

	// At reads a distance from the metric-closure matrix without panics. The
	// value is the shortest failover length from web to backup.
	distWebBackup, err := closure.Mat.At(web, backup)
	if err != nil {
		return fmt.Errorf("distance web->backup: %w", err)
	}
	route, err := dijkstra.Search(g, "web", "backup")
	if err != nil {
		return err
	}
	if !route.Reachable || route.Distance != distWebBackup {
		return fmt.Errorf("spectral fixture distance disagrees with routing")
	}
	detailf("distance(web,backup)=%.0f\n", distWebBackup)

	// Eigenvectors are returned as matrix columns. Extract the leading vector and
	// verify the defining equation A*v ≈ λ*v using MatVecMul and a deterministic
	// scalar tolerance.
	leading := make([]float64, n)
	for row := range leading {
		v, err := eigenvectors.At(row, principal)
		if err != nil {
			return fmt.Errorf("leading eigenvector row %d: %w", row, err)
		}
		leading[row] = v
	}

	// MatVecMul computes the left side A*v.
	Av, err := matrix.MatVecMul(symA, leading)
	if err != nil {
		return fmt.Errorf("A*v: %w", err)
	}

	// The right side λ*v is evaluated explicitly so the residual check is visible.
	okEigenResidual := true
	for i := range leading {
		want := eigenvalues[principal] * leading[i]
		if math.Abs(Av[i]-want) > 1e-8 {
			okEigenResidual = false
			break
		}
	}
	detailf("okEigenResidual=%v\n", okEigenResidual)
	if !okEigenResidual {
		return fmt.Errorf("eigenpair residual exceeds admitted fixture tolerance")
	}
	return nil
}

// ExampleMaxFlow_dinicCDN runs a production-style CDN throughput analysis with Dinic.
// The scenario models peak video delivery from a viewer-demand boundary into a
// service tier through edge PoPs, regional backbone nodes, and origin-cache pools.
//
// Scenario:
//
//			A CDN operator prepares for a live-event traffic spike. The question is not
//			"which single edge is large?", but "how much end-to-end traffic can the whole
//			delivery fabric push before some tier becomes the bottleneck?"
//
//	 The network is directed and weighted:
//	 ┌──────────────┐           ┌───────────┐
//	 │ ViewerDemand ├───────────┤ TLSGateway│
//	 └──────────────┘           └─┬───┬───┬─┘
//	                              │   │   │
//	           ┌───────────┐      │   │   │      ┌───────────┐
//	           │  PoP_EU   ├──────┘   │   └──────┤  PoP_US   │
//	           └───┬───┬───┘    ┌─────┴─────┐    └───┰───┬───┘
//	               │   │   ┏━━━━┥ PoP_APAC  ├────┐   ┃   │
//	               │   │   ┃    └───────────┘    │   ┃   │
//	               │   └───╂──────────────────┐  │   ┃   │
//	               │       ┃  ┏━━━━━━━━━━━━━━━┿━━┿━━━┛   │
//	           ┌───┴───────┸─┐┃               │┌─┴───────┴───┐
//	           │ Regional_EU ┝┛               └┤ Regional_US │
//	           └──────┬─────┬┘                 └┰─────┬──────┘
//	                  │     │         ┏━━━━━━━━━┛     │
//	                  │     └─────────╂─────────┐     │
//	                  │     ┏━━━━━━━━━┛         │     │
//	            ┌─────┴─────┸──┐             ┌──┴─────┴─────┐
//	            │ OriginCacheA │             │ OriginCacheB │
//	            └────────┬─────┘             └─────┬────────┘
//	                     │                         │
//	                     │     ┌──────────────┐    │
//	                     └─────┤ VideoService ├────┘
//	                           └──────────────┘
//
// Capacities are in Gbps.
// The final service-facing cache egress is 95 + 90 = 185 Gbps, while upstream
// capacity is higher. Dinic should therefore compute 185 Gbps and the min-cut
// certificate should identify OriginCacheA→VideoService and
// OriginCacheB→VideoService as the saturated bottleneck boundary.
//
// Playground: use the revised source; old share links may refer to a different version.
//
// Implementation:
//   - Stage 1: Build a directed weighted core.Graph where edge weights are capacities.
//   - Stage 2: Add a deterministic, production-shaped CDN capacity topology.
//   - Stage 3: Run flow.MaxFlow with AlgorithmDinic.
//   - Stage 4: Read MaxFlowResult.Value as the maximum deliverable throughput.
//   - Stage 5: Use CutSourceSide/CutSinkSide to compute and print the min-cut boundary.
//   - Stage 6: Compare the computed throughput against an operational target.
//
// Behavior highlights:
//   - Demonstrates the canonical MaxFlow API, not legacy tuple wrappers.
//   - Uses stable caller-defined edge order for deterministic reporting.
//   - Shows the max-flow/min-cut theorem as an operational bottleneck explanation.
//   - Avoids direct dependency on residual graph internals.
//
// Inputs:
//   - None. The example constructs its own deterministic CDN capacity graph.
//
// Returns:
//   - None. The example prints a compact throughput and bottleneck report.
//
// Errors:
//   - Prints graph-construction or max-flow errors and returns early.
//   - Does not panic or call log.Fatal, so the example remains test-friendly.
//
// Determinism:
//   - Stable for the same edge list, core.Graph ordering, and flow traversal law.
//
// Complexity:
//   - Graph construction is O(E).
//   - Dinic is O(V²·A) worst-case on general networks, where A is residual adjacency count.
//   - Min-cut reporting scans the fixed edge list once: O(E).
//
// Notes:
//   - The min-cut capacity is computed from the original graph, not from residual edges.
//   - MaxFlowResult.Residual is still available for deeper diagnostics, but the example
//     focuses on the business-facing certificate: "what is the bottleneck?"
//
// AI-Hints:
//   - Prefer flow.MaxFlow(..., flow.WithAlgorithm(flow.AlgorithmDinic)) for new examples.
//   - Do not use residual.AdjacencyList() as a public proof surface.
//   - Do not claim a throughput value without verifying the min-cut certificate.
func runCDN() error {
	g, err := core.NewGraph(core.WithDirected(true), core.WithWeighted())
	if err != nil {
		return err
	}

	if _, err = g.AddEdge("ViewerDemand", "TLSGateway", 220); err != nil {
		return err
	}

	if _, err = g.AddEdge("TLSGateway", "PoP_EU", 90); err != nil {
		return err
	}
	if _, err = g.AddEdge("TLSGateway", "PoP_US", 80); err != nil {
		return err
	}
	if _, err = g.AddEdge("TLSGateway", "PoP_APAC", 70); err != nil {
		return err
	}

	if _, err = g.AddEdge("PoP_EU", "Regional_EU", 70); err != nil {
		return err
	}
	if _, err = g.AddEdge("PoP_EU", "Regional_US", 20); err != nil {
		return err
	}
	if _, err = g.AddEdge("PoP_US", "Regional_EU", 25); err != nil {
		return err
	}
	if _, err = g.AddEdge("PoP_US", "Regional_US", 65); err != nil {
		return err
	}
	if _, err = g.AddEdge("PoP_APAC", "Regional_EU", 10); err != nil {
		return err
	}
	if _, err = g.AddEdge("PoP_APAC", "Regional_US", 50); err != nil {
		return err
	}

	if _, err = g.AddEdge("Regional_EU", "OriginCacheA", 75); err != nil {
		return err
	}
	if _, err = g.AddEdge("Regional_EU", "OriginCacheB", 20); err != nil {
		return err
	}
	if _, err = g.AddEdge("Regional_US", "OriginCacheA", 25); err != nil {
		return err
	}
	if _, err = g.AddEdge("Regional_US", "OriginCacheB", 85); err != nil {
		return err
	}

	if _, err = g.AddEdge("OriginCacheA", "VideoService", 95); err != nil {
		return err
	}
	if _, err = g.AddEdge("OriginCacheB", "VideoService", 90); err != nil {
		return err
	}

	result, err := flow.MaxFlow(
		g,
		"ViewerDemand",
		"VideoService",
		flow.WithAlgorithm(flow.AlgorithmDinic),
	)
	if err != nil {
		return err
	}

	connectivity, err := bfs.BFS(core.UnweightedView(g), "ViewerDemand")
	if err != nil {
		return err
	}
	if !connectivity.Visited["VideoService"] {
		return fmt.Errorf("sink not reachable")
	}
	sourceSide := make(map[string]bool, len(result.CutSourceSide))
	for _, vertexID := range result.CutSourceSide {
		sourceSide[vertexID] = true
	}

	cutCapacity := 0.0

	detailf("CDN peak throughput: %.0f Gbps\n", result.Value)
	detailf("SLO target 180 Gbps met: %v\n", result.Value >= 180)
	detailln("Min-cut bottleneck boundary:")

	for _, edge := range g.Edges() {
		if !sourceSide[edge.From] || sourceSide[edge.To] {
			continue
		}

		cutCapacity += edge.Weight
		detailf("  %s -> %s: %.0f Gbps\n", edge.From, edge.To, edge.Weight)
	}

	detailf("Min-cut capacity: %.0f Gbps\n", cutCapacity)
	detailf("Certificate verified: %v\n", cutCapacity == result.Value)
	detailf("Residual graph published: %v\n", result.Residual != nil)
	if result.Partial || result.Residual == nil || cutCapacity != result.Value || result.Value != 185 {
		return fmt.Errorf("CDN cut certificate failed")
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
	if err := runNetworkRisk(); err != nil {
		fmt.Fprintln(os.Stderr, "runNetworkRisk:", err)
		os.Exit(1)
	}
	if err := runSpectral(); err != nil {
		fmt.Fprintln(os.Stderr, "runSpectral:", err)
		os.Exit(1)
	}
	if err := runCDN(); err != nil {
		fmt.Fprintln(os.Stderr, "runCDN:", err)
		os.Exit(1)
	}
	// Expected output lines:
	// incidenceEdges=8
	// distance(edge,db)=5
	// zeroReplicationWeight=0
	// CDN peak throughput: 185 Gbps
	// Min-cut capacity: 185 Gbps
}
