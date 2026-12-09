//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run: go run ./examples/core_university_network.go ./examples/university_data.go. Authored, not historical relationship evidence.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/lvlath/go/graph/bfs"
	"github.com/lvlath/go/graph/core"
	"github.com/lvlath/go/graph/dfs"
	"github.com/lvlath/go/graph/dijkstra"
	"github.com/lvlath/go/numeric/matrix"
	"github.com/lvlath/go/numeric/stats"
)

// identity retains all source metadata records for a canonical node. A reference-only
// record carries no invented metadata. Never merge by a similarity score.
type identity struct {
	records       []GreatPerson
	referenceOnly bool
}

func canonical(name string) string {
	if id, ok := universityAliases[name]; ok {
		return id
	}
	return name
}

// identities admits the entire catalogue, including disconnected vertices. Each active ID owns exactly one catalogue card.
func identities() (map[string]identity, error) {
	people := make(map[string]identity, len(listOfGreatest)+len(listOfUnRealGreatest)+len(universityReferenceOnly))
	for kind, catalog := range [][]GreatPerson{listOfGreatest, listOfUnRealGreatest} {
		for _, row := range catalog {
			id := row.Name
			if id == "" || canonical(id) != id {
				return nil, fmt.Errorf("empty or noncanonical catalogue ID %q", id)
			}
			tags := make(map[string]bool, len(row.Category))
			for _, tag := range row.Category {
				if tags[tag] || !knownUniversityCategory(tag) {
					return nil, fmt.Errorf("invalid or repeated category %s: %q", id, tag)
				}
				tags[tag] = true
			}
			if len(tags) == 0 || len(tags) > 4 || tags[CatFictional] != (kind == 1) || strings.TrimSpace(row.Reasons) == "" || row.Nation == "" {
				return nil, fmt.Errorf("incomplete or cross-domain catalogue card %s", id)
			}
			old := people[id]
			if len(old.records) > 0 {
				return nil, fmt.Errorf("unreviewed duplicate identity %s", id)
			}
			old.records = append(old.records, row)
			people[id] = old
		}
	}

	for _, id := range universityReferenceOnly {
		if _, exists := people[id]; exists || canonical(id) != id || id == "" {
			return nil, fmt.Errorf("invalid reference-only ID: %s", id)
		}
		people[id] = identity{referenceOnly: true}
	}
	for alias, id := range universityAliases {
		if alias == id || canonical(id) != id {
			return nil, fmt.Errorf("nonterminal alias %s", alias)
		}
		if _, ok := people[id]; !ok {
			return nil, fmt.Errorf("unknown alias target %s", id)
		}
	}
	for name := range positionOf {
		if _, ok := people[name]; !ok || canonical(name) != name {
			return nil, fmt.Errorf("unknown faculty identity %s", name)
		}
	}
	seenMembers := make(map[string]int)
	for i, group := range [][]string{GroupA, GroupB, GroupC} {
		for _, name := range group {
			if _, ok := people[name]; !ok || canonical(name) != name {
				return nil, fmt.Errorf("unknown/noncanonical group member %s", name)
			}
			if prev, ok := seenMembers[name]; ok {
				return nil, fmt.Errorf("duplicate member %s in groups %d and %d", name, prev, i)
			}
			seenMembers[name] = i
		}
	}
	for _, group := range groups() {
		type key struct {
			from, to string
			strength float64
			reason   string
		}
		seen := make(map[key]bool, len(group.rows))
		for i, row := range group.rows {
			_, fromOK := people[row.From]
			_, toOK := people[row.To]
			k := key{row.From, row.To, row.Relation, row.Reasons}
			if !fromOK || !toOK || canonical(row.From) != row.From || canonical(row.To) != row.To || row.From == row.To || math.IsNaN(row.Relation) || math.IsInf(row.Relation, 0) || row.Relation < 1 || row.Relation > 10 || math.Trunc(row.Relation) != row.Relation || strings.TrimSpace(row.Reasons) == "" || seen[k] {
				return nil, fmt.Errorf("invalid %s relation %d: %s -> %s", group.name, i, row.From, row.To)
			}
			seen[k] = true
		}
	}
	return people, nil
}

// knownUniversityCategory admits only the explicit catalogue taxonomy.
func knownUniversityCategory(tag string) bool {
	switch tag {
	case CatStrategist, CatNaval, CatWarrior, CatLeader, CatScientist, CatMathematician, CatInventor, CatAstronomer, CatMedicine, CatPhilosopher, CatPsychologist, CatWriter, CatArtist, CatComposer, CatMusician, CatAthlete, CatRacer, CatHero, CatExplorer, CatBusiness, CatShadow, CatFictional:
		return true
	default:
		return false
	}
}

// Relation strengths are an engineered 1..10 scale, not travel cost. We build
// a second graph with the same topology and IDs and explicit cost=11-strength.
// All source relation rows are retained (parallel records are intentional).
type relationGroup struct {
	name   string
	rows   []PeopleRelation
	campus bool
}

func groups() []relationGroup {
	return []relationGroup{
		{"campus", UniversityRelationNetwork, true},
		{"scienceCluster", scienceCluster, false},
		{"humanitiesCluster", humanitiesCluster, false},
		{"strategyCluster", strategyCluster, false},
		{"artsCluster", artsCluster, false},
		{"businessCluster", businessCluster, false},
		{"explorationCluster", explorationCluster, false},
		{"mythicCluster", mythicCluster, false},
		{"fictionalScienceCluster", fictionalScienceCluster, false},
		{"fictionalWarriorsCluster", fictionalWarriorsCluster, false},
		{"mentorMuseCluster", mentorMuseCluster, false},
		{"eastWestBridges", eastWestBridges, false},
		{"socialJusticeCluster", socialJusticeCluster, false},
		{"comicSatireCluster", comicSatireCluster, false},
		{"cosmicMetaphysicalCluster", cosmicMetaphysicalCluster, false},
	}
}
func sortedIdentities(m map[string]identity) []string {
	out := make([]string, 0, len(m))
	for id := range m {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}
func buildUniversity(people map[string]identity, campusOnly bool) (*core.Graph, *core.Graph, error) {
	strength, err := core.NewGraph(core.WithDirected(true), core.WithWeighted(), core.WithMultiEdges())
	if err != nil {
		return nil, nil, err
	}
	cost, err := core.NewGraph(core.WithDirected(true), core.WithWeighted(), core.WithMultiEdges())
	if err != nil {
		return nil, nil, err
	}
	// Each source row is an ordered, authored affinity. Never infer orientation
	// from faculty rank, lexical ID or reverse-edge existence. Reverse rows may
	// legitimately have different values; parallel contexts preserve their IDs.
	active := make(map[string]identity)
	if campusOnly {
		for _, g := range [][]string{GroupA, GroupB, GroupC} {
			for _, raw := range g {
				id := raw
				row, ok := people[id]
				if !ok {
					return nil, nil, fmt.Errorf("unknown group member %s", raw)
				}
				active[id] = row
			}
		}
	} else {
		active = people
	}
	selected := groups()
	if campusOnly {
		selected = selected[:1]
	}
	for _, cluster := range selected {
		for _, row := range cluster.rows {
			for _, raw := range []string{row.From, row.To} {
				id := raw
				p, ok := people[id]
				if !ok {
					return nil, nil, fmt.Errorf("unknown %s endpoint %s", cluster.name, raw)
				}
				if campusOnly {
					active[id] = p
				}
			}
		}
	}
	for _, id := range sortedIdentities(active) {
		if err = strength.AddVertex(id); err != nil {
			return nil, nil, err
		}
		if err = cost.AddVertex(id); err != nil {
			return nil, nil, err
		}
	}
	expected := 0
	for _, cluster := range selected {
		for j, row := range cluster.rows {
			a, b := row.From, row.To
			if a == b || math.IsNaN(row.Relation) || math.IsInf(row.Relation, 0) || row.Relation < 1 || row.Relation > 10 || row.Relation != math.Trunc(row.Relation) {
				return nil, nil, fmt.Errorf("invalid %s row %d: %s -> %s (%g)", cluster.name, j, a, b, row.Relation)
			}
			id := fmt.Sprintf("%s:%04d", cluster.name, j)
			if _, err := strength.AddEdge(a, b, row.Relation, core.WithID(id)); err != nil {
				return nil, nil, fmt.Errorf("%s: %w", id, err)
			}
			if _, err := cost.AddEdge(a, b, 11-row.Relation, core.WithID(id)); err != nil {
				return nil, nil, fmt.Errorf("%s: %w", id, err)
			}
			expected++
		}
	}
	if strength.VertexCount() != len(active) || strength.EdgeCount() != expected || cost.EdgeCount() != expected || cost.VertexCount() != len(active) {
		return nil, nil, fmt.Errorf("university lost a canonical node or a relation row")
	}
	return strength, cost, nil
}

// relationRecord retains the authored context, including parallel observations.
type relationRecord struct {
	id, context string
	row         PeopleRelation
}

// normalizedName supports case and space variants at the input boundary only.
// It does not silently merge different catalogue identities.
func normalizedName(name string) string {
	return strings.ToLower(strings.Join(strings.Fields(strings.ReplaceAll(strings.TrimSpace(name), "_", " ")), "_"))
}

func findIdentities(people map[string]identity, query string) []string {
	needle := normalizedName(query)
	found := make(map[string]bool)
	for id := range people {
		if strings.Contains(normalizedName(id), needle) {
			found[id] = true
		}
	}
	for alias, id := range universityAliases {
		if strings.Contains(normalizedName(alias), needle) {
			found[id] = true
		}
	}
	result := make([]string, 0, len(found))
	for id := range found {
		result = append(result, id)
	}
	sort.Strings(result)
	return result
}

func resolveIdentity(people map[string]identity, input string) (string, error) {
	name := strings.TrimSpace(input)
	if name == "" {
		return "", fmt.Errorf("empty person name")
	}
	if id := canonical(name); people[id].referenceOnly || len(people[id].records) > 0 {
		return id, nil
	}
	key := normalizedName(name)
	exact := make(map[string]bool)
	for id := range people {
		if normalizedName(id) == key {
			exact[id] = true
		}
	}
	for alias, id := range universityAliases {
		if normalizedName(alias) == key {
			exact[id] = true
		}
	}
	if len(exact) == 1 {
		for id := range exact {
			return id, nil
		}
	}
	matches := findIdentities(people, name)
	if len(exact) == 0 && len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 12 {
		return "", fmt.Errorf("%q: %d matches; first 12: %v (use -find)", name, len(matches), matches[:12])
	}
	return "", fmt.Errorf("%q: expected one identity, matches=%v", name, matches)
}

func campusGroup(id string) string {
	for i, group := range [][]string{GroupA, GroupB, GroupC} {
		for _, member := range group {
			if member == id {
				return []string{"A", "B", "C"}[i]
			}
		}
	}
	return "none"
}

func facultyRole(id string) string {
	rank, ok := positionOf[id]
	if !ok {
		return "none"
	}
	switch rank {
	case PosRector:
		return "Rector"
	case PosDean:
		return "Dean"
	case PosChair:
		return "Department Chair"
	case PosProfessor:
		return "Professor"
	case PosCurator:
		return "Curator"
	default:
		return "unknown rank"
	}
}

func affinityLabel(strength float64) string {
	switch {
	case strength <= 3:
		return "rival/enemy"
	case strength >= 7:
		return "ally/friend"
	default:
		return "mixed/critical respect"
	}
}

func relationCatalog(campusOnly bool) map[string]relationRecord {
	result := make(map[string]relationRecord)
	selected := groups()
	if campusOnly {
		selected = selected[:1]
	}
	for _, group := range selected {
		for i, row := range group.rows {
			id := fmt.Sprintf("%s:%04d", group.name, i)
			result[id] = relationRecord{id: id, context: group.name, row: row}
		}
	}
	return result
}

// printAffinities ranks individual authored observations, not invented social
// facts. Parallel records remain separate. All ties are retained in the
// extremes; reverse opinions are never fabricated from an outbound opinion.
func printAffinities(label, person string, rows []relationRecord) {
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].row.Relation != rows[j].row.Relation {
			return rows[i].row.Relation > rows[j].row.Relation
		}
		return rows[i].id < rows[j].id
	})
	fmt.Printf("\n%s (%d observations)\n", label, len(rows))
	if len(rows) == 0 {
		fmt.Println("  no recorded opinions")
		return
	}
	var allies, rivals, mixed int
	for _, r := range rows {
		switch affinityLabel(r.row.Relation) {
		case "ally/friend":
			allies++
		case "rival/enemy":
			rivals++
		default:
			mixed++
		}
		peer := r.row.To
		if peer == person {
			peer = r.row.From
		}
		fmt.Printf("  %2.0f/10 %-22s %s -> %s [%s] context=%s peer-group=%s peer-role=%s\n    %s\n", r.row.Relation, affinityLabel(r.row.Relation), r.row.From, r.row.To, r.id, r.context, campusGroup(peer), facultyRole(peer), r.row.Reasons)
	}
	fmt.Printf("  friends/allies=%d rivals/enemies=%d mixed=%d (records, not unique people)\n", allies, rivals, mixed)
	// The labels are playful interpretations of this engineered score only.
	for _, extreme := range []struct {
		title    string
		value    float64
		eligible bool
	}{
		{"soulmate / strongest positive", rows[0].row.Relation, rows[0].row.Relation >= 7},
		{"archenemy / strongest negative", rows[len(rows)-1].row.Relation, rows[len(rows)-1].row.Relation <= 3},
	} {
		fmt.Printf("  %s: ", extreme.title)
		if !extreme.eligible {
			fmt.Println("none recorded")
			continue
		}
		names := make(map[string]bool)
		for _, r := range rows {
			if r.row.Relation == extreme.value {
				other := r.row.To
				if other == person {
					other = r.row.From
				}
				names[other] = true
			}
		}
		ids := make([]string, 0, len(names))
		for id := range names {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		fmt.Printf("%s (%.0f/10; all ties)\n", strings.Join(ids, ", "), extreme.value)
	}
}

// printReciprocity publishes observed ranges for both directions, preserving
// contradictory parallel contexts instead of averaging them away.
func printReciprocity(person string, outgoing, incoming []relationRecord) {
	type span struct {
		min, max float64
		count    int
	}
	add := func(m map[string]span, id string, x float64) {
		v := m[id]
		if v.count == 0 {
			v.min = x
			v.max = x
		} else {
			v.min = math.Min(v.min, x)
			v.max = math.Max(v.max, x)
		}
		v.count++
		m[id] = v
	}
	out, in := make(map[string]span), make(map[string]span)
	for _, r := range outgoing {
		add(out, r.row.To, r.row.Relation)
	}
	for _, r := range incoming {
		add(in, r.row.From, r.row.Relation)
	}
	ids := make([]string, 0, len(out)+len(in))
	seen := make(map[string]bool)
	for id := range out {
		ids = append(ids, id)
		seen[id] = true
	}
	for id := range in {
		if !seen[id] {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	fmt.Printf("\nReciprocity for %s: %d unique direct contacts\n", person, len(ids))
	mutual, oneway := 0, 0
	bestAlly, worstRival := 0.0, 11.0
	var soulmates, archenemies []string
	for _, id := range ids {
		a, b := out[id], in[id]
		if a.count == 0 || b.count == 0 {
			oneway++
			continue
		}
		mutual++
		label := "context-dependent"
		switch {
		case a.min >= 7 && b.min >= 7:
			label = "mutual alliance"
			score := math.Min(a.min, b.min)
			if score > bestAlly {
				bestAlly = score
				soulmates = nil
			}
			if score == bestAlly {
				soulmates = append(soulmates, id)
			}
		case a.max <= 3 && b.max <= 3:
			label = "mutual rivalry"
			score := math.Max(a.max, b.max)
			if score < worstRival {
				worstRival = score
				archenemies = nil
			}
			if score == worstRival {
				archenemies = append(archenemies, id)
			}
		case (a.min >= 7 && b.max <= 3) || (b.min >= 7 && a.max <= 3):
			label = "opposed opinions"
		}
		fmt.Printf("  %-28s out=[%.0f,%.0f] n=%d in=[%.0f,%.0f] n=%d %s\n", id, a.min, a.max, a.count, b.min, b.max, b.count, label)
	}
	fmt.Printf("reciprocal=%d one-direction-only=%d\n", mutual, oneway)
	if len(soulmates) > 0 {
		fmt.Printf("  mutual soulmates (all observations >=7): %s conservative score=%.0f\n", strings.Join(soulmates, ", "), bestAlly)
	} else {
		fmt.Println("  mutual soulmates: none recorded")
	}
	if len(archenemies) > 0 {
		fmt.Printf("  mutual archenemies (all observations <=3): %s conservative score=%.0f\n", strings.Join(archenemies, ", "), worstRival)
	} else {
		fmt.Println("  mutual archenemies: none recorded")
	}
}

// printCampusContacts summarizes actual direct relationships by group, not
// arbitrary rank-derived edges. Unknown direction is reported as absent.
func printCampusContacts(person string, outgoing, incoming []relationRecord) {
	type counts struct{ out, in int }
	peers := make(map[string]counts)
	for _, r := range outgoing {
		v := peers[r.row.To]
		v.out++
		peers[r.row.To] = v
	}
	for _, r := range incoming {
		v := peers[r.row.From]
		v.in++
		peers[r.row.From] = v
	}
	fmt.Println("\nCampus relations by group (direct contacts, not inferred classmates)")
	for i, group := range [][]string{GroupA, GroupB, GroupC} {
		contacts, out, in := 0, 0, 0
		var known []string
		for _, id := range group {
			if id == person {
				continue
			}
			v := peers[id]
			if v.out+v.in == 0 {
				continue
			}
			contacts++
			out += v.out
			in += v.in
			known = append(known, fmt.Sprintf("%s(out=%d,in=%d)", id, v.out, v.in))
		}
		sort.Strings(known)
		fmt.Printf("  Group %s: members=%d contacts=%d outgoing=%d incoming=%d\n", []string{"A", "B", "C"}[i], len(group), contacts, out, in)
		if len(known) > 0 {
			fmt.Printf("    %s\n", strings.Join(known, ", "))
		}
	}
	var faculty []string
	for id, v := range peers {
		if role := facultyRole(id); role != "none" {
			faculty = append(faculty, fmt.Sprintf("%s [%s out=%d in=%d]", id, role, v.out, v.in))
		}
	}
	sort.Strings(faculty)
	fmt.Printf("  faculty contacts=%d: %s\n", len(faculty), strings.Join(faculty, ", "))
}

// handshakeGraph projects known contacts to an undirected, unweighted graph.
// The projection is a separate objective: direction and strength are NOT used
// to infer agreement. Keep the original catalogue for evidence along every hop.
func handshakeGraph(g *core.Graph) (*core.Graph, error) {
	view, err := core.NewGraph(core.WithDirected(false))
	if err != nil {
		return nil, err
	}
	for _, id := range g.Vertices() {
		if err = view.AddVertex(id); err != nil {
			return nil, err
		}
	}
	for _, e := range g.Edges() {
		if !view.HasEdge(e.From, e.To) {
			if _, err = view.AddEdge(e.From, e.To, 0, core.WithID(e.ID)); err != nil {
				return nil, err
			}
		}
	}
	return view, nil
}

// farthestHop computes the maximum finite SHORTEST path distance from a source.
// This is eccentricity on the reachable set, not the NP-hard longest simple path.
func farthestHop(g *core.Graph, person string) (*bfs.Result, string, error) {
	tree, err := bfs.BFS(g, person)
	if err != nil {
		return nil, "", err
	}
	farthest := person
	for _, id := range g.Vertices() {
		if d, ok := tree.Depth[id]; ok && (d > tree.Depth[farthest] || (d == tree.Depth[farthest] && id < farthest)) {
			farthest = id
		}
	}
	return tree, farthest, nil
}

func printHop(g *core.Graph, tree *bfs.Result, target, label string) error {
	if !tree.Visited[target] {
		fmt.Printf("%s: %s unreachable from %s\n", label, target, tree.StartID)
		return nil
	}
	path, err := tree.PathTo(target)
	if err != nil {
		return err
	}
	if len(path) != tree.Depth[target]+1 || path[0] != tree.StartID || path[len(path)-1] != target {
		return fmt.Errorf("invalid hop witness")
	}
	for i := 1; i < len(path); i++ {
		if !g.HasEdge(path[i-1], path[i]) {
			return fmt.Errorf("missing hop %s -> %s", path[i-1], path[i])
		}
	}
	arrow := " -> "
	if !g.Directed() {
		arrow = " -- "
	}
	fmt.Printf("%s: hops=%d path=%s\n", label, len(path)-1, strings.Join(path, arrow))
	ids := make([]string, 0, len(path)-1)
	for i := 1; i < len(path); i++ {
		neighbors, err := g.Neighbors(path[i-1])
		if err != nil {
			return err
		}
		edgeID := ""
		for _, edge := range neighbors {
			if edge.From == path[i-1] && edge.To == path[i] || !edge.Directed && edge.To == path[i-1] && edge.From == path[i] {
				edgeID = edge.ID
				break
			}
		}
		if edgeID == "" {
			return fmt.Errorf("no original hop edge at %d", i)
		}
		ids = append(ids, edgeID)
	}
	fmt.Printf("  witness IDs=%v\n", ids)
	return nil
}

func printCost(g, cost *core.Graph, person, target string, records map[string]relationRecord, minHops int, reachable bool) error {
	route, err := dijkstra.Bidirectional(cost, person, target)
	if err != nil {
		return err
	}
	if route.Reachable != reachable {
		return fmt.Errorf("weighted and hop reachability disagree")
	}
	if !route.Reachable {
		fmt.Printf("affinity-cost route: %s unreachable from %s\n", target, person)
		return nil
	}
	path, ids, err := route.Path()
	if err != nil {
		return err
	}
	if len(path) != len(ids)+1 || len(path) == 0 || path[0] != person || path[len(path)-1] != target {
		return fmt.Errorf("invalid cost witness")
	}
	total := 0.0
	fmt.Printf("affinity-cost route (cost=11-strength): distance=%.0f hops=%d path=%s\n", route.Distance, len(ids), strings.Join(path, " -> "))
	for i, id := range ids {
		e, err := g.GetEdge(id)
		if err != nil {
			return err
		}
		r, ok := records[id]
		if !ok || e.From != path[i] || e.To != path[i+1] || r.row.Relation != e.Weight {
			return fmt.Errorf("invalid route edge %s", id)
		}
		total += 11 - e.Weight
		fmt.Printf("  %s -> %s strength=%.0f cost=%.0f [%s] %s\n", e.From, e.To, e.Weight, 11-e.Weight, id, r.row.Reasons)
	}
	if total != route.Distance || len(ids) < minHops {
		return fmt.Errorf("cost mismatch %.0f != %.0f", total, route.Distance)
	}
	return nil
}

func printDiameter(g *core.Graph) error {
	bestSource, bestTarget := "", ""
	best := -1
	for _, id := range g.Vertices() {
		tree, target, err := farthestHop(g, id)
		if err != nil {
			return err
		}
		if tree.Depth[target] > best {
			bestSource, bestTarget, best = id, target, tree.Depth[target]
		}
	}
	if best < 0 {
		return nil
	}
	tree, err := bfs.BFS(g, bestSource)
	if err != nil {
		return err
	}
	return printHop(g, tree, bestTarget, "global finite handshake diameter (across components)")
}

// auditUniversity checks the graph projections and publishes a complete report
// for the requested person. Each algorithm retains its own mathematical domain.
func auditUniversity(g, cost *core.Graph, student, target string, campusOnly, diameter bool) error {
	records := relationCatalog(campusOnly)
	hopView := core.UnweightedView(g)
	empty := g.CloneEmpty()
	if empty.VertexCount() != g.VertexCount() || empty.EdgeCount() != 0 || !cost.Weighted() || !cost.Directed() || cost.VertexCount() != g.VertexCount() || len(records) != g.EdgeCount() {
		return fmt.Errorf("graph projection domain mismatch")
	}
	if !g.Weighted() || !g.Directed() || hopView.Weighted() || hopView.EdgeCount() != g.EdgeCount() || cost.EdgeCount() != g.EdgeCount() || hopView.VertexCount() != g.VertexCount() {
		return fmt.Errorf("projection changed topology")
	}
	var outgoing, incoming []relationRecord
	var values []float64
	for _, e := range g.Edges() {
		z, err := hopView.GetEdge(e.ID)
		if err != nil {
			return err
		}
		ce, err := cost.GetEdge(e.ID)
		if err != nil {
			return err
		}
		r, ok := records[e.ID]
		if !ok || r.row.From != e.From || r.row.To != e.To || r.row.Relation != e.Weight || z.Weight != 0 || z.From != e.From || z.To != e.To || z.Directed != e.Directed || ce.Weight != 11-e.Weight || ce.From != e.From || ce.To != e.To || !ce.Directed {
			return fmt.Errorf("projection lost %s", e.ID)
		}
		if e.From == student {
			outgoing = append(outgoing, r)
			values = append(values, e.Weight)
		}
		if e.To == student {
			incoming = append(incoming, r)
			values = append(values, e.Weight)
		}
	}
	fmt.Printf("\n=== %s network: vertices=%d relations=%d ===\n", map[bool]string{true: "campus", false: "full"}[campusOnly], g.VertexCount(), g.EdgeCount())
	if !g.HasVertex(student) {
		fmt.Printf("%s is not a member of this scope\n", student)
		return nil
	}
	in, out, und, err := g.Degree(student)
	if err != nil {
		return err
	}
	if in != len(incoming) || out != len(outgoing) || und != 0 {
		return fmt.Errorf("directed degree mismatch")
	}
	fmt.Printf("%s: incoming=%d outgoing=%d campus group=%s faculty=%s\n", student, in, out, campusGroup(student), facultyRole(student))
	printAffinities("OUTGOING opinions", student, outgoing)
	printAffinities("INCOMING opinions", student, incoming)
	printReciprocity(student, outgoing, incoming)
	printCampusContacts(student, outgoing, incoming)
	if len(values) > 0 {
		summary, err := stats.SummarizePopulation(values)
		if err != nil {
			return err
		}
		if summary.Count != uint64(len(values)) {
			return fmt.Errorf("summary lost observations")
		}
		fmt.Printf("incident strength: n=%d mean=%.3f variance=%.3f min=%.0f max=%.0f\n", summary.Count, summary.Mean, summary.Variance, summary.Min, summary.Max)
	}
	components, err := bfs.Components(context.Background(), hopView)
	if err != nil {
		return err
	}
	forest, err := dfs.Forest(hopView)
	if err != nil {
		return err
	}
	count := 0
	componentSize := 0
	for _, c := range components.Components {
		count += len(c)
		for _, id := range c {
			if id == student {
				componentSize = len(c)
			}
		}
	}
	if count != g.VertexCount() || len(forest.Order) != g.VertexCount() {
		return fmt.Errorf("incomplete graph partition")
	}
	directed, far, err := farthestHop(hopView, student)
	if err != nil {
		return err
	}
	handshake, err := handshakeGraph(g)
	if err != nil {
		return err
	}
	weak, weakFar, err := farthestHop(handshake, student)
	if err != nil {
		return err
	}
	if len(weak.Visited) != componentSize {
		return fmt.Errorf("weak component and handshake projection disagree")
	}
	fmt.Printf("weak components=%d own component=%d directed reachable=%d handshake reachable=%d DFS finished=%d\n", components.Count, componentSize, len(directed.Visited), len(weak.Visited), len(forest.Order))
	if err = printHop(hopView, directed, far, "farthest directed shortest chain"); err != nil {
		return err
	}
	if err = printHop(handshake, weak, weakFar, "farthest undirected handshake chain"); err != nil {
		return err
	}
	if diameter {
		if err = printDiameter(handshake); err != nil {
			return err
		}
	}
	if target == "" {
		target = far
	}
	if !g.HasVertex(target) {
		fmt.Printf("target %s is outside this scope\n", target)
	} else {
		if err = printHop(hopView, directed, target, "fewest directed hops"); err != nil {
			return err
		}
		if err = printHop(handshake, weak, target, "fewest undirected handshakes"); err != nil {
			return err
		}
		if err = printCost(g, cost, student, target, records, directed.Depth[target], directed.Visited[target]); err != nil {
			return err
		}
	}
	// Compare graph-derived degree covariance with independent scalar statistics.
	features := make([]float64, 0, 2*g.VertexCount())
	outbound := make([]float64, 0, g.VertexCount())
	for _, id := range g.Vertices() {
		a, b, _, err := g.Degree(id)
		if err != nil {
			return err
		}
		features = append(features, float64(a), float64(b))
		outbound = append(outbound, float64(b))
	}
	m, err := matrix.NewPreparedDense(g.VertexCount(), 2)
	if err != nil {
		return err
	}
	if err = m.Fill(features); err != nil {
		return err
	}
	cov, means, err := matrix.Covariance(m)
	if err != nil {
		return err
	}
	summary, err := stats.SummarizeSample(outbound)
	if err != nil {
		return err
	}
	variance, err := cov.At(1, 1)
	if err != nil {
		return err
	}
	cross, err := cov.At(0, 1)
	if err != nil {
		return err
	}
	if len(means) != 2 || math.Abs(means[1]-summary.Mean) > 1e-10 || math.Abs(variance-summary.Variance) > 1e-9*math.Max(1, summary.Variance) {
		return fmt.Errorf("degree covariance mismatch")
	}
	fmt.Printf("degree statistics: mean incoming=%.3f mean outgoing=%.3f outgoing sample variance=%.3f covariance=%.3f\n", means[0], means[1], variance, cross)
	return nil
}

func printPerson(people map[string]identity, person string) {
	id := people[person]
	fmt.Printf("\nPERSON %s | campus group=%s | faculty=%s\n", person, campusGroup(person), facultyRole(person))
	if id.referenceOnly {
		fmt.Println("Reference-only identity; no biography supplied")
	} else {
		for _, r := range id.records {
			fmt.Printf("era=%d realm=%s categories=%v\n%s\n", r.Time, r.Nation, r.Category, r.Reasons)
		}
	}
}

func runUniversity() error {
	personArg := flag.String("person", "Satoru_Gojo", "canonical name, alias, or unique search term")
	targetArg := flag.String("target", "", "optional comparison destination")
	scope := flag.String("scope", "both", "campus, full, or both")
	find := flag.String("find", "", "list matching canonical identifiers and exit")
	interactive := flag.Bool("interactive", false, "read names repeatedly from stdin; blank or quit exits")
	diameter := flag.Bool("diameter", false, "compute global finite undirected diameter (all-source BFS)")
	// Keep -v compatible with previous invocation; detailed output is now default.
	flag.Bool("v", true, "deprecated: full report is always printed")
	flag.Parse()
	if flag.NArg() != 0 || (*scope != "campus" && *scope != "full" && *scope != "both") {
		return fmt.Errorf("use -scope campus|full|both; see -h")
	}
	people, err := identities()
	if err != nil {
		return err
	}
	relationCount := 0
	for _, group := range groups() {
		relationCount += len(group.rows)
	}
	fmt.Printf("Engineered university: cards=%d reference-only=%d identities=%d relations=%d\n", len(listOfGreatest)+len(listOfUnRealGreatest), len(universityReferenceOnly), len(people), relationCount)
	fmt.Println("All affinities and academic appointments are authored fiction, not historical evidence.")
	if *find != "" {
		for _, id := range findIdentities(people, *find) {
			fmt.Println(id)
		}
		return nil
	}
	type network struct {
		g, cost *core.Graph
		campus  bool
	}
	var networks []network
	for _, small := range []bool{true, false} {
		if (*scope == "campus" && !small) || (*scope == "full" && small) {
			continue
		}
		g, cost, err := buildUniversity(people, small)
		if err != nil {
			return err
		}
		networks = append(networks, network{g, cost, small})
	}
	target := ""
	if *targetArg != "" {
		target, err = resolveIdentity(people, *targetArg)
		if err != nil {
			return err
		}
	}
	report := func(input string) error {
		person, err := resolveIdentity(people, input)
		if err != nil {
			return err
		}
		printPerson(people, person)
		for _, n := range networks {
			if err = auditUniversity(n.g, n.cost, person, target, n.campus, *diameter); err != nil {
				return err
			}
		}
		return nil
	}
	if !*interactive {
		return report(*personArg)
	}
	fmt.Println("Enter a person, '? fragment' to search, or 'quit'.")
	scanner := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("person> ")
		if !scanner.Scan() {
			return scanner.Err()
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.EqualFold(line, "quit") {
			return nil
		}
		if strings.HasPrefix(line, "?") {
			for _, id := range findIdentities(people, strings.TrimSpace(strings.TrimPrefix(line, "?"))) {
				fmt.Println(id)
			}
			continue
		}
		if err = report(line); err != nil {
			fmt.Fprintln(os.Stderr, err)
		}
	}
}

func main() {
	if err := runUniversity(); err != nil {
		fmt.Fprintln(os.Stderr, "university:", err)
		os.Exit(1)
	}
	// Expected output lines:
	// Engineered university: cards=724 reference-only=86 identities=810 relations=1350
	// === campus network: vertices=87 relations=411 ===
	// Satoru_Gojo: incoming=10 outgoing=3 campus group=B faculty=Curator
	// reciprocal=0 one-direction-only=13
	// === full network: vertices=810 relations=1350 ===
	// Satoru_Gojo: incoming=11 outgoing=3 campus group=B faculty=Curator
}
