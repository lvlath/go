//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run from the module root: go run ./examples/verify.go
// Explicit Go file lists are independent of the ignore build constraint.
package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

type scenario struct {
	name  string
	files []string
}

var scenarios = []scenario{
	{"routing", []string{"dijkstra_network_operations.go", "ukrainian_map_data.go"}},
	{"grid", []string{"dijkstra_grid_navigation.go"}},
	{"university", []string{"core_university_network.go", "university_data.go"}},
	{"steiner", []string{"mst_steiner_networks.go"}},
	{"alignment", []string{"dtw_alignment_workflows.go"}},
	{"infrastructure", []string{"infrastructure_resilience.go"}},
	{"dispatch", []string{"tsp_medical_dispatch.go"}},
	{"portfolio", []string{"portfolio_risk_audit.go"}},
	{"execution", []string{"execution_tape_audit.go"}},
	{"structure", []string{"market_structure_surveillance.go"}},
	{"quality", []string{"forecast_quality_monitor.go"}},
	{"channels", []string{"causal_channel_monitor.go"}},
	{"volume", []string{"volume_feature_replay.go"}},
	{"patterns", []string{"telemetry_pattern_retrieval.go"}},
	{"forecast", []string{"forecast_diagnostics.go"}},
	{"calibration", []string{"calibration_and_regimes.go"}},
	{"recurrent", []string{"masked_recurrent_monitor.go"}},
	{"stress", []string{"stochastic_stress_ensemble.go"}},
	{"fixtures", []string{"generated_topology_audit.go"}},
	{"calibrated_event_forecast", []string{"calibrated_event_forecast.go"}},
	{"competing_event_survival", []string{"competing_event_survival.go"}},
	{"liquidity_execution_audit", []string{"liquidity_execution_audit.go"}},
	{"adaptive_state_forecasting", []string{"adaptive_state_forecasting.go"}},
	{"forecast_reliability_monitor", []string{"forecast_reliability_monitor.go"}},
	{"optimizer_model_comparison", []string{"optimizer_model_comparison.go"}},
	{"island_task", []string{"island_task.go"}},
	{"clock_evidence", []string{"clock_evidence.go"}},
}

// The original selected-line scenarios are an explicit migration exception.
// Neither of the new scenarios may use this weaker output contract.
// Composition profiles are independent of stdout migration exceptions.
// The existing 3-7 import allowance is intentionally restricted to these names.
var compositionProfiles = map[string]string{
	"routing": "legacy", "grid": "legacy", "university": "legacy", "steiner": "legacy",
	"alignment": "legacy", "infrastructure": "legacy", "dispatch": "legacy", "portfolio": "legacy",
	"execution": "legacy", "structure": "legacy", "quality": "legacy", "channels": "legacy",
	"volume": "legacy", "patterns": "legacy", "forecast": "legacy", "calibration": "legacy",
	"recurrent": "legacy", "stress": "legacy", "fixtures": "legacy",
	"calibrated_event_forecast":    "integrated",
	"competing_event_survival":     "integrated",
	"liquidity_execution_audit":    "integrated",
	"adaptive_state_forecasting":   "integrated",
	"forecast_reliability_monitor": "integrated",
	"optimizer_model_comparison":   "integrated",
	"island_task":                  "focused",
	"clock_evidence":               "focused",
}

// Review candidates have not yet acquired a verified full transcript. They are
// not release-eligible. A reviewed migration removes the name and adds Output.
var reviewCandidates = map[string]bool{
	"calibrated_event_forecast":    true,
	"competing_event_survival":     true,
	"liquidity_execution_audit":    true,
	"adaptive_state_forecasting":   true,
	"forecast_reliability_monitor": true,
	"optimizer_model_comparison":   true,
	"island_task":                  true,
}

var legacySelected = map[string]bool{
	"routing": true, "grid": true, "university": true, "steiner": true, "alignment": true,
	"infrastructure": true, "dispatch": true, "channels": true, "volume": true, "patterns": true,
	"forecast": true, "calibration": true, "recurrent": true, "stress": true, "fixtures": true,
}

// checkManifest audits the flat scenario inventory before any selected run.
// Direct imports count composition; it does not infer transitive use or prove
// that a scenario actually exercises its imported package's contract.
func checkManifest() error {
	const prefix = "github.com/lvlath/go/"
	// Each owning package lives one level below its domain and provides a charter.
	charters, err := filepath.Glob(filepath.Join("*", "*", "doc.go"))
	if err != nil {
		return err
	}
	if len(charters) == 0 {
		return fmt.Errorf("no algorithm package charters below domain directories")
	}
	packages := make(map[string]bool, len(charters))
	for _, charter := range charters {
		packages[filepath.ToSlash(filepath.Dir(charter))] = false
	}
	entries, err := os.ReadDir("examples")
	if err != nil {
		return err
	}
	files := make(map[string]*ast.File)
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".go") || name == "verify.go" {
			continue
		}
		f, e := parser.ParseFile(token.NewFileSet(), filepath.Join("examples", name), nil, parser.ParseComments)
		if e != nil {
			return e
		}
		if f.Name.Name != "main" {
			return fmt.Errorf("%s: expected package main", name)
		}
		files[name] = f
	}
	used := make(map[string]bool)
	names := make(map[string]bool)
	for _, s := range scenarios {
		if names[s.name] || len(s.files) < 1 || len(s.files) > 2 {
			return fmt.Errorf("invalid scenario registration %q", s.name)
		}
		names[s.name] = true
		imports := make(map[string]bool)
		for i, name := range s.files {
			f, ok := files[name]
			if !ok || used[name] {
				return fmt.Errorf("missing or duplicate scenario file %s", name)
			}
			used[name] = true
			mains := 0
			for _, decl := range f.Decls {
				if fn, ok := decl.(*ast.FuncDecl); ok && fn.Recv == nil && fn.Name.Name == "main" {
					mains++
				}
			}
			want := 0
			if i == 0 {
				want = 1
			}
			if mains != want {
				return fmt.Errorf("%s: main count %d, want %d", name, mains, want)
			}
			for _, spec := range f.Imports {
				path, e := strconv.Unquote(spec.Path.Value)
				if e != nil {
					return e
				}
				if strings.HasPrefix(path, prefix) {
					pkg := strings.TrimPrefix(path, prefix)
					if _, ok := packages[pkg]; !ok {
						return fmt.Errorf("%s: unrecognized library package %s", name, pkg)
					}
					if spec.Name != nil && (spec.Name.Name == "_" || spec.Name.Name == ".") {
						return fmt.Errorf("%s: non-explicit algorithm import %s", name, pkg)
					}
					imports[pkg], packages[pkg] = true, true
				}
			}
		}
		profile := compositionProfiles[s.name]
		lo, hi := 3, 7
		switch profile {
		case "legacy":
		case "focused":
			hi = 5
		case "integrated":
			lo, hi = 6, 10
		case "research":
			hi = 10
		default:
			return fmt.Errorf("%s: missing or invalid composition profile", s.name)
		}
		if len(imports) < lo || len(imports) > hi {
			return fmt.Errorf("%s (%s): %d distinct algorithm imports, want %d..%d", s.name, profile, len(imports), lo, hi)
		}
		contract, e := expectedOutput(filepath.Join("examples", s.files[0]))
		if e != nil {
			if reviewCandidates[s.name] && errors.Is(e, errMissingOutput) {
				continue
			}
			return e
		}
		if !contract.exact && !legacySelected[s.name] {
			return fmt.Errorf("%s: new scenarios require a complete Output block", s.name)
		}
	}
	// Scan in sorted directory order, rather than reporting random map keys.
	for _, entry := range entries {
		if _, ok := files[entry.Name()]; ok && !used[entry.Name()] {
			return fmt.Errorf("unregistered example or dataset: %s", entry.Name())
		}
	}
	for _, charter := range charters {
		pkg := filepath.ToSlash(filepath.Dir(charter))
		if !packages[pkg] {
			return fmt.Errorf("algorithm package not represented: %s", pkg)
		}
	}
	return nil
}

// outputContract distinguishes a conventional exact Output block from selected
// deterministic lines whose values are independently known. A selected-line
// contract is not a full transcript; the executable also checks its invariants.
type outputContract struct {
	exact bool
	lines []string
}

var errMissingOutput = errors.New("missing output contract")

func expectedOutput(path string) (outputContract, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return outputContract{}, err
	}
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	var result outputContract
	found, active := false, false
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "// Output:" || line == "// Expected output lines:" {
			if found {
				return outputContract{}, fmt.Errorf("%s: duplicate output marker", path)
			}
			found, active = true, true
			result.exact = line == "// Output:"
			continue
		}
		if !active {
			continue
		}
		if line == "//" {
			result.lines = append(result.lines, "")
			continue
		}
		if !strings.HasPrefix(line, "// ") {
			active = false
			continue
		}
		result.lines = append(result.lines, strings.TrimPrefix(line, "// "))
	}
	if !found {
		return outputContract{}, fmt.Errorf("%s: %w", path, errMissingOutput)
	}
	if len(result.lines) == 0 {
		return outputContract{}, fmt.Errorf("%s: empty output contract", path)
	}
	return result, nil
}

func (c outputContract) check(actual []byte) error {
	if c.exact {
		expected := strings.Join(c.lines, "\n") + "\n"
		if !bytes.Equal(actual, []byte(expected)) {
			return fmt.Errorf("exact stdout mismatch\nwant:\n%s\ngot:\n%s", expected, actual)
		}
		return nil
	}
	// Match complete lines in order; do not accept substring matches or a
	// reordered report. Runtime checks guard the other numerical witnesses.
	matched := 0
	for _, line := range strings.Split(string(actual), "\n") {
		if matched < len(c.lines) && line == c.lines[matched] {
			matched++
		}
	}
	if matched != len(c.lines) {
		return fmt.Errorf("missing ordered output line %q\ngot:\n%s", c.lines[matched], actual)
	}
	return nil
}

func execute(args []string, limit time.Duration) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), limit)
	defer cancel()
	cmd := exec.CommandContext(ctx, "go", args...)
	cmd.Stderr = os.Stderr
	actual, err := cmd.Output()
	if ctx.Err() != nil {
		return actual, ctx.Err()
	}
	return actual, err
}

func run() error {
	only := flag.String("only", "", "run one scenario by name")
	list := flag.Bool("list", false, "list commands without executing")
	limit := flag.Duration("timeout", 2*time.Minute, "per-scenario watchdog, not a mathematical cancellation test")
	race := flag.Bool("race", false, "also instrument the scenario with the Go race detector")
	repeat := flag.Bool("repeat", false, "run twice and compare the entire stdout byte-for-byte")
	review := flag.Bool("review", false, "run unbaselined candidates; not a release gate")
	flag.Bool("v", false, "compatibility flag; full stdout is always shown")
	flag.Parse()
	if flag.NArg() != 0 || *limit <= 0 {
		return fmt.Errorf("unexpected argument or nonpositive timeout")
	}
	// Module root is explicit; no accidental run in a neighboring project.
	if _, err := os.Stat("go.mod"); err != nil {
		return fmt.Errorf("run from module root: %w", err)
	}
	if err := checkManifest(); err != nil {
		return fmt.Errorf("scenario inventory: %w", err)
	}
	// Fail closed before launching any release run that includes an unreviewed candidate.
	if !*list && !*review {
		for _, s := range scenarios {
			if (*only == "" || *only == s.name) && reviewCandidates[s.name] {
				return fmt.Errorf("%s: review pending; use -review -only %s (not release verification)", s.name, s.name)
			}
		}
	}
	count, pending := 0, 0
	for _, s := range scenarios {
		if *only != "" && *only != s.name {
			continue
		}
		count++
		args := []string{"run"}
		if *race {
			args = append(args, "-race")
		}
		for _, f := range s.files {
			path := filepath.Join("examples", f)
			if !*list {
				if _, err := os.Stat(path); err != nil {
					return err
				}
			}
			args = append(args, path)
		}
		if *list {
			status := "canonical"
			if reviewCandidates[s.name] {
				status = "review-pending"
			}
			fmt.Printf("%s [%s, %s]: go %s\n", s.name, compositionProfiles[s.name], status, strings.Join(args, " "))
			continue
		}
		expected, err := expectedOutput(filepath.Join("examples", s.files[0]))
		unbaselined := *review && reviewCandidates[s.name] && errors.Is(err, errMissingOutput)
		if err != nil && !unbaselined {
			return err
		}
		if reviewCandidates[s.name] {
			pending++
			fmt.Printf("REVIEW-PENDING %s (no release acceptance)\n", s.name)
		}
		fmt.Printf("\n=== %s ===\n", s.name)
		actual, err := execute(args, *limit)
		if err != nil {
			fmt.Fprint(os.Stderr, string(actual))
			return fmt.Errorf("%s: %w", s.name, err)
		}
		if unbaselined {
			if len(strings.Split(strings.TrimSpace(string(actual)), "\n")) < 2 {
				return fmt.Errorf("%s: review requires a numerical report, not a success-only line", s.name)
			}
		} else if err = expected.check(actual); err != nil {
			return fmt.Errorf("%s: %w", s.name, err)
		}
		if *repeat || reviewCandidates[s.name] {
			again, err := execute(args, *limit)
			if err != nil {
				return fmt.Errorf("%s repeat: %w", s.name, err)
			}
			if !bytes.Equal(actual, again) {
				return fmt.Errorf("%s: full stdout changed between identical runs", s.name)
			}
		}
		fmt.Print(string(actual))
	}
	if count == 0 {
		return fmt.Errorf("unknown scenario %q", *only)
	}
	if !*list {
		if pending != 0 {
			fmt.Printf("Executed %d scenarios; %d remain review-pending. NOT release verification.\n", count, pending)
		} else {
			fmt.Printf("All %d selected scenario(s) passed.\n", count)
		}
	}
	return nil
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
