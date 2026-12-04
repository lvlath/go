//go:build ignore

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Run from the module root: go run ./examples/verify.go
// Explicit Go file lists are independent of the ignore build constraint.
package main

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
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
	{"pivots", []string{"pivots_causal_replay.go"}},
	{"doubleturn", []string{"doubleturn_scenario_surveillance.go"}},
	{"candleshape", []string{"candleshape_morphology_audit.go"}},
	{"cusum", []string{"cusum_scenario.go"}},
	{"channels", []string{"causal_channel_monitor.go"}},
	{"volume", []string{"volume_feature_replay.go"}},
	{"patterns", []string{"telemetry_pattern_retrieval.go"}},
	{"forecast", []string{"forecast_diagnostics.go"}},
	{"calibration", []string{"calibration_and_regimes.go"}},
	{"recurrent", []string{"masked_recurrent_monitor.go"}},
	{"stress", []string{"stochastic_stress_ensemble.go"}},
	{"fixtures", []string{"generated_topology_audit.go"}},
}

// outputContract distinguishes a conventional exact Output block from selected
// deterministic lines whose values are independently known. A selected-line
// contract is not a full transcript; the executable also checks its invariants.
type outputContract struct {
	exact bool
	lines []string
}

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
	if !found || len(result.lines) == 0 {
		return outputContract{}, fmt.Errorf("%s: missing or empty output contract", path)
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
	flag.Parse()
	if flag.NArg() != 0 || *limit <= 0 {
		return fmt.Errorf("unexpected argument or nonpositive timeout")
	}
	// Module root is explicit; no accidental run in a neighboring project.
	if _, err := os.Stat("go.mod"); err != nil && !(*list) {
		return fmt.Errorf("run from module root: %w", err)
	}
	count := 0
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
			fmt.Printf("%s: go %s\n", s.name, strings.Join(args, " "))
			continue
		}
		expected, err := expectedOutput(filepath.Join("examples", s.files[0]))
		if err != nil {
			return err
		}
		fmt.Printf("\n=== %s ===\n", s.name)
		actual, err := execute(args, *limit)
		if err != nil {
			fmt.Fprint(os.Stderr, string(actual))
			return fmt.Errorf("%s: %w", s.name, err)
		}
		if err = expected.check(actual); err != nil {
			return fmt.Errorf("%s: %w", s.name, err)
		}
		if *repeat {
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
		fmt.Printf("All %d selected scenario(s) passed.\n", count)
	}
	return nil
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
