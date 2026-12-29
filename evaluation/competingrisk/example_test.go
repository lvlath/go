// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran
package competingrisk_test

import (
	"context"
	"fmt"
	cr "github.com/lvlath/go/evaluation/competingrisk"
)

func exampleCurve(rows []cr.Subject) {
	c, e := cr.Estimate(context.Background(), rows, len(rows))
	if e != nil {
		fmt.Println(e)
		return
	}
	p := c.Points[len(c.Points)-1]
	fmt.Printf("n=%d t=%d S=%.3f F1=%.3f F2=%.3f\n", c.Initial, p.Time, p.Survival, p.FirstCIF, p.SecondCIF)
}

// ExampleEstimate_equipment compares electrical and mechanical failures in a fleet.
func ExampleEstimate_equipment() {
	exampleCurve([]cr.Subject{row(1, cr.First), row(1, cr.Second), row(1, cr.Censor), row(2, cr.First), row(2, cr.Second), row(2, cr.Censor), row(3, cr.First), row(3, cr.Second), row(3, cr.Censor), row(4, cr.First), row(4, cr.Second), row(4, cr.Censor)})
	// Output:
	// n=12 t=4 S=0.144 F1=0.428 F2=0.428
}

// ExampleEstimate_jobs distinguishes successful jobs, errors and monitoring loss.
func ExampleEstimate_jobs() {
	exampleCurve([]cr.Subject{row(1, cr.First), row(1, cr.First), row(1, cr.First), row(1, cr.Second), row(2, cr.First), row(2, cr.First), row(2, cr.Second), row(2, cr.Second), row(3, cr.First), row(3, cr.Second), row(3, cr.Censor), row(3, cr.Censor)})
	// Output:
	// n=12 t=3 S=0.167 F1=0.500 F2=0.333
}

// ExampleEstimate_horizon administratively censors event-free histories at tick 10.
func ExampleEstimate_horizon() {
	exampleCurve([]cr.Subject{row(1, cr.First), row(2, cr.Second), row(3, cr.First), row(4, cr.Second), row(5, cr.First), row(6, cr.Second), row(10, cr.Censor), row(10, cr.Censor), row(10, cr.Censor), row(10, cr.Censor), row(10, cr.Censor), row(10, cr.Censor)})
	// Output:
	// n=12 t=10 S=0.500 F1=0.250 F2=0.250
}

// ExampleEstimate_outage records the last confirmed tick, including zero exposure.
func ExampleEstimate_outage() {
	exampleCurve([]cr.Subject{row(0, cr.Censor), row(0, cr.Censor), row(1, cr.Censor), row(1, cr.Censor), row(2, cr.First), row(2, cr.Second), row(2, cr.Censor), row(2, cr.Censor), row(3, cr.First), row(3, cr.Second), row(3, cr.Censor), row(3, cr.Censor)})
	// Output:
	// n=12 t=3 S=0.375 F1=0.312 F2=0.312
}

// ExampleEstimate_symmetry exchanges cause labels without changing survival.
func ExampleEstimate_symmetry() {
	r := []cr.Subject{row(1, cr.First), row(1, cr.First), row(1, cr.Second), row(1, cr.Censor), row(2, cr.First), row(2, cr.First), row(2, cr.Second), row(2, cr.Censor), row(3, cr.First), row(3, cr.First), row(3, cr.Second), row(3, cr.Censor)}
	exampleCurve(r)
	for i := range r {
		if r[i].Cause == cr.First {
			r[i].Cause = cr.Second
		} else if r[i].Cause == cr.Second {
			r[i].Cause = cr.First
		}
	}
	exampleCurve(r)
	// Output:
	// n=12 t=3 S=0.117 F1=0.589 F2=0.294
	// n=12 t=3 S=0.117 F1=0.294 F2=0.589
}
