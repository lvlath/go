// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package matrix_test contains unit tests for matrix validators.
//
// Purpose:
//   - Validate structural preconditions (nil/shape/square).
//   - Validate numeric preconditions (finite-only) where explicitly required.
//
// Design:
//   - Tests avoid brittle coupling to AdjacencyMatrix field names.
//   - Optional index-metadata checks are performed only if an exported index-map field exists.
//
// Determinism & Performance:
//   - All tests use fixed inputs and deterministic loops.
//   - No randomized behavior in validator tests.
//
// AI-Hints:
//   - Keep validator tests focused on contracts (sentinel errors and invariants).
//   - Do not encode assumptions about unexported fields from another package (matrix_test).

package matrix_test

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/lvlath/go/numeric/matrix"
)

// --- Basic structural validators ---------------------------------------------

func TestValidateNotNil(t *testing.T) {
	t.Parallel()

	AssertErrorIs(t, matrix.ValidateNotNil(nil), matrix.ErrNilMatrix)

	m := IdentityDense(t, 2)
	if err := matrix.ValidateNotNil(m); err != nil {
		t.Fatalf("ValidateNotNil: %v", err)
	}
}

func TestValidateSameShape(t *testing.T) {
	t.Parallel()

	a, _ := matrix.NewDense(3, 2)
	b, _ := matrix.NewDense(3, 2)
	c, _ := matrix.NewDense(2, 2)
	d, _ := matrix.NewDense(3, 1)

	if err := matrix.ValidateSameShape(a, b); err != nil {
		t.Fatalf("ValidateSameShape (equal): %v", err)
	}
	AssertErrorIs(t, matrix.ValidateSameShape(a, c), matrix.ErrDimensionMismatch)
	AssertErrorIs(t, matrix.ValidateSameShape(a, d), matrix.ErrDimensionMismatch)
}

func TestValidateSquare(t *testing.T) {
	t.Parallel()

	sq, _ := matrix.NewIdentity(4)
	if err := matrix.ValidateSquare(sq); err != nil {
		t.Fatalf("ValidateSquare (square): %v", err)
	}

	nsq, _ := matrix.NewDense(3, 4)
	//AssertErrorIs(t, matrix.ValidateSquare(nsq), matrix.ErrDimensionMismatch)
	AssertErrorIs(t, matrix.ValidateSquare(nsq), matrix.ErrNonSquare)
	AssertErrorIs(t, matrix.ValidateSquare(nil), matrix.ErrNilMatrix)
}

func TestValidateVecLen(t *testing.T) {
	t.Parallel()

	x := make([]float64, 4)
	if err := matrix.ValidateVecLen(x, 4); err != nil {
		t.Fatalf("ValidateVecLen (ok): %v", err)
	}
	AssertErrorIs(t, matrix.ValidateVecLen(x, 5), matrix.ErrDimensionMismatch)
	AssertErrorIs(t, matrix.ValidateVecLen(nil, 3), matrix.ErrNilMatrix)
}

func TestValidateBinarySameShape(t *testing.T) {
	t.Parallel()

	a, _ := matrix.NewDense(2, 3)
	b, _ := matrix.NewDense(2, 3)
	c, _ := matrix.NewDense(2, 4)

	if err := matrix.ValidateBinarySameShape(a, b); err != nil {
		t.Fatalf("ValidateBinarySameShape (ok): %v", err)
	}
	AssertErrorIs(t, matrix.ValidateBinarySameShape(a, c), matrix.ErrDimensionMismatch)
	AssertErrorIs(t, matrix.ValidateBinarySameShape(a, nil), matrix.ErrNilMatrix)
}

func TestValidateSquareNonNil(t *testing.T) {
	t.Parallel()

	m := IdentityDense(t, 3)
	if err := matrix.ValidateSquareNonNil(m); err != nil {
		t.Fatalf("ValidateSquareNonNil (ok): %v", err)
	}
	AssertErrorIs(t, matrix.ValidateSquareNonNil(nil), matrix.ErrNilMatrix)

	nsq, _ := matrix.NewDense(2, 3)
	//AssertErrorIs(t, matrix.ValidateSquareNonNil(nsq), matrix.ErrDimensionMismatch)
	AssertErrorIs(t, matrix.ValidateSquareNonNil(nsq), matrix.ErrNonSquare)
}

func TestValidateMulCompatible(t *testing.T) {
	t.Parallel()

	a, _ := matrix.NewDense(2, 4)
	b, _ := matrix.NewDense(4, 3)
	c, _ := matrix.NewDense(3, 3)

	if err := matrix.ValidateMulCompatible(a, b); err != nil {
		t.Fatalf("ValidateMulCompatible (ok): %v", err)
	}
	AssertErrorIs(t, matrix.ValidateMulCompatible(a, c), matrix.ErrDimensionMismatch)
	AssertErrorIs(t, matrix.ValidateMulCompatible(nil, b), matrix.ErrNilMatrix)
	AssertErrorIs(t, matrix.ValidateMulCompatible(a, nil), matrix.ErrNilMatrix)
}

func TestValidateSymmetric(t *testing.T) {
	t.Parallel()

	m := IdentityDense(t, 3)
	if err := matrix.ValidateSymmetric(m, 1e-9); err != nil {
		t.Fatalf("ValidateSymmetric (identity): %v", err)
	}

	asym := MustDense(t, 2, 2)
	MustSet(t, asym, 0, 1, 1.0)
	MustSet(t, asym, 1, 0, 2.0)
	AssertErrorIs(t, matrix.ValidateSymmetric(asym, 0.5), matrix.ErrAsymmetry)

	// NaN/Inf tolerance must be rejected.
	AssertErrorIs(t, matrix.ValidateSymmetric(m, math.NaN()), matrix.ErrNaNInf) // NaN
}

// --- Value-level validator ----------------------------------------------------

func TestValidateAllFinite(t *testing.T) {
	t.Parallel()

	AssertErrorIs(t, matrix.ValidateAllFinite(nil), matrix.ErrNilMatrix)

	ok := NewFilledDense(t, 2, 2, []float64{1, 2, 3, 4})
	if err := matrix.ValidateAllFinite(ok); err != nil {
		t.Fatalf("ValidateAllFinite (finite): %v", err)
	}

	// Build a "dirty" matrix via raw ingest (Fill), not via Set().
	dirty, _ := matrix.NewPreparedDense(2, 2, matrix.WithNoValidateNaNInf())
	bad := []float64{1, math.NaN(), 3, math.Inf(1)}
	// Raw-ingest to avoid Set() numeric-policy on NaN/Inf.
	MustFillRowMajor(t, dirty, bad)

	AssertErrorIs(t, matrix.ValidateAllFinite(dirty), matrix.ErrNaNInf)
}

// --- Distance-matrix validator ------------------------------------------------

func TestValidateDistanceMatrix_AllowsPositiveInfOffDiagonal(t *testing.T) {
	t.Parallel()

	d, err := matrix.NewPreparedDense(2, 2, matrix.WithAllowInfDistances())
	if err != nil {
		t.Fatalf("NewPreparedDense: %v", err)
	}

	MustSet(t, d, 0, 0, 0)
	if err = d.Set(0, 1, math.Inf(+1)); err != nil {
		t.Fatalf("Set(0,1,+Inf): %v", err)
	}
	MustSet(t, d, 1, 0, 3)
	MustSet(t, d, 1, 1, 0)

	if err = matrix.ValidateDistanceMatrix(d); err != nil {
		t.Fatalf("ValidateDistanceMatrix(+Inf off-diagonal): %v", err)
	}
}

func TestValidateDistanceMatrix_RejectsNaNDespiteDisabledDenseValidation(t *testing.T) {
	t.Parallel()

	d, err := matrix.NewPreparedDense(
		2,
		2,
		matrix.WithNoValidateNaNInf(),
		matrix.WithAllowInfDistances(),
	)
	if err != nil {
		t.Fatalf("NewPreparedDense: %v", err)
	}

	if err = d.Set(0, 0, 0); err != nil {
		t.Fatalf("Set(0,0): %v", err)
	}
	if err = d.Set(0, 1, math.NaN()); err != nil {
		t.Fatalf("Set(0,1,NaN): %v", err)
	}
	if err = d.Set(1, 0, 1); err != nil {
		t.Fatalf("Set(1,0): %v", err)
	}
	if err = d.Set(1, 1, 0); err != nil {
		t.Fatalf("Set(1,1): %v", err)
	}

	err = matrix.ValidateDistanceMatrix(d)
	if !errors.Is(err, matrix.ErrNaNInf) {
		t.Fatalf("ValidateDistanceMatrix(NaN): got %v, want ErrNaNInf", err)
	}
}

func TestValidateDistanceMatrix_RejectsNegativeInf(t *testing.T) {
	t.Parallel()

	d, err := matrix.NewPreparedDense(
		2,
		2,
		matrix.WithNoValidateNaNInf(),
		matrix.WithAllowInfDistances(),
	)
	if err != nil {
		t.Fatalf("NewPreparedDense: %v", err)
	}

	if err = d.Set(0, 0, 0); err != nil {
		t.Fatalf("Set(0,0): %v", err)
	}
	if err = d.Set(0, 1, math.Inf(-1)); err != nil {
		t.Fatalf("Set(0,1,-Inf): %v", err)
	}
	if err = d.Set(1, 0, 1); err != nil {
		t.Fatalf("Set(1,0): %v", err)
	}
	if err = d.Set(1, 1, 0); err != nil {
		t.Fatalf("Set(1,1): %v", err)
	}

	err = matrix.ValidateDistanceMatrix(d)
	if !errors.Is(err, matrix.ErrNaNInf) {
		t.Fatalf("ValidateDistanceMatrix(-Inf): got %v, want ErrNaNInf", err)
	}
}

func TestValidateDistanceMatrix_RejectsPositiveInfWhenDisallowed(t *testing.T) {
	t.Parallel()

	d, err := matrix.NewPreparedDense(2, 2, matrix.WithAllowInfDistances())
	if err != nil {
		t.Fatalf("NewPreparedDense: %v", err)
	}

	MustSet(t, d, 0, 0, 0)
	if err = d.Set(0, 1, math.Inf(+1)); err != nil {
		t.Fatalf("Set(0,1,+Inf): %v", err)
	}
	MustSet(t, d, 1, 0, 1)
	MustSet(t, d, 1, 1, 0)

	err = matrix.ValidateDistanceMatrix(d, matrix.WithDisallowInfDistances())
	if !errors.Is(err, matrix.ErrNaNInf) {
		t.Fatalf("ValidateDistanceMatrix(disallow +Inf): got %v, want ErrNaNInf", err)
	}
}

func TestValidateDistanceMatrix_RejectsPositiveInfDiagonal(t *testing.T) {
	t.Parallel()

	d, err := matrix.NewPreparedDense(1, 1, matrix.WithAllowInfDistances())
	if err != nil {
		t.Fatalf("NewPreparedDense: %v", err)
	}

	if err = d.Set(0, 0, math.Inf(+1)); err != nil {
		t.Fatalf("Set(0,0,+Inf): %v", err)
	}

	err = matrix.ValidateDistanceMatrix(d)
	if !errors.Is(err, matrix.ErrBadShape) {
		t.Fatalf("ValidateDistanceMatrix(+Inf diagonal): got %v, want ErrBadShape", err)
	}
}

func TestValidateDistanceMatrix_RejectsNonZeroDiagonalOutsideEpsilon(t *testing.T) {
	t.Parallel()

	d, err := matrix.NewPreparedDense(2, 2)
	if err != nil {
		t.Fatalf("NewPreparedDense: %v", err)
	}

	MustSet(t, d, 0, 0, 0)
	MustSet(t, d, 0, 1, 1)
	MustSet(t, d, 1, 0, 1)
	MustSet(t, d, 1, 1, 0.25)

	err = matrix.ValidateDistanceMatrix(d, matrix.WithEpsilon(0.01))
	if !errors.Is(err, matrix.ErrBadShape) {
		t.Fatalf("ValidateDistanceMatrix(non-zero diagonal): got %v, want ErrBadShape", err)
	}
}

// --- Graph adjacency wrapper validator ---------------------------------------

func TestValidateGraphAdjacency_Structural(t *testing.T) {
	t.Parallel()

	// Nil wrapper.
	AssertErrorIs(t, matrix.ValidateGraphAdjacency((*matrix.AdjacencyMatrix)(nil)), matrix.ErrNilMatrix)

	// Nil Mat.
	gNilMat := &matrix.AdjacencyMatrix{Mat: nil}
	AssertErrorIs(t, matrix.ValidateGraphAdjacency(gNilMat), matrix.ErrNilMatrix)

	// Non-square Mat.
	nsq, _ := matrix.NewDense(2, 3)
	gNonSquare := &matrix.AdjacencyMatrix{Mat: nsq}
	//AssertErrorIs(t, matrix.ValidateGraphAdjacency(gNonSquare), matrix.ErrDimensionMismatch)
	AssertErrorIs(t, matrix.ValidateGraphAdjacency(gNonSquare), matrix.ErrNonSquare)

	// Square ok.
	g := &matrix.AdjacencyMatrix{Mat: IdentityDense(t, 2)}
	if err := matrix.ValidateGraphAdjacency(g); err != nil {
		t.Fatalf("ValidateGraphAdjacency (square): %v", err)
	}
}

// svdExceptionalMatrix supplies an external Matrix whose read operations can
// fail independently of the built-in Dense numeric storage policy.
type svdExceptionalMatrix struct {
	rows, cols int
	fail       error
	value      float64
}

func (s *svdExceptionalMatrix) Rows() int { return s.rows }
func (s *svdExceptionalMatrix) Cols() int { return s.cols }
func (s *svdExceptionalMatrix) At(int, int) (float64, error) {
	return s.value, s.fail
}
func (s *svdExceptionalMatrix) Set(int, int, float64) error { return nil }
func (s *svdExceptionalMatrix) Clone() matrix.Matrix {
	copyEM := *s
	return &copyEM
}

// TestSVD_ExternalValidation preserves the matrix error family when a generic
// backend returns a sentinel, an input is nonfinite, or shape product overflows.
func TestSVD_ExternalValidation(t *testing.T) {
	original := errors.New("external matrix driver failure")
	cases := []struct {
		name  string
		input matrix.Matrix
		want  error
	}{
		{"driver-error", &svdExceptionalMatrix{rows: 2, cols: 2, fail: original}, original},
		{"nan", &svdExceptionalMatrix{rows: 2, cols: 2, value: math.NaN()}, matrix.ErrNaNInf},
		{"positive-infinity", &svdExceptionalMatrix{rows: 1, cols: 1, value: math.Inf(1)}, matrix.ErrNaNInf},
		{"negative-infinity", &svdExceptionalMatrix{rows: 1, cols: 1, value: math.Inf(-1)}, matrix.ErrNaNInf},
		{"empty-row-domain", &svdExceptionalMatrix{rows: 0, cols: 5}, matrix.ErrBadShape},
		{"empty-column-domain", &svdExceptionalMatrix{rows: 5, cols: 0}, matrix.ErrBadShape},
		{"allocation-product-overflow", &svdExceptionalMatrix{rows: int(^uint(0) >> 1), cols: 2}, matrix.ErrInvalidDimensions},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			result, err := matrix.SVDDefault(context.Background(), tc.input)
			if result != nil || !errors.Is(err, tc.want) {
				t.Fatalf("result=%v, err=%v; want %v", result, err, tc.want)
			}
		})
	}
	var typedNil *matrix.Dense
	if result, err := matrix.SVDDefault(context.Background(), typedNil); result != nil || !errors.Is(err, matrix.ErrNilMatrix) {
		t.Fatalf("typed nil: result=%v err=%v", result, err)
	}
}

// TestSVD_FacadeParity ensures all three ergonomic facades share one kernel,
// preserving singular values, ownership and error classification.
func TestSVD_FacadeParity(t *testing.T) {
	data := []float64{3, 2, 1, 0, 1, 2, 2, 0, 1}
	input := svdFixture(t, 3, 3, data)
	canonical, err := matrix.SVD(context.Background(), input, matrix.SVDOptions{})
	if err != nil {
		t.Fatal(err)
	}
	wrappers := []func() (*matrix.SVDResult, error){
		func() (*matrix.SVDResult, error) { return matrix.SVDDefault(context.Background(), input) },
		func() (*matrix.SVDResult, error) { return matrix.SVDWithTolerance(context.Background(), input, 0) },
		func() (*matrix.SVDResult, error) { return matrix.SVDWithMaxIterations(context.Background(), input, 0) },
	}
	for index, run := range wrappers {
		got, runErr := run()
		if runErr != nil {
			t.Fatalf("wrapper %d failed: %v", index, runErr)
		}
		if got.Rank != canonical.Rank || got.Iterations != canonical.Iterations || len(got.SingularValues) != len(canonical.SingularValues) {
			t.Fatalf("wrapper %d changed diagnostics", index)
		}
		for i := range got.SingularValues {
			if got.SingularValues[i] != canonical.SingularValues[i] {
				t.Fatalf("wrapper %d mode %d: %g vs %g", index, i, got.SingularValues[i], canonical.SingularValues[i])
			}
		}
	}
	if _, err = matrix.SVDWithMaxIterations(context.Background(), input, -1); !errors.Is(err, matrix.ErrInvalidOption) {
		t.Fatalf("max-sweeps wrapper lost invalid-options classification: %v", err)
	}
}
