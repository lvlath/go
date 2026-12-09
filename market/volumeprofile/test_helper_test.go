// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2025-2026 katalvlaran

// Package volumeprofile_test contains procedural fixtures and an independent
// arbitrary-precision oracle. Never substitute production arithmetic here.
package volumeprofile_test

import (
	"context"
	"errors"
	"fmt"
	"math/big"
	"math/rand"
	"slices"
	"testing"

	"github.com/lvlath/go/market/volumeprofile"
)

// expectedMethod is an independent literal, deliberately not the production constant.
const expectedMethod = "trade-bins-v1"

// nilable mirrors the single-method core.Nilable interface structurally.
// This keeps the package independently testable without importing graph infrastructure.
type nilable interface{ IsNil() bool }

var _ nilable = (*volumeprofile.Result)(nil)

// makeTrades encodes one trade per bin for small, representable fixture grids.
// Each record is placed at its bin's inclusive lower tick and preserves the supplied lot count.
//
// Implementation:
//   - Stage 1: allocate a detached trade slice with one slot per supplied volume.
//   - Stage 2: assign exact lower-bound ticks and copy lot counts in ascending bin order.
//   - Stage 3: return the complete fixture without filtering zero-lot records.
//
// Behavior highlights:
//   - Zero volumes remain explicit trades so fixtures exercise price admission as well as accumulation.
//   - Empty volumes produce a non-nil empty slice.
//
// Inputs:
//   - minTick: inclusive lower tick of the fixture grid.
//   - width: positive bin width in ticks; signed offsets and resulting ticks must be representable.
//   - volumes: caller-owned lot counts in ascending bin order; read-only during generation.
//
// Returns:
//   - []volumeprofile.Trade: independently allocated records, one per supplied volume.
//
// Errors:
//   - None returned; callers must satisfy the fixture geometry preconditions.
//
// Determinism:
//   - Record i receives the exact tick minTick+i*width and volumes[i], in input order.
//
// Complexity:
//   - Time O(B), Space O(B) for B=len(volumes); O(1) auxiliary space.
//
// Notes:
//   - This helper constructs narrow test fixtures, not arbitrary production grids.
//   - It neither mutates nor retains the supplied volume slice.
//
// AI-Hints:
//   - Preserve zero-lot records; dropping them can hide range-validation regressions.
//   - Use explicitly constructed trades and the independent big.Int oracle for wide signed grids.
func makeTrades(minTick, width int64, volumes ...uint64) []volumeprofile.Trade {
	trades := make([]volumeprofile.Trade, len(volumes)) // Reserve exactly one record per bin.
	for i, v := range volumes {                         // Preserve ascending bin order, including zero lots.
		// Fixture preconditions guarantee representable signed offsets and lower endpoints.
		trades[i] = volumeprofile.Trade{PriceTick: minTick + int64(i)*width, VolumeLots: v}
	}
	return trades // Transfer the detached fixture to the caller.
}

// optsFor constructs a unit-width test grid with an explicit target.
func optsFor(bins, bps int) volumeprofile.Options {
	return volumeprofile.Options{MinTick: 0, TicksPerBin: 1, Bins: bins, ValueAreaBPS: bps}
}

// mustErrorIs requires sentinel identity through errors.Is, including wrapped failures.
// Error message text is intentionally excluded from the machine protocol.
func mustErrorIs(t testing.TB, err, target error) {
	t.Helper()
	if !errors.Is(err, target) {
		t.Fatalf("error=%v, want errors.Is(..., %v)", err, target)
	}
}

// isNilLike classifies nil interfaces and structurally nilable values without reflection.
// Ordinary non-nil values are not probed through arbitrary dynamic type introspection.
func isNilLike(value any) bool {
	if value == nil {
		return true
	}
	if v, ok := value.(nilable); ok {
		return v.IsNil()
	}
	return false
}

// mustNilState checks the expected pointer/interface state using the nilability convention.
// A non-nil no-volume Result is not a nil failure.
func mustNilState(t testing.TB, value any, wantNil bool, op string) {
	t.Helper()
	mustEqualBool(t, isNilLike(value), wantNil, op)
}

// mustEqualBool compares one exact boolean invariant with an operation-specific diagnostic.
// It never converts a readiness flag into an approximate numeric comparison.
func mustEqualBool(t testing.TB, got, want bool, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %t, want %t", op, got, want)
	}
}

// mustEqualInt checks an exact coordinate index or bounded count.
// No tolerance is admissible for discrete profile metadata.
func mustEqualInt(t testing.TB, got, want int, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %d, want %d", op, got, want)
	}
}

// mustEqualString checks exact stable result identifiers and reasons.
// Use mustErrorIs, not this helper, for error classifications.
func mustEqualString(t testing.TB, got, want, op string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s: got %q, want %q", op, got, want)
	}
}

// mustResult compares all canonical result fields and the non-nil histogram requirement.
// Explicit structural checks avoid reflection and expose the specific failing invariant.
func mustResult(t testing.TB, got, want *volumeprofile.Result) {
	t.Helper()
	mustNilState(t, got, false, "result")
	if got.BinVolumes == nil || !slices.Equal(got.BinVolumes, want.BinVolumes) {
		t.Fatalf("bins=%v, want %v (non-nil)", got.BinVolumes, want.BinVolumes)
	}
	if got.TotalVolume != want.TotalVolume {
		t.Fatalf("total=%d, want %d", got.TotalVolume, want.TotalVolume)
	}
	mustEqualInt(t, got.POC, want.POC, "POC")
	mustEqualInt(t, got.VAL, want.VAL, "VAL")
	mustEqualInt(t, got.VAH, want.VAH, "VAH")
	mustEqualBool(t, got.Valid, want.Valid, "Valid")
	mustEqualString(t, got.Reason, want.Reason, "Reason")
	mustEqualString(t, got.MethodID, want.MethodID, "MethodID")
}

// mustCompute runs the canonical public facade with an active context.
// The helper fails the owning test immediately on any error or nil success.
func mustCompute(t testing.TB, trades []volumeprofile.Trade, opts volumeprofile.Options) *volumeprofile.Result {
	t.Helper()
	got, err := volumeprofile.Compute(context.Background(), trades, opts)
	if err != nil {
		t.Fatal(err)
	}
	mustNilState(t, got, false, "successful Compute")
	return got
}

// mustFailure verifies a rejected calculation without losing the original caller input.
// It checks sentinel identity, nil result and exact source immutability.
func mustFailure(ctx context.Context, t testing.TB, trades []volumeprofile.Trade, opts volumeprofile.Options, target error) {
	t.Helper()
	before := slices.Clone(trades)
	got, err := volumeprofile.Compute(ctx, trades, opts)
	mustErrorIs(t, err, target)
	mustNilState(t, got, true, "failed Compute")
	if !slices.Equal(trades, before) {
		t.Fatal("input mutated on failure")
	}
}

// expected constructs an independent expected result from literal test evidence.
// Readiness and method metadata are explicit contract expectations, not copied from production.
func expected(volumes []uint64, total uint64, poc, lo, hi int) *volumeprofile.Result {
	r := &volumeprofile.Result{BinVolumes: volumes, TotalVolume: total, POC: poc, VAL: lo, VAH: hi, Valid: total != 0, MethodID: expectedMethod}
	if total == 0 {
		r.Reason = "no_volume"
	}
	return r
}

// oracle uses big.Int for the upper endpoint, every distance, all sums and the
// target. It materializes bin indices only in tests. VA chooses between a
// candidate list rather than using the production branch expression.
func oracle(trades []volumeprofile.Trade, opts volumeprofile.Options) (*volumeprofile.Result, error) {
	if opts.TicksPerBin < 1 || opts.Bins < 1 || opts.Bins > 65536 || opts.ValueAreaBPS < 1 || opts.ValueAreaBPS > 10000 {
		return nil, volumeprofile.ErrInvalidOption
	}
	origin, width := big.NewInt(opts.MinTick), big.NewInt(opts.TicksPerBin)
	upper := new(big.Int).Mul(width, big.NewInt(int64(opts.Bins)))
	upper.Add(upper, origin)
	if !upper.IsInt64() {
		return nil, volumeprofile.ErrOverflow
	}
	indices := make([]int, len(trades))
	for i, tr := range trades {
		price := big.NewInt(tr.PriceTick)
		if price.Cmp(origin) < 0 || price.Cmp(upper) >= 0 {
			return nil, volumeprofile.ErrRange
		}
		indices[i] = int(new(big.Int).Quo(new(big.Int).Sub(price, origin), width).Int64())
	}
	bins := make([]big.Int, opts.Bins)
	var total big.Int
	for i, tr := range trades {
		v := new(big.Int).SetUint64(tr.VolumeLots)
		bins[indices[i]].Add(&bins[indices[i]], v)
		total.Add(&total, v)
	}
	if !total.IsUint64() {
		return nil, volumeprofile.ErrOverflow
	}
	volumes := make([]uint64, len(bins))
	poc := 0
	for i := range bins {
		volumes[i] = bins[i].Uint64()
		if bins[i].Cmp(&bins[poc]) > 0 {
			poc = i
		}
	}
	if total.Sign() == 0 {
		return expected(volumes, 0, -1, -1, -1), nil
	}
	targetNumerator := new(big.Int).Mul(&total, big.NewInt(int64(opts.ValueAreaBPS)))
	target, rem := new(big.Int), new(big.Int)
	target.QuoRem(targetNumerator, big.NewInt(10000), rem)
	if rem.Sign() != 0 {
		target.Add(target, big.NewInt(1))
	}
	lo, hi := poc, poc
	acc := new(big.Int).Set(&bins[poc])
	for acc.Cmp(target) < 0 {
		candidates := make([]int, 0, 2)
		if lo > 0 {
			candidates = append(candidates, lo-1)
		}
		if hi+1 < len(bins) {
			candidates = append(candidates, hi+1)
		}
		if len(candidates) == 0 {
			return nil, fmt.Errorf("oracle: insufficient volume")
		}
		chosen := candidates[0]
		for _, k := range candidates[1:] {
			if bins[k].Cmp(&bins[chosen]) > 0 {
				chosen = k
			}
		}
		lo, hi = min(lo, chosen), max(hi, chosen)
		acc.Add(acc, &bins[chosen])
	}
	return expected(volumes, total.Uint64(), poc, lo, hi), nil
}

// compareOracle validates every published field and independent conservation
// and area coverage invariants, including full uint64 totals.
func compareOracle(t testing.TB, trades []volumeprofile.Trade, opts volumeprofile.Options) {
	t.Helper()
	want, wantErr := oracle(trades, opts)
	got, err := volumeprofile.Compute(context.Background(), trades, opts)
	if wantErr != nil {
		mustErrorIs(t, err, wantErr)
		mustNilState(t, got, true, "oracle failure")
		return
	}
	if err != nil {
		t.Fatalf("opts=%+v: unexpected error %v", opts, err)
	}
	mustResult(t, got, want)
	var sum, area big.Int
	for i, v := range got.BinVolumes {
		val := new(big.Int).SetUint64(v)
		sum.Add(&sum, val)
		if got.Valid && i >= got.VAL && i <= got.VAH {
			area.Add(&area, val)
		}
	}
	if sum.Cmp(new(big.Int).SetUint64(got.TotalVolume)) != 0 {
		t.Fatal("volume not conserved")
	}
	if got.Valid {
		if got.VAL < 0 || got.VAL > got.POC || got.POC > got.VAH || got.VAH >= opts.Bins {
			t.Fatal("invalid area bounds")
		}
		area.Mul(&area, big.NewInt(10000))
		sum.Mul(&sum, big.NewInt(int64(opts.ValueAreaBPS)))
		if area.Cmp(&sum) < 0 {
			t.Fatal("insufficient VA coverage")
		}
	}
}

// pollContext produces deterministic cancellation without scheduler deadlines.
// Each instance belongs to one Compute call only.
type pollContext struct {
	context.Context
	cancel    context.CancelFunc
	at, calls int
}

// Err counts observable context checks and cancels at the configured logical boundary.
// It wraps a real context.WithCancel, so Done and Err remain consistent after cancellation.
// Each fixture is single-call-owned; Time O(1), Space O(1) per observation.
func (c *pollContext) Err() error {
	c.calls++
	if c.calls == c.at {
		c.cancel()
	}
	return c.Context.Err()
}

// denseTrades creates repeatable valid data with volume concentrated centrally.
// All rows are actual generated records; the fixture is not historical feed data.
func denseTrades(n, bins int, minTick, width int64) []volumeprofile.Trade {
	trades := make([]volumeprofile.Trade, n)
	for i := range trades {
		k := (i*37 + i/11) % bins
		lots := uint64(1 + (i*13)%7)
		if k >= bins/3 && k <= 2*bins/3 {
			lots *= 4
		}
		trades[i] = volumeprofile.Trade{PriceTick: minTick + int64(k)*width, VolumeLots: lots}
	}
	return trades
}

// presetFacade describes the common explicit-grid signature of the two public presets.
// Its expected basis points are independent literals so a constant regression cannot pass by parity alone.
type presetFacade struct {
	name string
	bps  int
	call func(context.Context, []volumeprofile.Trade, int64, int64, int) (*volumeprofile.Result, error)
}

// profilePresets enumerates the production wrappers and independently specified policy targets.
// Time and space O(1); no production-only test export is needed.
func profilePresets() []presetFacade {
	return []presetFacade{
		{name: "70_percent", bps: 7000, call: volumeprofile.Compute70Percent},
		{name: "full_volume", bps: 10000, call: volumeprofile.ComputeFullVolume},
	}
}

// oracleBinBounds computes coordinate endpoints in the mathematical signed domain.
// It intentionally does not use biased keys, unsigned span multiplication or production validators.
func oracleBinBounds(opts volumeprofile.Options, index int) (int64, int64, error) {
	if opts.TicksPerBin < 1 || opts.Bins < 1 || opts.Bins > 65536 || opts.ValueAreaBPS < 1 || opts.ValueAreaBPS > 10000 {
		return 0, 0, volumeprofile.ErrInvalidOption
	}
	// Check the full mathematical upper endpoint before admitting a queried index.
	width := big.NewInt(opts.TicksPerBin)
	origin := big.NewInt(opts.MinTick)
	upper := new(big.Int).Mul(width, big.NewInt(int64(opts.Bins)))
	upper.Add(upper, origin)
	if !upper.IsInt64() {
		return 0, 0, volumeprofile.ErrOverflow
	}
	if index < 0 || index >= opts.Bins {
		return 0, 0, volumeprofile.ErrRange
	}
	// Both sub-endpoints are inside the admitted mathematical interval.
	lo := new(big.Int).Mul(width, big.NewInt(int64(index)))
	lo.Add(lo, origin)
	hi := new(big.Int).Add(lo, width)
	return lo.Int64(), hi.Int64(), nil
}

// compareBoundsOracle verifies both coordinates and the complete error classification.
// Rejected coordinate queries must return zero endpoints even when their inputs are extreme.
func compareBoundsOracle(t testing.TB, opts volumeprofile.Options, index int) {
	t.Helper()
	wantLo, wantHi, wantErr := oracleBinBounds(opts, index)
	gotLo, gotHi, gotErr := opts.BinBounds(index)
	if wantErr != nil {
		mustErrorIs(t, gotErr, wantErr)
	} else if gotErr != nil {
		t.Fatalf("opts=%+v index=%d: unexpected bounds error %v", opts, index, gotErr)
	}
	if gotLo != wantLo || gotHi != wantHi {
		t.Fatalf("opts=%+v index=%d: bounds=[%d,%d), want [%d,%d)", opts, index, gotLo, gotHi, wantLo, wantHi)
	}
}

// auctionPhase describes an engineered execution regime inside a frozen price grid.
// A concentrated center, sparse wider prints and larger block executions create asymmetric volume.
// All coordinates and lot counts remain exact; this is not a historical market-data simulator.
type auctionPhase struct {
	records    int    // Number of generated execution records in this interval.
	center     int    // Central bin of this regime, fixed independently of generated prices.
	radius     int    // Symmetric central-band radius; center +/- radius lies inside the grid.
	maxLots    int    // Upper bound of ordinary positive integer lot sizes.
	blockEvery int    // Every Nth record is an illustrative larger execution.
	blockLots  uint64 // Additional lots on those records; chosen to keep total representable.
}

// makeAuctionTape constructs a reproducible synthetic execution tape with distinct auction regimes.
// A seeded local PRNG controls fixture variety; the production library remains deterministic and random-free.
//
// Implementation:
//   - Count records and allocate one exact-length input slice before generation.
//   - For each phase, draw from the central band except every seventh wider price print.
//   - Choose an exact tick within the bin and a positive lot count; include periodic block lots.
//
// Inputs: modest, prevalidated fixture grids, a fixed seed and nonempty valid phase descriptions.
// Returns: independent execution records in phase order; no clock, files or network are consulted.
// Complexity: Time O(n), Space O(n) fixture storage; never call this inside a benchmark timer.
// AI-Hints: do not present these generated records as exchange history or derive the grid from them.
func makeAuctionTape(opts volumeprofile.Options, seed int64, phases ...auctionPhase) []volumeprofile.Trade {
	const widePrintEvery = 7 // Deliberate sparse prints outside the concentrated regime.
	n := 0
	for _, phase := range phases {
		n += phase.records // Exact for the modest fixture counts used by the examples.
	}
	trades := make([]volumeprofile.Trade, 0, n) // One allocation, no hidden fixture growth.
	rng := rand.New(rand.NewSource(seed))       // Fixed local seed keeps examples stable across runs.
	for _, phase := range phases {
		for i := 0; i < phase.records; i++ {
			// Most prints cluster around the phase center; occasional prints sample the full grid.
			bin := phase.center - phase.radius + rng.Intn(2*phase.radius+1)
			if i%widePrintEvery == 0 {
				bin = rng.Intn(opts.Bins)
			}
			// Exact integer tick offsets populate both edges of multi-tick bins.
			tick := opts.MinTick + int64(bin)*opts.TicksPerBin + rng.Int63n(opts.TicksPerBin)
			lots := uint64(1 + rng.Intn(phase.maxLots))
			if i%phase.blockEvery == 0 {
				lots += phase.blockLots // Larger executions change volume, not merely print count.
			}
			trades = append(trades, volumeprofile.Trade{PriceTick: tick, VolumeLots: lots})
		}
	}
	return trades
}

// esOpeningTape supplies a fixed 100,000-record, three-regime E-mini-like auction.
// The caller freezes the 16-point grid before the opening, rotation and late-auction regimes.
func esOpeningTape(opts volumeprofile.Options) []volumeprofile.Trade {
	return makeAuctionTape(opts, 20261124,
		auctionPhase{records: 30000, center: 7, radius: 3, maxLots: 5, blockEvery: 97, blockLots: 30},
		auctionPhase{records: 45000, center: 14, radius: 4, maxLots: 8, blockEvery: 53, blockLots: 60},
		auctionPhase{records: 25000, center: 20, radius: 2, maxLots: 4, blockEvery: 61, blockLots: 35},
	)
}

// priceIntervals holds the presentation coordinates decoded from a valid computed profile.
// These are interval endpoints, not reconstructed individual execution prices.
type priceIntervals struct {
	pocLower, pocUpper int64
	vaLower, vaUpper   int64
}

// profileIntervals translates a valid result's three indices with the original explicit options.
// The checked public BinBounds method prevents signed-overflow errors on wide grids.
// Inputs: original Options and a computed result; Returns: half-open intervals or a diagnostic.
// Complexity: Time O(1), Space O(1); no slice copy.
func profileIntervals(opts volumeprofile.Options, r *volumeprofile.Result) (priceIntervals, error) {
	if r == nil || !r.Valid {
		return priceIntervals{}, errors.New("no defined price intervals")
	}
	pocLo, pocHi, err := opts.BinBounds(r.POC)
	if err != nil {
		return priceIntervals{}, err
	}
	lo, _, err := opts.BinBounds(r.VAL)
	if err != nil {
		return priceIntervals{}, err
	}
	_, hi, err := opts.BinBounds(r.VAH)
	if err != nil {
		return priceIntervals{}, err
	}
	return priceIntervals{pocLower: pocLo, pocUpper: pocHi, vaLower: lo, vaUpper: hi}, nil
}

// coveredLots sums the inclusive area of an unmodified, valid computed result.
// Its sum cannot overflow because distinct nonnegative bins are bounded by the exact total.
// Time O(VAH-VAL+1), Space O(1); call only after verifying the result's Valid flag.
func coveredLots(r *volumeprofile.Result) uint64 {
	var total uint64
	for _, volume := range r.BinVolumes[r.VAL : r.VAH+1] {
		total += volume
	}
	return total
}

// sameProfile checks exact field parity without reflection or approximate numeric assertions.
// Both inputs are non-nil successful profiles; Time O(B), Space O(1).
func sameProfile(a, b *volumeprofile.Result) bool {
	return slices.Equal(a.BinVolumes, b.BinVolumes) && a.TotalVolume == b.TotalVolume &&
		a.POC == b.POC && a.VAL == b.VAL && a.VAH == b.VAH && a.Valid == b.Valid &&
		a.Reason == b.Reason && a.MethodID == b.MethodID
}
