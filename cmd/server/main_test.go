package main

import (
	"math"
	"testing"
	"time"
)

func TestFeatureStatsMatchesKnownValues(t *testing.T) {
	var fs featureStats
	for _, x := range []float64{2, 4, 4, 4, 5, 5, 7, 9} {
		fs.Add(x)
	}
	if math.Abs(fs.mean-5) > 1e-9 {
		t.Errorf("mean = %v, want 5", fs.mean)
	}
	if want := 32.0 / 7.0; math.Abs(fs.Variance()-want) > 1e-9 {
		t.Errorf("variance = %v, want %v", fs.Variance(), want)
	}
}

func TestLRUCacheEvictsLeastRecentlyUsed(t *testing.T) {
	c := NewLRUCache(2, time.Minute)
	c.Put(1, 0.1, 0)
	c.Put(2, 0.2, 0)
	c.Get(1) // 2 is now the least recently used
	c.Put(3, 0.3, 1)
	if _, ok := c.Get(2); ok {
		t.Error("key 2 should have been evicted")
	}
	for _, k := range []uint64{1, 3} {
		if _, ok := c.Get(k); !ok {
			t.Errorf("key %d should still be cached", k)
		}
	}
}

func TestLRUCacheExpiresEntries(t *testing.T) {
	c := NewLRUCache(2, -time.Second) // already expired when stored
	c.Put(1, 0.1, 0)
	if _, ok := c.Get(1); ok {
		t.Error("expired entry was returned")
	}
	if c.Size() != 0 {
		t.Errorf("size = %d, want 0 after expiry", c.Size())
	}
}

func TestHashFeaturesDependsOnValuesAndOrder(t *testing.T) {
	a := hashFeatures([]float32{1, 2, 3})
	if a != hashFeatures([]float32{1, 2, 3}) {
		t.Error("same features must hash the same")
	}
	if a == hashFeatures([]float32{3, 2, 1}) {
		t.Error("reordered features must hash differently")
	}
}

func TestLatencyHistogramBuckets(t *testing.T) {
	h := NewLatencyHistogram()
	for _, v := range []int64{50, 51, 60000} {
		h.Observe(v)
	}
	_, buckets, count, sum := h.Snapshot()
	if buckets[0] != 1 || buckets[1] != 1 || buckets[len(buckets)-1] != 1 {
		t.Errorf("unexpected buckets %v", buckets)
	}
	if count != 3 || sum != 60101 {
		t.Errorf("count, sum = %d, %d; want 3, 60101", count, sum)
	}
}

func observeN(d *DriftTracker, n int, base float32) {
	f := make([]float32, numFeatures)
	for i := 0; i < n; i++ {
		for j := range f {
			f[j] = base + float32(i%2) // alternate so the spread is not zero
		}
		d.Observe(f)
	}
}

func TestDriftTrackerFlagsOnlyShiftedTraffic(t *testing.T) {
	d := NewDriftTracker()
	observeN(d, baselineSampleSize, 0)
	observeN(d, 100, 0)
	if d.Report().DriftDetected {
		t.Error("unchanged traffic reported as drift")
	}
	d.ResetCurrent()
	observeN(d, 100, 10)
	if r := d.Report(); !r.DriftDetected || len(r.DriftedFeatures) != numFeatures {
		t.Errorf("shifted traffic not flagged on every feature: %v", r.DriftedFeatures)
	}
}
