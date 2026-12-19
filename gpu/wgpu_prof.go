//go:build (wgpu && !wgpu24 && (linux || darwin || windows)) || (wgpu24 && (linux || darwin || windows))

package gpu

import (
	"errors"
	"runtime"
	"sort"
	"time"
	"unsafe"
)

// Timestamp queries, resolved only by the v24+ bindings; nil otherwise.
var (
	fnDeviceCreateQuerySet    func(uintptr, unsafe.Pointer) uintptr
	fnQuerySetRelease         func(uintptr)
	fnEncoderResolveQuerySet  func(uintptr, uintptr, uint32, uint32, uintptr, uint64)
	fnQueueGetTimestampPeriod func(uintptr) float32
)

// profQueries is how many timestamps one batch can hold.
const profQueries = 4096

// gpuProf times every dispatch of a batch on the device: while it is on
// each dispatch runs in a pass of its own whose two ends are timestamped,
// so a dispatch's time is its own, the barriers between them left out.
type gpuProf struct {
	qs, resolveBuf, readBuf uintptr
	n                       uint32
	labels                  []string
	label                   string
	period                  float64 // nanoseconds a tick
	total                   map[string]time.Duration
	count                   map[string]int
}

// Profile turns per-dispatch GPU timing on or off. It needs a device
// opened with TENSAI_GPU_PROFILE set on an adapter that takes timestamps
// inside compute passes. Each Flush then waits for its batch to finish.
func (g *Device) Profile(on bool) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if !on {
		if p := g.prof; p != nil {
			fnQuerySetRelease(p.qs)
			fnBufferRelease(p.resolveBuf)
			fnBufferRelease(p.readBuf)
			g.prof = nil
		}
		return nil
	}
	if g.prof != nil {
		return nil
	}
	if !g.canProf || fnDeviceCreateQuerySet == nil {
		return errors.New("tensai: gpu profiling needs TENSAI_GPU_PROFILE and timestamp queries inside passes")
	}
	desc := struct {
		next, label, labelLen uintptr
		typ, count            uint32
	}{typ: 2, count: profQueries} // WGPUQueryType_Timestamp
	p := &gpuProf{
		qs:     fnDeviceCreateQuerySet(g.device, unsafe.Pointer(&desc)),
		period: float64(fnQueueGetTimestampPeriod(g.queue)),
		total:  map[string]time.Duration{},
		count:  map[string]int{},
	}
	const usageQueryResolve = 0x200
	p.resolveBuf = g.newBuffer(usageQueryResolve|wgpuBufferUsageCopySrc, profQueries*8)
	p.readBuf = g.newBuffer(wgpuBufferUsageMapRead|wgpuBufferUsageCopyDst, profQueries*8)
	if p.qs == 0 || p.resolveBuf == 0 || p.readBuf == 0 {
		return errors.New("tensai: gpu profiling: cannot create the query set")
	}
	if p.period <= 0 {
		p.period = 1
	}
	g.prof = p
	return nil
}

// ProfileLabel names the dispatches that follow, until the next label.
func (g *Device) ProfileLabel(s string) {
	if g.prof != nil {
		g.prof.label = s
	}
}

// ProfileEntry is one label's share of the profiled time.
type ProfileEntry struct {
	Label string
	Time  time.Duration
	Count int
}

// ProfileReport returns the time each label took since the last report,
// longest first, and starts over.
func (g *Device) ProfileReport() []ProfileEntry {
	p := g.prof
	if p == nil {
		return nil
	}
	var out []ProfileEntry
	for k, v := range p.total {
		out = append(out, ProfileEntry{k, v, p.count[k]})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Time > out[j].Time })
	p.total, p.count = map[string]time.Duration{}, map[string]int{}
	return out
}

// begin opens a compute pass whose start and end write the next two
// timestamps, or an untimed one when the set is full.
func (p *gpuProf) begin(enc uintptr) uintptr {
	if p.n+2 > profQueries {
		return fnEncoderBeginComputePass(enc, nil)
	}
	tw := struct {
		next, qs   uintptr
		begin, end uint32
	}{qs: p.qs, begin: p.n, end: p.n + 1}
	desc := struct {
		next, label, labelLen, tw uintptr
	}{tw: uintptr(unsafe.Pointer(&tw))}
	pass := fnEncoderBeginComputePass(enc, unsafe.Pointer(&desc))
	runtime.KeepAlive(&tw)
	p.labels = append(p.labels, p.label)
	p.n += 2
	return pass
}
func (p *gpuProf) resolve(enc uintptr) {
	if p.n < 2 {
		return
	}
	fnEncoderResolveQuerySet(enc, p.qs, 0, p.n, p.resolveBuf, 0)
	fnEncoderCopyBuffer(enc, p.resolveBuf, 0, p.readBuf, 0, uint64(p.n)*8)
}

func (p *gpuProf) collect(g *Device) {
	n := p.n
	labels := p.labels
	p.n, p.labels = 0, nil
	if n < 2 {
		return
	}
	src, err := g.mapRead(p.readBuf, uint64(n)*8)
	if err != nil {
		return
	}
	ts := unsafe.Slice((*uint64)(src), n)
	for i, l := range labels {
		if d := int64(ts[2*i+1]) - int64(ts[2*i]); d > 0 {
			p.total[l] += time.Duration(float64(d) * p.period)
		}
		p.count[l]++
	}
	fnBufferUnmap(p.readBuf)
}
