//go:build (wgpu && !wgpu24 && (linux || darwin || windows)) || (wgpu24 && (linux || darwin || windows))

package gpu

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

// Kernel is a compute entry point compiled from WGSL the caller writes,
// for the model-specific steps no built-in operation covers. Its binding
// 0 is a uniform of sixteen 32-bit words, Params, and bindings 1 up are
// the tensors Dispatch is given, in order; the entry point has to use
// every one of them, since its layout is derived from what it touches,
// and a binding it does not touch is given as nil.
type Kernel struct {
	g         *Device
	pipe, lay uintptr
	entry     string
	nbind     int
}

// Params is a kernel's uniform: integers as they are, floats as their
// bits (math.Float32bits).
type Params [16]uint32

// Compile builds the named entry points of one WGSL module. The module
// lives as long as the Device.
func (g *Device) Compile(src string, entries ...string) ([]*Kernel, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return nil, errors.New("tensai: gpu is closed")
	}
	uncapturedCB = ""
	mod := g.makeModuleFrom(src)
	if mod == 0 || uncapturedCB != "" {
		err := fmt.Errorf("tensai: gpu kernel module did not compile: %s", uncapturedCB)
		uncapturedCB = ""
		if mod != 0 {
			fnShaderModRelease(mod)
		}
		return nil, err
	}
	g.pipes.kmods = append(g.pipes.kmods, mod)
	var ks []*Kernel
	for _, e := range entries {
		pipe := g.makePipelineIn(mod, e)
		if pipe == 0 || uncapturedCB != "" {
			err := fmt.Errorf("tensai: gpu kernel %q did not compile: %s", e, uncapturedCB)
			uncapturedCB = ""
			if pipe != 0 {
				fnPipelineRelease(pipe)
			}
			return nil, err
		}
		k := &Kernel{g: g, pipe: pipe, lay: fnPipelineGetLayout(pipe, 0), entry: e}
		g.pipes.kernels = append(g.pipes.kernels, k)
		ks = append(ks, k)
	}
	return ks, nil
}

// releaseKernels drops what Compile made; the caller holds wgpuMu.
func (g *Device) releaseKernels() {
	for _, k := range g.pipes.kernels {
		fnLayoutRelease(k.lay)
		fnPipelineRelease(k.pipe)
	}
	for _, m := range g.pipes.kmods {
		fnShaderModRelease(m)
	}
	g.pipes.kernels, g.pipes.kmods = nil, nil
}

// Dispatch runs the kernel over x by y by z workgroups with params in
// binding 0 and ts in bindings 1 up, a nil one left unbound. Inside a
// batch it is recorded like any other operation.
func (k *Kernel) Dispatch(p Params, x, y, z int, ts ...*Tensor) error {
	g := k.g
	if len(ts) > 15 {
		return fmt.Errorf("tensai: gpu kernel %q given %d tensors", k.entry, len(ts))
	}
	for _, t := range ts {
		if t == nil {
			continue
		}
		if t.freed || t.g != g {
			return fmt.Errorf("tensai: gpu kernel %q given a freed or foreign tensor", k.entry)
		}
	}
	if x <= 0 || y <= 0 || z <= 0 || x > 65535 || y > 65535 || z > 65535 {
		return fmt.Errorf("tensai: gpu kernel %q dispatch %dx%dx%d", k.entry, x, y, z)
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return errors.New("tensai: gpu is closed")
	}
	uncapturedCB = ""
	bufParams, offParams, release := g.paramsBuffer(unsafe.Pointer(&p[0]), 64)
	defer release()
	var entries [16]wgpuBindGroupEntry
	entries[0] = wgpuBindGroupEntry{binding: 0, buffer: bufParams, offset: offParams, size: 64}
	n := 1
	for i, t := range ts {
		if t != nil {
			entries[n] = bind(uint32(i+1), t)
			n++
		}
	}
	bg := g.cachedBindGroup(k.lay, entries[:n])
	runtime.KeepAlive(&entries)
	return g.dispatch(k.pipe, bg, uint32(x), uint32(y), uint32(z))
}

// Write copies host data into the tensor at element offset off, ordered
// before any operation submitted after it: a step's small per-token
// inputs land in buffers that stay resident instead of fresh uploads.
// Inside a batch the write is ordered before the whole batch, so it must
// not overwrite what an earlier operation of the same batch still reads.
func (t *Tensor) Write(off int, data []float32) error {
	if t.freed {
		return errors.New("tensai: gpu tensor already freed")
	}
	if len(data) == 0 {
		return nil
	}
	if off < 0 || off+len(data) > t.Size() || t.f16 {
		return fmt.Errorf("tensai: gpu write of %d at %d into %d elements", len(data), off, t.Size())
	}
	g := t.g
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return errors.New("tensai: gpu is closed")
	}
	fnQueueWriteBuffer(g.queue, t.buf, t.off+uint64(off)*4, unsafe.Pointer(&data[0]), uintptr(len(data))*4)
	runtime.KeepAlive(data)
	return nil
}
