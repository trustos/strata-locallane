// metal/src/mx8_dispatch.h - the two dispatches the int8 (MX8) path appends in place of a lane gemv, shared by
// the engine (metal/src/engine/window.cpp) and the parity tests, so neither can drift from the other.
// See docs/METAL_WRITE_SPEC.md, "The int8 path (STRATA_METAL_MX8)".
//
//   mx8_prep        the window's raw x (plane 0 of the prepared Act) -> the 16 x n half tile A
//   mx8_gemv_<F>    that tile against the tensor's int8 copy, writing y
//
// Ordering: run_graph encodes a window in ONE concurrent encoder and puts a buffer memory barrier before every
// dispatch pushed with the "no barrier yet" flag clear (Window::push: d.barrier = !nb_).  Dispatches between two
// barriers may overlap.  The prep writes the shared A tile and the gemv reads it, and any other mx8 pair in the
// same barrier-free stretch would read A while a different x is being prepared into it - so the caller pushes both
// dispatches with the flag clear, which puts a barrier before each: the prep waits for whatever wrote x, the gemv
// waits for the prep.
#pragma once

#include <cstdint>
#include <utility>

#include "mx8_convert.h"
#include "mtl_rt.h"

namespace mx8 {

constexpr int MAXT_ROWS = 8;   // the window's rows (metal/src/engine/window.cpp:64, metal/kernels/mx8.metal)

struct Mx8Args { uint32_t n_in, n_out, ntok, y_stride; };   // metal/kernels/mx8.metal

// ar's arrays live inside MX8; an array the format lacks (nullptr) binds at the tensor's own base, which the
// kernel never reads.  y_stride is in floats.
inline std::pair<mtl::Dispatch, mtl::Dispatch> mx8_pair(const mtl::Pipeline& prep, const mtl::Pipeline& gemv,
                                                        const mtl::Buffer& x, const mtl::Buffer& A,
                                                        const mtl::Buffer& MX8, size_t base, const Arrays& ar,
                                                        int n_in, int n_out, int ntok, const mtl::Buffer& y,
                                                        size_t y_off, size_t y_stride) {
    auto bo = [&](const void* p) { return p ? (size_t) ((uintptr_t) p - (uintptr_t) MX8.ptr) : base; };
    mtl::Dispatch pr, gm;
    pr.p = &prep;
    pr.args = {mtl::Arg::B(x), mtl::Arg::B(A), mtl::Arg::V((uint32_t) n_in), mtl::Arg::V((uint32_t) ntok)};
    pr.grid[0] = (uint32_t) (8 * n_in / 32);   // 8 x n threads, each writes its hi and lo
    pr.tg[0] = 32;
    gm.p = &gemv;
    gm.args = {mtl::Arg::B(A), mtl::Arg::B(MX8, base),
               mtl::Arg::B(MX8, bo(ar.s256)), mtl::Arg::B(MX8, bo(ar.sub)), mtl::Arg::B(MX8, bo(ar.sub)),
               mtl::Arg::B(MX8, bo(ar.dmin)), mtl::Arg::B(MX8, bo(ar.m)),
               mtl::Arg::B(x, (size_t) 4 * MAXT_ROWS * n_in * 4), mtl::Arg::B(y, y_off),
               mtl::Arg::V(Mx8Args{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ntok, (uint32_t) y_stride})};
    gm.grid[0] = (uint32_t) (n_out / 32);
    gm.grid[1] = 1;
    gm.tg[0] = 128;   // 4 simdgroups
    return {pr, gm};
}

}  // namespace mx8
