// Compiled for baseline x86-64: checks the CPU before any x86-64-v3 code runs, binds numpy's OpenBLAS, and puts the
// process state a call may not change (OpenBLAS's thread count, MXCSR) back on return.
#include <dlfcn.h>
#include <link.h>
#include <unistd.h>
#include <xmmintrin.h>

#include <cstring>
#include <string>

#include "../eca_pca/eca_pca_capi.h"  // the public declarations: the definitions below must match them
#include "eca_pca.h"

ep::Blas ep::blas{};

namespace {
int find_openblas(dl_phdr_info* info, size_t, void* out) {
    if (info->dlpi_name && std::strstr(info->dlpi_name, "libscipy_openblas64_")) {
        *(const char**)out = info->dlpi_name;
        return 1;
    }
    return 0;
}
}  // namespace

#define EXPORT extern "C" __attribute__((visibility("default")))

// Loaded once per process, by the first call routed to the GPU; a failure is final (no retry per call). RTLD_LOCAL:
// the CUDA libraries it pulls in (DT_NEEDED, found through its RUNPATH in site-packages/nvidia) stay out of the
// global namespace. Never unloaded.
const ep::Gpu& ep::gpu() {
    static const ep::Gpu G = [] {
        ep::Gpu g{};
        Dl_info me;
        // no NVIDIA driver (its device node, Linux or WSL2, or its kernel module, whose nodes some hosts create only on
        // the first CUDA use): skip loading ~1 GB of CUDA libraries to learn there is no GPU
        if (access("/dev/nvidiactl", F_OK) && access("/dev/dxg", F_OK) && access("/proc/driver/nvidia/version", F_OK))
            return g.why = "no NVIDIA driver", g;
        if (!dladdr((void*)&ep::gpu, &me) || !me.dli_fname) return g.why = "dladdr failed", g;
        std::string path = me.dli_fname;
        path = path.substr(0, path.rfind('/') + 1) + "libeca_pca_gpu.so";
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            static std::string e = dlerror();
            return g.why = e.c_str(), g;
        }
        auto mem = (decltype(&epg_device_memory))dlsym(h, "epg_device_memory");
        *(void**)&g.pca = dlsym(h, "epg_pca2");
        *(void**)&g.ready = dlsym(h, "epg_ready");
        *(void**)&g.bytes = dlsym(h, "epg_bytes");
        *(void**)&g.host_alloc = dlsym(h, "epg_host_alloc");
        *(void**)&g.host_free = dlsym(h, "epg_host_free");
        *(void**)&g.open = dlsym(h, "epg_open");
        *(void**)&g.put = dlsym(h, "epg_put");
        *(void**)&g.run = dlsym(h, "epg_run");
        *(void**)&g.close = dlsym(h, "epg_close");
        if (!g.open || !g.put || !g.run || !g.close) g.open = nullptr;
        *(void**)&g.put_slot = dlsym(h, "epg_put_slot");
        *(void**)&g.slot_wait = dlsym(h, "epg_slot_wait");
        if (!g.put_slot || !g.slot_wait) g.put_slot = nullptr;
        *(void**)&g.pca_dev = dlsym(h, "epg_pca_dev");
        *(void**)&g.on_rows = dlsym(h, "epg_on_rows");
        auto lapack = (decltype(&epg_lapack))dlsym(h, "epg_lapack");
        if (!lapack) return g = {}, g.why = "symbols missing", g;
        lapack((void*)ep::blas.dsyevd, (void*)ep::blas.ssyevd, (void*)ep::blas.dpotrf);
        if (!mem || !g.pca || !g.ready || !g.bytes || !g.host_alloc || !g.host_free) return g = {}, g.why = "symbols missing", g;
        if (!(g.mem = mem())) g.pca = nullptr, g.why = "no CUDA device (compute capability 7.0+)";
        return g;
    }();
    return G;
}

EXPORT const char* eca_pca_version() { return ECA_PCA_VERSION; }

// nullptr when ready, else why not. Call once, after numpy is imported (its OpenBLAS is what we bind).
EXPORT const char* ep_init() {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("x86-64-v3")) return "eca-pca needs an x86-64-v3 CPU (AVX2 and FMA)";
#ifdef EP_V4
    // _core_v4, the engine built for x86-64-v4: only where AVX512-FP16 marks Sapphire Rapids or later (DESIGN v2
    // §4.2; there it is 1.07-1.17x end to end). Elsewhere (Skylake: slower on some inputs, cpu.md) the import fails and
    // eca_pca takes _core.
    if (!__builtin_cpu_supports("x86-64-v4") || !__builtin_cpu_supports("avx512fp16")) return "not an AVX512-FP16 CPU";
#endif
    const char* path = nullptr;
    dl_iterate_phdr(find_openblas, &path);
    if (!path) return "numpy's OpenBLAS (libscipy_openblas64_) is not loaded";
    void* h = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    if (!h) return "dlopen of numpy's OpenBLAS failed";
#define SYM(field, name) \
    if (!(*(void**)&ep::blas.field = dlsym(h, name))) return "numpy's OpenBLAS lacks " name;
    SYM(dgemm, "scipy_dgemm_64_")
    SYM(dsyrk, "scipy_dsyrk_64_")
    SYM(dtrsm, "scipy_dtrsm_64_")
    SYM(dpotrf, "scipy_dpotrf_64_")
    SYM(dsyevd, "scipy_dsyevd_64_")
    SYM(ssyevd, "scipy_ssyevd_64_")
    SYM(dgeqp3, "scipy_dgeqp3_64_")
    SYM(dorgqr, "scipy_dorgqr_64_")
    SYM(get_threads, "scipy_openblas_get_num_threads64_")
    SYM(set_threads, "scipy_openblas_set_num_threads64_")
    return nullptr;
}

// the engine with numpy's OpenBLAS on one thread and IEEE floating point, both put back on return
static int run_ieee(const ep::In& in, int k, int mode, int threads, float* out, char* err, int errlen) {
    const int prev = ep::blas.get_threads();  // the caller's (the pool sets OPENBLAS_NUM_THREADS): back on return
    if (prev != 1) ep::blas.set_threads(1);
    const unsigned csr = _mm_getcsr();  // the caller may run with FTZ/DAZ: the engine runs IEEE, the caller gets its own back
    _mm_setcsr(0x1f80);
    const int rc = ep::run(in, k, mode, threads < 1 ? 1 : threads, out, err, errlen);
    _mm_setcsr(csr);
    if (prev != 1) ep::blas.set_threads(prev);
    return rc;
}

// out: n x k float32 (device memory when dev). Returns an ep::Rc, with a message in err when not OK.
EXPORT int ep_run(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64,
                  const void* val, int val64, const uint8_t* keep, int k, int mode, int threads, float* out, int dev,
                  void* (*alloc)(void*, int64_t), void* actx, char* err, int errlen) {
    return run_ieee({n, G, nnz, ptr, idx, val, ptr64, idx64, val64, keep, dev, alloc, actx}, k, mode, threads, out, err,
               errlen);
}

// ep_run on rows[0..n_rows) of the caller's CSR of n rows (strictly increasing row numbers; NULL: every row): the
// bits of ep_run on a CSR of those rows, for any thread count; only those rows' entries are read (and checked). Host
// memory only (mode 3 may still route to the GPU). out: n_rows x k float32.
EXPORT int ep_run_rows(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64,
                       const void* val, int val64, const uint8_t* keep, const int64_t* rows, int64_t n_rows, int k,
                       int mode, int threads, float* out, char* err, int errlen) {
    if (!rows) return ep_run(n, G, nnz, ptr, ptr64, idx, idx64, val, val64, keep, k, mode, threads, out, 0, nullptr,
                             nullptr, err, errlen);
    ep::In in{n_rows, G, nnz, ptr, idx, val, ptr64, idx64, val64, keep, 0, nullptr, nullptr};
    in.rows = rows, in.nsrc = n;
    return run_ieee(in, k, mode, threads, out, err, errlen);
}
