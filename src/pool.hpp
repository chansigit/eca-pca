// The engine's threads. Not OpenMP: libgomp's workers spin-wait (GOMP_SPINCOUNT, OMP_WAIT_POLICY: process-wide,
// read once by whoever loads libgomp first), and with one of four granted CPUs busy 0.0.2 went from 0.4 s to 17 s
// ($SCRATCH/eca-pca-dev/spin, 2026-12-05). Here a waiting thread spins for SPIN TSC ticks (~15 us), then sleeps on a
// futex, whatever the environment says.
// The workers live for one call: they inherit the caller's affinity mask, nothing outlives the call, fork is safe.
// run(m, f) calls f(i) once for every i < m on P = min(T, m) threads. Thread w owns the w-th of P contiguous ranges of
// i and takes them in order; when its range is empty it steals from the others' (DESIGN v2 T-10: the same thread
// tends to get the same rows in K1, K2 and K3, and a busy CPU only slows the items it took). Which thread runs which i
// must not matter: every f(i) writes its own output, and the caller adds partial results in i order.
#pragma once
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

class Pool {
    static constexpr uint64_t SPIN = 1 << 15;
    using U32 = std::atomic<uint32_t>;
    struct alignas(64) Slot {
        U32 go{0}, sleeping{0};
    };

    static void futex_wait(U32& a, uint32_t v) { syscall(SYS_futex, &a, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0); }
    static void futex_wake(U32& a) { syscall(SYS_futex, &a, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }
    // Returns once a != v. sleeping and a are seq_cst on both sides: a waker that stores a and then reads sleeping == 0
    // knows this thread will see the new a before it sleeps.
    static void wait_while(U32& a, uint32_t v, U32& sleeping) {
        const uint64_t t0 = __rdtsc();
        while (a.load(std::memory_order_acquire) == v) {
            if (__rdtsc() - t0 < SPIN) {
                _mm_pause();
                continue;
            }
            sleeping.store(1);
            if (a.load() == v) futex_wait(a, v);
            sleeping.store(0);
        }
    }
    static void wake(U32& a, U32& sleeping) {
        if (sleeping.load()) futex_wake(a);
    }

    struct alignas(64) Range {
        std::atomic<int64_t> next{0};
        int64_t end = 0;
    };
    std::vector<std::thread> threads;
    std::unique_ptr<Slot[]> slot;
    std::unique_ptr<Range[]> range;
    int parts = 0;
    void (*fn)(void*, int64_t) = nullptr;
    void* ctx = nullptr;
    bool stop = false;
    alignas(64) std::atomic<int> left{0};
    U32 done{0}, main_sleeping{0};
    std::mutex err_mu;
    std::exception_ptr err;

    void work(int w) {
        try {
            for (int v = 0; v < parts; ++v) {
                Range& r = range[(w + v) % parts];
                for (int64_t i; (i = r.next.fetch_add(1, std::memory_order_relaxed)) < r.end;) fn(ctx, i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> g(err_mu);
            if (!err) err = std::current_exception();
            for (int v = 0; v < parts; ++v) range[v].next.store(range[v].end, std::memory_order_relaxed);  // stop all
        }
    }
    void shutdown() {
        stop = true;
        for (size_t w = 0; w < threads.size(); ++w) {
            slot[w].go.fetch_add(1);
            futex_wake(slot[w].go);
        }
        for (auto& t : threads) t.join();
        threads.clear();
    }
    void loop(int w) {
        _mm_setcsr(0x1f80);  // IEEE default: no FTZ/DAZ, round to nearest (results must not depend on the thread)
        uint32_t seen = 0;
        for (;;) {
            wait_while(slot[w].go, seen, slot[w].sleeping);
            seen = slot[w].go.load(std::memory_order_acquire);
            if (stop) return;
            work(w);
            if (left.fetch_sub(1) == 1) {
                done.fetch_add(1);
                wake(done, main_sleeping);
            }
        }
    }

   public:
    const int T;
    explicit Pool(int T_) : slot(new Slot[std::max(T_, 1)]), range(new Range[std::max(T_, 1)]), T(std::max(T_, 1)) {
        try {
            for (int w = 0; w + 1 < T; ++w) threads.emplace_back(&Pool::loop, this, w);
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~Pool() { shutdown(); }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    template <class F>
    void run(int64_t count, F&& f) {
        if (count <= 0) return;
        const int nw = (int)std::min<int64_t>(T, count) - 1;  // workers to wake: small inputs wake nobody
        if (nw == 0) {
            for (int64_t i = 0; i < count; ++i) f(i);
            return;
        }
        using G = std::remove_reference_t<F>;
        fn = [](void* c, int64_t i) { (*(G*)c)(i); };
        ctx = (void*)&f;
        parts = nw + 1;
        for (int v = 0; v < parts; ++v)
            range[v].next.store(count * v / parts, std::memory_order_relaxed), range[v].end = count * (v + 1) / parts;
        left.store(nw, std::memory_order_relaxed);
        const uint32_t d = done.load();
        for (int w = 0; w < nw; ++w) {
            slot[w].go.fetch_add(1);
            wake(slot[w].go, slot[w].sleeping);
        }
        work(nw);
        wait_while(done, d, main_sleeping);
        if (err) std::rethrow_exception(std::exchange(err, nullptr));
    }
};
